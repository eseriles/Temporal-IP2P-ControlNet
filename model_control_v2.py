import torch
import torch.nn as nn
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel, ControlNetModel
from transformers import CLIPTextModel, CLIPTokenizer # IP2P uses CLIP, not T5
import os

class TemporalAdapter(nn.Module):
    def __init__(self, num_frames=20, input_dim=4, hidden_dim=320, num_layers=2, nhead=4):
        super().__init__()
        self.num_frames = num_frames
        self.project_in = nn.Linear(input_dim, hidden_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_frames, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.project_out = nn.Linear(hidden_dim, input_dim)
        
    def forward(self, x):
        b, f, c, h, w = x.shape
        identity = x[:, -1, :, :, :] 
        x = x.permute(0, 3, 4, 1, 2).contiguous().view(b * h * w, f, c)
        x = self.project_in(x) + self.pos_embed
        x = self.transformer(x)
        x = x[:, -1, :] 
        x = self.project_out(x)
        x = x.view(b, h, w, c).permute(0, 3, 1, 2)
        return identity + x

class IP2P_ControlNet(nn.Module):
    def __init__(self, 
                 pretrained_model_dir,
                 device,
                 seed=42,
                 conditioning_dropout_prob=None,
                 gradient_checkpointing=False,
                 num_input_frames=20):
        super().__init__()
        self.device = device
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            pretrained_model_dir, subfolder="scheduler")
        
        # FIX: IP2P uses CLIP, not T5
        self.tokenizer = CLIPTokenizer.from_pretrained(pretrained_model_dir, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(pretrained_model_dir, subfolder="text_encoder")
        self.text_encoder.requires_grad_(False)
        
        self.vae = AutoencoderKL.from_pretrained(pretrained_model_dir, subfolder="vae")
        self.vae.requires_grad_(False)

        # 1. Load native UNet (8 channels)
        # No modifications, preserving the native capabilities of InstructPix2Pix
        self.unet = UNet2DConditionModel.from_pretrained(pretrained_model_dir, subfolder="unet")
        # Verify it has 8 channels
        assert self.unet.config.in_channels == 8, "IP2P UNet should have 8 input channels"

        self.unet.requires_grad_(False)
        self.unet.eval()
        if gradient_checkpointing:
            self.unet.enable_gradient_checkpointing()

        # 2. Initialize ControlNet
        # Copied from the 8-channel UNet, so ControlNet's main input will also be 8 channels
        self.controlnet = ControlNetModel.from_unet(self.unet)
        
        # ==============================================================================
        # FIX START: Solve spatial resolution mismatch error
        # ==============================================================================
        # Reason: ControlNet's default `cond_embedding` performs downsampling (used to compress 
        # 512px images into 64px features). However, our Adapter output is already in Latent space (64px).
        # Further downsampling would make the size too small (8px), preventing addition to the backbone 
        # network features (64px).
        
        # Get target channel count for the first internal layer of ControlNet (usually 320 for SD1.5)
        embedding_dim = self.controlnet.config.block_out_channels[0]
        
        # Create a new Embedding module without downsampling
        # Input 4 (Latent), Output 320 (ControlNet Feature), maintaining 64x64 size
        self.controlnet.controlnet_cond_embedding = nn.Sequential(
            nn.Conv2d(4, embedding_dim // 2, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(embedding_dim // 2, embedding_dim, kernel_size=3, padding=1)
        )
        
        # Initialize weights (Optional, Diffusers usually handles this, but added manually for safety)
        nn.init.kaiming_normal_(self.controlnet.controlnet_cond_embedding[0].weight)
        nn.init.zeros_(self.controlnet.controlnet_cond_embedding[0].bias)
        nn.init.kaiming_normal_(self.controlnet.controlnet_cond_embedding[2].weight)
        nn.init.zeros_(self.controlnet.controlnet_cond_embedding[2].bias)
        # ==============================================================================
        # FIX END
        
        # Enable ControlNet training
        self.controlnet.train()
        if gradient_checkpointing:
            self.controlnet.enable_gradient_checkpointing()

        # 4. Initialize Temporal Adapter
        self.temporal_adapter = TemporalAdapter(
            num_frames=num_input_frames, input_dim=4
        ).to(device)
        self.temporal_adapter.train()

        self.conditioning_dropout_prob = conditioning_dropout_prob
        
    def tokenize_texts(self, texts):
        # CLIP Tokenizer standard length 77
        inputs = self.tokenizer(texts, return_tensors="pt", padding='max_length', truncation=True, max_length=77)
        return inputs.input_ids

    def forward(self, input_dict):
        # original_pixel_values: (B, F, 3, H, W) - Original video
        # edited_pixel_values: (B, 1, 3, H, W) - Target single frame (Training target)
        original_pixel_values = input_dict['original_pixel_values'] 
        edited_pixel_values = input_dict['edited_pixel_values'] 
        input_text = input_dict['input_text']
        
        # Prepare Text Embeddings
        input_ids = self.tokenize_texts(input_text).to(self.device)
        encoder_hidden_states = self.text_encoder(input_ids)[0]

        # -------------------------------------------------------
        # 1. Prepare Target Latents (Noisy)
        # -------------------------------------------------------
        # Assume edited_pixel_values is a single frame; if it's a video, take the corresponding frame
        if edited_pixel_values.ndim == 5:
            edited_pixel_values = edited_pixel_values[:, -1, :, :, :] # Take the last frame as Ground Truth (GT)
            
        latents = self.vae.encode(edited_pixel_values).latent_dist.sample()
        latents = latents * self.vae.config.scaling_factor

        # Add noise
        noise = torch.randn_like(latents)
        bsz = latents.shape[0]
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (bsz,)).to(latents.device).long()
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
        # noisy_latents shape: (B, 4, H, W)

        # -------------------------------------------------------
        # 2. Prepare Reference Latents (IP2P Condition)
        # -------------------------------------------------------
        # As per requirement: Use the last frame of the video as the source image condition for IP2P
        ref_image = original_pixel_values[:, -1, :, :, :] 
        with torch.no_grad():
            ref_latents = self.vae.encode(ref_image).latent_dist.mode()
        ref_latents = ref_latents * self.vae.config.scaling_factor
        # ref_latents shape: (B, 4, H, W)

        # -------------------------------------------------------
        # 3. Construct 8-channel Input (Concat)
        # -------------------------------------------------------
        # Core step: Concatenate Noisy (4) and Reference (4) to form (8)
        latent_model_input = torch.cat([noisy_latents, ref_latents], dim=1)
        # latent_model_input shape: (B, 8, H, W)

        # -------------------------------------------------------
        # 4. Prepare ControlNet Condition (Adapter Output)
        # -------------------------------------------------------
        b, f, c, h, w = original_pixel_values.shape
        pixel_values_flat = original_pixel_values.view(b * f, c, h, w)
        
        with torch.no_grad():
            video_latents_flat = self.vae.encode(pixel_values_flat).latent_dist.mode()
        
        video_latents = video_latents_flat.view(b, f, 4, video_latents_flat.shape[-2], video_latents_flat.shape[-1])
        
        # Adapter aggregates temporal information -> Output (B, 4, H, W)
        controlnet_cond = self.temporal_adapter(video_latents)

        # -------------------------------------------------------
        # 5. Forward Pass
        # -------------------------------------------------------
        
        # ControlNet receives 8-channel main input + 4-channel conditional input
        down_block_res_samples, mid_block_res_sample = self.controlnet(
            latent_model_input, # (B, 8, H, W)
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
            controlnet_cond=controlnet_cond, # (B, 4, H, W)
            return_dict=False,
        )

        # UNet receives 8-channel input + ControlNet residuals
        prediction = self.unet(
            latent_model_input, # (B, 8, H, W)
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
            down_block_additional_residuals=down_block_res_samples,
            mid_block_additional_residual=mid_block_res_sample,
            return_dict=False
        )[0]

        return prediction, noise
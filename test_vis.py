import os
import torch
import numpy as np
import textwrap
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric

# Import custom modules
from data import SSv2InstructPix2PixDataset, collate_fn
from model_control_v2 import IP2P_ControlNet
from utils_config import load_config


# ================= Helper Functions =================

def calculate_metrics(pred_pil, gt_pil):
    """
    Calculate PSNR and SSIM between prediction and ground truth.
    """
    pred_arr = np.array(pred_pil)
    gt_arr = np.array(gt_pil)

    # Simple safety check for shape mismatch
    if pred_arr.shape != gt_arr.shape:
        return 0.0, 0.0

    score_psnr = psnr_metric(gt_arr, pred_arr, data_range=255)
    score_ssim = ssim_metric(gt_arr, pred_arr, channel_axis=-1, data_range=255)
    return score_psnr, score_ssim


def tensor_to_pil(tensor):
    """
    Convert PyTorch tensor to PIL Image (Denormalize [-1, 1] -> [0, 255]).
    """
    image = tensor.cpu().permute(1, 2, 0).numpy()
    image = (image + 1) / 2.0
    image = np.clip(image * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(image)


def save_visual_comparison(
        pred_pil, gt_pil, input_pil,
        prompt, psnr_val, ssim_val,
        save_path
):
    """
    Stitches images and adds a footer with: Labels, PSNR/SSIM metrics, and the Prompt text.
    """
    w, h = pred_pil.size

    # 1. Prepare Fonts (Try loading system fonts, fallback to default)
    try:
        # Common Linux/Windows font paths
        font_path = "arial.ttf"
        if not os.path.exists(font_path):
            font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

        # If specific font not found, this might throw an error, caught below
        font = ImageFont.truetype(font_path, 12)
        font_bold = ImageFont.truetype(font_path, 12)
    except:
        font = ImageFont.load_default()
        font_bold = font

    # 2. Define Text Content
    label_text_1 = "Input (Last Frame)"
    label_text_2 = "Prediction"
    label_text_3 = "Target (GT)"
    metrics_text = f"PSNR: {psnr_val:.2f} | SSIM: {ssim_val:.4f}"

    # Wrap text for the prompt (approx 40 chars per line based on image width)
    # Adjust 'width' if your resolution changes significantly
    wrapper = textwrap.TextWrapper(width=int(w * 3 / 6))
    prompt_lines = wrapper.wrap(text=f"Prompt: {prompt}")

    # 3. Calculate Canvas Height
    # Image Height + Labels + Metrics + Prompt Lines * Line Height + Padding
    line_height = 15
    footer_height = line_height * (2 + len(prompt_lines)) + 30

    total_width = w * 3
    total_height = h + footer_height

    # 4. Create Canvas (White Background)
    combined = Image.new("RGB", (total_width, total_height), (255, 255, 255))
    draw = ImageDraw.Draw(combined)

    # 5. Paste Images
    combined.paste(input_pil, (0, 0))
    combined.paste(pred_pil, (w, 0))
    combined.paste(gt_pil, (w * 2, 0))

    # 6. Draw Text

    # A. Labels below images (Centered)
    def draw_centered_text(text, x_center, y, draw_obj):
        bbox = draw_obj.textbbox((0, 0), text, font=font)
        text_w = bbox[2] - bbox[0]
        draw_obj.text((x_center - text_w / 2, y), text, fill=(0, 0, 0), font=font)

    text_y_start = h + 5
    draw_centered_text(label_text_1, w // 2, text_y_start, draw)
    draw_centered_text(label_text_2, w + w // 2, text_y_start, draw)
    draw_centered_text(label_text_3, w * 2 + w // 2, text_y_start, draw)

    # B. Metrics (Red color for emphasis)
    metrics_y = text_y_start + line_height + 5
    draw.text((10, metrics_y), metrics_text, fill=(255, 0, 0), font=font_bold)

    # C. Prompt (Black color, multi-line)
    prompt_y = metrics_y + line_height + 5
    for line in prompt_lines:
        draw.text((10, prompt_y), line, fill=(0, 0, 0), font=font)
        prompt_y += line_height

    # 7. Save
    combined.save(save_path)


# ================= Main Execution =================

def main():
    # 1. Load Configuration
    cfg = load_config("config.yaml")
    device = torch.device(cfg["device"])

    # Construct Paths
    checkpoint_dir = os.path.join(cfg["experiment_dir"], cfg["test"]["checkpoint_folder"])
    vis_output_dir = os.path.join(cfg["output_dir"], f"evaluation_vis_{cfg['task_name']}")
    os.makedirs(vis_output_dir, exist_ok=True)

    print(f"[INFO] Task: {cfg['task_name']}")
    print(f"[INFO] Loading Checkpoint: {checkpoint_dir}")
    print(f"[INFO] Output Directory: {vis_output_dir}")

    # 2. Initialize Model
    print("[INFO] Initializing ControlNet Model (8-Channel IP2P Mode)...")
    model = IP2P_ControlNet(
        pretrained_model_dir=cfg["base_model_path"],
        device=device,
        num_input_frames=cfg["num_input_frames"]
    )

    # 3. Load Weights
    # A. Temporal Adapter
    adapter_path = os.path.join(checkpoint_dir, "temporal_adapter.pth")
    if os.path.exists(adapter_path):
        model.temporal_adapter.load_state_dict(torch.load(adapter_path, map_location=device))
        print("  - Temporal Adapter loaded.")
    else:
        print(f"  [WARNING] Adapter weight not found at {adapter_path}!")

    # B. ControlNet
    cn_path = os.path.join(checkpoint_dir, "controlnet.pth")
    if os.path.exists(cn_path):
        model.controlnet.load_state_dict(torch.load(cn_path, map_location=device))
        print("  - ControlNet weights loaded.")
    else:
        try:
            from diffusers import ControlNetModel
            model.controlnet = ControlNetModel.from_pretrained(checkpoint_dir, subfolder="controlnet")
            print("  - ControlNet loaded via from_pretrained.")
        except:
            print(f"  [WARNING] ControlNet weight not found at {cn_path}!")

    model.to(device)
    model.eval()

    # 4. Load Data
    test_dataset = SSv2InstructPix2PixDataset(
        metadata_csv=cfg["test_csv_path"],
        resolution=cfg["resolution"],
        datatype="test",
        task_filter=cfg["task_name"],
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg["test"]["batch_size"],
        shuffle=False,
        collate_fn=collate_fn
    )

    psnr_list = []
    ssim_list = []

    print(f"[INFO] Starting Inference & Visualization...")

    for i, batch in enumerate(tqdm(test_loader)):
        # Optional: Limit for debugging
        # if i >= 10: break

        # Prepare Data
        history_frames = batch["original_pixel_values"].to(device)  # (B, F, 3, H, W)
        gt_tensor = batch["edited_pixel_values"][0]  # (3, H, W)
        prompt = batch["input_text"][0]

        with torch.no_grad(), torch.autocast(device.type):

            # =========================================================
            # Step A: Text Encoding (CFG)
            # =========================================================
            text_input = model.tokenizer([prompt], padding="max_length", max_length=77, truncation=True,
                                         return_tensors="pt")
            text_embeddings = model.text_encoder(text_input.input_ids.to(device))[0]

            uncond_input = model.tokenizer([""], padding="max_length", max_length=77, truncation=True,
                                           return_tensors="pt")
            uncond_embeddings = model.text_encoder(uncond_input.input_ids.to(device))[0]

            prompt_embeds = torch.cat([uncond_embeddings, text_embeddings])

            # =========================================================
            # Step B: IP2P Reference Latents
            # =========================================================
            ref_image = history_frames[:, -1, :, :, :]
            ref_latents = model.vae.encode(ref_image).latent_dist.mode()
            ref_latents = ref_latents * model.vae.config.scaling_factor
            ref_latents_repeated = torch.cat([ref_latents] * 2)

            # =========================================================
            # Step C: ControlNet Condition
            # =========================================================
            b, f, c, h, w = history_frames.shape
            pixel_values_flat = history_frames.view(b * f, c, h, w)

            video_latents = model.vae.encode(pixel_values_flat).latent_dist.mode()
            video_latents = video_latents.view(b, f, 4, video_latents.shape[-2], video_latents.shape[-1])

            controlnet_cond = model.temporal_adapter(video_latents)
            controlnet_cond_repeated = torch.cat([controlnet_cond] * 2)

            # =========================================================
            # Step D: Denoising Loop
            # =========================================================
            latents = torch.randn_like(ref_latents)
            model.noise_scheduler.set_timesteps(cfg["test"]["num_inference_steps"])

            for t in model.noise_scheduler.timesteps:
                latent_model_input = torch.cat([latents] * 2)
                latent_model_input = model.noise_scheduler.scale_model_input(latent_model_input, t)

                # Construct 8-Channel Input
                combined_input = torch.cat([latent_model_input, ref_latents_repeated], dim=1)

                # ControlNet Forward
                down_block_res_samples, mid_block_res_sample = model.controlnet(
                    combined_input,
                    t,
                    encoder_hidden_states=prompt_embeds,
                    controlnet_cond=controlnet_cond_repeated,
                    return_dict=False
                )

                # ControlNet Scale
                cn_scale = cfg["test"]["controlnet_scale"]
                if cn_scale != 1.0:
                    down_block_res_samples = [res * cn_scale for res in down_block_res_samples]
                    mid_block_res_sample *= cn_scale

                # UNet Forward
                noise_pred = model.unet(
                    combined_input,
                    t,
                    encoder_hidden_states=prompt_embeds,
                    down_block_additional_residuals=down_block_res_samples,
                    mid_block_additional_residual=mid_block_res_sample,
                    return_dict=False
                )[0]

                # Guidance
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + cfg["test"]["guidance_scale"] * (noise_pred_text - noise_pred_uncond)

                # Step
                latents = model.noise_scheduler.step(noise_pred, t, latents).prev_sample

            # =========================================================
            # Step E: Decode
            # =========================================================
            latents = 1 / model.vae.config.scaling_factor * latents
            image = model.vae.decode(latents).sample

        # === Post-processing & Visualization ===
        pred_pil = tensor_to_pil(image[0])
        gt_pil = tensor_to_pil(gt_tensor)
        input_last_pil = tensor_to_pil(history_frames[0][-1])

        if pred_pil.size != gt_pil.size:
            pred_pil = pred_pil.resize(gt_pil.size)

        psnr_val, ssim_val = calculate_metrics(pred_pil, gt_pil)
        psnr_list.append(psnr_val)
        ssim_list.append(ssim_val)

        # Save Visual Comparison periodically (or always if i is small)
        if i % 10 == 0:
            save_name = f"sample_{i}_psnr_{psnr_val:.2f}_ssim_{ssim_val:.2f}.jpg"
            save_path = os.path.join(vis_output_dir, save_name)

            save_visual_comparison(
                pred_pil=pred_pil,
                gt_pil=gt_pil,
                input_pil=input_last_pil,
                prompt=prompt,
                psnr_val=psnr_val,
                ssim_val=ssim_val,
                save_path=save_path
            )

    # Print Final Statistics
    if len(psnr_list) > 0:
        print(f"\n[FINAL RESULTS] Task: {cfg['task_name']}")
        print(f"Total Samples: {len(psnr_list)}")
        print(f"Average PSNR: {np.mean(psnr_list):.4f}")
        print(f"Average SSIM: {np.mean(ssim_list):.4f}")


if __name__ == "__main__":
    main()
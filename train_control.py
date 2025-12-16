import os
import time
import datetime
import json
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
from torch.utils.data import DataLoader, random_split, Subset
from torch.optim import AdamW
from peft import LoraConfig, get_peft_model
from peft.utils import set_peft_model_state_dict
from diffusers.optimization import get_scheduler

# Import custom modules
from data import SSv2InstructPix2PixDataset
from model_control_v2 import IP2P_ControlNet
from utils_config import load_config  # Import the configuration loader


# ================= Helper Functions =================

def collate_fn(batch):
    """
    Custom collate function to stack tensors in the batch.
    """
    original_pixel_values = torch.stack([item["original_pixel_values"] for item in batch])
    edited_pixel_values = torch.stack([item["edited_pixel_values"] for item in batch])
    input_text = [item["input_text"] for item in batch]
    return {
        "original_pixel_values": original_pixel_values,
        "edited_pixel_values": edited_pixel_values,
        "input_text": input_text,
    }


def get_dataloader(cfg):
    """
    Creates Train and Validation DataLoaders based on the configuration.
    """
    dataset = SSv2InstructPix2PixDataset(
        metadata_csv=cfg["train_csv_path"],
        resolution=cfg["resolution"],
        task_filter=cfg["task_name"],
        datatype="train"
    )

    # Optional: Limit dataset size for debugging
    max_samples = cfg["train"]["max_train_samples"]
    if max_samples is not None and max_samples < len(dataset):
        dataset = Subset(dataset, range(max_samples))
        print(f"[INFO] Dataset limited to first {max_samples} samples.")

    # 90% Train, 10% Validation split
    train_size = int(len(dataset) * 0.9)
    if train_size == len(dataset) and len(dataset) > 1:
        train_size -= 1
    val_size = len(dataset) - train_size

    print(f"[INFO] Dataset Split: Train {train_size}, Val {val_size}")
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_set,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["train"]["num_workers"],
        collate_fn=collate_fn,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_set,
        batch_size=1,  # Validation is usually done one by one for visualization
        shuffle=False,
        num_workers=cfg["train"]["num_workers"],
        collate_fn=collate_fn,
        pin_memory=True
    )
    return train_loader, val_loader


def tensor_to_pil(tensor):
    """
    Convert a PyTorch tensor to a PIL Image.
    """
    image = tensor.cpu().permute(1, 2, 0).float().numpy()
    image = (image * 0.5 + 0.5).clip(0, 1)  # Denormalize
    image = (image * 255).astype(np.uint8)
    if image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)
    return Image.fromarray(image)


def get_latest_checkpoint(output_dir):
    """
    Finds the latest checkpoint folder in the output directory.
    """
    if not os.path.exists(output_dir): return None, 0
    checkpoints = [d for d in os.listdir(output_dir) if
                   d.startswith("checkpoint_epoch_") and os.path.isdir(os.path.join(output_dir, d))]
    if not checkpoints: return None, 0
    try:
        checkpoints.sort(key=lambda x: int(x.split("_")[-1]))
        latest_dir = checkpoints[-1]
        latest_epoch = int(latest_dir.split("_")[-1])
        return os.path.join(output_dir, latest_dir), latest_epoch
    except:
        return None, 0


def plot_loss_curves(train_losses, val_losses, output_dir, task_name):
    """
    Plots and saves training and validation loss curves.
    """
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label='Train Loss', color='blue', marker='o', markersize=3)
    plt.plot(epochs, val_losses, label='Validation Loss', color='orange', marker='x', markersize=3)

    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True, alpha=0.3)

    fig_name = f"loss_curve_{task_name}.png"
    save_path = os.path.join(output_dir, fig_name)
    plt.savefig(save_path)
    plt.close()


# ================= Validation Logic (Inference during Training) =================

@torch.no_grad()
def log_validation(model, val_loader, device, epoch, output_dir):
    print(f"\n[Validation] Generating samples for Epoch {epoch}...")
    save_dir = os.path.join(output_dir, f"val_epoch_{epoch}")
    os.makedirs(save_dir, exist_ok=True)

    model.eval()
    try:
        batch = next(iter(val_loader))
    except StopIteration:
        print("[Validation] Val loader empty!")
        return

    # 1. Prepare Data
    history_frames = batch["original_pixel_values"].to(device)  # (B, F, 3, H, W)
    gt_target = batch["edited_pixel_values"].to(device)  # (B, 1, 3, H, W) or (B, 3, H, W)

    # Take the single frame ground truth
    if gt_target.ndim == 5:
        gt_target = gt_target[:, -1, :, :, :]

    prompts = batch["input_text"]
    num_samples = min(4, len(prompts))

    # Subset for visualization
    history_frames = history_frames[:num_samples]
    gt_target = gt_target[:num_samples]
    prompts = prompts[:num_samples]

    # 2. Text Encoding (CFG: Uncond + Cond)
    text_inputs = model.tokenizer(prompts, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
    text_embeddings = model.text_encoder(text_inputs.input_ids.to(device))[0]

    uncond_input = model.tokenizer([""] * num_samples, padding="max_length", max_length=77, truncation=True,
                                   return_tensors="pt")
    uncond_embeddings = model.text_encoder(uncond_input.input_ids.to(device))[0]

    # Text Embeds: [Uncond, Cond]
    prompt_embeds = torch.cat([uncond_embeddings, text_embeddings])

    # 3. Prepare IP2P Reference Image Latents (Constructing 8-channel input)
    # Use the last frame of the history sequence as reference
    ref_frames = history_frames[:, -1, :, :, :]
    ref_latents = model.vae.encode(ref_frames).latent_dist.mode()
    ref_latents = ref_latents * model.vae.config.scaling_factor

    # CFG: Repeat reference latents -> (2*B, 4, H, W)
    ref_latents_repeated = torch.cat([ref_latents] * 2)

    # 4. Prepare Adapter Condition (ControlNet Condition)
    b, f, c, h, w = history_frames.shape
    pixel_values_flat = history_frames.view(b * f, c, h, w)

    video_latents = model.vae.encode(pixel_values_flat).latent_dist.mode()
    video_latents = video_latents.view(b, f, 4, video_latents.shape[-2], video_latents.shape[-1])

    # Adapter Forward -> (B, 4, H, W)
    adapter_cond = model.temporal_adapter(video_latents)

    # CFG: Repeat adapter condition -> (2*B, 4, H, W)
    adapter_cond_repeated = torch.cat([adapter_cond] * 2)

    # 5. Initialize Random Noise Latents
    latents = torch.randn_like(ref_latents)  # (B, 4, H, W)
    model.noise_scheduler.set_timesteps(20)  # Inference steps

    # 6. Denoising Loop
    for t in model.noise_scheduler.timesteps:
        # A. Expand Latents for CFG -> (2*B, 4, H, W)
        latent_model_input = torch.cat([latents] * 2)
        latent_model_input = model.noise_scheduler.scale_model_input(latent_model_input, t)

        # B. [CORE] Construct 8-Channel Input
        # Model Input = Concat(Noisy Latents, Reference Latents)
        # Shape: (2*B, 8, H, W)
        combined_input = torch.cat([latent_model_input, ref_latents_repeated], dim=1)

        # C. ControlNet Forward
        # ControlNet accepts 8-channel input + Adapter Condition
        down_block_res_samples, mid_block_res_sample = model.controlnet(
            combined_input,
            t,
            encoder_hidden_states=prompt_embeds,
            controlnet_cond=adapter_cond_repeated,
            return_dict=False
        )

        # D. UNet Forward
        # UNet accepts 8-channel input + Residuals from ControlNet
        noise_pred = model.unet(
            combined_input,
            t,
            encoder_hidden_states=prompt_embeds,
            down_block_additional_residuals=down_block_res_samples,
            mid_block_additional_residual=mid_block_res_sample,
            return_dict=False
        )[0]

        # E. CFG Guidance
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        # 7.5 is the standard guidance scale
        noise_pred = noise_pred_uncond + 7.5 * (noise_pred_text - noise_pred_uncond)

        # F. Step
        latents = model.noise_scheduler.step(noise_pred, t, latents).prev_sample

    # 7. Decode and Save
    latents = 1 / model.vae.config.scaling_factor * latents
    image = model.vae.decode(latents).sample

    for i in range(num_samples):
        pred_pil = tensor_to_pil(image[i])
        gt_pil = tensor_to_pil(gt_target[i])
        # Display the last input frame as reference
        input_last_frame_pil = tensor_to_pil(history_frames[i][-1])

        w, h = pred_pil.size
        # Stitch images: [Input(Last Frame)] - [Prediction] - [Ground Truth]
        combined = Image.new("RGB", (w * 3, h))
        combined.paste(input_last_frame_pil, (0, 0))
        combined.paste(pred_pil, (w, 0))
        combined.paste(gt_pil, (w * 2, 0))

        save_path = os.path.join(save_dir, f"epoch_{epoch}_sample_{i}.jpg")
        combined.save(save_path)

    print(f"[Validation] Saved {num_samples} samples to {save_dir}")

    # Switch back to training mode
    model.train()


# ================= Main Execution =================
if __name__ == "__main__":
    # 1. Load Configuration
    cfg = load_config("config.yaml")

    device = cfg["device"]
    output_dir = cfg["experiment_dir"]
    epoch_num = cfg["train"]["epochs"]

    print(f"[INFO] Project: {cfg['project_name']}")
    print(f"[INFO] Task: {cfg['task_name']} | Resolution: {cfg['resolution']}")
    print(f"[INFO] Output Directory: {output_dir}")

    # 2. DataLoaders
    train_loader, val_loader = get_dataloader(cfg)

    # 3. Model Initialization
    print("[INFO] Initializing Model Structure (ControlNet Mode)...")
    model = IP2P_ControlNet(
        pretrained_model_dir=cfg["base_model_path"],
        device=device,
        num_input_frames=cfg["num_input_frames"]
    )

    # 4. LoRA Configuration (Applies only to UNet; ControlNet is fully fine-tuned)
    lora_config = LoraConfig(
        r=cfg["train"]["lora_rank"],
        lora_alpha=cfg["train"]["lora_alpha"],
        target_modules=cfg["train"]["lora_target_modules"],
        init_lora_weights="gaussian"
    )
    model.unet = get_peft_model(model.unet, lora_config)
    model.to(device)

    # 5. Training State Setup
    train_loss_history = []
    val_loss_history = []

    start_epoch = 1
    latest_ckpt_path, latest_epoch = get_latest_checkpoint(output_dir)

    # 6. Checkpoint Loading (Resume Logic)
    if latest_ckpt_path:
        print(f"\n[INFO] Found checkpoint at: {latest_ckpt_path}")
        print(f"[INFO] Resuming training from Epoch {latest_epoch + 1}...")

        # A. Load Temporal Adapter
        adapter_path = os.path.join(latest_ckpt_path, "temporal_adapter.pth")
        if os.path.exists(adapter_path):
            model.temporal_adapter.load_state_dict(torch.load(adapter_path, map_location=device))

        # B. Load ControlNet (Crucial)
        cn_path = os.path.join(latest_ckpt_path, "controlnet.pth")
        if os.path.exists(cn_path):
            model.controlnet.load_state_dict(torch.load(cn_path, map_location=device))
        else:
            print("[WARN] ControlNet checkpoint not found! Training from scratch (partial).")

        # C. Load UNet LoRA
        lora_path = os.path.join(latest_ckpt_path, "unet_lora", "adapter_model.bin")
        if os.path.exists(lora_path):
            set_peft_model_state_dict(model.unet, torch.load(lora_path, map_location=device))

        # D. Load Loss History
        loss_history_path = os.path.join(latest_ckpt_path, "loss_history.json")
        if os.path.exists(loss_history_path):
            try:
                with open(loss_history_path, "r") as f:
                    history_data = json.load(f)
                    train_loss_history = history_data.get("train", [])
                    val_loss_history = history_data.get("val", [])
            except Exception as e:
                print(f"  - [WARN] Failed to load loss history: {e}")

        start_epoch = latest_epoch + 1
    else:
        print("\n[INFO] No checkpoint found. Starting from scratch.")

    # 7. Optimizer Setup
    # Optimize ControlNet and Adapter params.
    # Optional: Add model.unet.parameters() if you want to update LoRA weights (usually kept fixed or low LR).
    params_to_optimize = list(model.controlnet.parameters()) + list(model.temporal_adapter.parameters())
    # params_to_optimize += list(model.unet.parameters()) # Uncomment if training LoRA simultaneously

    optimizer = AdamW(params_to_optimize, lr=float(cfg["train"]["learning_rate"]))

    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=cfg["train"]["lr_warmup_steps"],
        num_training_steps=len(train_loader) * epoch_num
    )

    # 8. Training Loop
    if start_epoch > epoch_num:
        print(f"[INFO] Training already completed.")
        plot_loss_curves(train_loss_history, val_loss_history, output_dir, cfg["task_name"])
    else:
        print(f"[INFO] Start Training from Epoch {start_epoch}...")

        for epoch in range(start_epoch, epoch_num + 1):
            epoch_start_time = time.time()
            model.train()
            train_loss = 0.0

            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{epoch_num} [Train]")
            for batch in progress_bar:
                batch_gpu = {
                    "original_pixel_values": batch["original_pixel_values"].to(device),
                    "edited_pixel_values": batch["edited_pixel_values"].to(device),
                    "input_text": batch["input_text"],
                }

                # Forward Pass
                prediction, target = model(batch_gpu)

                # Loss Calculation
                loss = F.mse_loss(prediction.float(), target.float(), reduction="mean")

                # Backward Pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params_to_optimize, 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

                train_loss += loss.item()
                progress_bar.set_postfix({"loss": loss.item()})

            avg_train_loss = train_loss / len(train_loader)

            # Validation Loop
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for i, batch in enumerate(val_loader):
                    if i >= 50: break  # Limit validation batches to save time
                    batch_gpu = {
                        "original_pixel_values": batch["original_pixel_values"].to(device),
                        "edited_pixel_values": batch["edited_pixel_values"].to(device),
                        "input_text": batch["input_text"]
                    }
                    prediction, target = model(batch_gpu)
                    loss = F.mse_loss(prediction.float(), target.float(), reduction="mean")
                    val_loss += loss.item()
            avg_val_loss = val_loss / min(len(val_loader), 50)

            # Record and Plot
            train_loss_history.append(avg_train_loss)
            val_loss_history.append(avg_val_loss)
            plot_loss_curves(train_loss_history, val_loss_history, output_dir, cfg["task_name"])

            epoch_end_time = time.time()
            duration = str(datetime.timedelta(seconds=int(epoch_end_time - epoch_start_time)))
            print(
                f"\n[Epoch {epoch}] Time: {duration} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

            # Save Checkpoint
            if epoch % cfg["train"]["checkpoint_interval"] == 0:
                # Run visual validation
                log_validation(model, val_loader, device, epoch, output_dir)

                save_path = os.path.join(output_dir, f"checkpoint_epoch_{epoch}")
                os.makedirs(save_path, exist_ok=True)

                # 1. Save UNet LoRA
                model.unet.save_pretrained(os.path.join(save_path, "unet_lora"))
                # 2. Save Temporal Adapter
                torch.save(model.temporal_adapter.state_dict(), os.path.join(save_path, "temporal_adapter.pth"))
                # 3. Save ControlNet
                torch.save(model.controlnet.state_dict(), os.path.join(save_path, "controlnet.pth"))

                # Save loss history
                with open(os.path.join(save_path, "loss_history.json"), "w") as f:
                    json.dump({"train": train_loss_history, "val": val_loss_history}, f)

                print(f"[INFO] Checkpoint saved to {save_path}")

    print(f"\n[INFO] Training finished.")
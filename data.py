import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import numpy as np
import pandas as pd
import os
import json

class SSv2InstructPix2PixDataset(Dataset):
    def __init__(self, metadata_csv, resolution=256, task_filter=None, datatype="train"):
        """
        metadata_csv : Path to the CSV file
        resolution : Output image resolution (e.g., 96 or 256)
        task_filter : Task filter (e.g., "move_object")
        datatype : "train" or "test"
        """
        self.resolution = resolution
        self.datatype = datatype.lower()
        
        # 1. Path handling
        # Assume CSV is located at: ./processed_dataset/metadata_train.csv
        # Images are located at:    ./processed_dataset/train/task_name/...
        base_dir = os.path.dirname(metadata_csv)
        self.root_dir = os.path.join(base_dir, self.datatype) 

        # Read CSV
        self.df = pd.read_csv(metadata_csv)

        # 2. Task filtering
        if task_filter is not None:
            # Filtering logic: Check if the JSON string or target path contains the task name
            # Since the path includes the task folder name, checking the 'edited_image' column is sufficient
            self.df = self.df[self.df['edited_image'].str.contains(task_filter)]
            self.df = self.df.reset_index(drop=True)
            print(f"[INFO] Mode: {self.datatype.upper()} | Filter: '{task_filter}' | Loaded: {len(self.df)} samples")
        else:
            print(f"[INFO] Mode: {self.datatype.upper()} | Filter: None | Loaded: {len(self.df)} samples")

        # 3. Define Transforms
        # Note: Here we handle a Tensor (C, H, W), where C = (Frames+1)*3
        # PyTorch's transforms.Resize and Crop support arbitrary channel counts,
        # as long as the layout is [Channel, Height, Width].
        if self.datatype == "train":
            self.transforms = transforms.Compose([
                # Training: Resize slightly larger first, then random crop to increase data diversity
                transforms.Resize(resolution + 10, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
                transforms.RandomCrop(resolution),
            ])
        else:
            self.transforms = transforms.Compose([
                # Testing: Deterministic resizing and center cropping
                transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
                transforms.CenterCrop(resolution),
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text_prompt = row['prompt']
        
        # --- A. Load Target Image (Target / Frame T) ---
        target_path = os.path.join(self.root_dir, row['edited_image'])
        target_image = Image.open(target_path).convert("RGB")
        target_np = np.array(target_image) # (H, W, 3)

        # --- B. Load History Image Sequence (History / Frames T-N to T-1) ---
        history_paths = json.loads(row['history_images']) # Parse JSON list
        history_np_list = []
        
        for rel_path in history_paths:
            full_path = os.path.join(self.root_dir, rel_path)
            img = Image.open(full_path).convert("RGB")
            history_np_list.append(np.array(img)) # Each is (H, W, 3)

        # --- C. Stacking & Preprocessing ---
        # We need to apply the exact same Transform to all frames (Crop position must be consistent)
        # Strategy: Concatenate History and Target along the Channel dimension -> (H, W, (N+1)*3)
        
        # 1. List merge: [Hist_1, Hist_2, ..., Hist_N, Target]
        all_frames_np = history_np_list + [target_np]
        
        # 2. Numpy concatenation (Axis 2 is channel)
        # Result shape: (H, W, Total_Channels)
        concat_np = np.concatenate(all_frames_np, axis=2)
        
        # 3. Convert to Tensor and normalize
        # [0, 255] -> [-1, 1]
        # (H, W, C) -> (C, H, W)
        concat_tensor = torch.tensor(concat_np, dtype=torch.float32).permute(2, 0, 1)
        concat_tensor = concat_tensor / 127.5 - 1.0

        # --- D. Apply Transforms ---
        # This step applies uniform Resize and Crop to all channels
        concat_tensor = self.transforms(concat_tensor)

        # --- E. Splitting ---
        # Current concat_tensor shape is [C_total, H, W]
        # The last 3 channels are Target, the preceding ones are History
        
        # Slice Target
        target_tensor = concat_tensor[-3:, :, :] # (3, H, W)
        
        # Slice History
        history_flattened = concat_tensor[:-3, :, :] # (N*3, H, W)
        
        # Reshape History
        # Model usually expects: (Num_Frames, 3, H, W)
        num_frames = len(history_paths)
        history_tensor = history_flattened.view(num_frames, 3, self.resolution, self.resolution)

        return {
            "original_pixel_values": history_tensor, # Shape: [20, 3, 96, 96]
            "edited_pixel_values": target_tensor,    # Shape: [3, 96, 96]
            "input_text": text_prompt,
            # "progress": 0.0 # Removed
        }

# Collate Function to be used with the dataset
def collate_fn(batch):
    # Stack history: (Batch, Frames, 3, H, W)
    original_pixel_values = torch.stack([item["original_pixel_values"] for item in batch])
    # Stack target: (Batch, 3, H, W)
    edited_pixel_values = torch.stack([item["edited_pixel_values"] for item in batch])
    
    input_text = [item["input_text"] for item in batch]
    
    return {
        "original_pixel_values": original_pixel_values,
        "edited_pixel_values": edited_pixel_values,
        "input_text": input_text,
    }
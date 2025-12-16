import os
import json
import numpy as np
from decord import VideoReader
from PIL import Image
import pandas as pd

# ================= Configuration =================
JSON_PATH = "selected_samples_train_test_small.json"
VIDEO_DIR = "D:/course/deeplearning/output_small"
OUTPUT_DIR = "./processed_dataset_history_20_predict_21" # Modify output directory

IMAGE_SIZE = (128, 128)

# [Parameter Configuration]
SAMPLE_STRIDE = 1      # Sampling stride (Take a sample every N frames)
PREDICT_OFFSET = 1     # Prediction offset: 1 means the frame immediately following the history (Frame 21)
HISTORY_LEN = 20       # History length: 20 frames
# =======================================

def process_split(split_name, samples_dict):
    metadata_rows = []
    total_videos = len(samples_dict)
    processed_count = 0

    for sample_key, item in samples_dict.items():
        vid_id = item["id"]
        task = item["task"]
        text_prompt = item["original_label"]

        # Directory structure
        base_output_path = os.path.join(OUTPUT_DIR, split_name, task)
        target_dir = os.path.join(base_output_path, "target_images")  # Prediction target (Frame 21)
        history_dir = os.path.join(base_output_path, "history_images") # History sequence (First 20 frames)
        
        os.makedirs(target_dir, exist_ok=True)
        os.makedirs(history_dir, exist_ok=True)

        video_path = os.path.join(VIDEO_DIR, split_name, task, f"{vid_id}.webm")
        
        if not os.path.exists(video_path):
            continue

        try:
            vr = VideoReader(video_path, num_threads=1)
            total_frames = len(vr)

            # Check length: Must have at least 20 (History) + 1 (Target) = 21 frames
            if total_frames < HISTORY_LEN + PREDICT_OFFSET:
                continue

            # ================= Sliding Window =================
            # start_idx is the index of the last frame in the history sequence
            # E.g., for 20 history frames, indices are 0~19, so inp_idx starts at 19
            start_idx = HISTORY_LEN - 1
            
            # End condition: inp_idx + offset cannot exceed total frames
            for inp_idx in range(start_idx, total_frames - PREDICT_OFFSET, SAMPLE_STRIDE):
                
                tgt_idx = inp_idx + PREDICT_OFFSET # Frame 21
                
                # Determine history frame index list (inp_idx - 19 to inp_idx)
                hist_start_idx = inp_idx - (HISTORY_LEN - 1)
                history_indices = list(range(hist_start_idx, inp_idx + 1)) 
                
                # Read all at once (20 history frames + 1 target frame)
                all_indices = history_indices + [tgt_idx]
                frames_batch = vr.get_batch(all_indices).asnumpy()
                
                history_imgs_np = frames_batch[:-1] # First 20 frames
                target_img_np = frames_batch[-1]    # Last 1 frame (GT)

                # 1. Save Target (GT)
                target_pil = Image.fromarray(target_img_np).resize(IMAGE_SIZE)
                target_filename = f"target_{vid_id}_{tgt_idx}.jpg"
                target_rel_path = f"{task}/target_images/{target_filename}"
                target_pil.save(os.path.join(target_dir, target_filename))

                # 2. Save History (Sequence)
                history_paths_list = []
                for i, frame_np in enumerate(history_imgs_np):
                    # Naming convention adds sequence index for sorting
                    hist_pil = Image.fromarray(frame_np).resize(IMAGE_SIZE)
                    # Naming here: sample_point_inp_idx_seq_pos_i
                    hist_filename = f"hist_{vid_id}_{inp_idx}_seq_{i:02d}.jpg"
                    hist_save_path = os.path.join(history_dir, hist_filename)
                    hist_pil.save(hist_save_path)
                    
                    # Store in list (relative path)
                    history_paths_list.append(f"{task}/history_images/{hist_filename}")

                # 3. Add to metadata
                # Note: 'input_image' field is not needed separately as 'history_images' contains all inputs
                metadata_rows.append({
                    "prompt": text_prompt,
                    "edited_image": target_rel_path, # Training target
                    "history_images": json.dumps(history_paths_list) # List of 20 frame paths
                })
            # ============================================

        except Exception as e:
            print(f"Error {vid_id}: {e}")
            continue
        
        processed_count += 1
        if processed_count % 50 == 0:
            print(f"[{split_name}] Processed {processed_count}/{total_videos}...")

    # Save CSV
    csv_path = os.path.join(OUTPUT_DIR, f"metadata_{split_name}.csv")
    pd.DataFrame(metadata_rows).to_csv(csv_path, index=False)
    print(f"[{split_name}] Done. Total samples: {len(metadata_rows)}")

def main():
    if not os.path.exists(JSON_PATH): return
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        all_data = json.load(f)

    for split in ["train", "test"]:
        if split in all_data:
            process_split(split, all_data[split])

if __name__ == "__main__":
    main()
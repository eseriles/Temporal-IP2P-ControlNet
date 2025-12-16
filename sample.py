import json
import random
from collections import defaultdict

# ----------------------- File Paths -----------------------
FILE_A_PATH = 'D://download//20bn-something-something-download-package-labels//labels//train.json'
FILE_B_PATH = 'D://download//20bn-something-something-download-package-labels//labels//labels.json'
OUTPUT_JSON = "selected_samples_train_test_small.json"

# ----------------------- Load Mapping -----------------------
def load_template_id_map(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        mapping_data = json.load(f)
    id_to_template_name = {}
    for template_name, number_id in mapping_data.items():
        id_to_template_name[str(number_id)] = template_name.lower().replace('something', '[something]')
    return id_to_template_name

# ----------------------- Load Training Data -----------------------
def load_train_data(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

# ----------------------- Create Mapping from ID to Full Label -----------------------
def create_id_to_full_label_map(train_data):
    id_to_full_label = {}
    for item in train_data:
        id_to_full_label[item["id"]] = item["label"]
    return id_to_full_label

# ----------------------- Collect All Sample IDs by Class Category -----------------------
def collect_ids_by_class(train_data, target_template):
    return [item["id"] for item in train_data if item["template"].lower() == target_template]

# ----------------------- Main Logic -----------------------
def main():
    # 1. Load mapping from label ID to template name
    id_to_template_name = load_template_id_map(FILE_B_PATH)

    # 2. Load training file (train.json)
    train_data = load_train_data(FILE_A_PATH)
    
    # 3. Create mapping from video ID to 'label' in train.json
    video_id_to_full_label = create_id_to_full_label_map(train_data)

    # Define task requirements: (class_id, train_num, test_num)
    task_plan = {
        # "move_object": [("93", 250, 25), ("94", 250, 25), ("86", 250, 25), ("87", 250, 25)],
        # "drop_object": [("10", 250, 25), ("12", 250, 25), ("8", 250, 25), ("9", 250, 25)],
        # "cover_object": [("6", 400, 40), ("105", 400, 40), ("112", 400, 40)],
        "move_object": [("93", 50, 5), ("94", 50, 5)],
        "drop_object": [("10", 50, 5), ("12", 50, 5)],
        "cover_object": [("6", 100, 10)],
    }

    final_result = {"train": {}, "test": {}}
    sample_counter_train = 1
    sample_counter_test = 1
    used_ids = set()

    for task_name, class_reqs in task_plan.items():
        for class_id, train_num, test_num in class_reqs:
            true_template_name = id_to_template_name.get(class_id)
            if not true_template_name:
                continue

            all_ids = collect_ids_by_class(train_data, true_template_name)
            available_ids = [i for i in all_ids if i not in used_ids]

            # Sample training data
            if len(available_ids) < train_num:
                print(f"[WARNING] Task '{task_name}' Class {class_id} insufficient data for train_num={train_num}, actual {len(available_ids)}")
            train_selected = random.sample(available_ids, min(train_num, len(available_ids)))
            used_ids.update(train_selected)

            for vid in train_selected:
                key = f"sample_{sample_counter_train:04d}"
                final_result["train"][key] = {
                    "id": vid,
                    "task": task_name,
                    "class_id": class_id,
                    "original_label": video_id_to_full_label.get(vid, "N/A")
                }
                sample_counter_train += 1

            # Sample testing data
            remaining_ids = [i for i in available_ids if i not in train_selected]
            if len(remaining_ids) < test_num:
                print(f"[WARNING] Task '{task_name}' Class {class_id} insufficient data for test_num={test_num}, actual {len(remaining_ids)}")
            test_selected = random.sample(remaining_ids, min(test_num, len(remaining_ids)))
            used_ids.update(test_selected)

            for vid in test_selected:
                key = f"sample_{sample_counter_test:04d}"
                final_result["test"][key] = {
                    "id": vid,
                    "task": task_name,
                    "class_id": class_id,
                    "original_label": video_id_to_full_label.get(vid, "N/A")
                }
                sample_counter_test += 1

            print(f"Task '{task_name}' Class {class_id} extracted train {len(train_selected)} / test {len(test_selected)} samples")

    # Save to JSON
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(final_result, f, indent=4, ensure_ascii=False)

    print(f"\n🎉 Done! Total extracted train {sample_counter_train-1} / test {sample_counter_test-1} samples. Results saved to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
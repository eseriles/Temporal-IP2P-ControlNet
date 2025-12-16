import yaml
import os


def load_config(config_path="config.yaml"):
    """
    Load parameters from config.yaml and dynamically construct paths.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Dynamic path construction
    task = config["task_name"]
    res = config["resolution"]

    # Define specific experiment directory: ./experiments/drop_object_128
    exp_name = f"{task}_{res}"
    config["experiment_dir"] = os.path.join(config["output_dir"], exp_name)
    os.makedirs(config["experiment_dir"], exist_ok=True)

    # Construct absolute paths for CSV files
    data_root = config["processed_data_root"]
    config["train_csv_path"] = os.path.join(data_root, config["train_csv_name"])
    config["test_csv_path"] = os.path.join(data_root, config["test_csv_name"])

    return config
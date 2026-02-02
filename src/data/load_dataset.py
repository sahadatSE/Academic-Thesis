import os
import pandas as pd
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    abs_path = os.path.abspath(config_path)

    if not os.path.exists(abs_path):
        raise FileNotFoundError(
            f"config.yaml not found at: {abs_path}\n"
            f"Run commands from project root: E:\\AI-Shield"
        )

    with open(abs_path, "r", encoding="utf-8") as f:
        content = f.read()

    if not content.strip():
        raise ValueError(
            f"config.yaml is empty: {abs_path}\n"
            "Paste the full YAML config content and save it."
        )

    try:
        cfg = yaml.safe_load(content)
    except yaml.YAMLError as e:
        raise ValueError(
            "config.yaml has invalid YAML formatting.\n"
            f"File: {abs_path}\n"
            f"Error: {e}"
        )

    if cfg is None:
        raise ValueError(
            f"config.yaml parsed as None (likely invalid structure).\n"
            f"File: {abs_path}\n"
            "Replace config.yaml with the provided full file content."
        )

    return cfg


def load_dataset():
    cfg = load_config()

    if "paths" not in cfg or "data_raw" not in cfg["paths"]:
        raise KeyError("Missing 'paths.data_raw' in config.yaml")

    if "dataset" not in cfg:
        raise KeyError("Missing 'dataset' section in config.yaml")

    csv_path = cfg["paths"]["data_raw"]
    text_a = cfg["dataset"]["text_a"]
    text_b = cfg["dataset"]["text_b"]
    label = cfg["dataset"]["label"]

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset CSV not found at: {os.path.abspath(csv_path)}\n"
            "Place your CSV at that path OR update config.yaml -> paths.data_raw"
        )

    df = pd.read_csv(csv_path)

    missing_cols = [c for c in [text_a, text_b, label] if c not in df.columns]
    if missing_cols:
        raise ValueError(
            "Your CSV does not have the required columns.\n"
            f"Missing: {missing_cols}\n"
            f"Found columns: {list(df.columns)}\n\n"
            "Fix: update config.yaml -> dataset.text_a/text_b/label to match your CSV headers."
        )

    df = df[[text_a, text_b, label]].dropna()

    return df, text_a, text_b, label

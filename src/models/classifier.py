import os
import json
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)


def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_metrics(metrics: dict, out_path: str):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[OK] Metrics saved: {out_path}")


def plot_confusion_matrix(cm, out_path: str):
    plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks([0, 1], ["0", "1"])
    plt.yticks([0, 1], ["0", "1"])

    # Write counts on cells
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[OK] Confusion matrix saved: {out_path}")


def plot_score_distribution(df, score_col: str, label_col: str, out_path: str):
    plt.figure()
    df0 = df[df[label_col] == 0][score_col].values
    df1 = df[df[label_col] == 1][score_col].values

    plt.hist(df0, bins=30, alpha=0.6, label="Label 0")
    plt.hist(df1, bins=30, alpha=0.6, label="Label 1")
    plt.title("SBERT Cosine Similarity Distribution")
    plt.xlabel("Cosine similarity")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[OK] Score distribution plot saved: {out_path}")


def main():
    cfg = load_config()

    processed_dir = cfg["paths"]["data_processed"]
    outputs_dir = cfg["paths"]["outputs"]
    reports_dir = os.path.join(outputs_dir, "reports")
    models_dir = os.path.join(outputs_dir, "models")

    ensure_dir(reports_dir)
    ensure_dir(models_dir)

    data_path = os.path.join(processed_dir, "pairs_with_sbert.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Processed SBERT file not found: {os.path.abspath(data_path)}\n"
            "Run: python src/features/sbert_features.py"
        )

    df = pd.read_csv(data_path)

    label_col = cfg["dataset"]["label"]
    score_col = "sbert_cosine_similarity"

    if score_col not in df.columns:
        raise ValueError(f"Missing column '{score_col}' in processed file.")

    X = df[[score_col]].values
    y = df[label_col].values

    test_size = float(cfg["classifier"]["test_size"])
    seed = int(cfg["project"]["seed"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    # Logistic Regression baseline
    clf = LogisticRegression(max_iter=2000)
    clf.fit(X_train, y_train)

    # Predictions
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    metrics = {
        "n_total": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_size": test_size,
        "model": "logistic_regression",
        "features": [score_col],
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # Save outputs
    metrics_path = os.path.join(reports_dir, "baseline_logreg_metrics.json")
    save_metrics(metrics, metrics_path)

    cm_path = os.path.join(reports_dir, "baseline_confusion_matrix.png")
    plot_confusion_matrix(cm, cm_path)

    dist_path = os.path.join(reports_dir, "sbert_score_distribution.png")
    plot_score_distribution(df, score_col, label_col, dist_path)

    print("\n✅ BASELINE RESULTS")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()

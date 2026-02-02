import os
import json
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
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
    plt.title("Hybrid Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks([0, 1], ["0", "1"])
    plt.yticks([0, 1], ["0", "1"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[OK] Confusion matrix saved: {out_path}")


def plot_score_distribution(y_true, y_prob, out_path: str):
    plt.figure()
    p0 = y_prob[y_true == 0]
    p1 = y_prob[y_true == 1]
    plt.hist(p0, bins=30, alpha=0.6, label="Label 0")
    plt.hist(p1, bins=30, alpha=0.6, label="Label 1")
    plt.title("Hybrid Model Probability Distribution")
    plt.xlabel("Predicted probability (class=1)")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[OK] Score distribution saved: {out_path}")


def save_feature_importance(feature_names, model, out_path: str):
    # For logistic regression: coefficients indicate direction/importance
    coefs = model.named_steps["clf"].coef_[0]
    df_imp = pd.DataFrame({
        "feature": feature_names,
        "coef": coefs,
        "abs_coef": np.abs(coefs)
    }).sort_values("abs_coef", ascending=False)

    df_imp.to_csv(out_path, index=False, encoding="utf-8")
    print(f"[OK] Feature importance saved: {out_path}")
    return df_imp


def main():
    cfg = load_config()

    processed_dir = cfg["paths"]["data_processed"]
    outputs_dir = cfg["paths"]["outputs"]
    reports_dir = os.path.join(outputs_dir, "reports")
    ensure_dir(reports_dir)

    data_path = os.path.join(processed_dir, "pairs_with_hybrid.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Hybrid feature file not found: {os.path.abspath(data_path)}\n"
            "Run: python src/features/hybrid_features.py"
        )

    df = pd.read_csv(data_path)

    label_col = cfg["dataset"]["label"]

    # Feature set (hybrid)
    feature_cols = [
        "sbert_cosine_similarity",
        "len_ratio",
        "token_jaccard",
        "char_similarity",
        "unique_token_ratio_a",
        "unique_token_ratio_b",
        "punct_change",
        "digit_change",
        "token_len_a",
        "token_len_b",
    ]

    missing = [c for c in feature_cols + [label_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in hybrid CSV: {missing}")

    # Drop rows with missing sbert (shouldn’t happen if you ran SBERT step)
    df = df.dropna(subset=["sbert_cosine_similarity"]).copy()

    X = df[feature_cols].values
    y = df[label_col].astype(int).values

    seed = int(cfg["project"]["seed"])
    test_size = float(cfg["classifier"]["test_size"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    # Pipeline: scale + logistic regression
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=3000))
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "n_total": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_size": test_size,
        "model": "hybrid_logistic_regression",
        "features": feature_cols,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }

    # Save metrics + plots
    metrics_path = os.path.join(reports_dir, "hybrid_logreg_metrics.json")
    save_metrics(metrics, metrics_path)

    cm = confusion_matrix(y_test, y_pred)
    cm_path = os.path.join(reports_dir, "hybrid_confusion_matrix.png")
    plot_confusion_matrix(cm, cm_path)

    dist_path = os.path.join(reports_dir, "hybrid_score_distribution.png")
    plot_score_distribution(y_test, y_prob, dist_path)

    imp_path = os.path.join(reports_dir, "hybrid_feature_importance.csv")
    df_imp = save_feature_importance(feature_cols, model, imp_path)

    print("\n✅ HYBRID RESULTS")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

    print("\nTop features (by |coef|):")
    print(df_imp.head(8).to_string(index=False))


if __name__ == "__main__":
    main()

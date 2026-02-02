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
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)


def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json(obj: dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def plot_confusion_matrix(cm, out_path: str, title: str):
    plt.figure()
    plt.imshow(cm)
    plt.title(title)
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


def metrics_from_probs(y_true, y_prob, threshold: float):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "threshold": float(threshold),
    }


def sweep_thresholds(y_true, y_prob, thresholds):
    best = None
    for t in thresholds:
        m = metrics_from_probs(y_true, y_prob, t)
        if best is None or m["f1"] > best["f1"]:
            best = m
    return best


def build_logreg(C: float, class_weight):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000, C=C, class_weight=class_weight))
    ])


def build_gb():
    # GradientBoosting doesn't need scaling
    return GradientBoostingClassifier(random_state=42)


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

    # Clean
    df = df.dropna(subset=["sbert_cosine_similarity"]).copy()

    X = df[feature_cols].values
    y = df[label_col].astype(int).values

    seed = int(cfg["project"]["seed"])
    test_size = float(cfg["classifier"]["test_size"])

    # Split: train_full vs test (test untouched)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    # Split: train vs validation (for tuning only)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.25, random_state=seed, stratify=y_train_full
    )

    thresholds = np.linspace(0.05, 0.95, 19)

    candidates = []

    # ----- 1) Tune Logistic Regression -----
    for C in [0.1, 0.3, 1.0, 3.0, 10.0]:
        for cw in [None, "balanced"]:
            model = build_logreg(C=C, class_weight=cw)
            model.fit(X_train, y_train)

            val_prob = model.predict_proba(X_val)[:, 1]
            best_val = sweep_thresholds(y_val, val_prob, thresholds)

            candidates.append({
                "model": "logreg",
                "C": C,
                "class_weight": str(cw),
                "val_f1": best_val["f1"],
                "val_precision": best_val["precision"],
                "val_recall": best_val["recall"],
                "val_accuracy": best_val["accuracy"],
                "val_roc_auc": best_val["roc_auc"],
                "best_threshold": best_val["threshold"],
            })

    # ----- 2) Try Gradient Boosting + threshold sweep -----
    gb = build_gb()
    gb.fit(X_train, y_train)
    val_prob = gb.predict_proba(X_val)[:, 1]
    best_val = sweep_thresholds(y_val, val_prob, thresholds)
    candidates.append({
        "model": "grad_boost",
        "C": np.nan,
        "class_weight": "n/a",
        "val_f1": best_val["f1"],
        "val_precision": best_val["precision"],
        "val_recall": best_val["recall"],
        "val_accuracy": best_val["accuracy"],
        "val_roc_auc": best_val["roc_auc"],
        "best_threshold": best_val["threshold"],
    })

    cand_df = pd.DataFrame(candidates).sort_values("val_f1", ascending=False)
    cand_path = os.path.join(reports_dir, "hybrid_tuned_candidates.csv")
    cand_df.to_csv(cand_path, index=False, encoding="utf-8")
    print(f"[OK] Saved candidate table: {cand_path}")

    # Pick best candidate by validation F1
    best = cand_df.iloc[0].to_dict()
    print("\n✅ BEST BY VALIDATION F1")
    for k, v in best.items():
        print(f"{k}: {v}")

    # Refit best model on train_full (train+val), then evaluate once on test
    if best["model"] == "logreg":
        C = float(best["C"])
        cw = None if best["class_weight"] == "None" else "balanced"
        final_model = build_logreg(C=C, class_weight=cw)
    else:
        final_model = build_gb()

    final_model.fit(X_train_full, y_train_full)

    test_prob = final_model.predict_proba(X_test)[:, 1]
    thr = float(best["best_threshold"])
    test_metrics = metrics_from_probs(y_test, test_prob, thr)

    # Confusion matrix
    y_pred = (test_prob >= thr).astype(int)
    cm = confusion_matrix(y_test, y_pred)

    cm_path = os.path.join(reports_dir, "hybrid_tuned_confusion_matrix.png")
    plot_confusion_matrix(cm, cm_path, title=f"Tuned Hybrid Confusion Matrix (thr={thr:.2f})")
    print(f"[OK] Saved confusion matrix: {cm_path}")

    out = {
        "selection_rule": "best validation F1 (train/val split), then single test evaluation",
        "best_candidate": best,
        "test_metrics": test_metrics,
        "n_total": int(len(df)),
        "n_train_full": int(len(X_train_full)),
        "n_test": int(len(X_test)),
        "features": feature_cols,
    }

    out_path = os.path.join(reports_dir, "hybrid_tuned_best_metrics.json")
    save_json(out, out_path)
    print(f"[OK] Saved tuned metrics: {out_path}")

    print("\n✅ TUNED TEST RESULTS")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")


if __name__ == "__main__":
    main()

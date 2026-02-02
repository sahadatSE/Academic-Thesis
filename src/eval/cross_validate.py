import os
import yaml
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_models(seed: int):
    models = {
        "hybrid_logreg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000))
        ]),
        "grad_boost": GradientBoostingClassifier(random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=seed, class_weight="balanced"
        ),
    }
    return models


def compute_metrics(y_true, y_pred, y_prob):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def main():
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    processed_dir = cfg["paths"]["data_processed"]
    outputs_dir = cfg["paths"]["outputs"]
    reports_dir = os.path.join(outputs_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)

    data_path = os.path.join(processed_dir, "pairs_with_hybrid.csv")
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

    df = df.dropna(subset=["sbert_cosine_similarity"]).copy()
    X = df[feature_cols].values
    y = df[label_col].astype(int).values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    models = build_models(seed)

    rows = []

    for name, model in models.items():
        fold_metrics = []
        for train_idx, test_idx in skf.split(X, y):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]

            model.fit(X_tr, y_tr)

            y_prob = model.predict_proba(X_te)[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)

            fold_metrics.append(compute_metrics(y_te, y_pred, y_prob))

        # summarize
        summary = {"model": name}
        for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            vals = [fm[m] for fm in fold_metrics]
            summary[f"{m}_mean"] = float(np.mean(vals))
            summary[f"{m}_std"] = float(np.std(vals))
        rows.append(summary)

    out_df = pd.DataFrame(rows).sort_values("f1_mean", ascending=False)
    out_path = os.path.join(reports_dir, "crossval_results.csv")
    out_df.to_csv(out_path, index=False, encoding="utf-8")

    print(f"✅ Cross-validation results saved: {out_path}\n")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()

import os
import pandas as pd
import numpy as np
import yaml
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm


def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def main():
    cfg = load_config()

    # Paths
    csv_path = cfg["paths"]["data_raw"]
    out_dir = cfg["paths"]["data_processed"]
    ensure_dir(out_dir)

    out_csv = os.path.join(out_dir, "pairs_with_sbert.csv")

    # Dataset columns
    col_a = cfg["dataset"]["text_a"]
    col_b = cfg["dataset"]["text_b"]
    label_col = cfg["dataset"]["label"]

    # SBERT config
    model_name = cfg["sbert"]["model_name"]
    batch_size = cfg["sbert"]["batch_size"]

    print(f"[INFO] Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    texts_a = df[col_a].astype(str).tolist()
    texts_b = df[col_b].astype(str).tolist()

    print(f"[INFO] Loading SBERT model: {model_name}")
    model = SentenceTransformer(model_name)

    print("[INFO] Encoding Original_Text...")
    emb_a = model.encode(
        texts_a,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    print("[INFO] Encoding suspicious_Text...")
    emb_b = model.encode(
        texts_b,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    print("[INFO] Computing cosine similarity...")
    sims = np.sum(emb_a * emb_b, axis=1)

    out_df = pd.DataFrame({
        col_a: texts_a,
        col_b: texts_b,
        "sbert_cosine_similarity": sims,
        label_col: df[label_col].values
    })

    out_df.to_csv(out_csv, index=False, encoding="utf-8")

    print(f"\n✅ SBERT features saved to: {out_csv}")
    print("Sample:")
    print(out_df.head())


if __name__ == "__main__":
    main()

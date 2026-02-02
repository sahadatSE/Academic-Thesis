import os
import re
import yaml
import pandas as pd
import numpy as np
from tqdm import tqdm
from difflib import SequenceMatcher


def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


_WORD_RE = re.compile(r"[A-Za-z0-9]+")  # simple tokenization


def tokenize(text: str):
    return _WORD_RE.findall(text.lower())


def jaccard(a_tokens, b_tokens) -> float:
    a = set(a_tokens)
    b = set(b_tokens)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def unique_ratio(tokens) -> float:
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def count_punct(text: str) -> int:
    # punctuation count (rough)
    punct = re.findall(r"[^\w\s]", text)
    return len(punct)


def count_digits(text: str) -> int:
    return len(re.findall(r"\d", text))


def char_similarity(a: str, b: str) -> float:
    # normalized similarity ratio [0,1]
    return SequenceMatcher(None, a, b).ratio()


def safe_len_ratio(a: str, b: str) -> float:
    la = max(len(a), 1)
    lb = max(len(b), 1)
    # ratio in both directions: b/a (suspicious vs original)
    return lb / la


def main():
    cfg = load_config()

    raw_csv = cfg["paths"]["data_raw"]
    processed_dir = cfg["paths"]["data_processed"]
    ensure_dir(processed_dir)

    in_sbert = os.path.join(processed_dir, "pairs_with_sbert.csv")
    out_csv = os.path.join(processed_dir, "pairs_with_hybrid.csv")

    col_a = cfg["dataset"]["text_a"]
    col_b = cfg["dataset"]["text_b"]
    label_col = cfg["dataset"]["label"]

    # If SBERT processed file exists, use it (preferred)
    if os.path.exists(in_sbert):
        df = pd.read_csv(in_sbert)
        if "sbert_cosine_similarity" not in df.columns:
            raise ValueError("pairs_with_sbert.csv exists but missing 'sbert_cosine_similarity'.")
        print(f"[INFO] Using SBERT file: {in_sbert}")
    else:
        # fallback to raw file (hybrid can still run but without SBERT)
        print("[WARN] pairs_with_sbert.csv not found. Using raw CSV (SBERT feature will be missing).")
        df = pd.read_csv(raw_csv)

    # Basic validation
    needed = [col_a, col_b, label_col]
    for c in needed:
        if c not in df.columns:
            raise ValueError(f"Missing column '{c}' in input data. Found: {list(df.columns)}")

    # Compute hybrid features
    rows = []
    print("[INFO] Computing hybrid features...")
    for a, b, y in tqdm(zip(df[col_a].astype(str), df[col_b].astype(str), df[label_col].values),
                        total=len(df)):
        ta = tokenize(a)
        tb = tokenize(b)

        feat = {
            col_a: a,
            col_b: b,
            label_col: int(y),

            # SBERT feature (if present)
            "sbert_cosine_similarity": float(df.loc[len(rows), "sbert_cosine_similarity"])
            if "sbert_cosine_similarity" in df.columns else np.nan,

            # Hybrid forensic features
            "len_ratio": float(safe_len_ratio(a, b)),
            "token_jaccard": float(jaccard(ta, tb)),
            "char_similarity": float(char_similarity(a, b)),
            "unique_token_ratio_a": float(unique_ratio(ta)),
            "unique_token_ratio_b": float(unique_ratio(tb)),
            "punct_change": float(abs(count_punct(a) - count_punct(b))),
            "digit_change": float(abs(count_digits(a) - count_digits(b))),
            "token_len_a": float(len(ta)),
            "token_len_b": float(len(tb)),
        }
        rows.append(feat)

    out_df = pd.DataFrame(rows)

    # If SBERT was missing, warn
    if out_df["sbert_cosine_similarity"].isna().all():
        print("[WARN] SBERT similarity is missing for all rows. Run: python src/features/sbert_features.py")

    out_df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"\n✅ Hybrid features saved to: {out_csv}")
    print("Columns:", list(out_df.columns))
    print("\nSample:")
    print(out_df.head())


if __name__ == "__main__":
    main()

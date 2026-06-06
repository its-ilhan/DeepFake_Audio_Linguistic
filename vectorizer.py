import os
import numpy as np
import pandas as pd
from tqdm import tqdm

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
OUTPUT_DIR = "/content/processed"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Linguistic-only feature columns — no acoustic features.
# Total: 12 lexical + 8 prosodic + 2 sentiment = 22 features
#
# Lexical (12):
#   filler_count, filler_rate, repeated_word_count, false_start_count,
#   unique_word_ratio, avg_word_length, sentence_count, avg_sentence_length,
#   noun_count, verb_count, adj_count, adv_count
#
# Prosodic/Timing (8):
#   pause_count, avg_pause_duration, max_pause_duration,
#   unnatural_pause_count, missing_pause_after_long,
#   pause_at_conjunction, pause_variance, speaking_rate
#
# Sentiment (2):
#   sentiment_score, sentiment_value

FEATURE_COLS = [
    # Lexical (12)
    "filler_count", "filler_rate", "repeated_word_count", "false_start_count",
    "unique_word_ratio", "avg_word_length", "sentence_count", "avg_sentence_length",
    "noun_count", "verb_count", "adj_count", "adv_count",
    # Prosodic / Timing (8)
    "pause_count", "avg_pause_duration", "max_pause_duration",
    "unnatural_pause_count", "missing_pause_after_long",
    "pause_at_conjunction", "pause_variance", "speaking_rate",
    # Sentiment (2)
    "sentiment_score", "sentiment_value",
]
# Total: 22 — must match NUMERIC_DIM in model.py


# ─────────────────────────────────────────────
# BERT Embedding
# ─────────────────────────────────────────────

def load_bert():
    from transformers import AutoTokenizer, AutoModel
    import torch
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model     = AutoModel.from_pretrained("bert-base-uncased")
    model.eval()
    return tokenizer, model


def get_bert_embedding(text: str, tokenizer, model) -> np.ndarray:
    import torch
    if not text or str(text).strip() == "":
        return np.zeros(768, dtype=np.float32)

    inputs = tokenizer(
        str(text),
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding=True
    )
    with torch.no_grad():
        outputs = model(**inputs)

    cls_embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
    return cls_embedding.astype(np.float32)


# ─────────────────────────────────────────────
# MASTER FUNCTION
# ─────────────────────────────────────────────

def build_phase4_vectors(
    phase3_csv:  str = "/content/processed/phase3_features.csv",
    output_path: str = "/content/processed/phase4_vectors.npz",
) -> dict:
    """
    Reads Phase 3 CSV, builds BERT embeddings, extracts the 22
    linguistic numeric features, saves raw (unscaled) arrays.
    Scaling happens in train() after the train/val split.
    """
    print("Loading Phase 3 data...")
    df = pd.read_csv(phase3_csv)
    print(f"  {len(df)} chunks loaded.\n")

    # ── BERT embeddings ──
    print("Loading BERT model...")
    tokenizer, bert_model = load_bert()

    bert_embeddings = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="BERT Embedding"):
        transcript = str(row.get("transcript", ""))
        emb = get_bert_embedding(transcript, tokenizer, bert_model)
        bert_embeddings.append(emb)

    bert_matrix = np.stack(bert_embeddings, axis=0)
    print(f"  BERT matrix shape: {bert_matrix.shape}")

    # ── Linguistic numeric features ──
    available = [c for c in FEATURE_COLS if c in df.columns]
    missing   = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print(f"  [WARN] Missing feature cols: {missing}")
    print(f"  Using {len(available)} numeric features")

    numeric_matrix = df[available].copy().values.astype(np.float32)
    print(f"  Numeric matrix shape (raw): {numeric_matrix.shape}")

    y           = df["label"].values.astype(np.int64)
    chunk_files = df["chunk_file"].values

    print(f"\n  Labels — Real: {np.sum(y==1)}, Fake: {np.sum(y==0)}")

    np.savez_compressed(
        output_path,
        bert=bert_matrix,
        numeric=numeric_matrix,
        y=y,
        chunk_files=chunk_files
    )

    print(f"\n✅ Phase 4 complete. Saved to: {output_path}")
    print(f"   BERT dim: {bert_matrix.shape[1]}, Numeric dim: {numeric_matrix.shape[1]}")

    return {
        "bert":        bert_matrix,
        "numeric":     numeric_matrix,
        "y":           y,
        "chunk_files": chunk_files,
    }


if __name__ == "__main__":
    build_phase4_vectors()
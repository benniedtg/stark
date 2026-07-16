"""Encode the full book catalogue once with a FROZEN sentence encoder, cache to parquet.

bge-small-en-v1.5, passage side (no query prefix), L2-normalised. Runs on MPS if available.
The frozen 384-d vectors are an intermediate artifact; the served 129-d vectors (Task 7) go to
Postgres. Encoding is one-time, so the whole catalogue (cold items included) is embedded here."""
from pathlib import Path

import numpy as np
import pandas as pd

from stark.config import db_url
from stark.db import connect
from stark.twotower.text import item_text

DATA_DIR = Path("data")
MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
# Cap sequence length below the model's 512 default. Median book text is ~36 tokens, but a
# ~18% long-description tail runs to thousands; at 512 those batches pay full-length attention
# and dominate runtime (15 vs 107 texts/s). item_text puts title+genre_path first so this only
# truncates the description tail -- 7x faster encode, negligible embedding-quality cost.
MAX_SEQ_LEN = 256

def _device() -> str:
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"

def load_encoder():
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(MODEL_NAME, device=_device())
    encoder.max_seq_length = MAX_SEQ_LEN
    return encoder

def encode_texts(encoder, texts: list[str]) -> np.ndarray:
    """(n,) texts -> (n, 384) float32, L2-normalised (bge model-card recommendation)."""
    vecs = encoder.encode(
        texts, batch_size=256, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=True,
    )
    return vecs.astype("float32")

def main() -> None:
    conn = connect(db_url())
    with conn.cursor() as cur:
        cur.execute("SELECT book_id, title, genre_path, description FROM books ORDER BY book_id")
        rows = cur.fetchall()
    if not rows:
        raise SystemExit("[encode] books table is empty. Run the Increment-1 load first.")
    
    book_ids = [r[0] for r in rows]
    texts = [item_text(r[1], r[2], r[3]) for r in rows]

    encoder = load_encoder()
    vecs = encode_texts(encoder, texts)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_DIR / "item_frozen.parquet"
    pd.DataFrame({"book_id": book_ids, "vec": list(vecs)}).to_parquet(out, index=False)
    print(f"[encode] {len(book_ids):,} books -> {out} (dim={vecs.shape[1]}, "
          f"mean_norm={float(np.linalg.norm(vecs, axis=1).mean()):.3f})")


if __name__ == "__main__":
    main()
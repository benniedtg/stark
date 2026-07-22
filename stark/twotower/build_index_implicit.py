"""Materialise the implicit 256d ite vectors into Postgres for retrieval

item vector = item tower factor v (no bias) for every book (cold items included)
inner product, u.v ranks candidates by exactly trained score."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from stark.config import db_url
from stark.db import apply_sql_file, connect, to_pgvector
from stark.twotower.model import TwoTower

DATA_DIR = Path("data")
def _load_model():
    ckpt = torch.load(DATA_DIR / "twotower_implicit.pt", weights_only=True)
    model = TwoTower(in_dim=ckpt["in_dim"], d=ckpt["d"], hidden=ckpt["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, float(ckpt.get("implicit_residual_weight", 0.05))


def main() -> None:
    frozen = pd.read_parquet(DATA_DIR / "item_frozen.parquet")
    book_ids = frozen["book_id"].to_numpy()
    item = torch.tensor(np.stack([np.asarray(v, dtype="float32") for v in frozen["vec"]]))
    model, residual_weight = _load_model()
    with torch.no_grad():
        served = model.implicit_item_factor(item, residual_weight=residual_weight).numpy()

    conn = connect(db_url())
    apply_sql_file(conn, "sql/005_implicit.sql")
    with conn.cursor() as cur:
        cur.execute("DROP INDEX IF EXISTS idx_item_embeddings_implicit_hnsw")
        cur.execute("TRUNCATE item_embeddings_implicit")
        with cur.copy("COPY item_embeddings_implicit (book_id, vec) FROM STDIN") as copy:
            for bid, vec in zip(book_ids, served):
                copy.write_row((int(bid), to_pgvector(vec)))
    conn.commit()

    with conn.cursor() as cur:
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_item_embeddings_implicit_hnsw "
            "ON item_embeddings_implicit USING hnsw (vec vector_ip_ops)"
        )
    conn.commit()

    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM item_embeddings_implicit")
        row = cur.fetchone()
        n = row[0] if row is not None else 0
    print(f"[build_index_implicit] wrote {n:,} vectors (dim={served.shape[1]}) into item_embeddings_implicit")


if __name__ == "__main__":
    main()

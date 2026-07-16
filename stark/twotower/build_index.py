"""Materialise the served 129-d item vectors into Postgres for retrieval.

served vector = item tower output [v(128) || b(1)] for EVERY book (cold items included).
Vectors are written in pgvector's text format ('[a,b,...]') cast ::vector -- no extra adapter dep."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch 

from stark.config import db_url
from stark.db import apply_sql_file, connect
from stark.twotower.model import TwoTower

DATA_DIR = Path('data')

def _load_model():
    ckpt = torch.load(DATA_DIR/"twotower.pt", weights_only = True)
    model = TwoTower(in_dim=ckpt['in_dim'], d=ckpt["d"], hidden=ckpt['hidden'])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model

def _to_pgvector(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"

def main() -> None:
    frozen = pd.read_parquet(DATA_DIR/"item_frozen.parquet")
    book_ids = frozen["book_id"].to_numpy()
    item = torch.tensor(np.stack([np.asarray(v, dtype="float32") for v in frozen["vec"]]))
    model = _load_model()
    with torch.no_grad():
        served = model.served_vector(item).numpy()          # (N, 129)

    conn = connect(db_url())
    # Ensure the serving schema exists (idempotent): 003 is only wired into the test fixture,
    # never applied to production by the Inc-1 ingest, so create it here before writing.
    apply_sql_file(conn, "sql/003_item_embeddings.sql")
    with conn.cursor() as cur:
        cur.execute("TRUNCATE item_embeddings")
        with cur.copy("COPY item_embeddings (book_id, vec) FROM STDIN") as copy:
            for bid, vec in zip(book_ids, served):
                copy.write_row((int(bid), _to_pgvector(vec)))
    conn.commit()

    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM item_embeddings")
        row = cur.fetchone()
        n = row[0] if row is not None else 0
    print(f"[build_index] wrote {n:,} served vectors (dim={served.shape[1]}) into item_embeddings")


if __name__ == "__main__":
    main()
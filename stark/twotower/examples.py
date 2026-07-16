"""Pure example builder for the two-tower.

For each interaction (user u, item i at ts_i) emit:
  (split, user_id, book_id, rating, has_history, history_384, item_384)
history = mean of frozen vecs of u's PRIOR interactions with rating>=4 and ts < ts_i (strict).
Because Inc-1's split is globally temporal, "ts < ts_i" auto-restricts train examples to
train-history and test examples to train+val-history -- no per-split special-casing.
Strict '<' also excludes same-timestamp rows and the scored item itself."""
from typing import NamedTuple

import numpy as np

LIKED_THRESHOLD = 4
EMBED_DIM = 384


class Example(NamedTuple):
    split: str
    user_id: str
    book_id: int
    rating: float
    has_history: bool
    history: np.ndarray   # (384,) float32; zeros when has_history is False
    item: np.ndarray      # (384,) float32


def build_examples(rows, frozen) -> list[Example]:
    """rows: iterable of (user_id, book_id, rating, ts, split). frozen: {book_id: (384,) f32}."""
    by_user: dict[str, list] = {}
    for user_id, book_id, rating, ts, split in rows:
        by_user.setdefault(user_id, []).append((ts, book_id, rating, split))

    out: list[Example] = []
    # Infer embedding dim from the frozen vecs (3 in tests, 384 in prod) 
    dim = len(next(iter(frozen.values()))) if frozen else EMBED_DIM
    zeros = np.zeros(dim, dtype="float32")
    for user_id, user_rows in by_user.items():
        user_rows.sort(key=lambda r: r[0])          # by ts
        liked_sum = np.zeros(dim, dtype="float32")
        liked_n = 0
        j = 0                                        # pointer over rows already folded into history
        for ts, book_id, rating, split in user_rows:
            # Fold in every earlier row with ts strictly < this row's ts (respects strict past).
            while j < len(user_rows) and user_rows[j][0] < ts:
                _ts2, b2, r2, _s2 = user_rows[j]
                if r2 >= LIKED_THRESHOLD:
                    liked_sum += frozen[b2]
                    liked_n += 1
                j += 1
            has_history = liked_n > 0
            history = (liked_sum / liked_n).astype("float32") if has_history else zeros
            out.append(Example(split, user_id, int(book_id), float(rating),
                               has_history, history, frozen[book_id].astype("float32")))
    return out

def main() -> None:
    """Stream interactions user-by-user, materialising examples in bounded batches.

    Full-materialisation OOMs at production scale (6.4M interactions x 384-d on 16GB). We
    instead read rows ordered by user, flush complete-user batches through build_examples into
    per-split ParquetWriters, and drop the `item` column -- it is exactly frozen[book_id] and is
    re-gathered from item_frozen.parquet at train/eval time (lossless), halving RAM and disk."""
    from pathlib import Path

    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from stark.config import db_url
    from stark.db import connect

    data_dir = Path("data")
    frozen_df = pd.read_parquet(data_dir / "item_frozen.parquet")
    frozen = {int(bid): np.asarray(v, dtype="float32") for bid, v in
              zip(frozen_df["book_id"], frozen_df["vec"])}
    del frozen_df

    # Explicit schema so every batch's table matches the writer (no inference drift). No `item`.
    schema = pa.schema([
        ("split", pa.string()), ("user_id", pa.string()), ("book_id", pa.int64()),
        ("rating", pa.float32()), ("has_history", pa.bool_()),
        ("history", pa.list_(pa.float32())),
    ])
    splits = ("train", "val", "test")
    writers: dict[str, pq.ParquetWriter] = {}
    n = {s: 0 for s in splits}
    n_hist = {s: 0 for s in splits}

    def flush(buffer: list) -> None:
        by_split: dict[str, list] = {s: [] for s in splits}
        for e in build_examples(buffer, frozen):
            by_split[e.split].append(e)
        for split in splits:
            subset = by_split[split]
            if not subset:
                continue
            n[split] += len(subset)
            n_hist[split] += sum(e.has_history for e in subset)
            table = pa.table({
                "split": [e.split for e in subset],
                "user_id": [e.user_id for e in subset],
                "book_id": [e.book_id for e in subset],
                "rating": np.array([e.rating for e in subset], dtype="float32"),
                "has_history": [e.has_history for e in subset],
                "history": [e.history for e in subset],   # item dropped (== frozen[book_id])
            }, schema=schema)
            if split not in writers:
                writers[split] = pq.ParquetWriter(data_dir / f"examples_{split}.parquet", schema)
            writers[split].write_table(table)

    batch_rows = 200_000            # flush only at user boundaries -> each batch holds whole users
    conn = connect(db_url())
    buffer: list = []
    cur_user = None
    with conn.cursor(name="examples_stream") as cur:   # server-side cursor: rows stream, not all in RAM
        cur.itersize = 20_000
        cur.execute("SELECT user_id, book_id, rating, ts, split FROM interactions "
                    "WHERE split IS NOT NULL ORDER BY user_id, ts")
        for row in cur:
            if row[0] != cur_user and len(buffer) >= batch_rows:
                flush(buffer)
                buffer = []
            cur_user = row[0]
            buffer.append(row)
    if buffer:
        flush(buffer)
    for w in writers.values():
        w.close()

    for split in splits:
        print(f"[examples] {split}: {n[split]:,} examples ({n_hist[split]:,} with history)")


if __name__ == "__main__":
    main()
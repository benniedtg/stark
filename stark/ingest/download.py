"""Download Amazon Reviews 2023 Books (reviews + meta) to local parquet.

Some HF mirrors error on dataset scripts / trust_remote_code. We try the
normal loader first and fall back to pulling parquet files directly from the hub."""

from pathlib import Path

DATA_DIR = Path("data")

# Streaming batch size: rows buffered in RAM before each parquet write. Bounds memory.
_BATCH_ROWS = 50_000

def _flush(batch: list[dict], out: Path, writer):
    import pyarrow as pa
    import pyarrow.parquet as pq

    # First batch fixes the schema; later batches conform to it (loud error if a value won't cast).
    table = pa.Table.from_pylist(batch) if writer is None else pa.Table.from_pylist(batch, schema=writer.schema)
    if writer is None:
        writer = pq.ParquetWriter(str(out), table.schema)
    writer.write_table(table)
    return writer

def _via_datasets(repo_id: str, out: Path) -> None:
    from datasets import load_dataset

    # streaming=True avoids materializing the whole corpus in RAM; write incrementally.
    ds = load_dataset(repo_id, split="full", streaming=True)
    writer = None
    batch: list[dict] = []
    try:
        for row in ds:
            batch.append(row)
            if len(batch) >= _BATCH_ROWS:
                writer = _flush(batch, out, writer)
                batch = []
        if batch:
            writer = _flush(batch, out, writer)
    finally:
        if writer is not None:
            writer.close()

def _via_hub_parquet(repo_id: str, out: Path) -> None:
    # Fallback: stream each parquet shard through one writer (no whole-corpus concat -> bounded RAM).
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = [f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet")]
    if not files:
        raise RuntimeError(f"No parquet files found in {repo_id}; inspect the repo layout manually.")
    writer = None
    try:
        for f in files:
            table = pq.read_table(hf_hub_download(repo_id, f, repo_type="dataset"))
            if writer is None:
                writer = pq.ParquetWriter(str(out), table.schema)
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()

def download(repo_id: str, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        _via_datasets(repo_id, out)
    except Exception as exc:  # noqa: BLE001 - fall back on ANY loader failure, then report
        print(f"[download] datasets loader failed for {repo_id} ({exc}); trying direct parquet.")
        _via_hub_parquet(repo_id, out)
    return out


def main() -> None:
    import pyarrow.parquet as pq

    from stark.config import HF_META, HF_REVIEWS

    reviews = download(HF_REVIEWS, DATA_DIR / "reviews.parquet")
    meta = download(HF_META, DATA_DIR / "meta.parquet")
    for path in (reviews, meta):
        # Read only the footer for the counts; loading the whole 7-9 GB file just to
        # print len() would defeat the streaming download and can OOM.
        pf = pq.ParquetFile(path)
        print(f"[download] {path.name}: {pf.metadata.num_rows:,} rows, columns={pf.schema_arrow.names}")


if __name__ == "__main__":
    main()

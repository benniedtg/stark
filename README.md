# Hybrid Book Recommender — Increment 1 (Simple)

A working, honest book recommender: ingest → genre subset → Postgres with a leak-proof
temporal split → popularity + matrix-factorisation baselines (explicit RMSE).

Increments 2 (two-tower + BERT + retrieval UI) and 3 (implicit ranking, cold-start holdout,
feedback loop) build on this.

## Setup

```bash
uv sync
cp .env.example .env   # then edit STARK_DB_URL / STARK_TEST_DB_URL
createdb stark && createdb stark_test
```

## Run the pipeline

```bash
uv run python -m stark.ingest.download           # HF -> data/*.parquet
uv run python -c "from stark.db import connect, apply_sql_file; from stark.config import db_url; apply_sql_file(connect(db_url()), 'sql/001_schema.sql')"
uv run python -m stark.ingest.load               # subset + load + temporal split
uv run python -m stark.eda                       # <-- GATE: review before baselines
uv run python -m stark.run_baselines             # RMSE table
```

## Decisions (Increment 1)

- Genres: Romance, SF&F, Mystery/Thriller & Suspense, Biographies & Memoirs.
- k-core: 5 (train split only).
- Split: global time percentile 70/15/15; cold items = first interaction in test window.

## Baseline results

| model      | RMSE | MAE | coverage |
|------------|------|-----|----------|
| popularity | 1.0697 | 0.8277 | 1.000 |
| mf         | 1.0674 | 0.8555 | 0.027 |

> **Read honestly.** MF covers only **2.7%** of test pairs — the temporal split puts almost all
> test users/items outside the train k-core — so ~97% of MF's predictions are the global-mean
> fallback. Its 0.0023 RMSE edge over popularity is fallback noise, not a CF win (MF's MAE is
> actually worse). That is the point: pure CF collapses on a cold/temporal split, motivating the
> hybrid in Increments 2–3.

## Tests

```bash
uv run pytest -v
```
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

> MF covers only **2.7%** of test pairs — the temporal split puts almost all
> test users/items outside the train k-core — so ~97% of MF's predictions are the global-mean
> fallback. Its 0.0023 RMSE edge over popularity is fallback noise, not a CF win (MF's MAE is
> actually worse). That is the point: pure CF collapses on a cold/temporal split, motivating the
> hybrid in Increments 2–3.

## Increment 2 — plan 2a: two-tower + retrieval (offline)

A frozen **bge-small-en-v1.5** two-tower predicts explicit ratings and powers a pgvector
HNSW index. Item tower = `MLP(frozen text embedding) -> [v(256) ‖ item-bias]`; user tower =
`MLP(mean of a user's prior rating≥4 book embeddings)`, with a learned default-user vector for
cold users. Score = `global_mean + u·v + b`; the item tower output IS the stored 257-d vector,
so retrieval by inner product reproduces the trained score. The encoder is frozen (the
end-to-end fine-tune delta is Increment 3).

### Run (after the Increment-1 pipeline + `uv run python -m stark.eda`)

```bash
uv run python -m stark.twotower.encode        # catalogue -> data/item_frozen.parquet
uv run python -m stark.twotower.examples      # leak-safe train/val/test example parquets
uv run python -m stark.twotower.train         # -> data/twotower.pt (val early-stop)
uv run python -m stark.twotower.build_index   # served 257-d vectors -> item_embeddings + HNSW
uv run python -m stark.twotower.evaluate      # segmented RMSE table + genre-purity
```

### Results (from `stark.twotower.evaluate`; all predictions clamped to [1,5])

| segment | popularity RMSE | mf RMSE | twotower RMSE |
|---------|-----------------|---------|---------------|
| full    | 1.0695          | 1.0676  | **1.0414**    |
| warm (MF-covered) | 0.9946 | **0.8924** | 0.9855    |
| cold    | 1.0713          | 1.0716  | **1.0428**    |

twotower coverage: 1.000 · genre-purity@10: 0.433 (base rate 0.358) · item factor `d=256`

> **RMSE:** The cold-start thesis holds: the two-tower beats MF on **full**
> (1.0414 vs 1.0676) and **cold** (1.0428 vs 1.0716, n=289,544 ≈ 97.5% of test). MF wins only on
> the **warm** MF-covered slice (0.8924, n=7,321 ≈ 2.5%), where it has real embeddings; on the
> temporal split almost every test pair is cold, so MF falls back to the global mean and merely
> ties popularity (1.0716 vs 1.0713). RMSE here is clamped for all three models, so it is not
> directly comparable to Increment 1's unclamped table.
>
> **Genre-purity:** genre-purity@10 is **0.433**, clearly above the base rate
> (0.358) — but this needed the item factor at **`d=256`**. At `d=128` it was only 0.375, and a
> diagnostic isolating the pure factor `v` (querying with `[v‖0]`) gave 0.359 ≈ base: `v` carried
> no genre, the whole lift was the content-derived bias `b`. Doubling capacity changed that — the
> same diagnostic at `d=256` gives 0.420, so **`v` itself now clusters by genre** (`b` adds only the
> last 0.013). The rating objective does not actively destroy genre; given enough width the item MLP
> preserves the frozen encoder's genre structure. Trade-off: RMSE ticked up ~0.001 (still beating MF
> on full and cold) — a good exchange for the genre signal.

## Increment 2b — serving UI (Streamlit)

An interactive Streamlit app over the 2a model + pgvector index: pick genre(s) and like a few
books → the liked books pool into a user vector → genre-filtered HNSW retrieval → a results grid
with a visual half-star predicted rating (`predicted x/5`) and a "because you liked X" line →
like / save / more-like-this feedback logged to `feedback_events` (flywheel, unused in v1 scoring).

Cold users (no likes yet) get a most-popular-in-genre fallback; once they like ≥1 book the
two-tower user vector drives retrieval. The onboarding slate and the fallback both collapse
Amazon **editions** of one work (near-duplicate titles — Movie Tie-In / Kindle / ": A Novel" —
sharing a near-identical `rating_count`) to a single row via a normalized work-title key, so one
popular book can't fill the list with itself.

### Run (after 2a: `build_index` populated)

```bash
uv run python -m stark.twotower.build_frozen   # frozen 384-d vecs -> item_frozen
uv run streamlit run app.py
```

> **Why nearly every rec shows ~5 stars:** predicted rating is `global_mean + u·v + b` with
> `global_mean ≈ 4.31` and a narrow learned spread — the whole Romance genre sits in ~4.3–4.94.
> Recommendations are the top of that band, and nearest-half rounding maps ≥4.75 to a full 5, so
> the stars saturate. The absolute star value carries little signal at the top; the **ranking** is
> the real output. The exact `x/5` number is shown next to the stars so the small differences stay
> visible. A wider rating head (implicit / ranking loss) is Increment 3.

## Tests

```bash
uv run pytest -v
```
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

## Increment 3a — implicit ranking + CF baselines (offline)

Increment 3a swaps the explicit-rating objective for an offline implicit-ranking objective while
leaving the 2b serving app untouched. Positives are `rating >= 4`; ALS and BPR are trained on the
train-only k-core for pure-CF contrast; the two-tower is warm-started from 2a and materialises a
separate 256-d `item_embeddings_implicit` vector table.

The first learned-only implicit checkpoint looked good on sampled negatives but collapsed in
full-catalogue retrieval. The repaired 3a checkpoint keeps the useful frozen-BGE geometry by using
anchored implicit vectors:

```text
implicit vector = normalize(first_256_BGE_dims + 0.05 * learned_MLP_residual)
```

Training still uses the two MLP towers, but early stopping now uses a deterministic exact
full-catalogue val Recall@10 slice, with `K_NEG=2048` extra sampled negatives and `LOGIT_SCALE=20`.
The implicit index stores the same anchored 256-d item vectors used by eval.

### Run

```bash
uv run python -m stark.baselines.implicit_cf
uv run python -m stark.twotower.train_implicit
uv run python -m stark.twotower.build_index_implicit
```

### 3a checkpoint result

```text
best deterministic val Recall@10 = 0.0320
item_embeddings_implicit rows = 610,814
```

On a deterministic 1,000-row test diagnostic, the repaired checkpoint fixed the learned-geometry
collapse for users with history:

| segment | exact Recall@10 | exact Recall@100 |
|---|---:|---:|
| all users | 0.0190 | 0.0510 |
| onboarded / has history | 0.0310 | 0.0832 |
| empty history | 0.0000 | 0.0000 |

Raw frozen-BGE history averaging on the same onboarded sample was `Recall@10=0.0228`,
`Recall@100=0.0587`, so the anchored implicit tower beats the content floor for users it can
personalize. Empty-history rows have no prior preference signal; they are treated as a separate
reporting/product problem in 3b, not hidden inside the personalization metric.

## Increment 3b — ranking evaluation (reported numbers)

`stark.eval.run_eval` is the single source of reported ranking numbers. Every model ranks the same
held-out `rating >= 4` positive against the same 100 never-interacted negatives per user for the
sampled-negative tables. The two-tower also gets a production-shaped HNSW full-catalogue retrieval
table over all 610,814 books.

- **All users:** the operational aggregate over every test positive.
- **Onboarded / has history:** the primary personalization metric, where the user tower has at
  least one prior liked book.
- **Empty history:** a diagnostic segment for rows with no prior liked book. This is not a
  personalization setting; the model has no user signal.

### Run

```bash
uv run python -m stark.eval.run_eval
```

### Sampled-negative ranking tables

Chance floor for sampled Recall@10 is approximately `10 / 101 = 0.099`. These tables are useful for
model-to-model comparison because every model sees the same candidate set, but they are optimistic
relative to full-catalogue retrieval.

#### Full — all users

| model | Recall@10 | nDCG@10 | MRR | coverage |
|---|---:|---:|---:|---:|
| popularity | 0.1693 | 0.1208 | 0.1180 | 1.000 |
| als | 0.0226 | 0.0171 | 0.0155 | 0.024 |
| bpr | 0.0233 | 0.0182 | 0.0166 | 0.024 |
| twotower | **0.5543** | **0.3780** | **0.3399** | 1.000 |

#### Onboarded — has history

| model | Recall@10 | nDCG@10 | MRR | coverage |
|---|---:|---:|---:|---:|
| popularity | 0.1604 | 0.1165 | 0.1148 | 1.000 |
| als | 0.0364 | 0.0276 | 0.0249 | 0.038 |
| bpr | 0.0375 | 0.0293 | 0.0268 | 0.038 |
| twotower | **0.7164** | **0.5109** | **0.4596** | 1.000 |

#### Empty history

| model | Recall@10 | nDCG@10 | MRR | coverage |
|---|---:|---:|---:|---:|
| popularity | 0.1838 | 0.1280 | 0.1231 | 1.000 |
| als | 0.0000 | 0.0000 | 0.0000 | 0.000 |
| bpr | 0.0000 | 0.0000 | 0.0000 | 0.000 |
| twotower | 0.2897 | 0.1610 | 0.1444 | 1.000 |

#### Cold items — all users

| model | Recall@10 | nDCG@10 | MRR | coverage |
|---|---:|---:|---:|---:|
| popularity | 0.0000 | 0.0000 | 0.0126 | 1.000 |
| als | 0.0000 | 0.0000 | 0.0000 | 0.000 |
| bpr | 0.0000 | 0.0000 | 0.0000 | 0.000 |
| twotower | **0.5324** | **0.3639** | **0.3281** | 1.000 |

#### Cold items — onboarded

| model | Recall@10 | nDCG@10 | MRR | coverage |
|---|---:|---:|---:|---:|
| popularity | 0.0000 | 0.0000 | 0.0127 | 1.000 |
| als | 0.0000 | 0.0000 | 0.0000 | 0.000 |
| bpr | 0.0000 | 0.0000 | 0.0000 | 0.000 |
| twotower | **0.7121** | **0.5067** | **0.4555** | 1.000 |

### Temporal leave-one-out

LOO is each user's most recent positive in the temporal test window, not a random leave-one-out
split.

#### LOO — all users

| model | HR@10 | nDCG@10 | MRR | coverage |
|---|---:|---:|---:|---:|
| popularity | 0.1818 | 0.1291 | 0.1250 | 1.000 |
| als | 0.0092 | 0.0068 | 0.0061 | 0.010 |
| bpr | 0.0096 | 0.0074 | 0.0067 | 0.010 |
| twotower | **0.4399** | **0.2832** | **0.2544** | 1.000 |

#### LOO — onboarded

| model | HR@10 | nDCG@10 | MRR | coverage |
|---|---:|---:|---:|---:|
| popularity | 0.1798 | 0.1309 | 0.1278 | 1.000 |
| als | 0.0222 | 0.0164 | 0.0147 | 0.024 |
| bpr | 0.0231 | 0.0179 | 0.0163 | 0.024 |
| twotower | **0.6433** | **0.4497** | **0.4047** | 1.000 |

### Two-tower HNSW full-catalogue retrieval

This is the production-shaped retrieval number: the query searches the approximate HNSW index over
the full catalogue and excludes only train+val books for that user, so the test positive remains
retrievable.

| segment | n | Recall@10 | Recall@100 |
|---|---:|---:|---:|
| all users | 254,091 | 0.0256 | 0.0634 |
| onboarded / has history | 157,579 | **0.0410** | **0.0998** |
| empty history | 96,512 | 0.0004 | 0.0040 |
| cold items, all users | 153,728 | 0.0279 | 0.0610 |
| cold items, onboarded | 99,472 | **0.0431** | **0.0941** |

> **How to read Increment 3.** The sampled-negative tables show that the hybrid two-tower strongly
> beats pure CF and popularity when evaluated on the same candidate sets. The HNSW table is the
> harder production-shaped metric and should be treated as the deployment-facing number. The
> onboarded rows are the primary personalization result. The high sampled-negative two-tower row for
> empty-history users is not deployable personalization; HNSW shows the default query retrieves the
> true book almost never. Empty-history rows need onboarding or a separate fallback strategy because
> there is no user preference signal.

## Tests

```bash
uv run pytest -v
```

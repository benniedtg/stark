CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS books (
    book_id       BIGSERIAL PRIMARY KEY,
    parent_asin   TEXT UNIQUE NOT NULL,
    isbn          TEXT,
    title         TEXT,
    description   TEXT,
    author        TEXT,
    genre         TEXT NOT NULL,          -- mapped bucket (one of GENRES)
    genre_path    TEXT,                   -- raw Amazon path text
    avg_rating    REAL,
    rating_count  INTEGER,
    first_seen_ts TIMESTAMPTZ             -- min interaction ts; set at load (cold-start basis)
);

CREATE TABLE IF NOT EXISTS users (
    user_id       TEXT PRIMARY KEY,
    first_seen_ts TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS interactions (
    id                BIGSERIAL PRIMARY KEY,
    user_id           TEXT NOT NULL REFERENCES users(user_id),
    book_id           BIGINT NOT NULL REFERENCES books(book_id),
    rating            SMALLINT,
    verified_purchase BOOLEAN,
    helpful_vote      INTEGER,
    ts                TIMESTAMPTZ NOT NULL,
    split             TEXT CHECK (split IN ('train', 'val', 'test'))   -- assigned at ingestion
);

CREATE INDEX IF NOT EXISTS idx_interactions_user_ts ON interactions (user_id, ts);
CREATE INDEX IF NOT EXISTS idx_interactions_book_ts ON interactions (book_id, ts);
CREATE INDEX IF NOT EXISTS idx_interactions_split   ON interactions (split);

-- One-row table recording the temporal split boundaries (auditable; filled by 002_split.sql).
CREATE TABLE IF NOT EXISTS dataset_split (
    train_end_ts TIMESTAMPTZ NOT NULL,
    val_end_ts   TIMESTAMPTZ NOT NULL,
    train_frac   REAL NOT NULL,
    val_frac     REAL NOT NULL,
    test_frac    REAL NOT NULL
);
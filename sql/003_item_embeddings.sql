-- Served item vectors + ANN index
-- 257 dims = [v(256) || b(1)]: the 256-d item factor concatenated with the content-derived
-- item bias, so HNSW inner product (<#>) ranks by u.v + b (the trained score minus global_mean).
CREATE TABLE IF NOT EXISTS item_embeddings (
    book_id BIGINT PRIMARY KEY REFERENCES books(book_id),
    vec     VECTOR(257) NOT NULL
);

-- HNSW with inner-product opclass. Built now (empty); pgvector maintains it on insert.
CREATE INDEX IF NOT EXISTS idx_item_embeddings_hnsw
    ON item_embeddings USING hnsw (vec vector_ip_ops);
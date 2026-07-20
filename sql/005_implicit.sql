-- Phase-2 implicit ranking index. 256 dims = the item factor v ALONE (no content bias):
-- ranking is pure u.v, so HNSW inner product (<#>) ranks by exactly the trained score.
-- Separate from item_embeddings (the 257-d explicit index the 2b app serves) -- offline eval only.
CREATE TABLE IF NOT EXISTS item_embeddings_implicit (
    book_id BIGINT PRIMARY KEY REFERENCES books(book_id),
    vec     VECTOR(256) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_item_embeddings_implicit_hnsw
    ON item_embeddings_implicit USING hnsw (vec vector_ip_ops);

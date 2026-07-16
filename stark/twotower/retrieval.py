"""Retrieval sanity: genre-purity@k (pure) + a nearest-neighbour query over item_embeddings.

genre_purity = mean over queries of (fraction of a query's k neighbours sharing its genre).
Compared against the base rate (largest genre share) it shows the index captured genre structure."""

def genre_purity(neighbour_genres, query_genres) -> float:
    fractions = []
    for neighbours, qg, in zip(neighbour_genres, query_genres):
        if not neighbours:
            continue
        fractions.append(sum(1 for g in neighbours if g == qg) / len(neighbours))
    return sum(fractions) / len(fractions) if fractions else 0.0 

def _to_pgvector(vec) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def nearest(conn, query_vec_129, k: int) -> list[int]:
    """Top-k book_ids by inner product (largest u.v+b first) using the HNSW index."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT book_id FROM item_embeddings ORDER BY vec <#> %s::vector LIMIT %s",
            (_to_pgvector(query_vec_129), k),
        )
        return [r[0] for r in cur.fetchall()]
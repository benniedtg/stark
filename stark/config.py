"""Increment-1 configuration. Decided knobs live here; open knobs (encoder, dim d,
top-k) are intentionally absent — they belong to Increments 2/3."""

import os 
from dotenv import load_dotenv

load_dotenv()

# --- Genre subset (decided). Contrast genre = Biographies & Memoirs.
#     Swap the last entry to "Young Adult" if you prefer YA over non-fiction contrast.
#     Do NOT add "Literature & Fiction": umbrella that overlaps the others.
GENRES: list[str] = [
    "Romance",
    "Science Fiction & Fantasy",
    "Mystery, Thriller & Suspense",
    "Biographies & Memoirs",
]

# k-core starting value. Bump to 10 ONLY if 5-core baselines are near-random
K_CORE: int = 5

# Temporal split fractions, oldest-first: (train, val, test). Must sum to 1.0
SPLIT_FRACTIONS: tuple[float, float, float] = (0.70, 0.15, 0.15)

# --- Hugging Face dataset ids.
HF_REVIEWS = "cogsci13/Amazon-Reviews-2023-Books-Review"
HF_META = "cogsci13/Amazon-Reviews-2023-Books-Meta"

def db_url() -> str:
    return os.environ["STARK_DB_URL"]

def test_db_url() -> str:
    return os.environ["STARK_TEST_DB_URL"]

"""Compose one encoder-input text per book: title + genre_path + description.

High-signal fields first so they survive the encoder's token truncation; genre enters
as text via genre_path (no separate structured feature). 

Missing/blank parts are skipped."""


def item_text(title, genre_path, description) -> str:
    parts = [title, genre_path, description]
    kept = [str(p).strip() for p in parts if p is not None and str(p).strip()]
    return ". ".join(kept)
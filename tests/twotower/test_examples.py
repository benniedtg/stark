import numpy as np

from stark.twotower.examples import build_examples

# 3 books, distinct one-hot-ish frozen vecs so pooled means are checkable by hand.
FROZEN = {
    10: np.array([1.0, 0.0, 0.0], dtype="float32"),
    20: np.array([0.0, 1.0, 0.0], dtype="float32"),
    30: np.array([0.0, 0.0, 1.0], dtype="float32"),
}

# (user_id, book_id, rating, ts, split), ts strictly increasing within a user.
ROWS = [
    ("U1", 10, 5, 100, "train"),   # first -> empty history
    ("U1", 20, 3, 200, "train"),   # rating<4 -> NOT added to history; history so far = {10}
    ("U1", 30, 4, 300, "test"),    # history = mean(frozen[10])  (20 excluded: rating<4)
    ("U2", 10, 2, 150, "train"),   # first for U2 -> empty history (and rating<4)
    ("U2", 20, 5, 250, "test"),    # history still empty (10 was rating<4)
]


def _by_book(examples):
    return {(e.user_id, e.book_id): e for e in examples}


def test_first_interaction_has_empty_history():
    ex = _by_book(build_examples(ROWS, FROZEN))
    assert ex[("U1", 10)].has_history is False
    assert ex[("U2", 10)].has_history is False


def test_history_excludes_low_rated_and_future_items():
    ex = _by_book(build_examples(ROWS, FROZEN))
    e = ex[("U1", 30)]                       # at ts=300
    assert e.has_history is True
    # only book 10 qualifies (rating>=4 AND ts<300); book 20 was rating 3 -> excluded.
    np.testing.assert_allclose(e.history, FROZEN[10])


def test_low_rated_only_history_stays_empty():
    ex = _by_book(build_examples(ROWS, FROZEN))
    assert ex[("U2", 20)].has_history is False   # U2's only prior (book 10) was rating 2


def test_scored_item_excluded_and_fields_carried():
    ex = _by_book(build_examples(ROWS, FROZEN))
    e = ex[("U1", 30)]
    np.testing.assert_allclose(e.item, FROZEN[30])   # item = the scored book's frozen vec
    assert e.rating == 4.0
    assert e.split == "test"


def test_history_is_mean_of_multiple_liked_priors():
    rows = [
        ("U9", 10, 5, 10, "train"),
        ("U9", 20, 4, 20, "train"),
        ("U9", 30, 5, 30, "test"),   # history = mean(frozen[10], frozen[20])
    ]
    e = _by_book(build_examples(rows, FROZEN))[("U9", 30)]
    np.testing.assert_allclose(e.history, (FROZEN[10] + FROZEN[20]) / 2)
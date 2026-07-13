"""Sanity-floor predictor: per-item mean training rating, global-mean fallback."""


class PopularityBaseline:
    def __init__(self) -> None:
        self.item_mean: dict[str, float] = {}
        self.global_mean: float = 0.0

    def fit(self, train_rows) -> "PopularityBaseline":
        # train_rows: iterable of (user_id, book_id, rating)
        sums: dict[str, float] = {}
        counts: dict[str, int] = {}
        total = 0.0
        n = 0
        for _u, item, rating in train_rows:
            sums[item] = sums.get(item, 0.0) + rating
            counts[item] = counts.get(item, 0) + 1
            total += rating
            n += 1
        self.item_mean = {i: sums[i] / counts[i] for i in sums}
        self.global_mean = total / n if n else 0.0
        return self

    def predict(self, _user_id, book_id) -> float:
        return self.item_mean.get(book_id, self.global_mean)
"""Stark -- the product facade.  A thin stateful wrapper over stark.serve, so
callers hold one object instead of threading (conn, model) through every call."""
from stark import serve
from stark.config import db_url
from stark.db import connect


class Stark:
    def __init__(self, conn, model):
        self.conn = conn
        self.model = model

    @classmethod
    def from_defaults(cls) -> "Stark":
        """Build from the configured DB + the trained checkpoint (used by app.py)."""
        return cls(connect(db_url()), serve.load_model())

    def onboard(self, genres, n=12):
        return serve.onboarding_slate(self.conn, genres, n)

    def recommend(self, liked_ids, genres, k=10):
        return serve.recommend(self.conn, self.model, liked_ids, genres, k)

    def more_like_this(self, liked_ids, book_id, genres, k=10):
        return serve.more_like_this(self.conn, self.model, liked_ids, book_id, genres, k)

    def why(self, rec_ids, liked_ids):
        return serve.why_this(self.conn, rec_ids, liked_ids)

    def popular(self, genres, k=10, exclude=()):
        return serve.popular_in_genre(self.conn, genres, k, list(exclude))

    def feedback(self, session_id, book_id, event_type):
        serve.log_feedback(self.conn, session_id, book_id, event_type)
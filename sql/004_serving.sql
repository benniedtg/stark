-- Frozen 384-d catalogue vectors, the input the user tower pools at request time.
CREATE TABLE IF NOT EXISTS item_frozen (
    book_id BIGINT PRIMARY KEY REFERENCES books(book_id),
    vec VECTOR(384) NOT NULL
);

-- Impplement in increment 3: Feedback flywheel: logged now, unused in v1 scoring
CREATE TABLE IF NOT EXISTS feedback_events (
    event_id   BIGSERIAL PRIMARY KEY,
    session_id UUID   NOT NULL,                 -- ephemeral session; no users FK
    book_id    BIGINT NOT NULL REFERENCES books(book_id),
    event_type TEXT   NOT NULL,                 -- 'like' | 'save' | 'more_like_this'
    ts         TIMESTAMPTZ NOT NULL DEFAULT now()
);
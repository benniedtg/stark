-- Global temporal split by ts percentile (70/15/15). Boundaries recorded for audit.
-- Ties at a boundary fall into the earlier split (ts <= boundary).
TRUNCATE dataset_split;

WITH bounds AS (
    SELECT
        percentile_disc(0.70) WITHIN GROUP (ORDER BY ts) AS train_end,
        percentile_disc(0.85) WITHIN GROUP (ORDER BY ts) AS val_end
    FROM interactions
)
INSERT INTO dataset_split (train_end_ts, val_end_ts, train_frac, val_frac, test_frac)
SELECT train_end, val_end, 0.70, 0.15, 0.15 FROM bounds;

UPDATE interactions i
SET split = CASE
    WHEN i.ts <= s.train_end_ts THEN 'train'
    WHEN i.ts <= s.val_end_ts   THEN 'val'
    ELSE 'test'
END
FROM dataset_split s;

-- Set first_seen_ts on books and users from their earliest interaction.
UPDATE books b
SET first_seen_ts = sub.min_ts
FROM (SELECT book_id, MIN(ts) AS min_ts FROM interactions GROUP BY book_id) sub
WHERE b.book_id = sub.book_id;

UPDATE users u
SET first_seen_ts = sub.min_ts
FROM (SELECT user_id, MIN(ts) AS min_ts FROM interactions GROUP BY user_id) sub
WHERE u.user_id = sub.user_id;

-- Cold items: first interaction lands strictly after the val boundary (i.e. in the test window).
CREATE OR REPLACE VIEW cold_items AS
SELECT b.book_id, b.parent_asin
FROM books b, dataset_split s
WHERE b.first_seen_ts > s.val_end_ts;
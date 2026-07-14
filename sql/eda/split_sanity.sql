-- Split counts + boundary dates + cold-item count. The leakage sanity check.
SELECT
    (SELECT COUNT(*) FROM interactions WHERE split='train') AS train_n,
    (SELECT COUNT(*) FROM interactions WHERE split='val')   AS val_n,
    (SELECT COUNT(*) FROM interactions WHERE split='test')  AS test_n,
    (SELECT train_end_ts FROM dataset_split)                AS train_end,
    (SELECT val_end_ts FROM dataset_split)                  AS val_end,
    (SELECT COUNT(*) FROM cold_items)                       AS cold_items;
-- Catalogue + interaction volume per genre. `train_interactions` is the CF-trainable signal
-- (baselines train on the train split): a genre can look big all-split yet be starved in train.
SELECT b.genre,
       COUNT(DISTINCT b.book_id)                        AS books,
       COUNT(i.id)                                      AS interactions,
       COUNT(i.id) FILTER (WHERE i.split = 'train')     AS train_interactions,
       COUNT(DISTINCT i.user_id)                        AS users
FROM books b
LEFT JOIN interactions i ON i.book_id = b.book_id
GROUP BY b.genre
ORDER BY interactions DESC;
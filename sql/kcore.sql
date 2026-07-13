-- Iterative k-core on the TRAIN split ONLY. __K__ is substituted before execution.
-- Produces cf_core_interactions (edges) and cf_core_users / cf_core_items (node sets).
DROP TABLE IF EXISTS cf_core_interactions;
CREATE TABLE cf_core_interactions AS
SELECT DISTINCT user_id, book_id FROM interactions WHERE split = 'train';

DO $$
DECLARE
    removed_users INTEGER;
    removed_items INTEGER;
BEGIN
    LOOP
        DELETE FROM cf_core_interactions c
        USING (SELECT user_id FROM cf_core_interactions GROUP BY user_id HAVING COUNT(*) < __K__) low
        WHERE c.user_id = low.user_id;
        GET DIAGNOSTICS removed_users = ROW_COUNT;

        DELETE FROM cf_core_interactions c
        USING (SELECT book_id FROM cf_core_interactions GROUP BY book_id HAVING COUNT(*) < __K__) low
        WHERE c.book_id = low.book_id;
        GET DIAGNOSTICS removed_items = ROW_COUNT;

        EXIT WHEN removed_users = 0 AND removed_items = 0;
    END LOOP;
END $$;

DROP TABLE IF EXISTS cf_core_users;
CREATE TABLE cf_core_users AS SELECT DISTINCT user_id FROM cf_core_interactions;
DROP TABLE IF EXISTS cf_core_items;
CREATE TABLE cf_core_items AS SELECT DISTINCT book_id FROM cf_core_interactions;
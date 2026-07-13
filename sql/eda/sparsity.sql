-- CF-core health. HEADLINE = avg edges per user/item; density is tiny at scale even when the
-- core is healthy, so it is informational only, NOT a pass/fail threshold.
SELECT
    (SELECT COUNT(*) FROM cf_core_users)          AS core_users,
    (SELECT COUNT(*) FROM cf_core_items)          AS core_items,
    (SELECT COUNT(*) FROM cf_core_interactions)   AS core_edges,
    round((SELECT COUNT(*)::numeric FROM cf_core_interactions)
      / NULLIF((SELECT COUNT(*) FROM cf_core_users), 0), 1)  AS avg_user_deg,
    round((SELECT COUNT(*)::numeric FROM cf_core_interactions)
      / NULLIF((SELECT COUNT(*) FROM cf_core_items), 0), 1)  AS avg_item_deg,
    round((SELECT COUNT(*)::numeric FROM cf_core_interactions)
      / NULLIF((SELECT COUNT(*) FROM cf_core_users)
             * (SELECT COUNT(*) FROM cf_core_items), 0), 6)  AS density;
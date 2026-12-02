{{ config(severity='warn') }}

WITH unit_stats AS (
    SELECT
        COUNT(*) FILTER (WHERE unit_concept_id IS NOT NULL AND unit_concept_id > 0)::bigint AS populated_cnt,
        COUNT(*)::bigint AS total_numeric_cnt
    FROM {{ ref('measurement') }}
    WHERE value_as_number IS NOT NULL
)
SELECT
    populated_cnt,
    total_numeric_cnt,
    ROUND((populated_cnt::numeric / NULLIF(total_numeric_cnt, 0)), 6) AS unit_completeness_rate
FROM unit_stats
WHERE total_numeric_cnt > 0
  AND (populated_cnt::double precision / total_numeric_cnt) < 0.95

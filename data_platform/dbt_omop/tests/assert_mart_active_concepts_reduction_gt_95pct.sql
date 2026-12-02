{{ config(severity='error') }}

WITH counts AS (
    SELECT
        (SELECT COUNT(*)::numeric FROM {{ ref('mart_active_concepts') }}) AS active_cnt,
        (SELECT COUNT(*)::numeric FROM {{ source('vocab', 'concept') }}) AS total_all_cnt,
        (
            SELECT COUNT(*)::numeric
            FROM {{ source('vocab', 'concept') }}
            WHERE standard_concept = 'S' AND invalid_reason IS NULL
        ) AS total_std_cnt
)
SELECT
    active_cnt,
    total_all_cnt,
    total_std_cnt,
    (1.0 - (active_cnt / NULLIF(total_all_cnt, 0))) AS reduction_vs_all,
    (1.0 - (active_cnt / NULLIF(total_std_cnt, 0))) AS reduction_vs_std
FROM counts
WHERE total_all_cnt = 0
   OR total_std_cnt = 0
   OR (1.0 - (active_cnt / total_all_cnt)) <= 0.95
   OR (1.0 - (active_cnt / total_std_cnt)) <= 0.95

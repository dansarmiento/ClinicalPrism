{{ config(severity='warn') }}

WITH domain_rates AS (
    SELECT
        'condition_occurrence'::text AS table_name,
        COUNT(*) FILTER (WHERE condition_concept_id = 0)::bigint AS unmapped_cnt,
        COUNT(*)::bigint AS total_cnt
    FROM {{ ref('condition_occurrence') }}

    UNION ALL

    SELECT
        'drug_exposure',
        COUNT(*) FILTER (WHERE drug_concept_id = 0)::bigint,
        COUNT(*)::bigint
    FROM {{ ref('drug_exposure') }}

    UNION ALL

    SELECT
        'measurement',
        COUNT(*) FILTER (WHERE measurement_concept_id = 0)::bigint,
        COUNT(*)::bigint
    FROM {{ ref('measurement') }}

    UNION ALL

    SELECT
        'procedure_occurrence',
        COUNT(*) FILTER (WHERE procedure_concept_id = 0)::bigint,
        COUNT(*)::bigint
    FROM {{ ref('procedure_occurrence') }}

    UNION ALL

    SELECT
        'observation',
        COUNT(*) FILTER (WHERE observation_concept_id = 0)::bigint,
        COUNT(*)::bigint
    FROM {{ ref('observation') }}

    UNION ALL

    SELECT
        'device_exposure',
        COUNT(*) FILTER (WHERE device_concept_id = 0)::bigint,
        COUNT(*)::bigint
    FROM {{ ref('device_exposure') }}
)
SELECT
    table_name,
    unmapped_cnt,
    total_cnt,
    ROUND((unmapped_cnt::numeric / NULLIF(total_cnt, 0)), 6) AS unmapped_rate
FROM domain_rates
WHERE total_cnt > 0
  AND (unmapped_cnt::double precision / total_cnt) > 0.01

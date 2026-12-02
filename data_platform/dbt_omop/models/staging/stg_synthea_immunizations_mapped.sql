WITH distinct_codes AS (
    SELECT DISTINCT
        'CVX'::text AS source_vocab,
        raw."CODE"::text AS source_code
    FROM {{ source('synthea_raw', 'immunizations') }} AS raw
),
code_map_raw AS (
    {{ resolve_distinct_code_map('distinct_codes', source('vocab', 'concept')) }}
),
code_map AS (
    SELECT DISTINCT
        source_vocab,
        source_code,
        standard_concept_id,
        target_domain_id,
        source_concept_id
    FROM code_map_raw
)
SELECT
    raw."PATIENT" AS patient_source_id,
    raw."ENCOUNTER" AS encounter_source_id,
    (raw."DATE" AT TIME ZONE 'UTC')::date AS start_date,
    (raw."DATE" AT TIME ZONE 'UTC')::timestamp AS start_datetime,
    (raw."DATE" AT TIME ZONE 'UTC')::date AS end_date,
    raw."CODE" AS source_code,
    cm.source_concept_id,
    cm.standard_concept_id,
    COALESCE(cm.target_domain_id, 'Drug') AS target_domain_id
FROM {{ source('synthea_raw', 'immunizations') }} AS raw
JOIN code_map AS cm
  ON cm.source_code = raw."CODE"

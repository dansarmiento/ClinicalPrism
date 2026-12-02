WITH in_scope_procedures AS (
    SELECT *
    FROM {{ source('synthea_raw', 'procedures') }}
    WHERE "SYSTEM" = 'SNOMED-CT'
),
distinct_codes AS (
    SELECT DISTINCT
        'SNOMED'::text AS source_vocab,
        raw."CODE"::text AS source_code
    FROM in_scope_procedures AS raw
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
    (raw."START" AT TIME ZONE 'UTC')::date AS start_date,
    (raw."START" AT TIME ZONE 'UTC')::timestamp AS start_datetime,
    CASE
        WHEN raw."STOP" IS NULL THEN (raw."START" AT TIME ZONE 'UTC')::date
        ELSE GREATEST((raw."START" AT TIME ZONE 'UTC')::date, (raw."STOP" AT TIME ZONE 'UTC')::date)
    END AS end_date,
    CASE
        WHEN raw."STOP" IS NULL THEN NULL::timestamp
        ELSE GREATEST((raw."START" AT TIME ZONE 'UTC')::timestamp, (raw."STOP" AT TIME ZONE 'UTC')::timestamp)
    END AS end_datetime,
    raw."CODE" AS source_code,
    cm.source_concept_id,
    cm.standard_concept_id,
    COALESCE(cm.target_domain_id, 'Procedure') AS target_domain_id
FROM in_scope_procedures AS raw
JOIN code_map AS cm
  ON cm.source_code = raw."CODE"

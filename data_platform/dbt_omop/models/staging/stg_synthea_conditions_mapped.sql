WITH distinct_codes AS (
    SELECT DISTINCT
        CASE raw."SYSTEM"
            WHEN 'SNOMED-CT' THEN 'SNOMED'
            WHEN 'ICD10' THEN 'ICD10CM'
            ELSE COALESCE(raw."SYSTEM", 'UNKNOWN')
        END::text AS source_vocab,
        raw."CODE"::text AS source_code
    FROM {{ source('synthea_raw', 'conditions') }} AS raw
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
    raw."START"::date AS start_date,
    CASE
        WHEN raw."STOP" IS NULL THEN NULL::date
        ELSE GREATEST(raw."START"::date, raw."STOP"::date)
    END AS end_date,
    raw."CODE" AS source_code,
    cm.source_concept_id,
    cm.standard_concept_id,
    COALESCE(cm.target_domain_id, 'Condition') AS target_domain_id
FROM {{ source('synthea_raw', 'conditions') }} AS raw
JOIN code_map AS cm
  ON cm.source_vocab = CASE raw."SYSTEM"
        WHEN 'SNOMED-CT' THEN 'SNOMED'
        WHEN 'ICD10' THEN 'ICD10CM'
        ELSE COALESCE(raw."SYSTEM", 'UNKNOWN')
     END
 AND cm.source_code = raw."CODE"

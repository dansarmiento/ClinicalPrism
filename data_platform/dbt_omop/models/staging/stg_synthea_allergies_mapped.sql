WITH distinct_codes AS (
    SELECT DISTINCT
        CASE
            WHEN raw."SYSTEM" IS NULL OR raw."SYSTEM" = 'Unknown' THEN 'SNOMED|RxNorm'
            WHEN raw."SYSTEM" = 'SNOMED-CT' THEN 'SNOMED'
            ELSE raw."SYSTEM"
        END::text AS source_vocab,
        raw."CODE"::text AS source_code
    FROM {{ source('synthea_raw', 'allergies') }} AS raw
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
    raw."CODE" AS source_code,
    raw."DESCRIPTION" AS source_description,
    cm.source_concept_id,
    cm.standard_concept_id,
    COALESCE(cm.target_domain_id, 'Observation') AS target_domain_id
FROM {{ source('synthea_raw', 'allergies') }} AS raw
JOIN code_map AS cm
  ON cm.source_vocab = CASE
        WHEN raw."SYSTEM" IS NULL OR raw."SYSTEM" = 'Unknown' THEN 'SNOMED|RxNorm'
        WHEN raw."SYSTEM" = 'SNOMED-CT' THEN 'SNOMED'
        ELSE raw."SYSTEM"
     END
 AND cm.source_code = raw."CODE"

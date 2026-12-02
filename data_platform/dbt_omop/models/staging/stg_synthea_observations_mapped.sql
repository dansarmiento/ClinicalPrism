WITH distinct_codes AS (
    SELECT DISTINCT
        'LOINC'::text AS source_vocab,
        raw."CODE"::text AS source_code
    FROM {{ source('synthea_raw', 'observations') }} AS raw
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
),
distinct_units AS (
    SELECT DISTINCT raw."UNITS" AS raw_unit
    FROM {{ source('synthea_raw', 'observations') }} AS raw
    WHERE raw."UNITS" IS NOT NULL AND raw."UNITS" <> ''
),
unit_map AS (
    SELECT
        du.raw_unit,
        vc.concept_id AS unit_concept_id,
        vc.concept_id AS unit_source_concept_id
    FROM distinct_units AS du
    LEFT JOIN {{ source('vocab', 'concept') }} AS vc
      ON vc.vocabulary_id = 'UCUM'
     AND vc.standard_concept = 'S'
     AND vc.invalid_reason IS NULL
     AND vc.concept_code = CASE du.raw_unit
            WHEN 'U/L' THEN '[iU]/L'
            ELSE du.raw_unit
         END
)
SELECT
    raw."PATIENT" AS patient_source_id,
    raw."ENCOUNTER" AS encounter_source_id,
    (raw."DATE" AT TIME ZONE 'UTC')::date AS obs_date,
    (raw."DATE" AT TIME ZONE 'UTC')::timestamp AS obs_datetime,
    raw."CODE" AS source_code,
    raw."CATEGORY" AS raw_category,
    raw."VALUE" AS raw_value,
    raw."UNITS" AS raw_units,
    raw."TYPE" AS raw_type,
    CASE
        WHEN raw."TYPE" = 'numeric'
         AND raw."VALUE" ~ '^[-+]?([0-9]+\.?[0-9]*|\.[0-9]+)$'
            THEN raw."VALUE"::numeric
        ELSE NULL::numeric
    END AS value_as_number,
    CASE
        WHEN raw."TYPE" = 'text' THEN LEFT(raw."VALUE", 60)
        ELSE NULL::varchar(60)
    END AS value_as_string,
    CASE
        WHEN raw."TYPE" = 'text' AND LOWER(raw."VALUE") = 'yes' THEN 4188539
        WHEN raw."TYPE" = 'text' AND LOWER(raw."VALUE") = 'no' THEN 4188540
        ELSE NULL::integer
    END AS value_as_concept_id,
    um.unit_concept_id,
    um.unit_source_concept_id,
    cm.source_concept_id,
    cm.standard_concept_id,
    COALESCE(cm.target_domain_id, 'Observation') AS target_domain_id
FROM {{ source('synthea_raw', 'observations') }} AS raw
JOIN code_map AS cm
  ON cm.source_code = raw."CODE"
LEFT JOIN unit_map AS um
  ON um.raw_unit = raw."UNITS"

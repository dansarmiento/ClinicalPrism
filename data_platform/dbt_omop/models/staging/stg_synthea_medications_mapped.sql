WITH distinct_codes AS (
    SELECT DISTINCT
        'RxNorm'::text AS source_vocab,
        raw."CODE"::text AS source_code
    FROM {{ source('synthea_raw', 'medications') }} AS raw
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
med_dates AS (
    SELECT
        raw."PATIENT" AS patient_source_id,
        raw."ENCOUNTER" AS encounter_source_id,
        (raw."START" AT TIME ZONE 'UTC')::date AS start_date,
        (raw."START" AT TIME ZONE 'UTC')::timestamp AS start_datetime,
        CASE
            WHEN raw."STOP" IS NOT NULL THEN
                GREATEST(
                    (raw."START" AT TIME ZONE 'UTC')::date,
                    (raw."STOP" AT TIME ZONE 'UTC')::date
                )
            ELSE
                GREATEST(
                    (raw."START" AT TIME ZONE 'UTC')::date,
                    LEAST(
                        (
                            (raw."START" AT TIME ZONE 'UTC')::date
                            + ((GREATEST(COALESCE(raw."DISPENSES"::integer, 1), 1) * 30 - 1) * INTERVAL '1 day')
                        )::date,
                        COALESCE(pat."DEATHDATE", DATE '{{ var("as_of_date") }}')
                    )
                )
        END AS end_date,
        CASE
            WHEN raw."STOP" IS NOT NULL THEN
                GREATEST(
                    (raw."START" AT TIME ZONE 'UTC')::timestamp,
                    (raw."STOP" AT TIME ZONE 'UTC')::timestamp
                )
            ELSE
                GREATEST(
                    (raw."START" AT TIME ZONE 'UTC')::date,
                    LEAST(
                        (
                            (raw."START" AT TIME ZONE 'UTC')::date
                            + ((GREATEST(COALESCE(raw."DISPENSES"::integer, 1), 1) * 30 - 1) * INTERVAL '1 day')
                        )::date,
                        COALESCE(pat."DEATHDATE", DATE '{{ var("as_of_date") }}')
                    )
                )::timestamp
        END AS end_datetime,
        raw."DISPENSES"::numeric AS quantity,
        raw."CODE" AS source_code,
        cm.source_concept_id,
        cm.standard_concept_id,
        COALESCE(cm.target_domain_id, 'Drug') AS target_domain_id
    FROM {{ source('synthea_raw', 'medications') }} AS raw
    JOIN {{ source('synthea_raw', 'patients') }} AS pat
      ON pat."Id" = raw."PATIENT"
    JOIN code_map AS cm
      ON cm.source_code = raw."CODE"
)
SELECT
    patient_source_id,
    encounter_source_id,
    start_date,
    start_datetime,
    end_date,
    end_datetime,
    GREATEST(1, (end_date - start_date + 1)::integer) AS days_supply,
    quantity,
    source_code,
    source_concept_id,
    standard_concept_id,
    target_domain_id
FROM med_dates

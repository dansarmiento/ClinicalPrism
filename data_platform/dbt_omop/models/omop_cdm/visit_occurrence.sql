{{
    config(
        post_hook=[
            "{{ set_not_null(['visit_occurrence_id', 'person_id', 'visit_concept_id', 'visit_start_date', 'visit_end_date', 'visit_type_concept_id']) }}",
            "{{ add_pk('xpk_visit_occurrence', 'visit_occurrence_id', 'omop_cdm') }}",
            "{{ add_index('idx_visit_person_id_1', '(person_id ASC)') }}",
            "{{ add_index('idx_visit_concept_id_1', '(visit_concept_id ASC)') }}",
            "{{ add_index('idx_visit_concept_date_person', '(visit_concept_id, visit_start_date, person_id)') }}",
        ]
    )
}}

WITH ordered_visits AS (
    SELECT
        ROW_NUMBER() OVER (ORDER BY pe.person_id, e."START", e."Id")::integer AS visit_occurrence_id,
        pe.person_id::integer AS person_id,
        CASE LOWER(COALESCE(e."ENCOUNTERCLASS", ''))
            WHEN 'inpatient' THEN 9201
            WHEN 'ambulatory' THEN 9202
            WHEN 'outpatient' THEN 9202
            WHEN 'wellness' THEN 9202
            WHEN 'emergency' THEN 9203
            WHEN 'urgentcare' THEN 8782
            WHEN 'home' THEN 581476
            WHEN 'virtual' THEN 722455
            WHEN 'hospice' THEN 8546
            WHEN 'snf' THEN 8863
            ELSE 9202
        END::integer AS visit_concept_id,
        (e."START" AT TIME ZONE 'UTC')::date AS visit_start_date,
        (e."START" AT TIME ZONE 'UTC')::timestamp AS visit_start_datetime,
        GREATEST(
            (e."START" AT TIME ZONE 'UTC')::date,
            LEAST(
                COALESCE((e."STOP" AT TIME ZONE 'UTC')::date, (e."START" AT TIME ZONE 'UTC')::date),
                COALESCE(d.death_date, DATE '{{ var("as_of_date") }}')
            )
        ) AS visit_end_date,
        GREATEST(
            (e."START" AT TIME ZONE 'UTC')::timestamp,
            LEAST(
                COALESCE((e."STOP" AT TIME ZONE 'UTC')::timestamp, (e."START" AT TIME ZONE 'UTC')::timestamp),
                (COALESCE(d.death_date, DATE '{{ var("as_of_date") }}') + INTERVAL '23 hours 59 minutes 59 seconds')::timestamp
            )
        ) AS visit_end_datetime,
        32817::integer AS visit_type_concept_id,
        pr.provider_id::integer AS provider_id,
        cs.care_site_id::integer AS care_site_id,
        LEFT(e."Id", 50)::varchar(50) AS visit_source_value,
        NULL::integer AS visit_source_concept_id,
        NULL::integer AS admitted_from_concept_id,
        NULL::varchar(50) AS admitted_from_source_value,
        NULL::integer AS discharged_to_concept_id,
        NULL::varchar(50) AS discharged_to_source_value
    FROM {{ source('synthea_raw', 'encounters') }} AS e
    JOIN {{ ref('person') }} AS pe
      ON pe.person_source_value = LEFT(e."PATIENT", 50)
    LEFT JOIN {{ ref('death') }} AS d
      ON d.person_id = pe.person_id
    LEFT JOIN {{ ref('provider') }} AS pr
      ON pr.provider_source_value = LEFT(e."PROVIDER", 50)
    LEFT JOIN {{ ref('care_site') }} AS cs
      ON cs.care_site_source_value = LEFT(e."ORGANIZATION", 50)
)
SELECT
    visit_occurrence_id,
    person_id,
    visit_concept_id,
    visit_start_date,
    visit_start_datetime,
    visit_end_date,
    visit_end_datetime,
    visit_type_concept_id,
    provider_id,
    care_site_id,
    visit_source_value,
    visit_source_concept_id,
    admitted_from_concept_id,
    admitted_from_source_value,
    discharged_to_concept_id,
    discharged_to_source_value,
    LAG(visit_occurrence_id) OVER (
        PARTITION BY person_id
        ORDER BY visit_start_date, visit_start_datetime, visit_occurrence_id
    )::integer AS preceding_visit_occurrence_id
FROM ordered_visits

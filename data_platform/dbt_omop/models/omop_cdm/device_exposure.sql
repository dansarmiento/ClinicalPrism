{{
    config(
        post_hook=[
            "{{ set_not_null(['device_exposure_id', 'person_id', 'device_concept_id', 'device_exposure_start_date', 'device_type_concept_id']) }}",
            "{{ add_pk('xpk_device_exposure', 'device_exposure_id', 'omop_cdm') }}",
            "{{ add_index('idx_device_person_id_1', '(person_id ASC)') }}",
            "{{ add_index('idx_device_concept_id_1', '(device_concept_id ASC)') }}",
            "{{ add_index('idx_device_visit_id_1', '(visit_occurrence_id ASC)') }}",
        ]
    )
}}

WITH routed_devices AS (
    SELECT
        d.patient_source_id,
        d.encounter_source_id,
        d.standard_concept_id AS device_concept_id,
        d.start_date AS device_exposure_start_date,
        d.start_datetime AS device_exposure_start_datetime,
        d.end_date AS device_exposure_end_date,
        d.end_datetime AS device_exposure_end_datetime,
        d.unique_device_id,
        d.source_code,
        d.source_concept_id
    FROM {{ ref('stg_synthea_devices_mapped') }} AS d
    WHERE d.target_domain_id = 'Device' OR d.standard_concept_id = 0

    UNION ALL

    SELECT
        p.patient_source_id,
        p.encounter_source_id,
        p.standard_concept_id AS device_concept_id,
        p.start_date AS device_exposure_start_date,
        p.start_datetime AS device_exposure_start_datetime,
        p.end_date AS device_exposure_end_date,
        p.end_datetime AS device_exposure_end_datetime,
        NULL::text AS unique_device_id,
        p.source_code,
        p.source_concept_id
    FROM {{ ref('stg_synthea_procedures_mapped') }} AS p
    WHERE p.target_domain_id = 'Device' AND p.standard_concept_id > 0
)
SELECT
    ROW_NUMBER() OVER (
        ORDER BY
            pe.person_id,
            rd.device_exposure_start_date,
            rd.device_exposure_start_datetime NULLS LAST,
            rd.device_concept_id,
            rd.source_code,
            rd.unique_device_id NULLS LAST,
            rd.encounter_source_id NULLS LAST,
            rd.source_concept_id
    )::integer AS device_exposure_id,
    pe.person_id::integer AS person_id,
    rd.device_concept_id::integer AS device_concept_id,
    rd.device_exposure_start_date::date AS device_exposure_start_date,
    rd.device_exposure_start_datetime::timestamp AS device_exposure_start_datetime,
    rd.device_exposure_end_date::date AS device_exposure_end_date,
    rd.device_exposure_end_datetime::timestamp AS device_exposure_end_datetime,
    32817::integer AS device_type_concept_id,
    LEFT(NULLIF(rd.unique_device_id, ''), 255)::varchar(255) AS unique_device_id,
    NULL::varchar(255) AS production_id,
    1::integer AS quantity,
    v.provider_id::integer AS provider_id,
    v.visit_occurrence_id::integer AS visit_occurrence_id,
    NULL::integer AS visit_detail_id,
    LEFT(rd.source_code, 50)::varchar(50) AS device_source_value,
    NULLIF(rd.source_concept_id, 0)::integer AS device_source_concept_id,
    NULL::integer AS unit_concept_id,
    NULL::varchar(50) AS unit_source_value,
    NULL::integer AS unit_source_concept_id
FROM routed_devices AS rd
JOIN {{ ref('person') }} AS pe
  ON pe.person_source_value = LEFT(rd.patient_source_id, 50)
LEFT JOIN {{ ref('visit_occurrence') }} AS v
  ON v.visit_source_value = LEFT(rd.encounter_source_id, 50)

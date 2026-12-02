{{
    config(
        post_hook=[
            "{{ set_not_null(['measurement_id', 'person_id', 'measurement_concept_id', 'measurement_date', 'measurement_type_concept_id']) }}",
            "{{ add_pk('xpk_measurement', 'measurement_id', 'omop_cdm') }}",
            "{{ add_index('idx_measurement_person_id_1', '(person_id ASC)') }}",
            "{{ add_index('idx_measurement_concept_id_1', '(measurement_concept_id ASC)') }}",
            "{{ add_index('idx_measurement_visit_id_1', '(visit_occurrence_id ASC)') }}",
            "{{ add_index('idx_measurement_concept_date_person', '(measurement_concept_id, measurement_date, person_id)') }}",
        ]
    )
}}

WITH routed_measurements AS (
    SELECT
        o.patient_source_id,
        o.encounter_source_id,
        o.standard_concept_id AS measurement_concept_id,
        o.obs_date AS measurement_date,
        o.obs_datetime AS measurement_datetime,
        o.value_as_number,
        o.value_as_concept_id,
        o.unit_concept_id,
        o.unit_source_concept_id,
        o.raw_category,
        o.raw_type,
        o.raw_units,
        o.raw_value,
        o.source_code,
        o.source_concept_id
    FROM {{ ref('stg_synthea_observations_mapped') }} AS o
    WHERE o.target_domain_id = 'Measurement' AND o.standard_concept_id > 0

    UNION ALL

    SELECT
        c.patient_source_id,
        c.encounter_source_id,
        c.standard_concept_id AS measurement_concept_id,
        c.start_date AS measurement_date,
        c.start_date::timestamp AS measurement_datetime,
        NULL::numeric AS value_as_number,
        NULL::integer AS value_as_concept_id,
        NULL::integer AS unit_concept_id,
        NULL::integer AS unit_source_concept_id,
        'condition'::text AS raw_category,
        NULL::text AS raw_type,
        NULL::text AS raw_units,
        NULL::text AS raw_value,
        c.source_code,
        c.source_concept_id
    FROM {{ ref('stg_synthea_conditions_mapped') }} AS c
    WHERE c.target_domain_id = 'Measurement' AND c.standard_concept_id > 0

    UNION ALL

    SELECT
        p.patient_source_id,
        p.encounter_source_id,
        p.standard_concept_id AS measurement_concept_id,
        p.start_date AS measurement_date,
        p.start_datetime AS measurement_datetime,
        NULL::numeric AS value_as_number,
        NULL::integer AS value_as_concept_id,
        NULL::integer AS unit_concept_id,
        NULL::integer AS unit_source_concept_id,
        'procedure'::text AS raw_category,
        NULL::text AS raw_type,
        NULL::text AS raw_units,
        NULL::text AS raw_value,
        p.source_code,
        p.source_concept_id
    FROM {{ ref('stg_synthea_procedures_mapped') }} AS p
    WHERE p.target_domain_id = 'Measurement' AND p.standard_concept_id > 0
)
SELECT
    ROW_NUMBER() OVER (
        ORDER BY
            pe.person_id,
            rm.measurement_date,
            rm.measurement_datetime NULLS LAST,
            rm.measurement_concept_id,
            rm.source_code,
            rm.encounter_source_id NULLS LAST,
            rm.raw_category NULLS LAST,
            rm.raw_type NULLS LAST,
            rm.raw_value NULLS LAST,
            rm.raw_units NULLS LAST,
            rm.value_as_concept_id NULLS LAST,
            rm.source_concept_id
    )::integer AS measurement_id,
    pe.person_id::integer AS person_id,
    rm.measurement_concept_id::integer AS measurement_concept_id,
    rm.measurement_date::date AS measurement_date,
    rm.measurement_datetime::timestamp AS measurement_datetime,
    TO_CHAR(rm.measurement_datetime, 'HH24:MI:SS')::varchar(10) AS measurement_time,
    32817::integer AS measurement_type_concept_id,
    NULL::integer AS operator_concept_id,
    rm.value_as_number::numeric AS value_as_number,
    rm.value_as_concept_id::integer AS value_as_concept_id,
    rm.unit_concept_id::integer AS unit_concept_id,
    NULL::numeric AS range_low,
    NULL::numeric AS range_high,
    v.provider_id::integer AS provider_id,
    v.visit_occurrence_id::integer AS visit_occurrence_id,
    NULL::integer AS visit_detail_id,
    LEFT(rm.source_code, 50)::varchar(50) AS measurement_source_value,
    NULLIF(rm.source_concept_id, 0)::integer AS measurement_source_concept_id,
    LEFT(NULLIF(rm.raw_units, ''), 50)::varchar(50) AS unit_source_value,
    rm.unit_source_concept_id::integer AS unit_source_concept_id,
    LEFT(NULLIF(rm.raw_value, ''), 50)::varchar(50) AS value_source_value,
    NULL::bigint AS measurement_event_id,
    NULL::integer AS meas_event_field_concept_id
FROM routed_measurements AS rm
JOIN {{ ref('person') }} AS pe
  ON pe.person_source_value = LEFT(rm.patient_source_id, 50)
LEFT JOIN {{ ref('visit_occurrence') }} AS v
  ON v.visit_source_value = LEFT(rm.encounter_source_id, 50)

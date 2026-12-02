{{
    config(
        post_hook=[
            "{{ set_not_null(['condition_occurrence_id', 'person_id', 'condition_concept_id', 'condition_start_date', 'condition_type_concept_id']) }}",
            "{{ add_pk('xpk_condition_occurrence', 'condition_occurrence_id', 'omop_cdm') }}",
            "{{ add_index('idx_condition_person_id_1', '(person_id ASC)') }}",
            "{{ add_index('idx_condition_concept_id_1', '(condition_concept_id ASC)') }}",
            "{{ add_index('idx_condition_visit_id_1', '(visit_occurrence_id ASC)') }}",
            "{{ add_index('idx_condition_concept_date_person', '(condition_concept_id, condition_start_date, person_id)') }}",
        ]
    )
}}

WITH routed_conditions AS (
    SELECT
        c.patient_source_id,
        c.encounter_source_id,
        c.standard_concept_id AS condition_concept_id,
        c.start_date AS condition_start_date,
        c.start_date::timestamp AS condition_start_datetime,
        c.end_date AS condition_end_date,
        c.end_date::timestamp AS condition_end_datetime,
        c.source_code,
        c.source_concept_id
    FROM {{ ref('stg_synthea_conditions_mapped') }} AS c
    WHERE c.target_domain_id = 'Condition' OR c.standard_concept_id = 0

    UNION ALL

    SELECT
        p.patient_source_id,
        p.encounter_source_id,
        p.standard_concept_id AS condition_concept_id,
        p.start_date AS condition_start_date,
        p.start_datetime AS condition_start_datetime,
        p.end_date AS condition_end_date,
        p.end_datetime AS condition_end_datetime,
        p.source_code,
        p.source_concept_id
    FROM {{ ref('stg_synthea_procedures_mapped') }} AS p
    WHERE p.target_domain_id = 'Condition' AND p.standard_concept_id > 0
)
SELECT
    ROW_NUMBER() OVER (
        ORDER BY
            pe.person_id,
            rc.condition_start_date,
            rc.condition_start_datetime NULLS LAST,
            rc.condition_end_date NULLS LAST,
            rc.condition_concept_id,
            rc.source_code,
            rc.encounter_source_id NULLS LAST,
            rc.source_concept_id
    )::integer AS condition_occurrence_id,
    pe.person_id::integer AS person_id,
    rc.condition_concept_id::integer AS condition_concept_id,
    rc.condition_start_date::date AS condition_start_date,
    rc.condition_start_datetime::timestamp AS condition_start_datetime,
    rc.condition_end_date::date AS condition_end_date,
    rc.condition_end_datetime::timestamp AS condition_end_datetime,
    32817::integer AS condition_type_concept_id,
    NULL::integer AS condition_status_concept_id,
    NULL::varchar(20) AS stop_reason,
    v.provider_id::integer AS provider_id,
    v.visit_occurrence_id::integer AS visit_occurrence_id,
    NULL::integer AS visit_detail_id,
    LEFT(rc.source_code, 50)::varchar(50) AS condition_source_value,
    NULLIF(rc.source_concept_id, 0)::integer AS condition_source_concept_id,
    NULL::varchar(50) AS condition_status_source_value
FROM routed_conditions AS rc
JOIN {{ ref('person') }} AS pe
  ON pe.person_source_value = LEFT(rc.patient_source_id, 50)
LEFT JOIN {{ ref('visit_occurrence') }} AS v
  ON v.visit_source_value = LEFT(rc.encounter_source_id, 50)

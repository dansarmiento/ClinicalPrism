{{
    config(
        post_hook=[
            "{{ set_not_null(['procedure_occurrence_id', 'person_id', 'procedure_concept_id', 'procedure_date', 'procedure_type_concept_id']) }}",
            "{{ add_pk('xpk_procedure_occurrence', 'procedure_occurrence_id', 'omop_cdm') }}",
            "{{ add_index('idx_procedure_person_id_1', '(person_id ASC)') }}",
            "{{ add_index('idx_procedure_concept_id_1', '(procedure_concept_id ASC)') }}",
            "{{ add_index('idx_procedure_visit_id_1', '(visit_occurrence_id ASC)') }}",
            "{{ add_index('idx_procedure_concept_date_person', '(procedure_concept_id, procedure_date, person_id)') }}",
        ]
    )
}}

WITH routed_procedures AS (
    SELECT
        p.patient_source_id,
        p.encounter_source_id,
        p.standard_concept_id AS procedure_concept_id,
        p.start_date AS procedure_date,
        p.start_datetime AS procedure_datetime,
        p.end_date AS procedure_end_date,
        p.end_datetime AS procedure_end_datetime,
        p.source_code,
        p.source_concept_id
    FROM {{ ref('stg_synthea_procedures_mapped') }} AS p
    WHERE p.target_domain_id = 'Procedure' OR p.standard_concept_id = 0

    UNION ALL

    SELECT
        c.patient_source_id,
        c.encounter_source_id,
        c.standard_concept_id AS procedure_concept_id,
        c.start_date AS procedure_date,
        c.start_date::timestamp AS procedure_datetime,
        c.end_date AS procedure_end_date,
        c.end_date::timestamp AS procedure_end_datetime,
        c.source_code,
        c.source_concept_id
    FROM {{ ref('stg_synthea_conditions_mapped') }} AS c
    WHERE c.target_domain_id = 'Procedure' AND c.standard_concept_id > 0

    UNION ALL

    SELECT
        o.patient_source_id,
        o.encounter_source_id,
        o.standard_concept_id AS procedure_concept_id,
        o.obs_date AS procedure_date,
        o.obs_datetime AS procedure_datetime,
        o.obs_date AS procedure_end_date,
        o.obs_datetime AS procedure_end_datetime,
        o.source_code,
        o.source_concept_id
    FROM {{ ref('stg_synthea_observations_mapped') }} AS o
    WHERE o.target_domain_id = 'Procedure' AND o.standard_concept_id > 0
)
SELECT
    ROW_NUMBER() OVER (
        ORDER BY
            pe.person_id,
            rp.procedure_date,
            rp.procedure_datetime NULLS LAST,
            rp.procedure_end_date NULLS LAST,
            rp.procedure_concept_id,
            rp.source_code,
            rp.encounter_source_id NULLS LAST,
            rp.source_concept_id
    )::integer AS procedure_occurrence_id,
    pe.person_id::integer AS person_id,
    rp.procedure_concept_id::integer AS procedure_concept_id,
    rp.procedure_date::date AS procedure_date,
    rp.procedure_datetime::timestamp AS procedure_datetime,
    rp.procedure_end_date::date AS procedure_end_date,
    rp.procedure_end_datetime::timestamp AS procedure_end_datetime,
    32817::integer AS procedure_type_concept_id,
    NULL::integer AS modifier_concept_id,
    1::integer AS quantity,
    v.provider_id::integer AS provider_id,
    v.visit_occurrence_id::integer AS visit_occurrence_id,
    NULL::integer AS visit_detail_id,
    LEFT(rp.source_code, 50)::varchar(50) AS procedure_source_value,
    NULLIF(rp.source_concept_id, 0)::integer AS procedure_source_concept_id,
    NULL::varchar(50) AS modifier_source_value
FROM routed_procedures AS rp
JOIN {{ ref('person') }} AS pe
  ON pe.person_source_value = LEFT(rp.patient_source_id, 50)
LEFT JOIN {{ ref('visit_occurrence') }} AS v
  ON v.visit_source_value = LEFT(rp.encounter_source_id, 50)

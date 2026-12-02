{{
    config(
        post_hook=[
            "{{ set_not_null(['observation_id', 'person_id', 'observation_concept_id', 'observation_date', 'observation_type_concept_id']) }}",
            "{{ add_pk('xpk_observation', 'observation_id', 'omop_cdm') }}",
            "{{ add_index('idx_observation_person_id_1', '(person_id ASC)') }}",
            "{{ add_index('idx_observation_concept_id_1', '(observation_concept_id ASC)') }}",
            "{{ add_index('idx_observation_visit_id_1', '(visit_occurrence_id ASC)') }}",
            "{{ add_index('idx_observation_concept_date_person', '(observation_concept_id, observation_date, person_id)') }}",
        ]
    )
}}

WITH routed_observations AS (
    SELECT
        o.patient_source_id,
        o.encounter_source_id,
        o.standard_concept_id AS observation_concept_id,
        o.obs_date AS observation_date,
        o.obs_datetime AS observation_datetime,
        o.value_as_number,
        o.value_as_string,
        o.value_as_concept_id,
        o.unit_concept_id,
        o.raw_category,
        o.raw_type,
        o.raw_units,
        o.raw_value,
        o.source_code,
        o.source_concept_id
    FROM {{ ref('stg_synthea_observations_mapped') }} AS o
    WHERE o.target_domain_id IN ('Observation', 'Note') OR o.standard_concept_id = 0

    UNION ALL

    SELECT
        c.patient_source_id,
        c.encounter_source_id,
        c.standard_concept_id AS observation_concept_id,
        c.start_date AS observation_date,
        c.start_date::timestamp AS observation_datetime,
        NULL::numeric AS value_as_number,
        NULL::varchar(60) AS value_as_string,
        NULL::integer AS value_as_concept_id,
        NULL::integer AS unit_concept_id,
        'condition'::text AS raw_category,
        NULL::text AS raw_type,
        NULL::text AS raw_units,
        NULL::text AS raw_value,
        c.source_code,
        c.source_concept_id
    FROM {{ ref('stg_synthea_conditions_mapped') }} AS c
    WHERE c.target_domain_id IN ('Observation', 'Episode') AND c.standard_concept_id > 0

    UNION ALL

    SELECT
        p.patient_source_id,
        p.encounter_source_id,
        p.standard_concept_id AS observation_concept_id,
        p.start_date AS observation_date,
        p.start_datetime AS observation_datetime,
        NULL::numeric AS value_as_number,
        NULL::varchar(60) AS value_as_string,
        NULL::integer AS value_as_concept_id,
        NULL::integer AS unit_concept_id,
        'procedure'::text AS raw_category,
        NULL::text AS raw_type,
        NULL::text AS raw_units,
        NULL::text AS raw_value,
        p.source_code,
        p.source_concept_id
    FROM {{ ref('stg_synthea_procedures_mapped') }} AS p
    WHERE p.target_domain_id = 'Observation' AND p.standard_concept_id > 0

    UNION ALL

    -- M-3: Drug-domain allergy substances use standard Observation concept 439224 ('Allergy to drug')
    -- and retain the RxNorm allergen concept in value_as_concept_id.
    SELECT
        a.patient_source_id,
        a.encounter_source_id,
        CASE
            WHEN a.target_domain_id = 'Drug' AND a.standard_concept_id > 0 THEN 439224
            ELSE a.standard_concept_id
        END::integer AS observation_concept_id,
        a.start_date AS observation_date,
        a.start_date::timestamp AS observation_datetime,
        NULL::numeric AS value_as_number,
        LEFT(a.source_description, 60)::varchar(60) AS value_as_string,
        CASE
            WHEN a.target_domain_id = 'Drug' AND a.standard_concept_id > 0 THEN a.standard_concept_id
            ELSE NULL::integer
        END AS value_as_concept_id,
        NULL::integer AS unit_concept_id,
        'allergy'::text AS raw_category,
        NULL::text AS raw_type,
        NULL::text AS raw_units,
        LEFT(a.source_description, 50)::text AS raw_value,
        a.source_code,
        a.source_concept_id
    FROM {{ ref('stg_synthea_allergies_mapped') }} AS a
)
SELECT
    ROW_NUMBER() OVER (
        ORDER BY
            pe.person_id,
            ro.observation_date,
            ro.observation_datetime NULLS LAST,
            ro.observation_concept_id,
            ro.source_code,
            ro.encounter_source_id NULLS LAST,
            ro.raw_category NULLS LAST,
            ro.raw_type NULLS LAST,
            ro.raw_value NULLS LAST,
            ro.raw_units NULLS LAST,
            ro.value_as_concept_id NULLS LAST,
            ro.source_concept_id
    )::integer AS observation_id,
    pe.person_id::integer AS person_id,
    ro.observation_concept_id::integer AS observation_concept_id,
    ro.observation_date::date AS observation_date,
    ro.observation_datetime::timestamp AS observation_datetime,
    32817::integer AS observation_type_concept_id,
    ro.value_as_number::numeric AS value_as_number,
    ro.value_as_string::varchar(60) AS value_as_string,
    ro.value_as_concept_id::integer AS value_as_concept_id,
    NULL::integer AS qualifier_concept_id,
    ro.unit_concept_id::integer AS unit_concept_id,
    v.provider_id::integer AS provider_id,
    v.visit_occurrence_id::integer AS visit_occurrence_id,
    NULL::integer AS visit_detail_id,
    LEFT(ro.source_code, 50)::varchar(50) AS observation_source_value,
    NULLIF(ro.source_concept_id, 0)::integer AS observation_source_concept_id,
    LEFT(NULLIF(ro.raw_units, ''), 50)::varchar(50) AS unit_source_value,
    NULL::varchar(50) AS qualifier_source_value,
    LEFT(NULLIF(ro.raw_value, ''), 50)::varchar(50) AS value_source_value,
    NULL::bigint AS observation_event_id,
    NULL::integer AS obs_event_field_concept_id
FROM routed_observations AS ro
JOIN {{ ref('person') }} AS pe
  ON pe.person_source_value = LEFT(ro.patient_source_id, 50)
LEFT JOIN {{ ref('visit_occurrence') }} AS v
  ON v.visit_source_value = LEFT(ro.encounter_source_id, 50)

{{
    config(
        post_hook=[
            "{{ set_not_null(['observation_id', 'person_id', 'observation_concept_id', 'observation_name', 'observation_date', 'age_at_observation']) }}",
            "{{ add_pk('xpk_mart_observations', 'observation_id', 'analytics_mart') }}",
            "{{ add_index('idx_mart_observations_concept_date_person', '(observation_concept_id, observation_date, person_id)') }}",
            "{{ add_index('idx_mart_observations_person', '(person_id)') }}",
        ]
    )
}}

SELECT
    o.observation_id,
    o.person_id,
    o.visit_occurrence_id,
    o.observation_concept_id,
    oc.concept_name AS observation_name,
    o.observation_date,
    GREATEST(
        0,
        EXTRACT(YEAR FROM AGE(o.observation_date, pe.birth_datetime::date))
    )::integer AS age_at_observation,
    o.value_as_number,
    o.value_as_string,
    NULLIF(o.value_as_concept_id, 0)::integer AS value_as_concept_id,
    vc.concept_name AS value_as_concept_name,
    NULLIF(o.unit_concept_id, 0)::integer AS unit_concept_id,
    uc.concept_name AS unit_name
FROM {{ ref('observation') }} AS o
JOIN {{ ref('person') }} AS pe
  ON pe.person_id = o.person_id
JOIN {{ source('vocab', 'concept') }} AS oc
  ON oc.concept_id = o.observation_concept_id
LEFT JOIN {{ source('vocab', 'concept') }} AS vc
  ON vc.concept_id = NULLIF(o.value_as_concept_id, 0)
LEFT JOIN {{ source('vocab', 'concept') }} AS uc
  ON uc.concept_id = NULLIF(o.unit_concept_id, 0)
WHERE o.observation_concept_id > 0

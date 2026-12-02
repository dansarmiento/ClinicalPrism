{{
    config(
        post_hook=[
            "{{ set_not_null(['condition_occurrence_id', 'person_id', 'condition_concept_id', 'condition_name', 'condition_start_date', 'onset_year_month', 'age_at_onset', 'is_within_observation_period']) }}",
            "{{ add_pk('xpk_mart_conditions', 'condition_occurrence_id', 'analytics_mart') }}",
            "{{ add_index('idx_mart_conditions_concept_date_person', '(condition_concept_id, condition_start_date, person_id)') }}",
            "{{ add_index('idx_mart_conditions_person_date', '(person_id, condition_start_date)') }}",
        ]
    )
}}

SELECT
    co.condition_occurrence_id,
    co.person_id,
    co.visit_occurrence_id,
    co.condition_concept_id,
    cc.concept_name AS condition_name,
    co.condition_start_date,
    co.condition_end_date,
    TO_CHAR(co.condition_start_date, 'YYYY-MM')::varchar(7) AS onset_year_month,
    GREATEST(
        0,
        EXTRACT(YEAR FROM AGE(co.condition_start_date, pe.birth_datetime::date))
    )::integer AS age_at_onset,
    NULLIF(vo.visit_concept_id, 0)::integer AS visit_concept_id,
    vc.concept_name AS visit_name,
    (
        co.condition_start_date >= op.observation_period_start_date
        AND co.condition_start_date <= op.observation_period_end_date
    ) AS is_within_observation_period
FROM {{ ref('condition_occurrence') }} AS co
JOIN {{ ref('person') }} AS pe
  ON pe.person_id = co.person_id
JOIN {{ ref('observation_period') }} AS op
  ON op.person_id = co.person_id
JOIN {{ source('vocab', 'concept') }} AS cc
  ON cc.concept_id = co.condition_concept_id
LEFT JOIN {{ ref('visit_occurrence') }} AS vo
  ON vo.visit_occurrence_id = co.visit_occurrence_id
LEFT JOIN {{ source('vocab', 'concept') }} AS vc
  ON vc.concept_id = NULLIF(vo.visit_concept_id, 0)
WHERE co.condition_concept_id > 0

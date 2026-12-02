{{
    config(
        post_hook=[
            "{{ set_not_null(['observation_period_id', 'person_id', 'observation_period_start_date', 'observation_period_end_date', 'period_type_concept_id']) }}",
            "{{ add_pk('xpk_observation_period', 'observation_period_id', 'omop_cdm') }}",
            "{{ add_index('idx_observation_period_id_1', '(person_id ASC)') }}",
        ]
    )
}}

WITH event_bounds AS (
    SELECT person_id, MIN(visit_start_date) AS min_dt, MAX(visit_end_date) AS max_dt
    FROM {{ ref('visit_occurrence') }}
    GROUP BY person_id

    UNION ALL

    SELECT person_id, MIN(condition_start_date) AS min_dt, MAX(COALESCE(condition_end_date, condition_start_date)) AS max_dt
    FROM {{ ref('condition_occurrence') }}
    GROUP BY person_id

    UNION ALL

    SELECT person_id, MIN(drug_exposure_start_date) AS min_dt, MAX(drug_exposure_end_date) AS max_dt
    FROM {{ ref('drug_exposure') }}
    GROUP BY person_id

    UNION ALL

    SELECT person_id, MIN(procedure_date) AS min_dt, MAX(COALESCE(procedure_end_date, procedure_date)) AS max_dt
    FROM {{ ref('procedure_occurrence') }}
    GROUP BY person_id

    UNION ALL

    SELECT person_id, MIN(measurement_date) AS min_dt, MAX(measurement_date) AS max_dt
    FROM {{ ref('measurement') }}
    GROUP BY person_id

    UNION ALL

    SELECT person_id, MIN(observation_date) AS min_dt, MAX(observation_date) AS max_dt
    FROM {{ ref('observation') }}
    GROUP BY person_id
),
person_spans AS (
    SELECT
        person_id,
        MIN(min_dt) AS min_event_date,
        MAX(max_dt) AS max_event_date
    FROM event_bounds
    GROUP BY person_id
)
SELECT
    pe.person_id::integer AS observation_period_id,
    pe.person_id::integer AS person_id,
    LEAST(
        GREATEST(
            pe.birth_datetime::date,
            COALESCE(ps.min_event_date, pe.birth_datetime::date)
        ),
        COALESCE(d.death_date, DATE '{{ var("as_of_date") }}')
    )::date AS observation_period_start_date,
    GREATEST(
        LEAST(
            GREATEST(
                pe.birth_datetime::date,
                COALESCE(ps.min_event_date, pe.birth_datetime::date)
            ),
            COALESCE(d.death_date, DATE '{{ var("as_of_date") }}')
        ),
        LEAST(
            COALESCE(d.death_date, DATE '{{ var("as_of_date") }}'),
            COALESCE(ps.max_event_date, COALESCE(d.death_date, DATE '{{ var("as_of_date") }}'))
        )
    )::date AS observation_period_end_date,
    32817::integer AS period_type_concept_id
FROM {{ ref('person') }} AS pe
LEFT JOIN person_spans AS ps
  ON ps.person_id = pe.person_id
LEFT JOIN {{ ref('death') }} AS d
  ON d.person_id = pe.person_id

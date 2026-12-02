{{
    config(
        post_hook=[
            "{{ set_not_null(['person_id', 'gender_concept_id', 'gender_name', 'birth_year', 'birth_date', 'is_deceased', 'age_years', 'age_band', 'observation_period_start_date', 'observation_period_end_date', 'observation_days', 'enrolled_years']) }}",
            "{{ add_pk('xpk_mart_patient_summary', 'person_id', 'analytics_mart') }}",
            "{{ add_index('idx_mart_patient_summary_age_gender', '(age_band, gender_concept_id)') }}",
        ]
    )
}}

WITH visit_counts AS (
    SELECT person_id, COUNT(*)::integer AS visit_count
    FROM {{ ref('visit_occurrence') }}
    WHERE visit_concept_id > 0
    GROUP BY person_id
),
condition_counts AS (
    SELECT person_id, COUNT(*)::integer AS condition_count
    FROM {{ ref('condition_occurrence') }}
    WHERE condition_concept_id > 0
    GROUP BY person_id
),
drug_counts AS (
    SELECT person_id, COUNT(*)::integer AS drug_exposure_count
    FROM {{ ref('drug_exposure') }}
    WHERE drug_concept_id > 0
    GROUP BY person_id
),
measurement_counts AS (
    SELECT person_id, COUNT(*)::integer AS measurement_count
    FROM {{ ref('measurement') }}
    WHERE measurement_concept_id > 0
    GROUP BY person_id
),
procedure_counts AS (
    SELECT person_id, COUNT(*)::integer AS procedure_count
    FROM {{ ref('procedure_occurrence') }}
    WHERE procedure_concept_id > 0
    GROUP BY person_id
),
observation_counts AS (
    SELECT person_id, COUNT(*)::integer AS observation_count
    FROM {{ ref('observation') }}
    WHERE observation_concept_id > 0
    GROUP BY person_id
),
base_patients AS (
    SELECT
        pe.person_id,
        NULLIF(pe.gender_concept_id, 0)::integer AS gender_concept_id,
        cg.concept_name AS gender_name,
        NULLIF(pe.race_concept_id, 0)::integer AS race_concept_id,
        cr.concept_name AS race_name,
        NULLIF(pe.ethnicity_concept_id, 0)::integer AS ethnicity_concept_id,
        ce.concept_name AS ethnicity_name,
        pe.year_of_birth::integer AS birth_year,
        pe.birth_datetime::date AS birth_date,
        d.death_date::date AS death_date,
        (d.death_date IS NOT NULL) AS is_deceased,
        GREATEST(
            0,
            EXTRACT(
                YEAR FROM AGE(
                    COALESCE(d.death_date, DATE '{{ var("as_of_date") }}'),
                    pe.birth_datetime::date
                )
            )
        )::integer AS age_years,
        op.observation_period_start_date,
        op.observation_period_end_date,
        (op.observation_period_end_date - op.observation_period_start_date + 1)::integer AS observation_days,
        ROUND(
            (op.observation_period_end_date - op.observation_period_start_date + 1)::numeric / 365.25,
            2
        ) AS enrolled_years,
        COALESCE(vc.visit_count, 0)::integer AS visit_count,
        COALESCE(cc.condition_count, 0)::integer AS condition_count,
        COALESCE(dc.drug_exposure_count, 0)::integer AS drug_exposure_count,
        COALESCE(mc.measurement_count, 0)::integer AS measurement_count,
        COALESCE(pc.procedure_count, 0)::integer AS procedure_count,
        COALESCE(oc.observation_count, 0)::integer AS observation_count
    FROM {{ ref('person') }} AS pe
    LEFT JOIN {{ source('vocab', 'concept') }} AS cg
      ON cg.concept_id = NULLIF(pe.gender_concept_id, 0)
    LEFT JOIN {{ source('vocab', 'concept') }} AS cr
      ON cr.concept_id = NULLIF(pe.race_concept_id, 0)
    LEFT JOIN {{ source('vocab', 'concept') }} AS ce
      ON ce.concept_id = NULLIF(pe.ethnicity_concept_id, 0)
    LEFT JOIN {{ ref('death') }} AS d
      ON d.person_id = pe.person_id
    JOIN {{ ref('observation_period') }} AS op
      ON op.person_id = pe.person_id
    LEFT JOIN visit_counts AS vc ON vc.person_id = pe.person_id
    LEFT JOIN condition_counts AS cc ON cc.person_id = pe.person_id
    LEFT JOIN drug_counts AS dc ON dc.person_id = pe.person_id
    LEFT JOIN measurement_counts AS mc ON mc.person_id = pe.person_id
    LEFT JOIN procedure_counts AS pc ON pc.person_id = pe.person_id
    LEFT JOIN observation_counts AS oc ON oc.person_id = pe.person_id
)
SELECT
    person_id,
    gender_concept_id,
    gender_name,
    race_concept_id,
    race_name,
    ethnicity_concept_id,
    ethnicity_name,
    birth_year,
    birth_date,
    death_date,
    is_deceased,
    age_years,
    ({{ age_band('age_years') }})::varchar(16) AS age_band,
    observation_period_start_date,
    observation_period_end_date,
    observation_days,
    enrolled_years,
    visit_count,
    condition_count,
    drug_exposure_count,
    measurement_count,
    procedure_count,
    observation_count
FROM base_patients

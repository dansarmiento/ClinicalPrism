{{
    config(
        post_hook=[
            "{{ set_not_null(['condition_era_id', 'person_id', 'condition_concept_id', 'condition_era_start_date', 'condition_era_end_date']) }}",
            "{{ add_pk('xpk_condition_era', 'condition_era_id', 'omop_cdm') }}",
            "{{ add_index('idx_condition_era_person_id_1', '(person_id ASC)') }}",
            "{{ add_index('idx_condition_era_concept_id_1', '(condition_concept_id ASC)') }}",
        ]
    )
}}

WITH cond_clean AS (
    SELECT
        person_id,
        condition_concept_id,
        condition_start_date AS start_date,
        GREATEST(
            condition_start_date,
            COALESCE(condition_end_date, condition_start_date)
        )::date AS end_date
    FROM {{ ref('condition_occurrence') }}
    WHERE condition_concept_id > 0
),
cond_padded AS (
    SELECT
        person_id,
        condition_concept_id,
        start_date,
        end_date,
        MAX((end_date + INTERVAL '30 days')::date) OVER (
            PARTITION BY person_id, condition_concept_id
            ORDER BY start_date, end_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prev_max_padded_end
    FROM cond_clean
),
cond_islands AS (
    SELECT
        person_id,
        condition_concept_id,
        start_date,
        end_date,
        SUM(
            CASE
                WHEN prev_max_padded_end IS NULL OR start_date > prev_max_padded_end THEN 1
                ELSE 0
            END
        ) OVER (
            PARTITION BY person_id, condition_concept_id
            ORDER BY start_date, end_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS era_group
    FROM cond_padded
),
eras AS (
    SELECT
        person_id,
        condition_concept_id,
        MIN(start_date) AS era_start_date,
        MAX(end_date) AS era_end_date,
        COUNT(*)::integer AS condition_occurrence_count
    FROM cond_islands
    GROUP BY person_id, condition_concept_id, era_group
)
SELECT
    ROW_NUMBER() OVER (ORDER BY person_id, condition_concept_id, era_start_date)::integer AS condition_era_id,
    person_id::integer AS person_id,
    condition_concept_id::integer AS condition_concept_id,
    era_start_date::timestamp AS condition_era_start_date,
    era_end_date::timestamp AS condition_era_end_date,
    condition_occurrence_count::integer AS condition_occurrence_count
FROM eras

{{
    config(
        post_hook=[
            "{{ set_not_null(['drug_era_id', 'person_id', 'drug_concept_id', 'drug_era_start_date', 'drug_era_end_date']) }}",
            "{{ add_pk('xpk_drug_era', 'drug_era_id', 'omop_cdm') }}",
            "{{ add_index('idx_drug_era_person_id_1', '(person_id ASC)') }}",
            "{{ add_index('idx_drug_era_concept_id_1', '(drug_concept_id ASC)') }}",
        ]
    )
}}

WITH drug_ingredients AS (
    SELECT DISTINCT
        ca.descendant_concept_id AS drug_concept_id,
        ca.ancestor_concept_id AS ingredient_concept_id
    FROM {{ source('vocab', 'concept_ancestor') }} AS ca
    JOIN {{ source('vocab', 'concept') }} AS c
      ON c.concept_id = ca.ancestor_concept_id
     AND c.vocabulary_id = 'RxNorm'
     AND c.concept_class_id = 'Ingredient'
     AND c.standard_concept = 'S'
     AND c.invalid_reason IS NULL
),
drug_clean AS (
    SELECT
        de.person_id,
        di.ingredient_concept_id,
        de.drug_exposure_start_date AS start_date,
        GREATEST(
            de.drug_exposure_start_date,
            COALESCE(
                de.drug_exposure_end_date,
                (de.drug_exposure_start_date + COALESCE(de.days_supply, 1) * INTERVAL '1 day')::date,
                de.drug_exposure_start_date
            )
        )::date AS end_date,
        COALESCE(
            de.days_supply,
            GREATEST(
                1,
                (de.drug_exposure_end_date - de.drug_exposure_start_date + 1)::integer
            )
        )::integer AS exposed_days
    FROM {{ ref('drug_exposure') }} AS de
    JOIN drug_ingredients AS di
      ON di.drug_concept_id = de.drug_concept_id
    WHERE de.drug_concept_id > 0
),
drug_padded AS (
    SELECT
        person_id,
        ingredient_concept_id,
        start_date,
        end_date,
        exposed_days,
        MAX((end_date + INTERVAL '30 days')::date) OVER (
            PARTITION BY person_id, ingredient_concept_id
            ORDER BY start_date, end_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prev_max_padded_end
    FROM drug_clean
),
drug_islands AS (
    SELECT
        person_id,
        ingredient_concept_id,
        start_date,
        end_date,
        exposed_days,
        SUM(
            CASE
                WHEN prev_max_padded_end IS NULL OR start_date > prev_max_padded_end THEN 1
                ELSE 0
            END
        ) OVER (
            PARTITION BY person_id, ingredient_concept_id
            ORDER BY start_date, end_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS era_group
    FROM drug_padded
),
eras AS (
    SELECT
        person_id,
        ingredient_concept_id,
        MIN(start_date) AS era_start_date,
        MAX(end_date) AS era_end_date,
        COUNT(*)::integer AS drug_exposure_count,
        GREATEST(
            0,
            (MAX(end_date) - MIN(start_date) + 1) - SUM(exposed_days)
        )::integer AS gap_days
    FROM drug_islands
    GROUP BY person_id, ingredient_concept_id, era_group
)
SELECT
    ROW_NUMBER() OVER (ORDER BY person_id, ingredient_concept_id, era_start_date)::integer AS drug_era_id,
    person_id::integer AS person_id,
    ingredient_concept_id::integer AS drug_concept_id,
    era_start_date::timestamp AS drug_era_start_date,
    era_end_date::timestamp AS drug_era_end_date,
    drug_exposure_count::integer AS drug_exposure_count,
    gap_days::integer AS gap_days
FROM eras

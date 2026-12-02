{{
    config(
        post_hook=[
            "{{ set_not_null(['drug_exposure_id', 'person_id', 'drug_concept_id', 'drug_name', 'is_multi_ingredient', 'all_ingredient_concept_ids', 'all_ingredient_names', 'drug_exposure_start_date', 'drug_exposure_end_date', 'duration_days', 'age_at_exposure']) }}",
            "{{ add_pk('xpk_mart_drug_exposures', 'drug_exposure_id', 'analytics_mart') }}",
            "{{ add_index('idx_mart_drug_exposures_concept_date_person', '(drug_concept_id, drug_exposure_start_date, person_id)') }}",
            "{{ add_index('idx_mart_drug_exposures_ingredient_date_person', '(primary_ingredient_concept_id, drug_exposure_start_date, person_id)') }}",
            "{{ add_index('idx_mart_drug_exposures_person', '(person_id)') }}",
        ]
    )
}}

WITH drug_ingredient_ranked AS (
    SELECT
        ca.descendant_concept_id AS drug_concept_id,
        ca.ancestor_concept_id AS ingredient_concept_id,
        c.concept_name AS ingredient_name,
        ROW_NUMBER() OVER (
            PARTITION BY ca.descendant_concept_id
            ORDER BY ca.min_levels_of_separation ASC, ca.ancestor_concept_id ASC
        ) AS rn
    FROM {{ source('vocab', 'concept_ancestor') }} AS ca
    JOIN {{ source('vocab', 'concept') }} AS c
      ON c.concept_id = ca.ancestor_concept_id
     AND c.vocabulary_id = 'RxNorm'
     AND c.concept_class_id = 'Ingredient'
     AND c.standard_concept = 'S'
     AND c.invalid_reason IS NULL
),
drug_ingredient_summary AS (
    SELECT
        drug_concept_id,
        MAX(ingredient_concept_id) FILTER (WHERE rn = 1) AS primary_ingredient_concept_id,
        MAX(ingredient_name) FILTER (WHERE rn = 1) AS primary_ingredient_name,
        (COUNT(DISTINCT ingredient_concept_id) > 1) AS is_multi_ingredient,
        ARRAY_AGG(DISTINCT ingredient_concept_id ORDER BY ingredient_concept_id)::integer[] AS all_ingredient_concept_ids,
        STRING_AGG(DISTINCT ingredient_name, ' | ' ORDER BY ingredient_name) AS all_ingredient_names
    FROM drug_ingredient_ranked
    GROUP BY drug_concept_id
)
SELECT
    de.drug_exposure_id,
    de.person_id,
    de.visit_occurrence_id,
    de.drug_concept_id,
    dc.concept_name AS drug_name,
    dis.primary_ingredient_concept_id,
    dis.primary_ingredient_name,
    COALESCE(dis.is_multi_ingredient, FALSE) AS is_multi_ingredient,
    COALESCE(dis.all_ingredient_concept_ids, ARRAY[]::integer[]) AS all_ingredient_concept_ids,
    COALESCE(dis.all_ingredient_names, '')::text AS all_ingredient_names,
    de.drug_exposure_start_date,
    de.drug_exposure_end_date,
    (de.drug_exposure_end_date - de.drug_exposure_start_date + 1)::integer AS duration_days,
    GREATEST(
        0,
        EXTRACT(YEAR FROM AGE(de.drug_exposure_start_date, pe.birth_datetime::date))
    )::integer AS age_at_exposure,
    de.days_supply,
    de.quantity,
    de.refills,
    NULLIF(de.route_concept_id, 0)::integer AS route_concept_id,
    rc.concept_name AS route_name
FROM {{ ref('drug_exposure') }} AS de
JOIN {{ ref('person') }} AS pe
  ON pe.person_id = de.person_id
JOIN {{ source('vocab', 'concept') }} AS dc
  ON dc.concept_id = de.drug_concept_id
LEFT JOIN drug_ingredient_summary AS dis
  ON dis.drug_concept_id = de.drug_concept_id
LEFT JOIN {{ source('vocab', 'concept') }} AS rc
  ON rc.concept_id = NULLIF(de.route_concept_id, 0)
WHERE de.drug_concept_id > 0

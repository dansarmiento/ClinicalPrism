{{ config(severity='warn') }}

SELECT
    measurement_id,
    person_id,
    measurement_concept_id,
    measurement_date,
    value_as_number
FROM {{ ref('measurement') }}
WHERE value_as_number IS NOT NULL
  AND (
        (measurement_concept_id IN (3004249, 3012888, 3025315, 3036277, 3038553) AND value_as_number <= 0)
        OR (measurement_concept_id = 3004410 AND (value_as_number <= 0 OR value_as_number > 25))
      )

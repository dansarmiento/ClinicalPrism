{{ config(severity='error') }}

SELECT pe.person_id
FROM {{ ref('person') }} AS pe
LEFT JOIN (
    SELECT DISTINCT person_id
    FROM {{ ref('observation_period') }}
) AS op
  ON op.person_id = pe.person_id
WHERE op.person_id IS NULL

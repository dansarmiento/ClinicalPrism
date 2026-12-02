{{ config(severity='error') }}

SELECT 'condition_occurrence' AS table_name, co.condition_occurrence_id AS row_id, co.condition_concept_id AS concept_id
FROM {{ ref('condition_occurrence') }} AS co
LEFT JOIN {{ source('vocab', 'concept') }} AS c
  ON c.concept_id = co.condition_concept_id
 AND c.standard_concept = 'S'
 AND c.invalid_reason IS NULL
WHERE co.condition_concept_id > 0 AND c.concept_id IS NULL

UNION ALL

SELECT 'drug_exposure', de.drug_exposure_id, de.drug_concept_id
FROM {{ ref('drug_exposure') }} AS de
LEFT JOIN {{ source('vocab', 'concept') }} AS c
  ON c.concept_id = de.drug_concept_id
 AND c.standard_concept = 'S'
 AND c.invalid_reason IS NULL
WHERE de.drug_concept_id > 0 AND c.concept_id IS NULL

UNION ALL

SELECT 'measurement', m.measurement_id, m.measurement_concept_id
FROM {{ ref('measurement') }} AS m
LEFT JOIN {{ source('vocab', 'concept') }} AS c
  ON c.concept_id = m.measurement_concept_id
 AND c.standard_concept = 'S'
 AND c.invalid_reason IS NULL
WHERE m.measurement_concept_id > 0 AND c.concept_id IS NULL

UNION ALL

SELECT 'measurement.value_as_concept_id', m.measurement_id, m.value_as_concept_id
FROM {{ ref('measurement') }} AS m
LEFT JOIN {{ source('vocab', 'concept') }} AS c
  ON c.concept_id = m.value_as_concept_id
 AND c.standard_concept = 'S'
 AND c.invalid_reason IS NULL
WHERE m.value_as_concept_id IS NOT NULL AND m.value_as_concept_id > 0 AND c.concept_id IS NULL

UNION ALL

SELECT 'measurement.unit_concept_id', m.measurement_id, m.unit_concept_id
FROM {{ ref('measurement') }} AS m
LEFT JOIN {{ source('vocab', 'concept') }} AS c
  ON c.concept_id = m.unit_concept_id
 AND c.standard_concept = 'S'
 AND c.invalid_reason IS NULL
WHERE m.unit_concept_id IS NOT NULL AND m.unit_concept_id > 0 AND c.concept_id IS NULL

UNION ALL

SELECT 'procedure_occurrence', po.procedure_occurrence_id, po.procedure_concept_id
FROM {{ ref('procedure_occurrence') }} AS po
LEFT JOIN {{ source('vocab', 'concept') }} AS c
  ON c.concept_id = po.procedure_concept_id
 AND c.standard_concept = 'S'
 AND c.invalid_reason IS NULL
WHERE po.procedure_concept_id > 0 AND c.concept_id IS NULL

UNION ALL

SELECT 'observation', o.observation_id, o.observation_concept_id
FROM {{ ref('observation') }} AS o
LEFT JOIN {{ source('vocab', 'concept') }} AS c
  ON c.concept_id = o.observation_concept_id
 AND c.standard_concept = 'S'
 AND c.invalid_reason IS NULL
WHERE o.observation_concept_id > 0 AND c.concept_id IS NULL

UNION ALL

SELECT 'observation.value_as_concept_id', o.observation_id, o.value_as_concept_id
FROM {{ ref('observation') }} AS o
LEFT JOIN {{ source('vocab', 'concept') }} AS c
  ON c.concept_id = o.value_as_concept_id
 AND c.standard_concept = 'S'
 AND c.invalid_reason IS NULL
WHERE o.value_as_concept_id IS NOT NULL AND o.value_as_concept_id > 0 AND c.concept_id IS NULL

UNION ALL

SELECT 'observation.unit_concept_id', o.observation_id, o.unit_concept_id
FROM {{ ref('observation') }} AS o
LEFT JOIN {{ source('vocab', 'concept') }} AS c
  ON c.concept_id = o.unit_concept_id
 AND c.standard_concept = 'S'
 AND c.invalid_reason IS NULL
WHERE o.unit_concept_id IS NOT NULL AND o.unit_concept_id > 0 AND c.concept_id IS NULL

UNION ALL

SELECT 'device_exposure', dv.device_exposure_id, dv.device_concept_id
FROM {{ ref('device_exposure') }} AS dv
LEFT JOIN {{ source('vocab', 'concept') }} AS c
  ON c.concept_id = dv.device_concept_id
 AND c.standard_concept = 'S'
 AND c.invalid_reason IS NULL
WHERE dv.device_concept_id > 0 AND c.concept_id IS NULL

UNION ALL

SELECT 'visit_occurrence', vo.visit_occurrence_id, vo.visit_concept_id
FROM {{ ref('visit_occurrence') }} AS vo
LEFT JOIN {{ source('vocab', 'concept') }} AS c
  ON c.concept_id = vo.visit_concept_id
 AND c.standard_concept = 'S'
 AND c.invalid_reason IS NULL
WHERE vo.visit_concept_id > 0 AND c.concept_id IS NULL

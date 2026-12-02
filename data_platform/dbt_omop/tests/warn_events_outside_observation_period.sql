{{ config(severity='warn') }}

SELECT 'condition_occurrence' AS table_name, co.condition_occurrence_id AS event_id, co.person_id, co.condition_start_date AS event_date, op.observation_period_start_date, op.observation_period_end_date
FROM {{ ref('condition_occurrence') }} AS co
JOIN {{ ref('observation_period') }} AS op ON op.person_id = co.person_id
WHERE co.condition_start_date < op.observation_period_start_date
   OR co.condition_start_date > op.observation_period_end_date

UNION ALL

SELECT 'drug_exposure', de.drug_exposure_id, de.person_id, de.drug_exposure_start_date, op.observation_period_start_date, op.observation_period_end_date
FROM {{ ref('drug_exposure') }} AS de
JOIN {{ ref('observation_period') }} AS op ON op.person_id = de.person_id
WHERE de.drug_exposure_start_date < op.observation_period_start_date
   OR de.drug_exposure_start_date > op.observation_period_end_date

UNION ALL

SELECT 'procedure_occurrence', p.procedure_occurrence_id, p.person_id, p.procedure_date, op.observation_period_start_date, op.observation_period_end_date
FROM {{ ref('procedure_occurrence') }} AS p
JOIN {{ ref('observation_period') }} AS op ON op.person_id = p.person_id
WHERE p.procedure_date < op.observation_period_start_date
   OR p.procedure_date > op.observation_period_end_date

UNION ALL

SELECT 'measurement', m.measurement_id, m.person_id, m.measurement_date, op.observation_period_start_date, op.observation_period_end_date
FROM {{ ref('measurement') }} AS m
JOIN {{ ref('observation_period') }} AS op ON op.person_id = m.person_id
WHERE m.measurement_date < op.observation_period_start_date
   OR m.measurement_date > op.observation_period_end_date

UNION ALL

SELECT 'observation', o.observation_id, o.person_id, o.observation_date, op.observation_period_start_date, op.observation_period_end_date
FROM {{ ref('observation') }} AS o
JOIN {{ ref('observation_period') }} AS op ON op.person_id = o.person_id
WHERE o.observation_date < op.observation_period_start_date
   OR o.observation_date > op.observation_period_end_date

UNION ALL

SELECT 'device_exposure', dv.device_exposure_id, dv.person_id, dv.device_exposure_start_date, op.observation_period_start_date, op.observation_period_end_date
FROM {{ ref('device_exposure') }} AS dv
JOIN {{ ref('observation_period') }} AS op ON op.person_id = dv.person_id
WHERE dv.device_exposure_start_date < op.observation_period_start_date
   OR dv.device_exposure_start_date > op.observation_period_end_date

UNION ALL

SELECT 'visit_occurrence', vo.visit_occurrence_id, vo.person_id, vo.visit_start_date, op.observation_period_start_date, op.observation_period_end_date
FROM {{ ref('visit_occurrence') }} AS vo
JOIN {{ ref('observation_period') }} AS op ON op.person_id = vo.person_id
WHERE vo.visit_start_date < op.observation_period_start_date
   OR vo.visit_start_date > op.observation_period_end_date

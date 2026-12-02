{{ config(severity='warn') }}

SELECT 'condition_occurrence' AS table_name, c.condition_occurrence_id AS event_id, c.person_id, c.condition_start_date AS event_date, d.death_date
FROM {{ ref('condition_occurrence') }} AS c
JOIN {{ ref('death') }} AS d ON d.person_id = c.person_id
WHERE c.condition_start_date > d.death_date

UNION ALL

SELECT 'drug_exposure', de.drug_exposure_id, de.person_id, de.drug_exposure_start_date, d.death_date
FROM {{ ref('drug_exposure') }} AS de
JOIN {{ ref('death') }} AS d ON d.person_id = de.person_id
WHERE de.drug_exposure_start_date > d.death_date

UNION ALL

SELECT 'procedure_occurrence', p.procedure_occurrence_id, p.person_id, p.procedure_date, d.death_date
FROM {{ ref('procedure_occurrence') }} AS p
JOIN {{ ref('death') }} AS d ON d.person_id = p.person_id
WHERE p.procedure_date > d.death_date

UNION ALL

SELECT 'measurement', m.measurement_id, m.person_id, m.measurement_date, d.death_date
FROM {{ ref('measurement') }} AS m
JOIN {{ ref('death') }} AS d ON d.person_id = m.person_id
WHERE m.measurement_date > d.death_date

UNION ALL

SELECT 'observation', o.observation_id, o.person_id, o.observation_date, d.death_date
FROM {{ ref('observation') }} AS o
JOIN {{ ref('death') }} AS d ON d.person_id = o.person_id
WHERE o.observation_date > d.death_date

UNION ALL

SELECT 'device_exposure', dv.device_exposure_id, dv.person_id, dv.device_exposure_start_date, d.death_date
FROM {{ ref('device_exposure') }} AS dv
JOIN {{ ref('death') }} AS d ON d.person_id = dv.person_id
WHERE dv.device_exposure_start_date > d.death_date

UNION ALL

SELECT 'visit_occurrence', vo.visit_occurrence_id, vo.person_id, vo.visit_start_date, d.death_date
FROM {{ ref('visit_occurrence') }} AS vo
JOIN {{ ref('death') }} AS d ON d.person_id = vo.person_id
WHERE vo.visit_start_date > d.death_date

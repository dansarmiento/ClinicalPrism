{{ config(severity='error') }}

SELECT 'observation_period' AS table_name, observation_period_id AS row_id
FROM {{ ref('observation_period') }}
WHERE observation_period_end_date < observation_period_start_date

UNION ALL

SELECT 'visit_occurrence', visit_occurrence_id
FROM {{ ref('visit_occurrence') }}
WHERE visit_end_date < visit_start_date

UNION ALL

SELECT 'condition_occurrence', condition_occurrence_id
FROM {{ ref('condition_occurrence') }}
WHERE condition_end_date IS NOT NULL
  AND condition_end_date < condition_start_date

UNION ALL

SELECT 'drug_exposure', drug_exposure_id
FROM {{ ref('drug_exposure') }}
WHERE drug_exposure_end_date < drug_exposure_start_date

UNION ALL

SELECT 'procedure_occurrence', procedure_occurrence_id
FROM {{ ref('procedure_occurrence') }}
WHERE procedure_end_date IS NOT NULL
  AND procedure_end_date < procedure_date

UNION ALL

SELECT 'device_exposure', device_exposure_id
FROM {{ ref('device_exposure') }}
WHERE device_exposure_end_date IS NOT NULL
  AND device_exposure_end_date < device_exposure_start_date

UNION ALL

SELECT 'payer_plan_period', payer_plan_period_id
FROM {{ ref('payer_plan_period') }}
WHERE payer_plan_period_end_date < payer_plan_period_start_date

UNION ALL

SELECT 'condition_era', condition_era_id
FROM {{ ref('condition_era') }}
WHERE condition_era_end_date < condition_era_start_date

UNION ALL

SELECT 'drug_era', drug_era_id
FROM {{ ref('drug_era') }}
WHERE drug_era_end_date < drug_era_start_date

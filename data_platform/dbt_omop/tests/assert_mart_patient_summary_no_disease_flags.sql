{{ config(severity='error') }}
-- depends_on: {{ ref('mart_patient_summary') }}

SELECT column_name, data_type
FROM information_schema.columns
WHERE table_schema = 'analytics_mart'
  AND table_name = 'mart_patient_summary'
  AND data_type = 'boolean'
  AND column_name <> 'is_deceased'

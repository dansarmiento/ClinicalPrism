{{ config(severity='error') }}

SELECT 'mart_conditions' AS table_name, condition_occurrence_id AS row_id
FROM {{ ref('mart_conditions') }}
WHERE condition_concept_id <= 0
   OR condition_name IS NULL
   OR (visit_concept_id IS NOT NULL AND (visit_concept_id <= 0 OR visit_name IS NULL))

UNION ALL

SELECT 'mart_drug_exposures', drug_exposure_id
FROM {{ ref('mart_drug_exposures') }}
WHERE drug_concept_id <= 0
   OR drug_name IS NULL
   OR (primary_ingredient_concept_id IS NOT NULL AND (primary_ingredient_concept_id <= 0 OR primary_ingredient_name IS NULL))
   OR (route_concept_id IS NOT NULL AND (route_concept_id <= 0 OR route_name IS NULL))

UNION ALL

SELECT 'mart_measurements', measurement_id
FROM {{ ref('mart_measurements') }}
WHERE measurement_concept_id <= 0
   OR measurement_name IS NULL
   OR (unit_concept_id IS NOT NULL AND (unit_concept_id <= 0 OR unit_name IS NULL))
   OR (value_as_concept_id IS NOT NULL AND (value_as_concept_id <= 0 OR value_as_concept_name IS NULL))

UNION ALL

SELECT 'mart_procedures', procedure_occurrence_id
FROM {{ ref('mart_procedures') }}
WHERE procedure_concept_id <= 0
   OR procedure_name IS NULL
   OR (visit_concept_id IS NOT NULL AND (visit_concept_id <= 0 OR visit_name IS NULL))

UNION ALL

SELECT 'mart_observations', observation_id
FROM {{ ref('mart_observations') }}
WHERE observation_concept_id <= 0
   OR observation_name IS NULL
   OR (unit_concept_id IS NOT NULL AND (unit_concept_id <= 0 OR unit_name IS NULL))
   OR (value_as_concept_id IS NOT NULL AND (value_as_concept_id <= 0 OR value_as_concept_name IS NULL))

UNION ALL

SELECT 'mart_encounters', visit_occurrence_id
FROM {{ ref('mart_encounters') }}
WHERE visit_concept_id <= 0
   OR visit_name IS NULL
   OR (primary_diagnosis_concept_id IS NOT NULL AND (primary_diagnosis_concept_id <= 0 OR primary_diagnosis_name IS NULL))

UNION ALL

SELECT 'mart_patient_summary', person_id
FROM {{ ref('mart_patient_summary') }}
WHERE gender_concept_id IS NULL
   OR gender_concept_id <= 0
   OR gender_name IS NULL
   OR (race_concept_id IS NOT NULL AND (race_concept_id <= 0 OR race_name IS NULL))
   OR (ethnicity_concept_id IS NOT NULL AND (ethnicity_concept_id <= 0 OR ethnicity_name IS NULL))

UNION ALL

SELECT 'mart_clinical_eras', era_id
FROM {{ ref('mart_clinical_eras') }}
WHERE era_concept_id <= 0 OR era_name IS NULL

UNION ALL

SELECT 'mart_person_time_monthly', gender_concept_id
FROM {{ ref('mart_person_time_monthly') }}
WHERE gender_concept_id <= 0 OR gender_name IS NULL

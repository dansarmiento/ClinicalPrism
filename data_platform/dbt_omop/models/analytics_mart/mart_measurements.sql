{{
    config(
        post_hook=[
            "{{ set_not_null(['measurement_id', 'person_id', 'measurement_concept_id', 'measurement_name', 'measurement_date', 'age_at_measurement', 'abnormal_range_flag', 'is_latest_per_patient_concept']) }}",
            "{{ add_pk('xpk_mart_measurements', 'measurement_id', 'analytics_mart') }}",
            "{{ add_index('idx_mart_measurements_concept_date_person', '(measurement_concept_id, measurement_date, person_id)') }}",
            "{{ add_index('idx_mart_measurements_latest', '(measurement_concept_id, person_id) WHERE is_latest_per_patient_concept') }}",
        ]
    )
}}

SELECT
    m.measurement_id,
    m.person_id,
    m.visit_occurrence_id,
    m.measurement_concept_id,
    mc.concept_name AS measurement_name,
    m.measurement_date,
    m.measurement_datetime,
    GREATEST(
        0,
        EXTRACT(YEAR FROM AGE(m.measurement_date, pe.birth_datetime::date))
    )::integer AS age_at_measurement,
    m.value_as_number,
    NULLIF(m.value_as_concept_id, 0)::integer AS value_as_concept_id,
    vc.concept_name AS value_as_concept_name,
    NULLIF(m.unit_concept_id, 0)::integer AS unit_concept_id,
    uc.concept_name AS unit_name,
    m.range_low,
    m.range_high,
    CASE
        WHEN m.value_as_number IS NULL OR (m.range_low IS NULL AND m.range_high IS NULL)
            THEN 'UNKNOWN'
        WHEN m.range_low IS NOT NULL AND m.value_as_number < m.range_low
            THEN 'LOW'
        WHEN m.range_high IS NOT NULL AND m.value_as_number > m.range_high
            THEN 'HIGH'
        ELSE 'NORMAL'
    END::varchar(16) AS abnormal_range_flag,
    (
        ROW_NUMBER() OVER (
            PARTITION BY m.person_id, m.measurement_concept_id
            ORDER BY m.measurement_date DESC, m.measurement_datetime DESC NULLS LAST, m.measurement_id DESC
        ) = 1
    ) AS is_latest_per_patient_concept
FROM {{ ref('measurement') }} AS m
JOIN {{ ref('person') }} AS pe
  ON pe.person_id = m.person_id
JOIN {{ source('vocab', 'concept') }} AS mc
  ON mc.concept_id = m.measurement_concept_id
LEFT JOIN {{ source('vocab', 'concept') }} AS vc
  ON vc.concept_id = NULLIF(m.value_as_concept_id, 0)
LEFT JOIN {{ source('vocab', 'concept') }} AS uc
  ON uc.concept_id = NULLIF(m.unit_concept_id, 0)
WHERE m.measurement_concept_id > 0

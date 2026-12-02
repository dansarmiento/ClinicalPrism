{{
    config(
        post_hook=[
            "{{ set_not_null(['visit_occurrence_id', 'person_id', 'visit_concept_id', 'visit_name', 'visit_start_date', 'visit_end_date', 'length_of_stay_days', 'age_at_visit', 'age_band_at_visit', 'is_30d_readmission']) }}",
            "{{ add_pk('xpk_mart_encounters', 'visit_occurrence_id', 'analytics_mart') }}",
            "{{ add_index('idx_mart_encounters_concept_date_person', '(visit_concept_id, visit_start_date, person_id)') }}",
            "{{ add_index('idx_mart_encounters_person_date', '(person_id, visit_start_date)') }}",
        ]
    )
}}

WITH primary_dx_ranked AS (
    SELECT
        co.visit_occurrence_id,
        co.condition_concept_id AS primary_diagnosis_concept_id,
        c.concept_name AS primary_diagnosis_name,
        ROW_NUMBER() OVER (
            PARTITION BY co.visit_occurrence_id
            ORDER BY co.condition_start_date ASC, co.condition_occurrence_id ASC
        ) AS rn
    FROM {{ ref('condition_occurrence') }} AS co
    JOIN {{ source('vocab', 'concept') }} AS c
      ON c.concept_id = co.condition_concept_id
    WHERE co.visit_occurrence_id IS NOT NULL
      AND co.condition_concept_id > 0
),
inpatient_visits AS (
    SELECT
        visit_occurrence_id,
        person_id,
        visit_start_date,
        visit_end_date
    FROM {{ ref('visit_occurrence') }}
    WHERE visit_concept_id = 9201
),
inpatient_readmissions AS (
    SELECT DISTINCT cur.visit_occurrence_id
    FROM inpatient_visits AS cur
    JOIN inpatient_visits AS prev_ip
      ON prev_ip.person_id = cur.person_id
     AND prev_ip.visit_occurrence_id <> cur.visit_occurrence_id
     AND (cur.visit_start_date - prev_ip.visit_end_date) BETWEEN 1 AND 30
),
visit_enriched AS (
    SELECT
        vo.visit_occurrence_id,
        vo.person_id,
        vo.visit_concept_id,
        vc.concept_name AS visit_name,
        vo.visit_start_date,
        vo.visit_end_date,
        (vo.visit_end_date - vo.visit_start_date)::integer AS length_of_stay_days,
        GREATEST(
            0,
            EXTRACT(YEAR FROM AGE(vo.visit_start_date, pe.birth_datetime::date))
        )::integer AS age_at_visit,
        dx.primary_diagnosis_concept_id,
        dx.primary_diagnosis_name,
        (ir.visit_occurrence_id IS NOT NULL) AS is_30d_readmission,
        vo.care_site_id,
        cs.care_site_name,
        vo.provider_id
    FROM {{ ref('visit_occurrence') }} AS vo
    JOIN {{ ref('person') }} AS pe
      ON pe.person_id = vo.person_id
    JOIN {{ source('vocab', 'concept') }} AS vc
      ON vc.concept_id = vo.visit_concept_id
    LEFT JOIN {{ ref('care_site') }} AS cs
      ON cs.care_site_id = vo.care_site_id
    LEFT JOIN primary_dx_ranked AS dx
      ON dx.visit_occurrence_id = vo.visit_occurrence_id
     AND dx.rn = 1
    LEFT JOIN inpatient_readmissions AS ir
      ON ir.visit_occurrence_id = vo.visit_occurrence_id
    WHERE vo.visit_concept_id > 0
)
SELECT
    visit_occurrence_id,
    person_id,
    visit_concept_id,
    visit_name,
    visit_start_date,
    visit_end_date,
    length_of_stay_days,
    age_at_visit,
    ({{ age_band('age_at_visit') }})::varchar(16) AS age_band_at_visit,
    primary_diagnosis_concept_id,
    primary_diagnosis_name,
    is_30d_readmission,
    care_site_id,
    care_site_name,
    provider_id
FROM visit_enriched

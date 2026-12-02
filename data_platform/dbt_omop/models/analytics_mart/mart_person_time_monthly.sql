{{
    config(
        post_hook=[
            "{{ set_not_null(['year_month', 'month_start_date', 'month_end_date', 'age_band', 'gender_concept_id', 'gender_name', 'active_person_count', 'active_person_days', 'active_person_years']) }}",
            "{{ add_pk('xpk_mart_person_time_monthly', 'year_month, age_band, gender_concept_id', 'analytics_mart') }}",
            "{{ add_index('idx_mart_person_time_monthly_date_stratum', '(month_start_date, age_band, gender_concept_id)') }}",
        ]
    )
}}

WITH month_windows AS (
    SELECT
        op.person_id,
        pe.birth_datetime::date AS birth_date,
        pe.gender_concept_id::integer AS gender_concept_id,
        cg.concept_name AS gender_name,
        gs::date AS month_start_date,
        (gs + INTERVAL '1 month' - INTERVAL '1 day')::date AS month_end_date,
        GREATEST(op.observation_period_start_date, gs::date) AS overlap_start,
        LEAST(
            op.observation_period_end_date,
            (gs + INTERVAL '1 month' - INTERVAL '1 day')::date
        ) AS overlap_end
    FROM {{ ref('observation_period') }} AS op
    JOIN {{ ref('person') }} AS pe
      ON pe.person_id = op.person_id
    JOIN {{ source('vocab', 'concept') }} AS cg
      ON cg.concept_id = pe.gender_concept_id
    CROSS JOIN LATERAL generate_series(
        date_trunc('month', op.observation_period_start_date)::date,
        date_trunc('month', op.observation_period_end_date)::date,
        interval '1 month'
    ) AS gs
),
stratum_rows AS (
    SELECT
        TO_CHAR(month_start_date, 'YYYY-MM')::varchar(7) AS year_month,
        month_start_date,
        month_end_date,
        ({{ age_band("GREATEST(0, EXTRACT(YEAR FROM AGE(month_start_date, birth_date)))::integer") }})::varchar(16) AS age_band,
        gender_concept_id,
        gender_name,
        person_id,
        (overlap_end - overlap_start + 1)::integer AS overlap_days
    FROM month_windows
    WHERE overlap_end >= overlap_start
)
SELECT
    year_month,
    month_start_date,
    month_end_date,
    age_band,
    gender_concept_id,
    gender_name,
    COUNT(DISTINCT person_id)::integer AS active_person_count,
    SUM(overlap_days)::bigint AS active_person_days,
    ROUND(SUM(overlap_days)::numeric / 365.25, 4) AS active_person_years
FROM stratum_rows
GROUP BY year_month, month_start_date, month_end_date, age_band, gender_concept_id, gender_name

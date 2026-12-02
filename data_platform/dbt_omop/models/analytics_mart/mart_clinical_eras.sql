{{
    config(
        post_hook=[
            "{{ set_not_null(['era_domain', 'era_id', 'person_id', 'era_concept_id', 'era_name', 'era_start_date', 'era_end_date', 'era_duration_days', 'occurrence_count', 'gap_days']) }}",
            "{{ add_pk('xpk_mart_clinical_eras', 'era_domain, era_id', 'analytics_mart') }}",
            "{{ add_index('idx_mart_clinical_eras_domain_concept_date', '(era_domain, era_concept_id, era_start_date, person_id)') }}",
        ]
    )
}}

WITH unified_eras AS (
    SELECT
        'Condition'::varchar(16) AS era_domain,
        ce.condition_era_id::integer AS era_id,
        ce.person_id::integer AS person_id,
        ce.condition_concept_id::integer AS era_concept_id,
        ce.condition_era_start_date::date AS era_start_date,
        ce.condition_era_end_date::date AS era_end_date,
        COALESCE(ce.condition_occurrence_count, 1)::integer AS occurrence_count,
        0::integer AS gap_days
    FROM {{ ref('condition_era') }} AS ce
    WHERE ce.condition_concept_id > 0

    UNION ALL

    SELECT
        'Drug'::varchar(16) AS era_domain,
        de.drug_era_id::integer AS era_id,
        de.person_id::integer AS person_id,
        de.drug_concept_id::integer AS era_concept_id,
        de.drug_era_start_date::date AS era_start_date,
        de.drug_era_end_date::date AS era_end_date,
        COALESCE(de.drug_exposure_count, 1)::integer AS occurrence_count,
        COALESCE(de.gap_days, 0)::integer AS gap_days
    FROM {{ ref('drug_era') }} AS de
    WHERE de.drug_concept_id > 0
)
SELECT
    ue.era_domain,
    ue.era_id,
    ue.person_id,
    ue.era_concept_id,
    c.concept_name AS era_name,
    ue.era_start_date,
    ue.era_end_date,
    (ue.era_end_date - ue.era_start_date + 1)::integer AS era_duration_days,
    ue.occurrence_count,
    ue.gap_days
FROM unified_eras AS ue
JOIN {{ source('vocab', 'concept') }} AS c
  ON c.concept_id = ue.era_concept_id

{{
    config(
        post_hook=[
            "{{ set_not_null(['concept_id', 'concept_name', 'domain_id', 'vocabulary_id', 'concept_class_id', 'concept_synonym_names', 'direct_person_count', 'direct_record_count', 'descendant_person_count', 'descendant_record_count', 'is_direct_cohort_concept']) }}",
            "{{ add_pk('xpk_mart_active_concepts', 'concept_id', 'analytics_mart') }}",
            "{{ add_index('idx_mart_active_concepts_domain_rank', '(domain_id, is_direct_cohort_concept, descendant_person_count DESC)') }}",
            "{{ add_index('idx_mart_active_concepts_name_trgm', 'USING gin (concept_name vocab.gin_trgm_ops)') }}",
            "{{ add_index('idx_mart_active_concepts_synonym_trgm', 'USING gin (concept_synonym_names vocab.gin_trgm_ops)') }}",
        ]
    )
}}

WITH raw_person_concept AS (
    SELECT person_id, condition_concept_id AS concept_id, COUNT(*)::bigint AS record_count
    FROM {{ ref('mart_conditions') }}
    GROUP BY person_id, condition_concept_id

    UNION ALL

    SELECT person_id, drug_concept_id AS concept_id, COUNT(*)::bigint AS record_count
    FROM {{ ref('mart_drug_exposures') }}
    GROUP BY person_id, drug_concept_id

    UNION ALL

    SELECT person_id, measurement_concept_id AS concept_id, COUNT(*)::bigint AS record_count
    FROM {{ ref('mart_measurements') }}
    GROUP BY person_id, measurement_concept_id

    UNION ALL

    SELECT person_id, procedure_concept_id AS concept_id, COUNT(*)::bigint AS record_count
    FROM {{ ref('mart_procedures') }}
    GROUP BY person_id, procedure_concept_id

    UNION ALL

    SELECT person_id, observation_concept_id AS concept_id, COUNT(*)::bigint AS record_count
    FROM {{ ref('mart_observations') }}
    GROUP BY person_id, observation_concept_id

    UNION ALL

    SELECT person_id, visit_concept_id AS concept_id, COUNT(*)::bigint AS record_count
    FROM {{ ref('mart_encounters') }}
    GROUP BY person_id, visit_concept_id

    UNION ALL

    SELECT person_id, gender_concept_id AS concept_id, 1::bigint AS record_count
    FROM {{ ref('mart_patient_summary') }}
    WHERE gender_concept_id IS NOT NULL

    UNION ALL

    SELECT person_id, race_concept_id AS concept_id, 1::bigint AS record_count
    FROM {{ ref('mart_patient_summary') }}
    WHERE race_concept_id IS NOT NULL

    UNION ALL

    SELECT person_id, ethnicity_concept_id AS concept_id, 1::bigint AS record_count
    FROM {{ ref('mart_patient_summary') }}
    WHERE ethnicity_concept_id IS NOT NULL
),
cohort_person_concept AS (
    SELECT
        person_id,
        concept_id,
        SUM(record_count)::bigint AS record_count
    FROM raw_person_concept
    GROUP BY person_id, concept_id
),
direct_stats AS (
    SELECT
        concept_id,
        COUNT(DISTINCT person_id)::bigint AS direct_person_count,
        SUM(record_count)::bigint AS direct_record_count
    FROM cohort_person_concept
    GROUP BY concept_id
),
ancestor_stats AS (
    SELECT
        ca.ancestor_concept_id AS concept_id,
        COUNT(DISTINCT cpc.person_id)::bigint AS descendant_person_count,
        SUM(cpc.record_count)::bigint AS descendant_record_count
    FROM cohort_person_concept AS cpc
    JOIN {{ source('vocab', 'concept_ancestor') }} AS ca
      ON ca.descendant_concept_id = cpc.concept_id
    JOIN {{ source('vocab', 'concept') }} AS c
      ON c.concept_id = ca.ancestor_concept_id
     AND c.standard_concept = 'S'
     AND c.invalid_reason IS NULL
    GROUP BY ca.ancestor_concept_id
),
active_ids AS (
    SELECT concept_id FROM direct_stats
    UNION
    SELECT concept_id FROM ancestor_stats
),
synonym_agg AS (
    SELECT
        ai.concept_id,
        COALESCE(
            STRING_AGG(DISTINCT cs.concept_synonym_name, ' | ' ORDER BY cs.concept_synonym_name),
            ''
        ) AS concept_synonym_names
    FROM active_ids AS ai
    LEFT JOIN {{ source('vocab', 'concept_synonym') }} AS cs
      ON cs.concept_id = ai.concept_id
    GROUP BY ai.concept_id
)
SELECT
    c.concept_id,
    c.concept_name,
    c.domain_id,
    c.vocabulary_id,
    c.concept_class_id,
    COALESCE(sa.concept_synonym_names, '')::text AS concept_synonym_names,
    COALESCE(ds.direct_person_count, 0)::bigint AS direct_person_count,
    COALESCE(ds.direct_record_count, 0)::bigint AS direct_record_count,
    GREATEST(
        COALESCE(ast.descendant_person_count, 0),
        COALESCE(ds.direct_person_count, 0)
    )::bigint AS descendant_person_count,
    GREATEST(
        COALESCE(ast.descendant_record_count, 0),
        COALESCE(ds.direct_record_count, 0)
    )::bigint AS descendant_record_count,
    (COALESCE(ds.direct_record_count, 0) > 0) AS is_direct_cohort_concept
FROM active_ids AS ai
JOIN {{ source('vocab', 'concept') }} AS c
  ON c.concept_id = ai.concept_id
 AND c.standard_concept = 'S'
 AND c.invalid_reason IS NULL
LEFT JOIN direct_stats AS ds
  ON ds.concept_id = ai.concept_id
LEFT JOIN ancestor_stats AS ast
  ON ast.concept_id = ai.concept_id
LEFT JOIN synonym_agg AS sa
  ON sa.concept_id = ai.concept_id

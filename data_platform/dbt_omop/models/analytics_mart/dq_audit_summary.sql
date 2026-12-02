{{
    config(
        post_hook=[
            "{{ set_not_null(['check_id', 'category', 'description', 'table_name', 'severity_tier', 'status', 'violated_row_count', 'total_row_count', 'violation_rate']) }}",
            "{{ add_pk('xpk_dq_audit_summary', 'check_id', 'analytics_mart') }}",
        ]
    )
}}
-- depends_on: {{ ref('mart_patient_summary') }}
-- depends_on: {{ ref('mart_encounters') }}
-- depends_on: {{ ref('mart_conditions') }}
-- depends_on: {{ ref('mart_measurements') }}
-- depends_on: {{ ref('mart_drug_exposures') }}
-- depends_on: {{ ref('mart_procedures') }}
-- depends_on: {{ ref('mart_observations') }}
-- depends_on: {{ ref('mart_person_time_monthly') }}
-- depends_on: {{ ref('mart_clinical_eras') }}
-- depends_on: {{ ref('mart_active_concepts') }}
-- depends_on: {{ ref('device_exposure') }}
-- depends_on: {{ ref('payer_plan_period') }}

WITH raw_checks AS (
    -- 1. Blocking Conformance: 100% of persons have >= 1 observation_period
    SELECT
        'conformance_all_persons_have_observation_period'::text AS check_id,
        'CONFORMANCE'::text AS category,
        'Every omop_cdm.person row has at least one omop_cdm.observation_period row (0% missing).' AS description,
        'omop_cdm.observation_period'::text AS table_name,
        'error'::text AS severity_tier,
        COUNT(*) FILTER (WHERE op.person_id IS NULL)::bigint AS violated_row_count,
        COUNT(*)::bigint AS total_row_count
    FROM {{ ref('person') }} AS pe
    LEFT JOIN (SELECT DISTINCT person_id FROM {{ ref('observation_period') }}) AS op
      ON op.person_id = pe.person_id

    UNION ALL

    -- 2. Blocking Conformance: All mapped concept_ids (> 0) in omop_cdm (7 clinical tables + unit/value) are active standard concepts
    SELECT
        'conformance_omop_standard_concepts',
        'CONFORMANCE',
        'All non-zero primary, value_as, and unit concept_ids across all 7 omop_cdm clinical tables are active standard_concept = S.',
        'omop_cdm.*',
        'error',
        (
            SELECT COUNT(*) FROM {{ ref('condition_occurrence') }} co
            LEFT JOIN {{ source('vocab', 'concept') }} c ON c.concept_id = co.condition_concept_id AND c.standard_concept = 'S' AND c.invalid_reason IS NULL
            WHERE co.condition_concept_id > 0 AND c.concept_id IS NULL
        ) + (
            SELECT COUNT(*) FROM {{ ref('drug_exposure') }} de
            LEFT JOIN {{ source('vocab', 'concept') }} c ON c.concept_id = de.drug_concept_id AND c.standard_concept = 'S' AND c.invalid_reason IS NULL
            WHERE de.drug_concept_id > 0 AND c.concept_id IS NULL
        ) + (
            SELECT COUNT(*) FROM {{ ref('measurement') }} m
            LEFT JOIN {{ source('vocab', 'concept') }} c ON c.concept_id = m.measurement_concept_id AND c.standard_concept = 'S' AND c.invalid_reason IS NULL
            LEFT JOIN {{ source('vocab', 'concept') }} cv ON cv.concept_id = m.value_as_concept_id AND cv.standard_concept = 'S' AND cv.invalid_reason IS NULL
            LEFT JOIN {{ source('vocab', 'concept') }} cu ON cu.concept_id = m.unit_concept_id AND cu.standard_concept = 'S' AND cu.invalid_reason IS NULL
            WHERE (m.measurement_concept_id > 0 AND c.concept_id IS NULL)
               OR (m.value_as_concept_id IS NOT NULL AND m.value_as_concept_id > 0 AND cv.concept_id IS NULL)
               OR (m.unit_concept_id IS NOT NULL AND m.unit_concept_id > 0 AND cu.concept_id IS NULL)
        ) + (
            SELECT COUNT(*) FROM {{ ref('procedure_occurrence') }} po
            LEFT JOIN {{ source('vocab', 'concept') }} c ON c.concept_id = po.procedure_concept_id AND c.standard_concept = 'S' AND c.invalid_reason IS NULL
            WHERE po.procedure_concept_id > 0 AND c.concept_id IS NULL
        ) + (
            SELECT COUNT(*) FROM {{ ref('observation') }} o
            LEFT JOIN {{ source('vocab', 'concept') }} c ON c.concept_id = o.observation_concept_id AND c.standard_concept = 'S' AND c.invalid_reason IS NULL
            LEFT JOIN {{ source('vocab', 'concept') }} cv ON cv.concept_id = o.value_as_concept_id AND cv.standard_concept = 'S' AND cv.invalid_reason IS NULL
            LEFT JOIN {{ source('vocab', 'concept') }} cu ON cu.concept_id = o.unit_concept_id AND cu.standard_concept = 'S' AND cu.invalid_reason IS NULL
            WHERE (o.observation_concept_id > 0 AND c.concept_id IS NULL)
               OR (o.value_as_concept_id IS NOT NULL AND o.value_as_concept_id > 0 AND cv.concept_id IS NULL)
               OR (o.unit_concept_id IS NOT NULL AND o.unit_concept_id > 0 AND cu.concept_id IS NULL)
        ) + (
            SELECT COUNT(*) FROM {{ ref('device_exposure') }} dv
            LEFT JOIN {{ source('vocab', 'concept') }} c ON c.concept_id = dv.device_concept_id AND c.standard_concept = 'S' AND c.invalid_reason IS NULL
            WHERE dv.device_concept_id > 0 AND c.concept_id IS NULL
        ) + (
            SELECT COUNT(*) FROM {{ ref('visit_occurrence') }} vo
            LEFT JOIN {{ source('vocab', 'concept') }} c ON c.concept_id = vo.visit_concept_id AND c.standard_concept = 'S' AND c.invalid_reason IS NULL
            WHERE vo.visit_concept_id > 0 AND c.concept_id IS NULL
        ),
        (
            (SELECT COUNT(*) FROM {{ ref('condition_occurrence') }})
            + (SELECT COUNT(*) FROM {{ ref('drug_exposure') }})
            + (SELECT COUNT(*) FROM {{ ref('measurement') }})
            + (SELECT COUNT(*) FROM {{ ref('procedure_occurrence') }})
            + (SELECT COUNT(*) FROM {{ ref('observation') }})
            + (SELECT COUNT(*) FROM {{ ref('device_exposure') }})
            + (SELECT COUNT(*) FROM {{ ref('visit_occurrence') }})
        )

    UNION ALL

    -- 3. Blocking Conformance: Date interval validity across all OMOP interval tables
    SELECT
        'conformance_omop_interval_validity',
        'CONFORMANCE',
        'Zero rows have end_date < start_date across all OMOP CDM interval and era tables.',
        'omop_cdm.*',
        'error',
        (
            (SELECT COUNT(*) FROM {{ ref('observation_period') }} WHERE observation_period_end_date < observation_period_start_date)
            + (SELECT COUNT(*) FROM {{ ref('visit_occurrence') }} WHERE visit_end_date < visit_start_date)
            + (SELECT COUNT(*) FROM {{ ref('condition_occurrence') }} WHERE condition_end_date IS NOT NULL AND condition_end_date < condition_start_date)
            + (SELECT COUNT(*) FROM {{ ref('drug_exposure') }} WHERE drug_exposure_end_date < drug_exposure_start_date)
            + (SELECT COUNT(*) FROM {{ ref('procedure_occurrence') }} WHERE procedure_end_date IS NOT NULL AND procedure_end_date < procedure_date)
            + (SELECT COUNT(*) FROM {{ ref('device_exposure') }} WHERE device_exposure_end_date IS NOT NULL AND device_exposure_end_date < device_exposure_start_date)
            + (SELECT COUNT(*) FROM {{ ref('payer_plan_period') }} WHERE payer_plan_period_end_date < payer_plan_period_start_date)
            + (SELECT COUNT(*) FROM {{ ref('condition_era') }} WHERE condition_era_end_date < condition_era_start_date)
            + (SELECT COUNT(*) FROM {{ ref('drug_era') }} WHERE drug_era_end_date < drug_era_start_date)
        ),
        (
            (SELECT COUNT(*) FROM {{ ref('observation_period') }})
            + (SELECT COUNT(*) FROM {{ ref('visit_occurrence') }})
            + (SELECT COUNT(*) FROM {{ ref('condition_occurrence') }})
            + (SELECT COUNT(*) FROM {{ ref('drug_exposure') }})
            + (SELECT COUNT(*) FROM {{ ref('procedure_occurrence') }})
            + (SELECT COUNT(*) FROM {{ ref('device_exposure') }})
            + (SELECT COUNT(*) FROM {{ ref('payer_plan_period') }})
            + (SELECT COUNT(*) FROM {{ ref('condition_era') }})
            + (SELECT COUNT(*) FROM {{ ref('drug_era') }})
        )

    UNION ALL

    -- 4. Blocking Conformance: Zero concept_id = 0 leakage & complete Dual-Key names across all analytics_mart tables
    SELECT
        'conformance_mart_dual_key_and_no_zero_concepts',
        'CONFORMANCE',
        'All analytics_mart tables exclude primary concept_id = 0 and pair every non-null *_concept_id with a non-null *_name.',
        'analytics_mart.*',
        'error',
        (
            (SELECT COUNT(*) FROM {{ ref('mart_conditions') }} WHERE condition_concept_id <= 0 OR condition_name IS NULL OR (visit_concept_id IS NOT NULL AND (visit_concept_id <= 0 OR visit_name IS NULL)))
            + (SELECT COUNT(*) FROM {{ ref('mart_drug_exposures') }} WHERE drug_concept_id <= 0 OR drug_name IS NULL OR (primary_ingredient_concept_id IS NOT NULL AND (primary_ingredient_concept_id <= 0 OR primary_ingredient_name IS NULL)) OR (route_concept_id IS NOT NULL AND (route_concept_id <= 0 OR route_name IS NULL)))
            + (SELECT COUNT(*) FROM {{ ref('mart_measurements') }} WHERE measurement_concept_id <= 0 OR measurement_name IS NULL OR (unit_concept_id IS NOT NULL AND (unit_concept_id <= 0 OR unit_name IS NULL)) OR (value_as_concept_id IS NOT NULL AND (value_as_concept_id <= 0 OR value_as_concept_name IS NULL)))
            + (SELECT COUNT(*) FROM {{ ref('mart_procedures') }} WHERE procedure_concept_id <= 0 OR procedure_name IS NULL OR (visit_concept_id IS NOT NULL AND (visit_concept_id <= 0 OR visit_name IS NULL)))
            + (SELECT COUNT(*) FROM {{ ref('mart_observations') }} WHERE observation_concept_id <= 0 OR observation_name IS NULL OR (unit_concept_id IS NOT NULL AND (unit_concept_id <= 0 OR unit_name IS NULL)) OR (value_as_concept_id IS NOT NULL AND (value_as_concept_id <= 0 OR value_as_concept_name IS NULL)))
            + (SELECT COUNT(*) FROM {{ ref('mart_encounters') }} WHERE visit_concept_id <= 0 OR visit_name IS NULL OR (primary_diagnosis_concept_id IS NOT NULL AND (primary_diagnosis_concept_id <= 0 OR primary_diagnosis_name IS NULL)))
            + (SELECT COUNT(*) FROM {{ ref('mart_patient_summary') }} WHERE gender_concept_id IS NULL OR gender_concept_id <= 0 OR gender_name IS NULL OR (race_concept_id IS NOT NULL AND (race_concept_id <= 0 OR race_name IS NULL)) OR (ethnicity_concept_id IS NOT NULL AND (ethnicity_concept_id <= 0 OR ethnicity_name IS NULL)))
            + (SELECT COUNT(*) FROM {{ ref('mart_clinical_eras') }} WHERE era_concept_id <= 0 OR era_name IS NULL)
            + (SELECT COUNT(*) FROM {{ ref('mart_person_time_monthly') }} WHERE gender_concept_id <= 0 OR gender_name IS NULL)
        ),
        (
            (SELECT COUNT(*) FROM {{ ref('mart_conditions') }})
            + (SELECT COUNT(*) FROM {{ ref('mart_drug_exposures') }})
            + (SELECT COUNT(*) FROM {{ ref('mart_measurements') }})
            + (SELECT COUNT(*) FROM {{ ref('mart_procedures') }})
            + (SELECT COUNT(*) FROM {{ ref('mart_observations') }})
            + (SELECT COUNT(*) FROM {{ ref('mart_encounters') }})
            + (SELECT COUNT(*) FROM {{ ref('mart_patient_summary') }})
            + (SELECT COUNT(*) FROM {{ ref('mart_clinical_eras') }})
            + (SELECT COUNT(*) FROM {{ ref('mart_person_time_monthly') }})
        )

    UNION ALL

    -- 5. Blocking Conformance: mart_active_concepts >95% search-space reduction vs BOTH all & active standard vocab.concept
    SELECT
        'conformance_mart_active_concepts_reduction_gt_95pct',
        'CONFORMANCE',
        'mart_active_concepts reduces searchable concepts by >95% relative to both total vocab.concept and active standard vocab.concept.',
        'analytics_mart.mart_active_concepts',
        'error',
        CASE
            WHEN (1.0 - ((SELECT COUNT(*)::numeric FROM {{ ref('mart_active_concepts') }}) / NULLIF((SELECT COUNT(*)::numeric FROM {{ source('vocab', 'concept') }}), 0))) > 0.95
             AND (1.0 - ((SELECT COUNT(*)::numeric FROM {{ ref('mart_active_concepts') }}) / NULLIF((SELECT COUNT(*)::numeric FROM {{ source('vocab', 'concept') }} WHERE standard_concept = 'S' AND invalid_reason IS NULL), 0))) > 0.95
                THEN 0::bigint
            ELSE (SELECT COUNT(*)::bigint FROM {{ ref('mart_active_concepts') }})
        END,
        (SELECT COUNT(*)::bigint FROM {{ source('vocab', 'concept') }} WHERE standard_concept = 'S' AND invalid_reason IS NULL)

    UNION ALL

    -- 6. Blocking Conformance: Zero hardcoded disease boolean flags in mart_patient_summary
    SELECT
        'conformance_mart_patient_summary_no_disease_flags',
        'CONFORMANCE',
        'mart_patient_summary contains zero hardcoded disease boolean flag columns (only is_deceased permitted).',
        'analytics_mart.mart_patient_summary',
        'error',
        (
            SELECT COUNT(*)::bigint
            FROM information_schema.columns
            WHERE table_schema = 'analytics_mart'
              AND table_name = 'mart_patient_summary'
              AND data_type = 'boolean'
              AND column_name <> 'is_deceased'
        ),
        (
            SELECT COUNT(*)::bigint
            FROM information_schema.columns
            WHERE table_schema = 'analytics_mart'
              AND table_name = 'mart_patient_summary'
        )

    UNION ALL

    -- 7. Diagnostic Completeness: Unmapped rate in omop_cdm.condition_occurrence
    SELECT
        'completeness_condition_unmapped_rate',
        'COMPLETENESS',
        'Share of omop_cdm.condition_occurrence rows with condition_concept_id = 0 (diagnostic warn if > 1%).',
        'omop_cdm.condition_occurrence',
        'warn',
        COUNT(*) FILTER (WHERE condition_concept_id = 0)::bigint,
        COUNT(*)::bigint
    FROM {{ ref('condition_occurrence') }}

    UNION ALL

    -- 8. Diagnostic Completeness: Unmapped rate in omop_cdm.device_exposure
    SELECT
        'completeness_device_unmapped_rate',
        'COMPLETENESS',
        'Share of omop_cdm.device_exposure rows with device_concept_id = 0 (diagnostic warn if > 1%).',
        'omop_cdm.device_exposure',
        'warn',
        COUNT(*) FILTER (WHERE device_concept_id = 0)::bigint,
        COUNT(*)::bigint
    FROM {{ ref('device_exposure') }}

    UNION ALL

    -- 9. Diagnostic Completeness: Unmapped rate in omop_cdm.observation (includes synthetic DALY/QALY/QOLS)
    SELECT
        'completeness_observation_unmapped_rate',
        'COMPLETENESS',
        'Share of omop_cdm.observation rows with observation_concept_id = 0 (includes Synthea DALY/QALY/QOLS; diagnostic warn if > 1%).',
        'omop_cdm.observation',
        'warn',
        COUNT(*) FILTER (WHERE observation_concept_id = 0)::bigint,
        COUNT(*)::bigint
    FROM {{ ref('observation') }}

    UNION ALL

    -- 10. Diagnostic Completeness: Numeric measurement unit completeness (< 95% warns)
    SELECT
        'completeness_measurement_unit_populated',
        'COMPLETENESS',
        'Numeric omop_cdm.measurement rows missing standard UCUM unit_concept_id (diagnostic warn if missing > 5%).',
        'omop_cdm.measurement',
        'warn',
        COUNT(*) FILTER (WHERE value_as_number IS NOT NULL AND (unit_concept_id IS NULL OR unit_concept_id = 0))::bigint,
        COUNT(*) FILTER (WHERE value_as_number IS NOT NULL)::bigint
    FROM {{ ref('measurement') }}

    UNION ALL

    -- 11. Diagnostic Plausibility: Clinical events across ALL 7 tables dated strictly after death_date (C-1)
    SELECT
        'plausibility_events_after_death_date',
        'PLAUSIBILITY',
        'Clinical event rows across all 7 omop_cdm clinical tables occurring strictly after omop_cdm.death.death_date.',
        'omop_cdm.*',
        'warn',
        (
            (SELECT COUNT(*) FROM {{ ref('condition_occurrence') }} c JOIN {{ ref('death') }} d ON d.person_id = c.person_id WHERE c.condition_start_date > d.death_date)
            + (SELECT COUNT(*) FROM {{ ref('drug_exposure') }} de JOIN {{ ref('death') }} d ON d.person_id = de.person_id WHERE de.drug_exposure_start_date > d.death_date)
            + (SELECT COUNT(*) FROM {{ ref('procedure_occurrence') }} p JOIN {{ ref('death') }} d ON d.person_id = p.person_id WHERE p.procedure_date > d.death_date)
            + (SELECT COUNT(*) FROM {{ ref('measurement') }} m JOIN {{ ref('death') }} d ON d.person_id = m.person_id WHERE m.measurement_date > d.death_date)
            + (SELECT COUNT(*) FROM {{ ref('observation') }} o JOIN {{ ref('death') }} d ON d.person_id = o.person_id WHERE o.observation_date > d.death_date)
            + (SELECT COUNT(*) FROM {{ ref('device_exposure') }} dv JOIN {{ ref('death') }} d ON d.person_id = dv.person_id WHERE dv.device_exposure_start_date > d.death_date)
            + (SELECT COUNT(*) FROM {{ ref('visit_occurrence') }} vo JOIN {{ ref('death') }} d ON d.person_id = vo.person_id WHERE vo.visit_start_date > d.death_date)
        ),
        (
            (SELECT COUNT(*) FROM {{ ref('condition_occurrence') }})
            + (SELECT COUNT(*) FROM {{ ref('drug_exposure') }})
            + (SELECT COUNT(*) FROM {{ ref('procedure_occurrence') }})
            + (SELECT COUNT(*) FROM {{ ref('measurement') }})
            + (SELECT COUNT(*) FROM {{ ref('observation') }})
            + (SELECT COUNT(*) FROM {{ ref('device_exposure') }})
            + (SELECT COUNT(*) FROM {{ ref('visit_occurrence') }})
        )

    UNION ALL

    -- 12. Diagnostic Plausibility: Clinical events across ALL 7 tables outside observation_period (C-1)
    SELECT
        'plausibility_events_outside_observation_period',
        'PLAUSIBILITY',
        'Clinical event start dates across all 7 omop_cdm clinical tables falling outside the patient observation_period.',
        'omop_cdm.*',
        'warn',
        (
            (SELECT COUNT(*) FROM {{ ref('condition_occurrence') }} c JOIN {{ ref('observation_period') }} op ON op.person_id = c.person_id WHERE c.condition_start_date < op.observation_period_start_date OR c.condition_start_date > op.observation_period_end_date)
            + (SELECT COUNT(*) FROM {{ ref('drug_exposure') }} de JOIN {{ ref('observation_period') }} op ON op.person_id = de.person_id WHERE de.drug_exposure_start_date < op.observation_period_start_date OR de.drug_exposure_start_date > op.observation_period_end_date)
            + (SELECT COUNT(*) FROM {{ ref('procedure_occurrence') }} p JOIN {{ ref('observation_period') }} op ON op.person_id = p.person_id WHERE p.procedure_date < op.observation_period_start_date OR p.procedure_date > op.observation_period_end_date)
            + (SELECT COUNT(*) FROM {{ ref('measurement') }} m JOIN {{ ref('observation_period') }} op ON op.person_id = m.person_id WHERE m.measurement_date < op.observation_period_start_date OR m.measurement_date > op.observation_period_end_date)
            + (SELECT COUNT(*) FROM {{ ref('observation') }} o JOIN {{ ref('observation_period') }} op ON op.person_id = o.person_id WHERE o.observation_date < op.observation_period_start_date OR o.observation_date > op.observation_period_end_date)
            + (SELECT COUNT(*) FROM {{ ref('device_exposure') }} dv JOIN {{ ref('observation_period') }} op ON op.person_id = dv.person_id WHERE dv.device_exposure_start_date < op.observation_period_start_date OR dv.device_exposure_start_date > op.observation_period_end_date)
            + (SELECT COUNT(*) FROM {{ ref('visit_occurrence') }} vo JOIN {{ ref('observation_period') }} op ON op.person_id = vo.person_id WHERE vo.visit_start_date < op.observation_period_start_date OR vo.visit_start_date > op.observation_period_end_date)
        ),
        (
            (SELECT COUNT(*) FROM {{ ref('condition_occurrence') }})
            + (SELECT COUNT(*) FROM {{ ref('drug_exposure') }})
            + (SELECT COUNT(*) FROM {{ ref('procedure_occurrence') }})
            + (SELECT COUNT(*) FROM {{ ref('measurement') }})
            + (SELECT COUNT(*) FROM {{ ref('observation') }})
            + (SELECT COUNT(*) FROM {{ ref('device_exposure') }})
            + (SELECT COUNT(*) FROM {{ ref('visit_occurrence') }})
        )

    UNION ALL

    -- 13. Diagnostic Plausibility: Implausible numeric measurement values (negative vitals/labs or HbA1c > 25%)
    SELECT
        'plausibility_implausible_measurement_values',
        'PLAUSIBILITY',
        'Numeric measurements with negative physical values (BP/weight/height/BMI) or HbA1c > 25%.',
        'omop_cdm.measurement',
        'warn',
        COUNT(*) FILTER (
            WHERE value_as_number IS NOT NULL
              AND (
                    (measurement_concept_id IN (3004249, 3012888, 3025315, 3036277, 3038553) AND value_as_number <= 0)
                    OR (measurement_concept_id = 3004410 AND (value_as_number <= 0 OR value_as_number > 25))
                  )
        )::bigint,
        COUNT(*) FILTER (WHERE value_as_number IS NOT NULL)::bigint
    FROM {{ ref('measurement') }}
)
SELECT
    check_id,
    category,
    description,
    table_name,
    severity_tier,
    CASE
        WHEN check_id = 'completeness_measurement_unit_populated' THEN
            CASE
                WHEN total_row_count > 0 AND (violated_row_count::double precision / total_row_count) > 0.05 THEN 'WARN'
                ELSE 'PASS'
            END
        WHEN severity_tier = 'error' THEN
            CASE WHEN violated_row_count > 0 THEN 'FAIL' ELSE 'PASS' END
        ELSE
            CASE
                WHEN check_id LIKE 'completeness_%_unmapped_rate' THEN
                    CASE WHEN total_row_count > 0 AND (violated_row_count::double precision / total_row_count) > 0.01 THEN 'WARN' ELSE 'PASS' END
                WHEN violated_row_count > 0 THEN 'WARN'
                ELSE 'PASS'
            END
    END::text AS status,
    violated_row_count,
    total_row_count,
    COALESCE(
        ROUND((violated_row_count::numeric / NULLIF(total_row_count, 0)), 6),
        0.0::numeric
    ) AS violation_rate
FROM raw_checks
ORDER BY
    CASE severity_tier WHEN 'error' THEN 0 ELSE 1 END,
    check_id

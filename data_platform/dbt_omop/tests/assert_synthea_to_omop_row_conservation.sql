{{ config(severity='error') }}

WITH checks AS (
    SELECT
        'person_count'::text AS check_name,
        (SELECT COUNT(*)::bigint FROM {{ source('synthea_raw', 'patients') }}) AS expected_count,
        (SELECT COUNT(*)::bigint FROM {{ ref('person') }}) AS actual_count

    UNION ALL

    SELECT
        'visit_occurrence_count',
        (SELECT COUNT(*)::bigint FROM {{ source('synthea_raw', 'encounters') }}),
        (SELECT COUNT(*)::bigint FROM {{ ref('visit_occurrence') }})

    UNION ALL

    SELECT
        'death_count',
        (SELECT COUNT(*)::bigint FROM {{ source('synthea_raw', 'patients') }} WHERE "DEATHDATE" IS NOT NULL),
        (SELECT COUNT(*)::bigint FROM {{ ref('death') }})

    UNION ALL

    SELECT
        'clinical_domain_routed_row_conservation',
        (
            (SELECT COUNT(*)::bigint FROM {{ ref('stg_synthea_conditions_mapped') }})
            + (SELECT COUNT(*)::bigint FROM {{ ref('stg_synthea_medications_mapped') }})
            + (SELECT COUNT(*)::bigint FROM {{ ref('stg_synthea_immunizations_mapped') }})
            + (SELECT COUNT(*)::bigint FROM {{ ref('stg_synthea_procedures_mapped') }})
            + (SELECT COUNT(*)::bigint FROM {{ ref('stg_synthea_observations_mapped') }})
            + (SELECT COUNT(*)::bigint FROM {{ ref('stg_synthea_allergies_mapped') }})
            + (SELECT COUNT(*)::bigint FROM {{ ref('stg_synthea_devices_mapped') }})
        ),
        (
            (SELECT COUNT(*)::bigint FROM {{ ref('condition_occurrence') }})
            + (SELECT COUNT(*)::bigint FROM {{ ref('drug_exposure') }})
            + (SELECT COUNT(*)::bigint FROM {{ ref('procedure_occurrence') }})
            + (SELECT COUNT(*)::bigint FROM {{ ref('measurement') }})
            + (SELECT COUNT(*)::bigint FROM {{ ref('observation') }})
            + (SELECT COUNT(*)::bigint FROM {{ ref('device_exposure') }})
        )
)
SELECT check_name, expected_count, actual_count
FROM checks
WHERE expected_count <> actual_count

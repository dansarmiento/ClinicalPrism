{{
    config(
        post_hook=[
            "{{ set_not_null(['provider_id']) }}",
            "{{ add_pk('xpk_provider', 'provider_id', 'omop_cdm') }}",
            "{{ add_index('idx_provider_id_1', '(provider_id ASC)') }}",
        ]
    )
}}

SELECT
    ROW_NUMBER() OVER (ORDER BY pr."Id")::integer AS provider_id,
    LEFT(pr."NAME", 255)::varchar(255) AS provider_name,
    NULL::varchar(20) AS npi,
    NULL::varchar(20) AS dea,
    NULL::integer AS specialty_concept_id,
    cs.care_site_id::integer AS care_site_id,
    NULL::integer AS year_of_birth,
    CASE pr."GENDER"
        WHEN 'M' THEN 8507
        WHEN 'F' THEN 8532
        ELSE NULL
    END::integer AS gender_concept_id,
    LEFT(pr."Id", 50)::varchar(50) AS provider_source_value,
    LEFT(pr."SPECIALITY", 50)::varchar(50) AS specialty_source_value,
    NULL::integer AS specialty_source_concept_id,
    LEFT(pr."GENDER", 50)::varchar(50) AS gender_source_value,
    NULL::integer AS gender_source_concept_id
FROM {{ source('synthea_raw', 'providers') }} AS pr
LEFT JOIN {{ ref('care_site') }} AS cs
  ON cs.care_site_source_value = LEFT(pr."ORGANIZATION", 50)

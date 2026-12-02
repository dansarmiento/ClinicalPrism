{{
    config(
        post_hook=[
            "{{ set_not_null(['cdm_source_name', 'cdm_source_abbreviation', 'cdm_holder', 'source_release_date', 'cdm_release_date', 'cdm_version_concept_id', 'vocabulary_version']) }}",
        ]
    )
}}

SELECT
    'Synthea v3.3.0 Massachusetts 10K'::varchar(255) AS cdm_source_name,
    'SYNTHEA_MA_10K'::varchar(25) AS cdm_source_abbreviation,
    'ClinicalPrism'::varchar(255) AS cdm_holder,
    'Tier 2 Massachusetts Synthea v3.3.0 cohort (seed=42, -p 10000, -r 20261201) transformed into OHDSI OMOP CDM v5.4 via dbt.'::text AS source_description,
    'https://synthetichealth.github.io/synthea/'::varchar(255) AS source_documentation_reference,
    'data_platform/dbt_omop'::varchar(255) AS cdm_etl_reference,
    DATE '{{ var("as_of_date") }}' AS source_release_date,
    DATE '{{ var("as_of_date") }}' AS cdm_release_date,
    '5.4'::varchar(10) AS cdm_version,
    756265::integer AS cdm_version_concept_id,
    LEFT(v.vocabulary_version, 20)::varchar(20) AS vocabulary_version
FROM {{ source('vocab', 'vocabulary') }} AS v
WHERE v.vocabulary_id = 'None'
LIMIT 1

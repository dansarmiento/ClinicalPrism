{{
    config(
        post_hook=[
            "{{ set_not_null(['care_site_id']) }}",
            "{{ add_pk('xpk_care_site', 'care_site_id', 'omop_cdm') }}",
            "{{ add_index('idx_care_site_id_1', '(care_site_id ASC)') }}",
        ]
    )
}}

SELECT
    ROW_NUMBER() OVER (ORDER BY o."Id")::integer AS care_site_id,
    LEFT(o."NAME", 255)::varchar(255) AS care_site_name,
    NULL::integer AS place_of_service_concept_id,
    NULL::integer AS location_id,
    LEFT(o."Id", 50)::varchar(50) AS care_site_source_value,
    NULL::varchar(50) AS place_of_service_source_value
FROM {{ source('synthea_raw', 'organizations') }} AS o

{{
    config(
        post_hook=[
            "{{ set_not_null(['person_id', 'gender_concept_id', 'year_of_birth', 'race_concept_id', 'ethnicity_concept_id']) }}",
            "{{ add_pk('xpk_person', 'person_id', 'omop_cdm') }}",
            "{{ add_index('idx_person_id', '(person_id ASC)') }}",
            "{{ add_index('idx_gender', '(gender_concept_id ASC)') }}",
        ]
    )
}}

SELECT
    ROW_NUMBER() OVER (ORDER BY p."Id")::integer AS person_id,
    CASE p."GENDER"
        WHEN 'M' THEN 8507
        WHEN 'F' THEN 8532
        ELSE 0
    END::integer AS gender_concept_id,
    EXTRACT(YEAR FROM p."BIRTHDATE")::integer AS year_of_birth,
    EXTRACT(MONTH FROM p."BIRTHDATE")::integer AS month_of_birth,
    EXTRACT(DAY FROM p."BIRTHDATE")::integer AS day_of_birth,
    p."BIRTHDATE"::timestamp AS birth_datetime,
    CASE LOWER(COALESCE(p."RACE", ''))
        WHEN 'white' THEN 8527
        WHEN 'black' THEN 8516
        WHEN 'asian' THEN 8515
        WHEN 'native' THEN 8657
        WHEN 'hawaiian' THEN 8557
        ELSE 0
    END::integer AS race_concept_id,
    CASE LOWER(COALESCE(p."ETHNICITY", ''))
        WHEN 'hispanic' THEN 38003563
        WHEN 'nonhispanic' THEN 38003564
        ELSE 0
    END::integer AS ethnicity_concept_id,
    loc.location_id::integer AS location_id,
    NULL::integer AS provider_id,
    NULL::integer AS care_site_id,
    LEFT(p."Id", 50)::varchar(50) AS person_source_value,
    LEFT(p."GENDER", 50)::varchar(50) AS gender_source_value,
    NULL::integer AS gender_source_concept_id,
    LEFT(p."RACE", 50)::varchar(50) AS race_source_value,
    NULL::integer AS race_source_concept_id,
    LEFT(p."ETHNICITY", 50)::varchar(50) AS ethnicity_source_value,
    NULL::integer AS ethnicity_source_concept_id
FROM {{ source('synthea_raw', 'patients') }} AS p
LEFT JOIN {{ ref('location') }} AS loc
  ON loc.location_source_value = LEFT(
        CONCAT_WS(
            '|',
            COALESCE(p."ADDRESS", ''),
            COALESCE(p."CITY", ''),
            COALESCE(p."STATE", ''),
            COALESCE(p."ZIP", '')
        ),
        50
     )

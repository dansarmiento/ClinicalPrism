{{
    config(
        post_hook=[
            "{{ set_not_null(['person_id', 'death_date']) }}",
            "{{ add_index('idx_death_person_id_1', '(person_id ASC)') }}",
        ]
    )
}}

SELECT
    pe.person_id::integer AS person_id,
    GREATEST(p."BIRTHDATE", p."DEATHDATE")::date AS death_date,
    GREATEST(p."BIRTHDATE", p."DEATHDATE")::timestamp AS death_datetime,
    32817::integer AS death_type_concept_id,
    NULL::integer AS cause_concept_id,
    NULL::varchar(50) AS cause_source_value,
    NULL::integer AS cause_source_concept_id
FROM {{ source('synthea_raw', 'patients') }} AS p
JOIN {{ ref('person') }} AS pe
  ON pe.person_source_value = LEFT(p."Id", 50)
WHERE p."DEATHDATE" IS NOT NULL

{{
    config(
        post_hook=[
            "{{ set_not_null(['payer_plan_period_id', 'person_id', 'payer_plan_period_start_date', 'payer_plan_period_end_date']) }}",
            "{{ add_pk('xpk_payer_plan_period', 'payer_plan_period_id', 'omop_cdm') }}",
            "{{ add_index('idx_period_person_id_1', '(person_id ASC)') }}",
        ]
    )
}}

SELECT
    ROW_NUMBER() OVER (ORDER BY pe.person_id, pt."START_DATE", pt."PAYER", pt."MEMBERID")::integer AS payer_plan_period_id,
    pe.person_id::integer AS person_id,
    (pt."START_DATE" AT TIME ZONE 'UTC')::date AS payer_plan_period_start_date,
    GREATEST(
        (pt."START_DATE" AT TIME ZONE 'UTC')::date,
        LEAST(
            COALESCE((pt."END_DATE" AT TIME ZONE 'UTC')::date, DATE '{{ var("as_of_date") }}'),
            COALESCE(d.death_date, DATE '{{ var("as_of_date") }}')
        )
    ) AS payer_plan_period_end_date,
    NULL::integer AS payer_concept_id,
    LEFT(pay."NAME", 50)::varchar(50) AS payer_source_value,
    NULL::integer AS payer_source_concept_id,
    NULL::integer AS plan_concept_id,
    LEFT(pt."PLAN_OWNERSHIP", 50)::varchar(50) AS plan_source_value,
    NULL::integer AS plan_source_concept_id,
    NULL::integer AS sponsor_concept_id,
    LEFT(pt."OWNER_NAME", 50)::varchar(50) AS sponsor_source_value,
    NULL::integer AS sponsor_source_concept_id,
    LEFT(pt."MEMBERID", 50)::varchar(50) AS family_source_value,
    NULL::integer AS stop_reason_concept_id,
    NULL::varchar(50) AS stop_reason_source_value,
    NULL::integer AS stop_reason_source_concept_id
FROM {{ source('synthea_raw', 'payer_transitions') }} AS pt
JOIN {{ ref('person') }} AS pe
  ON pe.person_source_value = LEFT(pt."PATIENT", 50)
LEFT JOIN {{ ref('death') }} AS d
  ON d.person_id = pe.person_id
LEFT JOIN {{ source('synthea_raw', 'payers') }} AS pay
  ON pay."Id" = pt."PAYER"

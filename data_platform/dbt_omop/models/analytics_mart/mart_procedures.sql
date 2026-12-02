{{
    config(
        post_hook=[
            "{{ set_not_null(['procedure_occurrence_id', 'person_id', 'procedure_concept_id', 'procedure_name', 'procedure_date', 'procedure_year_month', 'age_at_procedure']) }}",
            "{{ add_pk('xpk_mart_procedures', 'procedure_occurrence_id', 'analytics_mart') }}",
            "{{ add_index('idx_mart_procedures_concept_date_person', '(procedure_concept_id, procedure_date, person_id)') }}",
            "{{ add_index('idx_mart_procedures_person', '(person_id)') }}",
        ]
    )
}}

SELECT
    po.procedure_occurrence_id,
    po.person_id,
    po.visit_occurrence_id,
    po.procedure_concept_id,
    pc.concept_name AS procedure_name,
    po.procedure_date,
    po.procedure_end_date,
    TO_CHAR(po.procedure_date, 'YYYY-MM')::varchar(7) AS procedure_year_month,
    GREATEST(
        0,
        EXTRACT(YEAR FROM AGE(po.procedure_date, pe.birth_datetime::date))
    )::integer AS age_at_procedure,
    po.quantity,
    NULLIF(vo.visit_concept_id, 0)::integer AS visit_concept_id,
    vc.concept_name AS visit_name
FROM {{ ref('procedure_occurrence') }} AS po
JOIN {{ ref('person') }} AS pe
  ON pe.person_id = po.person_id
JOIN {{ source('vocab', 'concept') }} AS pc
  ON pc.concept_id = po.procedure_concept_id
LEFT JOIN {{ ref('visit_occurrence') }} AS vo
  ON vo.visit_occurrence_id = po.visit_occurrence_id
LEFT JOIN {{ source('vocab', 'concept') }} AS vc
  ON vc.concept_id = NULLIF(vo.visit_concept_id, 0)
WHERE po.procedure_concept_id > 0

{{
    config(
        post_hook=[
            "{{ set_not_null(['drug_exposure_id', 'person_id', 'drug_concept_id', 'drug_exposure_start_date', 'drug_exposure_end_date', 'drug_type_concept_id']) }}",
            "{{ add_pk('xpk_drug_exposure', 'drug_exposure_id', 'omop_cdm') }}",
            "{{ add_index('idx_drug_person_id_1', '(person_id ASC)') }}",
            "{{ add_index('idx_drug_concept_id_1', '(drug_concept_id ASC)') }}",
            "{{ add_index('idx_drug_visit_id_1', '(visit_occurrence_id ASC)') }}",
            "{{ add_index('idx_drug_concept_date_person', '(drug_concept_id, drug_exposure_start_date, person_id)') }}",
        ]
    )
}}

WITH routed_drugs AS (
    SELECT
        m.patient_source_id,
        m.encounter_source_id,
        m.standard_concept_id AS drug_concept_id,
        m.start_date AS drug_exposure_start_date,
        m.start_datetime AS drug_exposure_start_datetime,
        m.end_date AS drug_exposure_end_date,
        m.end_datetime AS drug_exposure_end_datetime,
        m.quantity,
        m.days_supply,
        m.source_code,
        m.source_concept_id
    FROM {{ ref('stg_synthea_medications_mapped') }} AS m
    WHERE m.target_domain_id = 'Drug' OR m.standard_concept_id = 0

    UNION ALL

    SELECT
        i.patient_source_id,
        i.encounter_source_id,
        i.standard_concept_id AS drug_concept_id,
        i.start_date AS drug_exposure_start_date,
        i.start_datetime AS drug_exposure_start_datetime,
        i.end_date AS drug_exposure_end_date,
        i.start_datetime AS drug_exposure_end_datetime,
        1::numeric AS quantity,
        1::integer AS days_supply,
        i.source_code,
        i.source_concept_id
    FROM {{ ref('stg_synthea_immunizations_mapped') }} AS i
    WHERE i.target_domain_id = 'Drug' OR i.standard_concept_id = 0

    UNION ALL

    SELECT
        p.patient_source_id,
        p.encounter_source_id,
        p.standard_concept_id AS drug_concept_id,
        p.start_date AS drug_exposure_start_date,
        p.start_datetime AS drug_exposure_start_datetime,
        p.end_date AS drug_exposure_end_date,
        p.end_datetime AS drug_exposure_end_datetime,
        1::numeric AS quantity,
        1::integer AS days_supply,
        p.source_code,
        p.source_concept_id
    FROM {{ ref('stg_synthea_procedures_mapped') }} AS p
    WHERE p.target_domain_id = 'Drug' AND p.standard_concept_id > 0
)
SELECT
    ROW_NUMBER() OVER (
        ORDER BY
            pe.person_id,
            rd.drug_exposure_start_date,
            rd.drug_exposure_start_datetime NULLS LAST,
            rd.drug_exposure_end_date,
            rd.drug_concept_id,
            rd.source_code,
            rd.encounter_source_id NULLS LAST,
            rd.quantity NULLS LAST,
            rd.source_concept_id
    )::integer AS drug_exposure_id,
    pe.person_id::integer AS person_id,
    rd.drug_concept_id::integer AS drug_concept_id,
    rd.drug_exposure_start_date::date AS drug_exposure_start_date,
    rd.drug_exposure_start_datetime::timestamp AS drug_exposure_start_datetime,
    rd.drug_exposure_end_date::date AS drug_exposure_end_date,
    rd.drug_exposure_end_datetime::timestamp AS drug_exposure_end_datetime,
    rd.drug_exposure_end_date::date AS verbatim_end_date,
    32817::integer AS drug_type_concept_id,
    NULL::varchar(20) AS stop_reason,
    NULL::integer AS refills,
    rd.quantity::numeric AS quantity,
    rd.days_supply::integer AS days_supply,
    NULL::text AS sig,
    NULL::integer AS route_concept_id,
    NULL::varchar(50) AS lot_number,
    v.provider_id::integer AS provider_id,
    v.visit_occurrence_id::integer AS visit_occurrence_id,
    NULL::integer AS visit_detail_id,
    LEFT(rd.source_code, 50)::varchar(50) AS drug_source_value,
    NULLIF(rd.source_concept_id, 0)::integer AS drug_source_concept_id,
    NULL::varchar(50) AS route_source_value,
    NULL::varchar(50) AS dose_unit_source_value
FROM routed_drugs AS rd
JOIN {{ ref('person') }} AS pe
  ON pe.person_source_value = LEFT(rd.patient_source_id, 50)
LEFT JOIN {{ ref('visit_occurrence') }} AS v
  ON v.visit_source_value = LEFT(rd.encounter_source_id, 50)

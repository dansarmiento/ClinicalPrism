-- =============================================================================
-- ClinicalPrism Milestone M1: Load-First, Index-Second 4-Layer Post-Load Indexing
-- Executed AFTER bulk COPY loads (`vocab`, `synthea_raw`) as `clinicalprism_admin`.
-- Cross-table FOREIGN KEY constraints are intentionally omitted.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- Layer 1: Official OHDSI Primary Keys & Core B-Tree Indexes
-- -----------------------------------------------------------------------------

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_concept' AND connamespace = 'vocab'::regnamespace) THEN
        ALTER TABLE vocab.concept ADD CONSTRAINT xpk_concept PRIMARY KEY (concept_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_vocabulary' AND connamespace = 'vocab'::regnamespace) THEN
        ALTER TABLE vocab.vocabulary ADD CONSTRAINT xpk_vocabulary PRIMARY KEY (vocabulary_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_domain' AND connamespace = 'vocab'::regnamespace) THEN
        ALTER TABLE vocab.domain ADD CONSTRAINT xpk_domain PRIMARY KEY (domain_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_concept_class' AND connamespace = 'vocab'::regnamespace) THEN
        ALTER TABLE vocab.concept_class ADD CONSTRAINT xpk_concept_class PRIMARY KEY (concept_class_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_relationship' AND connamespace = 'vocab'::regnamespace) THEN
        ALTER TABLE vocab.relationship ADD CONSTRAINT xpk_relationship PRIMARY KEY (relationship_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_person' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.person ADD CONSTRAINT xpk_person PRIMARY KEY (person_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_observation_period' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.observation_period ADD CONSTRAINT xpk_observation_period PRIMARY KEY (observation_period_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_visit_occurrence' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.visit_occurrence ADD CONSTRAINT xpk_visit_occurrence PRIMARY KEY (visit_occurrence_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_visit_detail' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.visit_detail ADD CONSTRAINT xpk_visit_detail PRIMARY KEY (visit_detail_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_condition_occurrence' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.condition_occurrence ADD CONSTRAINT xpk_condition_occurrence PRIMARY KEY (condition_occurrence_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_drug_exposure' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.drug_exposure ADD CONSTRAINT xpk_drug_exposure PRIMARY KEY (drug_exposure_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_procedure_occurrence' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.procedure_occurrence ADD CONSTRAINT xpk_procedure_occurrence PRIMARY KEY (procedure_occurrence_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_device_exposure' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.device_exposure ADD CONSTRAINT xpk_device_exposure PRIMARY KEY (device_exposure_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_measurement' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.measurement ADD CONSTRAINT xpk_measurement PRIMARY KEY (measurement_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_observation' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.observation ADD CONSTRAINT xpk_observation PRIMARY KEY (observation_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_note' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.note ADD CONSTRAINT xpk_note PRIMARY KEY (note_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_note_nlp' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.note_nlp ADD CONSTRAINT xpk_note_nlp PRIMARY KEY (note_nlp_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_specimen' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.specimen ADD CONSTRAINT xpk_specimen PRIMARY KEY (specimen_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_location' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.location ADD CONSTRAINT xpk_location PRIMARY KEY (location_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_care_site' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.care_site ADD CONSTRAINT xpk_care_site PRIMARY KEY (care_site_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_provider' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.provider ADD CONSTRAINT xpk_provider PRIMARY KEY (provider_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_payer_plan_period' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.payer_plan_period ADD CONSTRAINT xpk_payer_plan_period PRIMARY KEY (payer_plan_period_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_cost' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.cost ADD CONSTRAINT xpk_cost PRIMARY KEY (cost_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_drug_era' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.drug_era ADD CONSTRAINT xpk_drug_era PRIMARY KEY (drug_era_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_dose_era' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.dose_era ADD CONSTRAINT xpk_dose_era PRIMARY KEY (dose_era_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_condition_era' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.condition_era ADD CONSTRAINT xpk_condition_era PRIMARY KEY (condition_era_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_episode' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.episode ADD CONSTRAINT xpk_episode PRIMARY KEY (episode_id);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'xpk_metadata' AND connamespace = 'omop_cdm'::regnamespace) THEN
        ALTER TABLE omop_cdm.metadata ADD CONSTRAINT xpk_metadata PRIMARY KEY (metadata_id);
    END IF;
END
$$;

-- Core OHDSI vocabulary B-trees
CREATE INDEX IF NOT EXISTS idx_concept_concept_id ON vocab.concept (concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_concept_code ON vocab.concept (concept_code ASC);
CREATE INDEX IF NOT EXISTS idx_concept_vocabulary_id ON vocab.concept (vocabulary_id ASC);
CREATE INDEX IF NOT EXISTS idx_concept_domain_id ON vocab.concept (domain_id ASC);
CREATE INDEX IF NOT EXISTS idx_concept_class_id ON vocab.concept (concept_class_id ASC);
CREATE INDEX IF NOT EXISTS idx_vocabulary_vocabulary_id ON vocab.vocabulary (vocabulary_id ASC);
CREATE INDEX IF NOT EXISTS idx_domain_domain_id ON vocab.domain (domain_id ASC);
CREATE INDEX IF NOT EXISTS idx_concept_class_class_id ON vocab.concept_class (concept_class_id ASC);
CREATE INDEX IF NOT EXISTS idx_concept_relationship_id_1 ON vocab.concept_relationship (concept_id_1 ASC);
CREATE INDEX IF NOT EXISTS idx_concept_relationship_id_2 ON vocab.concept_relationship (concept_id_2 ASC);
CREATE INDEX IF NOT EXISTS idx_concept_relationship_id_3 ON vocab.concept_relationship (relationship_id ASC);
CREATE INDEX IF NOT EXISTS idx_relationship_rel_id ON vocab.relationship (relationship_id ASC);
CREATE INDEX IF NOT EXISTS idx_concept_synonym_id ON vocab.concept_synonym (concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_concept_ancestor_id_1 ON vocab.concept_ancestor (ancestor_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_concept_ancestor_id_2 ON vocab.concept_ancestor (descendant_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_source_to_concept_map_3 ON vocab.source_to_concept_map (target_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_source_to_concept_map_1 ON vocab.source_to_concept_map (source_vocabulary_id ASC);
CREATE INDEX IF NOT EXISTS idx_source_to_concept_map_2 ON vocab.source_to_concept_map (target_vocabulary_id ASC);
CREATE INDEX IF NOT EXISTS idx_source_to_concept_map_c ON vocab.source_to_concept_map (source_code ASC);
CREATE INDEX IF NOT EXISTS idx_drug_strength_id_1 ON vocab.drug_strength (drug_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_drug_strength_id_2 ON vocab.drug_strength (ingredient_concept_id ASC);

-- Core OHDSI omop_cdm B-trees
CREATE INDEX IF NOT EXISTS idx_person_id ON omop_cdm.person (person_id ASC);
CREATE INDEX IF NOT EXISTS idx_gender ON omop_cdm.person (gender_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_observation_period_id_1 ON omop_cdm.observation_period (person_id ASC);
CREATE INDEX IF NOT EXISTS idx_visit_person_id_1 ON omop_cdm.visit_occurrence (person_id ASC);
CREATE INDEX IF NOT EXISTS idx_visit_concept_id_1 ON omop_cdm.visit_occurrence (visit_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_visit_det_person_id_1 ON omop_cdm.visit_detail (person_id ASC);
CREATE INDEX IF NOT EXISTS idx_visit_det_concept_id_1 ON omop_cdm.visit_detail (visit_detail_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_visit_det_occ_id ON omop_cdm.visit_detail (visit_occurrence_id ASC);
CREATE INDEX IF NOT EXISTS idx_condition_person_id_1 ON omop_cdm.condition_occurrence (person_id ASC);
CREATE INDEX IF NOT EXISTS idx_condition_concept_id_1 ON omop_cdm.condition_occurrence (condition_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_condition_visit_id_1 ON omop_cdm.condition_occurrence (visit_occurrence_id ASC);
CREATE INDEX IF NOT EXISTS idx_drug_person_id_1 ON omop_cdm.drug_exposure (person_id ASC);
CREATE INDEX IF NOT EXISTS idx_drug_concept_id_1 ON omop_cdm.drug_exposure (drug_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_drug_visit_id_1 ON omop_cdm.drug_exposure (visit_occurrence_id ASC);
CREATE INDEX IF NOT EXISTS idx_procedure_person_id_1 ON omop_cdm.procedure_occurrence (person_id ASC);
CREATE INDEX IF NOT EXISTS idx_procedure_concept_id_1 ON omop_cdm.procedure_occurrence (procedure_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_procedure_visit_id_1 ON omop_cdm.procedure_occurrence (visit_occurrence_id ASC);
CREATE INDEX IF NOT EXISTS idx_device_person_id_1 ON omop_cdm.device_exposure (person_id ASC);
CREATE INDEX IF NOT EXISTS idx_device_concept_id_1 ON omop_cdm.device_exposure (device_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_device_visit_id_1 ON omop_cdm.device_exposure (visit_occurrence_id ASC);
CREATE INDEX IF NOT EXISTS idx_measurement_person_id_1 ON omop_cdm.measurement (person_id ASC);
CREATE INDEX IF NOT EXISTS idx_measurement_concept_id_1 ON omop_cdm.measurement (measurement_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_measurement_visit_id_1 ON omop_cdm.measurement (visit_occurrence_id ASC);
CREATE INDEX IF NOT EXISTS idx_observation_person_id_1 ON omop_cdm.observation (person_id ASC);
CREATE INDEX IF NOT EXISTS idx_observation_concept_id_1 ON omop_cdm.observation (observation_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_observation_visit_id_1 ON omop_cdm.observation (visit_occurrence_id ASC);
CREATE INDEX IF NOT EXISTS idx_death_person_id_1 ON omop_cdm.death (person_id ASC);
CREATE INDEX IF NOT EXISTS idx_note_person_id_1 ON omop_cdm.note (person_id ASC);
CREATE INDEX IF NOT EXISTS idx_note_concept_id_1 ON omop_cdm.note (note_type_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_note_visit_id_1 ON omop_cdm.note (visit_occurrence_id ASC);
CREATE INDEX IF NOT EXISTS idx_note_nlp_note_id_1 ON omop_cdm.note_nlp (note_id ASC);
CREATE INDEX IF NOT EXISTS idx_note_nlp_concept_id_1 ON omop_cdm.note_nlp (note_nlp_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_specimen_person_id_1 ON omop_cdm.specimen (person_id ASC);
CREATE INDEX IF NOT EXISTS idx_specimen_concept_id_1 ON omop_cdm.specimen (specimen_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_fact_relationship_id1 ON omop_cdm.fact_relationship (domain_concept_id_1 ASC);
CREATE INDEX IF NOT EXISTS idx_fact_relationship_id2 ON omop_cdm.fact_relationship (domain_concept_id_2 ASC);
CREATE INDEX IF NOT EXISTS idx_fact_relationship_id3 ON omop_cdm.fact_relationship (relationship_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_location_id_1 ON omop_cdm.location (location_id ASC);
CREATE INDEX IF NOT EXISTS idx_care_site_id_1 ON omop_cdm.care_site (care_site_id ASC);
CREATE INDEX IF NOT EXISTS idx_provider_id_1 ON omop_cdm.provider (provider_id ASC);
CREATE INDEX IF NOT EXISTS idx_period_person_id_1 ON omop_cdm.payer_plan_period (person_id ASC);
CREATE INDEX IF NOT EXISTS idx_cost_event_id ON omop_cdm.cost (cost_event_id ASC);
CREATE INDEX IF NOT EXISTS idx_drug_era_person_id_1 ON omop_cdm.drug_era (person_id ASC);
CREATE INDEX IF NOT EXISTS idx_drug_era_concept_id_1 ON omop_cdm.drug_era (drug_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_dose_era_person_id_1 ON omop_cdm.dose_era (person_id ASC);
CREATE INDEX IF NOT EXISTS idx_dose_era_concept_id_1 ON omop_cdm.dose_era (drug_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_condition_era_person_id_1 ON omop_cdm.condition_era (person_id ASC);
CREATE INDEX IF NOT EXISTS idx_condition_era_concept_id_1 ON omop_cdm.condition_era (condition_concept_id ASC);
CREATE INDEX IF NOT EXISTS idx_metadata_concept_id_1 ON omop_cdm.metadata (metadata_concept_id ASC);

-- -----------------------------------------------------------------------------
-- Layer 2: Composite Analytics B-Trees — Strict DOC-01 (*_concept_id, *_date, person_id)
-- -----------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_measurement_concept_date_person
    ON omop_cdm.measurement (measurement_concept_id, measurement_date, person_id);
CREATE INDEX IF NOT EXISTS idx_condition_concept_date_person
    ON omop_cdm.condition_occurrence (condition_concept_id, condition_start_date, person_id);
CREATE INDEX IF NOT EXISTS idx_drug_concept_date_person
    ON omop_cdm.drug_exposure (drug_concept_id, drug_exposure_start_date, person_id);
CREATE INDEX IF NOT EXISTS idx_observation_concept_date_person
    ON omop_cdm.observation (observation_concept_id, observation_date, person_id);
CREATE INDEX IF NOT EXISTS idx_procedure_concept_date_person
    ON omop_cdm.procedure_occurrence (procedure_concept_id, procedure_date, person_id);
CREATE INDEX IF NOT EXISTS idx_visit_concept_date_person
    ON omop_cdm.visit_occurrence (visit_concept_id, visit_start_date, person_id);

-- Lightweight source-code B-trees on synthea_raw for baseline audit & M2 staging
CREATE INDEX IF NOT EXISTS idx_synthea_conditions_code ON synthea_raw.conditions ("CODE");
CREATE INDEX IF NOT EXISTS idx_synthea_medications_code ON synthea_raw.medications ("CODE");
CREATE INDEX IF NOT EXISTS idx_synthea_observations_code ON synthea_raw.observations ("CODE");
CREATE INDEX IF NOT EXISTS idx_synthea_procedures_code ON synthea_raw.procedures ("CODE");
CREATE INDEX IF NOT EXISTS idx_synthea_immunizations_code ON synthea_raw.immunizations ("CODE");
CREATE INDEX IF NOT EXISTS idx_synthea_allergies_code ON synthea_raw.allergies ("CODE");
CREATE INDEX IF NOT EXISTS idx_synthea_devices_code ON synthea_raw.devices ("CODE");
CREATE INDEX IF NOT EXISTS idx_synthea_careplans_code ON synthea_raw.careplans ("CODE");

-- -----------------------------------------------------------------------------
-- Layer 3: Partial Active-Concept & Hierarchy/Mapping B-Trees (`vocab`)
-- -----------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_concept_active_standard
    ON vocab.concept (domain_id, vocabulary_id, concept_code)
    WHERE standard_concept = 'S' AND invalid_reason IS NULL;

CREATE INDEX IF NOT EXISTS idx_concept_active_vocab_code
    ON vocab.concept (vocabulary_id, concept_code)
    WHERE invalid_reason IS NULL;

CREATE INDEX IF NOT EXISTS idx_concept_rel_active_maps_to
    ON vocab.concept_relationship (concept_id_1, concept_id_2)
    WHERE relationship_id = 'Maps to' AND invalid_reason IS NULL;

CREATE INDEX IF NOT EXISTS idx_concept_ancestor_anc_sep_desc
    ON vocab.concept_ancestor (ancestor_concept_id, min_levels_of_separation, descendant_concept_id);

CREATE INDEX IF NOT EXISTS idx_concept_ancestor_desc_anc
    ON vocab.concept_ancestor (descendant_concept_id, ancestor_concept_id);

-- -----------------------------------------------------------------------------
-- Layer 4: GIN pg_trgm Fuzzy Lexical Indexes (`vocab.gin_trgm_ops`)
-- -----------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_concept_name_trgm
    ON vocab.concept USING gin (concept_name vocab.gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_concept_synonym_name_trgm
    ON vocab.concept_synonym USING gin (concept_synonym_name vocab.gin_trgm_ops);

-- =============================================================================
-- ClinicalPrism PostgreSQL 4-Schema Isolation & Read-Only Role Specification
-- Milestone M0 Deliverable — SPECIFICATION ONLY (DO NOT EXECUTE IN M0)
--
-- Security Notes:
--   - Zero plaintext passwords or credentials are stored in this specification.
--     Assign role credentials strictly at provisioning time via secure secret
--     injection (e.g., macOS Keychain / runtime environment variables).
--   - Enforces Law 3: PostgreSQL 4-Schema Isolation across:
--       1. synthea_raw     (raw Synthea landing; NEVER exposed to engine roles)
--       2. vocab           (OMOP standardized vocabularies)
--       3. omop_cdm        (standardized OMOP CDM v5.4; hidden from clinicalprism_ro)
--       4. analytics_mart  (governed Dual-Key analytical marts)
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. Four-Schema Isolation & Public Lockdown
-- -----------------------------------------------------------------------------
CREATE SCHEMA IF NOT EXISTS synthea_raw;
CREATE SCHEMA IF NOT EXISTS vocab;
CREATE SCHEMA IF NOT EXISTS omop_cdm;
CREATE SCHEMA IF NOT EXISTS analytics_mart;

REVOKE ALL ON SCHEMA public FROM PUBLIC;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON SCHEMA synthea_raw FROM PUBLIC;
REVOKE ALL ON SCHEMA vocab FROM PUBLIC;
REVOKE ALL ON SCHEMA omop_cdm FROM PUBLIC;
REVOKE ALL ON SCHEMA analytics_mart FROM PUBLIC;

-- -----------------------------------------------------------------------------
-- 2. Primary Engine Read-Only Role: clinicalprism_ro
--    Permitted ONLY on analytics_mart and vocab.
-- -----------------------------------------------------------------------------
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'clinicalprism_ro') THEN
        CREATE ROLE clinicalprism_ro;
    END IF;
END
$$;

-- Hardened role attributes, session & resource safety guardrails (idempotent on existing roles)
ALTER ROLE clinicalprism_ro
    LOGIN
    NOSUPERUSER
    NOCREATEDB
    NOCREATEROLE
    NOINHERIT
    NOREPLICATION;
ALTER ROLE clinicalprism_ro SET default_transaction_read_only = on;
ALTER ROLE clinicalprism_ro SET statement_timeout = '15s';
ALTER ROLE clinicalprism_ro SET lock_timeout = '5s';
ALTER ROLE clinicalprism_ro SET work_mem = '32MB';
ALTER ROLE clinicalprism_ro SET search_path = analytics_mart, vocab;

-- Explicit denials on isolated/untrusted schemas
REVOKE ALL ON SCHEMA public FROM clinicalprism_ro;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM clinicalprism_ro;
REVOKE ALL ON SCHEMA synthea_raw FROM clinicalprism_ro;
REVOKE ALL ON ALL TABLES IN SCHEMA synthea_raw FROM clinicalprism_ro;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA synthea_raw FROM clinicalprism_ro;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA synthea_raw FROM clinicalprism_ro;
REVOKE ALL ON SCHEMA omop_cdm FROM clinicalprism_ro;
REVOKE ALL ON ALL TABLES IN SCHEMA omop_cdm FROM clinicalprism_ro;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA omop_cdm FROM clinicalprism_ro;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA omop_cdm FROM clinicalprism_ro;

-- Strictly scoped read-only grants on analytics_mart and vocab
GRANT USAGE ON SCHEMA analytics_mart, vocab TO clinicalprism_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA analytics_mart TO clinicalprism_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA vocab TO clinicalprism_ro;

ALTER DEFAULT PRIVILEGES IN SCHEMA analytics_mart
    GRANT SELECT ON TABLES TO clinicalprism_ro;
ALTER DEFAULT PRIVILEGES IN SCHEMA vocab
    GRANT SELECT ON TABLES TO clinicalprism_ro;

-- -----------------------------------------------------------------------------
-- 3. M6 Ablation #1 Arm A Role: clinicalprism_ablation1_ro
--    Strictly for M6 Ablation #1 Arm A (adds SELECT on omop_cdm while keeping
--    synthea_raw and public completely locked out and identical safety caps).
-- -----------------------------------------------------------------------------
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'clinicalprism_ablation1_ro') THEN
        CREATE ROLE clinicalprism_ablation1_ro;
    END IF;
END
$$;

-- Identical hardened role attributes, session & resource safety guardrails (idempotent on existing roles)
ALTER ROLE clinicalprism_ablation1_ro
    LOGIN
    NOSUPERUSER
    NOCREATEDB
    NOCREATEROLE
    NOINHERIT
    NOREPLICATION;
ALTER ROLE clinicalprism_ablation1_ro SET default_transaction_read_only = on;
ALTER ROLE clinicalprism_ablation1_ro SET statement_timeout = '15s';
ALTER ROLE clinicalprism_ablation1_ro SET lock_timeout = '5s';
ALTER ROLE clinicalprism_ablation1_ro SET work_mem = '32MB';
ALTER ROLE clinicalprism_ablation1_ro SET search_path = analytics_mart, omop_cdm, vocab;

-- Explicit denials on synthea_raw and public
REVOKE ALL ON SCHEMA public FROM clinicalprism_ablation1_ro;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM clinicalprism_ablation1_ro;
REVOKE ALL ON SCHEMA synthea_raw FROM clinicalprism_ablation1_ro;
REVOKE ALL ON ALL TABLES IN SCHEMA synthea_raw FROM clinicalprism_ablation1_ro;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA synthea_raw FROM clinicalprism_ablation1_ro;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA synthea_raw FROM clinicalprism_ablation1_ro;

-- Scoped read-only grants for M6 Ablation #1 Arm A (analytics_mart + omop_cdm + vocab)
GRANT USAGE ON SCHEMA analytics_mart, omop_cdm, vocab TO clinicalprism_ablation1_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA analytics_mart TO clinicalprism_ablation1_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA omop_cdm TO clinicalprism_ablation1_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA vocab TO clinicalprism_ablation1_ro;

ALTER DEFAULT PRIVILEGES IN SCHEMA analytics_mart
    GRANT SELECT ON TABLES TO clinicalprism_ablation1_ro;
ALTER DEFAULT PRIVILEGES IN SCHEMA omop_cdm
    GRANT SELECT ON TABLES TO clinicalprism_ablation1_ro;
ALTER DEFAULT PRIVILEGES IN SCHEMA vocab
    GRANT SELECT ON TABLES TO clinicalprism_ablation1_ro;

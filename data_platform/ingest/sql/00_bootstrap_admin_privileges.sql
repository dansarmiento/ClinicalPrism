-- =============================================================================
-- ClinicalPrism Milestone M1: Companion Admin Privilege & Extension Bootstrap
-- Executed ONCE as PostgreSQL superuser inside database `clinicalprism`
-- immediately AFTER `manifests/postgres_readonly_role.sql` is applied verbatim.
-- =============================================================================

-- Install relocatable extensions into `vocab` (NOT `public`, which is locked down)
-- so `clinicalprism_ro` and `clinicalprism_ablation1_ro` can resolve pg_trgm and
-- pgvector operators via search_path without ever granting privileges on `public`.
CREATE EXTENSION IF NOT EXISTS pg_trgm WITH SCHEMA vocab;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA vocab;

-- Transfer schema ownership to dedicated non-superuser table owner `clinicalprism_admin`
-- shared across M1 ingestion and M2 dbt transformations.
ALTER SCHEMA synthea_raw OWNER TO clinicalprism_admin;
ALTER SCHEMA vocab OWNER TO clinicalprism_admin;
ALTER SCHEMA omop_cdm OWNER TO clinicalprism_admin;
ALTER SCHEMA analytics_mart OWNER TO clinicalprism_admin;

GRANT ALL ON SCHEMA synthea_raw, vocab, omop_cdm, analytics_mart TO clinicalprism_admin;

-- Revoke temporary table creation on the database so read-only roles cannot
-- allocate temp tables even inside a user-initiated READ WRITE transaction.
REVOKE TEMP ON DATABASE clinicalprism FROM PUBLIC;
REVOKE TEMP ON DATABASE clinicalprism FROM clinicalprism_ro, clinicalprism_ablation1_ro;

-- Bind default table privileges for future objects created by `clinicalprism_admin`
-- enforcing Law 3 (4-schema isolation & read-only perimeter).
ALTER DEFAULT PRIVILEGES FOR ROLE clinicalprism_admin IN SCHEMA analytics_mart
    GRANT SELECT ON TABLES TO clinicalprism_ro;
ALTER DEFAULT PRIVILEGES FOR ROLE clinicalprism_admin IN SCHEMA vocab
    GRANT SELECT ON TABLES TO clinicalprism_ro;

ALTER DEFAULT PRIVILEGES FOR ROLE clinicalprism_admin IN SCHEMA analytics_mart
    GRANT SELECT ON TABLES TO clinicalprism_ablation1_ro;
ALTER DEFAULT PRIVILEGES FOR ROLE clinicalprism_admin IN SCHEMA omop_cdm
    GRANT SELECT ON TABLES TO clinicalprism_ablation1_ro;
ALTER DEFAULT PRIVILEGES FOR ROLE clinicalprism_admin IN SCHEMA vocab
    GRANT SELECT ON TABLES TO clinicalprism_ablation1_ro;

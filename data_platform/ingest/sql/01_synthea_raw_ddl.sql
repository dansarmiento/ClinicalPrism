-- =============================================================================
-- ClinicalPrism Milestone M1: Synthea v3.3.0 Raw Landing DDL (`synthea_raw`)
-- 18 flat CSV tables for lossless native PostgreSQL COPY ingestion.
-- Executed as `clinicalprism_admin`.
-- =============================================================================

CREATE TABLE IF NOT EXISTS synthea_raw.patients (
    "Id" text NOT NULL,
    "BIRTHDATE" date NULL,
    "DEATHDATE" date NULL,
    "SSN" text NULL,
    "DRIVERS" text NULL,
    "PASSPORT" text NULL,
    "PREFIX" text NULL,
    "FIRST" text NULL,
    "MIDDLE" text NULL,
    "LAST" text NULL,
    "SUFFIX" text NULL,
    "MAIDEN" text NULL,
    "MARITAL" text NULL,
    "RACE" text NULL,
    "ETHNICITY" text NULL,
    "GENDER" text NULL,
    "BIRTHPLACE" text NULL,
    "ADDRESS" text NULL,
    "CITY" text NULL,
    "STATE" text NULL,
    "COUNTY" text NULL,
    "FIPS" text NULL,
    "ZIP" text NULL,
    "LAT" numeric NULL,
    "LON" numeric NULL,
    "HEALTHCARE_EXPENSES" numeric NULL,
    "HEALTHCARE_COVERAGE" numeric NULL,
    "INCOME" numeric NULL
);

CREATE TABLE IF NOT EXISTS synthea_raw.organizations (
    "Id" text NOT NULL,
    "NAME" text NULL,
    "ADDRESS" text NULL,
    "CITY" text NULL,
    "STATE" text NULL,
    "ZIP" text NULL,
    "LAT" numeric NULL,
    "LON" numeric NULL,
    "PHONE" text NULL,
    "REVENUE" numeric NULL,
    "UTILIZATION" integer NULL
);

CREATE TABLE IF NOT EXISTS synthea_raw.providers (
    "Id" text NOT NULL,
    "ORGANIZATION" text NULL,
    "NAME" text NULL,
    "GENDER" text NULL,
    "SPECIALITY" text NULL,
    "ADDRESS" text NULL,
    "CITY" text NULL,
    "STATE" text NULL,
    "ZIP" text NULL,
    "LAT" numeric NULL,
    "LON" numeric NULL,
    "ENCOUNTERS" integer NULL,
    "PROCEDURES" integer NULL
);

CREATE TABLE IF NOT EXISTS synthea_raw.payers (
    "Id" text NOT NULL,
    "NAME" text NULL,
    "OWNERSHIP" text NULL,
    "ADDRESS" text NULL,
    "CITY" text NULL,
    "STATE_HEADQUARTERED" text NULL,
    "ZIP" text NULL,
    "PHONE" text NULL,
    "AMOUNT_COVERED" numeric NULL,
    "AMOUNT_UNCOVERED" numeric NULL,
    "REVENUE" numeric NULL,
    "COVERED_ENCOUNTERS" integer NULL,
    "UNCOVERED_ENCOUNTERS" integer NULL,
    "COVERED_MEDICATIONS" integer NULL,
    "UNCOVERED_MEDICATIONS" integer NULL,
    "COVERED_PROCEDURES" integer NULL,
    "UNCOVERED_PROCEDURES" integer NULL,
    "COVERED_IMMUNIZATIONS" integer NULL,
    "UNCOVERED_IMMUNIZATIONS" integer NULL,
    "UNIQUE_CUSTOMERS" integer NULL,
    "QOLS_AVG" numeric NULL,
    "MEMBER_MONTHS" integer NULL
);

CREATE TABLE IF NOT EXISTS synthea_raw.payer_transitions (
    "PATIENT" text NULL,
    "MEMBERID" text NULL,
    "START_DATE" timestamptz NULL,
    "END_DATE" timestamptz NULL,
    "PAYER" text NULL,
    "SECONDARY_PAYER" text NULL,
    "PLAN_OWNERSHIP" text NULL,
    "OWNER_NAME" text NULL
);

CREATE TABLE IF NOT EXISTS synthea_raw.encounters (
    "Id" text NOT NULL,
    "START" timestamptz NULL,
    "STOP" timestamptz NULL,
    "PATIENT" text NULL,
    "ORGANIZATION" text NULL,
    "PROVIDER" text NULL,
    "PAYER" text NULL,
    "ENCOUNTERCLASS" text NULL,
    "CODE" text NULL,
    "DESCRIPTION" text NULL,
    "BASE_ENCOUNTER_COST" numeric NULL,
    "TOTAL_CLAIM_COST" numeric NULL,
    "PAYER_COVERAGE" numeric NULL,
    "REASONCODE" text NULL,
    "REASONDESCRIPTION" text NULL
);

CREATE TABLE IF NOT EXISTS synthea_raw.conditions (
    "START" date NULL,
    "STOP" date NULL,
    "PATIENT" text NULL,
    "ENCOUNTER" text NULL,
    "SYSTEM" text NULL,
    "CODE" text NULL,
    "DESCRIPTION" text NULL
);

CREATE TABLE IF NOT EXISTS synthea_raw.medications (
    "START" timestamptz NULL,
    "STOP" timestamptz NULL,
    "PATIENT" text NULL,
    "PAYER" text NULL,
    "ENCOUNTER" text NULL,
    "CODE" text NULL,
    "DESCRIPTION" text NULL,
    "BASE_COST" numeric NULL,
    "PAYER_COVERAGE" numeric NULL,
    "DISPENSES" integer NULL,
    "TOTALCOST" numeric NULL,
    "REASONCODE" text NULL,
    "REASONDESCRIPTION" text NULL
);

CREATE TABLE IF NOT EXISTS synthea_raw.observations (
    "DATE" timestamptz NULL,
    "PATIENT" text NULL,
    "ENCOUNTER" text NULL,
    "CATEGORY" text NULL,
    "CODE" text NULL,
    "DESCRIPTION" text NULL,
    "VALUE" text NULL,
    "UNITS" text NULL,
    "TYPE" text NULL
);

CREATE TABLE IF NOT EXISTS synthea_raw.procedures (
    "START" timestamptz NULL,
    "STOP" timestamptz NULL,
    "PATIENT" text NULL,
    "ENCOUNTER" text NULL,
    "SYSTEM" text NULL,
    "CODE" text NULL,
    "DESCRIPTION" text NULL,
    "BASE_COST" numeric NULL,
    "REASONCODE" text NULL,
    "REASONDESCRIPTION" text NULL
);

CREATE TABLE IF NOT EXISTS synthea_raw.immunizations (
    "DATE" timestamptz NULL,
    "PATIENT" text NULL,
    "ENCOUNTER" text NULL,
    "CODE" text NULL,
    "DESCRIPTION" text NULL,
    "BASE_COST" numeric NULL
);

CREATE TABLE IF NOT EXISTS synthea_raw.allergies (
    "START" date NULL,
    "STOP" date NULL,
    "PATIENT" text NULL,
    "ENCOUNTER" text NULL,
    "CODE" text NULL,
    "SYSTEM" text NULL,
    "DESCRIPTION" text NULL,
    "TYPE" text NULL,
    "CATEGORY" text NULL,
    "REACTION1" text NULL,
    "DESCRIPTION1" text NULL,
    "SEVERITY1" text NULL,
    "REACTION2" text NULL,
    "DESCRIPTION2" text NULL,
    "SEVERITY2" text NULL
);

CREATE TABLE IF NOT EXISTS synthea_raw.devices (
    "START" timestamptz NULL,
    "STOP" timestamptz NULL,
    "PATIENT" text NULL,
    "ENCOUNTER" text NULL,
    "CODE" text NULL,
    "DESCRIPTION" text NULL,
    "UDI" text NULL
);

CREATE TABLE IF NOT EXISTS synthea_raw.careplans (
    "Id" text NOT NULL,
    "START" date NULL,
    "STOP" date NULL,
    "PATIENT" text NULL,
    "ENCOUNTER" text NULL,
    "CODE" text NULL,
    "DESCRIPTION" text NULL,
    "REASONCODE" text NULL,
    "REASONDESCRIPTION" text NULL
);

CREATE TABLE IF NOT EXISTS synthea_raw.imaging_studies (
    "Id" text NOT NULL,
    "DATE" timestamptz NULL,
    "PATIENT" text NULL,
    "ENCOUNTER" text NULL,
    "SERIES_UID" text NULL,
    "BODYSITE_CODE" text NULL,
    "BODYSITE_DESCRIPTION" text NULL,
    "MODALITY_CODE" text NULL,
    "MODALITY_DESCRIPTION" text NULL,
    "INSTANCE_UID" text NULL,
    "SOP_CODE" text NULL,
    "SOP_DESCRIPTION" text NULL,
    "PROCEDURE_CODE" text NULL
);

CREATE TABLE IF NOT EXISTS synthea_raw.supplies (
    "DATE" date NULL,
    "PATIENT" text NULL,
    "ENCOUNTER" text NULL,
    "CODE" text NULL,
    "DESCRIPTION" text NULL,
    "QUANTITY" integer NULL
);

CREATE TABLE IF NOT EXISTS synthea_raw.claims (
    "Id" text NOT NULL,
    "PATIENTID" text NULL,
    "PROVIDERID" text NULL,
    "PRIMARYPATIENTINSURANCEID" text NULL,
    "SECONDARYPATIENTINSURANCEID" text NULL,
    "DEPARTMENTID" text NULL,
    "PATIENTDEPARTMENTID" text NULL,
    "DIAGNOSIS1" text NULL,
    "DIAGNOSIS2" text NULL,
    "DIAGNOSIS3" text NULL,
    "DIAGNOSIS4" text NULL,
    "DIAGNOSIS5" text NULL,
    "DIAGNOSIS6" text NULL,
    "DIAGNOSIS7" text NULL,
    "DIAGNOSIS8" text NULL,
    "REFERRINGPROVIDERID" text NULL,
    "APPOINTMENTID" text NULL,
    "CURRENTILLNESSDATE" timestamptz NULL,
    "SERVICEDATE" timestamptz NULL,
    "SUPERVISINGPROVIDERID" text NULL,
    "STATUS1" text NULL,
    "STATUS2" text NULL,
    "STATUSP" text NULL,
    "OUTSTANDING1" numeric NULL,
    "OUTSTANDING2" numeric NULL,
    "OUTSTANDINGP" numeric NULL,
    "LASTBILLEDDATE1" timestamptz NULL,
    "LASTBILLEDDATE2" timestamptz NULL,
    "LASTBILLEDDATEP" timestamptz NULL,
    "HEALTHCARECLAIMTYPEID1" text NULL,
    "HEALTHCARECLAIMTYPEID2" text NULL
);

CREATE TABLE IF NOT EXISTS synthea_raw.claims_transactions (
    "ID" text NOT NULL,
    "CLAIMID" text NULL,
    "CHARGEID" text NULL,
    "PATIENTID" text NULL,
    "TYPE" text NULL,
    "AMOUNT" numeric NULL,
    "METHOD" text NULL,
    "FROMDATE" timestamptz NULL,
    "TODATE" timestamptz NULL,
    "PLACEOFSERVICE" text NULL,
    "PROCEDURECODE" text NULL,
    "MODIFIER1" text NULL,
    "MODIFIER2" text NULL,
    "DIAGNOSISREF1" text NULL,
    "DIAGNOSISREF2" text NULL,
    "DIAGNOSISREF3" text NULL,
    "DIAGNOSISREF4" text NULL,
    "UNITS" integer NULL,
    "DEPARTMENTID" text NULL,
    "NOTES" text NULL,
    "UNITAMOUNT" numeric NULL,
    "TRANSFEROUTID" text NULL,
    "TRANSFERTYPE" text NULL,
    "PAYMENTS" numeric NULL,
    "ADJUSTMENTS" numeric NULL,
    "TRANSFERS" numeric NULL,
    "OUTSTANDING" numeric NULL,
    "APPOINTMENTID" text NULL,
    "LINENOTE" text NULL,
    "PATIENTINSURANCEID" text NULL,
    "FEESCHEDULEID" text NULL,
    "PROVIDERID" text NULL,
    "SUPERVISINGPROVIDERID" text NULL
);

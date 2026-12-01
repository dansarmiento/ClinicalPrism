"""C6 SQLSafetyExecutionReceipt contract capturing Layer 1-3 safety and execution."""

import re

from pydantic import Field, StrictBool, StrictInt, model_validator

from engine.contracts.base import SHA256_HEX_PATTERN, StrictContractModel, StrictFiniteFloat
from engine.contracts.enums import (
    CohortSanityStatus,
    DatabaseSchema,
    PostgresReadOnlyRole,
    SQLFailureBucket,
)

_SYNTHEA_RAW_PREFIX_RE = re.compile(r'(?:\b|"|\')synthea_raw(?:"|\')?\s*\.', re.IGNORECASE)
_OMOP_CDM_PREFIX_RE = re.compile(r'(?:\b|"|\')omop_cdm(?:"|\')?\s*\.', re.IGNORECASE)


class ExplainPlanSummary(StrictContractModel):
    """Layer 3 PostgreSQL EXPLAIN (FORMAT JSON) cost and warning summary."""

    top_total_cost: StrictFiniteFloat = Field(ge=0.0)
    estimated_rows: StrictInt = Field(ge=0)
    plan_warnings: tuple[str, ...] = ()


class SQLSafetyExecutionReceipt(StrictContractModel):
    """Immutable receipt of SQL AST validation, EXPLAIN cost check, and DB execution."""

    receipt_id: str = Field(min_length=1)
    attempt_number: StrictInt = Field(ge=1, le=3)
    sql_text: str = Field(min_length=1)
    query_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    executed_role: PostgresReadOnlyRole
    referenced_schemas: tuple[DatabaseSchema, ...] = ()
    referenced_tables: tuple[str, ...] = ()
    ast_passed: StrictBool
    ast_violations: tuple[str, ...] = ()
    explain_plan: ExplainPlanSummary | None = None
    cohort_sanity_status: CohortSanityStatus
    failure_bucket: SQLFailureBucket | None = None
    execution_succeeded: StrictBool
    enforced_row_limit: StrictInt = Field(gt=0)
    row_count: StrictInt = Field(ge=0)
    elapsed_ms: StrictFiniteFloat = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_safety_and_outcome(self) -> "SQLSafetyExecutionReceipt":
        if DatabaseSchema.SYNTHEA_RAW in self.referenced_schemas:
            raise ValueError("synthea_raw is strictly forbidden in referenced_schemas.")
        if _SYNTHEA_RAW_PREFIX_RE.search(self.sql_text):
            raise ValueError("synthea_raw schema reference is strictly forbidden in sql_text.")
        if (
            self.executed_role == PostgresReadOnlyRole.CLINICALPRISM_RO
            and DatabaseSchema.OMOP_CDM in self.referenced_schemas
        ):
            raise ValueError(
                "omop_cdm access is forbidden under clinicalprism_ro "
                "(permitted only under clinicalprism_ablation1_ro)."
            )
        if (
            self.executed_role == PostgresReadOnlyRole.CLINICALPRISM_RO
            and _OMOP_CDM_PREFIX_RE.search(self.sql_text)
        ):
            raise ValueError(
                "omop_cdm schema reference in sql_text is forbidden under clinicalprism_ro."
            )
        if not self.ast_passed:
            if not self.ast_violations:
                raise ValueError("ast_passed == False requires non-empty ast_violations.")
            if self.execution_succeeded:
                raise ValueError("execution_succeeded cannot be True when ast_passed == False.")
        elif self.ast_violations:
            raise ValueError("ast_violations must be empty when ast_passed == True.")

        if self.execution_succeeded and self.failure_bucket is not None:
            raise ValueError("failure_bucket must be None when execution_succeeded == True.")
        if not self.execution_succeeded and self.failure_bucket is None:
            raise ValueError("failure_bucket is required when execution_succeeded == False.")
        return self

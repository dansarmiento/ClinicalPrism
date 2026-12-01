"""Shared strict Pydantic v2 base contract model and common validation constants."""

from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

SHA256_HEX_PATTERN = r"^[0-9a-f]{64}$"
SEMVER_PATTERN = r"^\d+\.\d+\.\d+$"


def _ensure_strict_float(value: Any) -> Any:
    """Reject bool and string coercion on numeric float fields."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected int or float; bool and string coercion are forbidden.")
    return float(value)


StrictFiniteFloat = Annotated[float, BeforeValidator(_ensure_strict_float)]


class StrictContractModel(BaseModel):
    """Immutable, extra-forbidding base model for all C1-C10 contracts."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
        allow_inf_nan=False,
    )

    schema_version: str = Field(default="1.0.0", pattern=SEMVER_PATTERN)

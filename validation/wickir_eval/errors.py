"""Stable error types and reason codes for the independent WickIR evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["StructureDivergence", "WickIRError"]


class WickIRError(ValueError):
    """Structured refusal raised by the independent WickIR evaluator.

    Attributes:
        code: Stable machine-readable reason identifier.
        message: Human-readable explanation.
        details: Optional metadata such as conflicting labels or points.
    """

    def __init__(self, code: str, message: str, **details: Any) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = str(code)
        self.message = str(message)
        self.details = dict(details)


@dataclass(frozen=True)
class StructureDivergence:
    """First-class record of a mismatch between derived and exported topology."""

    field: str
    derived: Any
    exported: Any
    diagram_id: str | None = None

    def describe(self) -> str:
        prefix = f"diagram {self.diagram_id}: " if self.diagram_id else ""
        return (
            f"{prefix}spatial_structure.{self.field} mismatch "
            f"(derived={self.derived!r}, exported={self.exported!r})"
        )

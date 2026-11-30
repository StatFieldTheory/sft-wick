"""Versioned WickIR transport for public Wick diagram terms."""

from __future__ import annotations

from typing import Any

from ._core import ir as _wire
from ._core.ir import SCHEMA as SCHEMA, ir_digest
from ._ir_identity import diagram_ids
from ._ir_sympy import from_sympy, to_sympy
from .perturbation import DiagramTerm

__all__ = ["diagram_ids", "from_ir", "from_sympy", "ir_digest", "to_ir", "to_sympy"]


def to_ir(
    term: DiagramTerm, *, target: str = "moment", iso_R: bool | None = None,
    iso_C: bool | None = None, t_min: float = 0.0, integrate_over=None,
    positions=None, external_times=None, t_final: float | None = None,
    n_components: int | None = None,
) -> dict[str, Any]:
    """Encode a public Wick diagram with its optional evaluation context."""
    if type(term) is not DiagramTerm:
        raise TypeError("to_ir expects a DiagramTerm")
    return _wire.to_ir(
        term, target=target, iso_C=iso_C, iso_R=iso_R, t_min=t_min,
        integrate_over=integrate_over, positions=positions, external_times=external_times,
        t_final=t_final, n_components=n_components,
    )


def from_ir(record: dict[str, Any]) -> DiagramTerm:
    """Recreate a public, numerically evaluable term from a WickIR record."""
    return _wire.from_ir(record, term_type=DiagramTerm)


# The public adapter and the independently usable wire protocol share one specification.
to_ir.__doc__ = _wire.to_ir.__doc__
from_ir.__doc__ = _wire.from_ir.__doc__

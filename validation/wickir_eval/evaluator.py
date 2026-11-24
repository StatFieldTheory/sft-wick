"""Public entry points for the structurally independent WickIR v1 evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from .errors import StructureDivergence, WickIRError
from .arithmetic import real_sum
from .quadrature import integrate_orders, resolve_call_context
from .schema import ParsedRecord, _structural_digest, load_record, record_digest
from .structure import DerivedStructure, _derive_structure, compare_structure

__all__ = [
    "EvalResult",
    "check_structure",
    "evaluate_diagram",
    "evaluate_expansion",
]


@dataclass(frozen=True)
class EvalResult:
    """Result of independently evaluating one WickIR v1 diagram."""

    value: float
    raw_value: complex
    n_gauss: int
    n_cells: int
    structure: DerivedStructure
    structural_digest: str
    record_digest: str
    refined_value: float | None = None
    n_gauss_refined: int | None = None
    refinement_diff: float | None = None
    divergences: tuple[StructureDivergence, ...] = ()


def check_structure(
    source: ParsedRecord | dict[str, Any] | str | bytes | Path,
    *,
    derived: DerivedStructure | None = None,
    diagram_id: str | None = None,
) -> list[StructureDivergence]:
    """Derive topology from ``diagram`` and cross-check against ``spatial_structure``."""
    parsed = load_record(source)
    struct = _derive_structure(parsed)
    if derived is not None and derived != struct:
        return [StructureDivergence("derived_structure", struct, derived, diagram_id)]
    return compare_structure(struct, parsed.spatial_structure, diagram_id=diagram_id)


def evaluate_diagram(
    source: ParsedRecord | dict[str, Any] | str | bytes | Path,
    *,
    r_fn: Callable[..., Any],
    c_fn: Callable[..., Any],
    couplings: Mapping[str, Any],
    n_components: int | None = None,
    positions: Mapping[str, Any] | None = None,
    t_final: float | None = None,
    external_times: Mapping[str, float] | None = None,
    integrate_over: Any = ...,
    fixed_indices: Mapping[str, int] | None = None,
    iso_R: bool | None = None,
    iso_C: bool | None = None,
    diag_C: bool | None = None,
    c_is_diagonal: bool | None = None,
    n_gauss: int = 16,
    n_gauss_refined: int | None = None,
    kink_times: Iterable[float] = (),
    check_exported_structure: bool = True,
    diagram_id: str | None = None,
) -> EvalResult:
    """Independently validate, structurally check, and integrate a WickIR v1 record.

    When ``check_exported_structure`` is ``True`` (default) and the record
    carries ``spatial_structure``, structural comparison runs **before** any
    numerical evaluation and raises :class:`WickIRError` with code
    ``structure_divergence`` on the first mismatch.

    The integrations enforce strict causal order. The R callback supplies its
    amplitude on that domain, including when nearby interior nodes round to the
    same absolute floating-point time. Kernel callbacks receive arrays of times
    with one entry per sample. Return
    scalar R samples with shape ``(n,)``, diagonal component samples with
    ``(n, N)``, and full matrices with ``(n, N, N)``. Broadcast a constant
    matrix to ``(n, N, N)`` explicitly so that its first component axis is
    never interpreted as a sample axis. Vectorized callbacks must return the
    same value for a point regardless of the other points in its batch.
    """
    prepared = _prepare(source, check_exported_structure, diagram_id)
    return _integrate(
        prepared, r_fn=r_fn, c_fn=c_fn, couplings=couplings,
        n_components=n_components, positions=positions, t_final=t_final,
        external_times=external_times, integrate_over=integrate_over,
        fixed_indices=fixed_indices, iso_R=iso_R, iso_C=iso_C, diag_C=diag_C,
        c_is_diagonal=c_is_diagonal, n_gauss=n_gauss,
        n_gauss_refined=n_gauss_refined, kink_times=kink_times,
    )


def _prepare(source, check_exported_structure, diagram_id):
    parsed = load_record(source)
    derived = _derive_structure(parsed)
    s_digest = _structural_digest(parsed)
    r_digest = record_digest(parsed.raw)

    if check_exported_structure and parsed.spatial_structure is not None:
        divergences = compare_structure(
            derived,
            parsed.spatial_structure,
            diagram_id=diagram_id or s_digest,
        )
        if divergences:
            first = divergences[0]
            raise WickIRError(
                "structure_divergence",
                first.describe(),
                diagram_id=first.diagram_id,
                field=first.field,
                derived=first.derived,
                exported=first.exported,
            )

    return parsed, derived, s_digest, r_digest


def _integrate(prepared, *, r_fn, c_fn, couplings, n_gauss=16,
               n_gauss_refined=None, kink_times=(), **context_options):
    parsed, derived, s_digest, r_digest = prepared
    ctx = resolve_call_context(parsed, derived, **context_options)
    orders = (n_gauss,) if n_gauss_refined is None else (n_gauss, n_gauss_refined)
    estimates = integrate_orders(parsed, derived, ctx, r_fn=r_fn, c_fn=c_fn, couplings=couplings,
                                 orders=orders, kink_times=kink_times)
    val, raw_val, n_cells = estimates[0]
    refined_val = estimates[1][0] if n_gauss_refined is not None else None
    refinement_diff = abs(refined_val - val) if refined_val is not None else None

    return EvalResult(
        value=val,
        raw_value=raw_val,
        n_gauss=n_gauss,
        n_cells=n_cells,
        structure=derived,
        structural_digest=s_digest,
        record_digest=r_digest,
        refined_value=refined_val,
        n_gauss_refined=n_gauss_refined,
        refinement_diff=refinement_diff,
    )


def evaluate_expansion(
    records: Iterable[ParsedRecord | dict[str, Any] | str | bytes | Path],
    **kwargs: Any,
) -> tuple[float, list[EvalResult]]:
    """Evaluate a sequence of WickIR v1 records and return ``(total, per_diagram)``."""
    check = kwargs.pop("check_exported_structure", True)
    diagram_id = kwargs.pop("diagram_id", None)
    prepared = [_prepare(rec, check, diagram_id or f"diagram[{idx}]")
                for idx, rec in enumerate(records)]
    # Generator-valued settings describe the entire expansion.
    if "kink_times" in kwargs:
        kwargs["kink_times"] = tuple(kwargs["kink_times"])
    over = kwargs.get("integrate_over")
    if over is not None and over is not ... and not isinstance(over, str):
        try:
            kwargs["integrate_over"] = tuple(over)
        except TypeError as exc:
            raise WickIRError("invalid_integrated_points", "expected an iterable of labels") from exc
    results = [_integrate(item, **kwargs) for item in prepared]
    total = real_sum([r.value for r in results])
    return total, results

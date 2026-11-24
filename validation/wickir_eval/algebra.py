"""Coupling expression evaluation, MSR factor conversion, and component enumeration.

Uses only the Python standard library and NumPy.  Component sums are evaluated
by direct enumeration over small dimensions without sharing contraction plans
or expression classes with ``sft_wick``.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from .errors import WickIRError
from .arithmetic import ComplexSamples, RationalArray
from .schema import DiagramRecord, PropagatorSpec

__all__ = [
    "BARE_TO_MSR_KINDS",
    "bare_to_msr",
    "i_power",
    "response_phase_factor",
    "observable_phase_factor",
    "literal_component",
    "resolve_component",
    "validate_component_literals",
    "coupling_has_callables",
    "evaluate_expression",
    "build_static_coupling_table",
]

BARE_TO_MSR_KINDS = frozenset(
    {
        "local_drift",
        "nonlocal_cumulant",
        "multiplicative_covariance",
        "stratonovich_drift",
        "kramers_moyal",
        "initial_mean_observable",
        "initial_mean_translated",
    }
)

_LITERAL_COMPONENT_BASE = 1


def i_power(k: int) -> complex:
    """Exact ``i^k`` for any integer ``k``."""
    return (1.0 + 0.0j, 1.0j, -1.0 + 0.0j, -1.0j)[k % 4]


def response_phase_factor(n_response: int) -> complex:
    """Exact numerical MSR response phase ``(-i)^n_response``."""
    return i_power(-n_response)


def observable_phase_factor(n_external_response: int) -> complex:
    """Exact real-axis rotation ``i^n_external_response`` for external psi legs."""
    return i_power(n_external_response)


def bare_to_msr(
    tensor: Any,
    kind: str,
    *,
    rank: int | None = None,
    n_psi: int | None = None,
    parent_kind: str | None = None,
) -> np.ndarray | Callable[..., Any]:
    """Convert a bare physical vertex tensor or callable to MSR-adjusted form.

    The vertex ``kind`` must be stated explicitly; it is never inferred from
    the coupling's symbol name. For a translated bare coupling, supply its
    original vertex's ``parent_kind`` and, for a cumulant, the original rank.
    A binding already in MSR convention goes directly to the evaluator.
    """
    if kind == "initial_mean_translated":
        if parent_kind not in BARE_TO_MSR_KINDS or parent_kind == kind:
            raise WickIRError("invalid_provider_value", "a translated bare coupling needs its parent_kind")
        if parent_kind == "nonlocal_cumulant" and rank is None:
            raise WickIRError("invalid_provider_value", "a translated cumulant needs the original rank")
        kind = parent_kind
    elif parent_kind is not None:
        raise WickIRError("invalid_provider_value", "parent_kind applies only to a translated coupling")
    if kind not in BARE_TO_MSR_KINDS:
        raise WickIRError(
            "invalid_provider_value",
            f"unknown bare_to_msr kind {kind!r}; expected one of "
            f"{sorted(BARE_TO_MSR_KINDS)}",
            kind=kind,
        )

    if kind in ("local_drift", "stratonovich_drift"):
        factor: complex | float = -1j
    elif kind == "multiplicative_covariance":
        factor = 0.5
    elif kind == "initial_mean_observable":
        factor = 1j
    elif kind == "nonlocal_cumulant":
        if rank is None:
            if callable(tensor):
                raise WickIRError(
                    "invalid_provider_value",
                    "nonlocal_cumulant callable requires explicit rank",
                )
            rank = np.asarray(tensor).ndim
        if type(rank) is not int or rank < 1:
            raise WickIRError(
                "invalid_provider_value",
                f"nonlocal_cumulant rank must be a positive integer, got {rank!r}",
            )
        m = rank
        factor = -i_power(m) / math.factorial(m)
    else:  # kramers_moyal
        if type(n_psi) is not int or n_psi < 1:
            raise WickIRError(
                "invalid_provider_value",
                f"kramers_moyal requires positive integer n_psi, got {n_psi!r}",
            )
        factor = -i_power(n_psi) / math.factorial(n_psi)

    if callable(tensor):
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            return factor * np.asarray(tensor(*args, **kwargs))

        if hasattr(tensor, "vectorized"):
            _wrapped.vectorized = tensor.vectorized
        return _wrapped

    arr = np.asarray(tensor)
    if not np.all(np.isfinite(arr)):
        raise WickIRError(
            "invalid_provider_value", f"bare tensor for {kind!r} contains non-finite values"
        )
    return factor * arr


def literal_component(label: str) -> int | None:
    """Zero-based component index for a 1-based numeric literal label."""
    try:
        return int(label) - _LITERAL_COMPONENT_BASE
    except ValueError:
        return None


def _checked_literal(label: str, n_components: int) -> int | None:
    literal = literal_component(label)
    if literal is not None and not 0 <= literal < n_components:
        raise WickIRError(
            "invalid_provider_value",
            f"component literal {label!r} lies outside 1..{n_components}",
            label=label,
        )
    return literal


def validate_component_literals(diag: DiagramRecord, n_components: int) -> None:
    """Check literals even on absorbed edges and on diagrams with empty time domains."""
    labels = {name for name, _ in diag.summation_indices}
    for prop in diag.propagators:
        labels.update(i for i in (prop.index_left, prop.index_right) if i is not None)
    pending = [diag.coupling_sum]
    while pending:
        node = pending.pop()
        if node["type"] == "symbol":
            labels.update(node["indices"])
        elif node["type"] == "kronecker_delta":
            labels.update((node["index1"], node["index2"]))
        elif node["type"] == "product":
            pending.extend(node["factors"])
        elif node["type"] == "sum":
            pending.extend(node["terms"])
    for label in sorted(labels):
        _checked_literal(label, n_components)


def resolve_component(
    label: str,
    bound_map: Mapping[str, int],
    fixed_map: Mapping[str, int],
    n_components: int,
) -> int:
    """Resolve a component index label with bound > fixed > literal precedence."""
    if label in bound_map:
        idx = bound_map[label]
    elif label in fixed_map:
        _checked_literal(label, n_components)
        idx = fixed_map[label]
    else:
        lit = literal_component(label)
        if lit is None:
            raise WickIRError(
                "invalid_provider_value",
                f"component index {label!r} is neither summed, pinned in fixed_indices, "
                "nor a 1-based numeric literal",
                label=label,
            )
        idx = lit
    if type(idx) is bool or not isinstance(idx, (int, np.integer)):
        raise WickIRError(
            "invalid_provider_value",
            f"component index {label!r} resolved to non-integer {idx!r}",
            label=label,
        )
    idx_int = int(idx)
    if not (0 <= idx_int < n_components):
        raise WickIRError(
            "invalid_provider_value",
            f"component index {label!r} -> {idx_int} out of range [0, {n_components})",
            label=label,
            index=idx_int,
            n_components=n_components,
        )
    return idx_int


def dynamic_coupling_points(
    coupling_sum: dict[str, Any], couplings: Mapping[str, Any]
) -> set[str] | None:
    """Return all time arguments read by callables, or None for a static expression."""
    points = set()
    dynamic = False
    pending = [coupling_sum]
    while pending:
        node = pending.pop()
        tag = node["type"]
        if tag == "symbol":
            name = node["name"]
            if name not in couplings:
                raise WickIRError(
                    "invalid_provider_value", f"missing coupling binding for symbol {name!r}",
                    coupling=name,
                )
            if callable(couplings[name]):
                dynamic = True
                points.update(node["spatial_args"])
        elif tag == "sum":
            pending.extend(node["terms"])
        elif tag == "product":
            pending.extend(node["factors"])
        elif tag not in ("rational", "imaginary_unit", "kronecker_delta"):
            raise WickIRError(
                "invalid_expression", f"expression node {tag!r} cannot be evaluated inside coupling_sum",
                node_type=tag,
            )
    return points if dynamic else None


def coupling_has_callables(
    coupling_sum: dict[str, Any], couplings: Mapping[str, Any]
) -> bool:
    """True when any symbol referenced by ``coupling_sum`` binds to a callable."""
    return dynamic_coupling_points(coupling_sum, couplings) is not None


def _lookup_static_symbol(
    name: str,
    indices: list[str],
    couplings: Mapping[str, Any],
    bound_map: Mapping[str, int],
    fixed_map: Mapping[str, int],
    n_components: int,
) -> complex | float:
    if name not in couplings:
        raise WickIRError(
            "invalid_provider_value",
            f"missing coupling binding for symbol {name!r}",
            coupling=name,
        )
    raw = couplings[name]
    arr = np.asarray(raw)
    if not indices:
        if arr.ndim == 0 or (n_components == 1 and arr.size == 1):
            val = arr.item()
        else:
            raise WickIRError(
                "invalid_provider_value",
                f"coupling {name!r} has shape {arr.shape}, expected scalar",
                coupling=name,
                shape=list(arr.shape),
            )
    else:
        if arr.ndim != len(indices):
            raise WickIRError(
                "invalid_provider_value",
                f"coupling {name!r} has ndim={arr.ndim}, expected {len(indices)}",
                coupling=name,
                shape=list(arr.shape),
            )
        expected_shape = (n_components,) * len(indices)
        if arr.shape != expected_shape:
            raise WickIRError(
                "invalid_provider_value",
                f"coupling {name!r} has shape {arr.shape}, expected {expected_shape}",
                coupling=name,
                shape=list(arr.shape),
            )
        resolved = tuple(
            resolve_component(lbl, bound_map, fixed_map, n_components)
            for lbl in indices
        )
        val = arr[resolved]
    if not np.isfinite(val):
        raise WickIRError(
            "invalid_provider_value",
            f"coupling {name!r} produced non-finite value {val!r}",
            coupling=name,
        )
    return complex(val) if np.iscomplexobj(val) else float(val)


def _lookup_dynamic_symbol(
    name: str,
    indices: list[str],
    spatial_args: list[str],
    couplings: Mapping[str, Any],
    bound_map: Mapping[str, int],
    fixed_map: Mapping[str, int],
    n_components: int,
    point_positions: Mapping[str, Any],
    point_times: Mapping[str, np.ndarray],
    n_points: int,
    sample_cache: dict | None,
) -> np.ndarray:
    if name not in couplings:
        raise WickIRError(
            "invalid_provider_value",
            f"missing coupling binding for symbol {name!r}",
            coupling=name,
        )
    binding = couplings[name]
    if not callable(binding):
        scalar = _lookup_static_symbol(
            name, indices, couplings, bound_map, fixed_map, n_components
        )
        return np.full(n_points, scalar)

    key = (name, tuple(spatial_args), len(indices))
    if sample_cache is None:
        sample_cache = {}
    if key not in sample_cache:
        sample_cache[key] = _sample_tensor(
            binding, name, spatial_args, len(indices), n_components, point_positions, point_times, n_points
        )
    batch = sample_cache[key]
    if not indices:
        return batch
    resolved = tuple(
        resolve_component(lbl, bound_map, fixed_map, n_components) for lbl in indices
    )
    return batch[(slice(None),) + resolved]


def _sample_tensor(binding, name, spatial_args, rank, n_components, point_positions, point_times, n_points):
    missing = sorted(set(spatial_args).difference(point_times))
    if missing:
        raise WickIRError(
            "invalid_provider_value",
            f"dynamic coupling {name!r} names unknown time coordinates {missing}",
            coupling=name, points=missing,
        )
    n_list = [point_positions.get(arg, 0.0) for arg in spatial_args]
    t_list = [np.asarray(point_times[arg], dtype=float) for arg in spatial_args]
    vectorized = getattr(binding, "vectorized", None)
    if vectorized is None:
        # Independent bindings take one coordinate and one time array per leg.
        raw = np.asarray(binding(n_list, t_list))
    else:
        # Production tensor bindings declare batched or per-sample evaluation.
        try:
            coords = np.asarray(n_list, dtype=float)
        except (TypeError, ValueError) as exc:
            raise WickIRError("invalid_provider_value", "tensor legs require matching spatial shapes") from exc
        times = np.asarray(t_list, dtype=float).reshape(len(spatial_args), n_points)
        if vectorized:
            positions = np.broadcast_to(coords[:, None], times.shape + coords.shape[1:]).copy()
            raw = np.asarray(binding(positions, times))
        else:
            raw = np.stack([np.array(binding(coords.copy(), row)) for row in times.T])

    expected_tail = (n_components,) * rank
    if not rank and n_components == 1 and raw.shape[:1] == (n_points,) and raw.size == n_points:
        # Scalar diagrams can drop every symbolic index of a rank-m tensor.
        batch = raw.reshape(n_points)
    elif raw.shape == (n_points,) + expected_tail:
        batch = raw
    elif raw.shape == expected_tail and n_points == 1:
        batch = raw[None, ...]
    else:
        raise WickIRError(
            "invalid_provider_value",
            f"dynamic coupling {name!r} returned shape {raw.shape}, "
            f"expected {(n_points,) + expected_tail}",
            coupling=name,
            shape=list(raw.shape),
        )
    if not np.all(np.isfinite(batch)):
        raise WickIRError(
            "invalid_provider_value",
            f"dynamic coupling {name!r} returned non-finite values",
            coupling=name,
        )
    return np.array(batch, copy=True)


def evaluate_expression(
    node: dict[str, Any],
    couplings: Mapping[str, Any],
    bound_map: Mapping[str, int],
    fixed_map: Mapping[str, int],
    n_components: int,
    *,
    point_positions: Mapping[str, Any] | None = None,
    point_times: Mapping[str, np.ndarray] | None = None,
    n_points: int | None = None,
    group_of: Mapping[str, frozenset[str]] | None = None,
    sample_cache: dict | None = None,
) -> Any:
    """Evaluate a WickIR v1 expression tree for one component assignment.

    When ``point_times`` and ``n_points`` are supplied, dynamic callable
    couplings are evaluated as 1-D arrays of length ``n_points``.
    """
    return _expression(node, couplings, bound_map, fixed_map, n_components, point_positions,
                       point_times, n_points, sample_cache if sample_cache is not None else {}).value()


def _expression(node, couplings, bound_map, fixed_map, n_components, point_positions=None,
                point_times=None, n_points=None, sample_cache=None):
    tag = node["type"]
    if tag == "rational":
        return ComplexSamples(RationalArray(node["numerator"], node["denominator"]), RationalArray(0))
    if tag == "imaginary_unit":
        return ComplexSamples(RationalArray(0), RationalArray(1))
    if tag == "kronecker_delta":
        a = resolve_component(node["index1"], bound_map, fixed_map, n_components)
        b = resolve_component(node["index2"], bound_map, fixed_map, n_components)
        return ComplexSamples(RationalArray(int(a == b)), RationalArray(0))
    if tag == "symbol":
        if point_times is not None and n_points is not None:
            value = _lookup_dynamic_symbol(
                node["name"], node["indices"], node["spatial_args"], couplings, bound_map,
                fixed_map, n_components, point_positions or {}, point_times, n_points, sample_cache,
            )
        else:
            value = _lookup_static_symbol(node["name"], node["indices"], couplings, bound_map,
                                         fixed_map, n_components)
        return ComplexSamples.samples(value)
    if tag in ("sum", "product"):
        addition = tag == "sum"
        result = ComplexSamples.samples(0 if addition else 1)
        for child in node["terms"] if addition else node["factors"]:
            term = _expression(child, couplings, bound_map, fixed_map, n_components, point_positions,
                               point_times, n_points, sample_cache)
            result = result + term if addition else result * term
        return result
    raise WickIRError("invalid_expression", f"cannot evaluate coupling node {tag!r}", node_type=tag)


def _active_propagator_index_names(
    kept_r: tuple[PropagatorSpec, ...], c_props: tuple[PropagatorSpec, ...]
) -> set[str]:
    names: set[str] = set()
    for p in (*kept_r, *c_props):
        if p.index_left is not None:
            names.add(p.index_left)
        if p.index_right is not None:
            names.add(p.index_right)
    return names


@dataclass(frozen=True)
class ComponentContraction:
    """Sum coupling-only indices first, leaving one coefficient per propagator assignment."""

    diagram: DiagramRecord
    couplings: Mapping[str, Any]
    fixed: Mapping[str, int]
    dimension: int
    outer: tuple[tuple[str, int], ...]
    inner: tuple[tuple[str, int], ...]
    prefactor: ComplexSamples

    def assignments(self) -> Iterable[dict[str, int]]:
        names = [name for name, _ in self.outer]
        for values in itertools.product(*(range(dim) for _, dim in self.outer)):
            yield dict(zip(names, values))

    def coefficient(self, bound: dict[str, int], **coordinates: Any) -> Any:
        def expression(assignment):
            return _expression(self.diagram.coupling_sum, self.couplings, assignment,
                               self.fixed, self.dimension, **coordinates)

        if self.inner:
            names = [name for name, _ in self.inner]
            assignments = itertools.product(*(range(dim) for _, dim in self.inner))
            subtotal = sum((expression(bound | dict(zip(names, values))) for values in assignments),
                           ComplexSamples.samples(0))
        else:
            subtotal = expression(bound)
        return self.prefactor * subtotal


def component_contraction(
    diag: DiagramRecord, kept_r: tuple[PropagatorSpec, ...], c_props: tuple[PropagatorSpec, ...],
    couplings: Mapping[str, Any], fixed_map: Mapping[str, int], n_components: int,
) -> ComponentContraction:
    for name, dim in diag.summation_indices:
        if dim != n_components:
            raise WickIRError(
                "invalid_provider_value",
                f"summation index {name!r} has dimension {dim}, expected {n_components}",
                label=name,
                dimension=dim,
                n_components=n_components,
            )

    live = _active_propagator_index_names(kept_r, c_props)
    outer = tuple(entry for entry in diag.summation_indices if entry[0] in live)
    inner = tuple(entry for entry in diag.summation_indices if entry[0] not in live)
    phase = ComplexSamples.samples(response_phase_factor(diag.n_response))
    rational = RationalArray(diag.rational_numerator, diag.rational_denominator)
    prefactor = ComplexSamples(phase.real * rational, phase.imag * rational)
    return ComponentContraction(diag, couplings, fixed_map, n_components, outer, inner, prefactor)


def build_static_coupling_table(
    diag: DiagramRecord,
    kept_r: tuple[PropagatorSpec, ...],
    c_props: tuple[PropagatorSpec, ...],
    couplings: Mapping[str, Any],
    fixed_map: Mapping[str, int],
    n_components: int,
    *,
    point_positions: Mapping[str, Any] | None = None,
    group_of: Mapping[str, frozenset[str]] | None = None,
) -> tuple[tuple[tuple[str, int], ...], dict[tuple[int, ...], complex]]:
    """Precompute ``prefactor * phase * sum_{coupling_only} coupling_sum``.

    Returns ``(prop_sum_indices, nonzero_table)`` where ``nonzero_table`` maps
    each propagator-index assignment tuple to its complex scalar weight.
    """
    contraction = component_contraction(diag, kept_r, c_props, couplings, fixed_map, n_components)
    table = {}
    for bound in contraction.assignments():
        weight = contraction.coefficient(bound).value()
        if weight != 0:
            table[tuple(bound.values())] = weight
    return contraction.outer, table

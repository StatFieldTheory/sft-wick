"""Independent causal simplex decomposition and Gauss-Legendre quadrature.

Uses only the Python standard library and NumPy.  Every refusal condition
(group position conflicts, swept/pinned external time conflicts, absorbed and
non-absorbed R index compatibility, ``iso_C`` relative isotropy, ``diag_C``
off-diagonal contract, provider shape/finiteness, and reality projection) is
checked directly from the diagram and call inputs rather than trusting
``evaluation.rejection``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from graphlib import TopologicalSorter
from math import inf, isfinite
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from .algebra import (
    _active_propagator_index_names,
    ComponentContraction,
    component_contraction,
    dynamic_coupling_points,
    literal_component,
    observable_phase_factor,
    resolve_component,
    validate_component_literals,
)
from .errors import WickIRError
from .schema import ParsedRecord, PropagatorSpec
from .structure import DerivedStructure
from .arithmetic import RationalArray
from .time_leaves import ClockSample, LeafPlan, _absolute_time

__all__ = [
    "ISO_C_RTOL",
    "DIAG_C_RTOL",
    "CallContext",
    "resolve_call_context",
    "integrate_diagram",
]

#: Relative tolerance for ``iso_C`` common-diagonal validation (matches v1 spec).
ISO_C_RTOL = 1e-9

#: Relative tolerance for ``diag_C`` off-diagonal validation when checked.
DIAG_C_RTOL = 1e-9

#: Maximum quadrature points evaluated in one vectorized chunk.
_CHUNK_SIZE = 16384


@dataclass(frozen=True)
class CallContext:
    """Validated call-time parameters resolved independently of ``evaluation.rejection``."""

    n_components: int
    t_min: float
    t_final: float
    fixed_times: dict[str, float]
    swept_externals: frozenset[str]
    internal_ceiling: float
    swept_ceiling: float
    point_positions: dict[str, Any]
    fixed_indices: dict[str, int]
    iso_R: bool | None
    iso_C: bool | None
    diag_C: bool | None
    c_is_diagonal: bool | None


def _finite_float(value: Any, code: str, context: str) -> float:
    if type(value) is bool or not isinstance(value, (int, float, np.integer, np.floating)):
        raise WickIRError(code, f"{context} must be a finite real number")
    out = float(value)
    if not isfinite(out):
        raise WickIRError(code, f"{context} must be finite, got {value!r}")
    return out


def _resolve_integrate_over(
    raw: Any, external_points: tuple[str, ...]
) -> frozenset[str]:
    known = set(external_points)
    if raw is None:
        return frozenset()
    if isinstance(raw, str):
        if raw == "all":
            return frozenset(known)
        raise WickIRError(
            "invalid_integrated_points",
            f"integrate_over string must be 'all', got {raw!r}",
            labels=[raw],
        )
    try:
        items = tuple(raw)
    except TypeError as exc:
        raise WickIRError("invalid_integrated_points", "integrate_over must be iterable") from exc
    if not all(isinstance(item, str) for item in items):
        raise WickIRError("invalid_integrated_points", "integrate_over requires point names")
    unknown = sorted(set(items) - known)
    if unknown:
        raise WickIRError(
            "invalid_integrated_points",
            f"integrate_over names unknown external point(s) {unknown}",
            labels=unknown,
        )
    return frozenset(items)


def _check_group_positions(
    derived: DerivedStructure, positions: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Check external positions within each R direction group and map every point."""
    if positions is None:
        positions = {}
    if not isinstance(positions, Mapping):
        raise WickIRError("invalid_provider_value", "positions must be a mapping")
    ext_pos = {p: positions[p] for p in derived.external_points if p in positions}
    for name, value in ext_pos.items():
        try:
            array = np.asarray(value)
        except (TypeError, ValueError) as exc:
            raise WickIRError("invalid_provider_value", f"invalid position for {name!r}") from exc
        if array.dtype.kind not in "iuf" or not np.all(np.isfinite(array)):
            raise WickIRError("invalid_provider_value", f"position for {name!r} must be finite and real")

    # Check conflicts in deterministic sorted order over groups and points.
    for group in derived.direction_groups:
        named = [p for p in sorted(group) if p in ext_pos]
        if len(named) >= 2:
            first = np.asarray(ext_pos[named[0]])
            for other in named[1:]:
                if not np.array_equal(np.asarray(ext_pos[other]), first):
                    raise WickIRError(
                        "r_group_position_conflict",
                        f"direction group points {named[0]!r} and {other!r} "
                        "share an R group but have different positions",
                        points=[named[0], other],
                    )

    point_positions: dict[str, Any] = {}
    for group in derived.direction_groups:
        named = [p for p in sorted(group) if p in ext_pos]
        coord = ext_pos[named[0]] if named else 0.0
        for p in group:
            point_positions[p] = coord
    return point_positions


def _check_r_indices(
    parsed: ParsedRecord,
    derived: DerivedStructure,
    n_components: int,
    iso_R: bool | None,
) -> None:
    """Validate absorbed and unabsorbed R component indices against model shape."""
    if n_components == 1:
        return
    absorbed = set(derived.r_absorbed_pairs)
    for p in derived.r_propagators:
        il, ir = p.index_left, p.index_right
        two_distinct = il is not None and ir is not None and il != ir
        if (p.spatial_left, p.spatial_right) in absorbed:
            if two_distinct:
                raise WickIRError(
                    "invalid_absorbed_r_indices",
                    f"absorbed R({p.spatial_left}, {p.spatial_right}) carries distinct "
                    f"component indices ({il!r}, {ir!r}) with n_components={n_components}",
                    points=[p.spatial_left, p.spatial_right],
                    indices=[il, ir],
                )
        elif iso_R is True:
            if two_distinct:
                raise WickIRError(
                    "r_index_mismatch",
                    f"R({p.spatial_left}, {p.spatial_right}) carries distinct component "
                    f"indices ({il!r}, {ir!r}) against scalar iso_R=True",
                    points=[p.spatial_left, p.spatial_right],
                    indices=[il, ir],
                )
        elif iso_R is False:
            if il is None or ir is None:
                raise WickIRError(
                    "r_index_mismatch",
                    f"R({p.spatial_left}, {p.spatial_right}) is index-free ({il!r}, {ir!r}) "
                    "against matrix iso_R=False",
                    points=[p.spatial_left, p.spatial_right],
                    indices=[il, ir],
                )


def resolve_call_context(
    parsed: ParsedRecord,
    derived: DerivedStructure,
    *,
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
) -> CallContext:
    """Validate all call-level inputs and build an immutable :class:`CallContext`."""
    ev = parsed.evaluation
    nc = ev.get("n_components") if n_components is None else n_components
    if type(nc) is bool or not isinstance(nc, (int, np.integer)) or int(nc) < 1:
        raise WickIRError(
            "invalid_provider_value",
            f"n_components must be a positive integer, got {nc!r}",
        )
    nc_int = int(nc)
    validate_component_literals(parsed.diagram, nc_int)

    eff_positions = ev.get("positions") if positions is None else positions
    point_positions = _check_group_positions(derived, eff_positions)
    for point in parsed.diagram.integration_vars:
        point_positions.setdefault(point, 0.0)

    eff_io = (
        parsed.conventions.integrate_over if integrate_over is ... else integrate_over
    )
    swept = _resolve_integrate_over(eff_io, derived.external_points)

    eff_ext_times = ev.get("external_times") if external_times is None else external_times
    ext_times_clean: dict[str, float] = {}
    if eff_ext_times is not None:
        if not isinstance(eff_ext_times, Mapping):
            raise WickIRError(
                "invalid_external_times", "external_times must be a mapping or null"
            )
        known = set(derived.external_points)
        bad_keys = [k for k in eff_ext_times if not isinstance(k, str)]
        if bad_keys:
            raise WickIRError(
                "invalid_external_times",
                "external_times keys must be external point names as strings",
            )
        unknown = sorted(set(eff_ext_times) - known)
        if unknown:
            raise WickIRError(
                "invalid_external_times",
                f"external_times names unknown external point(s) {unknown}; "
                f"known external points are {sorted(known)}",
                labels=unknown,
            )
        clash = sorted(set(eff_ext_times) & set(swept))
        if clash:
            raise WickIRError(
                "invalid_external_times",
                f"external point(s) {clash} appear in both external_times and integrate_over",
                labels=clash,
            )
        for k, v in eff_ext_times.items():
            ext_times_clean[k] = _finite_float(
                v, "invalid_external_times", f"external_times[{k!r}]"
            )

    eff_tf = ev.get("t_final") if t_final is None else t_final
    if eff_tf is None:
        raise WickIRError(
            "invalid_provider_value",
            "t_final must be supplied either as a call argument or in evaluation.t_final",
        )
    tf_val = _finite_float(eff_tf, "invalid_provider_value", "t_final")

    fixed_ext = sorted(set(derived.external_points) - set(swept))
    fixed_times = {p: ext_times_clean.get(p, tf_val) for p in fixed_ext}
    internal_ceiling = max([tf_val, *fixed_times.values()]) if fixed_times else tf_val
    swept_ceiling = tf_val

    eff_iso_R = parsed.conventions.iso_R if iso_R is None else iso_R
    eff_iso_C = parsed.conventions.iso_C if iso_C is None else iso_C
    if eff_iso_R is not None and type(eff_iso_R) is not bool:
        raise WickIRError("invalid_provider_value", "iso_R must be a boolean or null")
    if eff_iso_C is not None and type(eff_iso_C) is not bool:
        raise WickIRError("invalid_provider_value", "iso_C must be a boolean or null")
    if diag_C is not None and type(diag_C) is not bool:
        raise WickIRError("invalid_provider_value", "diag_C must be a boolean or null")
    if c_is_diagonal is not None and type(c_is_diagonal) is not bool:
        raise WickIRError(
            "invalid_provider_value", "c_is_diagonal must be a boolean or null"
        )

    _check_r_indices(parsed, derived, nc_int, eff_iso_R)

    if diag_C is True and c_is_diagonal is False:
        raise WickIRError(
            "incompatible_diag_c",
            "diag_C=True is incompatible with a non-diagonal noise/C provider contract "
            "(c_is_diagonal=False)",
        )

    fixed_idx: dict[str, int] = {}
    if fixed_indices is not None:
        if not isinstance(fixed_indices, Mapping):
            raise WickIRError("invalid_provider_value", "fixed_indices must be a mapping")
        for k, v in fixed_indices.items():
            if not isinstance(k, str):
                raise WickIRError(
                    "invalid_provider_value", "fixed_indices keys must be strings"
                )
            if type(v) is bool or not isinstance(v, (int, np.integer)):
                raise WickIRError(
                    "invalid_provider_value",
                    f"fixed_indices[{k!r}] must be an integer, got {v!r}",
                )
            vi = int(v)
            if not (0 <= vi < nc_int):
                raise WickIRError(
                    "invalid_provider_value",
                    f"fixed_indices[{k!r}]={vi} out of range [0, {nc_int})",
                )
            fixed_idx[k] = vi

    live = _active_propagator_index_names(derived.kept_r_propagators, derived.c_propagators)
    known = fixed_idx.keys() | {name for name, _ in parsed.diagram.summation_indices}
    missing = sorted(name for name in live - known if literal_component(name) is None)
    if missing:
        raise WickIRError(
            "invalid_provider_value",
            f"propagator indices {missing} must be summed or supplied via fixed_indices",
            labels=missing,
        )

    return CallContext(
        n_components=nc_int,
        t_min=parsed.t_min,
        t_final=tf_val,
        fixed_times=fixed_times,
        swept_externals=swept,
        internal_ceiling=internal_ceiling,
        swept_ceiling=swept_ceiling,
        point_positions=point_positions,
        fixed_indices=fixed_idx,
        iso_R=eff_iso_R,
        iso_C=eff_iso_C,
        diag_C=diag_C,
        c_is_diagonal=c_is_diagonal,
    )


def _time_bounds(edges: Iterable[tuple[str, str]], fixed: Mapping[str, float],
                 ceilings: Mapping[str, float], t_min: float):
    """Return (fixed_order_conflict, lower, upper). All variables in ceilings are integrated.

    This accepts alias-resolved, strict edges (earlier, later), with equal-time
    R edges already handled separately. A pin may lie outside the integration
    interval. Preserve fixed-time and active-only ceiling propagation even for
    an infeasible domain, since diagnostics evaluate couplings on collapsed clocks.
    """
    predecessors = {v: [] for v in (*fixed, *ceilings)}
    for earlier, later in edges:
        predecessors[later].append(earlier)
    order = tuple(TopologicalSorter(predecessors).static_order())

    # A fixed pair in the wrong strict order forces zero, however many
    # intermediate integrated or fixed clocks lie on its path.
    latest_pin = {}
    lower = {}
    conflict = False
    for v in order:
        ancestor = max((latest_pin[p] for p in predecessors[v]), default=-inf)
        if v in fixed:
            conflict |= ancestor >= fixed[v]
            latest_pin[v] = max(ancestor, fixed[v])
        else:
            lower[v] = max(t_min, ancestor)
            latest_pin[v] = ancestor

    # Reachable fixed times pass through every vertex. An integrated clock's
    # own ceiling constrains only its integrated ancestors along pin-free paths.
    earliest_pin = dict(fixed)
    upper = dict(ceilings)
    for v in reversed(order):
        pin = earliest_pin.get(v, inf)
        if v in upper:
            upper[v] = min(upper[v], pin)
        for p in predecessors[v]:
            earliest_pin[p] = min(earliest_pin.get(p, inf), pin)
            if p in upper and v in upper:
                upper[p] = min(upper[p], upper[v])
    return conflict, lower, upper


def _kernel_output(value: Any, name: str) -> np.ndarray:
    # Providers may reuse a scratch array on their next call. Each propagator
    # must retain its own sample values until the index contraction is done.
    array = np.array(value, copy=True)
    if array.dtype.kind not in "iufc" or not np.all(np.isfinite(array)):
        raise WickIRError("invalid_provider_value", f"{name} provider requires finite numeric amplitudes")
    if np.iscomplexobj(array):
        if np.any(array.imag != 0):
            raise WickIRError("invalid_provider_value", f"{name} provider requires real amplitudes")
        array = array.real
    return array.astype(np.float64, copy=False)


def _eval_r_batch(
    r_fn: Callable[[np.ndarray, np.ndarray], Any],
    prop: PropagatorSpec,
    t_left: np.ndarray,
    t_right: np.ndarray,
    n_components: int,
    iso_R: bool | None,
) -> tuple[np.ndarray, str]:
    """Invoke ``r_fn`` on ``(n,)`` time arrays and classify shape as scalar/diag/full."""
    n = t_left.shape[0]
    raw = _kernel_output(r_fn(t_left, t_right), "R")
    if raw.ndim == 0:
        arr = np.full(n, raw.item())
        kind = "scalar"
    elif raw.shape == (n,):
        arr = raw
        kind = "scalar"
    elif raw.shape == (n, n_components):
        arr = raw
        kind = "diag"
    elif raw.shape == (n, n_components, n_components):
        arr = raw
        kind = "full"
    elif n == 1 and raw.shape == (n_components,):
        arr = raw[None, :]
        kind = "diag"
    elif n == 1 and raw.shape == (n_components, n_components):
        arr = raw[None, :, :]
        kind = "full"
    else:
        raise WickIRError(
            "invalid_provider_value",
            f"R provider returned incompatible shape {raw.shape} for n={n}, N={n_components}",
        )

    if n_components >= 2:
        if iso_R is None:
            left, right = prop.index_left, prop.index_right
            if kind == "scalar" and left is not None and right is not None and left != right:
                raise WickIRError("r_index_mismatch", "distinct R indices require a matrix provider")
            if kind != "scalar" and (left is None or right is None):
                raise WickIRError("r_index_mismatch", "a matrix R provider requires both component indices")
        if iso_R is True and kind != "scalar":
            return _common_diagonal(arr, kind, "r_index_mismatch"), "scalar"
        if iso_R is False and kind == "scalar":
            raise WickIRError(
                "r_index_mismatch",
                f"iso_R=False requires matrix/diagonal R for N={n_components}, got scalar",
            )
    return arr, kind


def _select_component(
    arr: np.ndarray, kind: str, a: int | None, b: int | None
) -> np.ndarray:
    if kind == "scalar":
        if a is not None and b is not None and a != b:
            return np.zeros(arr.shape[0], dtype=arr.dtype)
        return arr
    if kind == "diag":
        if a is None or b is None:
            return arr[:, 0]
        if a != b:
            return np.zeros(arr.shape[0], dtype=arr.dtype)
        return arr[:, a]
    # full
    if a is None or b is None:
        return arr[:, 0, 0]
    return arr[:, a, b]


def _eval_c_batch(
    c_fn: Callable[[Any, np.ndarray, Any, np.ndarray], Any],
    prop: PropagatorSpec,
    x_left: Any,
    t_left: np.ndarray,
    x_right: Any,
    t_right: np.ndarray,
    n_components: int,
    *,
    diag_C: bool | None,
    iso_C: bool | None,
) -> tuple[np.ndarray, str]:
    """Check the provider contract before a zero coefficient can elide a C edge."""
    n = len(t_left)
    raw = _kernel_output(c_fn(x_left, t_left, x_right, t_right), "C")
    if raw.ndim == 0 and n_components == 1:
        arr, kind = np.full((n, 1), raw.item()), "diag"
    elif raw.shape == (n,) and n_components == 1:
        arr, kind = raw[:, None], "diag"
    elif raw.shape == (n, n_components):
        arr, kind = raw, "diag"
    elif raw.shape == (n, n_components, n_components):
        arr, kind = raw, "full"
    elif n == 1 and raw.shape == (n_components,):
        arr, kind = raw[None, :], "diag"
    elif n == 1 and raw.shape == (n_components, n_components):
        arr, kind = raw[None, :, :], "full"
    else:
        raise WickIRError(
            "invalid_provider_value",
            f"C provider returned incompatible shape {raw.shape} for n={n}, N={n_components}",
        )
    if diag_C and kind == "full" and n_components > 1:
        diag = np.diagonal(arr, axis1=1, axis2=2)
        off = np.abs(arr - diag[:, :, None] * np.eye(n_components))
        scale = np.max(np.abs(diag), axis=1)
        if np.any(off > DIAG_C_RTOL * scale[:, None, None]):
            raise WickIRError("incompatible_diag_c", "diag_C requires a diagonal C provider")
    if iso_C or prop.index_left is None or prop.index_right is None:
        return _common_diagonal(arr, kind, "incompatible_iso_c"), "scalar"
    return arr, kind


def _common_diagonal(arr: np.ndarray, kind: str, error_code: str) -> np.ndarray:
    """Validate a scalar identity per sample with the declared relative tolerance."""
    diag = np.diagonal(arr, axis1=1, axis2=2) if kind == "full" else arr
    if diag.shape[1] == 1:
        return diag[:, 0]
    scale = np.max(np.abs(diag), axis=1)
    normalized = diag / np.where(scale != 0, scale, 1.0)[:, None]
    mean = normalized.mean(axis=1)
    common = mean * scale
    diag_bad = np.any(abs(normalized - mean[:, None]) > ISO_C_RTOL * abs(mean[:, None]))
    if kind == "full":
        off = arr[:, ~np.eye(arr.shape[1], dtype=bool)]
        if np.any(abs(off) > ISO_C_RTOL * abs(common[:, None])):
            diag_bad = True
    if diag_bad:
        raise WickIRError(error_code, "isotropy requires a common diagonal at every sample")
    return common


def _linear_extensions(
    variables: list[str], edges: set[tuple[str, str]]
) -> Iterable[tuple[str, ...]]:
    """Enumerate all topological total orders of ``variables`` respecting ``edges``."""
    var_set = set(variables)
    adj: dict[str, list[str]] = {v: [] for v in variables}
    indeg: dict[str, int] = {v: 0 for v in variables}
    for earlier, later in sorted(edges):
        if earlier in var_set and later in var_set:
            adj[earlier].append(later)
            indeg[later] += 1

    chosen: list[str] = []

    def backtrack() -> Iterable[tuple[str, ...]]:
        if len(chosen) == len(variables):
            yield tuple(chosen)
            return
        for v in variables:
            if indeg[v] == 0:
                chosen.append(v)
                indeg[v] = -1
                for w in adj[v]:
                    indeg[w] -= 1
                yield from backtrack()
                for w in adj[v]:
                    indeg[w] += 1
                indeg[v] = 0
                chosen.pop()

    yield from backtrack()


def _interval_assignments(
    lo_idx: list[int], hi_idx: list[int], prefix: list[int]
) -> Iterable[tuple[int, ...]]:
    """All non-decreasing ``r_0 <= ... <= r_{k-1}`` with ``lo_idx[i] <= r_i <= hi_idx[i]``."""
    pos = len(prefix)
    if pos == len(lo_idx):
        yield tuple(prefix)
        return
    start = max(lo_idx[pos], prefix[-1]) if prefix else lo_idx[pos]
    for idx in range(start, hi_idx[pos] + 1):
        prefix.append(idx)
        yield from _interval_assignments(lo_idx, hi_idx, prefix)
        prefix.pop()


def _build_cells(
    variables: list[str],
    edges: set[tuple[str, str]],
    lower: dict[str, float],
    upper: dict[str, float],
    breakpoints: list[float],
) -> Iterable[tuple[tuple[str, ...], list[tuple[int, int, float, float]]]]:
    """Partition the causal polytope into kink-free products of standard simplices.

    Each returned cell is ``(ordered_vars, runs)`` where ``runs`` splits
    ``ordered_vars`` into contiguous slices ``[start:stop]`` living on an
    elementary interval ``[a, b]`` with strict ordering inside each run.
    """
    intervals = [
        (breakpoints[i], breakpoints[i + 1])
        for i in range(len(breakpoints) - 1)
        if breakpoints[i + 1] > breakpoints[i]
    ]
    if not intervals:
        return

    for order in _linear_extensions(variables, edges):
        k = len(order)
        l_tight = [lower[v] for v in order]
        u_tight = [upper[v] for v in order]
        for i in range(1, k):
            if l_tight[i - 1] > l_tight[i]:
                l_tight[i] = l_tight[i - 1]
        for i in range(k - 2, -1, -1):
            if u_tight[i + 1] < u_tight[i]:
                u_tight[i] = u_tight[i + 1]
        if any(l_tight[i] >= u_tight[i] for i in range(k)):
            continue

        lo_idx: list[int] = []
        hi_idx: list[int] = []
        feasible = True
        for i in range(k):
            allowed = [
                idx
                for idx, (a, b) in enumerate(intervals)
                if a >= l_tight[i] and b <= u_tight[i]
            ]
            if not allowed:
                feasible = False
                break
            lo_idx.append(allowed[0])
            hi_idx.append(allowed[-1])
        if not feasible:
            continue

        for assign in _interval_assignments(lo_idx, hi_idx, []):
            runs: list[tuple[int, int, float, float]] = []
            start = 0
            while start < k:
                stop = start + 1
                while stop < k and assign[stop] == assign[start]:
                    stop += 1
                a, b = intervals[assign[start]]
                runs.append((start, stop, a, b))
                start = stop
            yield order, runs


def _iter_cell_chunks(
    order: tuple[str, ...],
    runs: list[tuple[int, int, float, float]],
    gl_s: np.ndarray,
    gl_w: np.ndarray,
    band_number: dict[float, int],
    chunk_size: int,
    geometry: LeafPlan,
) -> Iterable:
    """Yield absolute times, Jacobian weights and relative clock locations per batch."""
    k = len(order)
    n = gl_s.shape[0]
    total = n**k
    strides = [n ** (k - 1 - j) for j in range(k)]

    for offset in range(0, total, chunk_size):
        stop = min(offset + chunk_size, total)
        flat = np.arange(offset, stop, dtype=np.int64)
        coords = [(flat // strides[j]) % n for j in range(k)]

        clocks = {}
        times: dict[str, np.ndarray] = {}
        weights = RationalArray(np.ones(stop - offset, dtype=object))
        for r_start, r_stop, a, b in runs:
            # Compute widths in cell-relative coordinates. Subtracting a node
            # rounded to absolute time from b can erase a narrow cell's volume.
            remaining = 1.0
            offset_in_cell = 0.0
            for idx in range(r_start, r_stop):
                c = coords[idx]
                s = gl_s[c]
                offset_in_cell = offset_in_cell + remaining * s
                v, band = order[idx], band_number[a]
                weights *= geometry.widths[band] * RationalArray.samples(remaining) * RationalArray.samples(gl_w[c])
                remaining = remaining * (1.0 - s)
                times[v] = _absolute_time(a, b, offset_in_cell, remaining)
                clocks[v] = ClockSample(band, offset_in_cell, remaining)
        yield times, weights, clocks


def _connected_time_components(active_vars, scopes) -> list[list[str]]:
    """Time factors and causal inequalities connect exactly the clocks they read."""
    active_set = set(active_vars)
    parent = {v: v for v in active_vars}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        parent[max(ra, rb)] = min(ra, rb)

    for scope in scopes:
        active = sorted(active_set.intersection(scope))
        for v in active[1:]:
            union(active[0], v)

    buckets: dict[str, list[str]] = defaultdict(list)
    for v in sorted(active_vars):
        buckets[find(v)].append(v)
    return [buckets[k] for k in sorted(buckets)]


def _validate_phase(scale: Fraction, residual: Fraction) -> None:
    if max(scale, residual) > Fraction.from_float(1e-290) and residual > Fraction.from_float(1e-9) * scale:
        raise WickIRError("invalid_provider_value", "projected observable has an imaginary residual")


def _project_integral(raw_value: complex, n_external_response: int) -> float:
    # Each coupling coefficient has already passed its reality check. A near
    # cancellation of their real parts need not preserve their relative errors.
    if not np.isfinite(raw_value):
        raise WickIRError("invalid_provider_value", "non-finite diagram integral")
    return float((observable_phase_factor(n_external_response) * raw_value).real)


def integrate_diagram(
    parsed: ParsedRecord,
    derived: DerivedStructure,
    ctx: CallContext,
    *,
    r_fn: Callable[[np.ndarray, np.ndarray], Any],
    c_fn: Callable[[Any, np.ndarray, Any, np.ndarray], Any],
    couplings: Mapping[str, Any],
    n_gauss: int = 16,
    kink_times: Iterable[float] = (),
) -> tuple[float, complex, int]:
    """Integrate one validated WickIR v1 diagram via independent simplex GL.

    Returns ``(projected_real_value, raw_complex_value, total_cells)``.
    """
    return integrate_orders(parsed, derived, ctx, r_fn=r_fn, c_fn=c_fn, couplings=couplings,
                            orders=(n_gauss,), kink_times=kink_times)[0]


def integrate_orders(parsed, derived, ctx, *, r_fn, c_fn, couplings, orders, kink_times):
    """Resolve the contraction and time blocks once for all requested GL orders."""
    for label, order in zip(("n_gauss", "n_gauss_refined"), orders):
        if type(order) is bool or not isinstance(order, int) or order < 1:
            raise WickIRError("invalid_provider_value", f"{label} must be a positive integer, got {order!r}")

    extra_kinks = tuple(_finite_float(t, "invalid_provider_value", "kink_times") for t in kink_times)
    diag = parsed.diagram
    alias_rep = derived.alias_rep
    dynamic_points = dynamic_coupling_points(diag.coupling_sum, couplings)
    is_dynamic = dynamic_points is not None
    contraction = component_contraction(
        diag, derived.kept_r_propagators, derived.c_propagators, couplings,
        ctx.fixed_indices, ctx.n_components,
    )
    imaginary_axis = bool(diag.n_external_response % 2)
    live_bounds = []
    initial_weights = []
    for bound in contraction.assignments():
        if not is_dynamic:
            weight = contraction.coefficient(bound)
            scale, residual = weight.phase_sizes(imaginary_axis)
            _validate_phase(scale, residual)
            if scale == residual == 0:
                continue
            initial_weights.append(weight.lanes())
        live_bounds.append(bound)

    fixed = dict(ctx.fixed_times)
    active_vars = sorted(set(derived.time_integration_vars) | set(ctx.swept_externals))
    ceilings = {v: ctx.swept_ceiling if v in ctx.swept_externals else ctx.internal_ceiling
                for v in active_vars}
    conflict, lower, upper = _time_bounds(derived.time_orderings, fixed, ceilings, ctx.t_min)
    forced_zero = derived.has_equal_time_r or conflict
    if forced_zero and not is_dynamic:
        return [(0.0, 0.0j, 0)] * len(orders)

    collapsed = [v for v in active_vars if lower[v] >= upper[v]]
    if collapsed:
        if not is_dynamic:
            return [(0.0, 0.0j, 0)] * len(orders)
        forced_zero = True
        # At zero width, validate dynamic coefficients at the limiting point
        # inside the variable's own global integration interval.
        for v in collapsed:
            fixed[v] = min(lower.pop(v), ceilings[v])
            del upper[v]
        active_vars = [v for v in active_vars if v in lower]

    time_keys = {p: alias_rep.get(p, p) for p in dynamic_points or ()}
    factors = [
        _KernelFactor(p, alias_rep.get(p.spatial_left, p.spatial_left),
                      alias_rep.get(p.spatial_right, p.spatial_right))
        for p in (*derived.kept_r_propagators, *derived.c_propagators)
    ]
    plans = _prepare_blocks(active_vars, factors, time_keys, is_dynamic, ctx, live_bounds,
                            forced_zero, set(derived.time_orderings), fixed, lower, upper, extra_kinks)
    return [
        _integrate_blocks(plans, contraction, live_bounds, initial_weights, ctx, fixed,
                          time_keys, imaginary_axis, forced_zero, order, r_fn, c_fn)
        for order in orders
    ]


def _resolve_prop_indices(
    prop: PropagatorSpec,
    bound_map: Mapping[str, int],
    fixed_map: Mapping[str, int],
    n_components: int,
) -> tuple[int | None, int | None]:
    a = (
        None
        if prop.index_left is None
        else resolve_component(prop.index_left, bound_map, fixed_map, n_components)
    )
    b = (
        None
        if prop.index_right is None
        else resolve_component(prop.index_right, bound_map, fixed_map, n_components)
    )
    return a, b


@dataclass(frozen=True)
class _KernelFactor:
    prop: PropagatorSpec
    left: str
    right: str

    @property
    def clocks(self):
        return (self.left, self.right)


@dataclass(frozen=True)
class _ProductStep:
    factor: _KernelFactor
    choices: tuple
    prefixes: np.ndarray
    columns: np.ndarray


@dataclass(frozen=True)
class _KernelProduct:
    """One exact product per distinct sequence of local index choices."""

    steps: list[_ProductStep]
    outputs: np.ndarray

    @classmethod
    def compile(cls, factor_ids, factors, signatures):
        previous = [0] * len(signatures)
        steps = []
        for idx in factor_ids:
            choices = tuple(dict.fromkeys(sig[idx] for sig in signatures))
            columns = {choice: col for col, choice in enumerate(choices)}
            branches = [(parent, columns[sig[idx]]) for parent, sig in zip(previous, signatures)]
            pairs = dict.fromkeys(branches)
            numbering = {pair: col for col, pair in enumerate(pairs)}
            steps.append(_ProductStep(factors[idx], choices,
                                      np.array([a for a, b in pairs], dtype=np.intp),
                                      np.array([b for a, b in pairs], dtype=np.intp)))
            previous = [numbering[pair] for pair in branches]
        return cls(steps, np.asarray(previous, dtype=np.intp))

    def sample(self, times, size, *, ctx, fixed, r_fn, c_fn):
        out = RationalArray(np.ones((size, 1), dtype=object))
        for step in self.steps:
            factor = step.factor
            prop = factor.prop
            t, u = (times[v] if v in times else np.full(size, fixed[v]) for v in factor.clocks)
            if prop.kind == "R":
                arr, kind = _eval_r_batch(r_fn, prop, t, u, ctx.n_components, ctx.iso_R)
            else:
                arr, kind = _eval_c_batch(
                    c_fn, prop, ctx.point_positions.get(prop.spatial_left), t,
                    ctx.point_positions.get(prop.spatial_right), u, ctx.n_components,
                    diag_C=ctx.diag_C, iso_C=ctx.iso_C,
                )
            selected = np.empty((size, len(step.choices)))
            for i, choice in enumerate(step.choices):
                selected[:, i] = _select_component(arr, kind, *choice)
            out = out[:, step.prefixes] * RationalArray.samples(selected)[:, step.columns]
        return out[:, self.outputs]


@dataclass
class _TimeBlock:
    geometry: LeafPlan
    edges: set[tuple[str, str]]
    lower: dict[str, float]
    upper: dict[str, float]
    breakpoints: list[float]
    products: dict[tuple[int, ...], _KernelProduct]
    n_channels: int
    slots: list[int]
    has_coupling: bool

    def sample(self, factor_ids, times, size, **providers):
        return self.products[tuple(factor_ids)].sample(times, size, **providers)


def _prepare_blocks(active_vars, factors, time_keys, is_dynamic, ctx, live_bounds, phase_only,
                    edges_set, fixed, lower, upper, extra_kinks):
    # One support per factor; the whole coupling expression is an atomic factor.
    coupling_times = set(time_keys.values())
    if phase_only:
        factors = ()
    scopes = [*edges_set, *(f.clocks for f in factors), coupling_times]
    blocks = [[]] + _connected_time_components(active_vars, scopes)
    owners = {v: i for i, block in enumerate(blocks) for v in block}

    def owner(scope):
        return next((owners[v] for v in scope if v in owners), 0)

    by_block = [[] for _ in blocks]
    for factor in factors:
        by_block[owner(factor.clocks)].append(factor)
    coupling_block = owner(coupling_times) if is_dynamic else None
    plans = []
    for ci, members in enumerate(blocks):
        has_coupling = ci == coupling_block
        local_factors = by_block[ci]
        if phase_only and not has_coupling:
            continue
        if not members:
            if not (has_coupling or local_factors):
                continue
            breakpoints = []
        else:
            lo_min = min(lower[v] for v in members)
            hi_max = max(upper[v] for v in members)
            raw_bp = [
                ctx.t_min, ctx.t_final, ctx.internal_ceiling, *fixed.values(), *extra_kinks,
                *(lower[v] for v in members), *(upper[v] for v in members),
            ]
            breakpoints = sorted({b for b in raw_bp if lo_min <= b <= hi_max})

        # Deduplicate component-local propagator index signatures so identical
        # factor signatures across distinct outer index tuples integrate once.
        sigs: list[tuple[tuple[int | None, int | None], ...]] = []
        sig_to_slot: dict[tuple[tuple[int | None, int | None], ...], int] = {}
        item_to_slot: list[int] = []
        for bound in live_bounds:
            sig = tuple(
                _resolve_prop_indices(factor.prop, bound, ctx.fixed_indices, ctx.n_components)
                for factor in local_factors
            )
            slot = sig_to_slot.get(sig)
            if has_coupling or slot is None:
                slot = len(sigs)
                sig_to_slot[sig] = slot
                sigs.append(sig)
            item_to_slot.append(slot)

        geometry = LeafPlan(members, [f.clocks for f in local_factors], edges_set, lower, upper,
                            breakpoints, protected=coupling_times if has_coupling else ())
        groups = {tuple(ids) for ids in (geometry.joint, *geometry.local.values())}
        products = {ids: _KernelProduct.compile(ids, local_factors, sigs) for ids in groups}
        plans.append(_TimeBlock(geometry, edges_set, lower, upper, breakpoints, products,
                                len(sigs), item_to_slot, has_coupling))
    return plans


def _integrate_blocks(plans, contraction: ComponentContraction, live_bounds, initial_weights,
                      ctx, fixed, time_keys, imaginary_axis, phase_only, n_gauss, r_fn, c_fn):
    if any(block.geometry.core for block in plans):
        nodes, weights = np.polynomial.legendre.leggauss(n_gauss)
        gl_s, gl_w = 0.5 * (nodes + 1.0), 0.5 * weights
    else:
        gl_s = gl_w = np.ones(1)
    # Only the coupling coefficient is complex. Carry its two real lanes through
    # the same real kernel products and sums without mixing their scales.
    accum = (RationalArray.stack(initial_weights, axis=0) if initial_weights
             else RationalArray(np.ones((len(live_bounds), 2), dtype=object)))
    total_cells = 0
    for block in plans:
        channels = block.n_channels
        lanes = 2 if block.has_coupling else 1
        slot_vals = RationalArray(np.zeros((channels, lanes), dtype=object))
        phase_sizes = [(0, 0)] * channels if block.has_coupling else ()
        geometry = block.geometry
        cells = (_build_cells(geometry.core, block.edges, block.lower, block.upper, block.breakpoints)
                 if geometry.core else [((), [])])
        band_number = {a: i for i, (a, b) in enumerate(geometry.bands)}
        chunk_size = max(1, _CHUNK_SIZE // max(1, channels))

        sample = partial(block.sample, ctx=ctx, fixed=fixed, r_fn=r_fn, c_fn=c_fn)

        for order, runs in cells:
            pieces = 0
            for times, weights, clocks in _iter_cell_chunks(order, runs, gl_s, gl_w, band_number, chunk_size, geometry):
                size = len(weights.integers)
                values = sample(geometry.joint, times, size)
                if block.has_coupling:
                    point_times = {p: times[key] if key in times else np.full(size, fixed[key])
                                   for p, key in time_keys.items() if key in times or key in fixed}
                    sample_cache = {}
                    coefficients = []
                    for slot, bound in enumerate(live_bounds):
                        coeff = contraction.coefficient(
                            bound, point_positions=ctx.point_positions, point_times=point_times,
                            n_points=size, sample_cache=sample_cache,
                        )
                        re, im = coeff.phase_sizes(imaginary_axis)
                        scale, residual = phase_sizes[slot]
                        phase_sizes[slot] = max(re, scale), max(im, residual)
                        coefficients.append(coeff.lanes())
                if phase_only:
                    continue
                pieces = 1
                for v in order:
                    if geometry.children[v]:
                        branches, count = geometry.branches(
                            v, clocks[v], gl_s, gl_w, sample, channels, chunk_size,
                        )
                        values *= branches
                        pieces *= count
                samples = (weights[:, None] * values)[..., None]
                if block.has_coupling:
                    samples *= RationalArray.stack(coefficients, axis=-2)
                slot_vals.add(samples.sum(axis=0))
            if geometry.core:
                total_cells += pieces
        for scale, residual in phase_sizes:
            _validate_phase(scale, residual)
        if not phase_only:
            accum *= slot_vals[block.slots]

    if phase_only:
        return 0.0, 0.0j, 0
    # Summing each channel accurately preserves small observable contributions
    # between components of opposite sign and much larger magnitude.
    real, imag = accum.sum(axis=0).floats()
    raw_total = complex(real, imag)
    return _project_integral(raw_total, contraction.diagram.n_external_response), raw_total, total_cells

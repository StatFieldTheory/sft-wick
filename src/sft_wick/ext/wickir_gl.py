"""Point-bound fixed Gauss–Legendre execution plans for ordinary WickIR."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from math import isfinite
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any

import numpy as np

from .._core.causal_times import _TimeBound
from .._core.eval_guards import _validate_gl_chunk_size
from .._core.gauss_legendre import DEFAULT_GL_CHUNK_SIZE, _gauss_legendre_unit_rule
from .._core.indices import literal_component
from ..evaluate import DiagramIntegrand
from ..ir import SCHEMA, from_ir
from ..workflow.propagators import Propagators

__all__ = ["WickIRGLPlan", "compile_wickir_gl", "evaluate_wickir_gl"]

_Pieces = int | tuple["_Pieces", ...]


@dataclass(frozen=True)
class GLLeaf:
    """One ordered tensor-product rule and its clock columns."""

    bounds: tuple[_TimeBound, ...]
    columns: Mapping[str, int]


@dataclass(frozen=True)
class GLDiagram:
    """Prepared coefficient, propagator routes and grouped causal regions."""

    integrand: DiagramIntegrand
    fixed_times: Mapping[str, float]
    leaves: tuple[GLLeaf, ...]
    pieces: _Pieces


@dataclass(frozen=True)
class WickIRGLPlan:
    """Runtime bindings for one point, in the order of the input records.

    Build via :func:`compile_wickir_gl`. The plan borrows the propagator cache
    for its lifetime. Coefficients and external bindings are fixed at build time.
    """

    propagators: Propagators
    positions: Mapping[str, float]
    components: Mapping[str, int]
    t_final: float
    n_gauss: int
    gl_chunk_size: int | None
    diagrams: tuple[GLDiagram, ...]

    @property
    def cache(self):
        return self.propagators.cache


def _point_scalar(value, name):
    if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(value)


def _check_record_context(record, integrand, cache, positions, t_final):
    conventions = record["conventions"]
    clock = conventions["observable_time"]
    if clock["integrate_over"] not in (None, []):
        raise ValueError("WickIR GL requires pinned external clocks")

    evaluation = record["evaluation"]
    if not isinstance(evaluation, dict):
        raise ValueError("WickIR evaluation must be a record")
    if evaluation.get("rejection") is not None:
        raise ValueError(f"WickIR records an evaluation rejection: {evaluation['rejection']}")
    external_times = evaluation.get("external_times")
    if external_times is not None:
        if not isinstance(external_times, dict):
            raise ValueError("WickIR external_times must be a record")
        if any(not isinstance(point, str) for point in external_times):
            raise ValueError("WickIR external_times must use external point names")
        recorded_times = {
            point: _point_scalar(time, f"WickIR external time for {point!r}")
            for point, time in external_times.items()
        }
        _, fixed, _ = integrand._split_externals(None, t_final, recorded_times)
        if any(time != t_final for time in fixed.values()):
            raise ValueError("WickIR GL requires all external clocks pinned at t_final")
    count = evaluation.get("n_components", cache.model.n_components)
    if not isinstance(count, Integral) or isinstance(count, bool) or count != cache.model.n_components:
        raise ValueError("WickIR n_components differs from the propagator model")
    recorded_final = evaluation.get("t_final")
    if recorded_final is not None and _point_scalar(recorded_final, "WickIR t_final") != t_final:
        raise ValueError("WickIR t_final differs from the bound observation time")
    recorded_positions = evaluation.get("positions")
    if recorded_positions is not None:
        if not isinstance(recorded_positions, dict):
            raise ValueError("WickIR positions must be a record")
        spatial = integrand.spatial
        recorded = {
            point: _point_scalar(recorded_positions[point], f"WickIR position for {point!r}")
            for point in spatial.external_points if point in recorded_positions
        }
        if integrand._resolve_group_x(spatial, recorded, 0.0) != integrand._resolve_group_x(
            spatial, positions, 0.0,
        ):
            raise ValueError("WickIR positions differ from the bound positions")
    return float(clock["t_min"])


def _compile_diagram(record, cache, couplings, components, positions, t_final):
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        raise ValueError(f"WickIR GL requires ordinary {SCHEMA!r} records")
    term = from_ir(record)
    count = cache.model.n_components
    axes = dict(term.propagator_indices)
    if any(not 0 < extent <= count for extent in axes.values()):
        raise ValueError("WickIR propagator sum exceeds the model component axis")
    for edge in term.propagators:
        for label in (edge.index_left, edge.index_right):
            if label is not None and label not in axes and label not in components:
                index = literal_component(label)
                if index is not None and not 0 <= index < count:
                    raise ValueError(f"WickIR propagator component {label!r} is out of bounds")
    integrand = term.build_integrand(couplings, components)
    spatial = integrand.spatial
    if spatial.equal_time_aliases or spatial.time_lags or term.n_external_response:
        raise ValueError("WickIR GL requires local clocks and a field-only observable")
    if integrand.dynamic_coupling is not None:
        raise ValueError("WickIR GL requires static couplings")
    coefficient = integrand.coupling_array
    if not np.all(np.isfinite(coefficient)) or np.any(coefficient.imag != 0):
        raise ValueError("WickIR GL requires finite real phase-adjusted coefficients")
    coefficient.setflags(write=False)
    spatial = replace(spatial, direction_map=MappingProxyType(spatial.direction_map))
    integrand = replace(integrand, spatial=spatial, fixed_indices=components)
    t_min = _check_record_context(record, integrand, cache, positions, t_final)
    start = integrand._admit(cache, t_min, positions, 0.0)
    swept, fixed, ceiling = integrand._split_externals(None, t_final, None)
    fixed_times = MappingProxyType(fixed)
    if not spatial.time_integration_vars:
        return GLDiagram(integrand, fixed_times, (GLLeaf((), MappingProxyType({})),), 0)

    leaves = []
    c_kink = integrand._c_kink_at(
        cache, start, ceiling, positions, 0.0, (t_final, fixed, swept),
    )

    def visit(extra_orderings, extra_bounds):
        orderings = [*spatial.time_orderings, *extra_orderings]
        regions = integrand._kink_regions(
            c_kink, orderings, fixed, start, ceiling, t_final, swept,
            extra_orderings, extra_bounds, (),
        )
        if regions is not None:
            return tuple(visit(orders, cuts) for orders, cuts, _ in regions)
        bounds, columns = integrand._gl_time_bounds(
            swept, fixed, t_final, ceiling, start, orderings, extra_orderings, extra_bounds,
        )
        leaf_index = len(leaves)
        leaves.append(GLLeaf(tuple(bounds), MappingProxyType(columns)))
        return leaf_index

    pieces = visit((), ())
    return GLDiagram(integrand, fixed_times, tuple(leaves), pieces)


def compile_wickir_gl(
    records: Iterable[dict[str, Any]],
    *,
    propagators: Propagators,
    couplings: Mapping[str, Any],
    components: Mapping[str, int],
    positions: Mapping[str, Real],
    t_final: float,
    n_gauss: int = 16,
    gl_chunk_size: int | None = DEFAULT_GL_CHUNK_SIZE,
) -> WickIRGLPlan:
    """Bind WickIR v1 field moments to a fixed GL rule at one observation point.

    Supply MSR-adjusted static couplings and component labels as for native
    diagram evaluation. Every external clock is pinned at ``t_final`` and
    positions are scalar, with the native default of zero for unspecified
    positions. Recorded time and geometry, when specified, must agree with
    the bindings. Native causal bounds, C kink splits and component routes
    are used by both numerical backends. The diagram determines the routes.
    The wire record's spatial cross-check and isotropy flags are provenance.
    """
    cache = propagators.cache
    t_final = _point_scalar(t_final, "t_final")
    if t_final < cache.model.t_min:
        raise ValueError("t_final precedes the propagator model's t_min")
    if not isinstance(n_gauss, Integral) or isinstance(n_gauss, bool) or n_gauss < 1:
        raise ValueError("n_gauss must be a positive integer")
    gl_chunk_size = _validate_gl_chunk_size(gl_chunk_size)
    if any(not isinstance(key, str) for key in positions):
        raise ValueError("positions must use external point names")
    bound_positions = MappingProxyType({
        key: _point_scalar(value, f"position for {key!r}") for key, value in positions.items()
    })
    if any(
        not isinstance(key, str) or not isinstance(value, Integral)
        or isinstance(value, bool) or not 0 <= value < cache.model.n_components
        for key, value in components.items()
    ):
        raise ValueError("components must map names to indices of the propagator model")
    bound_components = MappingProxyType({key: int(value) for key, value in components.items()})
    diagrams = tuple(
        _compile_diagram(record, cache, couplings, bound_components, bound_positions, t_final)
        for record in records
    )
    return WickIRGLPlan(
        propagators, bound_positions, bound_components, t_final, int(n_gauss),
        gl_chunk_size, diagrams,
    )


def _reduce_pieces(piece, leaf_value):
    if isinstance(piece, int):
        return leaf_value(piece)
    # Preserve native addition order at each split. Flattening the tree
    # can change rounding even with identical leaves.
    total = 0.0
    for child in piece:
        total += _reduce_pieces(child, leaf_value)
    return total


def _evaluate_diagram(diagram, plan, u, w):
    integrand = diagram.integrand
    dimension = len(integrand.spatial.time_integration_vars)
    if not dimension:
        return integrand._evaluate_zero_dimensional(
            plan.t_final, plan.cache, positions=plan.positions,
        )
    chunk_size = plan.gl_chunk_size
    if chunk_size is not None and plan.n_gauss ** dimension <= chunk_size:
        chunk_size = None

    def evaluate_leaf(index):
        leaf = diagram.leaves[index]
        value, _ = integrand._integrate_gl_leaf(
            leaf.bounds, leaf.columns, diagram.fixed_times, plan.t_final, plan.cache,
            plan.positions, 0.0, u, w, chunk_size,
        )
        return value

    return _reduce_pieces(diagram.pieces, evaluate_leaf)


def evaluate_wickir_gl(plan: WickIRGLPlan) -> np.ndarray:
    """Return ordered NumPy estimates, one per input record."""
    u, w = _gauss_legendre_unit_rule(plan.n_gauss)
    return np.fromiter(
        (_evaluate_diagram(diagram, plan, u, w) for diagram in plan.diagrams),
        dtype=np.float64,
        count=len(plan.diagrams),
    )

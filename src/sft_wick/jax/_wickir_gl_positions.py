"""Reuse point-bound XLA WickIR integrals across pure-colored spatial grids."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import cache
from math import isfinite, prod
from numbers import Real
from typing import Any

import numpy as np

from .._core.gauss_legendre import DEFAULT_GL_CHUNK_SIZE
from ..ext.wickir_gl import _point_scalar, compile_wickir_gl
from ..workflow.propagators import Propagators
from ._wickir_gl import _parameters, evaluate_wickir_gl

_MIN_NORMAL = np.finfo(np.float64).tiny


def _bind_positions(points):
    for point in points:
        if not isinstance(point, Mapping) or any(not isinstance(label, str) for label in point):
            raise ValueError("each point must map external point names to scalar positions")
        yield {label: _point_scalar(value, f"position for {label!r}") for label, value in point.items()}


def evaluate_wickir_gl_positions(
    records: Iterable[dict[str, Any]],
    *,
    propagators: Propagators,
    couplings: Mapping[str, Any],
    components: Mapping[str, int],
    points: Iterable[Mapping[str, Real]],
    t_final: float,
    n_gauss: int = 16,
    gl_chunk_size: int | None = DEFAULT_GL_CHUNK_SIZE,
) -> np.ndarray:
    """Return XLA GL values at one time with axes (position, diagram).

    With additive colored noise alone, the same spatial envelope multiplies
    every component of a C propagator. Its arguments are fixed by the
    diagram's direction groups, while the analytic response and the causal
    clock regions are independent of position. The product of one envelope
    per C edge therefore multiplies the entire collocated integral. The
    native point compiler and XLA evaluator supply that integral.

    Requires a supported direct native cache, records without bound
    positions, and a single sign among each diagram's nonzero coefficients.
    Spatial factors and nonzero scaled estimates must stay in the normal
    float64 range. Use the point evaluator for other model families.
    """
    theta, _ = _parameters(propagators.cache)
    if np.any(theta.S):
        raise ValueError("XLA WickIR position sweeps require pure colored covariance")
    covariance = propagators.cache.c_value_fn
    if type(covariance.has_diagonal_kink) is not bool:
        raise ValueError("XLA WickIR position sweeps require a position-independent C kink declaration")

    records = tuple(records)
    for record in records:
        context = record.get("evaluation") if isinstance(record, dict) else None
        if isinstance(context, dict) and context.get("positions") is not None:
            raise ValueError("XLA WickIR position sweeps require records without bound positions")
    plan = compile_wickir_gl(
        records, propagators=propagators, couplings=couplings, components=components,
        positions={}, t_final=t_final, n_gauss=n_gauss, gl_chunk_size=gl_chunk_size,
    )
    for diagram in plan.diagrams:
        coefficients = diagram.integrand.coupling_array.real
        if np.any(coefficients < 0) and np.any(coefficients > 0):
            raise ValueError("XLA WickIR position sweeps require sign-consistent diagram coefficients")

    @cache
    def envelope(left, right):
        distance = abs(left - right)
        if not isfinite(distance) or 0 < distance < _MIN_NORMAL:
            raise ValueError("XLA WickIR position sweeps require finite normal separations or exact zero")
        return covariance.spatial(distance)

    factors = []
    for positions in _bind_positions(points):
        row = []
        for diagram in plan.diagrams:
            integrand = diagram.integrand
            spatial = integrand.spatial
            group_positions = integrand._resolve_group_x(spatial, positions, 0.0)
            at = spatial.direction_map
            factor = prod(
                envelope(group_positions[at[left]], group_positions[at[right]])
                for left, right, _, _ in spatial.c_propagators
            )
            if not _MIN_NORMAL <= factor <= 1:
                raise ValueError("XLA WickIR position sweep's spatial factor leaves the normal float64 range")
            row.append(factor)
        factors.append(row)

    if not factors:
        return np.empty((0, len(plan.diagrams)), dtype=np.float64)
    collocated = evaluate_wickir_gl(plan)
    with np.errstate(under="ignore"):
        values = np.asarray(factors, dtype=np.float64) * collocated
    if np.any((collocated != 0) & (np.abs(values) < _MIN_NORMAL)):
        raise ValueError("XLA WickIR position sweep's scaled value leaves the normal float64 range")
    return values

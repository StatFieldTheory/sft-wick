"""Sampling covariance of windowed products of physical fields."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import product
from math import fsum, isfinite
from numbers import Integral
from typing import Any

import numpy as np

from .._core.gauss_legendre import _gauss_legendre_unit_rule


def _position(value):
    array = np.asarray(value)
    if array.dtype.kind not in "fiu" or not np.all(np.isfinite(array)) or array.ndim > 1:
        raise ValueError("positions must be real finite scalars or vectors")
    return array.item() if array.ndim == 0 else tuple(array.tolist())


@dataclass(frozen=True)
class MomentSample:
    """One spatial product and its weight in an estimator."""

    positions: tuple[Any, ...]
    weight: float = 1.0

    def __post_init__(self):
        object.__setattr__(self, "positions", tuple(map(_position, self.positions)))
        weight = float(self.weight)
        if not isfinite(weight):
            raise ValueError("spatial weights must be finite")
        object.__setattr__(self, "weight", weight)


@dataclass(frozen=True)
class MomentEstimator:
    """Weighted spatial sum and time average of a raw field product.

    Each sample supplies one position per component. Leg ``i`` is evaluated
    at ``t + lags[i]``, where ``t`` is in the common window. The time weight
    multiplies the normalized uniform measure, or the point mass when the
    endpoints coincide. Supply weights normalized as desired. To weight each
    external leg over its own time without normalization, pass ``functionals``
    with :class:`~sft_wick.workflow.TimeWeight` to ``Expansion.evaluate``.
    """

    components: tuple[int, ...]
    window: tuple[float, float]
    samples: tuple[MomentSample, ...]
    lags: tuple[float, ...] = ()
    time_weight: Callable[[float], float] | None = None

    def __post_init__(self):
        components = tuple(self.components)
        if not components or any(
            not isinstance(c, Integral) or isinstance(c, bool) or c < 0 for c in components
        ):
            raise ValueError("components must be a nonempty sequence of zero-based integers")
        samples = tuple(self.samples)
        if not samples or any(not isinstance(s, MomentSample) or len(s.positions) != len(components)
                              for s in samples):
            raise ValueError("each spatial sample must supply a position for every component")
        start, stop = map(float, self.window)
        if not (isfinite(start) and isfinite(stop) and 0.0 <= stop - start < np.inf):
            raise ValueError("time window must be an ordered pair with finite width")
        lags = tuple(map(float, self.lags)) if len(self.lags) else (0.0,) * len(components)
        if len(lags) != len(components) or not all(map(isfinite, lags)):
            raise ValueError("supply one finite lag per component, or omit lags")
        if self.time_weight is not None and not callable(self.time_weight):
            raise TypeError("time_weight must be callable")
        object.__setattr__(self, "components", tuple(map(int, components)))
        object.__setattr__(self, "window", (start, stop))
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "lags", lags)


@dataclass(frozen=True)
class EstimatorCovariance:
    """Covariance coefficients by total perturbation order, starting at zero."""

    by_order: tuple[float, ...]
    n_time_nodes: int
    max_cumulant_rank: int

    @property
    def total(self) -> float:
        return fsum(self.by_order)


def _partitions(n: int, max_rank: int) -> Iterator[tuple[tuple[int, ...], ...]]:
    if n == 0:
        yield ()
        return
    for partition in _partitions(n - 1, max_rank):
        yield (*partition, (n - 1,))
        for i, block in enumerate(partition):
            if len(block) < max_rank:
                yield (*partition[:i], (*block, n - 1), *partition[i + 1:])


def _window_nodes(window, cuts, rule, weight):
    a, b = window
    if a == b:
        entries = ((a, Fraction(1)),)
    else:
        nodes, weights = rule
        edges = (a, *sorted({cut for cut in cuts if a < cut < b}), b)
        entries = (
            (lo + (hi - lo) * u, Fraction(float(w)) * Fraction(hi - lo) / Fraction(b - a))
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
            for u, w in zip(nodes, weights, strict=True)
        )
    for t, measure in entries:
        factor = 1.0 if weight is None else float(weight(float(t)))
        if not isfinite(factor):
            raise ValueError("time_weight must return a finite real scalar")
        if factor != 0.0:
            yield float(t), measure * Fraction(factor)


def _time_nodes(left, right, rule):
    # Across estimators, a kink can occur when t+left_lag equals s+right_lag.
    shifts = {a - b for a, b in product(left.lags, right.lags)}
    outer_cuts = (bound - shift for bound, shift in product(right.window, shifts))
    for t, wt in _window_nodes(left.window, outer_cuts, rule, left.time_weight):
        for s, ws in _window_nodes(right.window, (t + d for d in shifts), rule, right.time_weight):
            yield t, s, wt * ws


def _positive_integer(value, name):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def estimator_covariance(expansion, left, right, propagators, *, order=None, n_time=12,
                         max_cumulant_rank=None, **evaluation) -> EstimatorCovariance:
    """Compute the covariance by summing only cross-estimator cumulant partitions.

    The window quadrature is independent of the quadrature within diagrams.
    Restricting the cumulant rank can be useful for a controlled approximation.
    """
    if not isinstance(left, MomentEstimator) or not isinstance(right, MomentEstimator):
        raise TypeError("covariance requires two MomentEstimator specifications")
    system = expansion.system
    phi, _ = system.build_fields()
    left_size, right_size = len(left.components), len(right.components)
    cap = left_size + right_size
    if max_cumulant_rank is not None:
        cap = min(cap, _positive_integer(max_cumulant_rank, "max_cumulant_rank"))
    maximum = max(expansion.orders) if order is None else order
    if not isinstance(maximum, Integral) or isinstance(maximum, bool) or maximum < 0:
        raise ValueError("order must be a nonnegative integer")
    orders = tuple(range(maximum + 1))
    n_time = _positive_integer(n_time, "n_time")
    if evaluation.get("functionals", ()) is None:
        del evaluation["functionals"]  # None asks for the ordinary evaluation
    if set(evaluation) & {"positions", "t_final", "orders", "external_times", "component_pair",
                          "integrate_over", "vertex_types", "functionals"}:
        raise TypeError("positions, times, diagram orders and component bindings come from the "
                        "estimators, and functionals are not supported")
    evaluation.setdefault("method", "gauss_legendre")
    for spec in (left, right):
        if max(spec.components) >= phi.n_components:
            raise ValueError("estimator component is out of range for the expansion's field")
        lo, hi = spec.window
        if (min(lo + lag for lag in spec.lags) < system.t_min
                or not all(isfinite(hi + lag) for lag in spec.lags)):
            raise ValueError("estimator leg times must be finite and at or above t_min")

    partitions = [
        p for p in _partitions(left_size + right_size, cap)
        if any(block[0] < left_size <= block[-1] for block in p)
    ]

    @cache
    def graph(rank):
        labels = tuple(f"point{i}" for i in range(rank))
        operators = tuple(
            phi(label) if phi.is_scalar else phi(f"idx{i}", label)
            for i, label in enumerate(labels)
        )
        # A block may couple fields through non-diagonal R as well as C.
        return labels, system.expand(operators, orders=orders, target="connected",
                                     diag_R=False, diag_C=False, progress=False)

    @cache
    def evaluate_block(legs):
        labels, connected = graph(len(legs))
        comps, positions, times = zip(*legs, strict=True)
        result = connected.evaluate(
            propagators, positions=dict(zip(labels, positions, strict=True)),
            t_final=max(times), external_times=dict(zip(labels, times, strict=True)),
            component_pair=comps, orders=orders, **evaluation,
        )
        # Preserve the exact binary values delivered by the moment
        # evaluator. Physical estimator units can cancel cumulant units.
        return tuple(Fraction(float(result.by_order.get(k, 0.0))) for k in orders)

    used_blocks = {block for partition in partitions for block in partition}
    contributions = [Fraction(0) for _ in orders]
    rule = _gauss_legendre_unit_rule(n_time)
    for t, s, time_weight in _time_nodes(left, right, rule):
        left_times = tuple(t + lag for lag in left.lags)
        right_times = tuple(s + lag for lag in right.lags)
        for a, b in product(left.samples, right.samples):
            weight = time_weight * Fraction(a.weight) * Fraction(b.weight)
            if weight == 0.0:
                continue
            legs = tuple(zip(left.components + right.components, a.positions + b.positions,
                             left_times + right_times, strict=True))
            values = {
                block: evaluate_block(tuple(sorted((legs[i] for i in block), key=repr)))
                for block in used_blocks
            }
            for partition in partitions:
                coefficients = values[partition[0]]
                for block in partition[1:]:
                    right_coefficients = values[block]
                    coefficients = tuple(
                        sum(coefficients[i] * right_coefficients[k - i] for i in range(k + 1))
                        for k in orders
                    )
                for k, coefficient in enumerate(coefficients):
                    contributions[k] += weight * coefficient
    try:
        rounded = tuple(map(float, contributions))
    except OverflowError as error:
        raise ValueError("estimator covariance coefficients do not fit in binary64") from error
    return EstimatorCovariance(rounded, n_time, cap)

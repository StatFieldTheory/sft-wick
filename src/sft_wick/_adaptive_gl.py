"""Per-diagram convergence control for the tensor Gauss–Legendre rule."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from functools import lru_cache, partial
from math import factorial, isfinite, ulp
from numbers import Real
from types import FunctionType
from typing import NamedTuple

import numpy as np

from ._core.causal_times import _causal_times
from ._core.eval_guards import _validate_gl_chunk_size
from ._core.gauss_legendre import DEFAULT_GL_CHUNK_SIZE, _gauss_legendre_unit_rule
from ._core.shifted_times import ShiftedBounds, ShiftedDomain, _closure, _positive_volume
from ._eval_guards import _read_integrate_over_once
from ._gl_error import _GLRoundoff
from ._rate_gl import RateGradedGL, _exponential_gap

DEFAULT_GL_TOL = 1e-4
_MAX_POINTS = 24_000_000
_ORDERS = (4, 6, 9, 13, 19, 27, 38, 54, 76, 108)


class _GLCheck(NamedTuple):
    error: float
    used: int
    checked: int


@dataclass(frozen=True)
class _AutoGL:
    tolerance: float
    report_orders: bool = False


def resolve_gl_order(n_gauss, method, gl_tol=None, *, report_orders=False):
    """Validate the public auto selector before preparing/dispatching diagrams."""
    if isinstance(n_gauss, _AutoGL):
        return n_gauss
    if isinstance(n_gauss, RateGradedGL) and method != "gauss_legendre":
        raise ValueError("RateGradedGL requires method='gauss_legendre'.")
    if not (isinstance(n_gauss, str) and n_gauss == "auto"):
        if gl_tol is not None:
            raise ValueError("gl_tol requires n_gauss='auto'.")
        return n_gauss
    if method != "gauss_legendre":
        raise ValueError("n_gauss='auto' requires method='gauss_legendre'.")
    tol = DEFAULT_GL_TOL if gl_tol is None else gl_tol
    if isinstance(tol, (bool, np.bool_)) or not isinstance(tol, Real) or not isfinite(tol) or tol <= 0:
        raise ValueError("gl_tol must be a positive finite relative tolerance.")
    return _AutoGL(float(tol), report_orders)


@lru_cache(maxsize=len(_ORDERS))
def _graded_rule(order):
    """Grade both ends of a causal interval, including its initial transient."""
    from scipy.special import betainc

    s, weights = _gauss_legendre_unit_rule(order)
    h = 1.0 - s
    upper = s * (3.0 - s * (3.0 - s))
    lower = betainc(2, 6, s)
    u = np.where(s <= 0.5, upper * lower, 1.0 - (h**3 + upper * h**6 * (1 + 6*s)))
    jacobian = 3*h**2 * lower + upper * 42*s*h**5
    return u, weights * jacobian


@lru_cache(maxsize=32)
def _panel_rule(order):
    """Composite GL with uniform interior panels and graded boundary panels."""
    panels = order // 32
    s, w = _gauss_legendre_unit_rule(order // panels)
    nodes = (np.arange(panels)[:, None] + s) / panels
    weights = np.tile(w / panels, (panels, 1))
    nodes[0] = s**3 / panels
    nodes[-1] = 1 - nodes[0, ::-1]
    weights[0] *= 3*s**2
    weights[-1] = weights[0, ::-1]
    return nodes.ravel(), weights.ravel()


@lru_cache(maxsize=1)
def _interior_rule(order):
    """Two-point GL in equal physical cells gives bounded interior node spacing."""
    x, _ = _gauss_legendre_unit_rule(2)
    return ((np.arange(order//2)[:, None] + x) * (2/order)).ravel(), np.full(order, 1/order)


def _integration_methods(*classes):
    return tuple((fn, fn.__code__) for cls in classes for name in dir(cls)
                 if type(fn := getattr(cls, name)) is FunctionType)


def _exact_candidate(integrand, cache, dimensions, fixed_times, lower, upper):
    """Check the physical source and bound the size of its analytic expansion."""
    from ._core.closed_forms import ClosedFormC
    from .evaluate import DiagramIntegrand, PropagatorCache, PropagatorModel, _GL_EXACT_METHODS
    from .workflow._propagator_identity import native_closed_form_identity

    if type(integrand) is not DiagramIntegrand or type(cache) is not PropagatorCache:
        return False
    tensor = vars(integrand).get("coupling_array")
    if (type(cache.model) is not PropagatorModel or not cache._closed_form_only
            or type(cache.c_value_fn) is not ClosedFormC or cache.c_value_fn.temporal_kind != "exponential"
            or integrand.dynamic_coupling is not None or integrand.spatial.time_lags
            or type(tensor) is not np.ndarray):
        return False
    if (_integration_methods(PropagatorCache, DiagramIntegrand) != _GL_EXACT_METHODS
            or any(type(getattr(type(obj), k, None)) is FunctionType for obj in (cache, integrand) for k in vars(obj))
            or native_closed_form_identity(cache.c_value_fn) is None):
        return False
    lower = cache.model.t_min if lower is None else lower
    spans = 1 + sum(lower < t < upper for t in set(fixed_times.values()))
    # Component assignments, ordered time regions, and exponential basis choices.
    terms = tensor.size * factorial(dimensions) * spans**dimensions
    for _, _, left, right in integrand.spatial.c_propagators:
        terms *= 16 * (len(cache.c_value_fn.gamma) if left is None or right is None else 1)
    return terms <= _MAX_POINTS


def _check_physical_clocks(bounds, *, tolerance, lags):
    """Check the projected physical intervals of this particular integration piece."""
    if isinstance(bounds, ShiftedBounds):
        if bounds.empty:
            return
        ranges = dict(zip(bounds.names, bounds.clock_ranges))
        for delayed, root, lag in lags:
            lo, hi = ranges[root]
            ranges[delayed] = lo - lag, hi - lag
    else:
        # Edges encode x[j] - x[i] <= c. Closure projects the causal
        # orderings as well as the constant limits introduced by kink cuts.
        axes = {b.var: i for i, b in enumerate(bounds, 1)}
        size = len(axes) + 1
        matrix = [[0 if i == j else float("inf") for j in range(size)] for i in range(size)]
        for b in bounds:
            i = axes[b.var]
            matrix[i][0], matrix[0][i] = -b.lo, b.hi
            for name in b.lower:
                matrix[i][axes[name]] = 0
            for name in b.upper:
                matrix[axes[name]][i] = 0
        projected = _closure(matrix)
        if not _positive_volume(projected):
            return
        ranges = {name: (-projected[i][0], projected[0][i]) for name, i in axes.items()}
    # At least four representable steps for a loose tolerance. At very tight
    # tolerances the arithmetic budget handles ordinary binary64 roundoff.
    relative_step = min(0.25, max(tolerance, 8 * np.finfo(float).eps))
    for name, (lo, hi) in ranges.items():
        if max(ulp(float(lo)), ulp(float(hi))) > relative_step * float(hi - lo):
            raise ValueError(f"automatic GL cannot resolve clock {name!r} in this integration "
                             "piece at the supplied time origin; rebase the clocks.")


class AutoGaussLegendre:
    """Add convergence-checked, endpoint-graded rules to the fixed integrator."""

    def integrate_moment_gauss_legendre(
        self, lambda_f, cache, t_min=None, direction=0, n_gauss=8,
        positions=None, integrate_over=None, external_times=None, _extra_orderings=(),
        _extra_bounds=(), gl_chunk_size=DEFAULT_GL_CHUNK_SIZE, *, gl_tol=None, **internal,
    ):
        """Integrate a diagram with a fixed rule or refine to relative `gl_tol`.

        With ``n_gauss='auto'``, return the accepted rule and its estimated
        absolute error. Fixed orders use the ordinary ungraded rule.
        """
        order = resolve_gl_order(n_gauss, "gauss_legendre", gl_tol)
        fixed = super().integrate_moment_gauss_legendre
        options = dict(t_min=t_min, direction=direction, positions=positions,
                       integrate_over=integrate_over, external_times=external_times,
                       _extra_orderings=_extra_orderings, _extra_bounds=_extra_bounds,
                       gl_chunk_size=gl_chunk_size, **internal)
        if isinstance(order, RateGradedGL):
            options["integrate_over"] = _read_integrate_over_once(integrate_over)
            swept, pins, ceiling = self._split_externals(
                options["integrate_over"], lambda_f, external_times,
            )
            start = self._admit_times(cache, t_min)
            if (
                not swept and not self._e_psi and self.spatial.time_integration_vars
                and not self.spatial.time_lags and self.dynamic_coupling is None
                and getattr(self, "_sample_times", None) is None
                and order._supported_covariance(cache)
                and order._anchored(self.spatial, pins)
            ):
                response = getattr(getattr(cache, "model", None), "R_time", None)
                latest, earliest = max(pins.values()), min(pins.values())
                decay = order._decay(response, ceiling - start, latest - earliest)
                if decay is not None:
                    if max(ulp(float(start)), ulp(float(ceiling))) * decay > 1e-10:
                        raise ValueError("RateGradedGL cannot resolve decay scales "
                                         "at the supplied time origin; rebase the clocks.")
                    graded = copy(self)
                    axis_map = partial(_exponential_gap, decay=decay)
                    object.__setattr__(graded, "_sample_times", partial(_causal_times, axis_map=axis_map))
                    fixed = super(AutoGaussLegendre, graded).integrate_moment_gauss_legendre
            return fixed(lambda_f, cache, n_gauss=order.nodes, **options)
        if not isinstance(order, _AutoGL):
            return fixed(lambda_f, cache, n_gauss=order, **options)

        gl_chunk_size = _validate_gl_chunk_size(gl_chunk_size)
        options["integrate_over"] = _read_integrate_over_once(integrate_over)
        swept, fixed_times, ceiling = self._split_externals(options["integrate_over"], lambda_f, external_times)
        dimensions = len(swept) + len(self.spatial.time_integration_vars)
        if not dimensions:
            value, _ = fixed(lambda_f, cache, n_gauss=1, **options)
            return value, _GLCheck(0.0, 0, 0) if order.report_orders else 0.0

        options["_check_gl_bounds"] = partial(
            _check_physical_clocks, tolerance=order.tolerance, lags=self.spatial.time_lags,
        )
        # Even an explicit eager fixed-rule setting must not allocate a full
        # high-order auto grid before its accuracy has been established.
        options["gl_chunk_size"] = min(gl_chunk_size or DEFAULT_GL_CHUNK_SIZE, DEFAULT_GL_CHUNK_SIZE)
        points = 0

        def reserve(size):
            nonlocal points
            if size > _MAX_POINTS - points:
                raise ValueError(f"automatic GL exceeded its budget of {_MAX_POINTS} nodes across "
                                 "kink pieces; relax gl_tol or select a different integration method.")
            points += size

        def evaluate(count, rule):
            arithmetic = _GLRoundoff()
            value, _ = fixed(lambda_f, cache, n_gauss=count, _unit_rule=rule,
                             _reserve_gl_nodes=reserve, _observe_gl_terms=arithmetic.observe, **options)
            return value, arithmetic

        confirmation = None

        def corroborate(value, budget, delta, error):
            nonlocal confirmation
            if confirmation is None:
                if (dimensions >= 3 and not (_extra_orderings or _extra_bounds or internal)
                        and _exact_candidate(self, cache, dimensions, fixed_times, t_min, ceiling)):
                    from ._exact import integrate_exact
                    try:
                        exact, _ = integrate_exact(self, lambda_f, cache, t_min, direction, positions,
                                                   options["integrate_over"], external_times)
                    except (ValueError, ArithmeticError):
                        pass
                    else:
                        confirmation = exact, 256 * np.spacing(abs(exact)), False
                if confirmation is None:
                    nodes = 512 if dimensions <= 2 else 192
                    if nodes**dimensions > _MAX_POINTS - points:
                        raise ValueError("automatic GL cannot fit its independent full-dimensional "
                                         "resolution check within its node budget.")
                    independent, accuracy = evaluate(nodes, _panel_rule if dimensions <= 2 else _interior_rule)
                    confirmation = independent, accuracy.budget(), dimensions >= 3
            independent, allowance, opaque = confirmation
            disagreement = abs(independent - value)
            # A constant background can mask an unresolved joint feature. A measured
            # contraction must account for the independent full-cube observation.
            if opaque and (delta <= allowance + budget or disagreement > error + allowance):
                return float("inf")
            return 2 * disagreement + allowance + budget

        previous = []
        for count in _ORDERS:
            if count**dimensions > _MAX_POINTS - points:
                break
            value, arithmetic = evaluate(count, _graded_rule)
            budget = arithmetic.budget()
            if len(previous) >= 2:
                coarse, middle = previous[-2:]
                delta = abs(value - middle[1])
                # Once the successive corrections contract by at least two,
                # their geometric tail is at most twice the latest correction.
                # At roundoff, zero differences do not certify exact integration.
                roundoff = budget + middle[2]
                error = 2.0 * delta + roundoff
                shrinking = delta <= 0.5 * abs(middle[1] - coarse[1]) + roundoff
                if value == middle[1] == coarse[1] == 0.0 and not arithmetic.norm:
                    tensor = self.__dict__.get("coupling_array")
                    zero_tensor = self.dynamic_coupling is None and tensor is not None and not np.any(tensor)
                    if not zero_tensor and arithmetic.count and not ShiftedDomain(
                        self.spatial, reversed(self.spatial.time_integration_vars), swept,
                        fixed_times, lambda_f, ceiling, self._admit_times(cache, t_min),
                    ).bounds().empty:
                        raise ValueError("automatic GL sampled only zeros on a potentially nonzero "
                                         "diagram; use another rule to resolve its support.")
                threshold = order.tolerance * abs(middle[1])
                if shrinking and isfinite(error) and error <= threshold:
                    if arithmetic.norm:
                        error = max(error, corroborate(middle[1], middle[2], delta, error))
                    if error <= threshold:
                        check = _GLCheck(error, middle[0], count)
                        return middle[1], check if order.report_orders else error
            previous.append((count, value, budget))
        last = previous[-1][0] if previous else 0
        raise ValueError(f"automatic GL did not converge at gl_tol={order.tolerance:g} "
                         f"within its node budget (last order {last}, {points} nodes); "
                         "relax gl_tol or select a different integration method.")

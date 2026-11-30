"""Time-convolutionless response and a perturbative covariance closure."""

from dataclasses import dataclass
from numbers import Integral
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

from ..evaluate import PropagatorModel
from ..workflow.specs import DiagonalA, ExplicitR
from .self_energy import (
    _Term,
    _bare_functions,
    _checked_line,
    _integrate_pairs,
    _real,
    _require_distinct,
)

__all__ = ["TCL", "tcl"]

_LOG_FLOAT_MAX = np.log(np.finfo(float).max)


@dataclass(frozen=True)
class _Kernels:
    local_terms: tuple[_Term, ...]
    regular_terms: tuple[_Term, ...]
    history: float
    final: float
    response: Callable
    covariance: Callable
    nodes: np.ndarray
    weights: np.ndarray
    dim: int

    def __call__(self, first, second, *, local):
        result = np.zeros((len(first), self.dim, self.dim))
        terms = self.local_terms if local else self.regular_terms
        for term in terms:
            result += _integrate_pairs(
                term, first, second, self.history, self.final, self.response,
                self.covariance, self.nodes, self.weights,
            )
        return result


@dataclass(frozen=True)
class TCL:
    """Callable response, local generator and approximate connected covariance.

    For multiple components, component axes follow any broadcast time axes.
    Each impulse uses its own starting time. The generator has no advanced
    branch and the retarded response has an identity right limit. Use
    :attr:`linear` to consume the response as a Wick ExplicitR. Re-expanding
    the original interactions on the same dressed lines requires counterterms.

    The covariance matches the retained weak-coupling orders when the bare
    kernels are resolved. Long-time covariance accuracy does not follow from
    the response accuracy.
    """

    _rates: np.ndarray
    _response_kernels: _Kernels
    _noise_kernels: _Kernels
    _model: PropagatorModel
    _initial_covariance: np.ndarray
    _rtol: float
    _atol: float

    @property
    def linear(self):
        return ExplicitR(self.response, iso_R=len(self._rates) == 1, vectorized=True)

    def _times(self, first, second):
        t, s = np.broadcast_arrays(_real(first, "time"), _real(second, "time"))
        lo, hi = self._response_kernels.history, self._response_kernels.final
        if np.any((t < lo) | (s < lo) | (t > hi) | (s > hi)):
            raise ValueError("times must be within the TCL history and horizon")
        return t.ravel(), s.ravel(), t.shape

    def _format(self, values, shape):
        dim = len(self._rates)
        return values.reshape(shape + (() if dim == 1 else (dim, dim)))

    def _correction(self, t, start):
        # In the Wick convention the inverse response is D0 + Sigma_R.
        # For local interactions Sigma_R,1 is instantaneous. Its first-order
        # dressing cancels in dR/dt @ inv(R), leaving just the direct terms.
        plan = self._response_kernels
        result = -plan(t, t, local=True)
        active = t > start
        if plan.regular_terms and np.any(active):
            end, left = t[active, None], start[active, None]
            width = end - left
            lag = width * (1 - plan.nodes)
            other = end - lag
            _require_distinct(left, other)
            _require_distinct(other, end)
            _require_distinct(other[:, :-1], other[:, 1:])
            pins = np.broadcast_to(end, other.shape)
            values = plan(pins.ravel(), other.ravel(), local=False).reshape(
                *other.shape, *result.shape[-2:],
            )
            # U(other, end) is the inverse causal bare fundamental matrix,
            # with its diagonal factors acting on the column index.
            exponents = lag[..., None] * self._rates
            if np.any(np.abs(exponents) > _LOG_FLOAT_MAX):
                raise ValueError("TCL bare backward propagation exceeds float64 range")
            inverse = np.exp(exponents)
            result[active] -= width[..., None] * np.einsum(
                "n,knij,knj->kij", plan.weights, values, inverse,
            )
        if not np.isfinite(result).all():
            raise ValueError("TCL generator is not finite")
        return result

    def generator(self, first, start):
        """Return K(first; start), with dR/d(first) = K R."""
        t, s, shape = self._times(first, start)
        if np.any(t < s):
            raise ValueError("the generator requires first >= start")
        return self._format(self._correction(t, s) - np.diag(self._rates), shape)

    def _responses(self, t, s):
        dim = len(self._rates)
        values = np.zeros((len(t), dim, dim))
        values[t == s] = np.eye(dim)
        active = np.flatnonzero(t > s)
        plan = self._response_kernels
        if not (plan.local_terms or plan.regular_terms):
            growth = -(t[active] - s[active])[:, None] * self._rates
            if np.any(growth > _LOG_FLOAT_MAX):
                raise ValueError("TCL response exceeds float64 range")
            values[active] = np.exp(growth)[..., None, :] * np.eye(dim)
            return values
        rate_differences = self._rates[:, None] - self._rates
        for indices in np.array_split(active, max(1, (len(active) + 63) // 64)):
            if not len(indices):
                continue
            start = s[indices]
            width = t[indices] - start
            shape = (len(start), dim, dim)
            # Factor out the bare drift where the change of basis is
            # well-scaled. This keeps rapidly damped untouched rows exact.
            interaction = width * np.max(np.abs(rate_differences)) < 100
            transformed_differences = np.where(
                interaction[:, None, None], rate_differences, 0,
            )
            bare = np.where(interaction[:, None], self._rates, 0)
            remaining_drift = (bare - self._rates)[:, None, :] * np.eye(dim)

            def rhs(fraction, state):
                elapsed = fraction * width
                matrix = self._correction(start + elapsed, start)
                matrix *= np.exp(elapsed[:, None, None] * transformed_differences)
                matrix += remaining_drift
                return (width[:, None, None] * (matrix @ state.reshape(shape))).ravel()

            solution = solve_ivp(
                rhs, (0, 1), np.broadcast_to(np.eye(dim), shape).ravel(),
                method="DOP853", t_eval=[1], rtol=self._rtol, atol=self._atol,
            )
            if not solution.success:
                raise RuntimeError(f"TCL response integration failed: {solution.message}")
            values[indices] = (
                np.exp(-width[:, None, None] * bare[:, :, None])
                * solution.y[:, -1].reshape(shape)
            )
        if not np.isfinite(values).all():
            raise ValueError("TCL response is not finite")
        return values

    def response(self, first, start):
        """Return the pair-anchored retarded response, R(first, start)."""
        t, s, shape = self._times(first, start)
        return self._format(self._responses(t, s), shape)

    def _response_from(self, t, times):
        unique, inverse = np.unique(np.asarray(times, dtype=float), return_inverse=True)
        return self._responses(np.full(unique.shape, t), unique)[inverse]

    def _covariance(self, t, s):
        plan = self._noise_kernels
        a, dim = plan.history, plan.dim
        initial = self._response_from(t, np.array([a]))[0]
        other = self._response_from(s, np.array([a]))[0]
        value = initial @ self._initial_covariance @ other.T
        if s == a:
            return value

        nodes, weights = plan.nodes, plan.weights
        overlap = s - a
        inner = a + overlap * nodes
        left = self._response_from(t, inner)
        right = left if t == s else self._response_from(s, inner)
        local = plan(inner, inner, local=True)
        if self._model.sigma2 is not None:
            local += np.stack([
                _real(self._model.sigma2(0.0, u, 0.0), "white noise").copy()
                for u in inner
            ]).reshape(-1, dim, dim)
        value += overlap * np.einsum(
            "n,nij->ij", weights, left @ local @ right.swapaxes(-1, -2),
        )

        def regular(u, v):
            # Evaluate the same causal-side trace on either side of the cusp.
            swap = u < v
            first, second = np.maximum(u, v), np.minimum(u, v)
            kernel = plan(first, second, local=False)
            kernel[swap] = kernel[swap].swapaxes(-1, -2)
            bare = np.stack([
                _real(self._model.kappa2(0.0, x, 0.0, y), "colored noise").copy()
                for x, y in zip(u, v)
            ])
            return kernel + bare.reshape(-1, dim, dim)

        # Split the common square at u=v and append the excess rectangle.
        square_outer = np.repeat(inner, len(nodes))
        square_inner = a + ((inner - a)[:, None] * nodes).ravel()
        square_weights = (overlap * (inner - a)[:, None] * np.outer(weights, weights)).ravel()
        kernel = regular(square_outer, square_inner)
        if np.any(kernel):
            inner_left = self._response_from(t, square_inner)
            inner_right = inner_left if t == s else self._response_from(s, square_inner)
            outer_left = np.repeat(left, len(nodes), axis=0)
            outer_right = np.repeat(right, len(nodes), axis=0)
            for blocks in (
                outer_left @ kernel @ inner_right.swapaxes(-1, -2),
                inner_left @ kernel.swapaxes(-1, -2) @ outer_right.swapaxes(-1, -2),
            ):
                value += np.einsum("n,nij->ij", square_weights, blocks)
        if t > s:
            u = s + (t - s) * nodes
            kernel = regular(np.repeat(u, len(nodes)), np.tile(inner, len(nodes)))
            if np.any(kernel):
                value += (t - s) * overlap * np.einsum(
                    "i,j,iab,ijbc,jdc->ad", weights, weights,
                    self._response_from(t, u),
                    kernel.reshape(len(nodes), len(nodes), dim, dim), right,
                )
        return value

    def covariance(self, first, second):
        """Return C = R_TCL (bare + noise self-energy) R_TCL^T plus the initial term."""
        t, s, shape = self._times(first, second)
        dim = len(self._rates)
        values = np.empty((len(t), dim, dim))
        for i, (u, v) in enumerate(zip(t, s)):
            values[i] = self._covariance(u, v) if u >= v else self._covariance(v, u).T
        if not np.isfinite(values).all():
            raise ValueError("TCL covariance is not finite")
        return self._format(values, shape)


def tcl(system, order, *, t_max, n_gauss=32, rtol=2e-11, atol=2e-13):
    """Construct a first- or second-order TCL closure from proper Wick kernels.

    This extension covers a single site (position 0), static diagonal bare
    drift, local drift vertices, Gaussian driving and a Gaussian initial law.
    The local drift tensors may mix components. Both regular and instantaneous
    self-energies are evaluated on the bare lines. Supply a finite horizon
    beyond the initial time and refine the GL rule for unresolved kernels.
    Bare propagation and its inverse in the memory integral must fit float64.
    """
    if (
        isinstance(order, (bool, np.bool_))
        or not isinstance(order, Integral)
        or order not in (1, 2)
    ):
        raise ValueError("order must be 1 or 2")
    if (
        isinstance(n_gauss, (bool, np.bool_))
        or not isinstance(n_gauss, Integral)
        or n_gauss < 1
    ):
        raise ValueError("n_gauss must be a positive integer")
    if not np.isfinite([rtol, atol]).all() or min(rtol, atol) <= 0:
        raise ValueError("rtol and atol must be finite and positive")
    if not np.isfinite(t_max) or t_max <= system.t_min:
        raise ValueError("t_max must be finite and later than the initial time")
    if (
        not isinstance(system.linear, DiagonalA)
        or callable(system.linear.gamma)
        or system.explicit_R is not None
    ):
        raise ValueError("TCL requires a static DiagonalA bare linear operator")
    initial = system.initial_state
    if (
        system.nonlocal_vertices
        or system.grouped_vertices
        or system.km_vertices
        or system.multiplicative_vertices
        or (initial is not None and initial.cumulants)
    ):
        raise ValueError("TCL requires local drift vertices and a Gaussian initial law")
    dim = system.n_components
    rates = system.linear._float_rates()
    if not np.isfinite(rates).all():
        raise ValueError("TCL requires finite bare rates")
    if np.any(-(t_max - system.t_min) * rates > _LOG_FLOAT_MAX):
        raise ValueError("TCL bare response exceeds float64 range")
    if system.linear.is_iso_R:
        rates = np.full(dim, rates[0])
    cache = system.propagators(t_max=t_max, diag_C=False, progress=False).cache
    response, covariance = _bare_functions(cache, dim)
    response = _checked_line(response, dim, False, False, "R", None)
    covariance = _checked_line(covariance, dim, False, False, "C", None)
    couplings = system.build_coupling_values()
    nodes, weights = np.polynomial.legendre.leggauss(n_gauss)
    nodes, weights = (nodes + 1) / 2, weights / 2
    physical, conjugate = system.build_fields()
    left = physical("left") if dim == 1 else physical("i", "left")
    kernels = []
    for field in (conjugate, physical):
        right = field("right") if dim == 1 else field("j", "right")
        expansion = system.expand(
            [left, right],
            list(range(1, order + 1)), target="self_energy", diag_C=False,
            routing="multiplicity", progress=False,
        )
        terms = tuple(
            _Term(term, couplings, dim) for level in expansion.orders
            for term in expansion.amputated_terms(level)
        )
        kernels.append(_Kernels(
            tuple(term for term in terms if term.amp.local),
            tuple(term for term in terms if not term.amp.local),
            system.t_min, t_max, response, covariance, nodes, weights, dim,
        ))
    c_initial = initial.covariance if initial is not None else None
    if c_initial is None:
        c_initial = np.zeros((dim, dim))
    response_kernels, noise_kernels = kernels
    return TCL(rates, response_kernels, noise_kernels, cache.model, c_initial, rtol, atol)

"""Select a diagonal drift shift for an optimised perturbation series."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import exp, expm1, fsum, hypot, isfinite, sqrt

import numpy as np
from scipy.optimize import brentq

__all__ = ["VariationalResult", "hartree_shift", "select_fac", "select_pms"]

_Coefficients = Callable[[float], Sequence[float] | Mapping[int, float]]


@dataclass(frozen=True)
class VariationalResult:
    """A real shift selected by PMS or FAC over a finite interval.

    On success shift and value hold the selected shift and the sum
    through the specified order. On refusal both are None and reason
    explains why. The roots and residual fields report the validated
    candidates and the absolute condition residual at the selected shift.
    """

    method: str
    order: int
    roots: tuple[float, ...]
    shift: float | None = None
    value: float | None = None
    residual: float | None = None
    reason: str | None = None

    @property
    def accepted(self) -> bool:
        return self.shift is not None


def _finite_real(value, name: str) -> float:
    array = np.asarray(value)
    if array.ndim != 0 or array.dtype.kind not in "iuf" or not isfinite(float(array)):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(array)


@dataclass(frozen=True)
class _HartreeShift:
    t_min: float
    strength: float
    rate: float
    positive_rate: float
    negative_rate: float

    def __call__(self, t: float) -> float:
        duration = _finite_real(t, "time") - self.t_min
        if duration < 0.0:
            raise ValueError("time precedes t_min")
        if self.strength == 0.0:
            return 0.0
        exponent = -2.0 * self.rate * duration
        return -0.5 * self.strength * expm1(exponent) / (
            self.positive_rate + self.negative_rate * exp(exponent)
        )


def _select(
    method, coefficients, condition, bracket, order,
    n_grid, shift_tol, residual_tol, agreement_rtol,
) -> VariationalResult:
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("order must be a positive integer")
    if isinstance(n_grid, bool) or not isinstance(n_grid, (int, np.integer)) or n_grid < 3:
        raise ValueError("n_grid must be an integer >= 3")
    lo, hi = (_finite_real(x, "bracket endpoint") for x in bracket)
    if not lo < hi:
        raise ValueError("bracket endpoints must be in increasing order")
    shift_tol = _finite_real(shift_tol, "shift_tol")
    residual_tol = _finite_real(residual_tol, "residual_tol")
    agreement_rtol = _finite_real(agreement_rtol, "agreement_rtol")
    if min(shift_tol, residual_tol) <= 0.0 or agreement_rtol < 0.0:
        raise ValueError("shift_tol and residual_tol must be positive and agreement_rtol non-negative")

    def residual(shift):
        return _finite_real(condition(float(shift)), f"{method} condition")

    shifts = np.linspace(lo, hi, n_grid).tolist()
    ys = [residual(x) for x in shifts]
    roots = [x for x, y in zip(shifts, ys) if y == 0.0]
    for left, right, yl, yr in zip(shifts, shifts[1:], ys, ys[1:]):
        if yl != 0.0 and yr != 0.0 and (yl > 0.0) != (yr > 0.0):
            roots.append(brentq(residual, left, right, xtol=shift_tol))

    distinct = []
    for shift in sorted(roots):
        if abs(residual(shift)) <= residual_tol and (
            not distinct or shift - distinct[-1] > shift_tol
        ):
            distinct.append(shift)
    candidates = tuple(distinct)
    if not candidates:
        return VariationalResult(method, int(order), candidates, reason="no root found in bracket")

    def partial_sum(shift):
        series = coefficients(shift)
        return fsum(_finite_real(series[k], f"order {k} coefficient") for k in range(order + 1))

    values = [partial_sum(shift) for shift in candidates]
    if max(values) - min(values) > agreement_rtol * max(abs(x) for x in values):
        return VariationalResult(method, int(order), candidates, reason="roots disagree in the observable")
    best = min(range(len(candidates)), key=lambda i: abs(candidates[i]))
    shift = candidates[best]
    return VariationalResult(method, int(order), candidates, shift, values[best], abs(residual(shift)))


def select_pms(
    coefficients: _Coefficients,
    derivative: Callable[[float], float],
    bracket: tuple[float, float],
    *,
    order: int,
    n_grid: int = 65,
    shift_tol: float = 1e-12,
    residual_tol: float = 1e-9,
    agreement_rtol: float = 0.01,
) -> VariationalResult:
    """Find a stationary point of the sum through the specified order at unit δ.

    The coefficients callable returns coefficients numbered from zero.
    The derivative callable gives the derivative of their partial sum,
    including the shift dependence of both the propagators and the
    compensating vertex. Check a sign-change bracket or an exact grid
    zero, then enforce residual_tol. When multiple roots agree to
    agreement_rtol in the observable, return the one closest to zero.

    The grid sets the resolution for locating isolated candidates.
    For narrow branches, refine the bracket or increase n_grid.
    A root of even multiplicity needs an exact zero on the grid.
    """
    return _select(
        "pms", coefficients, derivative, bracket, order,
        n_grid, shift_tol, residual_tol, agreement_rtol,
    )


def select_fac(
    coefficients: _Coefficients,
    bracket: tuple[float, float],
    *,
    order: int,
    n_grid: int = 65,
    shift_tol: float = 1e-12,
    residual_tol: float = 1e-9,
    agreement_rtol: float = 0.01,
) -> VariationalResult:
    """Find a constant shift that zeros the last coefficient at unit δ.

    The FAC condition here concerns the supplied observable. The
    hartree_shift function implements time-dependent order-one FAC
    simultaneously at all times for the scalar quartic variance.
    The root and disagreement checks are the same as for select_pms.
    """
    return _select(
        "fac", coefficients, lambda x: coefficients(x)[order], bracket, order,
        n_grid, shift_tol, residual_tol, agreement_rtol,
    )


def hartree_shift(
    gamma: float,
    g: float,
    variance_rate: float,
    *,
    t_min: float = 0.0,
) -> Callable[[float], float]:
    r"""Time-dependent order-one FAC for scalar quartic drift and white noise.

    For :math:`dX=(-\gamma X-gX^3)dt+\sqrt{\sigma^2}\,dW` starting at zero,
    the first-order variance source is :math:`2\Omega C_0-6gC_0^2`. Setting
    it to zero at every time gives :math:`\Omega=3g C_0` and
    :math:`\dot C_0=-2(\gamma+3gC_0)C_0+\sigma^2`. The returned callable
    is that trajectory's shift, with constant bare rate gamma, nonnegative
    quartic coefficient g, and nonnegative covariance per unit time.
    """
    gamma = _finite_real(gamma, "gamma")
    g = _finite_real(g, "g")
    variance_rate = _finite_real(variance_rate, "variance_rate")
    t_min = _finite_real(t_min, "t_min")
    if g < 0.0 or variance_rate < 0.0:
        raise ValueError("g and variance_rate must be non-negative")
    strength = 6.0 * (g * variance_rate)
    if not isfinite(strength):
        raise ValueError("g times variance_rate is too large")
    rate = hypot(gamma, sqrt(strength))
    if not isfinite(2.0 * rate):
        raise ValueError("linear drift exceeds the representable Hartree scale")
    # Avoid subtractive cancellation for a weakly driven unstable linear drift.
    positive_rate = strength / (rate - gamma) if gamma < 0.0 else rate + gamma
    return _HartreeShift(t_min, strength, rate, positive_rate, rate - gamma)

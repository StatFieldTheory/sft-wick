r"""Built-in closed-form C propagators.

The built-in ``C = ∫∫ R κ² R`` uses the following structure:

* diagonal, constant drift, :class:`~sft_wick.workflow.specs.DiagonalA`
  with a constant ``gamma`` (scalar or per component), so
  ``R_aa(t, s) = Θ(t − s) exp(−γ_a (t − s))``;
* separable, translation-invariant noise with any spatial envelope and an
  exponential, Gaussian, Matérn-3/2 or damped-cosine temporal kernel;
* optionally a constant white-noise impulse
  :class:`~sft_wick.workflow.specs.ConstantImpulse`.

For the exponential kernel, with ``a = 1/σ_t`` and times measured from
``t_min``,

.. math::

   C_{aa}(t_1, t_2; r) = K_x(r)\,\lambda\,\Phi(\gamma_a, a; t_1, t_2)
                         + \sigma^2_{aa}\,\Psi(\gamma_a, \gamma_a; t_1, t_2)

where, for ``t_1 ≤ t_2``, ``d = t_2 − t_1`` and
``D(p, q; T) = (e^{-pT} − e^{-qT})/(q − p)``,

.. math::

   (\gamma + a)\,\Phi = e^{-\gamma d}\frac{1 - e^{-2\gamma t_1}}{\gamma}
       - e^{-\gamma t_2} D(\gamma, a; t_1)
       + D(\gamma, a; d)\,\bigl(1 - e^{-(\gamma+a) t_1}\bigr)
       - e^{-\gamma d}\,D(2\gamma, \gamma + a; t_1),

   \Psi(\gamma_a, \gamma_b; t_1, t_2) =
       e^{-\gamma_a (t_1 - t_l) - \gamma_b (t_2 - t_l)}
       \frac{1 - e^{-(\gamma_a + \gamma_b) t_l}}{\gamma_a + \gamma_b},
       \qquad t_l = \min(t_1, t_2).

These forms use nonpositive exponential arguments and ``expm1`` at removable
singularities.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from math import factorial, isfinite
from typing import Any, Callable

import numpy as np

from .native_protocol import capture_native_protocol as _capture_native_protocol
from .stationary_c import damped_cosine_phi, gaussian_phi, matern32_phi


#: Below this ``(γ + a) t`` the closed form of ``Φ`` loses it to cancellation
#: (:func:`ou_exponential_phi`).
_PHI_SMALL_RATE = 1.0

#: Taylor coefficients of ``ψ(x) = (1 − e^{−x}) / x``.  Truncating here leaves
#: less than ``2e−19`` over ``0 ≤ x ≤ 2`` (and over its divided differences),
#: the range :func:`_phi_at_small_rates` reads.
_PSI_TAYLOR = tuple((-1.0) ** k / factorial(k + 1) for k in range(25))


# The CSE rule uses a divided difference of psi below a rate-time
# product of 0.5, where sixteen Taylor terms suffice in binary64.
_OU_CSE_TAYLOR = _PSI_TAYLOR[:16]
_OU_CSE_SMALL_ARGUMENT = 0.5
_OU_CSE_MIN_NORMAL = np.finfo(float).tiny
_OU_CSE_TINY_RATE = np.sqrt(_OU_CSE_MIN_NORMAL)


def _psi(x: np.ndarray) -> np.ndarray:
    """``(1 − e^{−x}) / x`` with ``ψ(0) = 1``; accurate for all ``x ≥ −1``."""
    x = np.asarray(x, dtype=float)
    zero = x == 0.0
    xs = np.where(zero, 1.0, x)
    return np.where(zero, 1.0, -np.expm1(-xs) / xs)


def _dexp(p: Any, q: Any, T: Any) -> np.ndarray:
    """``D(p, q; T) = (e^{−pT} − e^{−qT}) / (q − p)`` for ``p, q, T ≥ 0``.

    Equals ``T e^{−pT}`` at ``q == p``.  Near that point (``|q − p| T < 0.5``)
    the difference is formed through ``expm1`` instead of by cancellation.
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    T = np.asarray(T, dtype=float)
    if not p.shape == q.shape == T.shape:
        p, q, T = np.broadcast_arrays(p, q, T)
    x = (q - p) * T
    near = np.abs(x) < 0.5
    e_p = np.exp(-p * T)
    out = np.asarray((e_p - np.exp(-q * T)) / np.where(near, 1.0, q - p))
    if near.any():
        out[near] = T[near] * e_p[near] * _psi(x[near])
    return out


def _phi_at_small_rates(
    gamma: np.ndarray, a: np.ndarray, tl: np.ndarray, d: np.ndarray
) -> np.ndarray:
    """``Φ`` at ``t₁ = tl + d``, ``t₂ = tl`` as a sum of positive terms, for
    ``(γ + a)(tl + d) < 1``.

    The strip of the later time past ``tl`` gives
    ``D(γ, a; d) tl ψ((γ + a) tl)`` and the square gives
    ``2 e^{−γd} ∫₀^{tl} D(γ + a, 2γ; v) dv``.  With ``x₁ = (γ + a) tl`` and
    ``x₂ = 2γ tl`` that integral is ``tl²`` times minus the divided difference
    ``(ψ(x₂) − ψ(x₁)) / (x₂ − x₁)``, which has no ``0 / 0`` at ``γ = a``.  One
    Horner recurrence on the Taylor series gives ``ψ(x₁)``, and a second
    gives the divided difference from the first one's partial values.
    """
    x1 = (gamma + a) * tl
    x2 = 2.0 * gamma * tl
    psi_x1 = np.full(x1.shape, _PSI_TAYLOR[-1])
    slope = np.zeros(x1.shape)
    for coefficient in reversed(_PSI_TAYLOR[:-1]):
        slope = slope * x2 + psi_x1
        psi_x1 = psi_x1 * x1 + coefficient
    square = -2.0 * np.exp(-gamma * d) * tl * tl * slope
    return _dexp(gamma, a, d) * tl * psi_x1 + square


def _phi_closed(
    gamma: np.ndarray, a: np.ndarray, tl: np.ndarray, th: np.ndarray, d: np.ndarray
) -> np.ndarray:
    """``Φ`` from its closed form, for ``(γ + a) th ≥ 1`` (module docstring)."""
    egd = np.exp(-gamma * d)
    term = (
        egd * 2.0 * tl * _psi(2.0 * gamma * tl)
        - np.exp(-gamma * th) * _dexp(gamma, a, tl)
        + _dexp(gamma, a, d) * (-np.expm1(-(gamma + a) * tl))
        - egd * _dexp(2.0 * gamma, gamma + a, tl)
    )
    return term / (gamma + a)


def ou_exponential_phi(gamma: Any, a: Any, t1: Any, t2: Any) -> np.ndarray:
    """``Φ(γ, a; t₁, t₂) = ∫₀^{t₁}∫₀^{t₂} e^{−γ(t₁−λ₁)} e^{−a|λ₁−λ₂|} e^{−γ(t₂−λ₂)} dλ₁ dλ₂``.

    All arguments broadcast; ``gamma ≥ 0``, ``a ≥ 0``.  Zero when either
    time is ``≤ 0`` (empty domain).

    The closed form divides by ``γ + a`` a sum that cancels to ``(γ + a) t²``,
    so it loses ``1 / ((γ + a) t)`` of its digits, and is ``0 / 0`` at
    ``γ = a = 0``.  Below ``(γ + a) t = 1`` :func:`_phi_at_small_rates` holds
    instead.
    """
    gamma, a, t1, t2 = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (gamma, a, t1, t2))
    )
    tl = np.minimum(t1, t2)
    th = np.maximum(t1, t2)
    tl_pos = np.where(tl > 0, tl, 0.0)
    d = th - tl_pos
    small = (gamma + a) * th < _PHI_SMALL_RATE
    if small.all():
        out = _phi_at_small_rates(gamma, a, tl_pos, d)
    elif not small.any():
        out = _phi_closed(gamma, a, tl_pos, th, d)
    else:
        # Each path on its own elements: _psi overflows far outside the small
        # branch, and the closed form is 0 / 0 at γ = a = 0.
        large = ~small
        out = np.empty(small.shape)
        out[small] = _phi_at_small_rates(
            gamma[small], a[small], tl_pos[small], d[small]
        )
        out[large] = _phi_closed(
            gamma[large], a[large], tl_pos[large], th[large], d[large]
        )
    return np.where(tl > 0, out, 0.0)


def _ou_integrated_exp(rate: float, duration: np.ndarray) -> np.ndarray:
    """Integral of exp(-rate * u) from zero to duration, at a fixed rate."""
    if rate == 0.0:
        return duration
    return np.expm1((-rate) * duration) * (-1.0 / rate)


def _ou_cse_small_square(
    rate_min: float, rate_max: float, duration: np.ndarray,
) -> np.ndarray:
    """Two equal triangles in the square where both times are early."""
    x = rate_min * duration
    y = rate_max * duration
    value = _OU_CSE_TAYLOR[-1]
    slope = 0.0
    for coefficient in reversed(_OU_CSE_TAYLOR[:-1]):
        slope = slope * y + value
        value = value * x + coefficient
    return (-2.0 * duration * duration) * slope


def _ou_cse_square(
    rate_min: float, rate_max: float, rate_delta: float, duration: np.ndarray,
) -> np.ndarray:
    """Twice the integral of D(rate_min, rate_max; u) along the early square."""
    threshold = _OU_CSE_SMALL_ARGUMENT / rate_max
    if np.max(duration, initial=0.0) < threshold:
        return _ou_cse_small_square(rate_min, rate_max, duration)
    small = duration < threshold
    by_delta = _ou_integrated_exp(rate_delta, duration)
    if rate_min == 0.0:
        square = duration - by_delta
    else:
        exp_m1 = np.expm1((-rate_min) * duration)
        # Reuse expm1 in the integrated exponential and in the small
        # exponential correction. If expm1 rounds to -1, the discarded
        # correction is at most x exp(-x)/(1-exp(-x)) times the integrated
        # term, where x = rate_min * duration is already above 37.
        square = exp_m1 * (-1.0 / rate_min) - (1.0 + exp_m1) * by_delta
    square *= 2.0 / rate_max
    if np.any(small):
        square[small] = _ou_cse_small_square(rate_min, rate_max, duration[small])
    return square


def _ou_cse_underflow(duration: np.ndarray, min_duration: float) -> bool:
    """Check positive times where a multiplication can lose its mantissa."""
    return (
        np.min(duration, initial=np.inf) < min_duration
        and np.any((duration > 0.0) & (duration < min_duration))
    )


def _ou_exponential_phi_cse(
    gamma: float, a: float, t1: Any, t2: Any,
) -> np.ndarray:
    """OU/exponential covariance at fixed rates using a square and a strip.

    Use the dimensionless reference path when tiny rates can underflow
    before division. Each argument time is measured from the lower bound.
    """
    sum_rate = gamma + a
    twice_gamma = 2.0 * gamma
    delta_rate = abs(gamma - a)
    if sum_rate == 0 or not isfinite(max(sum_rate, twice_gamma)):
        return ou_exponential_phi(gamma, a, t1, t2)
    min_rate = min(rate for rate in (sum_rate, twice_gamma, delta_rate) if rate > 0)
    if min_rate < _OU_CSE_TINY_RATE:
        return ou_exponential_phi(gamma, a, t1, t2)

    t1 = np.asarray(t1, dtype=float)
    t2 = np.asarray(t2, dtype=float)
    early = np.asarray(np.minimum(t1, t2))
    np.maximum(early, 0.0, out=early)
    delay = np.asarray(np.maximum(t1, t2))
    delay -= early
    np.maximum(delay, 0.0, out=delay)
    min_duration = _OU_CSE_MIN_NORMAL / min_rate
    if _ou_cse_underflow(early, min_duration) or _ou_cse_underflow(delay, min_duration):
        return ou_exponential_phi(gamma, a, t1, t2)

    square = _ou_cse_square(
        min(sum_rate, twice_gamma), max(sum_rate, twice_gamma), delta_rate, early,
    )
    exp_gamma = np.exp(-gamma * delay)
    integrated_early = _ou_integrated_exp(sum_rate, early)
    if delta_rate == 0.0:
        # At equal rates this integrated delay is the delay itself.
        # Apply its damping before forming a potentially very large product.
        strip = (exp_gamma * delay) * integrated_early
        return np.asarray(exp_gamma * square + strip)
    strip = _ou_integrated_exp(delta_rate, delay) * integrated_early
    if gamma <= a:
        return np.asarray(exp_gamma * (square + strip))
    return np.asarray(exp_gamma * square + np.exp(-a * delay) * strip)


def ou_white_psi(gamma_a: Any, gamma_b: Any, t1: Any, t2: Any, *, _intensity: Any = 1.0) -> np.ndarray:
    """``Ψ = ∫₀^{min(t₁,t₂)} e^{−γ_a(t₁−τ)} e^{−γ_b(t₂−τ)} dτ`` (broadcasting)."""
    ga = np.asarray(gamma_a, dtype=float)
    gb = np.asarray(gamma_b, dtype=float)
    t1 = np.asarray(t1, dtype=float)
    t2 = np.asarray(t2, dtype=float)
    tl = np.minimum(t1, t2)
    tl_pos = np.where(tl > 0, tl, 0.0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        depth = (ga + gb) * tl_pos
        lag = ga * (t1 - tl_pos) + gb * (t2 - tl_pos)
        pref, factor = np.exp(-lag), _psi(depth)
        out = pref * tl_pos * factor
        scale, divisor = tl_pos, 1.0
        large = np.isposinf(depth)
        if np.any(large):
            # Scale the denominator and sum the rate-time products separately.
            rate = np.where(large, np.maximum(ga, gb), 1.0)
            other = np.where(large, np.minimum(ga, gb), 0.0)
            duration = np.where(large, tl_pos, 0.0)
            numerator = -np.expm1(-(rate * duration + other * duration))
            saturated = numerator / (1.0 + other / rate)
            out = np.where(large, pref * (saturated / rate), out)
            factor = np.where(large, saturated, factor)
            scale, divisor = np.where(large, 1.0, tl_pos), rate
        tiny = np.finfo(float).tiny
        scaled = (tl_pos > 0) & ((pref < tiny) | (out < tiny))
        has_scaled = np.any(scaled)
        if has_scaled:
            # A quarter decay is normal whenever the full product can survive rounding.
            decay, ed = np.frexp(np.exp(np.where(scaled, -0.25 * lag, 0.0)))
            amp, ea = np.frexp(_intensity)
            base, eb = np.frexp(scale)
            weight, ew = np.frexp(factor)
            den, er = np.frexp(divisor)
            mantissa = np.where(scaled, amp * base * weight * decay**4 / den, 0.0)
            exponent = ea + eb + ew + 4 * ed - er
    result = _intensity * np.where((tl > 0) & ~scaled, out, 0.0)
    return np.where(scaled, np.ldexp(mantissa, exponent), result) if has_scaled else np.asarray(result)


def _resolve_positions(x: Any, n: int) -> np.ndarray:
    """Broadcast shared positions into a batch, as in ``C_at_batch``."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    if arr.ndim == 1 and arr.shape[0] != n:
        return np.tile(arr[None, :], (n, 1))
    return arr


class _UnrepresentableSeparation(ValueError):
    """Finite endpoints whose Euclidean separation overflows float64."""


def _vector_length(diff, axis=None):
    """Euclidean length, retaining the usual reduction on ordinary coordinates."""
    if axis is None:
        diff = diff.ravel()
    if diff.shape[-1] == 1:
        return np.abs(diff[..., 0])
    with np.errstate(over="ignore", under="ignore"):
        length = np.linalg.norm(diff, axis=axis)
        # Squaring can overflow or lose precision throughout the subnormal range.
        unsafe = np.isinf(length) | (length < np.sqrt(diff.shape[-1] * np.finfo(float).tiny))
        if np.any(unsafe):
            if axis is None:
                return np.hypot.reduce(diff, initial=0.)
            length[unsafe] = np.hypot.reduce(diff[unsafe], axis=-1, initial=0.)
    return length


def _separation(x1: np.ndarray, x2: np.ndarray, *, batched=True) -> np.ndarray:
    # In a batch, broadcast a scalar position across its own row.
    if batched and x1.ndim != x2.ndim:
        if x1.ndim == 1:
            x1 = x1[:, None]
        if x2.ndim == 1:
            x2 = x2[:, None]
    with np.errstate(over="ignore", invalid="ignore"):
        diff = x1 - x2
        if diff.ndim == 0 or (batched and diff.ndim == 1):
            length = np.abs(diff)
        else:
            length = _vector_length(diff, -1 if batched else None)
    if np.any(np.isinf(length)):
        finite = np.isfinite(x1) & np.isfinite(x2)
        if finite.ndim > np.ndim(length):
            finite = finite.all(axis=-1 if batched else None)
        if np.any(np.isinf(length) & finite):
            raise _UnrepresentableSeparation("spatial separation of finite positions is not representable in float64")
    return length


_SWEEP_TIME_FACTORS = ContextVar("sft_wick_sweep_time_factors", default=None)


def _sweep_temporal_values(model, t1, t2):
    lookup = _SWEEP_TIME_FACTORS.get()
    return model.temporal(t1, t2) if lookup is None else lookup(model, t1, t2)


@dataclass(frozen=True)
class ClosedFormC:
    """Finite-start ``C`` for constant diagonal drift and a stationary kernel.

    The lowered parameters use tuples for a deterministic cache identity and pickling.

    Attributes:
        gamma: per-component decay rates ``(γ_0, …, γ_{N−1})``.
        lam: temporal-kernel amplitude ``λ``.
        sigma_t: temporal correlation time ``σ_t``.
        spatial: the spatial envelope ``K_x(r)``; any scalar callable.
        sigma2: white-noise amplitude matrix as nested tuples, or ``None``.
        t_min: lower time bound of the propagator integrals.
        temporal_kind: built-in temporal kernel name.
        omega: angular frequency for the damped cosine.
        ou_cse: use the fixed-rate OU formula for an exponential kernel.
    """

    gamma: tuple[float, ...]
    lam: float
    sigma_t: float
    spatial: Callable[[float], float]
    sigma2: tuple[tuple[float, ...], ...] | None = None
    t_min: float = 0.0

    #: Advertises the factorisation ``C(r; t₁, t₂) = K_x(r) · C(0; t₁, t₂)``
    #: (white noise apart) to the lazy spline cache.
    separable_translation: bool = True

    #: C is kinked on ``t₁ = t₂``, so the Gauss-Legendre and nquad
    #: integrators split the time domain there
    #: (``evaluate._c_has_diagonal_kink``). The Gaussian part is smooth;
    #: white noise and the other kernels benefit from a diagonal split.
    has_diagonal_kink: bool = True
    temporal_kind: str = "exponential"
    omega: float = 0.0
    ou_cse: bool = False

    @property
    def n_components(self) -> int:
        return len(self.gamma)

    def spatial_factor(self, r: Any) -> np.ndarray:
        """``K_x(r)`` for scalar or ``(n,)`` ``r`` (evaluated once per distinct value)."""
        r_arr = np.atleast_1d(np.asarray(r, dtype=float))
        uniq, inv = np.unique(r_arr, return_inverse=True)
        vals = np.array([float(self.spatial(float(u))) for u in uniq])
        out = vals[np.asarray(inv).reshape(r_arr.shape)]
        return out if np.ndim(r) else float(out[0])

    def temporal(self, t1: Any, t2: Any) -> np.ndarray:
        """Temporal part of C, with output shape ``t.shape + (N,)``."""
        t1s = np.asarray(t1, dtype=float) - self.t_min
        t2s = np.asarray(t2, dtype=float) - self.t_min
        if self.temporal_kind == "exponential" and self.ou_cse:
            a = 1.0 / self.sigma_t
            out = np.empty((*np.broadcast_shapes(t1s.shape, t2s.shape), self.n_components))
            for component, rate in enumerate(self.gamma):
                out[..., component] = _ou_exponential_phi_cse(rate, a, t1s, t2s)
            out *= self.lam
            return out
        t1s, t2s = t1s[..., None], t2s[..., None]
        g = np.asarray(self.gamma, dtype=float)
        if self.temporal_kind == "exponential":
            phi = ou_exponential_phi(g, 1.0 / self.sigma_t, t1s, t2s)
        elif self.temporal_kind == "gaussian":
            phi = gaussian_phi(g, g, self.sigma_t, t1s, t2s)
        elif self.temporal_kind == "matern32":
            phi = matern32_phi(g, g, 3.0 ** 0.5 / self.sigma_t, t1s, t2s)
        elif self.temporal_kind == "damped_cosine":
            phi = damped_cosine_phi(g, g, 1.0 / self.sigma_t, self.omega, t1s, t2s)
        else:
            raise ValueError(f"Unsupported temporal kernel: {self.temporal_kind!r}")
        return self.lam * phi

    def white(self, t1: Any, t2: Any) -> np.ndarray | None:
        """White-noise part ``σ²_ab Ψ(γ_a, γ_b; …)`` → ``t.shape + (N, N)``, or ``None``."""
        if self.sigma2 is None:
            return None
        t1s = np.asarray(t1, dtype=float) - self.t_min
        t2s = np.asarray(t2, dtype=float) - self.t_min
        g = np.asarray(self.gamma, dtype=float)
        return ou_white_psi(
            g[:, None], g[None, :], t1s[..., None, None], t2s[..., None, None],
            _intensity=np.asarray(self.sigma2, dtype=float),
        )

    def __call__(self, n1: Any, t1: Any, n2: Any, t2: Any) -> np.ndarray:
        t1a = np.asarray(t1, dtype=float)
        t2a = np.asarray(t2, dtype=float)
        scalar = t1a.ndim == 0 and t2a.ndim == 0
        t1v = np.atleast_1d(t1a)
        t2v = np.atleast_1d(t2a)
        n = max(t1v.shape[0], t2v.shape[0])
        t1v = np.broadcast_to(t1v, (n,))
        t2v = np.broadcast_to(t2v, (n,))
        r = _separation(_resolve_positions(n1, n), _resolve_positions(n2, n))
        N = self.n_components
        diag = self.spatial_factor(r)[:, None] * _sweep_temporal_values(self, t1v, t2v)
        C = np.zeros((n, N, N))
        idx = np.arange(N)
        C[:, idx, idx] = diag
        white = self.white(t1v, t2v)
        if white is not None:
            C = C + white
        return C[0] if scalar else C




# Preserve definitions before the lazy disk-cache identity helper is imported.

_NATIVE_CALLABLE_PROTOCOL = _capture_native_protocol(globals(), ("ClosedFormC",))

"""Positive stationary spectra compressed to finite real CARMA processes.

The temporal kernel is the stationary covariance of a stable linear SDE
driven by one real Wiener process. Its pole count is the real state
dimension, including multiplicities and both members of complex pairs.
Compression is opt-in. Empirical samples do not bound the unknown spectrum
between samples or outside the sampled band.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import cached_property, lru_cache
from math import frexp, fsum, hypot, isfinite, log, pi, sqrt

import numpy as np
from scipy.linalg import block_diag

from .._core.closed_forms import ClosedFormC
from .._eval_guards import _has_complex_values
from .._phase import binary64_rotation
from .._core.stationary_c import _lag_triangle, _psi, _psi1
from ..workflow._covariance import is_covariance
from ..workflow.specs import (
    DampedCosineTemporal, ExponentialTemporal, GaussianTemporal, Matern32Temporal,
)
from ._carma_fit import (
    aa_candidates, aa_fit, barycentric_roots, gaussian_envelope_error, positive_shift, squared_on_axis,
    rational_add, rational_product,
)

__all__ = ["CarmaTemporal", "compress_temporal", "compress_spectrum"]


@dataclass(frozen=True)
class _Mode:
    """Real transfer block with numerator residue*(s-rate)+constant."""
    rate: float
    frequency: float | Fraction
    residue: Fraction
    constant: Fraction = Fraction()
    size: int = 1

    def transfer(self):
        rate = Fraction(self.rate)
        if self.size == 1:
            return (self.residue,), (-rate, Fraction(1))
        denominator = (rate**2 + Fraction(self.frequency)**2, -2*rate, Fraction(1))
        return (self.constant - rate*self.residue, self.residue), denominator

    def exact_block(self):
        r, f = Fraction(self.rate), Fraction(self.frequency)
        c0, c1 = self.residue, self.constant
        if self.size == 1:
            return ((r,),), (1,), (c0,)
        if f == 0:
            return ((r, 1), (0, r)), (0, 1), (c1, c0)
        return ((r, -f), (f, r)), (1, 0), (c0, c1/f)


def _exact_linear_system(rows, right):
    """Gauss–Jordan elimination for the rational systems of size at most four."""
    size = len(rows)
    augmented = [row + [value] for row, value in zip(rows, right)]
    for j in range(size):
        pivot = next(i for i in range(j, size) if augmented[i][j])
        augmented[pivot], augmented[j] = augmented[j], augmented[pivot]
        divisor = augmented[j][j]
        augmented[j] = [v / divisor for v in augmented[j]]
        for i in range(size):
            if i != j and (factor := augmented[i][j]):
                augmented[i] = [v - factor*w for v, w in zip(augmented[i], augmented[j])]
    return tuple(row[-1] for row in augmented)


def _stationary_cross_block(a, b, c, d):
    """Solve A P + P C^T = -B D^T for two exact real modal blocks."""
    m, n = len(b), len(d)
    rows = [[Fraction() for _ in range(m*n)] for _ in range(m*n)]
    right = []
    for i in range(m):
        for j in range(n):
            row = rows[i*n+j]
            for k, coefficient in enumerate(a[i]):
                row[k*n+j] += coefficient
            for k, coefficient in enumerate(c[j]):
                row[i*n+k] += coefficient
            right.append(Fraction(-b[i]*d[j]))
    return _exact_linear_system(rows, right)


def _transfer(modes):
    p, q = (Fraction(),), (Fraction(1),)
    for mode in modes:
        num, den = mode.transfer()
        p = rational_add(rational_product(p, den), rational_product(q, num))
        q = rational_product(q, den)
    while len(p) > 1 and p[-1] == 0:
        p = p[:-1]
    return p, q


def _require_real(value, name):
    array = np.asarray(value)
    if _has_complex_values(array):
        raise ValueError(f"{name} must be real")
    return array


def _real_values(value, name):
    return np.asarray(_require_real(value, name), dtype=float)


def _polynomial_value(coefficients, point: Fraction) -> Fraction:
    value = Fraction()
    for coefficient in reversed(coefficients):
        value = value * point + coefficient
    return value


@dataclass(frozen=True)
class CarmaTemporal:
    """A stationary temporal kernel ready for a separable Wick covariance.

    Obtain instances through :func:`compress_temporal` or
    :func:`compress_spectrum`. ``eps_sup`` is an absolute global kernel
    error bound for the exact stored rational Gaussian transfer, zero for an analytic equivalent,
    or ``None`` for tabulated input. A tabulated fit records
    ``sample_rel_error``, its maximum absolute spectral error on the supplied
    frequency grid divided by the sample peak.
    """

    _modes: tuple[_Mode, ...]
    amplitude: float = 1.
    time_scale: float = 1.
    eps_sup: float | None = None
    sample_rel_error: float | None = None
    is_even: bool = field(default=True, init=False)

    def __post_init__(self):
        if not (isfinite(self.amplitude) and self.amplitude >= 0
                and isfinite(self.time_scale) and self.time_scale > 0):
            raise ValueError("CARMA amplitude and time scale must be finite")
        if not self._modes or any(
            not (isfinite(mode.rate) and mode.rate < 0 and isfinite(mode.frequency))
            for mode in self._modes
        ):
            raise ValueError("CARMA modes must be finite and strictly stable")

    @property
    def n_modes(self) -> int:
        return sum(mode.size for mode in self._modes)

    @property
    def has_diagonal_cusp(self) -> bool:
        return self.amplitude != 0 and self._initial_impulse != 0

    @cached_property
    def _initial_impulse(self):
        return sum((mode.residue for mode in self._modes), start=Fraction())

    def state_space(self):
        """Return fresh (A, B, H, P): drift, noise column, output and stationary covariance."""
        drift, b, h = self._physical_state
        # Put the amplitude in the readout and the time unit in the noise.
        with np.errstate(over="ignore", invalid="ignore"):
            white, readout = b / sqrt(self.time_scale), h * sqrt(self.amplitude)
        if not all(np.all(np.isfinite(value)) for value in (drift, white, readout)):
            raise ValueError("CARMA state space is outside the representable numerical range")
        return drift.copy(), white, readout, self._unit_stationary.copy()

    @cached_property
    def _exact_blocks(self):
        return tuple(mode.exact_block() for mode in self._modes)

    @cached_property
    def _physical_state(self):
        a, b, h = zip(*self._exact_blocks)
        scale = Fraction(self.time_scale)
        try:
            blocks = [np.array([[v/scale for v in row] for row in block], dtype=float) for block in a]
        except OverflowError as exc:
            raise ValueError("CARMA state space is outside the representable numerical range") from exc
        return (block_diag(*blocks),
                np.asarray([y for x in b for y in x], dtype=float),
                np.asarray([y for x in h for y in x], dtype=float))

    @cached_property
    def _physical_poles(self):
        scale = Fraction(self.time_scale)
        try:
            return tuple(complex(float(Fraction(m.rate)/scale), float(Fraction(m.frequency)/scale))
                         for m in self._modes)
        except OverflowError as exc:
            raise ValueError("CARMA poles are outside the representable numerical range") from exc

    @cached_property
    def _exact_stationary(self):
        # The covariance of separately driven modes has nonzero cross terms
        # because all blocks come from the same scalar Wiener input.
        offsets = np.cumsum([0, *(mode.size for mode in self._modes)])
        p = [[Fraction()] * self.n_modes for _ in range(self.n_modes)]
        for k, (a, b, _) in enumerate(self._exact_blocks):
            for other, (c, d, _) in enumerate(self._exact_blocks[k:], start=k):
                cross = _stationary_cross_block(a, b, c, d)
                for i in range(len(b)):
                    for j in range(len(d)):
                        row, column = offsets[k]+i, offsets[other]+j
                        p[row][column] = p[column][row] = cross[i*len(d)+j]
        return p

    @cached_property
    def _unit_stationary(self):
        p = np.array(self._exact_stationary, dtype=float)
        if not is_covariance(p):
            raise ValueError("CARMA stationary covariance could not be resolved")
        return p

    @cached_property
    def _terms(self):
        h = tuple(coefficient for _, _, output in self._exact_blocks for coefficient in output)
        initial = tuple(sum(p*v for p, v in zip(row, h)) for row in self._exact_stationary)
        terms = []
        start = 0
        for mode in self._modes:
            section = slice(start, start + mode.size)
            u, v = h[section], initial[section]
            constant = sum(a*b for a, b in zip(u, v))
            sine, slope = Fraction(), Fraction()
            if mode.frequency:
                sine = u[1]*v[0] - u[0]*v[1]
            elif mode.size == 2:
                slope = u[0]*v[1]
            terms.append((complex(mode.rate, mode.frequency),
                          complex(float(constant), -float(sine)), float(slope)))
            start += mode.size
        return tuple(terms)

    def __call__(self, lag):
        lag = _real_values(lag, "time lag")
        finite = np.isfinite(lag)
        value = np.where(np.isnan(lag), np.nan, 0.)
        if self.amplitude != 0. and finite.any():
            age = np.abs(lag[finite])
            age_part, age_power = np.frexp(age)
            scale, scale_power = frexp(self.time_scale)
            total = _CovarianceSum(age, self.amplitude)
            rows = slice(None)
            with np.errstate(over="ignore", under="ignore"):
                for (pole, coefficient, slope), mode in zip(self._terms, self._modes):
                    decay, decay_power = frexp(-pole.real)
                    damping = np.ldexp(
                        age_part * decay / scale, age_power + decay_power - scale_power,
                    )
                    if mode.frequency:
                        carrier = Fraction(mode.frequency) / Fraction(self.time_scale)
                        rotation = _carrier_rotation(
                            carrier, age, age, 0., damping < _DAMPING_LIMIT, reduce=binary64_rotation,
                        )
                        total.add(rows, rotation.real, damping, None, (coefficient.real,), ())
                        total.add(rows, rotation.imag, damping, None, (-coefficient.imag,), ())
                    else:
                        total.add(rows, 1., damping, None, (coefficient.real,), ())
                    if slope:
                        total.add(rows, 1., damping, None, (slope, age), (self.time_scale,))
                value[finite] = total.value()
        if np.any(finite & ~np.isfinite(value)):
            raise ValueError("CARMA kernel is outside the representable numerical range")
        return float(value) if lag.ndim == 0 else value

    @cached_property
    def _density_polynomials(self):
        return tuple(squared_on_axis(values) for values in _transfer(self._modes))

    def _density_high_range(self, frequency):
        # Expanded coefficients can cancel by hundreds of digits near a
        # high-frequency resonance, even though the density is finite.
        # Exact evaluation also preserves the relative degree in the tail.
        p, q = self._density_polynomials
        scale = Fraction(self.time_scale)
        argument = (Fraction(float(frequency)) * scale)**2
        denominator = _polynomial_value(q, argument)
        numerator = _polynomial_value(p, argument)
        if denominator <= 0 or numerator < 0:
            raise ValueError("CARMA spectrum is numerically unresolved")
        try:
            return float(Fraction(self.amplitude) * scale * numerator / denominator)
        except OverflowError as exc:
            raise ValueError("CARMA spectral density is outside the representable numerical range") from exc

    @cached_property
    def _spectral_carriers(self):
        scale = Fraction(self.time_scale)
        carriers = []
        for mode in self._modes:
            carrier = Fraction(mode.frequency)
            try:
                center = float(carrier / scale)
            except OverflowError:
                # No float carrier exists in these units. Use exact
                # transfer evaluation if this block is queried.
                return None
            carriers.append((center, float(Fraction(center)*scale - carrier)))
        return tuple(carriers)

    def spectrum(self, frequency):
        """Two-sided PSD for an angular frequency, with k(0) = integral S / (2*pi)."""
        omega = _real_values(frequency, "angular frequency")
        scalar = omega.ndim == 0
        omega = np.atleast_1d(omega)
        finite = np.isfinite(omega)
        density = np.zeros_like(omega)
        if self.amplitude:
            carriers = self._spectral_carriers
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                scaled = abs(omega) * self.time_scale
                regular = finite & (scaled <= 1e6) & (carriers is not None)
                source = 1j * scaled[regular]
                physical = abs(omega[regular])
                transfer = np.zeros_like(source)
                for mode, (center, correction) in zip(self._modes, carriers or ()):
                    relative = source - mode.rate
                    if mode.size == 1:
                        transfer += float(mode.residue) / relative
                    elif mode.frequency == 0:
                        transfer += (float(mode.residue) + float(mode.constant) / relative) / relative
                    else:
                        # Factor the pole pair. Subtract near the carrier in
                        # physical units before scaling, retaining the low
                        # part for carriers rounded by the coordinate change.
                        detuning = (physical - center)*self.time_scale + correction
                        near = -mode.rate + 1j*detuning
                        far = relative + 1j*float(mode.frequency)
                        transfer += (
                            float(mode.residue) + float(mode.constant) / relative
                        ) * (relative / far) / near
                a, a_exp = frexp(self.amplitude)
                scale, scale_exp = frexp(self.time_scale)
                modulus = abs(transfer)
                mantissa, exponent = np.frexp(modulus)
                density[regular] = np.ldexp(a*scale*mantissa**2, a_exp+scale_exp+2*exponent)
            exceptional = finite & ~regular
            exceptional[regular] = ((modulus <= np.finfo(float).tiny)
                                    | ~np.isfinite(density[regular]))
            for i in np.flatnonzero(exceptional):
                value = self._density_high_range(omega.flat[i])
                if not isfinite(value):
                    raise ValueError("CARMA spectral density is outside the representable numerical range")
                density.flat[i] = value
        density[np.isnan(omega)] = np.nan
        return float(density[0]) if scalar else density

    def odd_derivative_jumps(self, count=3) -> tuple[float, ...]:
        """Jumps of the first count odd derivatives across equal time."""
        if count < 0:
            raise ValueError("count must be nonnegative")
        if count == 0:
            return ()
        first = -float(self._initial_impulse)**2 * self.amplitude / self.time_scale
        higher = [
            2. * self.amplitude / self.time_scale**k
            * fsum((c*p**k + k*d*p**(k-1)).real for p, c, d in self._terms)
            for k in range(3, 2*count, 2)
        ]
        return (first, *higher)

    def covariance(self, gamma, spatial, *, t_min=0., sigma2=None):
        """Finite-start C callable for nonnegative diagonal drift and optional constant white noise."""
        rates = np.atleast_1d(_real_values(gamma, "diagonal damping"))
        _require_real(t_min, "t_min")
        if not isfinite(t_min):
            raise ValueError("CARMA covariance requires finite t_min")
        if rates.ndim != 1 or not rates.size or not np.all(np.isfinite(rates) & (rates >= 0)):
            raise ValueError("CARMA covariance requires finite nonnegative diagonal rates")
        if sigma2 is not None:
            impulse = _real_values(sigma2, "white covariance")
            if impulse.ndim == 0:
                impulse = np.eye(rates.size) * impulse
            if (impulse.shape != (rates.size, rates.size) or not np.array_equal(impulse, impulse.T)
                    or not is_covariance(impulse)):
                raise ValueError("white covariance must be finite, symmetric, positive and match the drift")
            sigma2 = tuple(tuple(row) for row in impulse)
        return _CarmaCovariance(
            gamma=tuple(rates), lam=self.amplitude, sigma_t=self.time_scale,
            spatial=spatial, sigma2=sigma2, t_min=float(t_min), kernel=self,
            # Even a zero first jump leaves higher odd jumps at the diagonal.
            has_diagonal_kink=True, temporal_kind="carma",
        )


class _CovarianceSum:
    """Per-sample sum with an unbounded binary exponent until restoration."""

    def __init__(self, times, amplitude):
        self.fraction = np.zeros_like(times)
        self.exponent = np.zeros_like(times, dtype=int)
        self.amplitude = amplitude

    def add(self, where, shape, damping, phase, factors, divisors):
        # Keep attenuation in the exponent. It can be too small on its own
        # even when multiplied by a representable covariance amplitude.
        # An offset of 10000 cannot be recovered by the finite factors used here.
        visible = damping < _DAMPING_LIMIT
        damping = np.where(visible, damping, 0.)
        power = -np.floor(damping / np.log(2.)).astype(int)
        hi, lo = 0.6931471803691238, 1.9082149292705877e-10
        remainder = (damping + power * hi) + power * lo
        rotation = phase if phase is not None else 1.
        value = np.where(visible, np.real(shape * rotation), 0.) * np.exp(-remainder)
        fraction, exponent = np.frexp(value)
        exponent = exponent + power
        for factor in (*factors, self.amplitude):
            part, shift = np.frexp(factor)
            fraction *= part
            exponent += shift
        for divisor in divisors:
            part, shift = np.frexp(divisor)
            fraction /= part
            exponent -= shift

        previous, previous_power = self.fraction[where], self.exponent[where]
        common = np.where(previous == 0, exponent, np.where(
            fraction == 0, previous_power, np.maximum(previous_power, exponent),
        ))
        subtotal = np.ldexp(previous, previous_power - common) + np.ldexp(fraction, exponent - common)
        self.fraction[where], shift = np.frexp(subtotal)
        self.exponent[where] = common + shift

    def value(self):
        return np.ldexp(self.fraction, self.exponent)


def _complex_parts(real, imag):
    value = np.empty(np.broadcast_shapes(np.shape(real), np.shape(imag)), dtype=complex)
    value.real, value.imag = real, imag
    return value


_DAMPING_LIMIT = 10000.
_STRIP_DIRECT_PHASE_LIMIT = 256.
_QUADRANT_PHASE = pi / 2


def _exact_rotation(angle):
    try:
        float(angle)
    except OverflowError as exc:
        raise ValueError("CARMA covariance phase is outside the representable numerical range") from exc
    return binary64_rotation(angle)


def _carrier_rotation(carrier, elapsed, end, start, active, *, reduce=_exact_rotation):
    """Rotation from two binary64 time labels, without rounding high angles."""
    try:
        approximate_carrier = float(carrier)
    except OverflowError:
        approximate_carrier = np.inf
    with np.errstate(over="ignore", invalid="ignore"):
        estimate = approximate_carrier * elapsed
    regular = active & (abs(estimate) < _STRIP_DIRECT_PHASE_LIMIT)
    rotation = np.ones(elapsed.shape, dtype=complex)
    rotation[regular] = np.exp(1j*estimate[regular])
    # Carrier conversion, time subtraction and multiplication can move
    # a rounded phase by a few ulps. Near an axis either trigonometric
    # component may amplify this error. Retain the exact input labels
    # when that component could retain fewer than about 40 accurate bits.
    smallest = np.minimum(abs(rotation.real), abs(rotation.imag))
    sensitive = smallest < np.ldexp(abs(estimate), -10)
    precise = active & (~regular | sensitive)
    start = np.broadcast_to(start, elapsed.shape)
    for i in np.flatnonzero(precise):
        angle = carrier*(Fraction(float(end[i])) - Fraction(float(start[i])))
        rotation[i] = reduce(angle)
    return rotation


def _modal_strip(total, admitted, u, gap, gamma, decay, constant, slope, width, gap_rotation):
    """Integrate the lags below the observation-time separation."""
    y = (gamma*u)*2.
    # I(2*gamma, u) = u*psi(y). For large y, keep the reciprocal rate
    # outside the shape, where it can be combined with the other scales.
    long = y >= 1.
    overlap = np.where(long, -.5*np.expm1(-y), _psi(y))
    span = np.where(long, 1., u)
    rate = np.where(long, gamma, 1.)
    reverse = gamma > decay.real
    delta = _complex_parts(abs(decay.real - gamma), np.where(reverse, -decay.imag, decay.imag))
    damping = np.minimum(gamma, decay.real)*gap
    phase = np.where(reverse, gap_rotation, 1.) if gap_rotation is not None else None
    real = delta.real*gap
    imag = delta.imag*gap
    regular = admitted & (gap > 0.) & (real < 2.**120) & (abs(imag) < _STRIP_DIRECT_PHASE_LIMIT)
    wide = admitted & (gap > 0.) & ~regular
    for where, resolved in ((regular, True), (wide, False)):
        if not np.any(where):
            continue
        if resolved:
            argument = _complex_parts(real[where], imag[where])
            mean = _psi(argument)
            moment = _psi1(argument) if slope else None
            if slope:
                moment = np.where(reverse[where], mean - moment, moment)
            measure, reciprocal = gap[where], np.ones_like(mean.real)
        else:
            reciprocal = np.maximum(delta.real[where], abs(delta.imag[where]))
            mean = 1./(delta[where]/reciprocal)
            measure = np.ones_like(mean.real)
        scales = (overlap[where], span[where], measure)
        divisors = (rate[where], reciprocal)
        angle = phase[where] if phase is not None else None
        total.add(where, constant*mean, damping[where], angle, scales, divisors)
        if not resolved:
            # Separate the endpoint term. Even when its attenuation is
            # small, it can be the leading real part of an oscillatory mode.
            far_angle = np.where(reverse[where], 1., gap_rotation[where]) if gap_rotation is not None else None
            total.add(where, -constant*mean, damping[where]+real[where], far_angle, scales, divisors)
        if slope:
            if resolved:
                total.add(where, moment, damping[where], None,
                          (*scales, slope, gap[where]), (*divisors, width))
            else:
                # Here the pole is real and the far endpoint is negligible.
                # Reverse the first moment as d*M0 - M1, retaining both.
                direction = np.where(reverse[where], -1., 1.)
                total.add(where, direction*mean**2, damping[where], None,
                          (*scales, slope), (*divisors, width, reciprocal))
                total.add(where, reverse[where]*mean, damping[where], None,
                          (*scales, slope, gap[where]), (*divisors, width))


def _modal_triangles(total, admitted, u, gap, gamma, decay, constant, slope, width, gap_rotation):
    """Integrate the remaining lag triangles with their separate offsets."""
    ga_u = gamma*u
    y = 2.*ga_u
    real, imag = ga_u + decay.real*u, decay.imag*u
    steady = admitted & (y >= 128.)
    narrow = admitted & ~steady & (np.maximum(real, abs(imag)) >= 2.**120)
    regular = admitted & ~(steady | narrow)
    for where, region in ((regular, "regular"), (steady, "steady"), (narrow, "narrow")):
        if not np.any(where):
            continue
        duration, separation = u[where], gap[where]
        if region == "regular":
            zero, first = _lag_triangle(_complex_parts(real[where], imag[where]), y[where], bool(slope))
            measures, rates = (duration, duration), ()
            moment_measure, moment_rates = (duration,), ()
        else:
            g = gamma[where]
            rate = np.maximum(g, max(decay.real, abs(decay.imag)))
            zero = 1./_complex_parts(g/rate + decay.real/rate, decay.imag/rate)
            # For b*u large, Re(a)*u >= b*u/2. The quadrant tail is then
            # below binary64 accuracy. When just |a|*u is huge, integrate
            # the short lag direction first, retaining the finite b panel.
            measures, rates = ((.5,), (rate, g)) if region == "steady" else (
                (duration, _psi(y[where])), (rate,),
            )
            first = zero**2 if slope else None
            moment_measure, moment_rates = (), (rate,)
        for shifted in (True, False):
            damping = (decay.real if shifted else gamma[where])*separation
            phase = gap_rotation[where] if shifted and gap_rotation is not None else None
            total.add(where, constant*zero, damping, phase, measures, rates)
            if region == "narrow":
                # The exact constant triangle is (I(b,u)-D(b,a;u))/a.
                # Keep D even when it is small compared with I: for a
                # nearly imaginary pole it can supply the leading real part.
                scale = rate
                difference = _complex_parts((decay.real-gamma[where])/scale, decay.imag/scale)
                boundary = constant*zero/difference
                total.add(where, -boundary, damping+y[where], phase, (), (scale, scale))
                angle = np.where(damping+real[where] < _DAMPING_LIMIT, -imag[where], 0.)
                rotation = np.exp(1j*angle)*(1. if phase is None else phase)
                total.add(where, boundary, damping+real[where], rotation, (), (scale, scale))
            if slope:
                total.add(where, first, damping, phase,
                          (*measures, *moment_measure, slope), (*rates, *moment_rates, width))
                if shifted:
                    total.add(where, zero, damping, phase, (*measures, slope, separation), (*rates, width))


def _phase_real_minus_one(rotation):
    """Evaluate cos(angle)-1 without losing the small value near zero."""
    cosine, sine = rotation.real, rotation.imag
    return np.divide(-sine*sine, 1.+cosine, out=cosine-1., where=cosine > 0.)


def _unit_exp_minus_one(damping, rotation):
    """Evaluate exp(-damping)*rotation - 1 with its small real part."""
    return _complex_parts(
        _phase_real_minus_one(rotation) + np.expm1(-damping)*rotation.real,
        np.exp(-damping)*rotation.imag,
    )


def _response_terms(t, rotation, gamma, decay):
    """Represent exp(-gamma*t) - exp(-decay*t) as scaled terms."""
    delta = abs(decay - gamma)*t
    close = delta <= log(2.)
    q_faster = decay >= gamma
    correction = np.expm1(-delta)
    difference = _complex_parts(
        -_phase_real_minus_one(rotation) + correction*np.where(q_faster, -rotation.real, 1.),
        -rotation.imag*np.where(q_faster, np.exp(-delta), 1.),
    )
    return (
        (np.where(close, difference, 1.), np.where(close, np.minimum(gamma, decay), gamma)*t),
        (np.where(close, 0., -rotation), decay*t),
    )


def _real_oscillatory_mode(total, where, age, gap, gamma, decay, coefficient, carrier,
                           origin, early, late, gap_rotation):
    """Finite response of a stationary complex OU mode with real amplitude."""
    u, d, g = age[where], gap[where], gamma[where]
    s, t = early[where], late[where]
    x, w = decay.real, decay.imag
    scale = np.maximum(abs(w), g)
    rate = _complex_parts(g/scale+x/scale, w/scale)
    pole_difference = _complex_parts((x-g)/scale, w/scale)
    denominator = abs(pole_difference)**2
    rows = np.flatnonzero(where)

    t_age = t - origin
    early_rotation = _carrier_rotation(carrier, u, s, origin, x*u < _DAMPING_LIMIT)
    late_rotation = _carrier_rotation(carrier, t_age, t, origin, x*t_age < _DAMPING_LIMIT)

    # F(t) is the response to the stationary OU initial value. Its
    # numerator is a difference of rotations, small near a full period.
    # Compute F(t) conj(F(s)) before projecting either factor to the real axis.
    for first, first_damping in _response_terms(t_age, late_rotation, g, x):
        for second, second_damping in _response_terms(u, early_rotation, g, x):
            active = (first != 0.) & (second != 0.)
            if not np.any(active):
                continue
            a, b = first[active], second[active]
            a_scale, b_scale = np.maximum(abs(a.real), abs(a.imag)), np.maximum(abs(b.real), abs(b.imag))
            a = _complex_parts(a.real/a_scale, a.imag/a_scale)
            b = _complex_parts(b.real/b_scale, b.imag/b_scale)
            total.add(rows[active], a*b.conj(), first_damping[active]+second_damping[active],
                      None, (coefficient, a_scale, b_scale),
                      (scale[active], scale[active], denominator[active]))

    # The remaining covariance is 2*x times the overlap of the two
    # responses to innovations. For I(z,u)=integral exp(-z*v) dv, its
    # numerator is E_g(d)[I(2g,u)-I(conj(q)+g,u)] plus
    # E_q(d)[I(2x,u)-I(q+g,u)]. Factor rate and time scales throughout.
    small = scale*u < .5
    large = ~small
    innovation = 2.*x
    for b, a, difference, rotation, attenuation, phase in (
        (g, rate.conj(), pole_difference.conj(), early_rotation.conj(), g*d, None),
        (np.full_like(u, x), rate, -pole_difference.conj(), early_rotation, x*d, gap_rotation[where]),
    ):
        if np.any(small):
            # The divided difference of I is a positive-area triangle
            # integral, evaluated without subtracting similar overlaps.
            q0, _ = _lag_triangle(a[small]*(scale[small]*u[small]), 2.*(b[small]*u[small]), False)
            total.add(rows[small], q0*difference[small], attenuation[small],
                      phase[small] if phase is not None else None,
                      (coefficient, innovation, u[small], u[small]),
                      (scale[small], denominator[small]))
        if np.any(large):
            b_age = 2.*(b[large]*u[large])
            long = b_age >= 1.
            overlap = np.where(long, -.5*np.expm1(-b_age), _psi(b_age))
            measure = np.where(long, 1., u[large])
            divisor = np.where(long, b[large], 1.)
            scales = (scale[large], scale[large], denominator[large])
            phase = phase[large] if phase is not None else None
            total.add(rows[large], overlap, attenuation[large], phase,
                      (coefficient, innovation, measure), (*scales, divisor))
            decay_age = g[large]*u[large] + x*u[large]
            remaining = _unit_exp_minus_one(decay_age, rotation[large])/a[large]
            total.add(rows[large], remaining, attenuation[large], phase,
                      (coefficient, innovation), (*scales, scale[large]))


def _sine_oscillatory_mode(total, where, age, gap, gamma, decay, coefficient, carrier,
                           origin, early, gap_rotation):
    """Combine strip and triangles for an imaginary modal amplitude."""
    constant = 1j*coefficient
    u, d, g = age[where], gap[where], gamma[where]
    left = early[where]
    x, w = decay.real, decay.imag
    scale = np.maximum(abs(w), g)
    q, drift = _complex_parts(x/scale, w/scale), g/scale
    denominator = (q - drift)*(q + drift)
    inverse = 1./denominator
    y = 2.*(g*u)
    long = y >= 1.
    overlap = np.where(long, -np.expm1(-y), 2.*_psi(y))
    measure = np.where(long, 1., u)
    rate = np.where(long, g, 1.)
    damping_g, damping_q = g*d, x*d
    phase_q = gap_rotation[where]

    # With a=q+g, r=q-g and I_b=integral exp(-2 g v), the leading
    # terms after cancellation are 2 I_b (q E_g(d) - g E_q(d))/(a r).
    # Separate Re(q/(a r)): it may be order x/omega**2 even for an
    # order-one complex scaled denominator.
    den_norm = abs(denominator)**2
    modal_norm = q.real**2 + q.imag**2
    shape = coefficient*(modal_norm + drift**2)/den_norm
    total.add(where, shape, damping_g, None, (overlap, measure, w), (rate, scale, scale))
    total.add(where, -constant*inverse, damping_q, phase_q,
              (overlap, measure, g), (rate, scale, scale))

    # The boundary is (E_a(u)-E_b(u)) (E_g(d)+E_q(d))/(a r).
    # Use the less damped exponential as the reference, retaining the
    # small components of its relative rotation without taking an angle.
    reverse = x < g
    real_delta = abs(x-g)*u
    phase_a = _carrier_rotation(carrier, u, left, origin, (g*u)+(x*u) < _DAMPING_LIMIT)
    relative_phase = np.where(reverse, np.conj(phase_a), phase_a)
    change = _unit_exp_minus_one(real_delta, relative_phase)
    damping = np.where(reverse, (x*u)+(g*u), y)
    change = np.where(reverse, -change*phase_a, change)*constant*inverse

    # Combine endpoints within a factor two before taking their real
    # projection. Near a half-period, use 1+cos = sin²/(1-cos).
    # For disparate attenuation keep the smaller endpoint's own exponent.
    gap_delta = abs(g-x)*d
    close = gap_delta <= log(2.)
    grouped = where.copy()
    grouped[where] = close
    difference = np.expm1(-gap_delta[close])
    q_faster = ~reverse[close]
    rotation = phase_q[close]
    gap_sum = _complex_parts(
        -_phase_real_minus_one(-rotation) + difference*np.where(q_faster, rotation.real, 1.),
        rotation.imag*np.where(q_faster, np.exp(-gap_delta[close]), 1.),
    )
    damp = damping[close] + np.minimum(damping_g[close], damping_q[close])
    total.add(grouped, change[close]*gap_sum, damp, None, (), (scale[close], scale[close]))

    separate = ~close
    scales = (scale[separate], scale[separate])
    total.add(where & ~grouped, change[separate], (damping+damping_g)[separate], None, (), scales)
    total.add(where & ~grouped, change[separate], (damping+damping_q)[separate],
              phase_q[separate], (), scales)


@dataclass(frozen=True)
class _CarmaCovariance(ClosedFormC):
    kernel: CarmaTemporal | None = None

    def __call__(self, n1, t1, n2, t2):
        with np.errstate(over="ignore", invalid="ignore"):
            result = super().__call__(
                n1, _real_values(t1, "left time"), n2, _real_values(t2, "right time"),
            )
        if not np.all(np.isfinite(result)):
            raise ValueError("CARMA covariance is outside the representable numerical range")
        return result

    def temporal(self, t1, t2):
        assert self.kernel is not None
        left, right, gamma = np.broadcast_arrays(
            _real_values(t1, "left time")[..., None],
            _real_values(t2, "right time")[..., None],
            np.asarray(self.gamma, dtype=float),
        )
        t1, t2 = left - self.t_min, right - self.t_min
        if not np.all(np.isfinite(t1) & np.isfinite(t2)):
            raise ValueError("CARMA covariance requires finite time intervals")
        live = (t1 > 0) & (t2 > 0)
        out = np.zeros_like(t1)
        if not np.any(live) or self.lam == 0:
            return out
        a, b, g = left[live], right[live], gamma[live]
        early, late = np.minimum(a, b), np.maximum(a, b)
        age, gap = early - self.t_min, late - early
        total = _CovarianceSum(age, self.lam)
        for (_, c, d), pole, mode in zip(self.kernel._terms, self.kernel._physical_poles, self.kernel._modes):
            decay = -pole
            carrier = Fraction(mode.frequency)/Fraction(self.sigma_t) if decay.imag else None
            gap_rotation = (
                _carrier_rotation(carrier, gap, late, early, decay.real*gap < _DAMPING_LIMIT)
                if carrier is not None else None
            )
            angular = abs(decay.imag)
            oscillates = (angular/2. > decay.real) & (
                angular*np.maximum(age, gap) >= _QUADRANT_PHASE
            )
            if np.any(oscillates):
                if c.real:
                    _real_oscillatory_mode(total, oscillates, age, gap, g, decay, c.real, carrier,
                                           self.t_min, early, late, gap_rotation)
                if c.imag:
                    _sine_oscillatory_mode(total, oscillates, age, gap, g, decay, c.imag, carrier,
                                           self.t_min, early, gap_rotation)
            if np.any(~oscillates):
                _modal_strip(total, ~oscillates, age, gap, g, decay, c, d, self.sigma_t, gap_rotation)
                _modal_triangles(total, ~oscillates, age, gap, g, decay, c, d, self.sigma_t, gap_rotation)
        out[live] = total.value()
        if not np.all(np.isfinite(out)):
            raise ValueError("CARMA covariance is outside the representable numerical range")
        return out


def _stable_roots(compact, scale):
    z = np.asarray(compact, dtype=complex)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        axis_roots = scale * np.sqrt(-z / (1-z))
    stable = np.where(axis_roots.real < 0, axis_roots, -axis_roots)
    if not np.all(np.isfinite(stable) & (stable.real < 0)):
        raise ValueError("spectral factor has an unresolved boundary root")
    return stable


def _mode_from_residue(pole, residue):
    if pole.imag == 0:
        return _Mode(float(pole.real), 0., Fraction(float(residue.real)))
    return _Mode(
        float(pole.real), float(pole.imag), Fraction(float(2*residue.real)),
        Fraction(float(-2*pole.imag*residue.imag)), 2,
    )


def _spectral_factor(sites, values, weights, scale, envelope):
    shift = positive_shift(sites, values, weights)
    values = values + shift
    poles = _stable_roots(barycentric_roots(sites, weights), scale)
    zeros = _stable_roots(barycentric_roots(sites, weights*values), scale)
    if len(zeros) != len(poles):
        raise ValueError("spectral fit has an unresolved pole or zero at infinity")
    if any(min((abs(pole+scale), *abs(pole-np.delete(poles, i))))
           <= 1e-10 * scale for i, pole in enumerate(poles)):
        raise ValueError("spectral fit has unresolved or repeated noncanonical poles")
    # Match the positive value at zero. This normalization also absorbs
    # any global real sign in the factors of H(s).
    value0 = (weights @ (values/sites)) / (weights @ (1/sites)) if 0. not in sites else values[sites == 0.][0]
    gain = sqrt(float(value0)) * abs(np.prod(poles) / np.prod(zeros)) * scale**envelope
    residues = [
        gain * np.prod(pole-zeros) / ((pole+scale)**envelope * np.prod(pole-np.delete(poles, i)))
        for i, pole in enumerate(poles)
    ]
    modes = [_mode_from_residue(pole, residue)
             for pole, residue in zip(poles, residues) if pole.imag >= 0]
    repeated = gain * np.prod(-scale-zeros) / np.prod(-scale-poles)
    if envelope == 2:
        # Relative degree at least two implies cancellation of all simple
        # inverse-s terms. Record the dependent coefficient exactly.
        simple = -sum((mode.residue for mode in modes), start=Fraction())
        modes.append(_Mode(-scale, 0., simple, Fraction(float(repeated.real)), 2))
    else:
        modes.append(_Mode(-scale, 0., Fraction(float(repeated.real))))
    if sum(mode.size for mode in modes) != len(poles) + envelope:
        raise ValueError("spectral factor does not have resolved conjugate poles")
    return tuple(modes)


def _recover_second_order(frequency, density, scale, zero_cusp):
    """Recover the canonical degree-two families before numerical pole splitting."""
    with np.errstate(over="ignore"):
        x = (frequency / scale)**2
    active = x <= 16.
    if np.sum(active) < 8:
        return None
    # Fit (c x + d)/(x² + a x + b) on a frequency scale of order one.
    xx, yy = x[active], density[active]
    peak = np.max(density)
    target = yy / peak
    weights = (1+xx)**-2
    design = np.column_stack((xx, np.ones_like(xx), -target*xx, -target))
    c, d, a, b = np.linalg.lstsq(design * weights[:, None],
                                 target * xx**2 * weights, rcond=None)[0]
    if not (b > 0 and d > 0):
        return None
    root = sqrt(b)
    relative = 2e-11
    if (abs(c) <= relative*abs(d) and a > 0
            and abs(a-2*root) <= relative*root):
        decay = sqrt(root)
        candidate = Matern32Temporal(lam=d*peak*scale/(4*decay**3),
                                     sigma_t=sqrt(3)/(scale*decay))
    elif (not zero_cusp and c > 0 and abs(d-c*root) <= relative*d
          and -2*root < a < 2*root):
        decay = sqrt(0.5*root + 0.25*a)
        omega = sqrt(0.5*root - 0.25*a)
        candidate = DampedCosineTemporal(lam=c*peak*scale/(2*decay),
                                         sigma_t=1/(scale*decay), omega=scale*omega)
    else:
        return None
    fitted = compress_temporal(candidate, max_modes=2)
    mismatch = np.max(abs(fitted.spectrum(frequency)-density))
    if mismatch <= 5e-13 * peak:
        # Claims about the continuum require a known analytic target.
        return CarmaTemporal(fitted._modes, fitted.amplitude, fitted.time_scale)
    return None


def _recover_ou(frequency, density):
    """Recover an exact single Lorentzian independently of the fit scale."""
    dc = float(density[0])
    indices = np.flatnonzero((frequency > 0) & (density > 0) & (density < dc))
    if not len(indices):
        return None
    sample = indices[np.argmin(abs(density[indices] / dc - .5))]
    width = sqrt(dc - density[sample]) / sqrt(density[sample]) / float(frequency[sample])
    if not (isfinite(width) and width > 0):
        return None
    amplitude = (.5*dc) / width
    if not (isfinite(amplitude) and amplitude > 0):
        return None
    fitted = compress_temporal(ExponentialTemporal(amplitude, width), max_modes=1)
    if np.max(abs(fitted.spectrum(frequency) - density)) <= 5e-13:
        return replace(fitted, eps_sup=None)
    return None


def _sample_relative_error(fitted, frequency, density, peak):
    return float(np.max(abs(fitted.spectrum(frequency) - density))) / peak


def _sample_fit(frequency, density, peak, scale, max_modes, envelope, sample_rtol):
    z = (frequency/np.hypot(scale, frequency))**2
    if np.any(z >= 1) or np.any(np.diff(z) <= 0):
        raise ValueError("spectrum samples are not resolved in compact frequency coordinates")
    # The envelope already enforces physical decay. The compact function
    # can approach a nonzero value at z=1 even for exact rational data.
    weight = (1-z)**envelope
    candidates = tuple(aa_candidates(
        z, (density / peak) / weight, max_modes-envelope+1, sample_weight=weight,
    ))
    amplitude = peak * scale
    time_scale = 1. / scale
    if not (isfinite(amplitude) and amplitude > 0 and isfinite(time_scale)):
        raise ValueError("sampled CARMA amplitude or time scale is outside the representable range")
    best_error = np.inf
    factor_error = None
    for sites, values, weights in reversed(candidates):
        try:
            modes = _spectral_factor(sites, values, weights, 1., envelope)
            fitted = CarmaTemporal(modes, amplitude=amplitude, time_scale=time_scale)
            error = _sample_relative_error(fitted, frequency, density, peak)
        except (ValueError, OverflowError, ZeroDivisionError) as exc:
            factor_error = exc
            continue
        if error <= sample_rtol:
            return replace(fitted, sample_rel_error=error)
        best_error = min(best_error, error)
    detail = (
        f"best relative sample error {best_error:.6g}" if isfinite(best_error)
        else "no stable nonnegative spectral factor was resolved"
    )
    raise ValueError(
        f"sampled CARMA fit cannot meet sample_rtol={sample_rtol:g} "
        f"with at most {max_modes} modes ({detail})"
    ) from factor_error


def compress_spectrum(frequency, density, *, scale, max_modes=12, zero_cusp=True, sample_rtol=0.01):
    """Fit sampled even PSD data on nonnegative angular frequencies.

    Frequencies must be increasing and include zero. ``scale`` has frequency
    units. The returned stable rational spectrum has a decaying tail.
    ``sample_rtol`` bounds the maximum absolute error at the supplied
    frequencies divided by the peak of the supplied density. The fit
    raises if this accuracy cannot be reached within the mode budget.
    ``eps_sup`` is None because samples alone cannot bound an unseen
    target function.
    """
    frequency = _real_values(frequency, "angular frequency")
    density = _real_values(density, "spectral density")
    _require_real(scale, "frequency scale")
    _require_real(sample_rtol, "sample_rtol")
    if not (isfinite(scale) and scale > 0):
        raise ValueError("frequency scale must be finite and positive")
    if not (isfinite(sample_rtol) and sample_rtol > 0):
        raise ValueError("sample_rtol must be finite and positive")
    envelope = 2 if zero_cusp else 1
    if not isinstance(max_modes, int) or not envelope <= max_modes <= 24:
        raise ValueError("max_modes must fit the requested spectral tail and be at most 24")
    if (frequency.ndim != 1 or frequency.shape != density.shape or len(frequency) < 2*max_modes
            or not np.all(np.isfinite(frequency)) or frequency[0] != 0
            or np.any(np.diff(frequency) <= 0)
            or not np.all(np.isfinite(density) & (density >= 0)) or not np.any(density > 0)):
        raise ValueError("supply at least twice max_modes finite PSD samples on a grid starting at zero")
    peak = float(np.max(density))
    normalized = density / peak
    fitted = _recover_ou(frequency, normalized) if not zero_cusp else None
    if fitted is None and max_modes >= 2:
        fitted = _recover_second_order(frequency, normalized, scale, zero_cusp)
    if fitted is not None and isfinite(amplitude := fitted.amplitude * peak):
        fitted = replace(fitted, amplitude=amplitude)
        error = _sample_relative_error(fitted, frequency, density, peak)
        if error <= sample_rtol:
            return replace(fitted, sample_rel_error=error)
    return _sample_fit(frequency, density, peak, float(scale), max_modes, envelope, sample_rtol)


@lru_cache(maxsize=8)
def _gaussian(max_modes, tolerance):
    # Dimensionless zero-cusp fit. The exact certificate also includes
    # roundoff from spectral factorization by bounding the returned factor.
    shape = 6
    z = 0.5 + 0.5 * np.cos(np.linspace(pi, 0., 2001))
    values = np.zeros_like(z)
    u = 1. / (1-z[:-1])
    values[:-1] = u**2 * np.exp(-shape*(u-1))
    sites, data, weights = aa_fit(z, values, max_modes-1)
    modes = _spectral_factor(sites, data, weights, sqrt(2*shape), 2)
    # Certify the returned binary-rational transfer in the exact compact
    # coordinates z=w²/(12+w²).
    p, q = _transfer(modes)
    error = gaussian_envelope_error(p, q, shape, 2, 0.95*tolerance/2.172)
    return modes, error


def _scaled_gaussian_bound(amplitude, target_amplitude, error):
    # Enclose the Fourier normalization for the stored binary amplitude.
    # sqrt(12) < 3.465 and the two rationals enclose sqrt(2*pi).
    scale = Fraction(amplitude)
    target = Fraction(target_amplitude)
    normalization = (Fraction("2.506628274630999"), Fraction("2.506628274631001"))
    norm_error = max(abs(scale / endpoint - target) for endpoint in normalization)
    total = scale * Fraction("3.465") * Fraction(error) / 4 + norm_error
    return float(np.nextafter(float(total), np.inf))


def compress_temporal(temporal, *, tol=1e-8, max_modes=12) -> CarmaTemporal:
    """Compress a native stationary temporal kernel by analytic factorization or AAA.

    Native OU, Matérn-3/2 and damped cosine are already rational and use
    their exact spectral factors. Gaussian uses a zero-cusp spectral AAA
    fit and raises if the requested global absolute error cannot be
    certified within the mode budget.
    """
    _require_real(tol, "tol")
    if not (isfinite(tol) and tol > 0 and isinstance(max_modes, int) and 1 <= max_modes <= 24):
        raise ValueError("tol must be finite and positive, with integer max_modes in [1, 24]")
    kind = type(temporal)
    if kind not in (ExponentialTemporal, Matern32Temporal, DampedCosineTemporal, GaussianTemporal):
        raise TypeError("for sampled temporal kernels, use compress_spectrum on spectral data")
    lam, sigma = float(temporal.lam), float(temporal.sigma_t)
    if not (isfinite(lam) and lam >= 0 and isfinite(sigma) and sigma > 0):
        raise ValueError("CARMA compression requires finite nonnegative amplitude and positive finite width")
    if lam == 0:
        return CarmaTemporal((_Mode(-1., 0., Fraction()),), amplitude=0., time_scale=sigma, eps_sup=0.)
    if kind is GaussianTemporal:
        if max_modes < 3 or tol/lam <= 1e-14:
            raise ValueError("Gaussian tolerance cannot be certified within the requested mode budget")
        relative = min(tol/lam, 1e-8)
        try:
            modes, error = _gaussian(min(12, max_modes), relative)
        except ValueError:
            if max_modes <= 12:
                raise
            modes, error = _gaussian(max_modes, relative)
        amplitude = sqrt(2*pi)*lam
        bound = _scaled_gaussian_bound(amplitude, lam, error) if isfinite(amplitude) else np.inf
        if bound > tol:
            raise ValueError("Gaussian tolerance cannot be represented at the requested amplitude")
        return CarmaTemporal(modes, amplitude, sigma, bound)
    if kind is ExponentialTemporal or (kind is DampedCosineTemporal and temporal.omega == 0):
        modes = (_Mode(-1., 0., Fraction(sqrt(2.))),)
    elif max_modes < 2:
        raise ValueError("this kernel needs two real CARMA modes")
    elif kind is Matern32Temporal:
        rate = sqrt(3.)
        modes = (_Mode(-rate, 0., Fraction(), Fraction(sqrt(4*rate**3)), 2),)
    else:
        # Preserve the physical carrier exactly through normalization. A
        # rounded product can shift a narrow line by many damping widths.
        exact_freq = Fraction(abs(float(temporal.omega))) * Fraction(sigma)
        try:
            freq = float(exact_freq)
        except OverflowError as exc:
            raise ValueError("damped cosine frequency is outside the representable CARMA scale") from exc
        gain = sqrt(2.)
        constant = gain * (freq/(hypot(1., freq) + 1.)) * freq
        if not isfinite(constant):
            raise ValueError("damped cosine frequency is outside the representable CARMA scale")
        modes = (_Mode(-1., exact_freq, Fraction(gain), Fraction(constant), 2),)
    return CarmaTemporal(modes, lam, sigma, 0.)

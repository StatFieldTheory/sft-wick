"""Traceable finite-time OU propagators for the local quadratic model."""

from math import factorial

import jax
import jax.numpy as jnp


def _psi(x):
    """(1 - exp(-x))/x with the derivative of its extension at zero."""
    small = jnp.abs(x) < 1e-4
    z = jnp.where(small, x, 0.0)
    regular = jnp.where(small, 1.0, x)
    series = 1.0 + z * (-0.5 + z * (1.0 / 6.0 + z * (-1.0 / 24.0 + z / 120.0)))
    return jnp.where(small, series, -jnp.expm1(-regular) / regular)


def _dexp(p, q, t):
    """Divided difference of the decaying exponential."""
    gap = q - p
    x = gap * t
    near = jnp.abs(x) < 0.5
    ep = jnp.exp(-p * t)
    repeated_rate = t * ep * _psi(jnp.where(near, x, 0.0))
    distinct_rates = (ep - jnp.exp(-q * t)) / jnp.where(near, 1.0, gap)
    return jnp.where(near, repeated_rate, distinct_rates)


_PSI_COEFFICIENTS = tuple((-1.0)**k / factorial(k + 1) for k in range(19))
_LOG2_E = 1.4426950408889634
_LOG_2_HI = 0.6931471803691238
_LOG_2_LO = 1.9082149292705877e-10


def _colored(gamma, rate, early, late):
    """Convolution of two diagonal responses with exponential time noise."""
    delay = late - early
    rate_sum = gamma + rate
    small = rate_sum * late < 1.0
    x1 = jnp.where(small, rate_sum * early, 0.0)
    double_depth = 2.0 * (gamma * early)
    x2 = jnp.where(small, double_depth, 0.0)
    # Simultaneous Horner evaluation of psi(x1) and its divided difference.
    def horner_step(carry, coefficient):
        psi_x1, slope = carry
        return (psi_x1 * x1 + coefficient, slope * x2 + psi_x1), None

    initial = jnp.full_like(x1, _PSI_COEFFICIENTS[-1]), jnp.zeros_like(x1)
    coefficients = jnp.asarray(_PSI_COEFFICIENTS[-2::-1], dtype=x1.dtype)
    (psi_x1, slope), _ = jax.lax.scan(horner_step, initial, coefficients)
    # Factor out the slower of the two lag decays. Use a common
    # tie-breaking rule in both factors for differentiation at resonance.
    drift_slower = gamma <= rate
    slow_rate = jnp.where(drift_slower, gamma, rate)
    rate_gap = jnp.where(drift_slower, rate - gamma, gamma - rate)
    decay = jnp.exp(-(gamma - slow_rate) * delay)
    strip = _dexp(0.0, rate_gap, delay)
    series_time = jnp.where(small, early, 0.0)
    series = series_time * (strip * psi_x1 - 2.0 * (decay * series_time * slope))
    saturated = jnp.isposinf(double_depth)
    ordinary_time = jnp.where(saturated, 0.0, early)
    ordinary_depth = jnp.where(saturated, 0.0, double_depth)
    square = 2.0 * (decay * ordinary_time * _psi(ordinary_depth))
    # A saturated optical depth has integrated decay 1/(2 gamma).
    square = jnp.where(saturated, decay / jnp.where(saturated, gamma, 1.0), square)
    # D(2g, g+a; t) = exp(-g*t) D(g, a; t).
    closed = (
        square
        - 2.0 * decay * jnp.exp(-gamma * early) * _dexp(gamma, rate, early)
        - strip * jnp.expm1(-rate_sum * early)
    ) / jnp.where(small, 1.0, rate_sum)
    return jnp.where(small, series, closed), slow_rate * delay


@jax.custom_jvp
def _short_expm1(time, width):
    active = time <= 1500.0 * width
    ratio = jnp.where(active, time, 0.0) / jnp.where(active, width, 1.0)
    return jnp.where(active, jnp.expm1(-ratio), -1.0)


@_short_expm1.defjvp
def _short_expm1_jvp(primals, tangents):
    time, width = primals
    time_dot, width_dot = tangents
    active = time <= 1500.0 * width
    safe_width = jnp.where(active, width, 1.0)
    ratio = jnp.where(active, time, 0.0) / safe_width
    slope = jnp.where(active, jnp.exp(-ratio - jnp.log(safe_width)), 0.0)
    return _short_expm1(time, width), slope * (ratio * width_dot - time_dot)


def _colored_from_width(gamma, width, early, late):
    # For short correlations, a standalone 1/width has an overflowing
    # derivative long before the covariance itself becomes unrepresentable.
    short = (width < 1e-150) & (gamma * width <= 0.5)
    regular, regular_depth = _colored(
        jnp.where(short, 0.0, gamma), 1.0 / jnp.where(short, 1.0, width),
        jnp.where(short, 0.0, early), jnp.where(short, 0.0, late),
    )
    g = jnp.where(short, gamma, 0.0)
    s = jnp.where(short, width, 1.0)
    # Inactive branches must not create nonfinite adjoints.
    early = jnp.where(short, early, 0.0)
    late = jnp.where(short, late, 0.0)
    delay = late - early
    exp_early = jnp.exp(-g * early)
    scaled_early = _short_expm1(early, s)
    gap_scale = 1.0 - g * s
    scaled_delay = _short_expm1(delay * gap_scale, s)
    # D(g, 1/s; t) = s (exp(-g*t) - exp(-t/s)) / (1 - g*s).
    # The outer closed-form denominator is inverted as s / (1 + g*s).
    factor = s / gap_scale
    d_early = factor * (jnp.expm1(-g * early) - scaled_early)
    # In the short regime gamma is the slower rate, so divide the strip
    # by exp(-g*delay) before assembling the residual.
    d_delay = -factor * scaled_delay
    one_minus_both = -jnp.expm1(-g * early) - exp_early * scaled_early
    outer = s / (1.0 + g * s)
    depth = 2.0 * (g * early)
    saturated = jnp.isposinf(depth)
    span = jnp.where(saturated, 0.0, early)
    square = ((2.0 * outer) * span) * _psi(jnp.where(saturated, 0.0, depth))
    square = jnp.where(saturated, outer / jnp.where(saturated, g, 1.0), square)
    stable = square + outer * (-2.0 * exp_early * d_early + d_delay * one_minus_both)
    return jnp.where(short, stable, regular), jnp.where(short, g * delay, regular_depth)


def _scaled_distance(distance, width):
    # At 64 widths even the slope underflows for any normal binary64 width.
    active = (distance > 0.0) & (distance <= 64.0 * width)
    ratio = jnp.where(active, distance, 0.0) / jnp.where(active, width, 1.0)
    return ratio, active


@jax.custom_jvp
def _gaussian(distance, width):
    ratio, active = _scaled_distance(distance, width)
    return jnp.where(active, jnp.exp(-0.5 * ratio**2), jnp.where(distance == 0.0, 1.0, 0.0))


@_gaussian.defjvp
def _gaussian_jvp(primals, tangents):
    distance, width = primals
    distance_dot, width_dot = tangents
    ratio, active = _scaled_distance(distance, width)
    positive = active & (ratio > 0.0)
    log_ratio = jnp.log(jnp.where(positive, ratio, 1.0))
    log_slope = -0.5 * ratio**2 - jnp.log(jnp.where(positive, width, 1.0))
    d_distance = jnp.where(positive, -jnp.exp(log_slope + log_ratio), 0.0)
    d_width = jnp.where(positive, jnp.exp(log_slope + 2.0 * log_ratio), 0.0)
    return _gaussian(distance, width), d_distance * distance_dot + d_width * width_dot


def _scaled_decay(amplitude, depth, factor, scale, divisor, power):
    """Multiply exp(-depth) by amplitude * factor * (scale / divisor)**power."""
    a, ea = jnp.frexp(amplitude)
    s, es = jnp.frexp(scale)
    d, ed = jnp.frexp(divisor)
    # Bound the exponent conversion. Even a second integrated moment can
    # grow by at most the cube of the largest finite input before damping.
    bounded = jnp.minimum(depth, 4096.0)
    n = jnp.floor(bounded * _LOG2_E).astype(jnp.int32)
    # Split log(2) so n*hi is exact and the residual is accurate at large n.
    remainder = (bounded - n * _LOG_2_HI) - n * _LOG_2_LO
    mantissa = (a * factor) * (s / d)**power * jnp.exp(-remainder)
    return jnp.ldexp(mantissa, ea + power * (es - ed) - n)


def _white_scales(ga, gb, early):
    depth = ga * early + gb * early
    short = depth <= 1.0
    # For long integrations, evaluate the saturation form. Halving large
    # rates before their sum avoids overflow if their sum is too large.
    halved = jnp.maximum(ga, gb) > 1.0
    rate_scale = jnp.where(halved, 0.5, 1.0)
    rate = rate_scale * ga + rate_scale * gb
    scale = jnp.where(short, early, rate_scale)
    divisor = jnp.where(short, 1.0, rate)
    small = jnp.where(short, depth, 0.0)
    large = jnp.where(short, 1.0, depth)
    first = jnp.where(short, _psi(small), -jnp.expm1(-large))
    return depth, small, large, short, first, scale, divisor


@jax.custom_jvp
def _white_integral(ga, gb, early, delay, amplitude):
    _, _, _, _, first, scale, divisor = _white_scales(ga, gb, early)
    return _scaled_decay(amplitude, delay, first, scale, divisor, 1)


@_white_integral.defjvp
def _white_integral_jvp(primals, tangents):
    ga, gb, early, delay, amplitude = primals
    ga_dot, gb_dot, early_dot, delay_dot, amplitude_dot = tangents
    depth, small, large, short, first, scale, divisor = _white_scales(ga, gb, early)

    # The rate derivative is minus the integral with an extra elapsed-time
    # factor. Its unscaled shape is integral_0^1 y*exp(-depth*y) dy.
    near_zero = small < 1e-3
    z = jnp.where(near_zero, small, 0.0)
    series = 0.5 + z * (-1.0 / 3.0 + z * (1.0 / 8.0 + z * (-1.0 / 30.0 + z / 144.0)))
    regular = jnp.where(near_zero, 1.0, small)
    second_short = jnp.where(near_zero, series, (_psi(regular) - jnp.exp(-regular)) / regular)
    finite_depth = jnp.where(jnp.isfinite(large), large, 0.0)
    second_long = -jnp.expm1(-large) - finite_depth * jnp.exp(-large)
    second = jnp.where(short, second_short, second_long)

    value = _scaled_decay(amplitude, delay, first, scale, divisor, 1)
    rate = _scaled_decay(amplitude, delay, second, scale, divisor, 2)
    boundary = _scaled_decay(amplitude, delay + depth, 1.0, 1.0, 1.0, 0)
    unit = _scaled_decay(1.0, delay, first, scale, divisor, 1)
    tangent = (-(ga_dot + gb_dot) * rate + early_dot * boundary
               - delay_dot * value + amplitude_dot * unit)
    return value, tangent


def white_covariance(theta, a, b, t1, t2):
    ga, gb = theta.gamma[a], theta.gamma[b]
    early = jnp.minimum(t1, t2)
    delay = ga * (t1 - early) + gb * (t2 - early)
    return _white_integral(ga, gb, early, delay, theta.S[a, b])


def _binary_exponent(value):
    bits = jax.lax.bitcast_convert_type(value, jnp.uint64)
    return ((bits >> 52) & 0x7FF).astype(jnp.int32) - 1023


def _normal_power_of_two(exponent):
    return jax.lax.bitcast_convert_type((exponent + 1023).astype(jnp.uint64) << 52, jnp.float64)


def _normal_scale_fits(exponent, shift):
    shifted = exponent + shift
    # The exponent field is zero for exact zero and for a subnormal.
    return (exponent == -1023) | ((shifted >= -1022) & (shifted <= 1023))


@jax.custom_jvp
def _colored_attenuation(amplitude, shape, depth):
    return _scaled_decay(amplitude, depth, 1.0, shape, 1.0, 1)


@_colored_attenuation.defjvp
def _colored_attenuation_jvp(primals, tangents):
    amplitude, shape, depth = primals
    amplitude_dot, shape_dot, depth_dot = tangents
    value = _colored_attenuation(amplitude, shape, depth)
    shape_slope = _scaled_decay(amplitude, depth, 1.0, 1.0, 1.0, 0)
    amplitude_slope = _colored_attenuation(1.0, shape, depth)
    return value, shape_slope * shape_dot + amplitude_slope * amplitude_dot - value * depth_dot


def colored_covariance(theta, a, t1, t2):
    gamma, width = theta.gamma[a], theta.sigma_t
    early, late = jnp.minimum(t1, t2), jnp.maximum(t1, t2)
    # The double integral is homogeneous in time. A clock unit s near
    # min(late, 1/gamma) bounds the response volume in units of s**2.
    # Transform (gamma, width, t, amplitude) to (s*gamma, width/s,
    # t/s, s**2*amplitude) before forming any squared physical time.
    late_exp = _binary_exponent(late)
    rate_exp = _binary_exponent(gamma)
    clock = jnp.minimum(late_exp, jnp.where(gamma > 0.0, -rate_exp, late_exp))
    clock = jnp.clip(clock, -1022, 1022)
    # Fall back to the physical clock when the change of units itself
    # cannot preserve the inputs. This includes very narrow colored
    # noise of a huge amplitude at very long observation durations.
    rescale = ((jnp.abs(clock) > 400)
               & _normal_scale_fits(rate_exp, clock)
               & _normal_scale_fits(_binary_exponent(width), -clock)
               & _normal_scale_fits(_binary_exponent(early), -clock)
               & _normal_scale_fits(late_exp, -clock)
               & _normal_scale_fits(_binary_exponent(theta.lam), 2 * clock))
    clock = jnp.where(rescale, clock, 0)
    scale, inverse = _normal_power_of_two(clock), _normal_power_of_two(-clock)
    shape, depth = _colored_from_width(
        gamma * scale, width * inverse, early * inverse, late * inverse,
    )
    amplitude = (theta.lam * scale) * scale
    # A positive-time covariance has a positive residual after the lag
    # exponential is removed. Reject unresolved residuals; the combined
    # attenuation itself may physically fall below the device's range.
    resolved = jnp.isfinite(shape) & (shape >= jnp.finfo(jnp.float64).tiny)
    value = _colored_attenuation(amplitude, jnp.where(resolved, shape, 0.0), depth)
    valid = (early == 0.0) | (theta.lam == 0.0) | resolved
    return jnp.where(valid & jnp.isfinite(value), value, jnp.nan)


def spatial_envelope(theta, distance, *, scaled=None):
    width = theta.sigma_x
    if scaled is not None:
        distance, mask = scaled
        # All normalized subnormal distances are below one. Above this
        # width cap the Gaussian rounds to one and its slope is negligible.
        scaled_width = jnp.minimum(width, 2.0) * 2.0**1022
        width = jnp.where(mask, scaled_width, width)
    return _gaussian(distance, width)

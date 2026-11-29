"""Fixed-parameter lowering for batch sweeps over the common time."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import fsum, prod

import jax
import jax.numpy as jnp
import numpy as np

from ._program import DiagramProgram, OUParameters, _require_x64


_CANCELLATION_LIMIT = 128.0
_ASSEMBLY_CANCELLATION_LIMIT = 256.0
_EXPANSION_BUDGET = 200_000
_LOG_TINY = np.log(np.finfo(float).tiny)
_LOG_MAX = np.log(np.finfo(float).max)


def _finite_real(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be real with shape {shape}")
    result = array.astype(np.float64, copy=False)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite")
    return result


def _host_parameters(program, theta):
    if not isinstance(theta, OUParameters):
        raise TypeError("theta must be an OUParameters tuple")
    n = program.n_components
    shapes = ((n,), (), (), (), (n, n), (n, n, n))
    result = OUParameters(*(
        _finite_real(value, shape, name)
        for name, value, shape in zip(OUParameters._fields, theta, shapes, strict=True)
    ))
    if (np.any(result.gamma <= 0.0) or result.lam < 0.0
            or result.sigma_t <= 0.0 or result.sigma_x <= 0.0):
        raise ValueError("fixed OU requires positive decay rates and widths and nonnegative colored amplitude")
    return result


def _covariance_modes(theta, rate, a, b, early, delay, late_component, distance):
    """Coefficients and linear clock exponents for one covariance factor."""
    ga, gb = theta.gamma[a], theta.gamma[b]
    white = theta.S[a, b] / (ga + gb)
    decay = theta.gamma[late_component] * delay
    coefficients = [white, -white]
    masses = [abs(white), abs(white)]
    exponents = [decay, decay + (ga + gb) * early]
    if a == b and theta.lam != 0.0:
        # The first two colored modes share the white term exponents.
        gap = rate - ga
        envelope = np.exp(-0.5 * np.square(distance / theta.sigma_x))
        amplitude = theta.lam * envelope / (ga + rate)
        divided = amplitude / gap
        equal_time = not np.any(delay)
        # At equal time, the first and fourth colored exponent agree.
        # Combine their analytic coefficients before binary64 evaluation.
        first = amplitude / ga if equal_time else divided * (rate / ga)
        second = divided * ((rate + ga) / ga)
        coefficients[0] += first
        coefficients[1] -= second
        masses[0] += abs(first)
        masses[1] += abs(second)
        if equal_time:
            coefficients.append(2.0 * divided)
            masses.append(2.0 * abs(divided))
            exponents.append((ga + rate) * early)
        else:
            coefficients.extend((divided, -divided, divided))
            masses.extend((abs(divided),) * 3)
            exponents.extend((decay + (ga + rate) * early, rate * delay,
                              rate * delay + (ga + rate) * early))
    return np.asarray(coefficients), np.asarray(masses), np.asarray(exponents)


def _coalesced_sums(index, values, size):
    """Sum routed signed coefficients with one final binary64 rounding."""
    counts = np.bincount(index, minlength=size)
    single = counts[index] == 1
    result = np.zeros(size, dtype=np.float64)
    result[index[single]] = values[single]
    if not np.all(single):
        repeated = index[~single]
        order = np.argsort(repeated, kind="stable")
        keys, starts = np.unique(repeated[order], return_index=True)
        ordered = values[~single][order]
        ends = np.r_[starts[1:], len(ordered)]
        result[keys] = [fsum(ordered[a:b]) for a, b in zip(starts, ends, strict=True)]
    return result


def _panel_modes(panel, theta, rate):
    times, weights = map(np.asarray, (panel.times, panel.weights))
    r_keys, c_keys = map(np.asarray, (panel.r_keys, panel.c_keys))
    coefficients, term_routes, coupling_routes, f_keys, propagation = map(
        np.asarray, (panel.coefficients, panel.term_routes, panel.coupling_routes,
                     panel.f_keys, panel.propagation_routes),
    )
    a, b, c = f_keys
    f_products = np.prod(theta.F[a, b, c][coupling_routes], axis=1)
    terms = coefficients * f_products[term_routes[1]]
    route_coefficients = _coalesced_sums(term_routes[0], terms, len(propagation))
    route_masses = np.bincount(term_routes[0], weights=np.abs(terms), minlength=len(propagation))
    distances = dict(zip(np.asarray(panel.colored_rows), np.asarray(panel.distances), strict=True))
    clock = np.eye(len(times))
    basis = []
    for hi, lo, a in r_keys.T:
        if np.any(times[hi] <= times[lo]):
            raise ValueError("fixed OU requires strictly retarded response nodes")
        basis.append((np.ones(1), np.ones(1), (theta.gamma[a] * (clock[hi] - clock[lo]))[None, :]))
    for i, (t1, t2, a, b) in enumerate(c_keys.T):
        if np.all(times[t1] <= times[t2]):
            early, late, late_component = t1, t2, b
        elif np.all(times[t2] <= times[t1]):
            early, late, late_component = t2, t1, a
        else:
            raise ValueError("fixed OU requires a split at each covariance time kink")
        basis.append(_covariance_modes(
            theta, rate, a, b, clock[early], clock[late] - clock[early],
            late_component, distances.get(i, 0.0),
        ))

    active = route_masses != 0.0
    if not np.any(active):
        return np.empty(0), np.empty(0), np.empty(0)
    expansion_size = sum(prod(len(basis[i][0]) for i in route) for route in propagation[active])
    if expansion_size > _EXPANSION_BUDGET:
        raise ValueError("too many fixed OU modes; use the generic WickIR program")
    all_rates, all_coefficients, all_masses = [], [], []
    for route, weight, mass in zip(
        propagation[active], route_coefficients[active], route_masses[active], strict=True,
    ):
        mode_weights, mode_masses = np.array([weight]), np.array([mass])
        mode_rates = np.zeros((1, len(times)))
        for factor in route:
            w, m, r = basis[factor]
            mode_weights = (mode_weights[:, None] * w).ravel()
            mode_masses = (mode_masses[:, None] * m).ravel()
            mode_rates = (mode_rates[:, None] + r).reshape(-1, len(times))
        all_rates.append(mode_rates)
        all_coefficients.append(mode_weights)
        all_masses.append(mode_masses)
    slopes, inverse = np.unique(np.vstack(all_rates), axis=0, return_inverse=True)
    amplitudes = _coalesced_sums(inverse, np.hstack(all_coefficients), len(slopes))
    masses = np.bincount(inverse, weights=np.hstack(all_masses), minlength=len(slopes))
    keep = masses != 0
    if np.count_nonzero(keep) * len(weights) > _EXPANSION_BUDGET:
        raise ValueError("too many fixed OU quadrature modes; use the generic WickIR program")
    rates = slopes[keep] @ times
    # Mathematical exponents are nonnegative. Allow only binary64 rounding
    # residuals at zero after regrouping affine clock coefficients.
    allowed = 8.0 * np.finfo(float).eps * np.abs(slopes[keep]).sum(axis=1, keepdims=True)
    if np.any(rates < -allowed):
        raise ValueError("negative fixed OU exponent; use the generic WickIR program")
    return (np.maximum(rates, 0.0).ravel(), (amplitudes[keep, None] * weights).ravel(),
            (masses[keep, None] * np.abs(weights)).ravel())


def _pack_blocks(blocks):
    """Keep the clock power and three reductions separate in one dot."""
    count = sum(len(rates) for rates, _ in blocks)
    weights = np.zeros((count, len(blocks), 3), dtype=np.float64)
    start = 0
    for i, (rates, block_weights) in enumerate(blocks):
        stop = start + len(rates)
        weights[start:stop, i] = block_weights
        start = stop
    return ((np.concatenate([rates for rates, _ in blocks]), weights.reshape(count, 3 * len(blocks))),)


def _batch_evaluator(dimensions, t_min, fast_compile):
    if fast_compile and len(dimensions) > 1:
        def packed(times, blocks):
            duration = times - t_min
            (rates, weights), = blocks
            modes = jnp.exp(-duration[:, None] * rates)
            moments = (modes @ weights).reshape((len(times), len(dimensions), 3))
            powers = jnp.stack([duration**dimension for dimension in dimensions], axis=1)
            return jnp.sum(powers[..., None] * moments, axis=1)

        # One exponential and contraction lowers all clock powers together.
        return jax.jit(packed, compiler_options={"xla_backend_optimization_level": 0})

    def value(t_final, blocks):
        duration = t_final - t_min
        return sum(
            (duration**dimension * (jnp.exp(-rates * duration) @ weights)
             for dimension, (rates, weights) in zip(dimensions, blocks, strict=True)),
            jnp.zeros(3, dtype=jnp.float64),
        )

    batch = jax.vmap(value, in_axes=(0, None))
    if fast_compile:
        # This graph is an exponential followed by a small contraction.
        # CPU compiler optimization costs more than it saves on a cold batch.
        return jax.jit(batch, compiler_options={"xla_backend_optimization_level": 0})
    return jax.jit(batch)


def _check_runtime_range(dimension, rates, weights, elapsed_bounds):
    """Reject an interval that can underflow a representable mode result."""
    log_scale = dimension * np.log(elapsed_bounds)
    decay = rates * elapsed_bounds[1]
    if (np.any(decay > -_LOG_TINY)
            or log_scale[0] < _LOG_TINY or log_scale[1] > _LOG_MAX):
        raise ValueError("extreme fixed OU time range; use the generic WickIR program")
    # The exponential, its product with the weight, and the duration
    # power are separate floating-point operations in the batch kernel.
    magnitudes = np.abs(weights)
    nonzero = magnitudes > 0.0
    log_magnitudes = np.log(np.where(nonzero, magnitudes, 1.0))
    floor = log_magnitudes - decay[:, None] + min(0.0, log_scale[0])
    if np.any(nonzero & (floor < _LOG_TINY)):
        raise ValueError("extreme fixed OU mode scale; use the generic WickIR program")


@dataclass(frozen=True, eq=False)
class FixedOUSweep:
    """Checked host entry point for a specialized time-only WickIR program."""

    _bounds: tuple[float, float]
    _evaluate: Callable
    _parameters: tuple[tuple[jax.Array, jax.Array], ...]

    def sweep(self, times):
        """Evaluate finite times inside the declared interval.

        Severe cancellation raises ArithmeticError. Use the generic
        WickIR program for that batch. Use DiagramProgram.value for
        differentiation.
        """
        _require_x64()
        grid = np.asarray(times)
        if grid.ndim != 1 or grid.size == 0:
            raise ValueError("times must be a nonempty vector")
        grid = _finite_real(grid, grid.shape, "times")
        if grid.min() < self._bounds[0] or grid.max() > self._bounds[1]:
            raise ValueError("times must lie inside the fixed OU interval")
        output = self._evaluate(grid, self._parameters)
        result = np.asarray(output)
        values, masses, ungrouped_masses = result.T
        if (not np.all(np.isfinite(result))
                or np.any(masses > _CANCELLATION_LIMIT * np.abs(values))
                or np.any(ungrouped_masses > _ASSEMBLY_CANCELLATION_LIMIT * np.abs(values))):
            raise ArithmeticError("fixed OU cancellation is too large; use the generic WickIR program")
        return values


def lower_fixed_ou(
    program: DiagramProgram, theta: OUParameters, *, time_bounds, fast_compile: bool = False,
) -> FixedOUSweep:
    """Specialize a diagram program for a time sweep at fixed theta.

    The finite interval must start after t_min, and colored rates must
    stay away from OU resonance. All retained exponential terms must
    stay in binary64's normal range. The evaluated mass-to-value ratio is
    limited to 128 after coalescing and 256 before coalescing, since
    host sums are compensated. These are binary64 conditioning guards.
    On CPU,
    fast_compile trades some warm throughput for shorter cold start
    using a compiler option local to this batch.
    """
    _require_x64()
    if not isinstance(program, DiagramProgram):
        raise TypeError("program must be a DiagramProgram")
    if not isinstance(fast_compile, bool):
        raise TypeError("fast_compile must be a boolean")
    if fast_compile and jax.default_backend() != "cpu":
        raise ValueError("fast_compile is available only on CPU")
    start, stop = _finite_real(time_bounds, (2,), "time_bounds")
    if not program.t_min < start <= stop or not np.isfinite(float(stop) - program.t_min):
        raise ValueError("fixed OU requires time_bounds ordered strictly after t_min")
    elapsed_bounds = (float(start) - program.t_min, float(stop) - program.t_min)
    params = _host_parameters(program, theta)
    rate = 1.0 / float(params.sigma_t)
    if params.lam != 0.0 and (
        not np.isfinite(rate)
        or np.any(np.abs(params.gamma - rate) < np.maximum(params.gamma, rate) / 8.0)
    ):
        raise ValueError("fixed OU excludes resonant colored rates; use the generic WickIR program")
    grouped, blocks = {}, []
    try:
        with np.errstate(over="raise", under="raise", divide="raise", invalid="raise"):
            for panel in program._panels:
                rates, weights, masses = _panel_modes(panel, params, rate)
                if not all(np.isfinite(array).all() for array in (rates, weights, masses)):
                    raise ValueError("nonfinite fixed OU modes; use the generic WickIR program")
                grouped.setdefault(panel.dimension, []).append((rates, weights, masses))
            for dimension, pairs in grouped.items():
                rates, weights, masses = (np.concatenate(parts) for parts in zip(*pairs, strict=True))
                canonical, inverse = np.unique(rates, return_inverse=True)
                sums = _coalesced_sums(inverse, weights, len(canonical))
                raw = np.bincount(inverse, weights=masses, minlength=len(canonical))
                keep = raw != 0
                if not np.isfinite(sums).all() or not np.isfinite(raw).all():
                    raise ValueError("nonfinite fixed OU mode weight; use the generic WickIR program")
                # Track both runtime reduction and host aggregation conditioning.
                selected = sums[keep]
                rates = canonical[keep]
                weights = np.stack((selected, np.abs(selected), raw[keep]), axis=1)
                _check_runtime_range(dimension, rates, weights, elapsed_bounds)
                blocks.append((rates, weights))
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("extreme fixed OU mode arithmetic; use the generic WickIR program") from error
    parameters = _pack_blocks(blocks) if fast_compile and len(blocks) > 1 else tuple(blocks)
    return FixedOUSweep((start, stop), _batch_evaluator(tuple(grouped), program.t_min, fast_compile),
                        jax.device_put(parameters))

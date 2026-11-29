"""JAX execution of host-planned, fixed-shape quadrature."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

try:
    import jax
except ModuleNotFoundError as error:
    if error.name != "jax":
        raise
    raise ImportError("install sft-wick[jax] to use sft_wick.jax") from error
import jax.numpy as jnp
from jax.typing import ArrayLike

from ._ou import colored_covariance, spatial_envelope, white_covariance


class OUParameters(NamedTuple):
    """Physical parameters of the traceable OU model.

    ``gamma`` is a vector of nonnegative rates. ``lam``, ``sigma_t`` and
    ``sigma_x`` are scalars. ``S`` is the white covariance rate matrix and
    ``F[a, b, c]`` multiplies the bare drift ``phi_b * phi_c`` of ``phi_a``.
    """

    gamma: ArrayLike
    lam: ArrayLike
    sigma_t: ArrayLike
    sigma_x: ArrayLike
    S: ArrayLike
    F: ArrayLike


def _require_x64():
    if not jax.config.x64_enabled:
        raise RuntimeError("sft_wick.jax requires JAX_ENABLE_X64=true")


def _real_array(value, shape, name):
    array = jnp.asarray(value)
    if array.shape != shape or array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be real with shape {shape}")
    return array.astype(jnp.float64)


def _finite_normal_or_zero(value):
    # XLA arithmetic may compare a subnormal operand equal to zero.
    magnitude = jax.lax.bitcast_convert_type(value, jnp.uint64) & 0x7FFFFFFFFFFFFFFF
    return (magnitude == 0) | ((magnitude >= 0x0010000000000000)
                               & (magnitude < 0x7FF0000000000000))


@dataclass(frozen=True, eq=False)
class _Panel:
    dimension: int
    times: Any
    weights: Any
    r_keys: Any
    c_keys: Any
    colored_rows: Any
    colored_routes: Any
    distances: Any
    f_keys: Any
    propagation_routes: Any
    coupling_routes: Any
    term_routes: Any
    coefficients: Any
    scaled_distances: tuple[jax.Array, jax.Array] | None = None

    def value(self, theta, duration, colored):
        times = self.times * duration
        t_hi, t_lo, a = self.r_keys
        delay = (self.times[t_hi] - self.times[t_lo]) * duration
        response = jnp.where(delay > 0.0, jnp.exp(-theta.gamma[a, None] * delay), 0.0)
        t1, t2, a, b = self.c_keys
        cov = white_covariance(theta, a[:, None], b[:, None], times[t1], times[t2])
        if len(self.colored_rows):
            envelope = spatial_envelope(theta, self.distances, scaled=self.scaled_distances)
            correction = envelope[:, None] * colored[self.colored_routes]
            cov = cov.at[self.colored_rows].add(correction)
        factors = jnp.concatenate((response, cov), axis=0)
        products = jnp.prod(factors[self.propagation_routes], axis=1)
        integrated = products @ self.weights
        a, b, c = self.f_keys
        coupling = jnp.prod(theta.F[a, b, c][self.coupling_routes], axis=1)
        propagation, monomial = self.term_routes
        total = self.coefficients @ (integrated[propagation] * coupling[monomial])
        return total * duration**self.dimension


@dataclass(frozen=True, eq=False)
class DiagramProgram:
    """Lowered program for one sum of WickIR terms.

    Close over the program in a JAX transform or call ``jax.jit(program.value)``.
    Its geometry, external component bindings and quadrature rule are static.
    """

    _panels: tuple[_Panel, ...]
    t_min: float
    n_components: int
    _colored_components: jax.Array
    _colored_times: jax.Array

    def value(self, theta: OUParameters, t_final: ArrayLike) -> jax.Array:
        """Evaluate the sum at a common pinned time, in binary64.

        Supply a symmetric positive semidefinite ``theta.S``. To
        differentiate an off-diagonal covariance rate, vary both entries
        through a shared parameter.
        """
        _require_x64()
        if not isinstance(theta, OUParameters):
            raise TypeError("theta must be an OUParameters tuple")
        n = self.n_components
        shapes = ((n,), (), (), (), (n, n), (n, n, n))
        theta = OUParameters(*(
            _real_array(value, shape, name)
            for name, value, shape in zip(OUParameters._fields, theta, shapes, strict=True)
        ))
        time = _real_array(t_final, (), "t_final")
        duration = time - self.t_min
        valid = (_finite_normal_or_zero(time) & _finite_normal_or_zero(duration)
                 & (duration >= 0.0) & ((time == self.t_min) | (duration != 0.0))
                 & jnp.all(theta.gamma >= 0.0) & (theta.lam >= 0.0)
                 & (theta.sigma_t > 0.0) & (theta.sigma_x > 0.0))
        for parameter in theta:
            valid = valid & jnp.all(_finite_normal_or_zero(parameter))
        elapsed = jnp.where(duration >= 0.0, duration, 0.0)
        colored = None
        if len(self._colored_components):
            early, late = self._colored_times * elapsed
            colored = colored_covariance(theta, self._colored_components, early, late)
        total = sum((panel.value(theta, elapsed, colored) for panel in self._panels),
                    jnp.float64(0))
        return jnp.where(valid, total, jnp.nan)

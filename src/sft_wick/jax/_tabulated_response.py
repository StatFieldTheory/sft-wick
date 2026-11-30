"""Traceable not-a-knot interpolation of native scalar response tables."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np

from ..workflow.specs import TabulatedR
from ._program import _real_array, _require_x64

_TINY = np.finfo(np.float64).tiny
_LOG_TINY = np.log(_TINY)
_LOG_MAX = np.log(np.finfo(np.float64).max)
_LOG_HALF_SUBNORMAL = -1075.0 * np.log(2.0)


def _subnormal(value):
    bits = jax.lax.bitcast_convert_type(value, jnp.uint64) & jnp.uint64(0x7FFFFFFFFFFFFFFF)
    return (bits > 0) & (bits < jnp.uint64(0x0010000000000000))


@dataclass(frozen=True, eq=False)
class ResponseSpline:
    """Interpolant at one vector of nodal amplitudes.

    Noncausal pairs are zero for supported time inputs. Subnormal times
    and invalid causal queries yield NaN. Both times may be arrays.
    """

    _knots: jax.Array
    _first: float
    _last: float
    _log_values: jax.Array
    _coefficients: jax.Array
    _valid: jax.Array

    def _log_amplitude(self, time):
        log_t = jnp.log(time)
        coordinate = jnp.where(time < self._first, self._knots[0], log_t)
        coordinate = jnp.where(time > self._last, self._knots[-1], coordinate)
        idx = jnp.clip(jnp.searchsorted(self._knots, coordinate, side="right") - 1,
                       0, len(self._knots) - 2)
        fraction = (coordinate - self._knots[idx]) / (self._knots[idx + 1] - self._knots[idx])
        linear, quadratic, cubic = self._coefficients[:, idx]
        interp = self._log_values[idx] + fraction * (linear + fraction * (quadratic + fraction * cubic))
        front = self._log_values[0] + (log_t - self._knots[0])
        return jnp.where(time < self._first, front, interp)

    def __call__(self, late: ArrayLike, early: ArrayLike) -> jax.Array:
        _require_x64()
        late, early = jnp.asarray(late), jnp.asarray(early)
        if late.dtype.kind not in "fiu" or early.dtype.kind not in "fiu":
            raise ValueError("TabulatedR times must be real numbers")
        late, early = jnp.broadcast_arrays(late.astype(jnp.float64), early.astype(jnp.float64))
        causal = late > early
        in_domain = ((early >= _TINY) & jnp.isfinite(late)
                     & (late <= self._last * (1.0 + 1e-12)))
        apply = causal & in_domain & self._valid
        late_safe = jnp.where(apply, late, self._first)
        early_safe = jnp.where(apply, early, self._first)
        log_late = self._log_amplitude(late_safe)
        log_early = self._log_amplitude(early_safe)
        both_front = late_safe < self._first
        # D(t) is proportional to t below the first node; the slope cancels
        # exactly and the response is independent of all amplitude values.
        front_early = jnp.where(both_front, early_safe, 1.0)
        front_late = jnp.where(both_front, late_safe, 1.0)
        log_ratio = jnp.where(both_front, jnp.log(front_early) - jnp.log(front_late),
                              log_early - log_late)
        log_response = 2.0 * log_ratio
        response = jnp.exp(log_response)
        normal = ((log_early >= _LOG_TINY) & (log_early <= _LOG_MAX)
                  & (log_late >= _LOG_TINY) & (log_late <= _LOG_MAX))
        # XLA implementations can flush subnormals; do not silently turn a
        # representable nonzero response into zero on those devices.
        representable = ((log_response >= _LOG_TINY) | (log_response < _LOG_HALF_SUBNORMAL))
        use = apply & (both_front | normal) & representable & jnp.isfinite(response)
        result = jnp.where(causal, jnp.where(use, response, jnp.nan), 0.0)
        return jnp.where(_subnormal(late) | _subnormal(early), jnp.nan, result)


@dataclass(frozen=True, eq=False)
class TabulatedResponse:
    """Static knot geometry and default amplitudes for a native TabulatedR."""

    _knots: jax.Array
    _widths: jax.Array
    _diagonals: tuple[jax.Array, jax.Array, jax.Array]
    _boundary_rows: jax.Array
    _first: float
    _last: float
    _values: jax.Array

    def prepare(self, values: ArrayLike | None = None) -> ResponseSpline:
        """Build coefficients once for all query pairs at these amplitudes."""
        _require_x64()
        y = self._values if values is None else _real_array(values, self._values.shape, "values")
        valid_values = jnp.isfinite(y) & (y >= _TINY)
        logs = jnp.log(jnp.where(valid_values, y, 1.0))
        h = self._widths
        delta = jnp.diff(logs)
        slopes = delta / h
        rhs = jnp.concatenate((
            self._boundary_rows[0] @ slopes[:2],
            3.0 * (h[1:] * slopes[:-1] + h[:-1] * slopes[1:]),
            self._boundary_rows[1] @ slopes[-2:],
        ), axis=None)
        deriv = jax.lax.linalg.tridiagonal_solve(*self._diagonals, rhs[:, None])[:, 0]
        left, right = h * deriv[:-1], h * deriv[1:]
        coefficients = jnp.stack((left, 3.0 * delta - 2.0 * left - right,
                                  left + right - 2.0 * delta))
        valid = jnp.all(valid_values) & jnp.all(jnp.isfinite(coefficients))
        return ResponseSpline(self._knots, self._first, self._last, logs, coefficients, valid)

    def __call__(self, late: ArrayLike, early: ArrayLike, *,
                 values: ArrayLike | None = None) -> jax.Array:
        return self.prepare(values)(late, early)


def lower_response(table: TabulatedR) -> TabulatedResponse:
    """Freeze a log-cubic grid; keep its nodal amplitudes differentiable.

    The linear system enforces continuity of the second derivative and the
    not-a-knot endpoint conditions for the first derivatives. It is solved
    in linear space and work per amplitude vector.
    """
    _require_x64()
    if type(table) is not TabulatedR:
        raise TypeError("lower_response requires a native TabulatedR")
    grid = table.t_grid
    if grid[0] < _TINY or np.any(table.values < _TINY):
        raise ValueError("JAX TabulatedR requires normal binary64 knots and amplitudes")
    knots = np.log(grid)
    h = np.diff(knots)
    start, end = knots[2] - knots[0], knots[-1] - knots[-3]
    dl = np.r_[0.0, h[1:], end]
    diagonal = np.r_[h[1], 2.0 * (h[:-1] + h[1:]), h[-2]]
    du = np.r_[start, h[:-1], 0.0]
    boundary = np.array([
        [(h[0] + 2.0 * start) * h[1] / start, h[0]**2 / start],
        [h[-1]**2 / end, (2.0 * end + h[-1]) * h[-2] / end],
    ])
    return TabulatedResponse(
        jnp.asarray(knots), jnp.asarray(h), tuple(map(jnp.asarray, (dl, diagonal, du))),
        jnp.asarray(boundary), float(grid[0]), float(grid[-1]), jnp.asarray(table.values),
    )

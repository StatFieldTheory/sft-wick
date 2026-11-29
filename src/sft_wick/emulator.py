"""Emulate the shape-dependent coefficients of a finite moment polynomial."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil
from numbers import Integral
from typing import NamedTuple

import numpy as np
from scipy.fft import dctn

from .moment_polynomial import MomentPolynomial

__all__ = ["MomentEstimate", "MomentPolynomialEmulator"]


class MomentEstimate(NamedTuple):
    """A moment and its calibrated absolute error bound."""

    value: object
    error_bound: object


def _box_and_degrees(bounds, degree):
    names = tuple(bounds)
    box = np.asarray(list(bounds.values()))
    if (
        not names or any(not isinstance(name, str) or not name for name in names)
        or box.shape != (len(names), 2) or box.dtype.kind not in "fiu"
    ):
        raise ValueError("bounds must map shape names to finite ordered pairs")
    box = box.astype(float)
    with np.errstate(over="ignore"):
        widths = box[:, 1] - box[:, 0]
    if not np.all(np.isfinite(box)) or not np.all(np.isfinite(widths) & (widths > 0)):
        raise ValueError("each shape interval must have finite positive width")
    degrees = (degree,) * len(names) if isinstance(degree, Integral) else tuple(degree)
    if len(degrees) != len(names) or any(
        isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n < 1
        for n in degrees
    ):
        raise ValueError("degree must give one positive integer per shape coordinate")
    return names, box, tuple(int(n) for n in degrees)


def _sample_rows(polynomials, template, expected, *, exact=False):
    if len(polynomials) != expected:
        raise ValueError(f"expected {expected} MomentPolynomial rows")
    parameters, orders = template.parameters, template.orders
    rows = []
    for poly in polynomials:
        if not isinstance(poly, MomentPolynomial):
            raise TypeError("training and calibration must contain MomentPolynomial rows")
        if (poly.parameters != parameters or poly.orders != orders
                or poly.reference != template.reference):
            raise ValueError("MomentPolynomial rows must share orders, parameters and reference values")
        row = {}
        for i, (order, powers, value) in enumerate(poly.terms):
            if order not in orders or len(powers) != len(parameters) or any(
                isinstance(k, (bool, np.bool_)) or not isinstance(k, Integral) or k < 0
                for k in powers
            ):
                raise ValueError("invalid MomentPolynomial term coordinates")
            term = order, tuple(powers)
            if term in row or np.iscomplexobj(value) or not np.isfinite(value):
                raise ValueError("MomentPolynomial terms must be unique and finite real")
            row[term] = poly._weights[i] if exact and poly._weights else float(value)
        rows.append(row)
    return rows


def _immutable(array):
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _spectral_coefficients(values, degrees):
    axes = tuple(range(len(degrees)))
    coefficients = dctn(values, type=1, axes=axes)
    for axis, degree in enumerate(degrees):
        factors = np.full(degree + 1, 1.0 / degree)
        factors[[0, -1]] *= 0.5
        shape = [1] * coefficients.ndim
        shape[axis] = len(factors)
        coefficients *= factors.reshape(shape)
    return coefficients


def _at_shape(spectrum, point, degrees, xp):
    for coordinate, degree in zip(point, degrees, strict=True):
        values = [xp.ones_like(coordinate)]
        if degree:
            values.append(coordinate)
            for _ in range(degree - 1):
                values.append(2 * coordinate * values[-1] - values[-2])
        spectrum = xp.tensordot(xp.stack(values), spectrum, axes=1)
    return spectrum


def _magnitude_bits(value, xp):
    """Inspect binary64 without a floating-point comparison of subnormals."""
    from jax import lax

    return lax.bitcast_convert_type(value, xp.uint64) & xp.uint64(0x7FFFFFFFFFFFFFFF)


def _checked_product(left, right, xp):
    """Multiply with an explicit contract for JAX's flush-to-zero platforms."""
    value = left * right
    normal = _magnitude_bits(value, xp) >= xp.uint64(0x0010000000000000)
    resolved = normal | (_magnitude_bits(left, xp) == 0) | (_magnitude_bits(right, xp) == 0)
    return value, xp.isfinite(value) & resolved


def _checked_add(left, right, xp):
    """Recognize exact zero sums separately from sums flushed to zero."""
    from jax import lax

    value = left + right
    sign = xp.uint64(0x8000000000000000)
    a, b = (lax.bitcast_convert_type(v, xp.uint64) for v in (left, right))
    exact_zero = ((a ^ b) == sign) | (((a | b) & ~sign) == 0)
    bits = _magnitude_bits(value, xp)
    resolved = (bits >= xp.uint64(0x0010000000000000)) | ((bits == 0) & exact_zero)
    return value, xp.isfinite(value) & resolved


def _amplitude_terms(scale, amplitudes, exponents, max_powers, xp):
    weights = xp.asarray(scale)
    resolved = xp.ones(exponents.shape[0], dtype=bool)
    for index, degree in enumerate(max_powers):
        value = amplitudes[index]
        bits = _magnitude_bits(value, xp)
        normal_or_zero = (bits == 0) | (bits >= xp.uint64(0x0010000000000000))
        resolved &= (exponents[:, index] == 0) | normal_or_zero
        for power in range(degree):
            factor = xp.where(exponents[:, index] > power, value, 1.0)
            weights, valid = _checked_product(weights, factor, xp)
            resolved &= valid
    return weights, resolved


def _array(value, shape, name, xp):
    array = xp.asarray(value)
    if array.shape != shape or array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be real with shape {shape}")
    return array.astype(xp.float64)


@dataclass(frozen=True, eq=False)
class MomentPolynomialEmulator:
    """Shape interpolation with exact amplitude powers.

    Use :meth:`training_grid` to generate the tensor grid, then compute one
    native :class:`MomentPolynomial` at each grid and calibration point.
    Calibration rows must come from a separate design. The certificate is
    a simultaneous, marginal split-conformal bound for the coefficients at
    an exchangeable new shape point. It is conditional on the physics and
    integration rule used to produce the rows and is an empirical error
    model for deterministic grids. The amplitude error uses a triangle
    inequality with absolute monomial weights. The possible amplitude
    powers must be the same throughout the shape box.
    """

    shape_parameters: tuple[str, ...]
    parameters: tuple[str, ...]
    reference: tuple[float, ...]
    orders: tuple[int, ...]
    degrees: tuple[int, ...]
    coverage: float
    calibration_size: int
    provenance: str | None
    _box: np.ndarray
    _spectrum: np.ndarray
    _term_orders: tuple[int, ...]
    _exponents: np.ndarray
    _max_powers: tuple[int, ...]
    _error_floor: np.ndarray
    _calibration_factor: float

    @staticmethod
    def training_grid(bounds, degree):
        """Return Chebyshev extrema in tensor order, last coordinate fastest."""
        _, box, degrees = _box_and_degrees(bounds, degree)
        axes = []
        for (low, high), n in zip(box, degrees, strict=True):
            unit = (np.cos(np.arange(n + 1) * np.pi / n) + 1.0) / 2.0
            axis = (1.0 - unit) * low + unit * high
            if np.any(np.diff(axis) >= 0):
                raise ValueError("shape grid nodes must be distinct in binary64")
            axes.append(axis)
        return np.column_stack([axis.ravel() for axis in np.meshgrid(*axes, indexing="ij")])

    @classmethod
    def fit(
        cls, bounds, degree, *, training, calibration_points, calibration,
        coverage=0.95, provenance=None,
    ):
        """Fit one surface per coefficient and calibrate a joint error bound.

        Supply `training` in :meth:`training_grid` order. The calibration
        design must be drawn independently of the fit and of held-out
        assessment. Record the numerical source in `provenance`.
        """
        names, box, degrees = _box_and_degrees(bounds, degree)
        if not np.isfinite(coverage) or not 0 < coverage < 1:
            raise ValueError("coverage must be between zero and one")
        training, calibration = tuple(training), tuple(calibration)
        points = _array(calibration_points, (len(calibration), len(names)), "calibration_points", np)
        if not np.all(np.isfinite(points) & (points >= box[:, 0]) & (points <= box[:, 1])):
            raise ValueError("calibration points must lie inside the shape box")
        if len(np.unique(points, axis=0)) != len(points):
            raise ValueError("calibration points must be distinct")
        grid = cls.training_grid(bounds, degrees)
        grid_points = set(map(tuple, grid))
        if any(tuple(point) in grid_points for point in points):
            raise ValueError("calibration points must be separate from the training grid")
        rank = ceil((len(calibration) + 1) * coverage)
        if rank > len(calibration):
            raise ValueError("too few calibration rows for a finite bound at requested coverage")
        if not training or not isinstance(training[0], MomentPolynomial):
            raise TypeError("training must contain MomentPolynomial rows")
        template = training[0]
        parameters, orders = template.parameters, template.orders
        train_rows = _sample_rows(training, template, len(grid))
        calibrate_rows = _sample_rows(calibration, template, len(points), exact=True)
        support = {term for row in train_rows for term in row}
        if any(set(row) - support for row in calibrate_rows):
            raise ValueError("calibration contains an amplitude term unseen during training")
        terms = sorted(support)

        def columns(rows):
            return np.asarray([[row.get(term, 0.0) for term in terms] for row in rows])

        tensor_shape = tuple(n + 1 for n in degrees) + (len(terms),)
        values = columns(train_rows).reshape(tensor_shape)
        spectrum = _spectral_coefficients(values, degrees) if terms else values
        if not np.all(np.isfinite(spectrum)):
            raise ValueError("coefficient range does not permit a finite spectrum")
        term_orders = tuple(order for order, _ in terms)
        exponents = np.asarray([powers for _, powers in terms], dtype=np.intp)
        exponents = exponents.reshape((len(terms), len(parameters)))
        max_powers = tuple(map(int, exponents.max(axis=0, initial=0)))
        peak = np.abs(values.reshape(len(grid), len(terms))).max(axis=0, initial=0)
        error_floor = np.maximum(np.finfo(float).eps * peak, np.finfo(float).tiny)
        provisional = cls(
            names, parameters, template.reference, orders, degrees, float(coverage),
            len(points), provenance, _immutable(box), _immutable(spectrum), term_orders,
            _immutable(exponents), max_powers, _immutable(error_floor), 0.0,
        )
        predictions, scales = zip(*(provisional._coefficients(point, np) for point in points))
        if not np.all(np.isfinite(predictions)):
            raise ValueError("coefficient range does not permit finite calibration predictions")
        if not np.all(np.isfinite(scales)):
            raise ValueError("coefficient range does not permit finite calibration scales")
        scores = []
        for row, prediction, scale in zip(calibrate_rows, predictions, scales, strict=True):
            maximum = max((
                abs(Fraction(row.get(term, 0.0)) - Fraction(float(value))) / Fraction(float(width))
                for term, value, width in zip(terms, prediction, scale, strict=True)
            ), default=Fraction(0))
            try:
                score = float(maximum)
            except OverflowError as error:
                raise ValueError("coefficient range does not permit finite calibration scores") from error
            scores.append(np.nextafter(score, np.inf) if score < maximum else score)
        factor = float(np.partition(scores, rank - 1)[rank - 1])
        if not np.isfinite(factor):
            raise ValueError("coefficient range does not permit a finite calibrated bound")
        return replace(provisional, _calibration_factor=factor)

    @property
    def bounds(self):
        """The pinned shape box in its declared coordinate order."""
        return dict(zip(self.shape_parameters, map(tuple, self._box), strict=True))

    def polynomial_at(self, shape):
        """Return the native amplitude polynomial and coefficient bounds.

        Bounds are keyed by `(order, exponent_tuple)` and calibrated in
        absolute coefficient units. The returned polynomial supports the
        native exact-power evaluation, gradients and Hessians.
        """
        point, _, valid = self._inputs(shape, None, None, np)
        if not valid:
            raise ValueError("shape must lie inside the fitted box")
        coefficients, scales = self._coefficients(point, np)
        powers = tuple(map(tuple, self._exponents.tolist()))
        keys = tuple(zip(self._term_orders, powers, strict=True))
        provenance = (("source", self.provenance),
                      ("shape", tuple(zip(self.shape_parameters, point.tolist(), strict=True))))
        polynomial = self._polynomial(coefficients, provenance)
        return polynomial, dict(zip(keys, map(float, self._bounds(scales)), strict=True))

    def _bounds(self, scales):
        bounds = self._calibration_factor * scales
        return np.nextafter(bounds, np.inf) if self._calibration_factor > 0 else bounds

    def _polynomial(self, coefficients, metadata=()):
        terms = tuple((order, tuple(powers), float(value)) for order, powers, value in
                      zip(self._term_orders, self._exponents.tolist(), coefficients, strict=True))
        return MomentPolynomial(self.parameters, self.reference, self.orders, terms, metadata)

    def _coefficients(self, shape, xp, *, spectrum=None, error_floor=None):
        box = xp.asarray(self._box)
        point = 2 * ((shape - box[:, 0]) / (box[:, 1] - box[:, 0])) - 1
        spectrum = xp.asarray(self._spectrum if spectrum is None else spectrum)
        predicted = _at_shape(spectrum, point, self.degrees, xp)
        reduced = tuple(n // 2 for n in self.degrees)
        trimmed = spectrum[tuple(slice(0, n + 1) for n in reduced)]
        low = _at_shape(trimmed, point, reduced, xp)
        floor = xp.asarray(self._error_floor if error_floor is None else error_floor)
        return predicted, xp.abs(predicted - low) + floor

    def _inputs(self, shape, amplitudes, order, xp):
        point = _array(shape, (len(self.shape_parameters),), "shape", xp)
        amplitude = _array(self.reference if amplitudes is None else amplitudes,
                           (len(self.parameters),), "amplitudes", xp)
        if order is not None and (
            isinstance(order, (bool, np.bool_)) or not isinstance(order, Integral)
            or order not in self.orders
        ):
            raise ValueError(f"order must be one of {self.orders}")
        box = xp.asarray(self._box)
        valid = xp.all(xp.isfinite(point) & (point >= box[:, 0]) & (point <= box[:, 1]))
        return point, amplitude, valid & xp.all(xp.isfinite(amplitude))

    def _estimate_jax(self, point, amplitudes, order, xp):
        from jax import lax

        columns = (np.arange(len(self._term_orders)) if order is None
                   else np.flatnonzero(np.asarray(self._term_orders) == order))
        if not len(columns):
            return MomentEstimate(xp.float64(0), xp.float64(0))
        spectrum = self._spectrum[..., columns]
        axes = tuple(range(len(self.degrees)))
        floor = self._error_floor[columns]
        peak = np.max(np.abs(spectrum), axis=axes)
        peak = np.where(peak > 0, np.maximum(peak, floor), 1.0)
        # An exact power-of-two scale stays with the amplitude product. The
        # shape polynomial and its cotangents are then dimensionless.
        _, exponent = np.frexp(peak)
        scale = np.ldexp(np.ones_like(peak), np.clip(exponent - 1, -1022, 1023))
        with np.errstate(under="ignore"):
            normalized = spectrum / scale
            floor = floor / scale
        absolute = np.abs(normalized)
        if np.any((spectrum != 0.0) & (absolute < np.finfo(float).tiny)):
            return MomentEstimate(xp.float64(xp.nan), xp.float64(xp.inf))
        coefficients, scales = self._coefficients(
            point, xp, spectrum=normalized, error_floor=floor,
        )
        exponents = self._exponents[columns]
        max_powers = self._max_powers if order is None else tuple(exponents.max(axis=0, initial=0))
        weights, powers_resolved = _amplitude_terms(
            scale, amplitudes, xp.asarray(exponents), max_powers, xp,
        )
        terms, terms_resolved = _checked_product(coefficients, weights, xp)
        # An all-small set can be raised by an exact power of two before
        # summation. Keep mixed scales in their original units so a small
        # term can still contribute a normal derivative beside a large term.
        tiny_scale = xp.float64(2.0**-512)
        sum_scale = lax.stop_gradient(xp.where(xp.max(xp.abs(terms)) < tiny_scale, tiny_scale, 1.0))
        normalized = terms / sum_scale

        def add(state, term):
            total, correction, resolved = state
            next_total, total_ok = _checked_add(total, term, xp)
            total_first = xp.abs(total) >= xp.abs(term)
            large = xp.where(total_first, total, term)
            small = xp.where(total_first, term, total)
            difference, diff_ok = _checked_add(large, -next_total, xp)
            error, error_ok = _checked_add(difference, small, xp)
            correction, correction_ok = _checked_add(correction, error, xp)
            return (next_total, correction,
                    resolved & total_ok & diff_ok & error_ok & correction_ok), None

        (total, correction, resolved), _ = lax.scan(
            add, (xp.float64(0), xp.float64(0), xp.bool_(True)), normalized,
        )
        normalized_value, total_ok = _checked_add(total, correction, xp)
        value, sum_resolved = _checked_product(normalized_value, sum_scale, xp)
        spectral_scale = np.sum(absolute, axis=axes)
        operations = 2 * (len(columns) + sum(max_powers)) + 16 * sum((n + 1)**2 for n in self.degrees)
        abs_weights = xp.abs(weights)
        weighted_spectrum, spectrum_resolved = _checked_product(
            xp.asarray(spectral_scale), abs_weights, xp,
        )
        roundoff, roundoff_resolved = _checked_product(
            xp.float64(np.finfo(float).eps * operations), xp.sum(weighted_spectrum), xp,
        )
        bound_resolved = roundoff_resolved & xp.all(spectrum_resolved)
        bound = roundoff
        if self._calibration_factor:
            weighted_scales, scales_resolved = _checked_product(scales, abs_weights, xp)
            calibrated, calibrated_resolved = _checked_product(
                xp.float64(self._calibration_factor), xp.sum(weighted_scales), xp,
            )
            bound_resolved &= calibrated_resolved & xp.all(scales_resolved)
            bound += calibrated
        valid = resolved & total_ok & sum_resolved & xp.all(powers_resolved & terms_resolved)
        value = xp.where(valid, value, xp.nan)
        bound = xp.where(valid & bound_resolved & xp.isfinite(bound), bound, xp.inf)
        return MomentEstimate(value, bound)

    def _host_inputs(self, shape, amplitudes, order):
        point, amplitude, valid = self._inputs(shape, amplitudes, order, np)
        if not valid:
            raise ValueError("shape must lie inside the fitted box; amplitudes must be finite")
        return point, amplitude

    def _estimate_host(self, point, amplitude, order):
        coefficients, scales = self._coefficients(point, np)
        model = self._polynomial(coefficients)
        value = model.evaluate(amplitude, order=order)
        # Use the same exact finite polynomial algebra for the absolute sum.
        bounds = self._bounds(scales)
        try:
            error = self._polynomial(bounds).evaluate(np.abs(amplitude), order=order)
        except (ValueError, OverflowError):
            error = np.inf
        if error > 0:
            # Both predictions are rounded to binary64 at the public boundary.
            error = np.nextafter(error, np.inf) + 2.0 * np.finfo(float).eps * (abs(value) + error)
        return MomentEstimate(value, error)

    def estimate(self, shape, amplitudes=None, *, order=None):
        """Return a scalar NumPy evaluation and a calibrated absolute bound."""
        point, amplitude = self._host_inputs(shape, amplitudes, order)
        return self._estimate_host(point, amplitude, order)

    def evaluate(self, shape, amplitudes=None, *, order=None):
        """Evaluate an in-box shape with the indicated native amplitude powers."""
        return self.estimate(shape, amplitudes, order=order).value

    def estimate_jax(self, shape, amplitudes=None, *, order=None):
        """Differentiable evaluation with a checked binary64 numerical domain.

        Outside the box, both fields are NaN. Unsafe amplitude or value
        arithmetic returns a NaN value with infinite error. A value can
        have infinite error when only the bound is outside binary64 range.
        """
        from .jax._program import _require_x64
        import jax.numpy as jnp

        _require_x64()
        point, amplitude, valid = self._inputs(shape, amplitudes, order, jnp)
        # A flushed negative subnormal must not pass the lower bound at zero.
        normal_or_zero = (_magnitude_bits(point, jnp) == 0) | (
            _magnitude_bits(point, jnp) >= jnp.uint64(0x0010000000000000)
        )
        valid &= jnp.all(normal_or_zero)
        point = jnp.where(valid, point, jnp.asarray(self._box[:, 0]))
        result = self._estimate_jax(point, amplitude, order, jnp)
        return MomentEstimate(*(jnp.where(valid, item, jnp.nan) for item in result))

    def evaluate_jax(self, shape, amplitudes=None, *, order=None):
        """Traceable in-box moment for a likelihood with a bounded prior."""
        return self.estimate_jax(shape, amplitudes, order=order).value

    def evaluate_or_exact(self, shape, amplitudes=None, *, exact, atol=0.0, rtol=0.0, order=None):
        """Use the host exact callback when the approximation is uncertified.

        The callback receives `(shape, amplitudes, order)`. Its error budget
        belongs to the callback. The emulator rejects shapes outside its box.
        """
        if not all(np.isfinite(x) and x >= 0 for x in (atol, rtol)):
            raise ValueError("atol and rtol must be finite and nonnegative")
        point, amplitude = self._host_inputs(shape, amplitudes, order)
        requested_amplitudes = self.reference if amplitudes is None else amplitudes
        try:
            result = self._estimate_host(point, amplitude, order)
        except (ValueError, OverflowError, FloatingPointError):
            return exact(shape, requested_amplitudes, order)
        # A conservative lower bound on the size of the reference moment.
        magnitude = max(abs(result.value) - result.error_bound, 0.0)
        if np.isfinite(result.value) and result.error_bound <= atol + rtol * magnitude:
            return result.value
        return exact(shape, requested_amplitudes, order)

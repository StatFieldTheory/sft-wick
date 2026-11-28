"""Explicit diagnostics and Borel–Padé estimates for a perturbative series.

An estimate reports the spread of nearby Padé orders, numerical quadrature
error, positive-axis pole ambiguity, and propagated input errors. The band
is a diagnostic interval, with no universal guarantee on truncation bias.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import TYPE_CHECKING

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.interpolate import pade
from scipy.linalg import LinAlgWarning
from scipy.special import gammaln

from ._opt import VariationalResult, hartree_shift, select_fac, select_pms

__all__ = [
    "DombSykes", "OptimalTruncation", "PadeApproximant", "ResummedValue", "SeriesData",
    "VariationalResult", "borel_pade", "domb_sykes", "hartree_shift", "optimal_truncation",
    "select_fac", "select_pms",
]

if TYPE_CHECKING:
    from .workflow.result import SweepResult


def _real_array(values, name: str) -> np.ndarray:
    array = np.asarray(values)
    if (
        array.ndim != 1 or array.size == 0 or array.dtype.kind not in "iuf"
        or not np.all(np.isfinite(array))
    ):
        raise ValueError(f"{name} must be a nonempty sequence of finite real numbers.")
    array = array.astype(float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be representable in float64.")
    return array


def _ray_settings(ray: Mapping[str, int] | None) -> tuple[tuple[str, int], ...]:
    if ray is None:
        return ()
    if (
        not isinstance(ray, Mapping) or not ray
        or any(not isinstance(name, str) or not name for name in ray)
        or any(isinstance(power, bool) or not isinstance(power, Integral) or power < 1
               for power in ray.values())
    ):
        raise ValueError("ray must map vertex names to positive integer powers.")
    return tuple((name, int(power)) for name, power in sorted(ray.items()))


@dataclass(frozen=True, init=False)
class SeriesData:
    """Coefficients of a one-parameter series, starting at power zero.

    For a sweep with a ray such as `{"F": 1, "K": 2}`, the coupling
    tensors are the values at epsilon=1. Each F contributes one power of
    epsilon and each K contributes two. Errors are nonnegative numerical
    uncertainty scales. Omit them for deterministic coefficient arrays.
    """

    coeffs: tuple[float, ...]
    errors: tuple[float, ...]
    ray: tuple[tuple[str, int], ...]
    key: tuple[tuple[str, object], ...]

    def __init__(
        self,
        coeffs: Sequence[float],
        errors: Sequence[float] | None = None,
        *,
        ray: Mapping[str, int] | None = None,
        key: Mapping[str, object] | None = None,
    ) -> None:
        values = _real_array(coeffs, "coeffs")
        error = np.zeros_like(values) if errors is None else _real_array(errors, "errors")
        if error.shape != values.shape or np.any(error < 0.0):
            raise ValueError("errors must be nonnegative and match coeffs in length.")
        if key is not None and not isinstance(key, Mapping):
            raise ValueError("key must be a mapping of sweep coordinates.")
        object.__setattr__(self, "coeffs", tuple(map(float, values)))
        object.__setattr__(self, "errors", tuple(map(float, error)))
        object.__setattr__(self, "ray", _ray_settings(ray))
        object.__setattr__(self, "key", () if key is None else tuple(key.items()))

    @classmethod
    def from_sweep(
        cls,
        sweep: SweepResult,
        *,
        ray: Mapping[str, int] | None = None,
        key: Mapping[str, object] | None = None,
    ) -> SeriesData:
        """Build one series, selecting a point by its sweep coordinates."""
        matches = cls._sweep_series(sweep, ray=ray, key=key)
        if len(matches) != 1:
            raise ValueError("Select a single sweep point using key.")
        return matches[0]

    @classmethod
    def from_sweep_all(
        cls, sweep: SweepResult, *, ray: Mapping[str, int] | None = None,
    ) -> tuple[SeriesData, ...]:
        """Build one series per sweep point in sweep order."""
        return cls._sweep_series(sweep, ray=ray, key=None)

    @classmethod
    def _sweep_series(cls, sweep, *, ray, key) -> tuple[SeriesData, ...]:
        powers = dict(_ray_settings(ray))
        if getattr(sweep, "_method", None) == "gauss_legendre" and not sweep.gl_error:
            raise ValueError("A Gauss–Legendre sweep needs gl_error or n_gauss='auto'.")
        frame = sweep.to_dataframe()
        coords = [*sweep.position_keys, "t_final", *sweep.external_time_keys, *sweep.component_keys]
        required = {*coords, "order", "diagram_idx", "vertex_type", "value", "error"}
        if frame.empty or not required.issubset(frame.columns):
            raise ValueError("SeriesData needs sweep rows with coordinates, values and errors.")
        if key is not None:
            if not isinstance(key, Mapping) or not key.keys() <= set(coords):
                raise ValueError("key must map sweep coordinate names to selected values.")
            for coord, value in key.items():
                frame = frame.loc[frame[coord].map(lambda candidate: candidate == value)]
        if frame.empty:
            raise ValueError("No sweep point matches key.")
        if frame.duplicated(subset=[*coords, "order", "diagram_idx"]).any():
            raise ValueError("A sweep series cannot include duplicate diagram rows at one point.")
        # Distinct-name labels such as FK do not distinguish FFK from
        # FKK, so group using actual multidegrees when present.
        degrees = getattr(sweep, "_vertex_degrees", None)
        if not powers:
            if degrees is None:
                channels = {label for label in frame["vertex_type"].dropna() if label}
            else:
                channels = {name for degree in degrees.values() if degree is not None
                            for name, _ in degree}
            if len(channels) > 1:
                raise ValueError("A multiple-vertex sweep requires a declared ray.")
        results = []
        for point, group in frame.groupby(coords, sort=False, dropna=False):
            orders = set(group["order"])
            if any(isinstance(order, bool) or not isinstance(order, Integral)
                   or order < 0 for order in orders):
                raise ValueError("Sweep orders must be nonnegative integers.")
            last = max(orders)
            if orders != set(range(last + 1)):
                raise ValueError("A sweep series requires consecutive evaluated orders starting at zero.")
            ray_last = last * min(powers.values(), default=1)
            values = np.zeros(ray_last + 1)
            errors = np.zeros_like(values)
            columns = ["order", "diagram_idx", "vertex_type", "value", "error"]
            for order, diagram_id, label, value, error in group[columns].itertuples(
                index=False, name=None,
            ):
                if not isinstance(error, Real) or not math.isfinite(error) or error < 0:
                    raise ValueError("A sweep row has no finite nonnegative error estimate.")
                if powers:
                    order = _ray_degree(order, diagram_id, label, powers, degrees)
                if order <= ray_last:
                    values[order] += value
                    # Sum magnitudes so common quadrature nodes do not
                    # cause an independence assumption within an order.
                    errors[order] += error
            point = tuple(value.item() if isinstance(value, np.generic) else value for value in point)
            results.append(cls(values, errors, ray=ray, key=dict(zip(coords, point))))
        return tuple(results)


def _ray_degree(order, diagram_id, label, ray, degrees) -> int:
    if order == 0 or label is None or (
        isinstance(label, float) and math.isnan(label)
    ):
        return order * min(ray.values())
    if degrees is not None:
        degree = degrees.get((order, diagram_id))
        if degree is None:
            raise ValueError("A sweep diagram has no homogeneous vertex multidegree.")
        if not dict(degree).keys() <= ray.keys():
            missing = sorted(dict(degree).keys() - ray.keys())
            raise ValueError(f"Missing vertex powers in ray: {missing}.")
        if sum(count for _, count in degree) != order:
            raise ValueError("Ray projection requires one named vertex occurrence per perturbative order.")
        return sum(ray[name] * count for name, count in degree)

    # Legacy rows can be used when every named vertex has the same power
    # (or the channel explicitly contains a single named vertex).
    uniform = len(set(ray.values())) == 1
    # A channel can list multiple distinct names without a separator.
    # An exact match such as FK can therefore also denote F plus K.
    lengths = {0}
    for name in sorted(ray.keys() - {label}):
        lengths.update(length + len(name) for length in tuple(lengths)
                       if label.startswith(name, length))
    composite = order > 1 and bool(label) and len(label) in lengths
    if label in ray and (uniform or not composite):
        return order * ray[label]
    if uniform and composite:
        return order * min(ray.values())
    raise ValueError("This legacy sweep does not record the multidegree needed by the ray.")


@dataclass(frozen=True)
class DombSykes:
    """Fit of c[n] / (n c[n-1]) against 1/n."""

    orders: tuple[int, ...]
    ratios: tuple[float, ...]
    growth_rate: float | None
    borel_singularity: float | None
    slope: float | None


def domb_sykes(series: SeriesData, *, tail: int = 6) -> DombSykes:
    """Estimate factorial growth and the signed leading Borel singularity."""
    if isinstance(tail, bool) or not isinstance(tail, Integral) or tail < 3:
        raise ValueError("tail must be an integer of at least three.")
    c = series.coeffs
    orders = tuple(n for n in range(1, len(c)) if c[n - 1] and c[n])[-tail:]
    if not orders:
        return DombSykes((), (), None, None, None)
    ratios = tuple(c[n] / n / c[n - 1] for n in orders)
    if len(orders) < 3 or not all(map(math.isfinite, ratios)):
        safe_ratios = tuple(ratio for ratio in ratios if math.isfinite(ratio))
        safe_orders = tuple(n for n, ratio in zip(orders, ratios) if math.isfinite(ratio))
        return DombSykes(safe_orders, safe_ratios, None, None, None)
    magnitude = max(map(abs, ratios))
    if magnitude == 0.0:
        return DombSykes(orders, ratios, 0.0, None, 0.0)
    x = 1.0 / np.array(orders)
    scaled_ratios = np.asarray(ratios) / magnitude
    scaled_slope, scaled_intercept = map(float, np.polyfit(x, scaled_ratios, deg=1))
    slope, intercept = scaled_slope * magnitude, scaled_intercept * magnitude
    if not math.isfinite(slope) or not math.isfinite(intercept):
        return DombSykes(orders, ratios, None, None, None)
    singularity = 1.0 / intercept if intercept else math.inf
    return DombSykes(orders, ratios, abs(intercept),
                     singularity if math.isfinite(singularity) else None, slope)


@dataclass(frozen=True)
class OptimalTruncation:
    """Partial sum before the least nonzero term, and its magnitude."""

    order: int
    value: float
    remainder_estimate: float
    at_boundary: bool


def _real(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number.")
    return float(value)


def optimal_truncation(series: SeriesData, epsilon: float) -> OptimalTruncation:
    """Find the least available nonzero term after the constant coefficient."""
    epsilon = _real(epsilon, "epsilon")
    c = series.coeffs
    if epsilon == 0.0 or not any(c[1:]):
        return OptimalTruncation(len(c) - 1, c[0], 0.0, True)
    log_epsilon = math.log(abs(epsilon))
    magnitudes = {n: math.log(abs(c[n])) + n * log_epsilon
                  for n in range(1, len(c)) if c[n]}
    least = min(magnitudes, key=magnitudes.__getitem__)
    terms = [c[0]]
    try:
        for n in range(1, least):
            if n in magnitudes:
                sign = -c[n] if epsilon < 0.0 and n % 2 else c[n]
                terms.append(math.copysign(math.exp(magnitudes[n]), sign))
        value = math.fsum(terms)
        remainder = math.exp(magnitudes[least])
    except OverflowError as exc:
        raise ValueError("Truncation exceeds float64 range.") from exc
    return OptimalTruncation(least - 1, value, remainder, least == len(c) - 1)


@dataclass(frozen=True)
class PadeApproximant:
    """An individual estimate and the diagnostics used to admit it."""

    numerator_order: int
    denominator_order: int
    value: float | None = None
    quadrature_error: float | None = None
    positive_poles: tuple[float, ...] = ()
    pole_ambiguity: float | None = None
    refused_reason: str | None = None
    near_axis_peaks: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class ResummedValue:
    """Median of accepted estimates with a diagnostic uncertainty band."""

    value: float | None
    band: tuple[float, float] | None
    method: str
    approximants: tuple[PadeApproximant, ...]
    diagnostics: DombSykes
    refused_reason: str | None = None


def _pade_degrees(coeff_count, approximants) -> tuple[tuple[int, int], ...]:
    if approximants is None:
        # Use near-diagonal approximants at the latest two known orders.
        return tuple(
            (total - den, den)
            for total in range(max(2, coeff_count - 2), coeff_count)
            for den in range(1, total)
            if abs(total - 2 * den) <= 1
        )
    degrees = tuple(tuple(pair) for pair in approximants)
    if not degrees or any(
        len(pair) != 2 or any(
            isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in pair
        ) or sum(pair) >= coeff_count for pair in degrees
    ):
        raise ValueError("Padé degrees must be positive integer pairs covered by the series.")
    if len(set(degrees)) != len(degrees):
        raise ValueError("Padé degree pairs must be unique.")
    return degrees


def _laplace_integral(num, den, roots, peaks) -> tuple[float, float, float]:
    """Compute a real Cauchy principal value and sum lateral ambiguities."""
    pole_terms = []
    values = []
    errors = []
    start = 0.0

    def regular(s):
        return np.exp(-s) * num(s) / den(s)

    # A positive nearly-real conjugate pair can create a narrow, high
    # peak on the contour. Adaptive quadrature might never sample it.
    # Integrate each such neighborhood after deflating the quadratic.
    neighborhoods = sorted([*((root, 0.0) for root in roots), *peaks])
    for index, (center, width) in enumerate(neighborhoods):
        bound = min(1.0, 0.5 * center)
        if index:
            bound = min(bound, (center - neighborhoods[index - 1][0]) / 3.0)
        if index + 1 < len(neighborhoods):
            bound = min(bound, (neighborhoods[index + 1][0] - center) / 3.0)
        left, right = center - bound, center + bound
        if bound <= 1e-9 * max(1.0, center) or not left < center < right:
            raise ValueError("unresolved or overlapping pole neighborhoods")

        if width:
            peak_value, peak_error = _integrate_conjugate_peak(num, den, center, width, bound)
        else:
            deflated, _ = np.polydiv(den, np.poly1d([1.0, -center]))
            amplitude = num(center) / deflated(center)
            if not np.isfinite(amplitude):
                raise ValueError("ill-conditioned positive real pole")
            pole_terms.append(math.pi * abs(amplitude) * math.exp(-center))

            def numerator(s):
                return np.exp(-s) * num(s) / deflated(s)

            peak_value, peak_error = quad(
                numerator, left, right, weight="cauchy", wvar=center,
                epsabs=1e-11, epsrel=1e-9, limit=100,
            )

        split = [start + 40.0] if left - start > 40.0 else None
        value, error = quad(
            regular, start, left, points=split, epsabs=1e-11, epsrel=1e-9, limit=100,
        )
        values.extend((value, peak_value))
        errors.extend((error, peak_error))
        start = right

    value, error = quad(regular, start, np.inf, epsabs=1e-11, epsrel=1e-9, limit=100)
    return math.fsum([*values, value]), math.fsum([*errors, error]), math.fsum(pole_terms)


def _integrate_conjugate_peak(num, den, center, width, bound) -> tuple[float, float]:
    roundoff = np.finfo(float).eps
    if width <= np.sqrt(roundoff) * max(1.0, center):
        raise ValueError("conjugate pole width is below root resolution")
    quadratic = np.poly1d([1.0, -2.0 * center, center**2 + width**2])
    deflated, _ = np.polydiv(den, quadratic)
    polynomial, remainder = np.polydiv(num, den)

    def peak_numerator(s):
        return math.exp(-s) * remainder(s) / deflated(s)

    # The even central term is exactly integrable. Subtracting it
    # symmetrically cancels the local linear term, leaving a smooth
    # remainder even as the peak narrows.
    offset = peak_numerator(center)
    peak = 2.0 * offset * math.atan2(bound, width) / width

    def smooth_remainder(x):
        positive = peak_numerator(center + x)
        negative = peak_numerator(center - x)
        singular = (positive + negative - 2.0 * offset) / (x * x + width * width)
        return singular + (
            math.exp(-center - x) * polynomial(center + x)
            + math.exp(-center + x) * polynomial(center - x)
        )

    regular, quad_error = quad(smooth_remainder, 0.0, bound, epsabs=1e-11, epsrel=1e-9)
    # Resolving width involves a difference of squared root scales.
    # Carry that roundoff amplification into the numerical budget.
    root_error = 4.0 * roundoff * max(1.0, center)**2 * abs(peak) / width**2
    return peak + regular, quad_error + root_error


def _borel_coefficients(values, epsilon) -> np.ndarray:
    count = np.arange(len(values))
    log_values = np.full(values.shape, -np.inf)
    np.log(np.abs(values), out=log_values, where=values != 0.0)
    log_coeffs = log_values + count * math.log(abs(epsilon)) - gammaln(count + 1)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if len(values) <= 171:
            factorials = np.array([math.factorial(index) for index in count], dtype=float)
            direct = values / factorials * np.power(abs(epsilon), count)
        else:
            direct = np.full(values.shape, np.nan)
    use_log = (~np.isfinite(direct)) | ((direct == 0.0) & (values != 0.0))
    direct[use_log] = np.sign(values[use_log]) * np.exp(log_coeffs[use_log])
    if epsilon < 0.0:
        direct *= (-1.0) ** count
    return direct


def _approximate(
    coeffs, epsilon, degree, pole_tolerance, absolute_tolerance,
) -> PadeApproximant:
    m, n = degree
    # Fit the Borel transform on the actual integration ray:
    # R(s) matches sum c[k] epsilon**k s**k / k!.
    poles = ()
    peaks = ()
    try:
        with warnings.catch_warnings():
            for warning in (LinAlgWarning, IntegrationWarning, RuntimeWarning):
                warnings.simplefilter("error", warning)
            borel_coeffs = _borel_coefficients(coeffs[:m + n + 1], epsilon)
            numerator, denominator = pade(borel_coeffs, n, m)
            roots = np.roots(denominator)
            poles = tuple(sorted(float(root.real) for root in roots
                                 if root.real > 0.0 and root.imag == 0.0))
            peaks = tuple(sorted((float(root.real), float(root.imag)) for root in roots
                                 if root.real > 0.0 and
                                 0.0 < root.imag < 0.1 * min(1.0, root.real)))
            value, error, ambiguity = _laplace_integral(numerator, denominator, poles, peaks)
            if not np.all(np.isfinite([value, error, ambiguity])):
                raise ValueError("nonfinite quadrature")
    except (ValueError, ArithmeticError, np.linalg.LinAlgError,
            LinAlgWarning, IntegrationWarning, RuntimeWarning) as exc:
        return PadeApproximant(
            m, n, positive_poles=poles, refused_reason=str(exc), near_axis_peaks=peaks,
        )
    refused = None
    if ambiguity > absolute_tolerance + pole_tolerance * abs(value):
        refused = "positive-axis pole ambiguity exceeds tolerance"
    return PadeApproximant(
        m, n, float(value), float(error), poles, float(ambiguity), refused, peaks,
    )


def _accepted(coeffs, epsilon, degrees, pole_tolerance, absolute_tolerance):
    candidates = tuple(
        _approximate(coeffs, epsilon, degree, pole_tolerance, absolute_tolerance)
        for degree in degrees
    )
    return candidates, tuple(candidate for candidate in candidates if candidate.refused_reason is None)


def borel_pade(
    series: SeriesData,
    epsilon: float,
    *,
    relative_tolerance: float = 0.03,
    absolute_tolerance: float = 0.0,
    pole_tolerance: float = 0.01,
    bootstrap_samples: int = 64,
    seed: int = 0,
    approximants: Sequence[tuple[int, int]] | None = None,
) -> ResummedValue:
    """Estimate a Laplace integral with refusal on unresolved uncertainty.

    The central estimate is the median of admitted approximants. The
    deterministic band encloses their values, quadrature errors and
    positive-axis pole ambiguities. A parametric bootstrap propagates the
    supplied per-coefficient uncertainty scales under an independent-error
    model. All limits are relative to the estimated result, plus the
    optional absolute tolerance for observables near zero.
    """
    epsilon = _real(epsilon, "epsilon")
    relative_tolerance = _real(relative_tolerance, "relative_tolerance")
    absolute_tolerance = _real(absolute_tolerance, "absolute_tolerance")
    pole_tolerance = _real(pole_tolerance, "pole_tolerance")
    if min(relative_tolerance, absolute_tolerance, pole_tolerance) < 0.0:
        raise ValueError("Borel–Padé tolerances must be nonnegative.")
    if (
        isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, Integral)
        or bootstrap_samples < 16
    ):
        raise ValueError("bootstrap_samples must be an integer of at least 16.")
    method = "borel_pade"
    diagnostics = domb_sykes(series)
    if epsilon == 0.0:
        c0, e0 = series.coeffs[0], series.errors[0]
        return _finite_band(c0, e0, method, (), diagnostics)
    degrees = _pade_degrees(len(series.coeffs), approximants)
    values = np.asarray(series.coeffs)
    candidates, active = _accepted(values, epsilon, degrees, pole_tolerance, absolute_tolerance)
    if any((candidate.near_axis_peaks or candidate.positive_poles) and candidate.value is None
           for candidate in candidates):
        return ResummedValue(
            None, None, method, candidates, diagnostics, "a pole on or near the contour could not be resolved",
        )
    if not active:
        reason = "no Padé approximants passed" if degrees else "at least three coefficients required"
        return ResummedValue(None, None, method, candidates, diagnostics, reason)
    estimates = sorted(candidate.value for candidate in active)
    middle = len(estimates) // 2
    center = estimates[middle] if len(estimates) % 2 else (
        0.5 * estimates[middle - 1] + 0.5 * estimates[middle]
    )
    radius = max(abs(candidate.value - center) + candidate.quadrature_error + candidate.pole_ambiguity
                 for candidate in active)
    tolerance = absolute_tolerance + relative_tolerance * abs(center)
    if radius > tolerance:
        return ResummedValue(
            None, None, method, candidates, diagnostics, "Padé spread or pole ambiguity exceeds tolerance",
        )

    if any(series.errors):
        random = np.random.default_rng(seed)
        shifts = []
        accepted_degrees = tuple((candidate.numerator_order, candidate.denominator_order)
                                 for candidate in active)
        for sample in random.normal(values, series.errors, size=(bootstrap_samples, len(values))):
            _, draw = _accepted(sample, epsilon, accepted_degrees, pole_tolerance, absolute_tolerance)
            if len(draw) == len(active):
                # Include bootstrap movement of each candidate rather
                # than letting a stable median hide an unstable branch.
                shifts.append(max(abs(candidate.value - base.value)
                                  for candidate, base in zip(draw, active)))
        if len(shifts) < 0.9 * bootstrap_samples:
            return ResummedValue(
                None, None, method, candidates, diagnostics, "too many bootstrap replicates refused",
            )
        radius += float(np.quantile(shifts, 0.95))
        if radius > tolerance:
            return ResummedValue(None, None, method, candidates, diagnostics, "bootstrap band exceeds tolerance")

    return _finite_band(center, radius, method, candidates, diagnostics)


def _finite_band(center, radius, method, candidates, diagnostics) -> ResummedValue:
    band = (center - radius, center + radius)
    if not all(map(math.isfinite, band)):
        return ResummedValue(
            None, None, method, candidates, diagnostics, "uncertainty band exceeds float64 range",
        )
    return ResummedValue(center, band, method, candidates, diagnostics)

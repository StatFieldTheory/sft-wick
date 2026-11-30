"""Conditional statistical models for the omitted perturbative terms."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import ceil, expm1, fsum, hypot, isfinite, log, nextafter, prod, sqrt
from numbers import Integral
from typing import Literal

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp
from scipy.stats import t as student_t

from ..workflow.result import ErrorBudget, Result, SweepResult

Growth = Literal["geometric", "factorial"]


def _array(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be real")
    array = array.astype(float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def drift_scale(system, elapsed, equal_time_variance):
    """Dimensionless local drift from response memory and Gaussian variance.

    For a single bare local vertex, take the largest component row sum of
    `τ_a |F_ab…| σ_b … / σ_a`, with `τ_a = ∫₀ᵀ exp(-γ_a s) ds`.
    The positive Gaussian component variances must refer to the same time
    and spatial site. This scale is unchanged by separate positive changes
    of field units and by a common change of time units.
    """
    from ..workflow.specs import DiagonalA

    if system.explicit_R is not None:
        raise ValueError("drift_scale requires the native response without an explicit_R override")
    vertices = system.vertices
    if (type(system.linear) is not DiagonalA or callable(system.linear.gamma)
            or len(vertices) != 1 or callable(vertices[0].coupling)
            or vertices[0].n_legs < 3 or system.nonlocal_vertices
            or system.multiplicative_vertices or system.km_vertices or system.grouped_vertices):
        raise ValueError("drift_scale requires one static nonlinear local drift and constant DiagonalA")
    gamma = _array(system.linear.gamma, "gamma")
    variances = _array(equal_time_variance, "equal_time_variance")
    time = _array(elapsed, "elapsed")
    coupling = _array(vertices[0].coupling, "coupling")
    if (time.ndim != 0 or time < 0 or gamma.shape != variances.shape or gamma.ndim != 1
            or np.any(gamma < 0) or np.any(variances <= 0)):
        raise ValueError("supply a nonnegative elapsed time and positive variance per component")
    # Compute a dimensionless memory shape, then keep the physical factors
    # separate until the component row is in dimensionless units. A tiny
    # memory or a large row sum alone need not be representable in those units.
    duration = float(time)
    sd = tuple(Fraction(x) for x in np.sqrt(variances).tolist())
    inputs = tuple(prod(sd[i] for i in indices) for indices in np.ndindex(coupling.shape[1:]))
    maximum = Fraction(0)
    for rate, sigma, row in zip(gamma.tolist(), sd, coupling, strict=True):
        depth = rate * duration
        if depth <= 1.0:
            shape = -expm1(-depth) / depth if depth else 1.0
            memory = Fraction(duration) * Fraction(shape)
        else:
            memory = Fraction(-expm1(-depth)) / Fraction(rate)
        row_sum = sum(Fraction(abs(c)) * scale for c, scale in zip(row.ravel().tolist(), inputs, strict=True))
        maximum = max(maximum, memory * row_sum / sigma)
    try:
        result = float(maximum)
    except OverflowError as error:
        raise ValueError("the local drift scale does not fit in binary64") from error
    if result == 0.0 and maximum:
        raise ValueError("the local drift scale does not fit in binary64")
    return result


def _coordinates(coordinates, n):
    points = _array(coordinates, "coordinates")
    if points.ndim == 1:
        points = points[:, None]
    if points.ndim != 2 or points.shape[0] != n or points.shape[1] == 0:
        raise ValueError("coordinates must be a point-by-coordinate array")
    return points


def _series(terms, q, reference, coordinates, min_terms):
    terms = _array(terms, "terms")
    q, reference = _array(q, "q"), _array(reference, "reference")
    if terms.ndim != 2 or not terms.shape[0] or terms.shape[1] < min_terms:
        raise ValueError(f"terms must have a row per point and at least {min_terms} orders")
    n = terms.shape[0]
    if q.shape != (n,) or reference.shape != (n,) or np.any(q < 0) or np.any(reference <= 0):
        raise ValueError("supply one nonnegative q and positive reference per point")
    if np.any(terms[q == 0, 1:] != 0):
        raise ValueError("nonzero corrections cannot have q=0")
    return terms, q, reference, _coordinates(coordinates, n)


def _log_scaled_q(q, multiplier):
    # Near one, logging the product avoids cancellation between two large
    # logs. Outside the normal range use the sum of logs to retain scale.
    with np.errstate(divide="ignore", over="ignore", under="ignore"):
        product = q * multiplier
        normal = np.isfinite(product) & (product >= np.finfo(float).tiny)
        return np.where(normal, np.log(product), np.log(q) + log(multiplier))


def _log_weight(log_q, index, step, growth):
    power = log_q * (index * step)
    if growth == "factorial":
        power += gammaln(index + 1.0)
    return power


def _log_gram(log_q, first, stop, step, growth):
    """Log Gram matrix of the omitted dimensionless coefficient weights."""
    log_product = step * (log_q[:, None] + log_q)
    if stop is None:
        return first * log_product - np.log(-np.expm1(log_product))
    total = np.full_like(log_product, -np.inf)
    for index in range(first, stop):
        term = index * log_product
        if growth == "factorial":
            term += 2.0 * gammaln(index + 1.0)
        total = np.logaddexp(total, term)
    return total


def _log_kernel(x, length_scale):
    log_correlation = np.zeros((len(x), len(x)))
    for axis, length in zip(x.T, length_scale, strict=True):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            separation = axis[:, None] - axis
            distance = separation / length
            if np.any(np.isinf(separation)):
                scaled = axis / length
                # An overflowing difference has opposite-sign operands.
                # Dividing their magnitudes first may retain its scale.
                distance = np.where(np.isinf(separation), scaled[:, None] - scaled, distance)
            log_correlation -= (0.5 * distance) * distance
    return log_correlation


@dataclass(frozen=True)
class TruncationEstimate:
    """Marginal posterior of one modelled truncation remainder."""

    degrees_of_freedom: float
    scales: tuple[float, ...]
    weights: tuple[float, ...]
    breakdown: str | None

    @property
    def sd(self) -> float | None:
        """Posterior standard deviation, or None if a diagnostic refused it."""
        if self.breakdown is not None:
            return None
        df = self.degrees_of_freedom
        return hypot(*(sqrt(w) * s for w, s in zip(self.weights, self.scales, strict=True))) * sqrt(
            df / (df - 2.0),
        )

    def half_width(self, probability: float) -> float | None:
        """Half-width of a central posterior interval about the partial sum."""
        if not 0 < probability < 1:
            raise ValueError("probability must be between 0 and 1")
        if self.breakdown is not None:
            return None
        scales = np.asarray(self.scales)
        weights = np.asarray(self.weights)
        nonzero = (scales > 0) & (weights > 0)
        if not np.any(nonzero):
            return 0.0
        df = self.degrees_of_freedom
        if scales.size == 1:
            return float(scales[0] * student_t.isf((1 - probability) / 2, df))
        atom = fsum(weights[~nonzero])
        if probability <= atom:
            return 0.0
        log_scales = np.log(scales[nonzero])
        tail = 1.0 - probability
        unit_width = float(student_t.isf(tail / (2 * (1.0 - atom)), df))
        if unit_width == 0.0:
            return 0.0
        lower = float(log_scales.min()) + log(unit_width)
        upper = float(log_scales.max()) + log(unit_width)

        def residual(log_width):
            with np.errstate(over="ignore", under="ignore"):
                ratio = np.exp(log_width - log_scales)
            return tail - float(weights[nonzero] @ (2.0 * student_t.sf(ratio, df)))

        if residual(lower) >= 0:
            log_width = lower
        elif residual(upper) <= 0:
            log_width = upper
        else:
            log_width = brentq(residual, lower, upper)
        return float(np.exp(log_width))


@dataclass(frozen=True)
class PadeTruncationEstimate:
    """A resummed value with calibrated absolute interval radii."""

    center: float | None
    probabilities: tuple[float, ...]
    radii: tuple[float, ...]
    breakdown: str | None = None

    @property
    def sd(self) -> None:
        """An interval fit does not specify a posterior variance."""
        return None

    def half_width(self, probability: float) -> float | None:
        """Return the radius for one of the calibrated probabilities."""
        if probability not in self.probabilities:
            raise ValueError("probability was not calibrated")
        if self.breakdown is not None:
            return None
        return self.radii[self.probabilities.index(probability)]

    def interval(self, probability: float) -> tuple[float, float] | None:
        radius = self.half_width(probability)
        if radius is None or self.center is None:
            return None
        return (nextafter(self.center - radius, -float("inf")),
                nextafter(self.center + radius, float("inf")))


@dataclass(frozen=True)
class TruncationPrediction:
    """Marginals and joint posterior covariance in input-point order.

    Posterior covariance rows and columns corresponding to refused
    predictions contain NaN. Finite accepted blocks are positive
    semidefinite up to rounding. A marginal interval model supplies no
    joint covariance.
    """

    estimates: tuple[TruncationEstimate | PadeTruncationEstimate, ...]
    covariance: np.ndarray | None = field(repr=False, compare=False)
    target: str
    order_step: int
    known_terms: tuple[tuple[float, ...], ...] = field(repr=False)


@dataclass(frozen=True)
class TruncationModel:
    """Fit a shared-variance GP to calculated reduced coefficients.

    Every included perturbative coefficient after the leading term is an
    independent GP draw conditional on a common variance. The correlation
    over points is a fixed squared-exponential kernel, and the variance has
    a scaled-inverse-chi-square prior. Positive Q multipliers, if supplied,
    have an initially uniform discrete prior and are updated by the
    coefficient likelihood alone. The leading term supplies a reference
    scale and is excluded from scale fitting.
    """

    order_step: int
    growth: Growth
    length_scale: tuple[float, ...]
    degrees_of_freedom: float
    q_multipliers: tuple[float, ...]
    weights: tuple[float, ...]
    variance_scales: tuple[float, ...]

    @classmethod
    def fit(
        cls, terms, q, reference, coordinates, *, order_step: int = 1,
        growth: Growth = "geometric", length_scale=1.0,
        prior_df: float = 3.0, prior_scale: float = 1.0, q_multipliers=(1.0,),
        nugget: float = 1e-8,
    ) -> TruncationModel:
        """Condition on a consecutive prefix with spacing `order_step`.

        Input rows are points; columns hold the signed contributions at
        orders 0, `order_step`, `2 * order_step`, etc. Order spacing of two
        represents an even-only expansion. The independent per-point
        reference is positive and has the observable's units. Set kernel
        lengths in the same units as `coordinates`.
        """
        if (not isinstance(order_step, Integral) or isinstance(order_step, (bool, np.bool_))
                or order_step < 1 or growth not in ("geometric", "factorial")):
            raise ValueError("expected a positive order_step and geometric or factorial growth")
        if (not isfinite(prior_df) or prior_df <= 2 or not isfinite(prior_scale)
                or prior_scale <= 0 or not isfinite(nugget) or nugget <= 0):
            raise ValueError("prior_df must exceed 2 and prior_scale and nugget must be positive")
        terms, q, reference, x = _series(terms, q, reference, coordinates, 2)
        multipliers = _array(q_multipliers, "q_multipliers")
        if (multipliers.ndim != 1 or not multipliers.size or np.any(multipliers <= 0)
                or np.unique(multipliers).size != multipliers.size):
            raise ValueError("q_multipliers must be distinct positive numbers")
        lengths = _array(length_scale, "length_scale")
        if lengths.ndim == 0:
            lengths = np.broadcast_to(lengths, (x.shape[1],))
        if lengths.shape != (x.shape[1],) or np.any(lengths <= 0):
            raise ValueError("length_scale must be positive, with one value per coordinate")

        active = q > 0
        if not np.any(active):
            # The zero drift fixes every correction to zero independently of
            # the coefficient variance and Q multiplier. It has no likelihood.
            variance = float(prior_scale) * float(prior_scale)
            if not isfinite(variance) or variance == 0.0:
                raise ValueError("posterior variance does not fit in binary64")
            weights = (1.0 / len(multipliers),) * len(multipliers)
            return cls(int(order_step), growth, tuple(lengths), prior_df, tuple(multipliers),
                       weights, (variance,) * len(multipliers))
        x, q, reference = x[active], q[active], reference[active]
        corrections = terms[active, 1:]
        corr = np.exp(_log_kernel(x, lengths))
        np.fill_diagonal(corr, 1.0 + nugget)
        factor = cholesky(corr, lower=True)
        k = np.arange(1, terms.shape[1])
        df = prior_df + corrections.size
        scales, evidence = [], []
        log_reference = np.log(reference[:, None])
        prior_sum = log(prior_df) + 2.0 * log(prior_scale)
        with np.errstate(divide="ignore"):
            log_corrections = np.log(np.abs(corrections))
        for multiplier in multipliers:
            log_q = _log_scaled_q(q, multiplier)[:, None]
            log_weights = log_reference + _log_weight(log_q, k, order_step, growth)
            with np.errstate(over="ignore", under="ignore"):
                reduced = np.sign(corrections) * np.exp(log_corrections - log_weights)
            if np.any(~np.isfinite(reduced)):
                raise ValueError("reduced coefficients do not fit in binary64")
            white = solve_triangular(factor, reduced, lower=True)
            with np.errstate(divide="ignore", over="ignore", under="ignore"):
                log_updated = np.logaddexp(prior_sum, logsumexp(2.0 * np.log(np.abs(white))))
                scales.append(float(np.exp(log_updated - log(df))))
            # Q-dependent Jacobian of the original coefficient likelihood.
            evidence.append(-df / 2.0 * log_updated - float(np.sum(log_weights)))
        if not np.all(np.isfinite(scales)) or min(scales) <= 0:
            raise ValueError("posterior variance does not fit in binary64")
        if not np.all(np.isfinite(evidence)):
            raise ValueError("coefficient likelihood does not fit in binary64")
        probabilities = np.exp(np.asarray(evidence) - logsumexp(evidence))
        return cls(int(order_step), growth, tuple(lengths), df, tuple(multipliers),
                   tuple(probabilities), tuple(scales))

    def predict(self, terms, q, reference, coordinates, *, target_order: int | None = None):
        """Estimate a finite omitted sum, or an explicitly modelled remainder.

        A geometric model with no target sums the modelled coefficient law
        to infinity. A factorial model with no target estimates only the
        first omitted term as a proxy for the full asymptotic remainder.
        A finite target uses precisely the indicated omitted coefficients.
        """
        terms, q, reference, x = _series(terms, q, reference, coordinates, 3)
        if len(self.length_scale) != x.shape[1]:
            raise ValueError("prediction coordinates must match the fitted coordinate dimensions")
        first = terms.shape[1]
        last_known = self.order_step * (first - 1)
        if target_order is not None and (
            not isinstance(target_order, Integral) or isinstance(target_order, (bool, np.bool_))
            or target_order % self.order_step or target_order <= last_known
        ):
            raise ValueError("target_order must be a later order on the same order grid")

        conditional_scales = np.zeros((len(q), len(self.weights)))
        active = q > 0
        reasons = np.full(len(q), None, dtype=object)
        previous, latest = np.abs(terms[:, -2]), np.abs(terms[:, -1])
        reasons[active & (latest >= previous)] = "order_not_decreasing"
        if self.growth == "factorial":
            # Under factorial growth the next ratio is (k+1)/k times
            # the last measured ratio. Refuse a model extrapolation
            # already beyond its estimated least term.
            threshold = (first - 1.0) / first
            nearing_minimum = (latest >= threshold * previous) & (latest < previous)
            reasons[active & nearing_minimum] = "factorial_next_term_not_decreasing"
        if target_order is None and self.growth == "geometric":
            converges = _log_scaled_q(q, max(self.q_multipliers)) < 0.0
            reasons[active & ~converges] = "geometric_q_at_or_above_one"
        good = np.equal(reasons, None)
        q_good = q[good]
        log_reference = np.log(reference[good])
        finite = target_order is not None or self.growth == "factorial"
        if target_order is not None:
            stop, target = target_order // self.order_step + 1, f"order_{target_order}_partial_sum"
        elif finite:
            stop, target = first + 1, "first_omitted_term_proxy"
        else:
            stop, target = None, "convergent_geometric_remainder"
        # All tail and mixture contributions are nonnegative. Keep the
        # full dimensional scale in log space until the final conversion.
        # A small Q power or correlation can be offset by large units.
        log_covariance = np.full((len(q_good), len(q_good)), -np.inf)
        units = log_reference[:, None] + log_reference
        for i, (multiplier, probability, scale) in enumerate(
            zip(self.q_multipliers, self.weights, self.variance_scales, strict=True)
        ):
            if probability == 0.0:
                continue
            log_q = _log_scaled_q(q_good, multiplier)
            log_tail = _log_gram(log_q, first, stop, self.order_step, self.growth)
            log_component = units + log_tail + log(scale)
            with np.errstate(over="ignore", under="ignore"):
                scales = np.exp(0.5 * np.diag(log_component))
            if np.any(~np.isfinite(scales) | ((scales == 0) & (q_good > 0))):
                raise ValueError("predictive interval scale does not fit in binary64")
            conditional_scales[good, i] = scales
            log_covariance = np.logaddexp(log_covariance, log(probability) + log_component)
        df = self.degrees_of_freedom
        log_covariance += _log_kernel(x[good], self.length_scale) + log(df / (df - 2.0))
        with np.errstate(over="ignore", under="ignore"):
            block = np.exp(log_covariance)
        if np.any(~np.isfinite(block) | np.isnan(log_covariance)) or np.any(
            (np.diag(block) == 0) & (q_good > 0)
        ):
            raise ValueError("predictive covariance does not fit in binary64")
        covariance = np.full((len(q), len(q)), np.nan)
        covariance[np.ix_(good, good)] = block
        covariance.setflags(write=False)
        estimates = tuple(
            TruncationEstimate(self.degrees_of_freedom, tuple(row), self.weights, reason)
            for row, reason in zip(conditional_scales, reasons, strict=True)
        )
        return TruncationPrediction(
            estimates, covariance, target, self.order_step,
            tuple(tuple(float(value) for value in row) for row in terms),
        )


def _pade_rows(terms):
    rows = _array(terms, "terms")
    if rows.ndim != 2 or rows.shape[1] != 5 or rows.shape[0] == 0:
        raise ValueError("supply one row per point with signed terms from order zero through four")
    return rows


def _pade_moves(row):
    if row[0] <= 0.0:
        raise ValueError("nonpositive_leading_term")
    if (np.any(row[1:] * np.array([-1, 1, -1, 1]) <= 0.0)
            or np.any(np.abs(row[1:]) >= np.abs(row[:-1]))):
        raise ValueError("pade_requires_alternating_decreasing_terms")
    # Strip the observable units and the first-order coupling scale before
    # extracting the positive continued fraction by repeated reciprocals.
    with np.errstate(invalid="raise", over="raise", under="raise", divide="raise"):
        normalized = row / row[0]
        step = -normalized[1]
        series = (normalized / step ** np.arange(5)).tolist()
        coefficients = []
        while len(series) > 1:
            a = -series[1]
            if not isfinite(a) or a <= 0.0:
                raise ValueError("pade_requires_positive_continued_fraction")
            inverse = [1.0]
            for k in range(1, len(series)):
                inverse.append(-fsum(series[j] * inverse[k - j] for j in range(1, k + 1)))
            series = [coefficient / a for coefficient in inverse[1:]]
            coefficients.append(a * step)

        numerators, denominators = [0.0, 1.0], [1.0, 1.0]
        for a in coefficients:
            numerators.append(numerators[-1] + a * numerators[-2])
            denominators.append(denominators[-1] + a * denominators[-2])
        _, _, _, q2, q3, q4 = denominators
        # For adjacent convergents Δ_k = prod(a_1,...,a_k)/(Q_k Q_(k-1)).
        # This preserves a resolvable radius even when the values round alike.
        width = row[0] * (np.prod(coefficients) / (q3 * q4))
        ratio = coefficients[-1] * q2 / q4
        center = row[0] * (numerators[-1] / q4)
    return float(center), float(width), float(ratio)


@dataclass(frozen=True)
class PadeTruncationModel:
    """Empirical Padé remainder intervals from a signed order-four prefix.

    Calibration uses ratios of successive changes in the [1/1], [1/2]
    and [2/2] Padé predictions. Apply the fitted quantiles to the last
    change and center the interval at the [2/2] prediction. The fit uses
    only perturbative terms. Check transfer of the ratios on independent
    references in the intended observable and model family.
    """

    probabilities: tuple[float, ...]
    multipliers: tuple[float, ...]
    calibration_size: int

    @classmethod
    def fit(cls, terms, *, probabilities=(0.68, 0.95)) -> PadeTruncationModel:
        """Fit on calibration rows with alternating, decreasing corrections."""
        probabilities = tuple(float(p) for p in probabilities)
        if not probabilities or any(not 0.0 < p < 1.0 for p in probabilities):
            raise ValueError("supply one or more probabilities strictly between zero and one")
        scores = []
        for row in _pade_rows(terms):
            _, width, ratio = _pade_moves(row)
            if width <= 0.0 or ratio <= 0.0:
                raise ValueError("Padé calibration requires resolvable nonzero successive changes")
            scores.append(ratio)
        if not all(map(isfinite, scores)):
            raise ValueError("nonfinite Padé calibration score")
        n = len(scores)
        ranks = [ceil((n + 1) * p) - 1 for p in probabilities]
        if max(ranks) >= n:
            raise ValueError("too few rows for the requested calibration probabilities")
        ordered = sorted(scores)
        return cls(probabilities, tuple(ordered[i] for i in ranks), n)

    def predict(self, terms) -> TruncationPrediction:
        """Predict marginal intervals and flag poles or unresolved changes."""
        rows = _pade_rows(terms)
        estimates = []
        for row in rows:
            try:
                center, last, ratio = _pade_moves(row)
                if ratio <= 0.0 or last <= 0.0:
                    raise ValueError("unresolved_pade_change")
                radii = tuple(last * factor for factor in self.multipliers)
                radius = max(radii)
                if (not isfinite(center)
                        or not all(isfinite(r) and r > 0.0 for r in radii)
                        or not isfinite(nextafter(center + radius, float("inf")))
                        or not isfinite(nextafter(center - radius, -float("inf")))):
                    raise ValueError("ill_conditioned_pade")
                estimate = PadeTruncationEstimate(center, self.probabilities, radii)
            except (FloatingPointError, OverflowError):
                estimate = PadeTruncationEstimate(None, self.probabilities, (), "ill_conditioned_pade")
            except ValueError as error:
                estimate = PadeTruncationEstimate(None, self.probabilities, (), str(error))
            estimates.append(estimate)
        return TruncationPrediction(
            tuple(estimates), None, "pade_resummed_marginal", 1,
            tuple(tuple(map(float, row)) for row in rows),
        )


def with_error_budget(
    result: Result | SweepResult, prediction: TruncationPrediction, *, c_table_delta=None,
) -> Result | SweepResult:
    """Attach an explicit modelled error budget to a Result or SweepResult.

    For a sweep, the prediction rows follow the sweep's sorted point
    coordinates from `totals()`, with the order column removed. Each budget
    annotates the final included order. Supply a nonnegative C-table
    refinement difference for each point when it has been measured.
    """
    n = len(prediction.estimates)
    estimates = prediction.estimates
    expected = prediction.known_terms
    orders = tuple(range(0, len(expected[0]) * prediction.order_step, prediction.order_step))
    if c_table_delta is None:
        deltas = (None,) * n
    else:
        array = _array(c_table_delta, "c_table_delta")
        if array.ndim == 0:
            array = np.full(n, float(array))
        if array.shape != (n,) or np.any(array < 0):
            raise ValueError("c_table_delta must be nonnegative, with one value per point")
        deltas = tuple(float(delta) for delta in array)

    def make_budget(numerical, kind, index):
        value = float(numerical) if numerical is not None and isfinite(numerical) else None
        return ErrorBudget(value, kind, deltas[index], estimates[index], prediction.target)

    if isinstance(result, Result):
        if n != 1 or set(result.by_order) != set(orders) or (
            tuple(result.by_order[order] for order in orders) != expected[0]
        ):
            raise ValueError("prediction prefix does not match the Result")
        details = result.to_dict()
        return replace(result, error_budget=make_budget(
            details.get("error"), details.get("error_kind"), 0,
        ))
    if not isinstance(result, SweepResult):
        raise TypeError("result must be a Result or SweepResult")

    points = result._point_columns()
    totals = result._totals(points + ["order"])
    keys, matched = [], []
    for key, rows in totals.groupby(points, sort=True):
        if tuple(rows["order"]) != orders:
            raise ValueError("the sweep needs the same consecutive orders at each point")
        keys.append(key if isinstance(key, tuple) else (key,))
        matched.append(tuple(rows["value"]))
    if tuple(matched) != expected:
        raise ValueError("prediction prefix does not match the SweepResult point order")
    diagnostics = result._totals(points)
    num = diagnostics.get("error", [None] * n)
    kinds = diagnostics.get("error_kind", [None] * n)
    budgets = tuple(
        ((*key, orders[-1]), make_budget(error, kind, i))
        for i, (key, error, kind) in enumerate(zip(keys, num, kinds, strict=True))
    )
    return replace(result, _error_budgets=budgets)

"""Continuous-path information for fully observed, additively driven diffusions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Set
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import warnings

import numpy as np
from scipy.linalg import cho_solve

from ._accurate_sum import real_sum
from ._derivative_coordinates import zero_initial_law
from ._path_moments import exponential_sum, gaussian_wick_integral, generator_integrals
from ._path_wick import interacting_wick_integrals, wick_score_evaluator
from .workflow import (
    ConstantImpulse, DampedCosineTemporal, DiagonalA, ExponentialTemporal,
    GaussianTemporal, Matern32Temporal, SeparableRotation, SeparableTranslation,
    Sigma2, System,
)


@dataclass(frozen=True)
class SpatialImpulse(Sigma2):
    """Time-independent additive white noise with spatial covariance rate `kernel(x, y)`.

    The deterministic kernel takes two site coordinates and returns their N by N
    covariance block per unit time. Reversing the sites transposes the block.
    """

    kernel: Callable
    homogeneity = "general"

    def build_callable(self, n_components):
        def sigma2(x, t, y):
            return self.kernel(x, y)
        return sigma2


@dataclass(frozen=True, eq=False)
class PathFisherResult:
    """Drift information through a specified moment order on a finite time interval.

    `by_order[k]` is the coefficient at interaction order k. The sum in
    `matrix` estimates the full-path information. A truncated sum need not bound
    the information of a summary statistic. By default the finite moment
    equations give each coefficient directly. On an explicit Wick quadrature
    grid, `n_gauss` and `n_time` record the inner and outer node counts.
    """

    parameters: tuple[str, ...]
    coordinates: tuple[tuple, ...]
    sites: tuple
    interval: tuple[float, float]
    by_order: np.ndarray
    n_gauss: int | None
    n_time: int | None
    c_source: str
    correlation_condition: float

    @property
    def matrix(self) -> np.ndarray:
        """Sum over all reported orders in the named parameter basis."""
        return np.apply_along_axis(real_sum, 0, self.by_order)


def _integer(value, name, minimum=0):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _numeric_input(value, error):
    """Choose a common NumPy dtype only when it represents every supplied number."""
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(error)
    if isinstance(value, (list, tuple)) and array.dtype.kind == "f":
        raw = np.asarray(value, dtype=object)
        # Python and NumPy integer scalars can lose a unit when a sibling
        # float or unsigned integer causes the whole array to promote.
        for a, b in zip(raw.flat, array.flat):
            if isinstance(a, (int, np.integer)) and int(a) != int(b):
                return np.array([x.item() if isinstance(x, np.generic) else x
                                 for x in raw.flat], dtype=object).reshape(array.shape)
    return array


def _sites(values):
    if isinstance(values, (Set, Mapping, str, bytes)):
        raise ValueError("sites must be an ordered sequence of real coordinates")
    result = []
    shape = None
    for value in values:
        point = _numeric_input(value, "sites must contain finite scalar or vector coordinates")
        if point.ndim > 1 or point.size == 0:
            raise ValueError("sites must contain finite scalar or vector coordinates")
        if shape is not None and point.shape != shape:
            raise ValueError("all sites must have the same coordinate dimension")
        shape = point.shape
        result.append(point.item() if point.ndim == 0 else tuple(point.tolist()))
    if not result:
        raise ValueError("sites must contain at least one site")
    if len(set(result)) != len(result):
        raise ValueError("duplicate sites yield a singular diffusion matrix")
    return tuple(result)


def _directions(params, n_components):
    if not isinstance(params, Mapping) or not params:
        raise ValueError("params must map parameter names to drift coordinates")
    directions = []
    for name, coord in params.items():
        if not isinstance(name, str) or not name:
            raise ValueError("each drift parameter needs a nonempty name")
        if not isinstance(coord, (list, tuple)) or not coord:
            raise ValueError("use ('gamma', a) or ('F', a, b, c) for a drift coordinate")
        kind, *indices = coord
        if not ((kind == "gamma" and len(indices) == 1) or (kind == "F" and len(indices) == 3)):
            raise ValueError("only drift coordinates ('gamma', a) and ('F', a, b, c) are supported")
        ix = tuple(_integer(k, "component index") for k in indices)
        if max(ix) >= n_components:
            raise ValueError(f"component index in {coord!r} exceeds the field dimension")
        directions.append((kind, *ix))
    return tuple(directions)


def _check_observation(observed, n_sites, n_components):
    if observed is None:
        return
    full = set(product(range(n_sites), range(n_components)))
    message = "full observation requires every (site index, component index) exactly once"
    supplied = []
    for pair in observed:
        if not isinstance(pair, (list, tuple, np.ndarray)) or np.shape(pair) != (2,):
            raise ValueError(message)
        supplied.append(tuple(_integer(index, "observation index") for index in pair))
    if len(supplied) != len(full) or set(supplied) != full:
        raise ValueError(message)


def _model_rates(system):
    if (type(system.linear) is not DiagonalA or system.explicit_R is not None
            or callable(system.linear.gamma)):
        raise ValueError("path_fisher requires constant diagonal linear drift")
    if not zero_initial_law(system.initial_state):
        raise ValueError("path_fisher requires a fixed zero initial state")
    if system.nonlocal_vertices or system.grouped_vertices or system.km_vertices:
        raise ValueError("path_fisher supports only local drift and additive Gaussian white noise")
    for vertex in system.vertices:
        if (vertex.n_legs != 3 or callable(vertex.coupling)
                or np.asarray(vertex.coupling).dtype.kind not in "iuf"
                or not np.all(np.isfinite(vertex.coupling))):
            raise ValueError("interaction vertices must be real, finite, static quadratic drift tensors")
    smooth = system.noise.kappa2
    if (type(smooth) not in (SeparableTranslation, SeparableRotation)
            or type(smooth.temporal) not in (
                ExponentialTemporal, GaussianTemporal, DampedCosineTemporal, Matern32Temporal)
            or smooth.temporal.lam != 0):
        raise ValueError("path_fisher requires pure white noise with a known zero smooth kernel")
    if type(system.noise.sigma2) not in (ConstantImpulse, SpatialImpulse):
        raise ValueError("known time-independent additive white noise requires ConstantImpulse or SpatialImpulse")

    supplied = np.asarray(system.linear.gamma)
    if (supplied.ndim > 1 or not supplied.size or supplied.dtype.kind not in "iuf"
            or not np.all(np.isfinite(supplied))):
        raise ValueError("diagonal drift rates must be a finite real scalar or vector")
    # Match the scalar response of DiagonalA for any isotropic spelling.
    # Anisotropic rates keep their original precision in the moment equations.
    rates = system.linear._static_rates()
    if system.linear.is_iso_R:
        rates = rates[:1]
    exact = [Fraction(*r.as_integer_ratio()) for r in rates]
    return np.broadcast_to(np.array(exact, dtype=object), (system.n_components,))


def _diffusion(system, sites):
    """Sample each spatial block once. Whiten in component units before the SPD test."""
    n = system.n_components
    white = system.noise.sigma2
    impulse = white.build_callable(n)
    positions = sites
    if isinstance(sites[0], tuple):
        # Compare both endpoints in the same representation, also inside
        # callbacks that use componentwise NumPy comparisons.
        positions = _numeric_input(sites, "sites must contain finite coordinates")
    constant_block = None
    if type(white) is ConstantImpulse:
        constant_block = _numeric_input(white.amplitude, "diffusion rate must be finite and real")
        if constant_block.ndim == 0:
            constant_block = np.diag(np.repeat(constant_block, n))
    exact_entries = {}
    blocks = np.empty((len(sites), len(sites), n, n))
    for i, x in enumerate(positions):
        for j, y in enumerate(positions):
            x_arg = x.copy() if isinstance(x, np.ndarray) else x
            y_arg = y.copy() if isinstance(y, np.ndarray) else y
            block = (constant_block if constant_block is not None else
                     _numeric_input(impulse(x_arg, system.t_min, y_arg),
                                    "each diffusion block must be a finite real component covariance matrix"))
            if block.shape != (n, n):
                raise ValueError("each diffusion block must be a finite real component covariance matrix")
            blocks[i, j] = block
            if block.dtype.kind in "iuO" or block.dtype.itemsize > 8:
                for a, b in np.ndindex(block.shape):
                    value = block.item(a, b)
                    exact = Fraction(*value.as_integer_ratio())
                    if exact != float(blocks[i, j, a, b]):
                        exact_entries[i * n + a, j * n + b] = exact
    size = len(sites) * n
    q = blocks.transpose(0, 2, 1, 3).reshape(size, size)
    if np.any(q.diagonal() <= 0):
        raise ValueError("the joint diffusion must be positive definite")
    # Scale each site-component separately. Binary exponents still work for
    # subnormal inputs; dividing both axes in one step preserves correlations.
    unit = np.frexp(np.sqrt(q.diagonal()))[1] - 1
    with np.errstate(over="ignore", invalid="ignore"):
        normalized = np.ldexp(q, -unit[:, None] - unit[None, :])
        scale = np.sqrt(normalized.diagonal())
        corr = normalized / scale[:, None] / scale[None, :]
    if np.any((q != 0) & (corr == 0)):
        raise ValueError("diffusion correlations exceed the representable range")
    if not np.isfinite(corr).all() or not np.allclose(corr, corr.T, rtol=1e-12, atol=1e-14):
        raise ValueError("the joint diffusion must be finite and symmetric across sites and components")
    corr = (corr + corr.T) * 0.5
    spectrum = np.linalg.eigvalsh(corr)
    if spectrum[0] <= np.finfo(float).eps * size * spectrum[-1]:
        raise ValueError("the joint diffusion is singular or not numerically positive definite")
    condition = float(spectrum[-1] / spectrum[0])
    if condition > 1 / np.sqrt(np.finfo(float).eps):
        warnings.warn("ill-conditioned diffusion correlation: contraction of raw moments "
                      "can lose more than half the working precision", RuntimeWarning, stacklevel=3)
    if exact_entries:
        # Preserve differences smaller than one binary64 ulp in the input Q.
        # Its eigenvalue screen remains in standardized floating units.
        exact_q = np.empty((size, size), dtype=object)
        for i, j in np.ndindex(q.shape):
            value = exact_entries.get((i, j), Fraction(q[i, j]))
            exact_q[i, j] = value * Fraction(2) ** -int(unit[i] + unit[j])
        exact_q = (exact_q + exact_q.T) / 2
        return exact_q, _inverse_spd_rational(exact_q), unit, condition
    correlation_precision = cho_solve((np.linalg.cholesky(corr), True), np.eye(size))
    # Work with the same normalized covariance in the moment law and precision.
    normalized = (normalized + normalized.T) * 0.5
    precision = correlation_precision / scale[:, None] / scale[None, :]
    return normalized, precision, unit, condition


def _inverse_spd_rational(matrix):
    """Invert a positive definite rational covariance without rounding its entries."""
    n = len(matrix)
    left = matrix.copy()
    right = np.eye(n, dtype=int).astype(object)
    for i in range(n):
        pivot = left[i, i]
        if pivot <= 0:
            raise ValueError("the joint diffusion must be positive definite")
        left[i] /= pivot
        right[i] /= pivot
        for j in range(n):
            if j != i and left[j, i]:
                scale = left[j, i]
                left[j] -= scale * left[i]
                right[j] -= scale * right[i]
    return right


class _MarginalMoments:
    """Integrated exponential sums per order, with separate binary field units."""

    def __init__(self, system, gamma, covariance, units, duration, order, grid):
        self.system = system
        self.gamma = gamma
        self.covariance = covariance
        self.units = units
        self.duration = duration
        self.order = order
        self.grid = grid
        self.cache = {}
        self.source = "ito_generator" if grid is None else "closed_form:user"
        # The generator depends on the coefficient of each commutative monomial.
        # Combine repeated tensor input permutations and vertices before tracing.
        terms = defaultdict(Fraction)
        if order:
            for vertex in system.vertices:
                tensor = _numeric_input(vertex.coupling, "drift tensor must be finite and real")
                for a, b, c in zip(*np.nonzero(tensor)):
                    # Integers can distinguish adjacent coefficients above 2**53.
                    value = tensor.item(a, b, c)
                    terms[a, min(b, c), max(b, c)] += Fraction(*value.as_integer_ratio())
        self.drift = [[] for _ in gamma]
        for (a, b, c), coefficient in terms.items():
            if coefficient:
                self.drift[a].append((b, c, coefficient))

    def __call__(self, legs):
        # At each site only backward drift dependencies influence a raw moment.
        # Noise contractions remove legs, so cannot introduce an extra field.
        legs = tuple(sorted(legs))
        # Centered Gaussian driving leaves only orders k with even degree + k.
        active_order = self.order - (len(legs) + self.order) % 2
        if active_order < 0:
            return [{}], [0]
        sites = sorted({p for p, _ in legs})
        active = set(legs)
        frontier = active
        terms = []
        for _ in range(active_order):
            children = set()
            for p, a in sorted(frontier):
                for b, c, coefficient in self.drift[a]:
                    terms.append((p, a, b, c, coefficient))
                    children.update(((p, b), (p, c)))
            frontier = children - active
            if not frontier:
                break
            active.update(frontier)
        components = sorted({c for _, c in active})
        n = len(components)
        indices = {c: i for i, c in enumerate(components)}
        relabel = {p: i for i, p in enumerate(sites)}
        local_legs = tuple((relabel[p], indices[c]) for p, c in legs)
        flat = [p*len(self.gamma) + c for p in sites for c in components]
        blocks = self.covariance[np.ix_(flat, flat)].reshape(
            len(sites), n, len(sites), n).transpose(0, 2, 1, 3)

        rates = self.gamma[components]
        field_units = self.units.reshape(-1, len(self.gamma))
        # Scale dyadic coefficients as exact ratios. Two vertices may give
        # H+1 in one drift and H in another even when H+1 cannot fit a float.
        factors = []
        for p, a, b, c, coefficient in terms:
            shift = int(field_units[p, b] + field_units[p, c] - field_units[p, a])
            factors.append((relabel[p], indices[a], indices[b], indices[c],
                            coefficient * Fraction(2) ** shift))
        powers = [abs(c.numerator).bit_length() - c.denominator.bit_length()
                  for *_, c in factors]
        if powers and (max(powers) - min(powers) + 1)*active_order > -np.finfo(float).minexp:
            raise ValueError("reachable drift products exceed the common numerical range")
        orders = tuple(range(active_order + 1)) if factors else (0,)
        block_key = tuple(blocks.flat) if blocks.dtype == object else blocks.tobytes()
        key = (local_legs, tuple(rates), block_key, tuple(factors))
        if key not in self.cache:
            if self.grid is None:
                values = generator_integrals(rates, blocks, factors, self.duration, orders, local_legs)
            else:
                inner, outer = self.grid
                values = [gaussian_wick_integral(rates, blocks, self.duration, outer, local_legs)]
                if len(orders) > 1:
                    values.extend(interacting_wick_integrals(
                        rates, blocks, factors, self.duration, orders[1:], local_legs, inner, outer))
            self.cache[key] = values
        power = sum(int(field_units[p, a]) for p, a in legs)
        return self.cache[key], [power] * len(orders)


def path_fisher(system: System, params: Mapping, *, sites, t_final: float, max_order: int = 2,
                observed=None, n_gauss: int | None = None,
                n_time: int | None = None) -> PathFisherResult:
    """Integrate drift-score products for continuous observation of a whole finite state.

    Each named coordinate in `params` is either `("gamma", a)` for damping or
    `("F", a, b, c)` for the coefficient of the single monomial
    `phi[b]*phi[c]` in drift component a. Swapping b and c gives the same
    direction. Varying two equal off-diagonal tensor entries together doubles it.
    `sites` defines the ordered finite system. `observed=None` observes it all;
    an explicit observation lists every (site index, component index) pair.

    The initial state at system.t_min is zero. The Gaussian driving is additive,
    white and parameter-independent, with a known positive definite joint
    covariance per unit time. Local drift has constant diagonal damping and
    optional static quadratic vertices. The caller's diffusion must exist over
    the interval with a square-integrable drift score for the path-likelihood
    interpretation. Nonlinear results are perturbative through `max_order`.
    By default the finite Itô moment equations are evolved over the full
    interval. Supplying either `n_gauss` or `n_time` selects explicit Wick
    quadrature. The other grid then defaults to 12 inner or 16 outer nodes.
    """
    sites = _sites(sites)
    n = system.n_components
    _check_observation(observed, len(sites), n)
    coords = _directions(params, n)
    order = _integer(max_order, "max_order")
    wick_grid = n_gauss is not None or n_time is not None
    inner = 12 if n_gauss is None else _integer(n_gauss, "n_gauss", 2)
    outer = 16 if n_time is None else _integer(n_time, "n_time", 2)
    if any(np.ndim(t) != 0 or np.asarray(t).dtype.kind not in "iuf" for t in (system.t_min, t_final)):
        raise ValueError("t_min and t_final must be real scalar times")
    start, end = (np.asarray(t).item() for t in (system.t_min, t_final))
    if not (np.isfinite(start) and np.isfinite(end)):
        raise ValueError("t_final must be finite and later than the finite system.t_min")
    # Subtract the supplied clocks before choosing floating working units.
    # Converting adjacent integer epochs to float first can change the duration.
    span = Fraction(*end.as_integer_ratio()) - Fraction(*start.as_integer_ratio())
    if span <= 0 or span > np.finfo(float).max:
        raise ValueError("t_final must be finite and later than the finite system.t_min")
    gamma = _model_rates(system)
    covariance, precision, units, condition = _diffusion(system, sites)
    moments = _MarginalMoments(system, gamma, covariance, units, span, order,
                               (inner, outer) if wick_grid else None)
    score_sum = wick_score_evaluator() if wick_grid else exponential_sum
    matrices = np.zeros((order + 1, len(coords), len(coords)))
    for i, left in enumerate(coords):
        for j in range(i, len(coords)):
            right = coords[j]
            sign = 1 if left[0] == right[0] else -1
            left_fields = left[1:] if left[0] == "gamma" else left[2:]
            right_fields = right[1:] if right[0] == "gamma" else right[2:]
            contributions: list[dict] = [defaultdict(Fraction) for _ in range(order + 1)]
            for p, q in product(range(len(sites)), repeat=2):
                row, col = p * n + left[1], q * n + right[1]
                weight = sign * precision[row, col]
                if weight:
                    legs = [(p, c) for c in left_fields] + [(q, c) for c in right_fields]
                    values, powers = moments(legs)
                    # Undo both precision-axis units in the same operation that
                    # restores the physical time-integrated field moment.
                    for k, (value, power) in enumerate(zip(values, powers)):
                        exponent = int(power - units[row] - units[col])
                        factor = Fraction(weight) * Fraction(2) ** exponent
                        for rate, coefficient in value.items():
                            contributions[k][rate] += factor * coefficient
            for k, terms in enumerate(contributions):
                matrices[k, i, j] = score_sum(terms)
            matrices[:, j, i] = matrices[:, i, j]
    if not np.isfinite(matrices).all():
        raise ValueError("nonfinite path Fisher coefficients; check scaling and integration range")
    matrices.setflags(write=False)
    return PathFisherResult(tuple(params), coords, sites, (start, end), matrices,
                            inner if wick_grid else None, outer if wick_grid else None,
                            moments.source, condition)

"""Gauss–Legendre integration of finite, ordered OU panels with Arb bounds."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
from numbers import Integral

from flint import arb, ctx

from ._ball_result import RATIONAL_BASIS, as_ball

from ._core.ou import _expand_time_monomials, _time_factors


@lru_cache(maxsize=32)
def _unit_rule(n, precision):
    # Cache entries from different Arb contexts separately.
    rule = (arb.legendre_p_root(n, k, weight=True) for k in range(n))
    return tuple(((x + 1) / 2, w / 2) for x, w in rule)


def _orders(masks, prefix=(), used=0):
    """Disjoint simplex interiors covering the order polytope."""
    if len(prefix) == len(masks):
        yield prefix
    else:
        for i, predecessors in enumerate(masks):
            bit = 1 << i
            if not used & bit and not predecessors & ~used:
                yield from _orders(masks, (*prefix, i), used | bit)


def _axis_bound(rates, powers, axis, n):
    """Bernstein bound on a unit-cube slice, including the mapped Jacobian.

    In cumulative coordinates t_i = width * u_i * ... * u_last, the
    exponential argument is multi-affine. Holding u_axis on its ellipse
    and every other coordinate real, its maximum real part is attained at
    endpoints in every coordinate. Products of zero-one suffixes give
    the suffix sums below. The polynomial contributes at most U**power
    where U is the right endpoint of the transformed ellipse.

    Q_n integrates Chebyshev modes through degree 2n-1 and every odd mode.
    On [0,1] the error functional has norm at most 2. The even coefficient
    tail, bounded by 2 M rho**(-k) per mode, gives the geometric bound.
    """
    tail = sum(rates[axis + 1 :])
    fixed = [sum(rates[k + 1 :]) for k in range(axis + 1, len(rates))]
    slopes = [sum(rates[k : axis + 1]) for k in range(axis + 1)]
    max_slope = max(map(abs, slopes))
    degree = powers[axis]
    if not max_slope and degree < 2 * n:
        return arb(0)

    # The stationary point for an exponential is near rho=8*n/|slope|.
    # These guesses choose only which rigorous bounds to evaluate.
    target = 1 + Fraction(max(8 * n - 4 * degree, 4), max_slope or 1)
    radii = {Fraction(17, 16), Fraction(5, 4), Fraction(3, 2), Fraction(2)}
    radii.update(1 + (target - 1) * Fraction(k, 4) for k in (1, 2, 3, 4, 5, 6, 8))
    best = None
    for rho in radii:
        right = (2 + rho + 1 / rho) / 4
        left = 1 - right
        peak = max(
            (*fixed, tail + max(s * (right if s >= 0 else left) for s in slopes))
        )
        magnitude = as_ball(peak).exp() * as_ball(right) ** degree
        r = as_ball(rho)
        bound = (4 * magnitude / (r ** (2 * n) * (1 - 1 / r**2))).upper()
        if bound.is_finite() and (best is None or bound < best):
            best = bound
    if best is None:
        raise ArithmeticError(
            "could not bound the Gauss–Legendre ellipse at this precision"
        )
    return best


@lru_cache(maxsize=512)
def _simplex_rule(width, rates, powers, n, precision):
    """Return an Arb node sum and a separate bound on its truncation error."""
    scaled = tuple(width * a for a in rates)
    mapped = tuple(i + sum(powers[: i + 1]) for i in range(len(rates)))
    multiplier = as_ball(width) ** (len(rates) + sum(powers))
    nodes = _unit_rule(n, precision)
    ball_rates = tuple(map(as_ball, scaled))
    rows = [[(x, weight * x**p) for x, weight in nodes] for p in mapped]
    total = arb(0)
    for row in product(*rows):
        weight = arb(1)
        coordinate = arb(1)
        exponent = arb(0)
        for a, (x, w) in zip(reversed(ball_rates), reversed(row)):
            coordinate *= x
            exponent += a * coordinate
            weight *= w
        total += weight * exponent.exp()
    # Telescope the tensor error. Both normalized integration and normalized
    # GL in the other, real axes have norm one since their weights are positive.
    error = sum(_axis_bound(scaled, mapped, axis, n) for axis in range(len(rates)))
    return total * multiplier, error * multiplier


def _panel_rule(width, rates, powers, masks, n):
    value, error = arb(0), arb(0)
    for order in _orders(masks):
        q, bound = _simplex_rule(
            width,
            tuple(rates[i] for i in order),
            tuple(powers[i] for i in order),
            n,
            ctx.prec,
        )
        value += q
        error += bound
    return value, error


def temporal_gl_rule(bounds, count, strict, r_edges, c_edges, n):
    """Compute the ball-valued GL node sum and its Bernstein truncation bound.

    Time bounds are finite offsets from the covariance initial time. Edge
    parameters and bounds are exact fractions from the model compiler.
    """
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("the Gauss–Legendre node count must be a positive integer")
    n = int(n)
    bounds = tuple(map(Fraction, bounds))
    r_edges = tuple((a, b, Fraction(rate)) for a, b, rate in r_edges)
    c_edges = tuple((a, b, *map(Fraction, params)) for a, b, *params in c_edges)
    # Combine equal terms exactly before accumulating absolute truncation
    # errors. With physical (unscaled) bounds the extra scale power is one.
    terms = defaultdict(int)
    for factors in _time_factors(
        bounds, count, strict, r_edges, c_edges, RATIONAL_BASIS
    ):
        for coefficient, offset, _, blocks in _expand_time_monomials(*factors, sum):
            terms[offset, blocks] += coefficient
    prefactors = defaultdict(lambda: arb(0))
    for (offset, blocks), coefficient in terms.items():
        if coefficient:
            prefactors[blocks] += as_ball(coefficient) * as_ball(offset).exp()
    total, error = arb(0), arb(0)
    for blocks, value in prefactors.items():
        radius = arb(0)
        for width, rates, powers, masks in blocks:
            q, bound = _panel_rule(width, rates, powers, masks, n)
            radius = radius * (abs(q) + bound) + abs(value) * bound
            value *= q
        total += value
        error += radius
    return total, error.upper()


def temporal_gl(bounds, count, strict, r_edges, c_edges, n):
    """Enclose the integral, including node, arithmetic and truncation errors."""
    q, bound = temporal_gl_rule(bounds, count, strict, r_edges, c_edges, n)
    return q + arb(0, bound)

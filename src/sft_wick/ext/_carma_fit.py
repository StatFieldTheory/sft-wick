"""Spectral AAA and polynomial certificates in compact frequency coordinates."""

from __future__ import annotations

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from math import comb

import numpy as np
from scipy.linalg import eigvals, svd


def rational_add(left, right):
    out = [Fraction()] * max(len(left), len(right))
    for coefficients in (left, right):
        for j, value in enumerate(coefficients):
            out[j] += value
    return tuple(out)


def rational_product(left, right):
    out = [Fraction()] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            out[i + j] += a * b
    return tuple(out)


def aa_candidates(nodes, values, terms, *, sample_weight=None):
    """Yield scalar AAA approximants as their support increases."""
    remaining = np.ones(len(nodes), dtype=bool)
    indices = []
    if sample_weight is None:
        sample_fit = np.full_like(values, values.mean())
        weighted_values = values
    else:
        # A compact-envelope fit represents physical samples as
        # sample_weight * values. Weight both the greedy residual and
        # the linearized Loewner system in those same units.
        weighted_values = sample_weight * values
        center = sample_weight @ weighted_values / (sample_weight @ sample_weight)
        sample_fit = np.full_like(values, center)
    peak = np.max(abs(weighted_values))

    def residual(approximation):
        weighted = approximation if sample_weight is None else sample_weight * approximation
        return abs(weighted_values - weighted)

    for _ in range(terms):
        idx = int(np.argmax(np.where(remaining, residual(sample_fit), -1)))
        indices.append(idx)
        remaining[idx] = False
        support, data = nodes[indices], values[indices]
        cauchy = 1 / (nodes[remaining, None] - support)
        difference = values[remaining, None] - data
        if sample_weight is not None:
            difference *= sample_weight[remaining, None]
        loewner = difference * cauchy
        if not np.all(np.isfinite(loewner)):
            raise ValueError("AAA approximation matrix is outside the representable numerical range")
        weights = svd(loewner, full_matrices=False, check_finite=False)[2][-1]
        sample_fit[indices] = data
        with np.errstate(invalid="ignore", divide="ignore"):
            sample_fit[remaining] = (cauchy @ (weights * data)) / (cauchy @ weights)
        nonzero = weights != 0
        yield support[nonzero], data[nonzero], weights[nonzero]
        if np.max(residual(sample_fit)) <= 8 * np.finfo(float).eps * peak:
            break


def aa_fit(nodes, values, terms):
    """Return the highest-order scalar AAA approximant."""
    return tuple(aa_candidates(nodes, values, terms))[-1]


def barycentric_values(points, support, values, weights):
    with np.errstate(invalid="ignore", divide="ignore"):
        cauchy = 1 / (points[:, None] - support)
        result = (cauchy @ (weights * values)) / (cauchy @ weights)
    rows, columns = np.nonzero(points[:, None] == support)
    result[rows] = values[columns]
    return result


def barycentric_roots(support, weights):
    """Finite zeros of the barycentric numerator through its arrowhead pencil."""
    n = len(support)
    right = np.eye(n + 1)
    right[0, 0] = 0
    left = np.zeros_like(right)
    left[0, 1:] = weights
    left[1:, 0] = 1
    np.fill_diagonal(left[1:, 1:], support)
    roots = eigvals(left, right)
    return roots[np.isfinite(roots)]


def _bernstein(coefficients, degree):
    """Bernstein coefficients of a polynomial given in power coordinates."""
    return tuple(
        sum((coefficients[j] * Fraction(comb(i, j), comb(degree, j))
             for j in range(min(i + 1, len(coefficients)))), start=Fraction())
        for i in range(degree + 1)
    )


def _split(coefficients):
    """de Casteljau subdivision in exact binary-rational arithmetic."""
    row = list(coefficients)
    left, right = [row[0]], [row[-1]]
    for remaining in range(len(row) - 1, 0, -1):
        for j in range(remaining):
            row[j] = (row[j] + row[j + 1]) / 2
        left.append(row[0])
        right.append(row[remaining - 1])
    return tuple(left), tuple(reversed(right))


def _positive(coefficients, depth=12):
    if min(coefficients) > 0:
        return True
    if min(coefficients[0], coefficients[-1]) <= 0 or depth == 0:
        return False
    left, right = _split(coefficients)
    return _positive(left, depth - 1) and _positive(right, depth - 1)


def positive_shift(support, data, weights):
    """Find a small vertical shift and prove positivity on the whole interval."""
    n = len(support)
    q, p = (Fraction(),), (Fraction(),)
    sites = tuple(Fraction(float(a)) for a in support)
    for i, (weight, value) in enumerate(zip(weights, data)):
        basis = (Fraction(float(weight)),)
        for j, site in enumerate(sites):
            if i != j:
                basis = rational_product(basis, (-site, 1))
        q = rational_add(q, basis)
        p = rational_add(p, tuple(v * Fraction(float(value)) for v in basis))
    sign = 1 if q[0] > 0 else -1
    q = _bernstein(tuple(sign * v for v in q), n - 1)
    p = _bernstein(tuple(sign * v for v in p), n - 1)
    if not _positive(q):
        raise ValueError("AAA spectrum has an unresolved pole in the physical band.")
    if _positive(p):
        return 0.
    grid = np.linspace(0, 1, 4097)
    probe = barycentric_values(grid, support, data, weights)
    scale = float(np.max(abs(data)))
    shift = max(-float(np.min(probe)), 32 * np.finfo(float).eps * scale)
    for _ in range(12):
        candidate = Fraction(shift)
        if _positive(tuple(x + candidate * y for x, y in zip(p, q))):
            return shift
        shift *= 1.125
    raise ValueError("AAA spectrum could not be made strictly positive.")


def _exp_bounds(exponent):
    """Rational bounds for exp of a rational via correctly rounded Decimal."""
    numerator = Decimal(exponent.numerator)
    denominator = Decimal(exponent.denominator)
    with localcontext() as context:
        context.prec = 58
        context.rounding = ROUND_FLOOR
        lower = (numerator / denominator).exp()
        context.rounding = ROUND_CEILING
        upper = (numerator / denominator).exp()
        return Fraction(lower.next_minus()), Fraction(upper.next_plus())


def _multiply_interval(factor, bounds):
    values = tuple(factor * value for value in bounds)
    return (min(values), max(values))


def _gaussian_value(x, shape):
    if x == 1:
        return (Fraction(), Fraction()), (Fraction(), Fraction())
    u = 1 / (1 - x)
    # For x close to one, avoid huge Decimal exponents. The bound remains
    # valid by monotonicity of exp and is far below the certificate scale.
    exponent = max(-1000, -shape * (u - 1))
    e = _exp_bounds(exponent)
    if -shape * (u - 1) < -1000:
        e = (Fraction(), e[1])
    return _multiply_interval(u**2, e), _multiply_interval(2*u**3 - shape*u**4, e)


def _fourth_derivative_bound(shape):
    # d/dx = u^2 d/du, and F(x) = u^2 exp(-shape*(u-1)).
    polynomial = (0, 0, 1)
    for _ in range(4):
        polynomial = rational_add(
            (0,) + tuple(i * v for i, v in enumerate(polynomial)),
            (0, 0) + tuple(-shape * v for v in polynomial),
        )
    total = Fraction()
    for k, value in enumerate(polynomial):
        if value:
            extremum = max(Fraction(1), Fraction(k, shape))
            total += abs(value) * extremum**k * _exp_bounds(-shape * (extremum-1))[1]
    return total


def _middle(endpoint, derivative, step):
    change = _multiply_interval(step, derivative)
    return endpoint[0] + change[0], endpoint[1] + change[1]


def _hermite_error(p, q, left, right, width, derivative_bound):
    # Cubic Hermite coefficients in Bernstein coordinates are endpoint
    # values and values offset by one third of the endpoint slope.
    h = (left[0], _middle(*left, width / 3),
         _middle(*right, -width / 3), right[0])
    degree = len(q) - 1
    output_degree = degree + 3
    p_degree = len(p) - 1
    worst = Fraction()
    for k in range(output_degree + 1):
        elevated = sum((
            p[i] * comb(p_degree, i) * comb(output_degree-p_degree, k-i)
            for i in range(max(0, k-output_degree+p_degree), min(p_degree, k) + 1)
        ), start=Fraction()) / comb(output_degree, k)
        limits = [_multiply_interval(
            q[k-j] * Fraction(comb(3, j)*comb(degree, k-j), comb(output_degree, k)), h[j],
        ) for j in range(max(0, k-degree), min(3, k)+1)]
        lower = sum((pair[0] for pair in limits), start=Fraction())
        upper = sum((pair[1] for pair in limits), start=Fraction())
        worst = max(worst, abs(elevated-lower), abs(elevated-upper))
    # |(x-a)^2(x-b)^2| <= (b-a)^4/16 in the Hermite remainder.
    return worst / min(q) + derivative_bound * width**4 / 384


def squared_on_axis(polynomial):
    opposite = tuple((-1)**k * a for k, a in enumerate(polynomial))
    square = rational_product(polynomial, opposite)
    values = tuple((-1)**k * a for k, a in enumerate(square[::2]))
    while len(values) > 1 and values[-1] == 0:
        values = values[:-1]
    return values


def gaussian_envelope_error(numerator, denominator, shape, envelope, tolerance):
    """Bound |S(w)/(1-z)^envelope - F(z)|, z=w²/(2*shape+w²).

    The rational spectrum is H(iw)H(-iw) with exact real transfer
    polynomials, not samples of an approximate realization.
    """
    p, q = map(squared_on_axis, (numerator, denominator))
    degree = len(q) - 1
    if len(p) > degree - envelope + 1:
        raise ValueError("spectral factor does not have the required tail decay")
    def compact(coeff, n):
        return tuple(
            coeff[i] * Fraction((2*shape)**i, comb(n, i)) if i < len(coeff) else Fraction()
            for i in range(n+1)
        )
    p, q = compact(p, degree-envelope), compact(q, degree)
    if not _positive(q):
        raise ValueError("spectral factor denominator positivity could not be certified")
    fourth = _fourth_derivative_bound(shape)
    target = Fraction(float(tolerance))
    zero, one = Fraction(), Fraction(1)
    def check(p, q, start, stop, left, right, depth):
        if min(q) > 0:
            error = _hermite_error(p, q, left, right, stop-start, fourth)
            if error <= target:
                return error
        if depth == 0:
            raise ValueError("Gaussian approximation does not meet the requested global tolerance")
        center = (start + stop) / 2
        value = _gaussian_value(center, shape)
        pl, pr = _split(p)
        ql, qr = _split(q)
        return max(check(pl, ql, start, center, left, value, depth-1),
                   check(pr, qr, center, stop, value, right, depth-1))
    bound = check(p, q, zero, one, _gaussian_value(zero, shape), _gaussian_value(one, shape), 14)
    return float(np.nextafter(float(bound), np.inf))

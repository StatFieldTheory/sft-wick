"""Finite moment equations and Gaussian contractions for diagonal drift."""

from collections import defaultdict
from decimal import (
    Context, Decimal, DivisionByZero, InvalidOperation, Overflow,
    ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, localcontext,
)
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import factorial

from numpy.polynomial.legendre import leggauss
from scipy.special import roots_legendre


def moment_context():
    """Fresh arithmetic environment, independent of the caller and DefaultContext."""
    return Context(prec=40, rounding=ROUND_HALF_EVEN, Emin=-999999, Emax=999999,
                   capitals=1, clamp=0, flags=[], traps=[InvalidOperation, DivisionByZero, Overflow])


@lru_cache(maxsize=8)
def gauss_rule(n):
    """Keep small reference rules and compute larger ones with banded storage."""
    # A four-leg free contraction can contribute up to 12 exponential terms
    # per outer node. Reserve 512 bytes per term for its rational key and value.
    if 12 * 512 * n > 64 * 1024**2:
        raise ValueError("explicit Wick rule exceeds the 64 MiB expansion budget")
    nodes, weights = leggauss(n) if n < 512 else roots_legendre(n)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def _decimal(rational):
    return Decimal(rational.numerator) / Decimal(rational.denominator)


def exponential_sum(terms):
    """Round a signed sum of c*exp(x) after checking its enclosing endpoints.

    Coefficients and exponents are exact fractions of the supplied floating
    inputs.  Directed division bounds x and c, and Decimal.exp is correctly
    rounded.  A neighboring decimal on either side encloses each exponential.
    Increasing precision resolves nearly coincident relaxation rates.
    """
    coefficients = [(rate, coeff) for rate, coeff in terms.items() if coeff]
    if not coefficients:
        return 0.0
    if len(coefficients) == 1 and coefficients[0][0] == 0:
        try:
            value = float(coefficients[0][1])
        except OverflowError as exc:
            raise ValueError("path Fisher coefficient exceeds the float range") from exc
        if not value:
            raise ValueError("nonzero path Fisher coefficient is below the float range")
        return value
    with localcontext(moment_context()) as ctx:
        for digits in (40, 80, 160, 320, 640, 1280, 2560, 5120):
            ctx.prec = digits
            bounds = []
            for upper in (False, True):
                rounding = ROUND_CEILING if upper else ROUND_FLOOR
                total = Decimal(0)
                for rate, coeff in coefficients:
                    ctx.rounding = rounding
                    factor = _decimal(coeff)
                    exponent_upper = upper == (coeff > 0)
                    ctx.rounding = ROUND_CEILING if exponent_upper else ROUND_FLOOR
                    if rate:
                        try:
                            exp = _decimal(rate).exp()
                        except Overflow as exc:
                            raise ValueError("path moment exponential exceeds numerical range") from exc
                        exp = exp.next_plus() if exponent_upper else max(Decimal(0), exp.next_minus())
                    else:
                        exp = Decimal(1)
                    ctx.rounding = rounding
                    total += factor * exp
                bounds.append(total)
            low, high = bounds
            if (low > 0 or high < 0) and high - low <= max(abs(low), abs(high)) * Decimal("1e-18"):
                value = float((high + low) / 2)
                if value == float("inf") or value == -float("inf"):
                    raise ValueError("path Fisher coefficient exceeds the float range")
                if not value:
                    raise ValueError("nonzero path Fisher coefficient is below the float range")
                return value
    raise ValueError("unable to resolve path Fisher coefficient to working precision")


def generator_integrals(gamma, blocks, tensors, duration, orders, legs):
    """Solve the triangular finite Itô hierarchy as exponential polynomials.

    Time u is a fraction of the observation duration. A mode (r,k) stands
    for exp(r*u)*u**k/k!. Damping shifts a pole, diffusion removes two
    legs, and a quadratic vertex replaces one leg by two at the lower order.
    """
    span = Fraction(duration)
    rates = [Fraction(g) * span for g in gamma]
    drift = defaultdict(list)
    for p, a, b, c, coupling in tensors:
        drift[p, a].append((b, c, coupling * span))

    # Expanding a dense, high-order hierarchy can be combinatorial. Charge
    # stored modes (including integer payload) to this marginal, not to all
    # components in the process.
    retained_bytes = 0
    budget_bytes = 64 * 1024**2

    @lru_cache(None)
    def solve(order, fields):
        nonlocal retained_bytes
        retained_bytes += 256 + 16 * len(fields)
        if retained_bytes > budget_bytes:
            raise ValueError("reachable moment equations exceed the 64 MiB expansion budget")

        # The integrated zeroth moment of the empty product is duration*u.
        if not fields:
            return {(0, 1): span} if order == 0 else {}
        forcing = defaultdict(Fraction)
        children = defaultdict(Fraction)
        for i, j in combinations(range(len(fields)), 2):
            site, a = fields[i]
            other, b = fields[j]
            coeff = blocks[site, other, a, b]
            if coeff:
                child = fields[:i] + fields[i+1:j] + fields[j+1:]
                children[order, child] += Fraction(coeff) * span
        if order:
            for i, (p, a) in enumerate(fields):
                for b, c, coupling in drift[p, a]:
                    child = tuple(sorted(fields[:i] + fields[i+1:] + ((p, b), (p, c))))
                    children[order-1, child] += coupling
        for (k, child), factor in children.items():
            for key, coeff in solve(k, child).items():
                forcing[key] += coeff * factor

        pole = -sum(rates[a] for _, a in fields)
        modes = defaultdict(Fraction)
        for (rate, degree), coefficient in forcing.items():
            if not coefficient:
                continue
            if rate == pole:
                modes[pole, degree + 1] += coefficient
            else:
                # Integrate exp(pole*(u-v))*exp(rate*v)*v**degree/degree!.
                term = coefficient
                for k in range(degree, -1, -1):
                    term /= rate - pole
                    modes[rate, k] += term
                    term = -term
                modes[pole, 0] += term
        result = {key: value for key, value in modes.items() if value}
        for (rate, _), coeff in result.items():
            retained_bytes += 320 + (
                rate.numerator.bit_length() + rate.denominator.bit_length()
                + coeff.numerator.bit_length() + coeff.denominator.bit_length()
            ) // 8
        if retained_bytes > budget_bytes:
            raise ValueError("reachable moment equations exceed the 64 MiB expansion budget")
        return result

    values = []
    for order in orders:
        endpoint = defaultdict(Fraction)
        if (order + len(legs)) % 2 == 0:
            for (rate, degree), coeff in solve(order, legs).items():
                endpoint[rate] += coeff / factorial(degree)
        values.append(endpoint)
    solve.cache_clear()
    return values


def gaussian_wick_integral(gamma, blocks, duration, n_time, legs):
    """Pair equal-time fields at the requested outer GL nodes in exact units."""
    if len(legs) % 2:
        return {}
    # A path score contains either one or two fields per direction.
    pairings = (((0, 1),),) if len(legs) == 2 else (
        ((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
    span = Fraction(duration)
    nodes, weights = gauss_rule(n_time)
    result = defaultdict(Fraction)
    for node, weight in zip(nodes, weights):
        t = span * (1 + Fraction(float(node))) / 2
        dt = span * Fraction(float(weight)) / 2
        for pairs in pairings:
            terms = {Fraction(0): dt}
            for i, j in pairs:
                p, a = legs[i]
                q, b = legs[j]
                covariance = Fraction(blocks[p, q, a, b])
                rate = Fraction(gamma[a]) + Fraction(gamma[b])
                if not covariance:
                    terms = {}
                    break
                # C(t,t) = Q*(1-exp(-rate*t))/rate, with limit Q*t at zero.
                if rate:
                    product = defaultdict(Fraction)
                    for exponent, coeff in terms.items():
                        factor = coeff * covariance / rate
                        product[exponent] += factor
                        product[exponent - rate*t] -= factor
                    terms = dict(product)
                else:
                    terms = {exp: coeff*covariance*t for exp, coeff in terms.items()}
            for exponent, coeff in terms.items():
                result[exponent] += coeff
    return result

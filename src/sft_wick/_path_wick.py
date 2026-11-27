"""Time-ordered Gaussian contractions for explicit path-moment quadrature."""

from collections import defaultdict
from decimal import Decimal, DecimalException, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from functools import lru_cache, partial
from typing import NamedTuple

from ._path_moments import exponential_sum, gauss_rule, moment_context


@lru_cache(16)
def _unit_rule(count):
    nodes, weights = gauss_rule(count)
    return tuple(((1 + Fraction(float(node))) / 2, Fraction(float(weight)) / 2)
                 for node, weight in zip(nodes, weights))


def interacting_wick_integrals(gamma, blocks, couplings, duration, orders, legs, inner, outer):
    """Integrate the OU Duhamel expansion using the supplied inner and outer GL rules.

    On one time interval h, a free field is its damped initial field plus a
    centered Gaussian innovation. Pair the innovations by Wick's rule. At
    the next interaction replace one surviving field by its quadratic drift.
    A time mode (r,d) represents exp(r*h)*h**d. The finite-node integral of
    a product of such modes is itself a sum of modes. Keeping coefficients
    and exponents exact until the score contraction preserves cancellations.
    """
    # Count the reachable insertions, allowing free Wick pairs to drop fields.
    # A finite triangular drift can close far below the requested order.
    capacity = {}
    for _ in range(max(orders)):
        nxt = {}
        for p, a, b, c, _coefficient in couplings:
            branches = 1 + capacity.get((p, b), 0) + capacity.get((p, c), 0)
            nxt[p, a] = max(nxt.get((p, a), 0), min(branches, max(orders)))
        if nxt == capacity:
            break
        capacity = nxt
    limit = sum(capacity.get(field, 0) for field in legs)
    active = [k for k in orders if k <= limit and (k + len(legs)) % 2 == 0]
    if not active:
        return [{} for _ in orders]
    points = outer
    for _ in range(max(active)):
        points *= inner
        if points > 8_000_000:
            raise ValueError("reachable explicit Wick quadrature exceeds its work budget")

    rates = tuple(Fraction(rate) for rate in gamma)
    span = Fraction(duration)
    inner_rule = _unit_rule(inner)
    drift = defaultdict(list)
    for p, a, b, c, coefficient in couplings:
        drift[p, a].append((b, c, coefficient))

    # Each recursive table is sparse. Charge new keys while building it, so
    # a large reachable hierarchy stops before the table is materialized.
    remaining = 64 * 1024**2

    def accumulate(table, key, value):
        nonlocal remaining
        if not value:
            return
        if key not in table:
            # Includes dict entry, tuples, field labels and fraction storage.
            bits = sum(x.numerator.bit_length() + x.denominator.bit_length()
                       for x in (*key, value) if isinstance(x, Fraction))
            remaining -= 512 + bits // 8
            if remaining < 0:
                raise ValueError("explicit Wick quadrature exceeds the 64 MiB expansion budget")
        table[key] += value

    @lru_cache(None)
    def propagate(fields):
        # Expand the conditional Gaussian monomial over an interval. Choose
        # the first labelled leg either as a transported field or as part of
        # one innovation pair. Repeated labels contribute their multiplicity.
        if not fields:
            return {((), 0, 0): Fraction(1)}
        (p, a), *tail = fields
        rest = tuple(tail)
        table = defaultdict(Fraction)
        for (survivors, r, degree), coeff in propagate(rest).items():
            accumulate(table, (((p, a), *survivors), r - rates[a], degree), coeff)
        for index, (q, b) in enumerate(rest):
            noise = Fraction(blocks[p, q, a, b])
            if not noise:
                continue
            pair_rate = rates[a] + rates[b]
            child = rest[:index] + rest[index + 1:]
            for (survivors, r, degree), coeff in propagate(child).items():
                factor = coeff * noise
                if pair_rate:
                    # Q*(1-exp(-pair_rate*h))/pair_rate.
                    factor /= pair_rate
                    accumulate(table, (survivors, r, degree), factor)
                    accumulate(table, (survivors, r - pair_rate, degree), -factor)
                else:
                    accumulate(table, (survivors, r, degree + 1), factor)
        return {key: value for key, value in table.items() if value}

    @lru_cache(None)
    def moment(order, fields):
        table = defaultdict(Fraction)
        for (survivors, r, d), coefficient in propagate(fields).items():
            if order == 0:
                if not survivors:  # all fields at the initial time are zero
                    accumulate(table, (r, d), coefficient)
                continue
            for idx, (p, a) in enumerate(survivors):
                remaining_fields = survivors[:idx] + survivors[idx + 1:]
                for b, c, coupling in drift[p, a]:
                    child = tuple(sorted((*remaining_fields, (p, b), (p, c))))
                    for (s, n), value in moment(order - 1, child).items():
                        factor = coefficient * coupling * value
                        for u, weight in inner_rule:
                            accumulate(table, (r + (s - r)*u, d + n + 1),
                                       factor * weight * (1 - u)**d * u**n)
        return {key: value for key, value in table.items() if value}

    results = []
    try:
        for order in orders:
            integrals = {}
            if order in active:
                for (r, d), coeff in moment(order, legs).items():
                    key = _OuterMode(r*span, d, outer)
                    integrals[key] = coeff * span**(d + 1)
            results.append(integrals)
    finally:
        moment.cache_clear()
        propagate.cache_clear()
    return results


class _OuterMode(NamedTuple):
    rate: Fraction
    degree: int
    nodes: int


@lru_cache(32)
def _weighted_nodes(degree, count):
    return tuple((u, w*u**degree) for u, w in _unit_rule(count))


def _dyadic_decimal(value):
    """Convert an exact binary ratio to Decimal without context rounding."""
    power = value.denominator.bit_length() - 1
    integer = Decimal(value.numerator * 5**power).as_tuple()
    return Decimal((integer.sign, integer.digits, -power))


@lru_cache(32)
def _decimal_nodes(degree, count):
    # Every finite GL node and weight is dyadic, including the affine
    # transformation to the unit interval and products of powers of nodes.
    return tuple((_dyadic_decimal(u), _dyadic_decimal(w))
                 for u, w in _weighted_nodes(degree, count))


def _outer_bounds(mode, digits):
    """Enclose the requested finite sum of w*u^degree*exp(rate*u)."""
    if not mode.rate:
        val = sum(w for _, w in _weighted_nodes(mode.degree, mode.nodes))
        return val, val
    rate = _dyadic_decimal(mode.rate)
    rule = _decimal_nodes(mode.degree, mode.nodes)
    # Decimal multiplication is exact at the combined significand length.
    # One correctly rounded exponential thus bounds both endpoints.
    max_node_digits = max(len(u.as_tuple().digits) for u, _ in rule)
    product, lower, upper = moment_context(), moment_context(), moment_context()
    product.prec = len(rate.as_tuple().digits) + max_node_digits
    lower.prec = upper.prec = digits
    lower.rounding, upper.rounding = ROUND_FLOOR, ROUND_CEILING
    lo = hi = Decimal(0)
    for u, w in rule:
        e = upper.exp(product.multiply(rate, u))
        lo = lower.add(lo, lower.multiply(w, max(Decimal(0), lower.next_minus(e))))
        hi = upper.add(hi, upper.multiply(w, upper.next_plus(e)))
    return lo, hi


def wick_score_evaluator():
    """Share outer sums between matrix entries for the lifetime of one path call."""
    return partial(_wick_score_sum, bound=lru_cache(16384)(_outer_bounds))


def _wick_score_sum(terms, *, bound):
    """Contract in physical score units, then evaluate the remaining outer quadrature."""
    modes = {k: v for k, v in terms.items() if v}
    if not modes or not isinstance(next(iter(modes)), _OuterMode):
        return exponential_sum(modes)
    # A single coefficient order uses one outer quadrature representation
    # for every marginal. The Gaussian coefficient uses exponential_sum.
    rational = sum((coeff * bound(mode, 40)[0]
                    for mode, coeff in modes.items() if not mode.rate), Fraction())
    damped = [(mode, coeff) for mode, coeff in modes.items() if mode.rate]
    if not damped:
        return exponential_sum({0: rational})
    # On a small grid different outer modes may be identical at all its
    # nodes. Combine equal exponents explicitly to recognize exact zero.
    if sum(mode.nodes for mode, _ in damped) <= 1024:
        expanded = defaultdict(Fraction, {0: rational})
        for mode, coeff in damped:
            for u, w in _weighted_nodes(mode.degree, mode.nodes):
                expanded[mode.rate*u] += coeff*w
        return exponential_sum(expanded)
    with localcontext(moment_context()) as ctx:
        for digits in (40, 80, 160, 320, 640, 1280, 2560, 5120):
            ctx.prec = digits
            bounds = []
            try:
                for upper, rounding in ((False, ROUND_FLOOR), (True, ROUND_CEILING)):
                    ctx.rounding = rounding
                    total = Decimal(rational.numerator) / Decimal(rational.denominator)
                    for mode, coeff in damped:
                        edge = bound(mode, digits)[upper == (coeff > 0)]
                        # Both integral endpoints are nonnegative.
                        total += (Decimal(coeff.numerator) / Decimal(coeff.denominator)) * edge
                    bounds.append(total)
            except DecimalException as exc:
                raise ValueError("explicit Wick exponential exceeds numerical range") from exc
            lo, hi = bounds
            if (lo > 0 or hi < 0) and (hi-lo)*10**18 <= max(abs(lo), abs(hi)):
                result = float((lo + hi)/2)
                if not result or abs(result) == float("inf"):
                    raise ValueError("explicit Wick score exceeds the float range")
                return result
    raise ValueError("unable to resolve explicit Wick score to working precision")

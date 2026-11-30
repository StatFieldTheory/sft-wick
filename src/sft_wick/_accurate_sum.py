"""Accumulate signed real terms without dropping cancellation residuals."""

from collections import defaultdict
from decimal import Decimal, DecimalException, localcontext
from fractions import Fraction
from dataclasses import dataclass
from math import fsum
from os.path import dirname, sep
from traceback import walk_tb
import fractions
import numbers


@dataclass(frozen=True)
class AnalyticDiagram:
    """OU integral terms retained until a complete physical direction is evaluated."""

    terms: tuple
    parts: tuple = ()

    @classmethod
    def from_terms(cls, terms):
        return cls(tuple(terms))

    def __add__(self, other):
        # The evaluator also assembles private diagram and order subtotals.
        # Keep their addition lazy and linear in the number of diagrams.
        return AnalyticDiagram((), (self, other))

    __radd__ = __add__

    def __float__(self):
        return real_sum((self,))


def _analytic_sum(terms, constant=Fraction(0)):
    """Compare the combined signed residual with the roundoff scale of every region."""
    from ._core.ou import _sum_time_regions
    from ._path_moments import moment_context

    with localcontext(moment_context()) as ctx:
        for digits in (48, 96, 192, 384, 768, 1536, 3072):
            ctx.prec = digits
            total, bound = constant, abs(constant)
            try:
                for weight, (bounds, count, strict, rs, cs) in terms:
                    rates = tuple((a, b, Decimal(float(g))) for a, b, g in rs)
                    covs = tuple((a, b, *(Decimal(float(x)) for x in args)) for a, b, *args in cs)
                    value, mass = _sum_time_regions(tuple(map(Decimal, bounds)), count, strict,
                                                    rates, covs, digits)
                    total += weight * Fraction(value)
                    bound += abs(weight) * Fraction(mass)
                if bound <= abs(total) * 10**(digits-24):
                    answer = float(total)
                    if total and not answer:
                        raise ValueError("marked OU integral is below floating-point range")
                    return answer
                # Equal integrals with opposite weights leave no leading digit
                # for the relative test. The same roundoff scale bounds the
                # sum, and below half the smallest subnormal it rounds to zero.
                if abs(total) + bound / 10**(digits-24) < Fraction(1, 2**1075):
                    return 0.0
            except (DecimalException, OverflowError) as exc:
                raise ValueError("marked OU integral exceeds numerical range") from exc
    raise ValueError("unable to resolve cancellation in the marked OU integral")


def left_float_range(error):
    """Whether an overflow arose in this package's exact arithmetic.

    The innermost Python frame outside the standard rational types decides: an
    overflow raised inside a caller's coupling or covariance is theirs. A
    callable implemented in C has no frame and is not told apart.
    """
    files = [frame.f_code.co_filename for frame, _ in walk_tb(error.__traceback__)]
    for name in reversed(files):
        if name not in (fractions.__file__, numbers.__file__):
            return name.startswith(dirname(__file__) + sep)
    return False


def real_sum(values):
    """Return a rounded sum, including when an intermediate exceeds float range."""
    terms = tuple(values)
    if any(isinstance(term, AnalyticDiagram) for term in terms):
        weights = defaultdict(Fraction)
        constant = Fraction(0)
        pending = list(terms)
        while pending:
            item = pending.pop()
            if isinstance(item, AnalyticDiagram):
                pending.extend(item.parts)
                for weight, key in item.terms:
                    weights[key] += weight
            else:
                constant += Fraction(item)
        active = tuple((weight, key) for key, weight in weights.items() if weight)
        return _analytic_sum(active, constant)
    if not any(isinstance(term, Fraction) for term in terms):
        try:
            return fsum(terms)
        except OverflowError:
            pass
    try:
        return float(sum(map(Fraction, terms)))
    except OverflowError as exc:
        raise ValueError("sum exceeds finite floating-point range") from exc

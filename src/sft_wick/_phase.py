"""High-precision angle reduction for rational phase products."""

from decimal import Context, Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from math import cos, sin


@lru_cache(maxsize=3)
def two_pi(precision):
    # Gauss-Legendre doubles the number of correct digits each iteration.
    with localcontext(Context(prec=precision + 12)):
        a = Decimal(1)
        b = (a / 2).sqrt()
        t = a / 4
        multiplier = 1
        for _ in range(precision.bit_length() + 1):
            mid = (a + b) / 2
            t -= multiplier * (a - mid) ** 2
            a, b = mid, (a * b).sqrt()
            multiplier *= 2
        return (a + b) ** 2 / (2 * t)


@lru_cache(maxsize=1)
def _binary64_half_pi():
    # A finite binary64 angle has at most 309 integer digits. Keep more
    # than 324 digits after range reduction to resolve subnormal residuals.
    half_pi = Fraction(two_pi(670)) / 4
    return half_pi.numerator, half_pi.denominator


def binary64_rotation(angle: Fraction) -> complex:
    """Reduce a representable angle exactly against a high-precision π/2."""
    numerator, denominator = _binary64_half_pi()
    step = angle.denominator * numerator
    quadrant, residual = divmod(angle.numerator * denominator, step)
    if 2 * residual > step:
        quadrant += 1
        residual -= step
    reduced = residual / (angle.denominator * denominator)
    return (1., 1j, -1., -1j)[quadrant % 4] * complex(cos(reduced), sin(reduced))

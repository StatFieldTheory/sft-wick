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


@lru_cache(maxsize=4)
def _binary64_half_pi(precision):
    return (Fraction(two_pi(precision)) / 4).as_integer_ratio()


def binary64_rotation(angle: Fraction) -> complex:
    """Reduce an exact rational angle and return a binary64 rotation."""
    bits = angle.numerator.bit_length() - angle.denominator.bit_length()
    # Exact phase products may exceed binary64. Leave enough residual
    # digits to round both rotation components, even near an axis.
    digits = (max(0, bits) * 30103) // 100000 + 350
    precision = max(670, ((digits + 99) // 100) * 100)
    numerator, denominator = _binary64_half_pi(precision)
    step = angle.denominator * numerator
    quadrant, residual = divmod(angle.numerator * denominator, step)
    if 2 * residual > step:
        quadrant += 1
        residual -= step
    reduced = residual / (angle.denominator * denominator)
    return (1., 1j, -1., -1j)[quadrant % 4] * complex(cos(reduced), sin(reduced))

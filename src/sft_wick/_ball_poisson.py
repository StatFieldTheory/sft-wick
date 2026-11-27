"""Campbell integral for independent, deterministic marked Poisson events."""

from fractions import Fraction
from math import prod
from numbers import Rational

from flint import arb

from ._ball_result import as_ball


def _fraction(value):
    if isinstance(value, Rational):
        # Fraction can retain fixed-width NumPy integers from Rational inputs.
        return Fraction(int(value.numerator), int(value.denominator))
    return Fraction(value)


def _poly_times_linear(coeffs, constant, linear):
    out = [arb(0) for _ in range(len(coeffs) + 1)]
    for j, coeff in enumerate(coeffs):
        out[j] += constant * coeff
        out[j + 1] += linear * coeff
    return out


def _spatial(points, width):
    """Integrate exp(-sum |x-x_i|/width) on its affine pieces."""
    x = sorted(points)
    m = len(x)
    heights = [(-as_ball(sum(abs(y - cut) for y in x) / width)).exp() for cut in x]
    total = as_ball(width / m) * (heights[0] + heights[-1])
    for j in range(1, m):
        slope = 2 * j - m
        if slope:
            total += as_ball(width / slope) * (heights[j - 1] - heights[j])
        else:
            total += as_ball(x[j] - x[j - 1]) * heights[j]
    return total


def _temporal(times, a, g):
    """Integrate the product of filtered pulse responses over the source time."""
    m, t = len(times), min(times)
    if not t:
        return arb(0)
    gaps = [u - t for u in times]
    delta = abs(g - a)
    if delta:

        def response(u):
            return (
                (-as_ball(min(a, g) * u)).exp()
                * -(-as_ball(delta * u)).expm1()
                / as_ball(delta)
            )

        # Each factor contributes exp(-a*v) or exp(-g*v) on 0 <= v <= t.
        coeffs = [arb(1)]
        for d in gaps:
            coeffs = _poly_times_linear(
                coeffs, (-as_ball(a * d)).exp(), -(-as_ball(g * d)).exp()
            )
        inside = arb(0)
        for k, c in enumerate(coeffs):
            rate = (m - k) * a + k * g
            mass = -(-as_ball(rate * t)).expm1() / as_ball(rate) if rate else as_ball(t)
            inside += c * mass
        inside /= as_ball((g - a) ** m)
    else:

        def response(u):
            return as_ball(u) * (-as_ball(a * u)).exp()

        # At coincident rates J(d+v)=(d+v)*exp(-a*(d+v)).
        coeffs = [arb(1)]
        for d in gaps:
            coeffs = _poly_times_linear(coeffs, as_ball(d), 1)
        rate = m * a
        tail = (-as_ball(rate * t)).exp()
        moment = -(-as_ball(rate * t)).expm1() / as_ball(rate)
        inside = coeffs[0] * moment
        for k, c in enumerate(coeffs[1:], start=1):
            moment = (k * moment - as_ball(t**k) * tail) / as_ball(rate)
            inside += c * moment
        inside *= (-as_ball(a * sum(gaps))).exp()
    prehistory = prod(response(u) for u in times) / as_ball(m * a)
    return prehistory + inside


def poisson_ball(positions, times, nu, h, sigma_x, sigma_t, gamma):
    positions = tuple(map(_fraction, positions))
    times = tuple(map(_fraction, times))
    if len(times) < 2 or len(times) != len(positions):
        raise ValueError(
            "provide one position and one time for each of at least two legs"
        )
    nu, h, sx, st, gamma = map(_fraction, (nu, h, sigma_x, sigma_t, gamma))
    if min(times) < 0 or min(sx, st) <= 0 or min(nu, gamma) < 0:
        raise ValueError(
            "require nonnegative times, rate and drift, and positive widths"
        )
    return (
        as_ball(nu * h ** len(times))
        * _spatial(positions, sx)
        * _temporal(times, 1 / st, gamma)
    )

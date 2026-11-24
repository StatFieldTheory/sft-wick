"""Rational arithmetic for factors, quadrature weights and component contractions."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import fsum, lcm
from typing import Sequence

import numpy as np

from .errors import WickIRError


class RationalArray:
    """Array of integers with a shared positive denominator.

    Binary64 samples and integer ratios on the wire are exact rationals. Small
    component sums and products, simplex weights and conditional integrals use
    this representation until the observable is rounded for the public API.
    """

    def __init__(self, integers, denominator=1):
        self.integers = np.asarray(integers, dtype=object)
        if denominator < 0:
            self.integers = -self.integers
        self.denominator = abs(denominator)

    @classmethod
    def samples(cls, values):
        data = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(data)):
            raise WickIRError("invalid_provider_value", "non-finite sampled factor")
        if data.ndim == 0:
            return cls(*float(data).as_integer_ratio())
        mant, exp = np.frexp(data)
        ints = np.ldexp(mant, 53).astype(np.int64)
        bits = int(np.bitwise_or.reduce(ints.ravel(), initial=0))
        if bits == 0:
            return cls(np.zeros(data.shape, dtype=object))
        trailing = (bits & -bits).bit_length() - 1
        base = int(np.min(exp, where=data != 0, initial=1024)) - 53 + trailing
        shift = np.where(data != 0, exp - 53 + trailing - min(0, base), 0)
        return cls((ints >> trailing).astype(object) << shift.astype(object), 1 << -min(0, base))

    @classmethod
    def stack(cls, terms, axis):
        denominator = lcm(*(a.denominator for a in terms))
        aligned = [np.asarray(a.integers * (denominator // a.denominator), dtype=object)
                   for a in terms]
        return cls(np.stack(np.broadcast_arrays(*aligned), axis=axis), denominator)

    def __mul__(self, other):
        return RationalArray(self.integers * other.integers, self.denominator * other.denominator)

    def __add__(self, other):
        common = lcm(self.denominator, other.denominator)
        return RationalArray(self.integers * (common // self.denominator)
                             + other.integers * (common // other.denominator), common)

    def __neg__(self):
        return RationalArray(-self.integers, self.denominator)

    def __getitem__(self, key):
        return RationalArray(self.integers[key], self.denominator)

    def reshape(self, *shape):
        return RationalArray(self.integers.reshape(*shape), self.denominator)

    def sum(self, axis):
        return RationalArray(self.integers.sum(axis=axis), self.denominator)

    def add(self, term, rows=...):
        """Accumulate into one row slice, keeping a common denominator across all rows."""
        common = lcm(self.denominator, term.denominator)
        if common != self.denominator:
            self.integers *= common // self.denominator
            self.denominator = common
        self.integers[rows] += term.integers * (common // term.denominator)

    def magnitude(self):
        return Fraction(int(np.max(abs(self.integers), initial=0)), self.denominator)

    def floats(self):
        try:
            return np.asarray(self.integers / self.denominator, dtype=float)
        except OverflowError as exc:
            raise WickIRError("invalid_provider_value", "result exceeds binary64 range") from exc


def real_sum(values: Sequence[float]) -> float:
    """Sum finite terms, allowing opposite terms to cancel an overflowing partial."""
    try:
        return fsum(values)
    except (OverflowError, ValueError):
        return float(RationalArray.samples(values).sum(axis=0).floats())


@dataclass(frozen=True)
class ComplexSamples:
    """Keep each channel of a coupling expression until its component sum is complete."""

    real: RationalArray
    imag: RationalArray

    @classmethod
    def samples(cls, value):
        return cls(RationalArray.samples(np.real(value)), RationalArray.samples(np.imag(value)))

    def __add__(self, other):
        return ComplexSamples(self.real + other.real, self.imag + other.imag)

    def __mul__(self, other):
        return ComplexSamples(self.real * other.real + -(self.imag * other.imag),
                              self.real * other.imag + self.imag * other.real)

    def phase_sizes(self, imaginary_axis):
        magnitudes = self.real.magnitude(), self.imag.magnitude()
        return magnitudes[::-1] if imaginary_axis else magnitudes

    def lanes(self):
        return RationalArray.stack([self.real, self.imag], axis=-1)

    def value(self):
        re, im = self.real.floats(), self.imag.floats()
        return re + 1j * im

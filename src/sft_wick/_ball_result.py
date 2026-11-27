"""Conversion of real Arb enclosures to outward-rounded binary64 endpoints."""

from contextlib import contextmanager
from dataclasses import dataclass
from math import inf, isfinite, nextafter
from numbers import Integral
from threading import RLock

# python-flint's working precision belongs to its shared context.
_context_lock = RLock()


@contextmanager
def working_precision(bits, report_bits):
    if isinstance(bits, bool) or not isinstance(bits, Integral) or bits < 64:
        raise ValueError("precision must be an integer of at least 64 bits")
    if report_bits is not None and (
        isinstance(report_bits, bool)
        or not isinstance(report_bits, Integral)
        or not 1 <= report_bits <= bits
    ):
        raise ValueError("report_bits must be None or an integer from 1 to precision")
    try:
        from flint import ctx
    except ImportError as exc:
        raise ImportError("Install sft-wick[arb] for certified evaluation") from exc
    with _context_lock, ctx.workprec(int(bits)):
        yield


# OU's cached symbolic coefficients must keep Fraction inputs separate from
# numerically equal floats and Decimals. Both certified routes use this key.
RATIONAL_BASIS = object()


def as_ball(q):
    """Enclose a Python integer or Fraction without a binary64 conversion."""
    from flint import arb, fmpq

    return arb(fmpq(q.numerator, q.denominator))


def _outward(endpoint, direction):
    """Round an exact Arb endpoint toward the exterior, including subnormals."""
    from flint import arb

    rounded = float(endpoint)
    inside = arb(rounded) > endpoint if direction < 0 else arb(rounded) < endpoint
    result = nextafter(rounded, direction) if inside else rounded
    if not isfinite(result):
        raise ArithmeticError("certified interval exceeds finite binary64 range")
    return result


@dataclass(frozen=True)
class Enclosure:
    """Tight binary64 hull and a separately specified reporting interval."""

    lo: float
    hi: float
    tight_lo: float
    tight_hi: float

    @property
    def certified(self):
        return True

    @classmethod
    def from_ball(cls, value, report_bits):
        from flint import arb

        if not value.is_finite():
            raise ArithmeticError("indeterminate ball; increase working precision")
        tight = _outward(value.lower(), -inf), _outward(value.upper(), inf)
        if report_bits is None or value.is_zero():
            return cls(*tight, *tight)
        # A fixed relative resolution for comparison with rounded numerical
        # backends. The underlying mathematical enclosure is kept separately.
        radius = value.abs_upper() * arb((1, -int(report_bits)))
        displayed = value + arb(0, radius)
        return cls(
            _outward(displayed.lower(), -inf), _outward(displayed.upper(), inf), *tight
        )

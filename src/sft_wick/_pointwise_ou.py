"""Native finite-start diagonal OU propagators on the caller's actual quadrature nodes."""

from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from itertools import pairwise
from warnings import warn

import numpy as np

from ._core.closed_forms import ClosedFormC, _separation
from ._core.direct import ClosedFormPropagators
from ._core.ou import _covariance_basis
from ._core.response import _StaticMatR
from ._path_moments import moment_context


def native_rates(cache):
    """Rates of a native constant diagonal response whose modes can be evaluated before rounding."""
    from .evaluate import PropagatorCache

    if type(cache) not in (PropagatorCache, ClosedFormPropagators):
        return ()
    r = getattr(cache.model, "R_time", None)
    if type(r) is not _StaticMatR or any(
        name in vars(cache) for name in ("R_matrix_batch", "R_time", "_causal_R")
    ):
        return ()
    return tuple(Fraction(float(rate)) for rate in r.gamma_arr)


def close_response(cache, expansion, options):
    """Select native modes whose binary64 rounding could obscure a resolved difference."""
    exact_rates = native_rates(cache)
    if not exact_rates:
        return ()
    rates = tuple(map(float, exact_rates))
    # A later independent observation or an unused ceiling does not lengthen
    # a short physical age or the lag between two earlier observations.
    from .workflow.expansion import _swept_points
    points = {str(point) for _, _, point in expansion.observable_repr}
    fixed = options.get("external_times") or {}
    swept = _swept_points(options.get("integrate_over"), points)
    clocks = {expansion.system.t_min, *(fixed.get(p, options["t_final"]) for p in points - swept)}
    if swept or not points:
        clocks.add(max((options["t_final"], *fixed.values())))
    span = min((b - a for a, b in pairwise(sorted(map(float, clocks)))), default=0.)
    # Subtracting two comparable response samples amplifies unit roundoff
    # inversely with their relative separation. Reserve 12 significant digits
    # in such a difference; this is a precision selection, not a GL error bound.
    # Three or more clustered modes can cancel further, depending on the
    # couplings: the contraction detects that and replays it on native_rates.
    tolerance = np.finfo(float).eps * 1e12
    for a, b in pairwise(sorted(set(rates))):
        gap = b - a
        if gap <= tolerance * max(abs(a), abs(b)) or gap * span <= tolerance:
            return exact_rates
    return ()


def keep_binary64_modes():
    """Report a cancelling sum whose modes could not be read with extended precision."""
    warn("a cancelling sum of response modes kept binary64 mode samples: a growing mode "
         "puts a decaying mode outside the extended-precision range, so the result "
         "carries the rounding of those samples", RuntimeWarning, stacklevel=2)


def decay_limit(integral, rates, span=None):
    """Safe truncation for decaying diagrams, including subsequent float parameters.

    A finite binary64 scalar or inverse nonzero scalar costs at most 1075
    binary exponent bits. A native C basis coefficient can contain inverse
    sums/differences of binary rates and an inverse correlation time, as well
    as time powers and two noise amplitudes. Reserve 16 such factors per
    line, vertex and integration coordinate, plus the actual index/prefactor
    multiplicities. This overbounds their natural logarithms too. With a
    growing mode present, propagator amplification has no rate-free bound:
    over a known time span each line amplifies by at most that span times
    the fastest growth rate.
    """
    if min(rates) < 0 and span is None:
        return None
    from .moment_polynomial import _powers
    term = integral.diagram_term
    count = (2 + len(term.propagators) + len(term.integration_vars)
             + sum(_powers(term.coupling_sum).values()))
    growth = int(-min(rates) * span * count) + 1 if min(rates) < 0 else 0
    return (16 * 1075 * count + abs(int(term.rational_prefactor.numerator)).bit_length()
            + sum(int(size).bit_length() for _, size in term.summation_indices) + growth)


@lru_cache(maxsize=2048)
def _exp(exponent, limit):
    if not exponent:
        return Fraction(1)
    if limit is not None and exponent < -limit:
        return Fraction(0)
    # Preserve tiny values that can still be amplified by other lines or
    # extreme coordinates, while bounding the size of each rational operand.
    if abs(exponent) > 250000:
        raise ValueError("requested pointwise OU mode exceeds the high-precision numerical range")
    with localcontext(moment_context()) as ctx:
        value = Decimal(exponent.numerator) / Decimal(exponent.denominator)
        ctx.prec = 96 + 3 * max(0, -value.adjusted())
        value = Decimal(exponent.numerator) / Decimal(exponent.denominator)
        return Fraction(value.exp())


def _decay(early, late, limit):
    # exp(-early-late). The precision of _exp follows the size of its exponent, and
    # basis terms that share the lag cancel in the age. Two factors keep both scales.
    if early > 0 and late > 0:
        return _exp(-early, limit) * _exp(-late, limit)
    return _exp(-early - late, limit)


class ModeBatch:
    """Read native modes only at quadrature nodes contributing to a component sum."""

    def __init__(self, size, count, support, read):
        self.size = size
        self.count = count
        self.support = support
        self.read = read
        self.entries = {}

    def entry(self, a, b, nodes):
        if (a, b) not in self.entries:
            self.entries[a, b] = (np.zeros(self.count, dtype=object), np.zeros(self.count, dtype=bool))
        values, seen = self.entries[a, b]
        needed = nodes[~seen[nodes]]
        if len(needed):
            supported = self.support(a, b)
            if np.ndim(supported):
                active = needed[supported[needed]]
            else:
                active = needed if supported else ()
            if len(active):
                values[active] = self.read(a, b, active)
            seen[needed] = True
        return values[nodes]

    def trace(self, nodes):
        return sum(self.entry(a, a, nodes) for a in range(self.size))

    def matrix(self, nodes):
        return np.stack([np.stack([self.entry(a, b, nodes) for b in range(self.size)], axis=-1)
                         for a in range(self.size)], axis=1)

    def possible(self, entry, *, isotropic=False):
        if entry is not None:
            return self.support(*entry)
        support = np.zeros(self.count, dtype=bool)
        for a in range(self.size):
            for b in (range(self.size) if isotropic else (a,)):
                support |= self.support(a, b)
        return support


def response_batches(integral, times, rates):
    def batch(left, right):
        lags = [Fraction(float(t)) - Fraction(float(s)) for t, s in zip(left, right)]
        causal = left > right
        def support(a, b):
            return causal if a == b else False
        def read(a, b, nodes):
            return [_exp(-rates[a] * lags[i], limit) for i in nodes]
        return ModeBatch(len(rates), len(lags), support, read)

    edges = integral._kept_r_propagator_objects()
    stamps = [np.asarray(times(label), dtype=float)
              for edge in edges for label in (edge.spatial_left, edge.spatial_right)]
    span = max(map(np.max, stamps)) - min(map(np.min, stamps)) if stamps and len(stamps[0]) else 0.
    limit = decay_limit(integral, rates, Fraction(float(span)))
    return [(batch(times(edge.spatial_left), times(edge.spatial_right)),
             edge.index_left, edge.index_right, None) for edge in edges]


def native_covariance(cache):
    """Only replace native direct C; custom callbacks and cached tables define their own values."""
    from .evaluate import PropagatorCache

    cache = getattr(cache, "_source", cache)
    kernel = getattr(cache, "c_value_fn", None)
    if (type(cache) not in (PropagatorCache, ClosedFormPropagators) or
            any(name in vars(cache) for name in ("C_value", "C_at_batch", "C_diagonal"))):
        return None
    if (type(kernel) is ClosedFormC and getattr(cache, "_closed_form_only", False)
            and getattr(cache.model, "c_initial", None) is None
            and (not kernel.lam or kernel.temporal_kind == "exponential")):
        return kernel
    return None


def covariance_batch(integral, kernel, x, t, y, s, diagonal=False):
    """Evaluate the finite-age OU/white covariance before rounding different modes."""
    n = len(t)
    radius = _separation(np.asarray(x, dtype=float), np.asarray(y, dtype=float), batched=False)
    colored_amplitude = (Fraction(kernel.lam) * Fraction(kernel.spatial_factor(radius))
                         if kernel.lam else 0)
    rates = tuple(map(Fraction, kernel.gamma))
    k = 1 / Fraction(kernel.sigma_t) if kernel.lam else 0
    origin = Fraction(kernel.t_min)
    white = kernel.sigma2
    limit = decay_limit(integral, (*rates, *integral.rates))
    times = [(Fraction(float(u)) - origin, Fraction(float(v)) - origin) for u, v in zip(t, s)]

    started = np.asarray([min(u, v) != 0 for u, v in times])
    def support(a, b):
        if (diagonal and a != b) or not ((colored_amplitude and a == b) or
                                         (white is not None and white[a][b])):
            return False
        return started

    def read(a, b, nodes):
        colored = colored_amplitude if a == b else 0
        impulse = Fraction(white[a][b]) if white is not None else 0
        out = []
        for i in nodes:
            u, v = times[i]
            age, lag = min(u, v), abs(u-v)
            early, late = (rates[a], rates[b]) if u <= v else (rates[b], rates[a])
            terms = _covariance_basis(early, late, k, colored, impulse, 1, "rational")
            out.append(sum(c * age**p * lag**q * _decay(ra * age, rb * lag, limit)
                           for c, ra, p, rb, q in terms))
        return out
    return ModeBatch(len(rates), n, support, read)


def covariance_lookup(integral, cache, positions, direction, where, lookup):
    if not integral.spatial.c_propagators:
        return lookup
    kernel = native_covariance(cache)
    if kernel is None:
        return lookup
    groups = integral._resolve_group_x(integral.spatial, positions, direction, where=where)
    at = integral.spatial.direction_map
    def read(left, right, t, s):
        return covariance_batch(integral, kernel, groups[at[left]], t, groups[at[right]], s,
                                diagonal=cache.model.diag_C)
    return read

"""Conditional orthogonal Haar averages for the site-cubic variance.

Every matrix is O diag(f) Oᵀ for the same Haar orthogonal O. After tracing
the external site there are at most two interaction sites through order two.
A single row x is uniform on the sphere. Given x, a different row y is
uniform on its perpendicular sphere. These two sphere moments implement
the required orthogonal Weingarten integrals without enumerating O entries.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import permutations
from math import prod

import numpy as np


@lru_cache(maxsize=None)
def _sphere_terms(factors):
    """Spectral trace products for E[∏(xᵀ f_i x)].

    A cycle of length k contributes 2**(k-1) tr(product of its factors).
    Factors are bit masks of mutually commuting diagonal matrices.
    """
    terms = Counter()
    for perm in permutations(range(len(factors))):
        visited = set()
        cycles = []
        for start in range(len(factors)):
            if start in visited:
                continue
            i = start
            mask = 0
            while i not in visited:
                visited.add(i)
                mask |= factors[i]
                i = perm[i]
            cycles.append(mask)
        terms[tuple(sorted(cycles))] += 2 ** (len(factors) - len(cycles))
    return terms


# A,B,D,E identify four spectral functions. Joining bits multiplies them
# inside a quadratic form (or, after Haar averaging, a single trace).
A, B, D, E = 1, 2, 4, 8


@lru_cache(maxsize=64)
def _trace_plan(kind, size, correction):
    """Coefficients of products of normalized spectral traces.

    z=1/N. For correction=True return the derivative at z=0. The rational
    denominator of the k-th spherical moment is ∏_{j=0}^{k-1}(1+2jz).
    """
    z = 0.0 if size is None else 1.0 / size
    plan = Counter()

    def add(scale, factors, *, outer_trace=(), projected=False, extra_power=0):
        k = len(factors)
        denominator = prod(1 + 2 * j * z for j in range(k))
        if projected:
            denominator *= 1 + z
        for cycles, multiplicity in _sphere_terms(factors).items():
            power = k - len(cycles) + extra_power
            if correction:
                weight = (-(k * (k - 1) + int(projected)) if power == 0
                          else int(power == 1))
            else:
                weight = z**power / denominator
            key = tuple(sorted(outer_trace + cycles))
            plan[key] += scale * multiplicity * weight

    if kind == "one":
        add(1, (A, B))
    else:
        # i=j term, common to both graph contractions.
        add(1, (A, B, D, E))
        if kind == "diagonals":
            # N⁻¹ Σ_ij Aij Bij Dii Ejj. P=I−xxᵀ,
            # K_ab=xᵀAPBx. The i≠j term integrates y's four entries:
            # E_x[d_x (K_ab tr(P E) + 2 xᵀAPE PBx)] / (N+1).
            add(1, (D, A | B), outer_trace=(E,), projected=True)
            add(-1, (D, A, B), outer_trace=(E,), projected=True)
            for scale, factors in (
                (-1, (D, E, A | B)), (3, (D, E, A, B)),
                (2, (D, A | B | E)), (-2, (D, A, E | B)),
                (-2, (D, A | E, B)),
            ):
                add(scale, factors, projected=True, extra_power=1)
        else:
            # N⁻¹ Σ_ij Aij Bij Dij Eij. Pair the four y's; for each
            # pairing the projected second moments give K_ab K_de/(N+1).
            for b, d, e in ((B, D, E), (D, B, E), (E, B, D)):
                for scale, factors in (
                    (1, (A | b, d | e)), (-1, (A, b, d | e)),
                    (-1, (A | b, d, e)), (1, (A, b, d, e)),
                ):
                    add(scale, factors, projected=True, extra_power=1)
    return tuple((masks, weight) for masks, weight in plan.items() if weight)


def _haar(kind, lines, weights, size, correction):
    traces = {}

    def trace(mask):
        if mask not in traces:
            factors = [line for j, line in enumerate(lines) if mask & (1 << j)]
            traces[mask] = np.sum(prod(factors) * weights, axis=-1)
        return traces[mask]

    return sum(weight * prod(trace(mask) for mask in masks)
               for masks, weight in _trace_plan(kind, size, correction))


def variance_coefficient(density, noise, t_min, t, order, n_gauss, size, correction,
                         covariance):
    rates, weights = density.nodes, density.weights

    def c(left, right):
        return covariance(rates, left, right, noise, t_min)

    def r(left, right):
        return np.exp(-np.asarray(left - right)[..., None] * rates)

    def haar(kind, *lines):
        return _haar(kind, lines, weights, size, correction)

    if order == 0:
        return 0.0 if correction else float(c(t, t) @ weights)
    nodes, gl_weights = np.polynomial.legendre.leggauss(n_gauss)
    nodes, gl_weights = (nodes + 1) / 2, gl_weights / 2
    s = t_min + (t - t_min) * nodes
    if order == 1:
        value = haar("one", r(t, s) * c(t, s), c(s, s))
        return float(-6 * (t - t_min) * (value @ gl_weights))

    # x = x0 + g x1 + g² x2. Gaussian contractions of x1² and 2 x0 x2
    # on t_min < v < u < t. x1² is symmetric under exchanging u and v.
    u = s[:, None]
    v = t_min + (u - t_min) * nodes
    cuu, cvv, cuv = c(u, u), c(v, v), c(u, v)
    rtu, ruv = r(t, u), r(u, v)
    rtr = rtu * r(t, v)
    rtc = rtu * c(t, v)
    x1_squared = (18 * haar("diagonals", rtr, cuv, cuu, cvv)
                  + 12 * haar("cross", rtr, cuv, cuv, cuv))
    x0_x2 = (36 * haar("diagonals", ruv, cuv, rtu * c(t, u), cvv)
             + 18 * haar("diagonals", rtc, ruv, cuu, cvv)
             + 36 * haar("cross", rtc, ruv, cuv, cuv))
    return float((t - t_min) * gl_weights @ (
        (u - t_min) * (x1_squared + x0_x2)) @ gl_weights)

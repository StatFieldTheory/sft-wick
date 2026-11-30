"""Ordered quadrature for the scalar quartic fourth-order skeleton."""

from collections import Counter
from functools import cache

import numpy as np

# Ranks of (t,s,u,v) with u >= v. Other chambers exchange the two internal clocks.
_TIME_RANKS = ((3, 2, 1, 0), (3, 1, 2, 0), (3, 0, 2, 1))
# All response graphs have three R and four C lines. For noise it is two and five.
_LINE_POWERS = ((3, 4), (2, 5))


@cache
def _fourth_order_terms():
    from .. import Action, Field, Vertex, compute_moment
    from .amputation import amputate

    phi, psi = Field("phi", "physical"), Field("psi", "response")
    action = Action([Vertex([psi, phi, phi, phi], "g")])
    terms = []
    for other in (psi, phi):
        ops = [phi("t"), other("s")]
        description = tuple(
            (op.field.name, op.component_index, op.spatial_arg) for op in ops
        )
        series = compute_moment(
            ops,
            action,
            order=4,
            target="skeleton",
            routing="multiplicity",
            diag_R=True,
            diag_C=True,
            iso_R=True,
            iso_C=True,
            response_phase=True,
        )
        terms.append(tuple(amputate(t, description) for t in series.diagram_terms(4)))
    return tuple(terms)


def _polynomial(terms, rank, n_response):
    polynomial = Counter()
    for term in terms:
        if (
            term.local
            or len(term.integration_times) != 2
            or len(term.propagators) != 7
            or sum(line.kind == "R" for line in term.propagators) != n_response
            or term.summation_indices
            or any(end.lag for end in term.ends)
        ):
            raise RuntimeError("unexpected scalar quartic skeleton geometry")
        t, s = (end.anchor for end in term.ends)
        u, v = term.integration_times
        if len({t, s, u, v}) != 4:
            raise RuntimeError("quartic skeleton requires four distinct time labels")
        # The MSR action coefficient of the model's physical unit coupling is i.
        weight = complex(
            term.dyson_factor * term.source.evaluate_coupling({"g": 1j}).item()
        )
        if weight.imag:
            raise RuntimeError("expected a real scalar quartic skeleton coefficient")
        for first, second in ((u, v), (v, u)):
            clock = {name: i for i, name in enumerate((t, s, first, second))}
            factors = Counter()
            for line in term.propagators:
                a, b = clock[line.spatial_left], clock[line.spatial_right]
                if a == b or line.kind not in ("R", "C"):
                    raise RuntimeError("unexpected line in the scalar quartic skeleton")
                if line.kind == "R" and rank[a] <= rank[b]:
                    break
                if rank[a] < rank[b]:
                    a, b = b, a
                factors[line.kind, a, b] += 1
            else:
                polynomial[tuple(sorted(factors.items()))] += weight.real
    return polynomial


@cache
def _chamber_polynomials():
    terms = _fourth_order_terms()
    chambers = []
    for rank in _TIME_RANKS:
        channels = tuple(
            _polynomial(channel, rank, r)
            for channel, (r, _) in zip(terms, _LINE_POWERS, strict=True)
        )
        factors = sorted(
            {factor for p in channels for monomial in p for factor in monomial}
        )
        chambers.append((channels, factors))
    return tuple(chambers)


def _interpolation_stencil(size, knots, later, earlier):
    indices = np.arange(size)
    cell = np.minimum(np.searchsorted(knots, indices, side="right") - 1, len(knots) - 2)
    position = (indices - knots[cell]) / np.diff(knots)[cell]
    i, j = cell[later], cell[earlier]
    u, v = position[later], position[earlier]
    same = i == j
    weights = (
        np.where(same, 1 - u, (1 - u) * (1 - v)),
        np.where(same, u - v, u * (1 - v)),
        np.where(same, 0, (1 - u) * v),
        np.where(same, v, u * v),
    )
    corners = ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1))
    return tuple(zip(corners, weights, strict=True))


class _QuarticRule:
    def __init__(self, size, dt, n_gauss, panels):
        self.size = size
        self.knots = np.rint(np.linspace(0, size - 1, panels + 1)).astype(np.intp)
        self.pinned_triangle = np.tril_indices(len(self.knots))
        self.lower = np.tril_indices(size)
        self.stencil = (
            _interpolation_stencil(size, self.knots, *self.lower)
            if panels < size - 1
            else None
        )
        nodes, weights = np.polynomial.legendre.leggauss(n_gauss)
        nodes, weights = (nodes + 1) / 2, weights / 2
        self.x, self.y = (a.ravel() for a in np.meshgrid(nodes, nodes, indexing="ij"))
        time_fraction, self.time_exponent = np.frexp(dt)
        self.weights = time_fraction**2 * np.multiply.outer(weights, weights).ravel()

    def _ordered_integrals(self, t, s, tables, exponents):
        x, y = self.x, self.y
        width = t - s
        regions = (
            ((t, s, s * x, s * x * y), s**2 * x),
            ((t, s, s + width * x, s * y), width * s),
            ((t, s, s + width * x, s + width * x * y), width**2 * x),
        )
        result = [np.zeros(len(t)), np.zeros(len(t))]
        for (channels, factors), (clocks, jacobian) in zip(
            _chamber_polynomials(), regions, strict=True
        ):
            active = jacobian[:, 0] > 0
            if not np.any(active):
                continue
            samples = {}
            for (kind, a, b), power in factors:
                key = kind, a, b
                if key not in samples:
                    values = tables[kind](clocks[a][active], clocks[b][active])
                    samples[key] = np.ldexp(values, -exponents[kind][active, None])
            powers = {(key, power): samples[key] ** power for key, power in factors}
            jacobian = jacobian[active]
            for out, polynomial in zip(result, channels, strict=True):
                total = np.zeros((len(jacobian), len(x)))
                for monomial, coefficient in polynomial.items():
                    value = coefficient
                    for factor in monomial:
                        value = value * powers[factor]
                    total += value
                # Each pin uses the same reduction even when extending the
                # grid changes the number of active pins in this batch.
                total *= jacobian
                total *= self.weights
                out[active] += total.sum(axis=1)
        return result

    def __call__(self, response, covariance, coupling):
        if coupling == 0:
            return [np.zeros((self.size, self.size)) for _ in _LINE_POWERS]
        # Separate powers of two before taking products of the interpolated
        # lines. Use only the causal prefix through the later pinned time,
        # so extending the table cannot change the scaling of an old pin.
        g_fraction, g_exponent = np.frexp(coupling)
        time_and_coupling = 2 * self.time_exponent + 4 * g_exponent
        tables = {"R": response, "C": covariance}
        exponents = {}
        for kind, table in tables.items():
            row_max = np.max(np.tril(np.abs(table.data)), axis=1)
            _, exponents[kind] = np.frexp(np.maximum.accumulate(row_max))
        count = len(self.pinned_triangle[0])
        pinned = [np.zeros(count), np.zeros(count)]
        for start in range(0, count, 256):
            span = slice(start, start + 256)
            later, earlier = (self.knots[i[span]] for i in self.pinned_triangle)
            scales = {kind: values[later] for kind, values in exponents.items()}
            blocks = self._ordered_integrals(
                later[:, None], earlier[:, None], tables, scales
            )
            for dst, block, (r, c) in zip(pinned, blocks, _LINE_POWERS, strict=True):
                exponent = time_and_coupling + r * scales["R"] + c * scales["C"]
                dst[span] = np.ldexp(g_fraction**4 * block, exponent)

        result = [np.zeros((self.size, self.size)) for _ in pinned]
        for out, values in zip(result, pinned, strict=True):
            if self.stencil is None:
                out[self.lower] = values
            else:
                coarse = np.zeros((len(self.knots), len(self.knots)))
                coarse[self.pinned_triangle] = values
                out[self.lower] = sum(
                    weight * coarse[ix] for ix, weight in self.stencil
                )
        upper = np.triu_indices(self.size, k=1)
        result[1][upper] = result[1].T[upper]
        return result

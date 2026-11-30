"""Panelwise Gauss–Legendre contraction for scalar tabulated propagators.

With two pinned ends and one integration time, every integrand factors into
a function of the pins and two pin-to-node tables. A matrix product then
integrates all pin pairs at once. A local kernel with two integration times
has three such factors. Its diagonal panel squares are split into triangles
at the response jump and the covariance kink.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import fsum

import numpy as np
from numpy.polynomial.legendre import leggauss


@dataclass(frozen=True)
class _Graph:
    local: bool
    internal: int
    # (left clock, right clock, forward R, reverse R, C), left <= right.
    edges: tuple

    def powers(self, left, right):
        for a, b, nr, nrt, nc in self.edges:
            if (a, b) == (left, right):
                return nr, nrt, nc
        return 0, 0, 0


def _graph(term):
    a, b = term.ends
    if (
        term.source.equal_time_aliases
        or term.source.r_absorbed_pairs
        or term.source.time_lags
        or a.lag
        or b.lag
    ):
        return None
    internal = len(term.integration_times)
    if internal > (2 if term.local else 1):
        return None
    clocks = [a.anchor] if term.local else [a.anchor, b.anchor]
    clocks.extend(term.integration_times)
    ids = {name: i for i, name in enumerate(clocks)}
    counts = defaultdict(lambda: [0, 0, 0])
    children = defaultdict(set)
    for line in term.propagators:
        if line.spatial_left not in ids or line.spatial_right not in ids:
            return None
        i, j = ids[line.spatial_left], ids[line.spatial_right]
        if line.kind == "R":
            children[i].add(j)
            if i == j:
                return None
            factor = 0 if i < j else 1
        elif line.kind == "C":
            factor = 2
        else:
            return None
        counts[min(i, j), max(i, j)][factor] += 1
    # With a retarded path to a pin each integrated clock is bounded by
    # that pin. We may then sum over the full tabulation domain and let
    # each retarded factor enforce its own support.
    reached = {0}
    if term.channel == "C" and not term.local:
        reached.add(1)
    todo = list(reached)
    while todo:
        fresh = children[todo.pop()] - reached
        todo.extend(fresh)
        reached.update(fresh)
    if len(reached) != len(ids):
        return None
    edges = tuple((i, j, *powers) for (i, j), powers in sorted(counts.items()))
    return _Graph(term.local, internal, edges)


def _product(lines, powers):
    values = None
    for line, power in zip(lines, powers):
        if power:
            factor = line if power == 1 else line**power
            values = factor if values is None else values * factor
    return values if values is not None else np.ones_like(lines[0])


class _Tables:
    def __init__(self, grid, response, covariance):
        self.width = np.diff(grid)
        self.r = response
        self.c = covariance
        self.diag = np.diag(covariance)
        self.older = np.arange(len(grid))[:, None] > np.arange(len(grid) - 1)

    def pin_node(self, x):
        """R(i,u), R(u,i), C(i,u) for every pin i and fractional panel node u."""

        def along_row(matrix):
            return (1 - x) * matrix[:, :-1] + x * matrix[:, 1:]

        return (
            along_row(self.r) * self.older,
            along_row(self.r.T) * ~self.older,
            along_row(self.c),
        )

    def node_diag(self, x):
        return (1 - x) * self.diag[:-1] + x * self.diag[1:]

    def off_panel(self, x, y, powers):
        """Product at interior u_k(x), v_l(y), excluding their common panel."""

        def bilinear(matrix):
            edge = (1 - y) * matrix[:, :-1] + y * matrix[:, 1:]
            return (1 - x) * edge[:-1] + x * edge[1:]

        forward = np.tril(bilinear(self.r), -1)
        reverse = np.triu(bilinear(self.r.T), 1)
        result = _product((forward, reverse, bilinear(self.c)), powers).copy()
        np.fill_diagonal(result, 0)
        return result

    def same_panel(self, x, y, powers):
        """Ordered triangular interpolation within every diagonal panel."""
        hi, lo = max(x, y), min(x, y)

        def triangle(matrix):
            return (
                (1 - hi) * matrix.diagonal()[:-1]
                + (hi - lo) * matrix.diagonal(-1)
                + lo * matrix.diagonal()[1:]
            )

        response = triangle(self.r)
        zero = np.zeros_like(response)
        return _product(
            (
                response if x > y else zero,
                response if y > x else zero,
                triangle(self.c),
            ),
            powers,
        )


def _integral(graph, tables, nodes, weights):
    # Indices 0,1 are both pins for a memory kernel, and 0 is the sole
    # pin for a local kernel. The remaining indices are integration times.
    u = 1 if graph.local else 2
    v = u + 1

    def pin_factor(i, j, phase, lines):
        out = _product(lines, graph.powers(i, j))
        loops = graph.powers(j, j)[2]
        return out * tables.node_diag(phase) ** loops if loops else out

    if graph.internal == 0:
        return 1.0
    result = 0.0
    for x, wx in zip(nodes, weights):
        lines = tables.pin_node(x)
        ax = pin_factor(0, u, x, lines)
        dx = wx * tables.width
        if graph.internal == 1:
            if graph.local:
                result = result + ax @ dx
            else:
                bx = _product(lines, graph.powers(1, u))
                result = result + (ax * dx) @ bx.T
            continue

        for y, wy in zip(nodes, weights):
            ay = pin_factor(0, v, y, tables.pin_node(y))
            dy = wy * tables.width
            uv = tables.off_panel(x, y, graph.powers(u, v))
            result = result + np.sum(((ax * dx) @ uv) * (ay * dy), axis=1)

            # Two ordered triangles. Here x is the larger fraction, and
            # the smaller fraction is x*y. Each Jacobian is x * width².
            z = x * y
            inner = tables.pin_node(z)
            az_v = pin_factor(0, v, z, inner)
            az_u = pin_factor(0, u, z, inner)
            ax_v = pin_factor(0, v, x, lines)
            upper = tables.same_panel(x, z, graph.powers(u, v))
            lower = tables.same_panel(z, x, graph.powers(u, v))
            result = result + (ax * az_v * upper + ax_v * az_u * lower) @ (x * dx * dy)
    return result


def scalar_kernel_grid(
    terms, grid, response, covariance, weights, *, n_gauss, trapezoid=False
):
    """Return (memory, local) for weighted scalar terms, or None for fallback.

    The caller validates the grid and tabulations and supplies one real
    time-independent scalar coupling weight per term, already rotated to
    the physical kernel channel. The response diagonal is the causal-side
    value. The cutoff on the number of quadrature nodes below exploits
    polynomial exactness on each panel of the interpolated input.
    """
    graphs = defaultdict(list)
    for term, weight in zip(terms, weights, strict=True):
        graph = _graph(term)
        if graph is None or (trapezoid and graph.internal > 1):
            return None
        graphs[graph].append(weight)
    tables = _Tables(grid, response, covariance)
    memory = np.zeros_like(response)
    local = np.zeros_like(tables.diag)
    # R(t_i,t_j) contributes at i=j from the side t_i>t_j. Its reversed
    # orientation vanishes on that side, even on a noise diagram.
    reverse = response.T.copy()
    np.fill_diagonal(reverse, 0)
    pin_lines = response, reverse, covariance
    for graph, amplitudes in graphs.items():
        weight = fsum(amplitudes)
        if not weight:
            continue
        pin = tables.diag ** graph.powers(0, 0)[2]
        # In disjoint panels each incident propagator is affine in a
        # given node. Within a diagonal triangle the largest node also
        # enters the inner coordinate and the single Duffy Jacobian.
        degree = sum(sum(edge[2:]) for edge in graph.edges) + int(graph.internal == 2)
        if trapezoid:
            # At a pinned clock each endpoint takes its own panel's
            # causal-side limit, as in the composite Volterra trapezoid.
            nodes, weights = (0.0, 1.0), (0.5, 0.5)
        else:
            n = min(n_gauss, (degree + 2) // 2)
            z, w = leggauss(n)
            nodes, weights = (z + 1) / 2, w / 2
        value = _integral(graph, tables, nodes, weights)
        if graph.local:
            local += weight * pin * value
        else:
            direct = _product(pin_lines, graph.powers(0, 1))
            second = tables.diag ** graph.powers(1, 1)[2]
            memory += weight * pin[:, None] * second * direct * value
    return memory, local

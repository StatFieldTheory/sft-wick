"""Scalar tabulations, ordered diagonal cells and the causal-side boundary."""

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

import sft_wick as sw
from sft_wick.ext._scalar_kernel_grid import scalar_kernel_grid
from sft_wick.ext.amputation import amputate


def _series(channel, target):
    phi, psi = sw.Field("phi", "physical"), sw.Field("psi", "response")
    ops = [phi("x"), (psi if channel == "R" else phi)("y")]
    description = tuple(
        (op.field.name, op.component_index, op.spatial_arg) for op in ops
    )
    action = sw.Action([sw.Vertex([psi, phi, phi, phi], "g")])
    series = sw.compute_moment(
        ops, action, order=3, target=target, routing="multiplicity"
    )
    return [
        [amputate(t, description) for t in series.diagram_terms(order)]
        for order in range(1, 4)
    ]


def _oracle(terms, weights, grid, r, c):
    """Directly multiply every labelled internal line at ordered GL samples."""
    # The reference visits one pin pair at a time, and splits the second
    # integration variable at the first's time, in addition to grid knots.
    xi, wi = leggauss(6)

    def nodes(extra=None):
        knots = grid if extra is None else np.unique(np.append(grid, extra))
        for a, b in zip(knots, knots[1:]):
            for x, w in zip(xi, wi):
                yield a + (b - a) * (1 + x) / 2, w * (b - a) / 2

    def line(table, t, s):
        def loc(v):
            k = np.searchsorted(grid[1:-1], v, side="right")
            return k, (v - grid[k]) / (grid[k + 1] - grid[k])

        i, x = loc(t)
        j, y = loc(s)
        if i != j:
            return np.array([1 - x, x]) @ table[i : i + 2, j : j + 2] @ [1 - y, y]
        # Continue each smooth branch to its side of the diagonal.
        corner = table[i + 1, i] if x >= y else table[i, i + 1]
        return (
            (1 - max(x, y)) * table[i, i]
            + abs(x - y) * corner
            + min(x, y) * table[i + 1, i + 1]
        )

    expected = np.zeros_like(r)
    local = np.zeros_like(grid)
    for term, weight in zip(terms, weights):
        a, b = (end.point for end in term.ends)

        def evaluate(clocks):
            value = weight
            for p in term.propagators:
                u, v = clocks[p.spatial_left], clocks[p.spatial_right]
                if p.kind == "R":
                    if u < v or (
                        u == v and (p.spatial_left, p.spatial_right) != (a, b)
                    ):
                        return 0.0
                    value *= line(r, u, v)
                else:
                    value *= line(c, u, v)
            return value

        for i, t in enumerate(grid):
            for j, s in enumerate(grid):
                if term.local and i != j:
                    continue
                clocks = {a: t, b: s}
                args = term.integration_times
                if len(args) == 0:
                    value = evaluate(clocks)
                elif len(args) == 1:
                    value = sum(
                        w * evaluate(dict(clocks, **{args[0]: u})) for u, w in nodes()
                    )
                else:
                    value = sum(
                        w * z * evaluate(dict(clocks, **{args[0]: u, args[1]: v}))
                        for u, w in nodes()
                        for v, z in nodes(u)
                    )
                if term.local:
                    local[i] += value
                else:
                    expected[i, j] += value
    return expected, local


@pytest.mark.parametrize("target,channel", [("self_energy", "R"), ("self_energy", "C")])
def test_two_pin_gl_matches_independent_ordered_integral(target, channel):
    grid = np.array([0.5, 0.61, 1.2, 1.75])
    r = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.8, 1.0, 0.0, 0.0],
            [0.3, 0.55, 1.0, 0.0],
            [0.2, 0.35, 0.76, 1.0],
        ]
    )
    c = np.array(
        [
            [0.4, 0.2, 0.1, 0.15],
            [0.2, 0.9, 0.38, 0.27],
            [0.1, 0.38, 1.1, 0.51],
            [0.15, 0.27, 0.51, 0.8],
        ]
    )
    for terms in _series(channel, target):
        weights = [
            (term.dyson_factor * term.source.evaluate_coupling({"g": 0.4j})).real.item()
            for term in terms
        ]
        reference = _oracle(terms, weights, grid, r, c)
        result = scalar_kernel_grid(terms, grid, r, c, weights, n_gauss=8)
        for actual, expected in zip(result, reference):
            np.testing.assert_allclose(actual, expected, atol=5e-14, rtol=3e-14)

"""Integrate pendant time variables conditional on the adjacent time."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from math import isfinite

import numpy as np

from .arithmetic import RationalArray


def _absolute_time(a: float, b: float, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    width = b - a
    return a + width*left if isfinite(width) else a*right + b*left


@dataclass(frozen=True)
class ClockSample:
    """A batched time in one band, with both boundary distances in units of its width."""

    band: int
    left: np.ndarray
    right: np.ndarray


class LeafPlan:
    """At fixed component indices each factor has a known set of active clocks.

    A clock with a single remaining neighbor contributes a unary integral on
    that neighbor. Peel layers to leave a central root for a tree or a joint
    quadrature for the remaining core. Protected clocks stay in the joint rule.
    """

    def __init__(self, members, scopes, orders, lower, upper, breakpoints, protected=()):
        members = set(members)
        self.bands = tuple(pairwise(breakpoints))
        self.allowed = {
            v: [i for i, (a, b) in enumerate(self.bands) if lower[v] <= a < b <= upper[v]]
            for v in members
        }
        # A band width can exceed binary64 even when both endpoints are finite.
        self.widths = [RationalArray.samples(b) + -RationalArray.samples(a) for a, b in self.bands]
        self.orders = set(orders)
        graph = {v: set() for v in members}
        by_clock = {v: set() for v in members}
        for i, scope in enumerate(scopes):
            active = members.intersection(scope)
            for v in active:
                graph[v].update(active - {v})
                by_clock[v].add(i)
        for u, v in self.orders:
            if u in graph and v in graph:
                graph[u].add(v)
                graph[v].add(u)
        self.children = {v: [] for v in members}
        self.local = {}
        joint = set(range(len(scopes)))
        protected = set(protected)
        while len(graph) > 1:
            leaves = sorted(v for v in graph.keys() - protected if len(graph[v]) == 1)
            if not leaves:
                break
            if len(leaves) == len(graph):  # Last edge of a connected tree.
                leaves.pop()
            for v in leaves:
                parent, = graph.pop(v)
                graph[parent].remove(v)
                self.children[parent].append(v)
                self.local[v] = sorted(joint & by_clock[v])
                joint.difference_update(self.local[v])
        self.core = sorted(graph)
        self.joint = sorted(joint)

    def _segments(self, child, parent, clock):
        """Yield band, left margin, integration width, and right margin."""
        zeros = np.zeros_like(clock.left)
        for band in self.allowed[child]:
            if band == clock.band:
                if (parent, child) not in self.orders:
                    yield band, zeros, clock.left, clock.right
                if (child, parent) not in self.orders:
                    yield band, clock.left, clock.right, zeros
            else:
                forbidden = (child, parent) if band > clock.band else (parent, child)
                if forbidden not in self.orders:
                    yield band, zeros, np.ones_like(zeros), zeros

    def branches(self, parent, clock, nodes, weights, sample, channels, chunk_size):
        """Return branch products and their count of full-dimensional pieces.

        ``sample(factor_ids, times, size)`` returns the pointwise product for the
        indicated factors at all outer component assignments, shape (size, channels).
        Absolute times supplied to providers keep their original floating-point ABI.
        Widths are propagated inside each band, never recovered by subtracting them.
        """
        value = RationalArray(np.ones((len(clock.left), channels), dtype=object))
        pieces = 1
        parent_time = _absolute_time(*self.bands[clock.band], clock.left, clock.right)
        parents_per_batch = max(1, chunk_size // len(nodes))
        for child in self.children[parent]:
            integral = RationalArray(np.zeros((len(clock.left), channels), dtype=object))
            child_pieces = 0
            for band, start, width, end in self._segments(child, parent, clock):
                for i in range(0, len(width), parents_per_batch):
                    rows = slice(i, i + parents_per_batch)
                    for j in range(0, len(nodes), chunk_size):
                        cols = slice(j, j + chunk_size)
                        s = nodes[cols]
                        w = width[rows, None]
                        left = (start[rows, None] + w * s).ravel()
                        right = (end[rows, None] + w * (1. - s)).ravel()
                        factors, subpieces = self.branches(
                            child, ClockSample(band, left, right), nodes, weights,
                            sample, channels, chunk_size,
                        )
                        if self.local[child]:
                            times = {child: _absolute_time(*self.bands[band], left, right),
                                     parent: np.repeat(parent_time[rows], len(s))}
                            factors *= sample(self.local[child], times, len(left))
                        shaped = factors.reshape(len(w), len(s), channels)
                        measure = self.widths[band] * RationalArray.samples(w) * RationalArray.samples(weights[cols])
                        integral.add((shaped * measure[..., None]).sum(axis=1), rows)
                child_pieces += subpieces
            pieces *= child_pieces
            value *= integral
        return value, pieces

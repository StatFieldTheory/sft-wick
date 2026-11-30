"""Interpolation of covariance tables in diagonal and folded time coordinates.

The aliases in `sft_wick.evaluate` keep pickles from before this split readable.
New pickles that name these classes require a version with this module.
"""

from __future__ import annotations

import itertools
from copy import copy
from threading import Condition
from typing import Any

import numpy as np


class _LazyTableReplaced(Exception):
    """A lookup must restart after a spatial table replacement."""


class _LazyBuilds:
    """Single-flight cold builds with the parent lock as the metadata lock."""

    def __init__(self, lock):
        self._ready = Condition(lock)
        self._pending = set()

    def wait_for_key(self, lazy, key):
        """Join an in-flight build while releasing all parent RLock holds."""
        parent, attr = lazy.parent, "_lazy_" + lazy.mode
        token = (lazy, key)
        self._ready.wait_for(
            lambda: token not in self._pending or getattr(parent, attr) is not lazy
        )
        if getattr(parent, attr) is not lazy:
            raise _LazyTableReplaced
        return token

    def get_splines(self, lazy, key, x1, x2):
        parent = lazy.parent
        attr = "_lazy_" + lazy.mode
        with self._ready:
            token = self.wait_for_key(lazy, key)
            if key in lazy._splines_by_key:
                return lazy._splines_by_key[key]
            staged = copy(lazy)
            staged.parent = parent._table_candidate()
            staged.n_grid_builds = 0
            self._pending.add(token)

        completed = None
        try:
            completed = staged._build_and_certify(x1, x2)
        finally:
            with self._ready:
                lazy.n_grid_builds += staged.n_grid_builds
                active = getattr(parent, attr) is lazy
                if active and completed is not None:
                    splines, certificate = completed
                    if certificate is not None:
                        lazy._certificates[key] = certificate
                    lazy._splines_by_key[key] = splines
                self._pending.remove(token)
                self._ready.notify_all()
        if not active:
            raise _LazyTableReplaced
        return completed[0]

    def table_replaced(self):
        """Wake waiters once a newly staged table is visible."""
        self._ready.notify_all()


def _polynomial_weights(x: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Lagrange weights on a short, dimensionless stencil."""
    weights = np.ones((len(x), len(nodes)))
    for k, node in enumerate(nodes):
        for other_index, other in enumerate(nodes):
            if k != other_index:
                weights[:, k] *= (x - other) / (node - other)
    return weights


class _MinLagGrid:
    """Physical samples and an auxiliary extension of a min-time/lag table.

    Only the triangle ``s + u <= t_max`` is sampled from the physical
    kernels.  The rectangular spline needs values beyond that triangle;
    these are polynomial continuations of *table values*, not evaluations
    of R, noise or a user C outside its declared domain.

    For each lag, continue the last four in-domain min-time samples.  The
    two shortest nonzero intervals get three extra samples in total, all
    inside the domain, so their continuation remains cubic.  At maximum
    lag the interval has zero length; continue the preceding lag columns
    instead, preserving its single physical node.  Every original physical
    grid node is retained exactly.  Small full grids use the available
    lower-degree stencil at the last column.
    """

    def __init__(self, ts: np.ndarray):
        self.n = n = len(ts)
        if n < 2:
            raise ValueError("C tables require at least two time grid nodes")
        span = float(ts[-1] - ts[0])
        self.points: list[tuple[float, float]] = []
        self.columns: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for j in range(n):
            count = n - j
            indices = list(range(count))
            if count == 2:
                indices.extend((1.0 / 3.0, 2.0 / 3.0))
            elif count == 3:
                indices.append(0.5)
            start = len(self.points)
            for i in indices:
                earlier = float(ts[0] + span * i / (n - 1))
                # i+j <= n-1 by construction.  Clamp only roundoff at
                # the physical upper boundary, never an out-of-domain node.
                later = float(min(ts[-1], ts[0] + span * (i + j) / (n - 1)))
                self.points.append((later, earlier))
            regular = np.arange(start, start + count)
            order = np.argsort(indices)[-4:]
            self.columns.append(
                (regular, start + order, np.asarray(indices, dtype=float)[order])
            )

    def complete(self, values: np.ndarray) -> np.ndarray:
        """Expand ``(physical samples, *spatial)`` to ``(s, u, *spatial)``."""
        n = self.n
        grid = np.empty((n, n) + values.shape[1:], dtype=values.dtype)
        for j, (regular, support, coords) in enumerate(self.columns):
            count = len(regular)
            grid[:count, j] = values[regular]
            if j < n - 1 and count < n:
                weights = _polynomial_weights(np.arange(count, n), coords)
                grid[count:, j] = np.tensordot(weights, values[support], axes=(1, 0))
        start = max(0, n - 5)
        weights = _polynomial_weights(np.array([n - 1]), np.arange(start, n - 1))[0]
        grid[1:, -1] = np.tensordot(grid[1:, start:-1], weights, axes=(1, 0))
        return grid


def _spatial_row_groups(x1, x2, make_key):
    """Yield each table key, its first input row and the samples that use it."""
    if not len(x1):
        return
    if len(x1) == 1 or (np.all(x1 == x1[0]) and np.all(x2 == x2[0])):
        yield make_key(x1[0], x2[0]), 0, slice(None)
        return

    _, firsts, inverse, counts = np.unique(
        np.column_stack((x1, x2)), axis=0,
        return_index=True, return_inverse=True, return_counts=True,
    )
    order = np.argsort(inverse.reshape(-1), kind="stable")
    samples = np.split(order, np.cumsum(counts)[:-1])
    groups = {}
    # Distinct coordinate pairs can share a rounded spatial key. Traverse
    # them in input order so the scalar and batch calls build the same table.
    for row in np.argsort(firsts):
        k = firsts[row]
        key = make_key(x1[k], x2[k])
        groups.setdefault(key, (k, []))[1].append(samples[row])
    for key, (k, parts) in groups.items():
        yield key, k, np.concatenate(parts)


class _DiagLineSpline:
    """Picklable 1-D cubic spline of a C-table diagonal.

    Two things are true at once and neither alone gives a usable answer:

    * ``scipy.interpolate.CubicSpline`` is NOT picklable (scipy 1.18:
      ``TypeError: cannot pickle 'module' object``), so a
      :class:`PropagatorCache` holding one cannot be sent through joblib or
      saved, a regression against ``RectBivariateSpline``, which is.
    * ``RegularGridInterpolator(method='cubic')`` IS picklable but DIVERGES on
      this data as the grid refines: mid-cell relative error 4.0e-04 at
      n_grid=41 but 8.2e-03 at n_grid=321.  Swapping to it trades a
      serialisation bug for a numerical one.

    So keep the CubicSpline and make the *container* picklable: only the nodes
    and values are serialised, and the spline is rebuilt on first use.
    """

    __slots__ = ("_ts", "_v", "_cs")

    def __init__(self, ts, values):
        object.__setattr__(self, "_ts", np.asarray(ts, dtype=float))
        object.__setattr__(self, "_v", np.asarray(values, dtype=float))
        object.__setattr__(self, "_cs", None)

    def _spline(self):
        if self._cs is None:
            from scipy.interpolate import CubicSpline

            object.__setattr__(self, "_cs", CubicSpline(self._ts, self._v))
        return self._cs

    def __call__(self, t):
        return np.asarray(self._spline()(np.asarray(t, dtype=float)), dtype=float)

    def __getstate__(self):
        return (self._ts, self._v)

    def __setstate__(self, state):
        object.__setattr__(self, "_ts", state[0])
        object.__setattr__(self, "_v", state[1])
        object.__setattr__(self, "_cs", None)


def _diag_line_eval(itp, t):
    """Evaluate a :func:`_diag_line_interp` interpolator at scalar or array t."""
    return np.atleast_1d(itp(np.atleast_1d(np.asarray(t, dtype=float))))


class _MinLagTable:
    """The two halves of a ``C_ab`` table on ``(s, u) = (min(t1, t2),
    |t1 - t2|)``, which fold the time orders onto one point."""

    __slots__ = ()

    @staticmethod
    def _fold(t1: Any, t2: Any) -> tuple:
        """``(s, u, later_first)`` of two times."""
        return np.minimum(t1, t2), np.abs(t1 - t2), t1 >= t2

    def __getstate__(self):
        return {n: getattr(self, n) for n in self.__slots__}

    def __setstate__(self, state):
        for n, v in state.items():
            object.__setattr__(self, n, v)


class _MinLagSpline(_MinLagTable):
    """A ``C_ab`` table reparameterised by ``(s, u) = (min(t1,t2), |t1-t2|)``.

    ``C`` has a derivative discontinuity across ``t1 = t2``.  On a
    ``(t1, t2)`` tensor-product grid that kink runs diagonally through the
    cells, which a tensor-product spline cannot represent: the lazy table lost
    four orders of magnitude within one grid spacing of the diagonal (measured
    1.1e-02 at ``n_grid_t = 41``).  In ``(s, u)`` the same kink is the
    boundary ``u = 0`` and the spline is smooth in the interior.

    ``(s, u)`` folds the two time orders onto one point, so ``_ge`` is the
    later-first spline ``L_ab(s, u) = C_ab(x1, s+u; x2, s)`` and ``_lt``
    the earlier-first one ``E_ab(s, u) = C_ab(x1, s; x2, s+u)``.  At a
    swap-invariant spatial key a declared transposition
    ``C_ab(t1, t2) = C_ba(t2, t1)`` makes ``E_ab = L_ba``, so the caller
    passes the transposed entry and only one grid is built.
    """

    __slots__ = ("_ge", "_lt")

    def __init__(self, later_first, earlier_first):
        self._ge = later_first
        self._lt = earlier_first

    def __call__(self, t1, t2, grid=False):
        if grid:
            raise ValueError("_MinLagSpline does not implement grid=True")
        t1a = np.asarray(t1, dtype=float)
        t2a = np.asarray(t2, dtype=float)
        s, u, ge = self._fold(t1a, t2a)
        a = np.asarray(self._ge(s, u, grid=False), dtype=float)
        b = np.asarray(self._lt(s, u, grid=False), dtype=float)
        out = np.where(ge, a, b)
        return float(out) if out.ndim == 0 else out


class _MinLagInterp(_MinLagTable):
    """A full-grid C_ab table in ``(s, u, *spatial)`` coordinates.

    ``_ge`` evaluates ``L_ab(s, u, *spatial) = C_ab(x1, s+u; x2, s)`` and
    ``_lt`` the earlier-first half ``E_ab(s, u, *spatial) = C_ab(x1, s;
    x2, s+u)``.  At a swap-invariant spatial key (translation's r,
    rotation's cos) with a declared symmetry ``E_ab = L_ba``, so ``_lt`` is
    the transposed entry.  ``__call__`` matches
    ``RegularGridInterpolator.__call__``, an ``(n, ndim)`` point array.
    """

    __slots__ = ("_ge", "_lt")

    def __init__(self, later_first, earlier_first):
        self._ge = later_first
        self._lt = earlier_first

    @staticmethod
    def _evaluate(interp, pts):
        """Linear interpolation uses only physical time-cell vertices.

        In off-diagonal (t1,t2) cells this is the usual bilinear rule.
        A diagonal cell is split into the two time orders, each with
        three vertices.  Thus neither the C kink nor an auxiliary
        continuation is mixed into a linear cell, and a positive table
        remains positive.  Cubic interpolation retains the smooth
        min-time/lag spline and its auxiliary continuation.
        """
        if interp.method != "linear":
            return np.asarray(interp(pts))
        flat = pts.reshape(-1, pts.shape[-1])
        ts = interp.grid[0]
        earlier, later = flat[:, 0], flat[:, 0] + flat[:, 1]
        keep = (
            (earlier >= ts[0])
            & (later <= np.nextafter(ts[-1], np.inf))
            & (later >= earlier)
            & np.all(np.isfinite(flat), axis=1)
        )
        out = np.empty(len(flat), dtype=interp.values.dtype)
        if np.any(~keep):
            out[~keep] = interp(flat[~keep])
        if not np.any(keep):
            return out.reshape(pts.shape[:-1])
        earlier, later = earlier[keep], later[keep]
        i = np.clip(np.searchsorted(ts, earlier, side="right") - 1, 0, len(ts) - 2)
        k = np.clip(np.searchsorted(ts, later, side="right") - 1, 0, len(ts) - 2)
        a = np.clip((later - ts[k]) / (ts[k + 1] - ts[k]), 0.0, 1.0)
        b = np.clip((earlier - ts[i]) / (ts[i + 1] - ts[i]), 0.0, 1.0)
        diagonal = i == k
        s_idx = np.array([i, i, np.where(diagonal, i, i + 1), i + 1])
        t_idx = np.array([k, k + 1, k, k + 1])
        weights = np.array([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b])
        weights[:, diagonal] = np.array(
            [
                1 - a[diagonal],
                a[diagonal] - b[diagonal],
                np.zeros(np.count_nonzero(diagonal)),
                b[diagonal],
            ]
        )
        # The time coordinates are exact grid vertices.  Gather them
        # directly, interpolating only the remaining spatial axes; asking
        # RGI to rediscover all four time corners multiplies query cost.
        spatial_cells = []
        for axis, grid in enumerate(interp.grid[2:], start=2):
            coordinate = flat[keep, axis]
            if len(grid) == 1:
                spatial_cells.append(((np.zeros(len(coordinate), dtype=int), 1.0),))
                continue
            index = np.clip(
                np.searchsorted(grid, coordinate, side="right") - 1, 0, len(grid) - 2
            )
            fraction = (coordinate - grid[index]) / (grid[index + 1] - grid[index])
            spatial_cells.append(((index, 1 - fraction), (index + 1, fraction)))
        values = np.zeros(weights.shape, dtype=interp.values.dtype)
        for corner in itertools.product(*spatial_cells):
            indices = (s_idx, t_idx - s_idx) + tuple(c[0] for c in corner)
            spatial_weight = 1.0
            for _, weight in corner:
                spatial_weight = spatial_weight * weight
            values += interp.values[indices] * spatial_weight
        out[keep] = np.sum(weights * values, axis=0)
        return out.reshape(pts.shape[:-1])

    def __call__(self, pts):
        pts = np.asarray(pts, dtype=float)
        if pts.ndim == 1:
            pts = pts[None, :]
        t1, t2 = pts[..., 0], pts[..., 1]
        s, u, ge = self._fold(t1, t2)
        spa = pts[..., 2:]
        folded = np.concatenate([s[..., None], u[..., None], spa], axis=-1)
        # Each query needs only its own time-order branch.
        out = np.empty(t1.shape, dtype=self._ge.values.dtype)
        if np.any(ge):
            out[ge] = self._evaluate(self._ge, folded[ge])
        if np.any(~ge):
            out[~ge] = self._evaluate(self._lt, folded[~ge])
        return out

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return getattr(self._ge, name)

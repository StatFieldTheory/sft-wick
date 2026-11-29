"""Native time-only covariance from a frozen table of nodal blocks."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._native_protocol import capture_native_protocol


def _real64(data):
    array = np.asarray(data)
    if array.dtype.kind not in "iuf":
        raise ValueError("TabulatedC needs real numeric values")
    with np.errstate(over="ignore", under="ignore"):
        return np.array(array, dtype="<f8")


def _blend(weights, blocks):
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        a, b, c, d = (weight * block for weight, block in zip(weights, blocks))
        result = a + b + c + d
    tiny = np.finfo(float).tiny
    over = ~np.isfinite(result)
    indices = np.nonzero(over | (np.abs(result) < tiny))
    if indices[0].size:
        selected = [weight[indices[0], 0, 0] for weight in weights]
        corners = [np.where(weight != 0, block[indices], 0.0)
                   for weight, block in zip(selected, blocks)]
        scale = np.maximum.reduce([np.abs(block) for block in corners])
        balance = over[indices] | ((scale > 0) & (scale < tiny))
        if np.any(balance):
            # Recover convex bounds after rounded overflow, and avoid rounding
            # each weighted subnormal corner before their sum is formed.
            indices = tuple(axis[balance] for axis in indices)
            _, exponent = np.frexp(scale[balance])
            with np.errstate(under="ignore"):
                scaled = [np.ldexp(block[balance], -exponent) for block in corners]
                mixed = sum(weight[balance] * block for weight, block in zip(selected, scaled))
                bounded = np.clip(mixed, np.minimum.reduce(scaled), np.maximum.reduce(scaled))
                result[indices] = np.ldexp(bounded, exponent)
    return result


def _exact_blend(grid, t, s, i, j, corners):
    """Round once when an otherwise useful interpolation weight underflows."""
    from fractions import Fraction

    t, s, left_t, right_t, left_s, right_s = (
        Fraction(float(value)) for value in (t, s, grid[i], grid[i + 1], grid[j], grid[j + 1])
    )
    u, v = (t - left_t) / (right_t - left_t), (s - left_s) / (right_s - left_s)
    weights = (
        (1 - u, u - v, v, 0) if i == j
        else ((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v)
    )
    return [
        float(sum(weight * Fraction(float(value)) for weight, value in zip(weights, entries)))
        for entries in zip(*(block.ravel() for block in corners))
    ]


@dataclass(frozen=True, init=False)
class TabulatedC:
    """Time-only covariance for the direct ``c_closed_form`` lookup.

    Supply increasing time nodes and a full ``(n, n, N, N)`` covariance,
    or ``(n, n)`` for one component. Node blocks must obey
    ``C[i,j] == C[j,i].T``. Equal-time blocks and the strict lower triangle
    are held separately in immutable binary64 storage. Queries return
    matrices and broadcast over the time arguments.

    Linear interpolation is bilinear in distinct time cells and triangular
    within a shared cell. The same-cell rule retains a linear equal-time
    variance and the time-diagonal kink. The interpolated kernel is positive
    semidefinite if the full nodal covariance is positive semidefinite.
    The table specifies the complete C, with no spatial dependence.
    """

    _grid: bytes = field(repr=False)
    _lower: bytes = field(repr=False)
    _diagonal: bytes = field(repr=False)
    n_components: int
    method: str
    has_diagonal_kink = True

    def __init__(self, t_grid, values, method="linear"):
        if type(method) is not str or method != "linear":
            raise ValueError("TabulatedC method must be 'linear'")
        grid, blocks = _real64(t_grid), _real64(values)
        with np.errstate(over="ignore", invalid="ignore"):
            steps = np.diff(grid) if grid.ndim == 1 else np.array([])
        if grid.ndim != 1 or grid.size < 2 or not (
            np.all(np.isfinite(grid)) and np.all(np.isfinite(steps) & (steps > 0))
        ):
            raise ValueError("TabulatedC needs at least two finite, increasing time nodes")
        if blocks.ndim == 2:
            blocks = blocks[..., None, None]
        if (
            blocks.ndim != 4
            or blocks.shape[:2] != (grid.size, grid.size)
            or blocks.shape[2] != blocks.shape[3]
            or blocks.shape[2] == 0
            or not np.all(np.isfinite(blocks))
        ):
            raise ValueError("TabulatedC values must be finite and have shape (n,n) or (n,n,N,N)")
        if not np.array_equal(blocks, blocks.transpose(1, 0, 3, 2)):
            raise ValueError("TabulatedC must be symmetric under simultaneous time and component exchange")

        indices = np.arange(grid.size)
        diagonal = blocks[indices, indices]
        if np.any(np.diagonal(diagonal, axis1=-2, axis2=-1) < 0):
            raise ValueError("TabulatedC variances must be nonnegative")
        object.__setattr__(self, "_grid", grid.tobytes())
        object.__setattr__(self, "_lower", blocks[np.tril_indices(grid.size, k=-1)].tobytes())
        object.__setattr__(self, "_diagonal", diagonal.tobytes())
        object.__setattr__(self, "n_components", blocks.shape[2])
        object.__setattr__(self, "method", method)

    @property
    def t_grid(self) -> np.ndarray:
        """Read-only time nodes."""
        return np.frombuffer(self._grid, dtype="<f8")

    @property
    def diagonal(self) -> np.ndarray:
        """Read-only equal-time blocks with shape ``(n, N, N)``."""
        return self._blocks(self._diagonal)

    def _blocks(self, storage):
        n = self.n_components
        return np.frombuffer(storage, dtype="<f8").reshape(-1, n, n)

    def _nodes(self, i, j):
        diagonal = i == j
        values = self._blocks(self._lower)
        index = np.where(diagonal, 0, i * (i - 1) // 2 + j)
        return np.where(diagonal[:, None, None], self.diagonal[i], values[index])

    def _check_components(self, diag_C, iso_C=False):
        n = self.n_components
        if n == 1 or not (diag_C or iso_C):
            return
        mask = ~np.eye(n, dtype=bool)
        for blocks in (self.diagonal, self._blocks(self._lower)):
            if np.any(blocks[:, mask]):
                raise ValueError("TabulatedC has off-diagonal components, so use diag_C=False and iso_C=False")
            if iso_C:
                components = np.diagonal(blocks, axis1=-2, axis2=-1)
                if np.any(components != components[:, :1]):
                    raise ValueError("TabulatedC has unequal component covariances, so use iso_C=False")

    @staticmethod
    def _content_digest(method, n, grid, diagonal, lower):
        from hashlib import sha256

        digest = sha256(b"sft-wick-tabulated-c-v1\0")
        digest.update(method.encode("ascii") + b"\0")
        digest.update(n.to_bytes(8, "little"))
        digest.update(len(grid).to_bytes(8, "little"))
        digest.update(grid)
        digest.update(diagonal)
        digest.update(lower)
        return digest.hexdigest()

    @property
    def digest(self) -> str:
        """SHA-256 identity of the nodes, covariance and interpolation."""
        return self._content_digest(self.method, self.n_components, self._grid, self._diagonal, self._lower)

    def __call__(self, x1, t1, x2, t2) -> np.ndarray:
        """Evaluate C on the broadcast time pairs at any positions."""
        t, s = np.broadcast_arrays(_real64(t1), _real64(t2))
        grid = self.t_grid
        if any(np.any((~np.isfinite(a)) | (a < grid[0]) | (a > grid[-1])) for a in (t, s)):
            raise ValueError("TabulatedC query times must be inside its finite grid")
        late, early = np.maximum(t, s).ravel(), np.minimum(t, s).ravel()
        i, j = (np.minimum(np.searchsorted(grid, a, side="right") - 1, len(grid) - 2)
                for a in (late, early))
        same = i == j
        right_t, right_s = grid[i + 1], grid[j + 1]
        width_late, width_early = right_t - grid[i], right_s - grid[j]
        # Form the small endpoint weights from the original times.
        u = ((late - grid[i]) / width_late)[:, None, None]
        v = ((early - grid[j]) / width_early)[:, None, None]
        left_u = ((right_t - late) / width_late)[:, None, None]
        left_v = ((right_s - early) / width_early)[:, None, None]
        gap = np.subtract(late, early, out=np.zeros_like(late), where=same)
        gap = (gap / width_late)[:, None, None]
        a, b, c = self._nodes(i, j), self._nodes(i + 1, j), self._nodes(i + 1, j + 1)
        d = self._nodes(i, np.where(same, j, j + 1))
        same = same[:, None, None]
        weights = (
            np.where(same, left_u, left_u * left_v),
            np.where(same, gap, u * left_v),
            np.where(same, v, u * v),
            np.where(same, 0, left_u * v),
        )
        values = _blend(weights, (a, b, c, d))
        same_cell = same[:, 0, 0]
        before_t, before_s = late < right_t, early < right_s
        after_t, after_s = late > grid[i], early > grid[j]
        positive = (
            before_t & (same_cell | before_s),
            np.where(same_cell, late > early, after_t & before_s),
            after_s & (same_cell | after_t),
            ~same_cell & before_t & after_s,
        )
        rare = np.logical_or.reduce([
            mask & (weight[:, 0, 0] < np.finfo(float).tiny)
            for mask, weight in zip(positive, weights)
        ])
        for row in np.flatnonzero(rare):
            computed = _exact_blend(
                grid, late[row], early[row], i[row], j[row], (a[row], b[row], c[row], d[row]),
            )
            values[row] = np.reshape(computed, values[row].shape)
        # Keep the supplied blocks at nodes even when arithmetic changes
        # the sign of zero. The last node lies at the right of its cell.
        ik, jk = i + (late == grid[i + 1]), j + (early == grid[j + 1])
        nodes = (late == grid[ik]) & (early == grid[jk])
        values[nodes] = self._nodes(ik[nodes], jk[nodes])
        swap = (t < s).ravel()
        values[swap] = values[swap].swapaxes(-1, -2)
        return values.reshape(t.shape + (self.n_components,) * 2)


_NATIVE_CALLABLE_PROTOCOL = capture_native_protocol(globals(), ("TabulatedC",))

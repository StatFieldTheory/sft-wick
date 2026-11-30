"""Single-site self-energy grids from amputated Wick terms, in the Dyson convention."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations_with_replacement, permutations
from numbers import Integral

import numpy as np

from .._core.indices import literal_component
from .._core.shifted_times import shifted_values

CONTRACT = "sft-wick/self-energy-grid/v1"


@dataclass(frozen=True)
class SelfEnergyGrid:
    """One order, target and channel. Regular kernels have the two time axes first.

    Matrix components follow the time axes. Local arrays multiply a time delta.
    Inactive entries are zero arrays of the same shape as their active counterparts.
    """

    grid: np.ndarray
    order: int
    target: str
    channel: str
    sigma_R: np.ndarray
    sigma_C: np.ndarray
    local_rate: np.ndarray
    local_noise: np.ndarray
    contract: str = CONTRACT


def _real(values, label):
    result = np.asarray(values)
    if np.iscomplexobj(result):
        if not np.all(np.isfinite(result)):
            raise ValueError(f"{label} contains a non-finite value")
        if np.any(np.abs(result.imag) > 1e-12 * np.abs(result.real)):
            raise ValueError(
                f"{label} has a non-real value; check the MSR coupling phase"
            )
        result = result.real
    result = np.asarray(result, dtype=float)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{label} contains a non-finite value")
    return result


def _grid(values):
    raw = np.asarray(values)
    result = _real(raw, "grid").copy()
    if result.ndim != 1 or not len(result) or np.any(result[1:] <= result[:-1]):
        raise ValueError("grid must be a nonempty strictly increasing time vector")
    if raw.dtype.kind in "iu" and any(
        int(t) != n for t, n in zip(result, raw.tolist())
    ):
        raise ValueError("integer grid times must be representable in floating-point")
    return result


class _TimeAxis:
    """Separate panel coordinates from the absolute times seen by callbacks."""

    def __init__(self, grid, history):
        self.absolute_grid = grid
        # An interval that spans zero is already in a clock that preserves
        # its time resolution near zero.
        self.origin = grid[-1] if grid[-1] < 0 else max(0.0, history)
        with np.errstate(over="ignore"):
            self.grid = grid - self.origin
            widths = np.diff(self.grid)
            self.history = history - self.origin
        if (
            not np.isfinite(self.history)
            or not np.all(np.isfinite(widths))
            or np.any(widths <= 0)
        ):
            raise ValueError("grid cannot resolve the panels in elapsed time")

    def absolute(self, elapsed):
        if not self.origin:
            return elapsed
        # Preserve the exact coordinates of a supplied pin or table knot
        # even if subtracting and restoring the origin changes its last bit.
        i = np.minimum(np.searchsorted(self.grid, elapsed), len(self.grid) - 1)
        return np.where(
            self.grid[i] == elapsed, self.absolute_grid[i], self.origin + elapsed
        )


def _require_distinct(earlier, later):
    if np.any(earlier >= later):
        raise ValueError(
            "self-energy quadrature nodes cannot be distinguished at "
            "floating-point clock precision; express the model in elapsed times"
        )


class _Table:
    """Bilinear interpolation away from the diagonal, triangular on its cells."""

    def __init__(self, grid, data, kind, dim):
        self.grid = grid
        self.data = _real(data, kind)
        expected = (len(grid), len(grid)) + (() if dim == 1 else (dim, dim))
        if self.data.shape != expected:
            raise ValueError(f"{kind} needs shape {expected}, got {self.data.shape}")
        self.kind = kind
        if kind == "response":
            if np.any(self.data[np.triu_indices(len(grid), 1)] != 0):
                raise ValueError("response must vanish above the diagonal")
            diagonal = self.data[np.arange(len(grid)), np.arange(len(grid))]
            if not np.allclose(
                diagonal, 1 if dim == 1 else np.eye(dim), atol=1e-12, rtol=0
            ):
                raise ValueError(
                    "response requires the identity on its causal-side diagonal"
                )
        else:
            transpose = self.data.T if dim == 1 else self.data.transpose(1, 0, 3, 2)
            if not np.allclose(self.data, transpose, rtol=1e-12, atol=1e-14):
                raise ValueError(
                    "covariance must be symmetric under time and component exchange"
                )

    def __call__(self, t, s):
        g, f = self.grid, self.data
        if len(g) == 1:
            return np.broadcast_to(f[0, 0], t.shape + f.shape[2:])
        swap = t < s
        a, b = np.maximum(t, s), np.minimum(t, s)
        i = np.clip(np.searchsorted(g, a, side="right") - 1, 0, len(g) - 2)
        j = np.clip(np.searchsorted(g, b, side="right") - 1, 0, len(g) - 2)
        u = (a - g[i]) / (g[i + 1] - g[i])
        v = (b - g[j]) / (g[j + 1] - g[j])
        same = i == j
        if f.ndim == 4:
            u, v, same = u[:, None, None], v[:, None, None], same[:, None, None]
        values = np.where(
            same,
            (1 - u) * f[i, j] + (u - v) * f[i + 1, j] + v * f[i + 1, j + 1],
            (1 - u) * ((1 - v) * f[i, j] + v * f[i, j + 1])
            + u * ((1 - v) * f[i + 1, j] + v * f[i + 1, j + 1]),
        )
        if self.kind == "covariance" and f.ndim == 4:
            values = np.where(swap[:, None, None], values.swapaxes(-1, -2), values)
        return values


class ScalarQuarticFourthOrder:
    """Fourth-order skeleton kernels for the scalar drift contribution -g*x**3.

    Pass a uniform time grid (starting at the beginning of the history), and
    call the plan with tabulated response and covariance on that grid and
    the real physical coupling g. The two results are signed v1 products for
    the response and noise channels, in that order, with zero local terms.

    Gauss quadrature resolves the time orderings and approximates knots of
    the propagator tables within each ordering. By default every output pair
    is pinned and integrated using the first time interval as the uniform
    step. With max_panels the output is interpolated
    from at most that many panels, retaining the full input tables. This
    interpolation is intended for an offline, full-grid solve.
    """

    def __init__(self, grid, *, n_gauss=10, max_panels=None):
        from ._scalar_quartic import _QuarticRule

        times = _grid(grid)
        if len(times) < 2:
            raise ValueError("the scalar quartic rule needs at least two times")
        with np.errstate(over="ignore"):
            elapsed = times - times[0]
            mean_step = elapsed[-1] / (len(times) - 1)
        if (
            not np.isfinite(mean_step)
            or mean_step <= 0
            or not np.allclose(np.diff(elapsed), mean_step, rtol=1e-10, atol=0)
        ):
            raise ValueError("the scalar quartic rule requires a uniform time grid")
        # The average checks uniformity, but the quadrature measure must use
        # a step that cannot change when a future time is appended.
        dt = elapsed[1]
        panels = len(times) - 1 if max_panels is None else max_panels
        for name, value in (("n_gauss", n_gauss), ("max_panels", panels)):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Integral)
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer")
        self._grid = times
        self._panel_axis = np.arange(len(times), dtype=float)
        self._rule = _QuarticRule(len(times), dt, n_gauss, min(panels, len(times) - 1))

    def __call__(self, response, covariance, *, coupling):
        """Return a (response, noise) pair of SelfEnergyGrid objects."""
        r = _Table(self._panel_axis, response, "response", 1)
        c = _Table(self._panel_axis, covariance, "covariance", 1)
        g = np.asarray(coupling)
        if g.ndim or g.dtype.kind not in "ifu" or not np.isfinite(g):
            raise ValueError("coupling must be a finite real scalar")
        n = len(self._grid)
        with np.errstate(invalid="ignore", over="ignore"):
            sigma_r, sigma_c = self._rule(r, c, _real(g, "coupling").item())
            sigma_r = _real(sigma_r, "quartic response kernel")
            sigma_c = _real(sigma_c, "quartic noise kernel")
        return (
            SelfEnergyGrid(
                self._grid.copy(),
                4,
                "skeleton",
                "R",
                sigma_r,
                np.zeros_like(sigma_r),
                np.zeros(n),
                np.zeros(n),
            ),
            SelfEnergyGrid(
                self._grid.copy(),
                4,
                "skeleton",
                "C",
                np.zeros_like(sigma_c),
                sigma_c,
                np.zeros(n),
                np.zeros(n),
            ),
        )


def _bare_functions(cache, dim):
    identity = np.eye(dim)

    def response(t, s):
        if cache.model.iso_R:
            val = cache.R_time_batch(t, s)
            val = np.where(t == s, 1.0, val)
            return val if dim == 1 else val[:, None, None] * identity
        val = cache.R_matrix_batch(t, s)
        val[t == s] = identity
        return val[:, 0, 0] if dim == 1 else val

    def covariance(t, s):
        val = cache.C_at_batch(t, s, x1=0.0, x2=0.0)
        if cache.model.diag_C:
            return val[:, 0] if dim == 1 else val[:, :, None] * identity
        return val[:, 0, 0] if dim == 1 else val

    return response, covariance


def _samples(fn, t, s, dim):
    # Callables may use inputs as scratch and reuse a result buffer. A line
    # value must survive subsequent calls at other endpoints.
    val = np.array(_real(fn(t.copy(), s.copy()), "propagator"), copy=True)
    shape = t.shape + (() if dim == 1 else (dim, dim))
    constant_shape = () if dim == 1 else (dim, dim)
    if val.shape not in (shape, constant_shape):
        raise ValueError(
            f"propagator callback returned shape {val.shape}; expected {shape} "
            f"or a constant with shape {constant_shape}"
        )
    return np.broadcast_to(val, shape)


def _validate_reduction(value, diagonal, isotropic, kind):
    if not (diagonal or isotropic):
        return
    # Compare within each time pair in units of its largest matrix entry.
    # An absolute tolerance would change the accepted routing with field units.
    scale = np.max(np.abs(value), axis=(-2, -1), keepdims=True)
    normalized = value / np.where(scale > 0, scale, 1)
    diag = normalized.diagonal(axis1=-2, axis2=-1)
    expected = (diag[..., :1] if isotropic else diag)[..., :, None] * np.eye(
        value.shape[-1]
    )
    if np.any(np.abs(normalized - expected) > 1e-12):
        flag = "iso" if isotropic else "diag"
        raise ValueError(
            f"{kind} conflicts with {flag}_{kind}=True in the expansion; "
            "expand with unrestricted component indices for dense dressed propagators"
        )


def _checked_line(fn, dim, diagonal, isotropic, kind, callback_clock):
    if isinstance(fn, _Table):
        if dim > 1:
            _validate_reduction(fn.data, diagonal, isotropic, kind)
        return fn

    def sample(t, s):
        if callback_clock is not None:
            physical_t, physical_s = callback_clock(t), callback_clock(s)
            ordered = t != s
            take_t = t < s
            _require_distinct(
                np.where(take_t, physical_t, physical_s)[ordered],
                np.where(take_t, physical_s, physical_t)[ordered],
            )
            t, s = physical_t, physical_s
        value = _samples(fn, t, s, dim)
        if dim > 1:
            _validate_reduction(value, diagonal, isotropic, kind)
        if kind == "C":
            reversed_value = _samples(fn, s, t, dim)
            if dim > 1:
                reversed_value = reversed_value.swapaxes(-1, -2)
            if not np.allclose(value, reversed_value, rtol=1e-12, atol=1e-14):
                raise ValueError(
                    "covariance callback must be symmetric under time and component exchange"
                )
        elif np.any(t == s):
            expected = 1.0 if dim == 1 else np.eye(dim)
            if not np.allclose(value[t == s], expected, rtol=0, atol=1e-12):
                raise ValueError(
                    "response callback must return the causal-side identity on the diagonal"
                )
        return value

    return sample


def _line_factor(value, line, axes, pins, dim):
    if dim == 1:
        return value.reshape(-1), [0]
    left, right = line.index_left, line.index_right
    if left is None and right is None:
        _validate_reduction(value, False, True, line.kind)
        return value[:, 0, 0], [0]
    if left is None or right is None:
        raise ValueError("matrix propagator requires component indices at both ends")
    labels = [0]
    selectors = [slice(None)]
    for idx in (left, right):
        if idx in axes:
            selectors.append(slice(None))
            labels.append(axes[idx])
        else:
            fixed = pins.get(idx)
            if fixed is None:
                fixed = literal_component(idx)
            if fixed is None:
                raise ValueError(f"unknown kernel component index {idx!r}")
            selectors.append(fixed)
    return value[tuple(selectors)], labels


class _Term:
    def __init__(self, amp, couplings, dim):
        self.amp = amp
        spatial = amp.source.analyze_spatial()
        left, right = amp.ends
        if left.anchor == right.anchor and left.lag != right.lag:
            raise ValueError(
                "a shifted delta cannot be stored as a regular kernel or local delta"
            )
        self.lags = spatial.time_lags
        self.roots = {label: root for label, root, _ in self.lags}
        if self.lags and amp.integration_times:
            raise ValueError(
                "fixed-delay terms with independent internal integration clocks "
                "require shifted quadrature panels"
            )
        self.aliases = dict(spatial.equal_time_aliases)
        self.absorbed = set(spatial.r_absorbed_pairs)
        core = replace(
            amp.source,
            propagators=amp.propagators,
            summation_indices=amp.summation_indices,
        )
        self.lines = [
            p
            for p in amp.propagators
            if (p.kind != "R" or (p.spatial_left, p.spatial_right) not in self.absorbed)
        ]
        self.clocks = [
            (
                self.aliases.get(p.spatial_left, p.spatial_left),
                self.aliases.get(p.spatial_right, p.spatial_right),
            )
            for p in self.lines
        ]
        bounded = {e.anchor for e in amp.ends}
        while True:
            reached = bounded | {
                y
                for p, (x, y) in zip(self.lines, self.clocks)
                if p.kind == "R" and x in bounded
            }
            if reached == bounded:
                break
            bounded = reached
        self.causally_bounded = all(t in bounded for t in amp.integration_times)
        self.axes = {idx: k for k, (idx, _) in enumerate(core.propagator_indices, 1)}
        self.components = []
        a, b = (end.index for end in amp.ends)
        self.dim = dim
        for i, j in np.ndindex(dim, dim):
            if a is not None and a == b and i != j:
                continue
            pins = {idx: val for idx, val in [(a, i), (b, j)] if idx is not None}
            bound = core.build_integrand(couplings, pins)
            self.components.append((i, j, pins, bound))
        self.dynamic = any(
            bound.dynamic_coupling is not None for _, _, _, bound in self.components
        )

    def pinned_blocks(
        self, t, s, history, final, response, covariance, *, callback_clock=None
    ):
        """Invert pin offsets and test every vertex clock against the finite history."""
        a, b = self.amp.ends
        if not self.lags:
            return self.blocks(
                {a.anchor: t, b.anchor: s},
                response,
                covariance,
                callback_clock=callback_clock,
            )
        times = {a.anchor: t + a.lag, b.anchor: s + b.lag}
        times.update(shifted_values(times.__getitem__, self.lags))
        # Keep the user-specified physical pin after reconstructing its root.
        times[self.aliases.get(a.point, a.point)] = t
        times[self.aliases.get(b.point, b.point)] = s
        active = np.logical_and.reduce(
            [(clock >= history) & (clock <= final) for clock in times.values()]
        )
        if not np.any(active):
            return active, None
        times = {k: v[active] for k, v in times.items()}
        keep, value = self.blocks(
            times, response, covariance, first_side=t[active] >= s[active]
        )
        active[active] = keep
        return active, value

    def blocks(
        self, times, response, covariance, *, first_side=True, callback_clock=None
    ):
        amp, dim = self.amp, self.dim
        na = len(next(iter(times.values())))
        keep = np.ones(na, dtype=bool)
        a, b = (e.anchor for e in amp.ends)
        for line, (x, y) in zip(self.lines, self.clocks):
            if line.kind == "R":
                causal = times[x] > times[y]
                roots = self.roots.get(x, x), self.roots.get(y, y)
                if a != b:
                    # Take a trace from the later external direction. On the
                    # diagonal the first end fixes the side for the ordered term.
                    if roots == (a, b):
                        causal |= (times[x] == times[y]) & first_side
                    elif roots == (b, a):
                        causal |= (times[x] == times[y]) & np.logical_not(first_side)
                keep &= causal
        if not np.any(keep):
            return keep, None
        times = {k: v[keep] for k, v in times.items()}
        for leg, anchor in self.aliases.items():
            times[leg] = times[anchor]
        coupling_times = times
        if self.dynamic and callback_clock is not None:
            coupling_times = {label: callback_clock(t) for label, t in times.items()}
        ns = np.count_nonzero(keep)
        values = {}
        for line, clocks in zip(self.lines, self.clocks):
            key = line.kind, clocks
            if key not in values:
                fn = response if line.kind == "R" else covariance
                values[key] = _samples(fn, *(times[x] for x in clocks), dim)
        out = np.zeros((ns, dim, dim))
        for i, j, pins, bound in self.components:
            dynamic = bound.dynamic_coupling
            if dynamic is None:
                tensor = bound.coupling_array
                labels = list(self.axes.values())
            else:
                tensor = dynamic.evaluate_at_batch(
                    coupling_times, dict.fromkeys(times, 0.0), ns
                )
                labels = [0, *self.axes.values()]
            operands = [tensor, labels, np.ones(ns), [0]]
            for line, clocks in zip(self.lines, self.clocks):
                operands.extend(
                    _line_factor(values[line.kind, clocks], line, self.axes, pins, dim)
                )
            out[:, i, j] = _real(
                amp.dyson_factor * np.einsum(*operands, [0], optimize=True),
                "self-energy",
            )
        return keep, out


def _integrate(
    term,
    grid,
    history,
    response,
    covariance,
    nodes,
    weights,
    split_grid,
    callback_clock=None,
):
    """Ordered simplices split at both pinned times and tabulated-line knots."""
    amp, dim = term.amp, term.dim
    size = len(grid)
    ix, jx = (
        np.diag_indices(size) if amp.local else np.indices((size, size)).reshape(2, -1)
    )
    result = _integrate_pairs(
        term, grid[ix], grid[jx], history, grid[-1], response, covariance, nodes,
        weights, knots=grid if split_grid else None, callback_clock=callback_clock,
    )
    shape = (size,) if amp.local else (size, size)
    return result.reshape(shape + (() if dim == 1 else (dim, dim)))


def _integrate_pairs(
    term, later, earlier, history, final, response, covariance, nodes, weights,
    *, knots=None, callback_clock=None,
):
    """Evaluate aligned pairs, retaining the causal quadrature panels."""
    amp, dim = term.amp, term.dim
    result = np.zeros((len(later), dim, dim))
    a, b = (e.anchor for e in amp.ends)
    variables = amp.integration_times
    nd = len(variables)
    if not nd:
        for start in range(0, len(later), 2048):
            section = slice(start, start + 2048)
            keep, val = term.pinned_blocks(
                later[section],
                earlier[section],
                history,
                final,
                response,
                covariance,
                callback_clock=callback_clock,
            )
            if val is not None:
                result[section][keep] = val
    else:
        # Each quadrature panel orders the internal clocks. This resolves
        # every R step and every C diagonal cusp even when R imposes no order.
        nq = len(nodes)
        preceding_nodes = np.r_[0.0, nodes[:-1]]
        ncomb = nq**nd
        batch = max(1, 4096 // min(ncomb, 4096))
        for start in range(0, len(later), batch):
            loc = np.arange(start, min(start + batch, len(later)))
            t, s = later[loc], earlier[loc]
            horizon = (
                np.maximum(t, s)
                if term.causally_bounded
                else np.full(len(loc), final)
            )
            if knots is not None:
                breaks = [np.full(len(loc), x) for x in knots]
            else:
                breaks = [
                    np.full(len(loc), history),
                    np.minimum(t, s),
                    np.maximum(t, s),
                ]
                if not term.causally_bounded:
                    breaks.append(horizon)
            for regions in combinations_with_replacement(range(len(breaks) - 1), nd):
                # Remove panels outside the observation history, or of zero width.
                active = np.ones(len(loc), dtype=bool)
                for k in set(regions):
                    active &= (breaks[k + 1] > breaks[k]) & (breaks[k + 1] <= horizon)
                sub = loc[active]
                if not len(sub):
                    continue
                for qstart in range(0, ncomb, 4096):
                    # Mixed radix in Python avoids an overflow in n_gauss**dim
                    # when the grid is approached in bounded chunks.
                    flat = np.arange(qstart, min(qstart + 4096, ncomb))
                    qidx = [(flat // nq**k) % nq for k in range(nd)]
                    coords, w = [], 1.0
                    for d, (k, inds) in enumerate(zip(regions, qidx)):
                        lower = (
                            coords[-1]
                            if d and k == regions[d - 1]
                            else breaks[k][active, None]
                        )
                        upper = breaks[k + 1][active, None]
                        width = upper - lower
                        coord = lower + width * nodes[inds]
                        previous = lower + width * preceding_nodes[inds]
                        _require_distinct(previous, coord)
                        _require_distinct(coord, upper)
                        if callback_clock is not None:
                            # Check adjacent samples as well as interval
                            # endpoints before passing rounded absolute times.
                            absolute_sample = callback_clock(coord)
                            _require_distinct(callback_clock(previous), absolute_sample)
                            _require_distinct(absolute_sample, callback_clock(upper))
                        coords.append(coord)
                        w = w * width * weights[inds]
                    shape = (len(sub), len(flat))
                    clocks = {
                        a: np.broadcast_to(t[active, None], shape).ravel(),
                        b: np.broadcast_to(s[active, None], shape).ravel(),
                    }
                    for ordering in permutations(variables):
                        clocks.update((v, x.ravel()) for v, x in zip(ordering, coords))
                        keep, val = term.blocks(
                            clocks, response, covariance, callback_clock=callback_clock
                        )
                        if val is not None:
                            tile = np.zeros((len(keep), dim, dim))
                            tile[keep] = val * w.ravel()[keep, None, None]
                            result[sub] += tile.reshape(*shape, dim, dim).sum(axis=1)
    return result


def evaluate_self_energy(
    terms,
    grid,
    *,
    order,
    target,
    channel,
    n_components,
    coupling_values,
    response,
    covariance,
    n_gauss=8,
    t_min=None,
    backend="ordered",
    line_diagonals=None,
):
    """Tabulate one order of already classified and amputated terms at a single site.

    Response/covariance are arrays on the supplied grid or callables of two
    arrays of times. The final axes carry the matrix indices in time order.
    Ordered integration uses elapsed coordinates internally. Callables
    receive absolute times and require distinguishable quadrature nodes.
    Low-level coupling values are coefficients in the MSR action.
    """
    g = _grid(grid)
    if target not in ("self_energy", "skeleton") or channel not in ("R", "C"):
        raise ValueError("expected a self_energy/skeleton target and an R/C channel")
    for name, val, floor in [
        ("order", order, 0),
        ("n_gauss", n_gauss, 1),
        ("n_components", n_components, 1),
    ]:
        if (
            isinstance(val, (bool, np.bool_))
            or not isinstance(val, Integral)
            or val < floor
        ):
            raise ValueError(f"{name} must be an integer >= {floor}")
    if backend not in ("ordered", "scalar_grid", "scalar_trapezoid"):
        raise ValueError("backend must be ordered, scalar_grid, or scalar_trapezoid")
    history = float(g[0] if t_min is None else t_min)
    if not np.isfinite(history) or g[0] < history:
        raise ValueError("grid must lie at or after the finite initial time t_min")
    if isinstance(t_min, Integral) and int(history) != int(t_min):
        raise ValueError("integer t_min must be representable in floating-point")
    axis = _TimeAxis(g, history)
    raw = (response, covariance)
    tables = [not callable(fn) for fn in raw]
    callback_kinds = {kind for kind, table in zip(("R", "C"), tables) if not table}
    if any(tables) and history != g[0]:
        raise ValueError("array propagators must cover the history starting at t_min")
    if line_diagonals is None:
        if n_components > 1:
            raise ValueError(
                "matrix terms require line_diagonals=(diag_R, diag_C, iso_R, iso_C) "
                "matching the original component routing"
            )
        line_diagonals = (False,) * 4
    if (
        not isinstance(line_diagonals, (list, tuple))
        or len(line_diagonals) != 4
        or not all(isinstance(v, (bool, np.bool_)) for v in line_diagonals)
    ):
        raise ValueError("line_diagonals must contain four boolean reduction flags")
    dr, dc, ir, ic = line_diagonals

    def prepare_lines(knots, callback_clock):
        funcs = []
        for fn, table, label, kind, diag, iso in zip(
            raw, tables, ("response", "covariance"), ("R", "C"), (dr, dc), (ir, ic)
        ):
            line = _Table(knots, fn, label, n_components) if table else fn
            line = _checked_line(line, n_components, diag, iso, kind, callback_clock)
            if not table:
                line(knots, knots)
            funcs.append(line)
        return funcs

    callback_clock = axis.absolute if axis.origin else None
    funcs = prepare_lines(axis.grid, callback_clock)
    terms = tuple(terms)
    for term in terms:
        if term.channel != channel or (
            term.source.vertex_types and len(term.source.vertex_types) != order
        ):
            raise ValueError(
                "amputated term has the wrong channel or perturbative order"
            )
    sizes = () if n_components == 1 else (n_components, n_components)
    regular = np.zeros((len(g), len(g)) + sizes)
    local = np.zeros((len(g),) + sizes)
    fast = None
    legacy = backend == "scalar_trapezoid"
    if legacy and order not in (1, 2):
        raise ValueError("scalar_trapezoid supports only orders 1 and 2")
    if (
        backend in ("scalar_grid", "scalar_trapezoid")
        and all(tables)
        and n_components == 1
        and not any(callable(v) for v in coupling_values.values())
    ):
        from ._scalar_kernel_grid import scalar_kernel_grid

        coeff = [
            _real(
                t.dyson_factor * t.source.evaluate_coupling(coupling_values), "coupling"
            ).item()
            for t in terms
        ]
        fast = scalar_kernel_grid(
            terms,
            axis.grid,
            funcs[0].data,
            funcs[1].data,
            coeff,
            n_gauss=n_gauss,
            trapezoid=legacy,
        )
    if legacy and fast is None:
        raise ValueError(
            "scalar_trapezoid requires scalar grid arrays, static couplings and "
            "a supported local or two-vertex graph"
        )
    if fast is not None:
        regular, local = fast
    else:
        nodes, weights = np.polynomial.legendre.leggauss(n_gauss)
        nodes, weights = (nodes + 1) / 2, weights / 2
        lagged_funcs = None
        for amp in terms:
            term = _Term(amp, coupling_values, n_components)
            if term.lags:
                # All clocks are pinned in this branch. Retain the absolute
                # lag arithmetic at the finite-history boundary.
                if lagged_funcs is None:
                    lagged_funcs = prepare_lines(g, None) if axis.origin else funcs
                value = _integrate(
                    term, g, history, *lagged_funcs, nodes, weights, any(tables)
                )
            else:
                uses_callbacks = term.dynamic or any(
                    line.kind in callback_kinds for line in term.lines
                )
                value = _integrate(
                    term,
                    axis.grid,
                    axis.history,
                    *funcs,
                    nodes,
                    weights,
                    any(tables),
                    callback_clock=callback_clock if uses_callbacks else None,
                )
            if amp.local:
                local += value
            else:
                regular += value
    regular = _real(regular, "regular self-energy")
    local = _real(local, "local self-energy coefficient")
    upper = np.triu_indices(len(g), 1)
    if channel == "R":
        if np.any(np.abs(regular[upper]) > 1e-12 * np.max(np.abs(regular))):
            raise ValueError("response self-energy has advanced support on this grid")
        regular[upper] = 0.0
    else:
        transpose = regular.T if n_components == 1 else regular.transpose(1, 0, 3, 2)
        if n_components > 1:
            diag = np.diag_indices(len(g))
            regular[diag] = 0.5 * (regular[diag] + transpose[diag])
        if not np.allclose(regular, transpose, atol=1e-12, rtol=1e-10):
            raise ValueError(
                "noise self-energy is asymmetric under time/component exchange"
            )
        regular[upper] = transpose[upper]
        if n_components > 1 and not np.allclose(
            local, local.swapaxes(-1, -2), atol=1e-12, rtol=1e-10
        ):
            raise ValueError("local noise coefficient has asymmetric components")
    zero_reg, zero_loc = np.zeros_like(regular), np.zeros_like(local)
    return SelfEnergyGrid(
        g,
        order,
        target,
        channel,
        regular if channel == "R" else zero_reg,
        regular if channel == "C" else zero_reg,
        local if channel == "R" else zero_loc,
        local if channel == "C" else zero_loc,
    )


def expansion_grid(
    expansion, grid, *, order, response, covariance, n_gauss, propagators, backend
):
    """Supply the workflow's free propagators and physical-to-MSR coupling conversion."""
    g = _grid(grid)
    if order is None:
        if len(expansion.orders) != 1:
            raise ValueError("specify one order for a multi-order expansion")
        (order,) = expansion.orders
    if order not in expansion.orders:
        raise ValueError(f"order {order} was not expanded")
    terms = expansion.amputated_terms(order)
    system = expansion.system
    channel = (
        "R"
        if any(
            name == system.field.response_name
            for name, _, _ in expansion.observable_repr
        )
        else "C"
    )
    if (response is None) != (covariance is None):
        raise ValueError("supply both dressed response and covariance")
    if response is None:
        if propagators is None:
            propagators = system.propagators(
                t_max=g[-1] if g[-1] > system.t_min else system.t_min + 1.0,
                diag_C=bool(expansion.diag_C),
                progress=False,
            )
        cache = propagators.cache
        if cache.model.n_components != system.n_components:
            raise ValueError("propagator dimension must match the expansion")
        if float(cache.model.t_min) != float(system.t_min):
            raise ValueError("propagator cache t_min must equal the expansion's t_min")
        from ..workflow.expansion import (
            _guard_diagonal_c,
            _guard_rate_times,
            _guard_table_times,
        )

        times = [("history", float(system.t_min)), ("grid end", g[-1])]
        _guard_table_times(cache, times, "Expansion.self_energy")
        _guard_rate_times(cache, times, "Expansion.self_energy")
        _guard_diagonal_c(expansion, propagators, {}, g[-1], "Expansion.self_energy")
        response, covariance = _bare_functions(cache, system.n_components)
    elif propagators is not None:
        raise ValueError(
            "choose the propagator cache or the dressed response/covariance pair"
        )
    return evaluate_self_energy(
        terms,
        g,
        order=order,
        target=expansion.target,
        channel=channel,
        n_components=system.n_components,
        coupling_values=system.build_coupling_values(),
        response=response,
        covariance=covariance,
        n_gauss=n_gauss,
        t_min=system.t_min,
        backend=backend,
        line_diagonals=expansion._line_diagonals,
    )

"""Conditional treewidth quadrature for local Wick diagrams.

An elimination integrates the product of its incident factors jointly, with
integration limits split at retained times and fixed panel cuts. A separator
message is interpolated independently on each ordered time sector.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement, permutations
from math import comb, factorial
from typing import Any, Callable

import numpy as np
from numpy.polynomial.legendre import leggauss

from sft_wick._core.indices import literal_component
from sft_wick._core.reality import _finite_or_raise, _isotropic_C, _real_or_raise
from sft_wick._core.spatial import _alias_representatives
from sft_wick._eval_guards import _read_only_view

DEFAULT_CONTRACTION_MAX_BYTES = 256 * 1024 * 1024
_PANEL_CLOCK_RTOL = 2.0**-20


@dataclass(frozen=True)
class TreewidthPlan:
    """Elimination plan for a diagram's internal time variables."""

    order: tuple[str, ...]
    cliques: tuple[tuple[str, ...], ...]
    treewidth: int
    n_internal: int
    factor_evals: int


def _min_fill_order(
    nodes: list[str],
    edges: set[tuple[str, str]],
) -> tuple[list[str], list[tuple[str, ...]], int]:
    """Compute a min-fill elimination order and induced treewidth."""
    adj: dict[str, set[str]] = {u: set() for u in nodes}
    for u, v in edges:
        if u != v:
            adj[u].add(v)
            adj[v].add(u)

    remaining = set(nodes)
    order: list[str] = []
    cliques: list[tuple[str, ...]] = []
    width = 0

    while remaining:
        best_u = None
        best_fill = None
        for u in sorted(remaining):
            nbrs = sorted(adj[u] & remaining)
            fill = 0
            for i in range(len(nbrs)):
                ni = nbrs[i]
                for j in range(i + 1, len(nbrs)):
                    if nbrs[j] not in adj[ni]:
                        fill += 1
            if best_fill is None or fill < best_fill:
                best_fill = fill
                best_u = u
                if fill == 0:
                    break
        assert best_u is not None
        nbrs = sorted(adj[best_u] & remaining)
        width = max(width, len(nbrs))
        order.append(best_u)
        cliques.append(tuple(nbrs))
        # Make neighbors a clique
        for i in range(len(nbrs)):
            ni = nbrs[i]
            for j in range(i + 1, len(nbrs)):
                nj = nbrs[j]
                adj[ni].add(nj)
                adj[nj].add(ni)
        remaining.remove(best_u)

    return order, cliques, width


def _check_admissible(integrand: Any) -> None:
    """Admit local static diagrams without dynamic couplings or lags."""
    spatial = integrand.spatial
    if integrand.dynamic_coupling is not None:
        raise ValueError("treewidth integration requires static couplings (dynamic_coupling is None).")
    if spatial.equal_time_aliases:
        raise ValueError("treewidth integration requires local vertices without time aliases.")
    if spatial.time_lags:
        raise ValueError("treewidth integration does not yet support time_lags.")
    if spatial.direction_integration_vars:
        raise ValueError("treewidth integration does not yet support direction_integration_vars.")
    if spatial.r_absorbed_pairs:
        raise ValueError("treewidth integration does not yet support r_absorbed_pairs.")


def plan_treewidth(integrand: Any, n_grid: int = 1) -> TreewidthPlan:
    """Build a min-fill elimination plan for ``integrand``."""
    _check_admissible(integrand)
    spatial = integrand.spatial
    alias = _alias_representatives(spatial.equal_time_aliases)
    v_int = list(spatial.time_integration_vars)
    int_set = set(v_int)

    edges: set[tuple[str, str]] = set()
    for r_prop in integrand._kept_r_propagator_objects():
        u = alias.get(r_prop.spatial_left, r_prop.spatial_left)
        v = alias.get(r_prop.spatial_right, r_prop.spatial_right)
        if u in int_set and v in int_set and u != v:
            edges.add((min(u, v), max(u, v)))
    for sp_l, sp_r, _, _ in spatial.c_propagators:
        u = alias.get(sp_l, sp_l)
        v = alias.get(sp_r, sp_r)
        if u in int_set and v in int_set and u != v:
            edges.add((min(u, v), max(u, v)))

    order, cliques, width = _min_fill_order(v_int, edges)
    # Factor evaluations: sum of G^(|clique|+1) across elimination steps
    g = max(1, int(n_grid))
    factor_evals = sum(g ** (len(c) + 1) for c in cliques)
    return TreewidthPlan(
        order=tuple(order),
        cliques=tuple(cliques),
        treewidth=width,
        n_internal=len(v_int),
        factor_evals=factor_evals,
    )


def _barycentric_weights(nodes: np.ndarray) -> np.ndarray:
    """Barycentric weights for Lagrange interpolation on ``nodes``."""
    q = len(nodes)
    w: np.ndarray = np.ones(q, dtype=float)
    for k in range(q):
        for j in range(q):
            if k != j:
                w[k] /= (nodes[k] - nodes[j])
    return w


def _lagrange_eval(nodes: np.ndarray, bary: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate Lagrange basis polynomials at ``x`` -> shape ``(len(x), len(nodes))``."""
    diff = x[:, None] - nodes[None, :]
    exact = diff == 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = bary[None, :] / diff
        denom = np.sum(inv, axis=1, keepdims=True)
        L = inv / denom
    # Fix exact node hits
    row_has_exact = np.any(exact, axis=1)
    if np.any(row_has_exact):
        L[row_has_exact] = exact[row_has_exact].astype(float)
    return L


def _resolve_index_spec(
    idx_name: str | None,
    fixed_indices: dict[str, int],
    idx_to_axis: dict[str, int],
) -> tuple[str, int]:
    """Return ``('fixed', int)`` or ``('sum', axis_id)`` or ``('trace', None)``."""
    if idx_name is None:
        return ("trace", -1)
    if idx_name in fixed_indices:
        return ("fixed", int(fixed_indices[idx_name]))
    lit = literal_component(idx_name)
    if lit is not None:
        return ("fixed", int(lit))
    if idx_name in idx_to_axis:
        return ("sum", idx_to_axis[idx_name])
    raise KeyError(f"Unresolved component index {idx_name!r}")


def _real_factor(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if np.iscomplexobj(array):
        raise ValueError("treewidth propagators must return real values")
    return np.array(array, dtype=float, copy=True)


def _eval_r_pair(
    cache: Any,
    t1: np.ndarray,
    t2: np.ndarray,
    il_spec: tuple[str, int],
    ir_spec: tuple[str, int],
    N: int,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Evaluate one R propagator on arrays ``(t1, t2)`` -> ``(array, sum_axes)``."""
    iso_R = bool(cache.model.iso_R)
    if iso_R:
        r_vals = _real_factor(cache.R_time_batch(t1, t2))
        if il_spec[0] == "trace" and ir_spec[0] == "trace":
            return r_vals, ()
        if il_spec[0] == "fixed" and ir_spec[0] == "fixed":
            return (r_vals if il_spec[1] == ir_spec[1] else np.zeros_like(r_vals)), ()
        if il_spec[0] == "fixed" and ir_spec[0] == "sum":
            out = np.zeros(r_vals.shape + (N,), dtype=float)
            out[..., il_spec[1]] = r_vals
            return out, (ir_spec[1],)
        if il_spec[0] == "sum" and ir_spec[0] == "fixed":
            out = np.zeros(r_vals.shape + (N,), dtype=float)
            out[..., ir_spec[1]] = r_vals
            return out, (il_spec[1],)
        # Both sum: delta_{a, b}
        if il_spec[1] == ir_spec[1]:
            out = np.broadcast_to(r_vals[..., None], r_vals.shape + (N,)).copy()
            return out, (il_spec[1],)
        eye = np.eye(N, dtype=float)
        return r_vals[..., None, None] * eye, (il_spec[1], ir_spec[1])

    # Matrix R
    rmats = _real_factor(cache.R_matrix_batch(t1, t2))  # (..., N, N)
    return _project_matrix_factor(rmats, il_spec, ir_spec, N)


def _eval_c_pair(
    cache: Any,
    x1: Any,
    t1: np.ndarray,
    x2: Any,
    t2: np.ndarray,
    il_spec: tuple[str, int],
    ir_spec: tuple[str, int],
    N: int,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Evaluate one C propagator on arrays ``(t1, t2)`` -> ``(array, sum_axes)``."""
    shape = t1.shape
    t1_flat = t1.ravel()
    t2_flat = t2.ravel()
    x1_arr = np.broadcast_to(np.asarray(x1, dtype=float), (len(t1_flat),) + np.shape(x1)).copy()
    x2_arr = np.broadcast_to(np.asarray(x2, dtype=float), (len(t2_flat),) + np.shape(x2)).copy()
    raw = _real_factor(cache.C_at_batch(t1_flat, t2_flat, x1=x1_arr, x2=x2_arr))
    if cache.model.diag_C:
        # raw has shape (M, N)
        raw = raw.reshape(shape + (N,))
        if il_spec[0] == "trace" and ir_spec[0] == "trace":
            return _isotropic_C(raw, batched=True), ()
        if il_spec[0] == "fixed" and ir_spec[0] == "fixed":
            return (raw[..., il_spec[1]] if il_spec[1] == ir_spec[1] else np.zeros(shape, dtype=float)), ()
        if il_spec[0] == "fixed" and ir_spec[0] == "sum":
            out = np.zeros(shape + (N,), dtype=float)
            out[..., il_spec[1]] = raw[..., il_spec[1]]
            return out, (ir_spec[1],)
        if il_spec[0] == "sum" and ir_spec[0] == "fixed":
            out = np.zeros(shape + (N,), dtype=float)
            out[..., ir_spec[1]] = raw[..., ir_spec[1]]
            return out, (il_spec[1],)
        if il_spec[1] == ir_spec[1]:
            return raw, (il_spec[1],)
        out = np.zeros(shape + (N, N), dtype=float)
        idx = np.arange(N)
        out[..., idx, idx] = raw
        return out, (il_spec[1], ir_spec[1])

    cmats = raw.reshape(shape + (N, N))
    return _project_matrix_factor(cmats, il_spec, ir_spec, N)


def _project_matrix_factor(
    mats: np.ndarray,
    il_spec: tuple[str, int],
    ir_spec: tuple[str, int],
    N: int,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Project ``(..., N, N)`` matrix factor onto index specs."""
    if il_spec[0] == "trace" and ir_spec[0] == "trace":
        return _isotropic_C(mats, batched=True), ()
    if il_spec[0] == "fixed" and ir_spec[0] == "fixed":
        return mats[..., il_spec[1], ir_spec[1]], ()
    if il_spec[0] == "fixed" and ir_spec[0] == "sum":
        return mats[..., il_spec[1], :], (ir_spec[1],)
    if il_spec[0] == "sum" and ir_spec[0] == "fixed":
        return mats[..., :, ir_spec[1]], (il_spec[1],)
    if il_spec[1] == ir_spec[1]:
        return np.diagonal(mats, axis1=-2, axis2=-1), (il_spec[1],)
    return mats, (il_spec[1], ir_spec[1])


@dataclass
class _Mesh:
    edges: np.ndarray
    nodes: np.ndarray
    weights: np.ndarray
    bary: np.ndarray
    budget: int
    n_components: int
    factor_nodes: int = 0

    @property
    def order(self) -> int:
        return len(self.nodes)

    def size(self, dims: int) -> int:
        panels = len(self.edges) - 1
        return comb(panels + dims - 1, dims) * factorial(dims) * self.order**dims

    def sectors(self, dims: int):
        """Generate one tensor of unit variables per ordered sector."""
        if not dims:
            yield (), np.zeros((1, 0))
            return
        sector_shape = (self.order,) * dims
        unit = np.stack(np.meshgrid(*[self.nodes] * dims, indexing="ij"), axis=-1).reshape(-1, dims)
        for panels in combinations_with_replacement(range(len(self.edges) - 1), dims):
            for order in permutations(range(dims)):
                ts = np.empty_like(unit)
                previous_panel = -1
                for panel, column in zip(panels, order):
                    if panel != previous_panel:
                        lower = self.edges[panel]
                    upper = self.edges[panel + 1]
                    time = lower + (upper - lower) * unit[:, column]
                    _require_interior(time, lower, upper)
                    _require_distinct(time.reshape(sector_shape), axis=column)
                    ts[:, column] = time
                    lower = time
                    previous_panel = panel
                yield panels + order, ts

    def require(self, cells: int, axes: tuple[int, ...]) -> None:
        needed = 8 * cells * self.n_components**len(axes)
        if needed > self.budget:
            raise MemoryError(f"treewidth message needs {needed} bytes; limit is {self.budget}")


@dataclass
class _Factor:
    times: tuple[str, ...]
    components: tuple[int, ...]
    values: dict[tuple[int, ...], np.ndarray]

    def at(self, times: dict[str, np.ndarray], mesh: _Mesh, count: int) -> np.ndarray:
        if not self.times:
            return np.broadcast_to(self.values[()], (count, *self.values[()].shape[1:]))
        point = np.stack([times[t] for t in self.times], axis=-1)
        dims = len(self.times)
        order = np.argsort(point, axis=1, kind="stable")
        sorted_time = np.take_along_axis(point, order, axis=1)
        panels = np.asarray(np.searchsorted(mesh.edges[1:-1], sorted_time, side="right"))
        lower = np.asarray(mesh.edges[panels])
        upper = mesh.edges[panels + 1]
        # Invert the ordered coordinates: each value is between its predecessor
        # in the same panel (if present) and that panel's right endpoint.
        if dims > 1:
            lower[:, 1:] = np.where(panels[:, 1:] == panels[:, :-1], sorted_time[:, :-1], lower[:, 1:])
        width = upper - lower
        unit = np.divide(sorted_time - lower, width, out=np.zeros_like(width), where=width > 0)
        unit = np.take_along_axis(unit, np.argsort(order, axis=1), axis=1)
        keys = np.concatenate((panels, order), axis=1)
        # Group rows once, rather than scanning all queries for every sector.
        distinct, labels = np.unique(keys, axis=0, return_inverse=True)
        labels = labels.reshape(-1)
        grouped = np.argsort(labels, kind="stable")
        offsets = np.r_[0, np.cumsum(np.bincount(labels))]
        output = np.empty((count,) + (mesh.n_components,) * len(self.components))
        for tag, key in enumerate(distinct):
            rows = grouped[offsets[tag]:offsets[tag + 1]]
            values = self.values[tuple(key)]
            _interpolate_sector(values, unit, rows, mesh, output)
        return output


def _interpolate_sector(values, unit, rows, mesh, output):
    """Contract one axis at a time without materializing the tensor basis."""
    q = mesh.order
    dims = unit.shape[1]
    tail = values.shape[dims:]
    first_stride = values.size // q
    bytes_per_row = 8 * (2 * first_stride + q)
    if bytes_per_row > mesh.budget:
        raise MemoryError("treewidth interpolation exceeds contraction_max_bytes")
    batch = max(1, mesh.budget // bytes_per_row)
    matrix = values.reshape(q, first_stride)
    for start in range(0, len(rows), batch):
        take = rows[start:start + batch]
        basis = _lagrange_eval(mesh.nodes, mesh.bary, unit[take, 0])
        product = (basis @ matrix).reshape((len(take),) + (q,) * (dims - 1) + tail)
        for col in range(1, dims):
            basis = _lagrange_eval(mesh.nodes, mesh.bary, unit[take, col])
            product = np.einsum("pi,pi...->p...", basis, product)
        output[take] = product


def _components(factors: list[_Factor]) -> tuple[int, ...]:
    return tuple(sorted({axis for factor in factors for axis in factor.components}))


def _multiply(parts: list[tuple[np.ndarray, tuple[int, ...]]], axes: tuple[int, ...]) -> np.ndarray:
    if len(parts) == 1 and parts[0][1] == axes:
        return parts[0][0]
    args = [item for value, dims in parts for item in (value, [0, *(1 + k for k in dims)])]
    return np.einsum(*args, [0, *(1 + ax for ax in axes)], optimize=True)


def _message(
    mesh: _Mesh, times: tuple[str, ...], read: Callable,
) -> _Factor:
    axes = None
    data = {}
    mesh.require(mesh.size(len(times)), ())
    for key, grid in mesh.sectors(len(times)):
        sample, dims = read({time: grid[:, j] for j, time in enumerate(times)}, len(grid))
        if axes is None:
            axes = dims
            mesh.require(mesh.size(len(times)), axes)
        data[key] = sample.reshape((mesh.order,) * len(times) + sample.shape[1:]) if times else sample
    assert axes is not None
    return _Factor(times, axes, data)


def _require_interior(time, lower, upper, active=True) -> None:
    if np.any(active & ((time <= lower) | (time >= upper))):
        raise ValueError("treewidth time mesh is not resolved; use a nearby time origin or fewer nodes.")


def _require_distinct(nodes, *, axis=-1, active=True) -> None:
    if np.any(active & (np.diff(nodes, axis=axis) <= 0)):
        raise ValueError("treewidth time mesh is not resolved; use a nearby time origin or fewer nodes.")


def _eliminate(time: str, bucket: list[_Factor], mesh: _Mesh) -> _Factor:
    times = tuple(sorted({v for f in bucket for v in f.times if v != time}))
    axes = _components(bucket)
    mesh.require(mesh.size(len(times)), axes)
    nodes = mesh.order * (len(mesh.edges) - 1 + len(times))
    mesh.require(3 * nodes, axes)
    # Chunk before building joint samples, including each input factor and its product.
    rows_per_batch = max(1, mesh.budget // (8 * nodes * (3 + len(bucket)) * mesh.n_components**len(axes)))

    def integrate(at, count):
        result = np.empty((count,) + (mesh.n_components,) * len(axes))
        for start in range(0, count, rows_per_batch):
            stop = min(count, start + rows_per_batch)
            rows = stop - start
            values = [at[key][start:stop] for key in times]
            bounds = np.sort(np.column_stack((
                np.broadcast_to(mesh.edges, (rows, len(mesh.edges))), *values,
            )), axis=1)
            width = np.diff(bounds, axis=1)
            x = bounds[:, :-1, None] + width[..., None] * mesh.nodes
            weights = width[..., None] * mesh.weights
            # Degenerate conditional intervals have zero measure and are not read.
            valid = weights.ravel() > 0
            nodes_in_use = x.ravel()[valid]
            _require_interior(x, bounds[:, :-1, None], bounds[:, 1:, None], active=width[..., None] > 0)
            _require_distinct(x, active=width[..., None] > 0)
            all_times = {key: np.repeat(row, nodes)[valid] for key, row in zip(times, values)}
            all_times[time] = nodes_in_use
            n_points = int(np.count_nonzero(valid))
            parts = [(factor.at(all_times, mesh, n_points), factor.components) for factor in bucket]
            product = _multiply(parts, axes)
            flat_shape = (weights.size,) + product.shape[1:]
            values = np.zeros(flat_shape)
            values[valid] = product
            result[start:stop] = np.einsum("ij,ij...->i...", weights.reshape(rows, nodes),
                                           values.reshape(rows, nodes, *product.shape[1:]))
        return result, axes

    return _message(mesh, times, integrate)


def _initial_factors(integrand, cache, mesh, fixed, directions, aliases, internal):
    spatial = integrand.spatial
    names = [name for name, _ in integrand.diagram_term.propagator_indices]
    indices = {name: ax for ax, name in enumerate(names)}
    fixed_indices = integrand.fixed_indices
    groups: dict[tuple[str, ...], list[tuple]] = {}

    def group(left, right, i, j, is_r):
        if (i is None) != (j is None):
            raise ValueError("treewidth requires both or neither component labels on a propagator")
        u, v = (aliases.get(k, k) for k in (left, right))
        scope = tuple(sorted({u, v} & internal))
        a, b = (_resolve_index_spec(k, fixed_indices, indices) for k in (i, j))
        xs = None if is_r else (directions[spatial.direction_map[left]], directions[spatial.direction_map[right]])
        groups.setdefault(scope, []).append((u, v, a, b, xs))

    for prop in integrand._kept_r_propagator_objects():
        group(prop.spatial_left, prop.spatial_right, prop.index_left, prop.index_right, True)
    for a, b, i, j in spatial.c_propagators:
        group(a, b, i, j, False)

    factors = []
    for scope, terms in groups.items():
        axes = tuple(sorted({i for _, _, left, right, _ in terms for kind, i in (left, right)
                            if kind == "sum"}))
        mesh.require(mesh.size(len(scope)), axes)
        # Check the full matrix/diagonal rows before the cache builds or
        # copies them, even when the requested component is a scalar.
        count = mesh.order**len(scope)
        raw_dims = []
        for _, _, _, _, xs in terms:
            if xs is None:
                raw_dims.append(0 if cache.model.iso_R else 2)
            else:
                raw_dims.append(1 if cache.model.diag_C else 2)
        mesh.require(2 * count, tuple(range(max(raw_dims))))

        def read(at, count):
            parts = []
            for u, v, a, b, xs in terms:
                t1 = at[u] if u in at else np.full(count, fixed[u])
                t2 = at[v] if v in at else np.full(count, fixed[v])
                t1, t2 = _read_only_view(t1), _read_only_view(t2)
                if xs is None:
                    value = _eval_r_pair(cache, t1, t2, a, b, mesh.n_components)
                else:
                    value = _eval_c_pair(cache, xs[0], t1, xs[1], t2, a, b, mesh.n_components)
                parts.append(value)
                mesh.factor_nodes += count
            return _multiply(parts, axes), axes

        factors.append(_message(mesh, scope, read))

    # Time variables absent from factors still carry an integration measure.
    for v in sorted(internal - {time for f in factors for time in f.times}):
        factors.append(_message(mesh, (v,), lambda _, count: (np.ones(count), ())))
    return factors, len(names)


@dataclass(frozen=True)
class TreewidthResult:
    """Quadrature value and actual number of input propagator sample rows."""

    value: float
    factor_evaluations: int
    width: int


def integrate_treewidth(
    integrand: Any,
    lambda_f: float,
    cache: Any,
    *,
    n_panels: int = 1,
    q: int = 8,
    direction: Any = 0,
    positions: dict[str, Any] | None = None,
    external_times: dict[str, float] | None = None,
    contraction_max_bytes: int = DEFAULT_CONTRACTION_MAX_BYTES,
    return_stats: bool = False,
) -> float | TreewidthResult:
    """Integrate one local static diagram by conditional time elimination.

    The quadrature handles the retarded step and the covariance diagonal
    jointly in each bucket. Smooth interpolation between those cuts is
    approximate, so refine q or the panels for an error check. Closely
    spaced observation times may also need a nearby time origin for
    precision when the kernel changes sharply between them. The memory
    budget applies to each message or contraction block.
    """
    _check_admissible(integrand)
    if type(q) is not int or q < 2 or type(n_panels) is not int or n_panels < 1:
        raise ValueError("treewidth requires integer q >= 2 and n_panels >= 1")
    if not np.isfinite(lambda_f):
        raise ValueError("treewidth requires a finite time horizon")
    spatial = integrand.spatial
    if (spatial.c_propagators and getattr(cache, "c_value_fn", None) is None
            and getattr(cache, "_c_table_range", None) is None
            and getattr(cache, "_c_legacy_table_range", None) is None):
        raise ValueError("treewidth requires a tabulated or closed-form covariance")
    if type(contraction_max_bytes) is not int or contraction_max_bytes < 1:
        raise ValueError("contraction_max_bytes must be a positive integer")
    if 24 * q**2 + 8 * (n_panels + 1) > contraction_max_bytes:
        raise MemoryError("treewidth quadrature mesh exceeds contraction_max_bytes")
    lower = integrand._admit(cache, None, positions, direction)
    _, fixed, upper = integrand._split_externals((), lambda_f, external_times)

    def result(value, count=0, width=0):
        return TreewidthResult(value, count, width) if return_stats else value

    if not np.isfinite(upper) or not np.all(np.isfinite(list(fixed.values()))):
        raise ValueError("treewidth requires finite fixed and integration times")
    if not spatial.time_integration_vars:
        value = integrand._evaluate_zero_dimensional(
            lambda_f, cache, direction=direction, positions=positions, external_times=external_times,
        )
        # One row per requested input factor, as in the batched path. The
        # cache can satisfy a causal zero without evaluating its kernel.
        count = len(spatial.c_propagators) + len(integrand._kept_r_propagator_objects())
        return result(value, count)
    if upper <= lower:
        return result(0.0)
    span = upper - lower
    if not np.isfinite(span):
        raise ValueError("treewidth requires a finite integration span")

    aliases = _alias_representatives(spatial.equal_time_aliases)
    for prop in integrand._kept_r_propagator_objects():
        a, b = prop.spatial_left, prop.spatial_right
        if aliases.get(a, a) == aliases.get(b, b):
            return result(0.0)
    cuts = [v for v in fixed.values() if lower < v < upper]
    edges = np.union1d(np.linspace(lower, upper, n_panels + 1), cuts)
    # Bound the error in mapping physical samples back to a base panel's
    # unit coordinate. Narrower conditional slices still require distinct
    # interior nodes, since collapsing them would change the causal sector.
    panel_scale = np.maximum(np.abs(edges[1:]), np.abs(edges[:-1]))
    with np.errstate(over="ignore"):
        ulp = np.spacing(panel_scale)
    if (np.max(ulp) > np.sqrt(np.finfo(float).eps) * span
            or np.any(ulp > _PANEL_CLOCK_RTOL * np.diff(edges))):
        raise ValueError("treewidth time mesh is not resolved; use a nearby time origin.")
    nodes, weights = leggauss(q)
    nodes, weights = (nodes + 1) / 2, weights / 2
    mesh = _Mesh(edges, nodes, weights, _barycentric_weights(nodes),
                 contraction_max_bytes, int(cache.model.n_components))
    directions = integrand._resolve_group_x(spatial, positions, direction, where="integrate_treewidth")
    plan = plan_treewidth(integrand)
    factors, n_components_axes = _initial_factors(
        integrand, cache, mesh, fixed, directions, aliases, set(plan.order),
    )
    for time in plan.order:
        bucket = [factor for factor in factors if time in factor.times]
        factors = [factor for factor in factors if time not in factor.times]
        factors.append(_eliminate(time, bucket, mesh))

    args = [np.asarray(integrand.coupling_array), list(range(n_components_axes))]
    for factor in factors:
        args.extend([factor.values[()][0], list(factor.components)])
    value = np.einsum(*args, [], optimize=True).item()
    value = _real_or_raise(value, integrand._e_psi, where=" (treewidth quadrature)")
    return result(_finite_or_raise(float(value), " (treewidth quadrature)"), mesh.factor_nodes, plan.treewidth)

"""Adaptive panel-recursion builder for two-time C propagator tables.

Replaces cell-by-cell 2-D quadrature with a single vectorised Volterra
recursion across the time grid whenever the response ``R(t, s)`` satisfies
the semigroup property ``R(t, u) R(u, s) = R(t, s)``.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Callable

import numpy as np
from numpy.polynomial.legendre import leggauss as _leggauss

from sft_wick._core.response import _StaticIsoR, _StaticMatR
from sft_wick._eval_guards import _own_copy
from sft_wick.workflow._initial_state import _InitialCovariance, _InitialResponse
from sft_wick.workflow.specs import (
    DampedCosineTemporal,
    ExponentialTemporal,
    GaussianTemporal,
    Matern32Temporal,
    _ConstantImpulseIso,
    _ConstantImpulseMat,
    _SeparableRotationKappa2,
    _SeparableTranslationKappa2,
    _TimeDepIsoR,
    _TimeDepMatR,
    _separation,
)

_STATIC_RESPONSES = (_StaticIsoR, _StaticMatR)
_RESPONSE_TYPES = (*_STATIC_RESPONSES, _TimeDepIsoR, _TimeDepMatR)
_SEPARABLE_TYPES = (_SeparableTranslationKappa2, _SeparableRotationKappa2)
_TEMPORAL_TYPES = (ExponentialTemporal, GaussianTemporal, Matern32Temporal, DampedCosineTemporal)
_WORK_BYTES = 16 * 1024**2
_TABLE_WORK_BYTES = 256 * 1024**2
_SUBPANEL_RATE_LIMIT = 3.0
_CLOCK_ERROR = ("panel recursion cannot resolve quadrature nodes on the time mesh. "
                "Use elapsed times or a known closed form.")
# Two finite binary64 amplitudes and the Matérn slope cannot make
# an exp(-2304) tail visible. exp(-2304/4) is still normal.
_TAIL_LIMIT = 2304.


def validate_panel_model(model: Any, t_max: float) -> None:
    """Require composition and known time dependence by construction."""
    if type(model.R_time) not in _RESPONSE_TYPES:
        raise ValueError(
            "c_method='panel_recursion' requires a native DiagonalA response "
            "with known semigroup and time scales. Use c_method='auto' for explicit responses."
        )
    if type(model.kappa2) not in _SEPARABLE_TYPES or type(model.kappa2.temporal) not in _TEMPORAL_TYPES:
        raise ValueError(
            "c_method='panel_recursion' requires a separable kernel with a native temporal "
            "profile. Use c_method='auto' or a closed form for custom time kernels."
        )
    if model.sigma2 is not None and type(model.sigma2) not in (_ConstantImpulseIso, _ConstantImpulseMat):
        raise ValueError(
            "c_method='panel_recursion' requires constant white noise. "
            "Use c_method='auto' or a closed form for custom impulses."
        )

    if not np.isfinite(model.kappa2.temporal.lam):
        raise ValueError("panel recursion requires a finite temporal amplitude.")
    if not _nonamplifying(model.R_time, model.t_min, t_max):
        raise ValueError(
            "panel recursion requires finite nonnegative damping on the table horizon. "
            "Use c_method='auto' for amplifying responses."
        )


def _nonamplifying(response: Any, lo: float, hi: float) -> bool:
    kind = type(response)
    if kind is _StaticIsoR or kind is _StaticMatR:
        rates = np.asarray(response.gamma if kind is _StaticIsoR else response.gamma_arr)
        return bool(np.all(np.isfinite(rates) & (rates >= 0)))
    splines = (response.gamma_spline,) if kind is _TimeDepIsoR else response.splines
    for primitive in splines:
        rate = primitive.derivative()
        critical = rate.derivative().roots(extrapolate=False)
        nodes = np.concatenate(([lo, hi], rate.x, critical))
        values = rate(nodes[(nodes >= lo) & (nodes <= hi)])
        if not np.all(np.isfinite(values) & (values >= 0)):
            return False
    return True


def _response_scale(response: Any, lo: float, hi: float) -> float:
    """Bound each derivative of the cumulative rate on its spline pieces."""
    if type(response) is _StaticIsoR:
        return abs(response.gamma)
    if type(response) is _StaticMatR:
        return float(np.max(np.abs(response.gamma_arr)))
    splines = (response.gamma_spline,) if type(response) is _TimeDepIsoR else response.splines
    bound = 0.0
    for spline in splines:
        active = (spline.x[1:] > lo) & (spline.x[:-1] < hi)
        width = np.diff(spline.x)[active]
        for order in range(1, spline.c.shape[0]):
            coeff = np.abs(spline.derivative(order).c[:, active])
            powers = np.arange(len(coeff) - 1, -1, -1)[:, None]
            local = np.sum(coeff * width**powers, axis=0)
            bound = max(bound, float(np.max(local)) ** (1 / order))
    return bound


def _subpanel_floor(model: Any, ts: np.ndarray, max_sub: int) -> int:
    validate_panel_model(model, float(ts[-1]))
    temporal = model.kappa2.temporal
    scale = _response_scale(model.R_time, float(ts[0]), float(ts[-1]))
    if temporal.lam != 0:
        decay = (math.sqrt(3.0) if type(temporal) is Matern32Temporal else 1.0) / float(temporal.sigma_t)
        frequency = abs(temporal.omega) if type(temporal) is DampedCosineTemporal else 0.0
        scale += decay + frequency
    required = float(np.max(np.diff(ts))) * scale / _SUBPANEL_RATE_LIMIT
    # The budget always reserves a finer rule for an actual convergence check.
    if not np.isfinite(required) or required > max_sub / 2:
        raise ValueError(
            "panel recursion cannot resolve the model's time scales within its refinement "
            "budget. Increase n_grid_t or use a known closed form."
        )
    return max(1, math.ceil(required))


def _r_matrix(model: Any, t_left: float, t_right: float) -> np.ndarray:
    """Take ownership of a response before calling the user again."""
    rt = model.R_time(float(t_left), float(t_right))
    if model.iso_R:
        return float(rt) * np.eye(model.n_components)
    return np.array(rt, dtype=float, copy=True)


def _r_matrices(model: Any, t: float, times: np.ndarray) -> np.ndarray:
    if type(model.R_time) not in _RESPONSE_TYPES:
        return np.stack([_r_matrix(model, t, u) for u in times])
    values = model.R_time(np.full(times.size, t), times)
    if model.iso_R:
        return values[:, None, None] * np.eye(model.n_components)
    return values


def _stationary_panels(model: Any) -> bool:
    return (type(model.R_time) in _STATIC_RESPONSES
            and type(model.kappa2) in _SEPARABLE_TYPES
            and type(model.kappa2.temporal) in _TEMPORAL_TYPES
            and (model.sigma2 is None or type(model.sigma2) in (
                _ConstantImpulseIso, _ConstantImpulseMat,
            )))


def _panel_clock(model: Any, ts: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        width = np.diff(ts)
    if not np.all(np.isfinite(width) & (width > 0.)):
        raise ValueError(_CLOCK_ERROR)
    if _stationary_panels(model) and ts[0] != 0.:
        with np.errstate(over="ignore", invalid="ignore"):
            elapsed = ts - ts[0]
            width_error = abs(np.diff(elapsed) - width)
        # A translation can lose resolution when the grid spans multiple
        # orders of magnitude. Keep the original clock in that case.
        if np.all(width_error <= (4. * np.finfo(float).eps) * width):
            return elapsed
    return ts


def _scaled_temporal_decay(
    amplitude: float, spatial: float, decay: np.ndarray, shape: Any = 1.,
) -> np.ndarray:
    if spatial == 0.:
        return np.zeros_like(decay)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        profile = shape * np.exp(-decay)
        scaled = amplitude * profile
        values = np.asarray(scaled * spatial)
        if np.isfinite(spatial):
            tiny = np.finfo(float).tiny
            wide = (decay < _TAIL_LIMIT) & (
                (abs(profile) < tiny) | (abs(scaled) < tiny) | ~np.isfinite(scaled)
            )
            if np.any(wide):
                # Evaluate only one quarter of the damping before taking
                # the fourth power in binary mantissa/exponent form.
                part, shift = np.frexp(np.exp(-0.25 * decay[wide]))
                a, ae = math.frexp(amplitude)
                x, xe = math.frexp(spatial)
                factor, fe = np.frexp(np.broadcast_to(shape, decay.shape)[wide])
                values[wide] = np.ldexp((a * x * factor) * part**4, ae + xe + fe + 4 * shift)
    return values


def _eval_temporal_array(temporal: Any, dt: np.ndarray, spatial: float = 1.) -> np.ndarray:
    kind = type(temporal)
    if temporal.lam == 0:
        return np.zeros_like(dt) * spatial
    amplitude = float(temporal.lam)
    with np.errstate(over="ignore"):
        z = np.abs(dt) / float(temporal.sigma_t)
        if kind is GaussianTemporal:
            return _scaled_temporal_decay(amplitude, spatial, 0.5 * z**2)
        if kind is Matern32Temporal:
            z = np.minimum(math.sqrt(3.0) * z, _TAIL_LIMIT)
            return _scaled_temporal_decay(amplitude, spatial, z, 1.0 + z)
        if kind is DampedCosineTemporal:
            with np.errstate(invalid="ignore"):
                # The phase cannot contribute where the envelope is zero.
                phase = temporal.omega * np.where(z < _TAIL_LIMIT, dt, 0.)
                return _scaled_temporal_decay(amplitude, spatial, z, np.cos(phase))
        return _scaled_temporal_decay(amplitude, spatial, z)


def _make_kappa2_block_fn(model: Any, x1: Any, x2: Any):
    """Vectorize exact native kernels. Private diagnostics can use scalar callbacks."""
    kappa = model.kappa2
    if type(kappa) in _SEPARABLE_TYPES and type(kappa.temporal) in _TEMPORAL_TYPES:
        if type(kappa) is _SeparableTranslationKappa2:
            spatial = float(kappa.spatial(_separation(x1, x2)))
        else:
            from sft_wick.evaluate import _rotation_cos

            spatial = float(kappa.angular(_rotation_cos(x1, x2)))
        eye = np.eye(model.n_components)

        def block(t1, t2, *, paired=False):
            dt = t1 - t2 if paired else t1[:, None] - t2[None, :]
            values = _eval_temporal_array(kappa.temporal, dt, spatial)
            return values[..., None, None] * eye

        return block

    def scalar_block(t1, t2, *, paired=False):
        n = model.n_components
        if paired:
            a, b = np.broadcast_arrays(t1, t2)
            values = [
                np.array(kappa(_own_copy(x1), float(u), _own_copy(x2), float(v)), copy=True)
                for u, v in zip(a.flat, b.flat)
            ]
            return np.stack(values).reshape(*a.shape, n, n)
        result = np.empty((len(t1), len(t2), n, n))
        for i, a in enumerate(t1):
            for j, b in enumerate(t2):
                result[i, j] = kappa(_own_copy(x1), float(a), _own_copy(x2), float(b))
        return result

    return scalar_block


def _physical_nodes(lo, hi, gl_nodes):
    half = 0.5 * (hi - lo)
    pts = lo + half * (1. + gl_nodes)
    if (not np.all((lo < pts) & (pts < hi))
            or np.any(np.diff(pts, axis=-1) <= 0.)):
        raise ValueError(_CLOCK_ERROR)
    return pts, half


def _subpanel_nodes(
    t_lo: float, t_hi: float, sub: int, gl_nodes: np.ndarray, gl_weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Composite GL nodes and weights on ``[t_lo, t_hi]`` with ``sub`` sub-panels."""
    edges = np.linspace(t_lo, t_hi, sub + 1)
    pts, half = _physical_nodes(edges[:-1, None], edges[1:, None], gl_nodes)
    return pts.ravel(), (half * gl_weights).ravel()


def _diag_panel_integral(
    model: Any,
    kappa_fn: Any,
    t_lo: float,
    t_hi: float,
    sub: int,
    gl_nodes: np.ndarray,
    gl_weights: np.ndarray,
    *,
    split_diagonal: bool = True,
    transpose_r: bool = True,
) -> np.ndarray:
    """Compute ``M_{p,p}`` on ``[t_lo, t_hi]^2``, splitting diagonal sub-panels."""
    N = model.n_components
    edges = np.linspace(t_lo, t_hi, sub + 1)
    pts, wts = _subpanel_nodes(t_lo, t_hi, sub, gl_nodes, gl_weights)
    q = len(gl_nodes)

    W = wts[:, None, None] * _r_matrices(model, t_hi, pts)
    right = W if transpose_r else W.swapaxes(-1, -2)
    if not split_diagonal:
        return np.einsum("iac,ijcd,jbd->ab", W, kappa_fn(pts, pts), right, optimize=True)

    M = np.zeros((N, N), dtype=float)
    if sub > 1:
        sub_index: np.ndarray = np.repeat(np.arange(sub), q)
        K = kappa_fn(pts, pts)
        K[sub_index[:, None] == sub_index[None, :]] = 0.0
        M += np.einsum("iac,ijcd,jbd->ab", W, K, right, optimize=True)

    # On each diagonal sub-square, Gaussian quadrature uses two triangles.
    # Vectorize the q inner nodes paired with each individual outer node.
    outer = pts[:, None]
    for lo, hi in ((np.repeat(edges[:-1], q)[:, None], outer),
                   (outer, np.repeat(edges[1:], q)[:, None])):
        inner, half = _physical_nodes(lo, hi, gl_nodes)
        W2 = _r_matrices(model, t_hi, inner.ravel()).reshape(len(pts), q, N, N)
        W2 *= (half * gl_weights)[..., None, None]
        if not transpose_r:
            W2 = W2.swapaxes(-1, -2)
        K = kappa_fn(outer, inner, paired=True)
        M += np.einsum("iac,ijcd,ijbd->ab", W, K, W2, optimize=True)
    return M


def _white_panel_integral(
    model: Any,
    x1: Any,
    x2: Any,
    t_lo: float,
    t_hi: float,
    sub: int,
    gl_nodes: np.ndarray,
    gl_weights: np.ndarray,
    *,
    transpose_r: bool = True,
) -> np.ndarray:
    """Compute ``W_p = int_{t_lo}^{t_hi} R(t_hi, tau) sigma2(tau) R(t_hi, tau)^T dtau``."""
    pts, wts = _subpanel_nodes(t_lo, t_hi, sub, gl_nodes, gl_weights)
    response = _r_matrices(model, t_hi, pts)
    if type(model.sigma2) in (_ConstantImpulseIso, _ConstantImpulseMat):
        noise = model.sigma2(x1, t_lo, x2)
    else:
        noise = np.stack([
            np.array(model.sigma2(_own_copy(x1), float(tau), _own_copy(x2)), copy=True)
            for tau in pts
        ])
    right = response.swapaxes(-1, -2) if transpose_r else response
    values = response @ noise @ right
    out = np.einsum("i,iab->ab", wts, values)
    return out


def _choose_subpanels(
    model: Any,
    kappa_fn: Any,
    x1: Any,
    x2: Any,
    ts: np.ndarray,
    gl_nodes: np.ndarray,
    gl_weights: np.ndarray,
    *,
    has_diagonal_cusp: bool,
    rtol: float,
    max_sub: int,
    split_diagonal: bool,
    transpose_r: bool,
) -> int:
    """Compare two resolved rules on every diagonal panel, by noise channel."""
    sub = _subpanel_floor(model, ts, max_sub)
    start = np.asarray(ts[:1])
    variance_scale = np.abs(kappa_fn(start, start)[0, 0])
    impulse_scale = (
        None if model.sigma2 is None else
        np.abs(model.sigma2(x1, float(start[0]), x2))
    )
    _check_local_amplitude(variance_scale, float(np.min(np.diff(ts))), 2)
    if impulse_scale is not None:
        _check_local_amplitude(impulse_scale, float(np.min(np.diff(ts))), 1)
    while 2 * sub <= max_sub:
        fine = 2 * sub
        _panel_tile_size(model.n_components, fine * len(gl_nodes))
        converged = True
        for lo, hi in zip(ts[:-1], ts[1:]):
            colored = [
                _diag_panel_integral(
                    model, kappa_fn, lo, hi, n, gl_nodes, gl_weights,
                    split_diagonal=split_diagonal and has_diagonal_cusp, transpose_r=transpose_r,
                )
                for n in (sub, fine)
            ]
            width = hi - lo
            converged &= _panel_values_agree(colored[0], colored[1], rtol, variance_scale * width**2)
            if impulse_scale is not None:
                white = [
                    _white_panel_integral(
                        model, x1, x2, lo, hi, n, gl_nodes, gl_weights, transpose_r=transpose_r,
                    )
                    for n in (sub, fine)
                ]
                converged &= _panel_values_agree(white[0], white[1], rtol, impulse_scale * width)
            if not converged:
                break
        if converged:
            return sub
        sub = fine
    raise ValueError(
        "panel recursion did not converge within its refinement budget. "
        "Increase n_grid_t or use a known closed form."
    )


def _check_local_amplitude(amplitude: np.ndarray, width: float, power: int) -> None:
    nonzero = amplitude[amplitude != 0]
    if (not np.all(np.isfinite(nonzero)) or
            np.any(np.log(nonzero) + power * math.log(width) < math.log(np.finfo(float).tiny))):
        raise ValueError("panel recursion cannot represent local noise integrals; rescale the model.")


def _panel_values_agree(
    coarse: np.ndarray, fine: np.ndarray, rtol: float, envelope: np.ndarray,
) -> bool:
    if not (np.all(np.isfinite(coarse)) and np.all(np.isfinite(fine)) and np.all(np.isfinite(envelope))):
        return False
    scale = np.maximum(np.abs(coarse), np.abs(fine))
    rounding = (16 * np.finfo(float).eps) * envelope
    return bool(np.all(np.abs(coarse - fine) <= rtol * scale + rounding))


def _panel_tile_size(n_components: int, m: int) -> int:
    # Includes the kernel, quadrature contractions and several scalar lag arrays.
    node_bytes = 8 * (3 * n_components**2 + 6)
    nodes = math.isqrt(_WORK_BYTES // node_bytes)
    if m > nodes:
        raise ValueError(
            "panel recursion exceeds its working memory budget for one panel. "
            "Increase n_grid_t or use another C method."
        )
    return nodes // m


def panel_recursion_grid(
    model: Any,
    ts: np.ndarray,
    x1: Any,
    x2: Any,
    *,
    has_diagonal_cusp: bool = True,
    q: int = 8,
    rtol: float = 1e-13,
    max_sub: int = 64,
    sub: int | None = None,
    split_diagonal: bool = True,
    transpose_r: bool = True,
) -> np.ndarray:
    """Compute the full ``(n, n, N, N)`` covariance grid ``C(ts[i], ts[j])``."""
    ts = np.asarray(ts, dtype=float)
    n = len(ts)
    N = model.n_components
    if n < 2:
        return np.zeros((n, n, N, N), dtype=float)

    if 8 * n * n * N * N * 3 > _TABLE_WORK_BYTES:
        raise ValueError("panel recursion exceeds its covariance-table memory budget.")

    ts = _panel_clock(model, ts)
    gl_nodes, gl_weights = _leggauss(q)
    kappa_fn = _make_kappa2_block_fn(model, x1, x2)

    if sub is None:
        sub = _choose_subpanels(
            model, kappa_fn, x1, x2, ts, gl_nodes, gl_weights,
            has_diagonal_cusp=has_diagonal_cusp,
            rtol=rtol, max_sub=max_sub,
            split_diagonal=split_diagonal, transpose_r=transpose_r,
        )

    n_panels = n - 1
    m = q * sub
    tile = _panel_tile_size(N, m)

    # Step propagators R_p = R(t_p, t_{p-1}) for p = 0..n_panels-1
    R_step = np.empty((n_panels, N, N), dtype=float)
    all_pts: np.ndarray = np.empty(n_panels * m, dtype=float)
    W_all = np.empty((n_panels, m, N, N), dtype=float)

    for p in range(n_panels):
        t_lo, t_hi = float(ts[p]), float(ts[p + 1])
        R_step[p] = _r_matrix(model, t_hi, t_lo)
        pts, wts = _subpanel_nodes(t_lo, t_hi, sub, gl_nodes, gl_weights)
        all_pts[p * m : (p + 1) * m] = pts
        W_all[p] = wts[:, None, None] * _r_matrices(model, t_hi, pts)

    # Tile both times; a whole strip can be much larger than one panel.
    M = np.empty((n_panels, n_panels, N, N), dtype=float)
    split = split_diagonal and has_diagonal_cusp
    right = W_all if transpose_r else np.swapaxes(W_all, -1, -2)
    for p0 in range(0, n_panels, tile):
        p1 = min(p0 + tile, n_panels)
        for q0 in range(0, n_panels, tile):
            q1 = min(q0 + tile, n_panels)
            if split and p0 == p1 - 1 == q0 == q1 - 1:
                continue
            kernel = kappa_fn(all_pts[p0*m:p1*m], all_pts[q0*m:q1*m])
            kernel = kernel.reshape(p1 - p0, m, q1 - q0, m, N, N)
            M[p0:p1, q0:q1] = np.einsum(
                "piac,piqjcd,qjbd->pqab", W_all[p0:p1], kernel, right[q0:q1], optimize=True,
            )

    if split:
        for p in range(n_panels):
            M[p, p] = _diag_panel_integral(
                model, kappa_fn, float(ts[p]), float(ts[p + 1]), sub,
                gl_nodes, gl_weights, split_diagonal=has_diagonal_cusp, transpose_r=transpose_r,
            )

    # 2-D recursion for smooth C
    C = np.zeros((n, n, N, N), dtype=float)
    R_step_T = np.swapaxes(R_step, 1, 2) if transpose_r else R_step

    for i in range(1, n):
        Ri = R_step[i - 1]
        previous = Ri @ C[i - 1]
        innovation = np.zeros((N, N))
        for j in range(1, n):
            innovation = innovation @ R_step_T[j - 1] + M[i - 1, j - 1]
            C[i, j] = previous[j] + innovation

    # Add 1-D white-noise recursion if sigma2 is present
    if model.sigma2 is not None:
        Cw = np.zeros((n, n, N, N), dtype=float)
        for p in range(n_panels):
            Wp = _white_panel_integral(
                model, x1, x2, float(ts[p]), float(ts[p + 1]), sub,
                gl_nodes, gl_weights, transpose_r=transpose_r,
            )
            Rp = R_step[p]
            Rp_T = R_step_T[p]
            Cw[p + 1, p + 1] = Rp @ Cw[p, p] @ Rp_T + Wp
        for i in range(1, n):
            for j in range(i + 1, n):
                Cw[i, j] = Cw[i, j - 1] @ R_step_T[j - 1]
            for j in range(1, i):
                Cw[i, j] = R_step[i - 1] @ Cw[i - 1, j]
        C += Cw

    if not np.all(np.isfinite(C)):
        raise ValueError("panel recursion produced nonfinite covariance; rescale the model.")
    return C


def build_panel_recursion_samples(
    cache: Any,
    layout: Any,
    ts: np.ndarray,
    x1: Any,
    x2: Any,
    need_earlier_first: bool,
) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
    """Sample both time orders on one mesh including the three auxiliary knots."""
    regular: np.ndarray = np.zeros(len(layout.points), dtype=bool)
    indices: np.ndarray = np.empty((len(layout.points), 2), dtype=int)
    for lag, (rows, _, _) in enumerate(layout.columns):
        earlier = np.arange(len(rows))
        regular[rows] = True
        indices[rows, 0] = earlier + lag
        indices[rows, 1] = earlier

    model = cache.model
    elapsed = _panel_clock(model, ts)
    initial = model.c_initial
    native_initial = (type(initial) is _InitialCovariance
                      and type(initial.response) is _InitialResponse
                      and initial.response.r_time is model.R_time
                      and initial.response.t_min == ts[0])
    if elapsed is not ts and (initial is None or native_initial):
        from sft_wick.evaluate import _MinLagGrid

        if native_initial:
            initial = replace(initial, response=replace(initial.response, t_min=0.))
        # Construct the fractional interpolation knots in the same elapsed
        # coordinates, before they can round against the absolute origin.
        ts = elapsed
        points = np.asarray(_MinLagGrid(ts).points)
    else:
        points = np.asarray(layout.points)
    combined = np.union1d(ts, points[~regular].ravel())
    indices[regular] = np.searchsorted(combined, ts[indices[regular]])
    indices[~regular] = np.searchsorted(combined, points[~regular])
    later, earlier = indices.T
    physical = panel_recursion_grid(
        model, combined, x1, x2,
        has_diagonal_cusp=type(model.kappa2.temporal) is not GaussianTemporal,
    )
    entries = cache._c_table_entries()

    def read(left, right):
        values, t1, t2 = physical[left, right], combined[left], combined[right]
        driven = (cache._with_initial_covariance(values, t1, t2) if initial is model.c_initial
                  else cache._add_initial_covariance(values, initial(t1, t2)))
        if not np.all(np.isfinite(driven)):
            raise ValueError("panel recursion produced nonfinite covariance including initial state.")
        return [driven[:, a, b].copy() for a, b in entries]

    return read(later, earlier), read(earlier, later) if need_earlier_first else None


def build_panel_recursion_grids(
    cache: Any, layout: Any, ts: np.ndarray, x1: Any, x2: Any, need_earlier_first: bool,
) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
    samples, reverse = build_panel_recursion_samples(cache, layout, ts, x1, x2, need_earlier_first)
    return _complete_panel_grids(layout, samples), (
        None if reverse is None else _complete_panel_grids(layout, reverse)
    )


def _complete_panel_grids(layout: Any, samples: list[np.ndarray]) -> list[np.ndarray]:
    with np.errstate(over="ignore", invalid="ignore"):
        grids = [layout.complete(values) for values in samples]
    if not all(np.all(np.isfinite(grid)) for grid in grids):
        raise ValueError("panel recursion's interpolation extension is nonfinite; rescale the model.")
    return grids


def build_panel_spatial_grids(
    cache: Any,
    layout: Any,
    ts: np.ndarray,
    shape: tuple[int, ...],
    positions_at: Callable,
    need_earlier_first: bool,
    n_jobs: int,
) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
    """Build each spatial pair as one temporal table and complete the spatial grids."""
    from sft_wick.progress import progress_bar

    n = len(cache._c_table_entries())
    n_pairs = math.prod(shape[1:])
    halves = 2 if need_earlier_first else 1
    if 24 * n * math.prod(shape) * halves > _TABLE_WORK_BYTES:
        raise ValueError("panel recursion exceeds its full spatial table memory budget.")
    later = [np.empty(shape) for _ in range(n)]
    earlier = [np.empty(shape) for _ in range(n)] if need_earlier_first else None

    def sample(index):
        x1, x2 = positions_at(index)
        return index, build_panel_recursion_samples(cache, layout, ts, x1, x2, need_earlier_first)

    positions = np.ndindex(shape[1:])
    results = map(sample, positions)
    if n_jobs != 1 and n_pairs >= 5:
        from joblib import Parallel, delayed

        results = Parallel(n_jobs=n_jobs, backend="loky", return_as="generator")(
            delayed(sample)(index) for index in positions
        )
    with progress_bar(n_pairs, "C panel tables", unit="pair") as tick:
        for index, (forward, reverse) in results:
            key = (slice(None), *index)
            for dest, src in zip(later, forward):
                dest[key] = src
            if earlier is not None and reverse is not None:
                for dest, src in zip(earlier, reverse):
                    dest[key] = src
            tick()
    return _complete_panel_grids(layout, later), (
        None if earlier is None else _complete_panel_grids(layout, earlier)
    )

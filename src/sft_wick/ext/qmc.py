"""Scalar and vectorized Sobol integration on causal diagrams."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .._core.causal_times import _batch_time_reader, _causal_bounds, _causal_times
from .._eval_guards import _qmc_couplings_in_chunks, _validate_qmc_coupling_chunk_size
from .._core.reality import _finite_or_raise, _real_or_raise
from ._sampling import _qmc_std_error


def integrate_moment_qmc(
    self,
    lambda_f: float,
    cache,
    t_min: float | None = None,
    direction: Any = 0,
    n_samples: int = 2**14,
    seed: int | None = None,
    positions: dict[str, float] | None = None,
    integrate_over: Any = None,
    external_times: dict[str, float] | None = None,
    *,
    _estimate_error: bool = True,
    _observe_weights: Callable | None = None,
) -> tuple[float, float]:
    from scipy.stats import qmc

    t_min = self._admit(cache, t_min, positions, direction)

    # A spacetime-dependent (callable) coupling used to be refused here,
    # which left the combination "callable coupling + MATRIX-valued R"
    # computable by no backend at all: this loop rejected the callable,
    # and ``qmc_vectorized`` / ``gauss_legendre`` rejected matrix R.  The
    # scalar loop is in fact the natural home for the per-sample callable
    # contract (it already visits one sample at a time), so it now
    # materialises the coupling per sample instead.
    dyn = self.dynamic_coupling is not None

    spatial = self.spatial
    int_vars_pf = list(reversed(spatial.time_integration_vars))
    ext_integrated, fixed_times, t_ceiling = self._split_externals(
        integrate_over, lambda_f, external_times
    )
    sobol_vars = ext_integrated + int_vars_pf
    n_total = len(sobol_vars)

    directions = self._resolve_group_x(
        spatial,
        positions,
        direction,
        where="DiagramIntegrand.integrate_moment_qmc",
    )
    leg_x = (
        self._leg_positions(
            positions, direction, where="DiagramIntegrand.integrate_moment_qmc"
        )
        if dyn
        else None
    )

    if n_total == 0:
        ca = self.dynamic_coupling_array(fixed_times, leg_x) if dyn else None
        val = self.evaluate(fixed_times, directions, cache, coupling_array=ca)
        return (
            _real_or_raise(val, self._e_psi, where=" (qmc, zero-dimensional)"),
            0.0,
        )

    # bits=64 rather than scipy's default 30: 30-bit points are multiples
    # of 2^-30, so the sample mean carries a left-Riemann bias
    # -(f(1) - f(0)) / 2^31, the same for every seed and every sample
    # count (1.4e-09 relative on demo 7's two-time channel, where the
    # statistical error is smaller).
    u = qmc.Sobol(d=n_total, seed=seed, bits=64).random(n_samples)
    bounds = _causal_bounds(
        spatial, int_vars_pf, ext_integrated, fixed_times, lambda_f, t_ceiling, t_min
    )
    weighted = getattr(self, "_weighted_value", None)
    sampled, jacobians = getattr(self, "_sample_times", _causal_times)(
        bounds, u, {var: i for i, var in enumerate(sobol_vars)}
    )

    values = np.zeros(n_samples)
    for s, (row, jacobian) in enumerate(zip(sampled.tolist(), jacobians.tolist())):
        if jacobian == 0.0:
            continue
        times = {**fixed_times, **dict(zip(sobol_vars, row))}
        ca = self.dynamic_coupling_array(times, leg_x) if dyn else None
        if weighted is not None:
            values[s] = weighted(times, directions, cache, ca, jacobian)
            continue
        result = self.evaluate(times, directions, cache, coupling_array=ca)
        val = _real_or_raise(result, self._e_psi, where=" (qmc)")
        values[s] = val * jacobian

    if _observe_weights is not None:
        _observe_weights(values)
    return (float(np.mean(values)), _qmc_std_error(values) if _estimate_error else 0.0)


def integrate_moment_qmc_vectorized(
    self,
    lambda_f: float,
    cache,
    t_min: float | None = None,
    direction: Any = 0,
    n_samples: int = 2**14,
    seed: int | None = None,
    positions: dict[str, float] | None = None,
    integrate_over: Any = None,
    external_times: dict[str, float] | None = None,
    qmc_coupling_chunk_size: int | None = None,
    *,
    _estimate_error: bool = True,
    _observe_weights: Callable | None = None,
) -> tuple[float, float]:
    from scipy.stats import qmc

    qmc_coupling_chunk_size = _validate_qmc_coupling_chunk_size(
        qmc_coupling_chunk_size,
    )
    t_min = self._admit(cache, t_min, positions, direction)
    spatial = self.spatial
    int_vars_pf = list(reversed(spatial.time_integration_vars))
    ext_integrated, fixed_times, t_ceiling = self._split_externals(
        integrate_over, lambda_f, external_times
    )

    # Sobol-dimensioned vars = integrated externals + internals.
    sobol_vars = ext_integrated + int_vars_pf
    n_total = len(sobol_vars)

    if n_total == 0:
        # No integration variables, but callable couplings can still be
        # dynamic after R-absorption aliases their legs to fixed externals.
        val = self._evaluate_zero_dimensional(
            lambda_f,
            cache,
            direction=direction,
            positions=positions,
            external_times=external_times,
        )
        return (val, 0.0)

    # Sobol samples (bits=64: see integrate_moment_qmc)
    u = qmc.Sobol(d=n_total, seed=seed, bits=64).random(n_samples)
    columns = {var: i for i, var in enumerate(sobol_vars)}
    times_arr, jacobians = getattr(self, "_sample_times", _causal_times)(
        _causal_bounds(
            spatial,
            int_vars_pf,
            ext_integrated,
            fixed_times,
            lambda_f,
            t_ceiling,
            t_min,
        ),
        u,
        columns,
    )
    if spatial.time_lags and not np.any(jacobians):
        if _observe_weights is not None:
            _observe_weights(np.zeros(n_samples))
        return 0.0, 0.0
    time_of = _batch_time_reader(
        times_arr, columns, fixed_times, lambda_f, spatial.equal_time_aliases, spatial.time_lags
    )

    where = "DiagramIntegrand.integrate_moment_qmc_vectorized"
    dynamic = self.dynamic_coupling
    chunked = None
    if (
        dynamic is not None
        and qmc_coupling_chunk_size is not None
        and qmc_coupling_chunk_size < n_samples
    ):

        def chunked(label_t, label_x):
            return _qmc_couplings_in_chunks(
                dynamic, label_t, label_x, n_samples, qmc_coupling_chunk_size
            )

    values = self._values_at(
        cache,
        time_of,
        jacobians,
        self._c_lookup(cache, positions, direction, where),
        None
        if dynamic is None
        else self._leg_positions(positions, direction, where=where),
        tag=" (dynamic coupling, qmc)",
        couplings=chunked,
    )
    estimate = _finite_or_raise(float(np.mean(values)), " (qmc_vectorized)")
    if _observe_weights is not None:
        _observe_weights(values)
    return (estimate, _qmc_std_error(values) if _estimate_error else 0.0)


def integrate_two_point_qmc(
    integrands: list,
    t_f: float,
    positions: dict[str, float],
    cache,
    t_min: float | None = None,
    n_samples: int = 2**14,
    seed: int | None = None,
    external_times: dict[str, float] | None = None,
) -> tuple[float, float]:
    """Integrate two-point diagrams with shared Sobol samples and spatial lookups."""
    from ..evaluate import _cache_has_spatial_table, _time_table_C_batch, _time_table_factor
    from .._core.causal_times import _resolve_external_times
    from scipy.stats import qmc as _qmc

    total = 0.0
    total_err_sq = 0.0

    for ig in integrands:
        t_min = ig._admit_times(cache, t_min)
        sp = ig.spatial
        ivs = list(reversed(sp.time_integration_vars))
        evs = list(sp.external_points)

        directions = ig._resolve_group_x(
            sp, positions, 0.0, where="integrate_two_point_qmc"
        )

        # Spatial-aware dispatch, as :meth:`DiagramIntegrand._c_lookup`.  When
        # the cache has a translation / rotation / general table, ``C_at_batch``
        # evaluates C at the true endpoint positions and the kappa2 ratio below
        # must NOT also be applied, since that would double-count the
        # separation.  The ratio is the fallback for a cache that can only look
        # C up by time.
        spatial_aware = _cache_has_spatial_table(cache)
        legacy_position_blind = (
            not spatial_aware and getattr(cache, "_c_splines", None) is not None
        )

        # Spatial factor of each C propagator, by its endpoints.
        t_ref = max(t_min + 0.1, t_f * 0.5)
        c_spatial_factors = (
            {
                (sp_l, sp_r): _time_table_factor(
                    cache,
                    directions[sp.direction_map[sp_l]],
                    directions[sp.direction_map[sp_r]],
                    t_ref,
                )
                for sp_l, sp_r, _il, _ir in sp.c_propagators
            }
            if legacy_position_blind
            else {}
        )

        ni = len(ivs)
        ext_times, t_ceiling = _resolve_external_times(
            sp,
            evs,
            t_f,
            external_times,
        )

        def _scaled_C(sp_l, sp_r, t_l, t_r):
            """C from a time-only table, scaled to its separation by the
            pre-computed kappa2 ratio.  Only this lookup sees the ratio, so
            it cannot be applied on the exact path."""
            factor = c_spatial_factors.get((sp_l, sp_r))
            if legacy_position_blind and factor is None:
                raise ValueError(
                    "integrate_two_point_qmc: the cache has no spatial table, "
                    "and the kappa2 ratio that carries a time-only table to "
                    "distinct positions is defined for the diagonal components "
                    "of kappa2 only, with model.diag_C true and no sigma2, and "
                    "where kappa2 is not 0 at the reference time.  "
                    "Build a spatial table first "
                    "(precompute_C_table_translation / _rotation / _general)."
                )
            C_t = _time_table_C_batch(cache, t_l, t_r)
            if C_t.ndim == 3:
                return C_t  # the table holds this C: the factor is 1
            return C_t * factor[np.newaxis, :]

        # --- Zero integration variables ---
        #
        # ``c_spatial_factors`` (the kappa2 ratio at a single ``t_ref``)
        # exists to patch ONE blind spot: the legacy time-only spline
        # table, which ignores position entirely.  ``ig.evaluate`` ->
        # ``C_value`` is position-AWARE everywhere else: through the
        # spatial fast path when a translation/rotation/general table has
        # been built, and through the ``_C_value_direct`` (dblquad /
        # ``c_value_fn``) fallback when no table has.  In those cases the
        # delegated call is *exact* and the ratio is a strictly worse
        # approximation, so applying it there would be a regression:
        # measured 4.9% at r=0.5 rising to 34.3% at r=4 for a kernel whose
        # correlation length grows with time, where delegation reproduces
        # the closed form to every printed digit.  Routing a table-less
        # cache through the batch path is worse still, since
        # ``C_diagonal_batch`` raises, turning a working call into a
        # RuntimeError.
        #
        # So delegate whenever ``evaluate`` can see the positions, and use
        # the vectorised legacy-table-times-ratio path only when it cannot.
        # That is the *only* configuration in which the order-0 correlator
        # was ever wrong (it returned the coincident-point value at every
        # separation, a factor e^2 at r = 2 sigma).
        leg_x = (
            ig._leg_positions(positions, 0.0, where="integrate_two_point_qmc")
            if ig.dynamic_coupling is not None
            else None
        )
        if ni == 0 and not legacy_position_blind:
            et = dict(ext_times)
            ca = (
                ig.dynamic_coupling_array(et, leg_x)
                if ig.dynamic_coupling is not None
                else None
            )
            total += _real_or_raise(
                ig.evaluate(et, directions, cache, coupling_array=ca),
                ig._e_psi,
                where=" (two-point qmc, zero-dimensional)",
            )
            continue

        # --- Sobol samples (ni == 0 runs as a degenerate one-sample
        # batch with a unit Jacobian, sharing the sampled path's code so
        # the two cannot drift apart on the legacy-table convention) ---
        # bits=64: see DiagramIntegrand.integrate_moment_qmc
        u = (
            _qmc.Sobol(d=ni, seed=seed, bits=64).random(n_samples)
            if ni
            else np.empty((1, 0))
        )
        columns = {var: k for k, var in enumerate(ivs)}
        t_s, jac = _causal_times(
            _causal_bounds(sp, ivs, (), ext_times, t_f, t_ceiling, t_min), u, columns
        )
        if sp.time_lags and not np.any(jac):
            continue
        values = ig._values_at(
            cache,
            _batch_time_reader(t_s, columns, ext_times, t_f, sp.equal_time_aliases, sp.time_lags),
            jac,
            ig._c_lookup(cache, positions, 0.0, "integrate_two_point_qmc")
            if spatial_aware
            else _scaled_C,
            leg_x,
            tag=" (dynamic coupling, two-point qmc)",
        )
        total += _finite_or_raise(float(np.mean(values)), " (two-point qmc)")

        # A zero-dimensional diagram is a single deterministic evaluation,
        # so it contributes no quadrature variance.
        if ni:
            total_err_sq += _qmc_std_error(values) ** 2

    return (total, np.sqrt(total_err_sq))

"""Tests for adaptive panel-recursion C-table construction."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sft_wick.evaluate import PropagatorCache, _MinLagGrid
from sft_wick.ext.panel_recursion import (
    _choose_subpanels,
    _make_kappa2_block_fn,
    build_panel_recursion_samples,
    panel_recursion_grid,
)
from sft_wick.workflow._initial_state import InitialState
from sft_wick.workflow.closed_forms import builtin_closed_form_for
from sft_wick.workflow.propagators import Propagators
from sft_wick.workflow.specs import (
    ConstantImpulse,
    CustomImpulse,
    DampedCosineTemporal,
    DiagonalA,
    ExplicitR,
    ExponentialTemporal,
    FieldSpec,
    GaussianNoise,
    GaussianSpatial,
    GaussianTemporal,
    GeneralKappa2,
    LegendreAngular,
    Matern32Temporal,
    SeparableRotation,
    SeparableTranslation,
)
from sft_wick.workflow.system import System
from numpy.polynomial.legendre import leggauss


def _ou_system(gamma=1.2, lam=0.8, sigma_t=0.5, sigma2=None):
    return System(
        field=FieldSpec("phi"),
        linear=DiagonalA(gamma=gamma),
        noise=GaussianNoise(
            kappa2=SeparableTranslation(
                temporal=ExponentialTemporal(lam=lam, sigma_t=sigma_t),
                spatial=GaussianSpatial(sigma_x=1.0),
            ),
            sigma2=sigma2,
        ),
        t_min=0.0,
    )


def test_panel_recursion_matches_ou_and_gaussian_closed_forms():
    ts = np.linspace(0.0, 10.0, 25)
    for sys_obj, has_cusp in [
        (_ou_system(gamma=1.2, lam=0.8, sigma_t=0.5), True),
        (
            System(
                field=FieldSpec("phi"),
                linear=DiagonalA(gamma=0.7),
                noise=GaussianNoise(
                    kappa2=SeparableTranslation(
                        temporal=GaussianTemporal(lam=1.0, sigma_t=0.6),
                        spatial=GaussianSpatial(sigma_x=1.0),
                    )
                ),
                t_min=0.0,
            ),
            False,
        ),
    ]:
        model = sys_obj.build_propagator_model()
        cf = builtin_closed_form_for(sys_obj)
        C = panel_recursion_grid(model, ts, 0.0, 0.3, has_diagonal_cusp=has_cusp)
        C_ref = np.array(
            [[cf(0.0, float(t1), 0.3, float(t2))[0, 0] for t2 in ts] for t1 in ts]
        )
        assert np.max(np.abs(C[:, :, 0, 0] - C_ref)) <= 1e-12


def test_panel_recursion_matches_dblquad_on_matern_damped_cosine_and_callable_gamma():
    ts = np.linspace(0.0, 3.0, 7)
    cases = [
        System(
            field=FieldSpec("phi"),
            linear=DiagonalA(gamma=0.9),
            noise=GaussianNoise(
                kappa2=SeparableTranslation(
                    temporal=Matern32Temporal(lam=1.1, sigma_t=0.7),
                    spatial=GaussianSpatial(sigma_x=1.5),
                )
            ),
            t_min=0.0,
        ),
        System(
            field=FieldSpec("phi"),
            linear=DiagonalA(gamma=0.8),
            noise=GaussianNoise(
                kappa2=SeparableTranslation(
                    temporal=DampedCosineTemporal(lam=0.9, sigma_t=0.8, omega=2.5),
                    spatial=GaussianSpatial(sigma_x=1.5),
                )
            ),
            t_min=0.0,
        ),
        System(
            field=FieldSpec("phi"),
            linear=DiagonalA(gamma=lambda t: 0.6 + 0.4 * np.exp(-0.3 * t)),
            noise=GaussianNoise(
                kappa2=SeparableTranslation(
                    temporal=ExponentialTemporal(lam=0.7, sigma_t=0.6),
                    spatial=GaussianSpatial(sigma_x=1.5),
                )
            ),
            t_min=0.0,
        ),
    ]
    for sys_obj in cases:
        props = Propagators.build(
            sys_obj,
            t_max=3.0,
            n_grid_t=7,
            c_closed_form=None,
            c_method="panel_recursion",
            table_rtol=None,
        )
        assert props.c_source == "quadrature:panel_recursion"
        cache_pr = props.cache
        cache_dq = Propagators.build(
            sys_obj,
            t_max=3.0,
            n_grid_t=7,
            c_closed_form=None,
            c_method="dblquad",
            table_rtol=None,
        ).cache
        cache_dq.quad_opts = {"epsabs": 1e-12, "epsrel": 1e-12}
        # Check representative grid cells including diagonal and off-diagonal
        check_pairs = [(1, 1), (3, 2), (len(ts) - 1, 1), (len(ts) - 1, len(ts) - 1)]
        for i, j in check_pairs:
            val_pr = cache_pr.C_value(0.0, float(ts[i]), 0.2, float(ts[j]))[0]
            val_dq = cache_dq._C_value_direct(0.0, float(ts[i]), 0.2, float(ts[j]))[0, 0]
            assert abs(val_pr - val_dq) <= 1e-10


def test_panel_recursion_adaptive_subpanels_fallback_to_single_panel():
    sys_obj = _ou_system(gamma=0.1, lam=1.0, sigma_t=5.0)
    model = sys_obj.build_propagator_model()
    ts_fine = np.linspace(0.0, 2.0, 21)
    gl_nodes, gl_weights = leggauss(8)
    kappa_fn = _make_kappa2_block_fn(model, 0.0, 0.0)
    sub_small = _choose_subpanels(
        model, kappa_fn, 0.0, 0.0, ts_fine, gl_nodes, gl_weights,
        has_diagonal_cusp=True, rtol=1e-12, max_sub=64,
        split_diagonal=True, transpose_r=True,
    )
    assert sub_small == 1

    sys_stiff = _ou_system(gamma=5.0, lam=1.0, sigma_t=0.2)
    ts_coarse = np.linspace(0.0, 20.0, 6)
    sub_large = _choose_subpanels(
        sys_stiff.build_propagator_model(),
        _make_kappa2_block_fn(sys_stiff.build_propagator_model(), 0.0, 0.0),
        0.0, 0.0, ts_coarse, gl_nodes, gl_weights,
        has_diagonal_cusp=True, rtol=1e-12, max_sub=64,
        split_diagonal=True, transpose_r=True,
    )
    assert sub_large > 1


def test_panel_recursion_dense_r_transpose_and_diagonal_split_witnesses():
    # 1. Dense non-symmetric R: omitting .T must fail by > 1e-3
    A = np.array([[1.1, 0.9], [-0.2, 0.8]])
    from scipy.linalg import expm

    scratch = np.empty_like(A)

    def response(t1, t2):
        scratch[:] = expm(-A * (t1 - t2))
        return scratch

    sys_dense = System(
        field=FieldSpec("phi", n_components=2),
        linear=ExplicitR(R_time=response, iso_R=False),
        noise=GaussianNoise(
            kappa2=SeparableTranslation(
                temporal=ExponentialTemporal(lam=1.0, sigma_t=0.6),
                spatial=GaussianSpatial(sigma_x=1.0),
            ),
            sigma2=ConstantImpulse(amplitude=np.array([[0.4, 0.1], [0.1, 0.3]])),
        ),
        t_min=0.0,
    )
    model = sys_dense.build_propagator_model(diag_C=False)
    ts = np.linspace(0.0, 4.0, 9)
    C_ok = panel_recursion_grid(model, ts, 0.0, 0.0, has_diagonal_cusp=True, transpose_r=True, sub=2)
    C_bad = panel_recursion_grid(model, ts, 0.0, 0.0, has_diagonal_cusp=True, transpose_r=False, sub=2)
    assert np.max(np.abs(C_ok - C_bad)) > 1e-3

    props = Propagators.build(
        sys_dense, t_max=4.0, n_grid_t=9, c_closed_form=None,
        c_method="gauss_legendre", diag_C=False, table_rtol=None,
    )
    c_ref = props.cache._C_value_direct(0.0, float(ts[-1]), 0.0, float(ts[-2]), method="gauss_legendre", n_gauss=20)
    assert np.max(np.abs(C_ok[-1, -2] - c_ref)) <= 1e-12

    # 2. OU without diagonal panel split degrades to algebraic convergence (> 1e-6)
    sys_ou = _ou_system(gamma=1.0, lam=1.0, sigma_t=0.5)
    m_ou = sys_ou.build_propagator_model()
    cf_ou = builtin_closed_form_for(sys_ou)
    ts_ou = np.linspace(0.0, 4.0, 9)
    C_nosplit = panel_recursion_grid(
        m_ou, ts_ou, 0.0, 0.0, has_diagonal_cusp=True, sub=1, split_diagonal=False
    )
    C_ref = np.array(
        [[cf_ou(0.0, float(t1), 0.0, float(t2))[0, 0] for t2 in ts_ou] for t1 in ts_ou]
    )
    assert np.max(np.abs(C_nosplit[:, :, 0, 0] - C_ref)) > 1e-6


@pytest.mark.parametrize("vectorized", [False, True])
def test_panel_recursion_refuses_opaque_response_without_probing_it(vectorized):
    def response(t, u):
        elapsed = np.asarray(t) - u
        return (np.exp(-3 * elapsed) + np.exp(-7 * elapsed)) / 2

    response.is_semigroup = False
    system = replace(_ou_system(), linear=ExplicitR(response, vectorized=vectorized))
    with pytest.raises(ValueError, match="requires a native DiagonalA response"):
        system.propagators(t_max=100., c_closed_form=None, c_method="panel_recursion")


@pytest.mark.parametrize("scale", [1e-8, 1 / 4000.])
def test_panel_recursion_refuses_an_unresolved_native_noise_layer(scale):
    system = _ou_system(gamma=0.8, lam=1 / scale, sigma_t=scale)
    settings = dict(t_max=1., n_grid_t=5, table_rtol=None)
    exact = system.propagators(c_method="panel_recursion", **settings)
    a, b = 0.8, 1 / scale
    truth = 2 * b / (a + b) * (
        -np.expm1(-2 * a) / (2 * a) + np.exp(-2 * a) * np.expm1(-(b - a)) / (b - a)
    )
    assert exact.cache.C_value(0., 1., 0., 1.) == pytest.approx(truth, abs=1e-13)
    panel = system.propagators(c_closed_form=None, c_method="panel_recursion", **settings)
    with pytest.raises(ValueError, match="cannot resolve .* time scales"):
        panel.cache.C_value(0., 1., 0., 1.)


def test_panel_recursion_refuses_unknown_temporal_shapes_without_calling_them():
    class ExponentialTemporal:
        lam = sigma_t = 1.0

        def __call__(self, lag):
            pytest.fail("a same-named custom temporal profile must not be probed")

    def callback(*args):
        pytest.fail("an unsupported callback must not be probed")

    source = _ou_system()
    custom = replace(source.noise.kappa2, temporal=ExponentialTemporal())
    for noise in (GaussianNoise(custom), GaussianNoise(GeneralKappa2(callback)),
                  GaussianNoise(source.noise.kappa2, CustomImpulse(callback))):
        system = replace(source, noise=noise)
        with pytest.raises(ValueError, match="c_method='panel_recursion' requires"):
            system.propagators(t_max=2., c_method="panel_recursion", c_closed_form=None)


@pytest.mark.parametrize("mode", ["translation", "rotation", "general"])
def test_panel_recursion_shared_table_samples_in_both_orders(mode):
    base = _ou_system()
    source = replace(
        base, field=FieldSpec("phi", n_components=2), linear=DiagonalA([.32, .81]),
        noise=replace(base.noise, sigma2=ConstantImpulse([[.2, .1], [.1, .25]])),
    )
    spatial = dict(r_max=1., n_grid_r=3)
    x1, x2 = 0., 0.5
    if mode == "rotation":
        source = replace(source, noise=replace(
            source.noise, kappa2=SeparableRotation(source.noise.kappa2.temporal, LegendreAngular([1., 0.3])),
        ))
        spatial, (x1, x2) = dict(n_grid_cos=3), ([1., 0., 0.], [0., 1., 0.])
    elif mode == "general":
        spatial, (x1, x2) = dict(x_max=1., n_grid_x=3), (0., 1.)
    source = replace(source, initial_state=InitialState(covariance=[[.2, .06], [.06, .3]]))
    opts = dict(t_max=2., n_grid_t=5, c_closed_form=None, table_rtol=None, diag_C=False,
                homogeneity=mode)
    eager = source.propagators(c_method="panel_recursion", **opts, **spatial)
    lazy = source.propagators(c_method="panel_recursion", **opts)
    ref = source.propagators(c_method="gauss_legendre", **opts, **spatial)
    assert not eager.is_lazy
    for t, u in ((2., .5), (.5, 2.), (1.65, .15), (.15, 1.65)):
        got = eager.cache.C_value(x1, t, x2, u)
        np.testing.assert_allclose(got, ref.cache.C_value(x1, t, x2, u), atol=1e-12)
        np.testing.assert_allclose(
            lazy.cache.C_value(x1, t, x2, u), lazy.cache.C_value(x2, u, x1, t).T, atol=1e-12,
        )

    # The three non-integer layout samples are actual physical values.
    ts = np.linspace(0., 2., 5)
    layout = _MinLagGrid(ts)
    forward, reverse = build_panel_recursion_samples(lazy.cache, layout, ts, x1, x2, True)
    regular = {i for rows, _, _ in layout.columns for i in rows}
    for i, (t, u) in enumerate(layout.points):
        if i not in regular:
            np.testing.assert_allclose(
                np.asarray(forward)[:, i].reshape(2, 2),
                ref.cache._C_value_direct(x1, t, x2, u), atol=1e-12,
            )
            np.testing.assert_allclose(
                np.asarray(reverse)[:, i].reshape(2, 2),
                ref.cache._C_value_direct(x1, u, x2, t), atol=1e-12,
            )


def test_panel_recursion_table_only_mode_preserves_direct_and_closed_form_routing():
    src = _ou_system(gamma=0.4)
    cache = PropagatorCache(src.build_propagator_model(), homogeneity="translation",
                            c_method="panel_recursion", table_rtol=None)
    expected = builtin_closed_form_for(src)(0., 1., 0., 1.)
    assert cache.C_value(0., 1., 0., 1.).item() == pytest.approx(expected.item(), abs=1e-12)
    cache.precompute_C_table_translation(t_max=2., n_grid_t=5)
    assert cache.c_method_resolved == "panel_recursion"
    cache.precompute_C_table_translation(t_max=2., n_grid_t=5, c_method="auto")
    assert cache.C_value(0., 1., 0., 1.).item() == pytest.approx(expected.item(), abs=1e-12)

    system = replace(src, linear=ExplicitR(lambda t, s: 1. / (1. + (t-s)**2)))
    props = system.propagators(
        t_max=2., n_grid_t=5, c_method="panel_recursion", table_rtol=None,
        c_closed_form=lambda x, t, y, s: np.array([[t * s]]), c_closed_form_only=False,
    )
    assert props.c_source == "closed_form:user"
    assert props.cache.C_value(0., 1., 0., 1.5).item() == pytest.approx(1.5, abs=1e-12)


def test_panel_recursion_preserves_elapsed_time_at_a_large_origin():
    origin = float(2**51)
    system = replace(_ou_system(gamma=0., lam=1., sigma_t=10.), t_min=origin)
    expected = 200. * (0.1 + np.expm1(-0.1))
    grid = origin + np.arange(7.)
    model = system.build_propagator_model()
    raw = panel_recursion_grid(model, grid, 0., 0.)
    assert raw[1, 1, 0, 0] == pytest.approx(expected, abs=2e-14)
    for spatial in ({}, {"r_max": 0.1, "n_grid_r": 2}):
        props = system.propagators(
            t_max=grid[-1], n_grid_t=len(grid), c_method="panel_recursion",
            c_closed_form=None, table_rtol=None, **spatial,
        )
        assert props.cache.C_value(0., grid[1], 0., grid[1]).item() == pytest.approx(
            expected, abs=2e-14,
        )

    # Interpolation support includes fractional elapsed knots. Native
    # boundary covariance must be sampled on that same elapsed clock.
    settings = dict(n_grid_t=7, c_method="panel_recursion", c_closed_form=None, table_rtol=None)
    system = replace(system, initial_state=InitialState(covariance=[[0.3]]))
    shifted = system.propagators(t_max=origin + 6., **settings)
    unshifted = replace(system, t_min=0.).propagators(t_max=6., **settings)
    np.testing.assert_allclose(
        shifted.cache.C_value(0., origin + 5.5, 0., origin + .5),
        unshifted.cache.C_value(0., 5.5, 0., .5), atol=2e-14, rtol=0.,
    )


def test_panel_recursion_rejects_an_unresolved_physical_callback_clock():
    origin = float(2**51)
    grid = origin + np.arange(7.)
    model = replace(
        _ou_system().build_propagator_model(), t_min=origin,
        R_time=lambda t, u: np.exp(-(t - u)),
    )
    # The private comparison path can use a physical-clock callback. It
    # cannot move its evaluation points to a different time origin.
    with pytest.raises(ValueError, match="cannot resolve quadrature nodes"):
        panel_recursion_grid(model, grid, 0., 0., sub=2)


def test_panel_recursion_keeps_amplitude_through_a_wide_colored_tail():
    amplitude, late, early = 1e50, 800., 2.
    model = _ou_system(gamma=3., lam=amplitude, sigma_t=1.).build_propagator_model()
    grid = np.linspace(0., late, 401)
    value = panel_recursion_grid(model, grid, 0., 0.)[-1, 1, 0, 0]
    # Exact OU integral at this gap. Terms decaying at 3*(late-early)
    # round to zero even after restoring the physical amplitude.
    expected = np.exp(np.log(amplitude) - (late - early)) * -np.expm1(-8.) / 8.
    assert value == pytest.approx(expected, rel=2e-13, abs=0.)


def test_panel_recursion_handles_zeros_and_checks_the_requested_horizon():
    # At integer periods the quadrature sums cancel to zero, so convergence
    # must be assessed with a physically scaled rounding allowance.
    source = _ou_system(gamma=0.)
    temporal = DampedCosineTemporal(lam=1., sigma_t=np.inf, omega=2 * np.pi)
    oscillatory = replace(source, noise=replace(
        source.noise, kappa2=replace(source.noise.kappa2, temporal=temporal),
    ))
    settings = dict(t_max=10., n_grid_t=11, c_closed_form=None,
                    c_method="panel_recursion", table_rtol=None)
    table = oscillatory.propagators(**settings)
    assert table.cache.C_value(0., 10., 0., 10.).item() == pytest.approx(0., abs=1e-13)

    drift = DiagonalA(lambda t: .8 if t < 50 else 1e5, t_max_cache=100, n_grid_cache=1001)
    short = replace(source, linear=drift).propagators(**dict(settings, t_max=1., n_grid_t=5))
    want = builtin_closed_form_for(_ou_system(gamma=.8))(0., 1., 0., 1.)
    assert short.cache.C_value(0., 1., 0., 1.).item() == pytest.approx(want.item(), abs=1e-13)

    with pytest.raises(ValueError, match="nonnegative damping"):
        _ou_system(gamma=-390., lam=np.nextafter(0., 1.)).propagators(**settings)


def test_panel_recursion_preserves_an_overridden_covariance_driver():
    class CustomDriver(PropagatorCache):
        def _C_driver_value_direct(self, x1, t1, x2, t2, method=None, n_gauss=None):
            return np.array([[t1 * t2]])

    model = _ou_system(sigma2=ConstantImpulse(0.1)).build_propagator_model()
    table = CustomDriver(model, c_method="panel_recursion", table_rtol=None, homogeneity="translation")
    table.precompute_C_table_translation(t_max=2., n_grid_t=5)
    assert table.C_value(0., 1., .5, 1.5).item() == pytest.approx(1.5, abs=1e-12)



def test_panel_recursion_rejects_nonfinite_spline_extension():
    system = replace(_ou_system(gamma=0., lam=0.),
                     initial_state=InitialState(covariance=[[1e305]]))
    props = system.propagators(
        t_max=1., n_grid_t=240, c_closed_form=None, table_rtol=None, c_method="panel_recursion",
    )
    with pytest.raises(ValueError, match="interpolation extension is nonfinite"):
        props.cache.C_value(0., 1., 0., 1.)

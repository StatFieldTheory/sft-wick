"""A marked scalar node includes its full time-volume measure before rounding."""

import numpy as np
import pytest

import sft_wick as sw


def _damping_gradient(method, q_power, time_power, sites, integrated=()):
    q, horizon = 2.0**q_power, 2.0**time_power
    noise = sw.GaussianNoise(
        sw.SeparableTranslation(sw.ExponentialTemporal(0, 1), sw.GaussianSpatial(1)),
        sw.ConstantImpulse([[q]]),
    )
    system = sw.System(sw.FieldSpec("f", 1), sw.DiagonalA([0.0]), noise)

    def covariance(x, t, y, s):
        return np.array([[q * min(t, s)]])

    cache = system.propagators(t_max=horizon, c_closed_form=covariance, c_closed_form_only=True,
                               diag_C=False, progress=False)
    sensitivity = system.sensitivity(
        tuple(f"f({s})" for s in sites), {"g": ("gamma", 0)}, orders=0,
        propagators=cache, positions=dict.fromkeys(sites, 0.0), t_final=horizon,
        method=method, n_samples=8, seed=17, n_gauss=2, integrate_over=list(integrated),
    )
    return sensitivity.gradient["g"]


@pytest.mark.parametrize("method", ["qmc_scalar", "nquad"])
def test_six_point_damping_gradient_combines_field_and_time_units(method):
    # d/dgamma E[X(T)^6] = -45 q^3 T^4 for free Brownian noise of strength q.
    expected = (_damping_gradient("qmc_vectorized", 0, 0, "abcdef")
                if method == "qmc_scalar" else -45.0)
    for q_power, time_power in ((0, 0), (700, -300), (-700, 300)):
        actual = _damping_gradient(method, q_power, time_power, "abcdef")
        assert np.ldexp(actual, -3*q_power - 4*time_power) == expected


@pytest.mark.parametrize("method", ["qmc_scalar", "qmc_vectorized", "gauss_legendre"])
def test_swept_nodes_use_the_product_of_all_causal_widths(method):
    # Integrating both free times adds two dimensions to the marked time.
    # The Jacobian can lie outside binary64 even when covariance and the
    # final integral of -q*t*s are both representable.
    expected = _damping_gradient(method, 0, 0, "ab", "ab")
    for q_power, time_power in ((650, -365), (-600, 347)):
        actual = _damping_gradient(method, q_power, time_power, "ab", "ab")
        assert np.ldexp(actual, -q_power - 4*time_power) == pytest.approx(expected, rel=1e-14, abs=0.)


@pytest.mark.parametrize("power", [511., 511.75, 512., 513.])
@pytest.mark.parametrize("method", ["gauss_legendre", "exact", "nquad"])
def test_gradient_near_the_largest_float_survives_a_larger_unit_cube_integrand(method, power):
    # dx = (b x + f) dt gives d<x(T)>/db = f T^2/2 at b = 0. On the unit cube
    # the integrand peaks at T^2, above the float range from T = 2^511.5.
    noise = sw.GaussianNoise(sw.SeparableTranslation(sw.ExponentialTemporal(0., 1.),
                                                     sw.GaussianSpatial(1.)),
                             sw.ConstantImpulse(np.eye(1)))
    drift = sw.LocalVertex("B", [[1.]])
    system = sw.System(sw.FieldSpec("f", 1), sw.DiagonalA([0.]), noise,
                       vertices=(drift, sw.LocalVertex("F", [1.])))
    end = 2.**power
    p = system.propagators(t_max=end, c_closed_form_only=True, diag_C=False, progress=False)
    def gradient():
        return system.sensitivity(("f(x)",), {"b": sw.Insertion(drift, replaces="B")},
                                  propagators=p, orders=2, method=method, positions={"x": 0.},
                                  t_final=end, component_pair=(0,)).gradient["b"]
    if power > 512.5:
        with pytest.raises(ValueError, match="range"):
            gradient()
    else:
        assert gradient() == pytest.approx(2.**(2*power - 1), rel=1e-12, abs=0.)


@pytest.mark.parametrize("method", ["gauss_legendre", "exact",
                                    pytest.param("nquad", marks=pytest.mark.heavy)])
def test_representable_gradient_of_huge_couplings_over_a_tiny_window(method):
    # f T^2/2 = 2^1023 from couplings of 2^1000 and T = 2^-488. A rescaled
    # measure of 2^-976 must not underflow before it meets the sample.
    noise = sw.GaussianNoise(sw.SeparableTranslation(sw.ExponentialTemporal(0., 1.),
                                                     sw.GaussianSpatial(1.)),
                             sw.ConstantImpulse(np.eye(1)))
    drift = sw.LocalVertex("B", [[2.**1000]])
    system = sw.System(sw.FieldSpec("f", 1), sw.DiagonalA([0.]), noise,
                       vertices=(drift, sw.LocalVertex("F", [2.**1000])))
    end = 2.**-488
    p = system.propagators(t_max=end, c_closed_form_only=True, diag_C=False, progress=False)
    result = system.sensitivity(("f(x)",), {"b": sw.Insertion(drift, replaces="B")}, propagators=p,
                                orders=2, method=method, positions={"x": 0.}, t_final=end,
                                component_pair=(0,))
    assert result.gradient["b"] == pytest.approx(2.**1023, rel=1e-12, abs=0.)


@pytest.mark.parametrize("method", ["gauss_legendre", "exact", "nquad"])
@pytest.mark.parametrize("coupling, force, end", [(2.**600, 2.**600, 1.), (2.**1000, 2.**1000, 2.**-401)])
def test_gradient_above_the_float_range_from_large_couplings_is_refused(method, coupling, force, end):
    # The same f T^2/2 with a moderate or tiny time window. No rescaling
    # of the samples may turn the unrepresentable gradient into zero.
    noise = sw.GaussianNoise(sw.SeparableTranslation(sw.ExponentialTemporal(0., 1.),
                                                     sw.GaussianSpatial(1.)),
                             sw.ConstantImpulse(np.eye(1)))
    drift = sw.LocalVertex("B", [[coupling]])
    system = sw.System(sw.FieldSpec("f", 1), sw.DiagonalA([0.]), noise,
                       vertices=(drift, sw.LocalVertex("F", [force])))
    p = system.propagators(t_max=end, c_closed_form_only=True, diag_C=False, progress=False)
    with pytest.raises(ValueError, match="range"):
        system.sensitivity(("f(x)",), {"b": sw.Insertion(drift, replaces="B")}, propagators=p,
                           orders=2, method=method, positions={"x": 0.}, t_final=end,
                           component_pair=(0,))

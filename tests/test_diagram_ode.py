"""Independent finite-time checks for the local second-order diagram ODE."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from math import exp, log

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.interpolate import BSpline

from sft_wick import (
    ConstantImpulse,
    DiagonalA,
    ExponentialTemporal,
    FieldSpec,
    GaussianNoise,
    GaussianSpatial,
    LocalVertex,
    SeparableTranslation,
    System,
)
from sft_wick.ext.diagram_ode import solve_diagram_curve


def _system(*, gamma, strength=0.4, sigma_t=0.37, white=0.2, coupling=0.35):
    return System(
        field=FieldSpec("phi", np.size(gamma)),
        linear=DiagonalA(gamma),
        vertices=(LocalVertex("F", np.asarray(coupling).reshape((np.size(gamma),) * 3)),),
        noise=GaussianNoise(
            SeparableTranslation(ExponentialTemporal(strength, sigma_t), GaussianSpatial(1.)),
            ConstantImpulse(white),
        ),
        t_min=.5,
    )


def test_diagram_ode_matches_ordered_quadrature_per_class():
    coupling = [[[.35, -.20], [.15, .40]], [[-.30, .25], [.45, -.10]]]
    model = _system(gamma=[.8, 1.3], white=np.diag([.2, .05]), coupling=coupling)
    expansion = model.expand(["phi_a(x)", "phi_b(y)"], orders=[2])
    positions = {"x": 0., "y": .7}
    pair = (0, 1)
    times = np.array([[1.5, 1.2], [1.5, 1.5], [.5, 1.5], [1.3, 1.5], [.5, .5]])
    got = solve_diagram_curve(expansion, times, positions=positions, component_pair=pair)
    props = model.propagators(t_max=1.5)
    expected = []
    for earlier, later in times:
        result = expansion.evaluate(
            props, positions=positions, component_pair=pair, t_final=max(earlier, later),
            external_times={"x": earlier, "y": later}, method="gauss_legendre", n_gauss=32,
        )
        expected.append([row["value"] for row in result.per_diagram])
    assert got.shape == (5, 6)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)
    for line in ("R", "C"):
        wrong = model.expand(["phi_a(x)", "phi_b(y)"], orders=[2], **{f"iso_{line}": True})
        with pytest.raises(ValueError, match=f"dropped component labels from a nonisotropic {line} line"):
            solve_diagram_curve(wrong, times, positions=positions, component_pair=pair)


def test_diagram_ode_white_noise_matches_a_two_time_ito_polynomial():
    # For dX = ε F X² dt + sqrt(S) dW and zero initial field,
    # d<X²>/dt = S + 2εF<X³>. The mixed moment is found by holding
    # X(s) fixed and applying the same generator to X(s+lag)².
    f, s = .35, .2
    model = _system(gamma=0., strength=0., white=s, coupling=f)
    expansion = model.expand(["phi(x)", "phi(y)"], orders=[2])
    times = np.array([[1., 1.6], [1.6, 1.], [1.6, 1.6]])
    elapsed = np.min(times, axis=1) - model.t_min
    lag = np.abs(times[:, 1] - times[:, 0])
    want = f**2 * s**2 * elapsed * (
        1.75 * elapsed**3 + 3.5 * elapsed**2 * lag
        + 3.25 * elapsed * lag**2 + lag**3
    )
    got = solve_diagram_curve(expansion, times, positions={"x": 0., "y": 0.})
    np.testing.assert_allclose(got.sum(axis=1), want, rtol=0, atol=1e-12)


@pytest.mark.parametrize("slope", [0., 4e-4])
def test_diagram_ode_restores_deep_connected_tails_after_amplitude_scaling(slope):
    f, q = 1e100, 1e50
    model = replace(
        _system(gamma=1., strength=0., white=q, coupling=f),
        t_min=0.,
    )
    if slope:
        model = replace(model, linear=DiagonalA(
            lambda t: 1. + slope * t, t_min_cache=0., t_max_cache=1000., n_grid_cache=65,
        ))
    expansion = model.expand(["phi(x)", "phi(y)"], orders=[2], target="connected")
    positions = {"x": 0., "y": 0.}

    def primitive(t):
        return t * (1 + .5 * slope * t)

    @lru_cache
    def variance(t):
        return quad(lambda s: exp(-2 * (primitive(t) - primitive(s))), 0., t)[0]

    def expected(late):
        # The first connected term is Cov(X1(1), X1(late)). The two
        # triangles of Cov(X0(u)^2, X0(v)^2) use either V(v)^2 or V(u)^2.
        # Remove exp(-[A(late)-A(1)]) before independently integrating them.
        def inner(u):
            a = primitive(u)
            before = quad(lambda v: exp(-3 * (a - primitive(v))) * variance(v)**2, 0., u)[0]
            after = variance(u)**2 * quad(lambda v: exp(a - primitive(v)), u, late)[0]
            return exp(-2 * (primitive(1.) - a)) * (before + after)

        attenuation = exp(2 * (log(f) + log(q)) - primitive(late) + primitive(1.))
        return 2 * attenuation * quad(inner, 0., 1.)[0]

    alone = solve_diagram_curve(expansion, [[1., 500.]], positions=positions)
    mixed = solve_diagram_curve(
        expansion, [[1000., 1.], [1., 3.], [1., 500.]], positions=positions,
    )
    np.testing.assert_allclose(mixed[-1], alone[0], rtol=3e-9, atol=0.)
    np.testing.assert_allclose(mixed[[0, 2], 0], [expected(1000.), expected(500.)], rtol=3e-9, atol=0.)
    assert np.all(mixed > 0.)


@pytest.mark.parametrize(("f", "q"), [
    (1e-161, 1e161), (1e-162, 1e162), (1e162, 1e-162), (1e162, 0.), (0., 1e162),
])
def test_diagram_ode_balances_vertex_and_white_noise_amplitudes(f, q):
    # At ages (1/2, 1), integrate Wick pairings with C(s,t) = Q min(s,t).
    # The two X1-X1 terms are followed by the two X2-X0 terms at each end.
    # Every term carries (FQ)^2, even when F*F or Q*Q is unrepresentable.
    forward = np.array([1/16, 1/16, 1/64, 1/48, 31/192, 13/48])
    expected = (f*q)**2 * np.array([forward, forward[[0, 1, 4, 5, 2, 3]], np.zeros(6)])
    model = _system(gamma=0., strength=0., white=q, coupling=f)
    expansion = model.expand(["phi(x)", "phi(y)"], orders=[2])
    got = solve_diagram_curve(
        expansion, [[1., 1.5], [1.5, 1.], [.5, 1.5]], positions={"x": 0., "y": 0.},
    )
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=0.)


@pytest.mark.skipif(np.finfo(np.longdouble).maxexp <= np.finfo(float).maxexp,
                    reason="the platform has no wider floating-point exponent")
def test_diagram_ode_balances_extended_precision_vertex_before_rounding():
    time_unit = 2.**-850
    coupling = np.ldexp(np.longdouble(1.), 1330)
    noise = 2.**370
    model = replace(_system(gamma=0., strength=0., white=noise, coupling=coupling), t_min=0.)
    expansion = model.expand(["phi(x)", "phi(y)"], orders=[2])
    got = solve_diagram_curve(
        expansion, time_unit*np.array([[.5, 1.]]), positions={"x": 0., "y": 0.},
    )
    # (FQ T²)² = 1 for the white-noise Wick coefficients in these units.
    expected = np.array([[1/16, 1/16, 1/64, 1/48, 31/192, 13/48]])
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=0.)


def test_diagram_ode_balances_signed_mixed_vertices_per_component():
    # Two independent Brownian components, each with a net drift of
    # (F+G)X². Their units differ in opposite directions.
    f = np.zeros((2, 2, 2))
    f[0, 0, 0], f[1, 1, 1] = .75e162, .75e-162
    q = np.diag([1e-162, 1e162])
    model = replace(
        _system(gamma=[0., 0.], strength=0., white=q, coupling=f),
        vertices=(LocalVertex("F", f), LocalVertex("G", -f / 3.)),
    )
    expansion = model.expand(["phi_a(x)", "phi_b(y)"], orders=[2], routing="multiplicity")
    for component in (0, 1):
        got = solve_diagram_curve(
            expansion, [[1., 1.5]], positions={"x": 0., "y": 0.},
            component_pair=(component, component),
        )
        # Apply the Brownian generator at the two marks with (F+G)Q=1/2.
        np.testing.assert_allclose(got.sum(), 19 / 128, rtol=1e-10, atol=0.)
        assert got.min() < 0 < got.max()


def test_diagram_ode_zero_vertex_does_not_require_covariance_evaluation():
    model = _system(gamma=0., strength=1e-308, sigma_t=1., white=1e308, coupling=0.)
    expansion = model.expand(["phi(x)", "phi(y)"], orders=[2])
    for x, y in ((0., 0.), (-1e308, 1e308)):
        got = solve_diagram_curve(
            expansion, [[1., 1.5], [1.5, 1.]], positions={"x": x, "y": y},
        )
        np.testing.assert_array_equal(got, 0.)


def test_diagram_ode_bounds_its_explicit_solver_and_rejects_unsupported_noise():
    model = _system(gamma=0., sigma_t=1e-9)
    expansion = model.expand(["phi(x)", "phi(y)"], orders=[2])
    times = [[1., 1.1]]
    positions = {"x": 0., "y": .7}
    with pytest.raises(ValueError, match="explicit step budget"):
        solve_diagram_curve(expansion, times, positions=positions)
    for dtype in (complex, object):
        invalid_times = np.array([[np.complex128(1.+1j), 1.1]], dtype=dtype)
        with pytest.raises(ValueError, match="observation times must be real"):
            solve_diagram_curve(expansion, invalid_times, positions=positions)

    for option in ("rtol", "atol"):
        with pytest.raises(ValueError, match="tolerances must be real"):
            solve_diagram_curve(expansion, times, positions=positions,
                                **{option: np.complex128(1e-4 + 1j)})

    from sft_wick import GaussianTemporal

    kernel = replace(model.noise.kappa2, temporal=GaussianTemporal(.4, .37))
    gaussian_model = replace(model, noise=replace(model.noise, kappa2=kernel))
    gaussian = gaussian_model.expand(["phi(x)", "phi(y)"], orders=[2])
    with pytest.raises(ValueError, match="separable OU"):
        solve_diagram_curve(gaussian, times, positions=positions)

    # The native rate spline contains a compact excursion far shorter
    # than an adaptive step in the constant background alone.
    mesh = np.linspace(.5, 2.5, 4001)
    support = mesh[1500:1505]
    pulse = BSpline.basis_element(support, extrapolate=False)

    def rate(t):
        return [.8 + (1500. * float(pulse(t)) if support[0] <= t <= support[-1] else 0.)]

    native = _system(gamma=.8)
    localized = replace(native, linear=DiagonalA(
        rate, t_min_cache=.5, t_max_cache=2.5, n_grid_cache=4001,
    )).expand(["phi(x)", "phi(y)"], orders=[2])
    with pytest.raises(ValueError, match="cannot resolve the rate spline"):
        solve_diagram_curve(localized, [[1.6, 2.], [2., 2.1]], positions=positions)


@pytest.mark.parametrize("scale", [1e-4, 1e-140])
def test_diagram_ode_is_invariant_to_field_units_even_with_an_inactive_component(scale):
    times = [[.6, 1.7], [2., 3.], [12., 12.], [40., 41.]]
    positions = {"x": 0., "y": .2}

    def solve(model):
        obs = ["phi(x)", "phi(y)"] if model.n_components == 1 else ["phi_a(x)", "phi_b(y)"]
        return solve_diagram_curve(model.expand(obs, orders=[2]), times, positions=positions)

    scalar = _system(gamma=.8)
    tiny_scalar = _system(gamma=.8, strength=.4 * scale**2, white=.2 * scale**2,
                          coupling=.35 / scale)
    np.testing.assert_allclose(solve(tiny_scalar) / scale**2, solve(scalar), atol=1e-10, rtol=0)

    coupling = np.zeros((2, 2, 2))
    coupling[0, 0, 0] = .35
    active = _system(gamma=[.8, .8], strength=0., white=np.diag([.2, .2]), coupling=coupling)
    tiny_active = _system(gamma=[.8, .8], strength=0., white=np.diag([.2 * scale**2, .2]),
                          coupling=coupling / scale)
    np.testing.assert_allclose(solve(tiny_active) / scale**2, solve(active), atol=1e-10, rtol=0)


@pytest.mark.parametrize("time_unit", [1e-140, 1e-5, 1., 1e140])
def test_diagram_ode_time_units_match_independent_scalar_wick_convolutions(time_unit):
    model = replace(
        _system(gamma=.8 / time_unit, strength=.4 / time_unit**2, sigma_t=.37 * time_unit,
                white=.2 / time_unit, coupling=.35 / time_unit),
        t_min=.32 * time_unit,
    )
    times = time_unit * np.array([[.41, 1.2], [2., 1.6], [.7, .7], [6., 5.]])
    positions = {"x": 0., "y": .81 / 1.1}
    # Direct split GL48 of the finite-start OU and white convolutions
    # inserted into the Wick contractions of X1=F∫R X0² and X2=2F∫R X0 X1.
    expected = [
        [6.98202575132986e-6, 1.39877671612333e-6, 6.83539670233908e-8,
         9.29747838213514e-8, 7.54446004081152e-5, 1.57641684124636e-4],
        [2.39835440287849e-3, 2.07855147856386e-3, 3.29672380304223e-3,
         4.58574702368077e-3, 1.29928257176692e-3, 1.61020590737158e-3],
        [2.76099735343163e-5, 3.31187771977253e-5, 2.70229332564640e-5,
         3.78602424137231e-5, 2.70229332564640e-5, 3.78602424137231e-5],
        [1.26635566994666e-2, 5.86489053356373e-3, 1.45076870484002e-2,
         1.57089574192984e-2, 5.70003807466390e-3, 4.58320437283680e-3],
    ]
    expansion = model.expand(["phi(x)", "phi(y)"], orders=[2])
    got = solve_diagram_curve(expansion, times, positions=positions)
    np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("isotropic", [False, True])
def test_diagram_ode_time_units_preserve_native_time_dependent_rates(isotropic):
    coupling = np.array([[[.35, -.20], [.15, .40]], [[-.30, .25], [.45, -.10]]])
    rates = np.array([.8, 1.3])
    drift_change = np.array([.25, .18])
    times = np.array([[.5, .5], [.6, 1.2], [2., 1.6], [.7, .7], [6., 5.], [7., 7.]])
    positions = {"x": 0., "y": .81}

    def solve(time_unit, *, scalar_rate=False):
        model = _system(gamma=rates, strength=.4 / time_unit**2, sigma_t=.37 * time_unit,
                        white=np.diag([.2, .07]) / time_unit, coupling=coupling / time_unit)

        def gamma(t):
            values = (rates + drift_change * np.exp(-.3 * (t / time_unit))) / time_unit
            if not isotropic:
                return values
            return values[0] if scalar_rate else np.full(2, values[0])

        linear = DiagonalA(
            gamma,
            t_min_cache=.5 * time_unit, t_max_cache=8. * time_unit, n_grid_cache=201,
        )
        model = replace(model, linear=linear, t_min=.5 * time_unit)
        expansion = model.expand(["phi_a(x)", "phi_b(y)"], orders=[2])
        return solve_diagram_curve(expansion, times * time_unit, positions=positions, component_pair=(0, 1))

    reference = solve(1.)
    assert np.max(np.abs(reference[1:])) > 1e-3
    np.testing.assert_array_equal(reference[0], 0.)
    for time_unit in (1e-140, 1e-5, 1e140):
        np.testing.assert_allclose(solve(time_unit, scalar_rate=isotropic), reference, atol=1e-12, rtol=0)


def test_diagram_ode_broadcasts_isotropic_static_rates():
    coupling = np.zeros((2, 2, 2))
    coupling[1, 1, 1] = .35
    model = _system(gamma=[.8, .8], coupling=coupling)
    times = [[1.6, 2.], [1.9, 1.5]]
    positions = {"x": 0., "y": .7}

    def solve(gamma):
        expansion = replace(model, linear=DiagonalA(gamma)).expand(["phi_a(x)", "phi_b(y)"], orders=[2])
        return solve_diagram_curve(expansion, times, positions=positions, component_pair=(1, 1))

    expected = solve(.8)
    assert np.all(expected > 0.)
    np.testing.assert_array_equal(solve([.8, .8, .8]), expected)


def test_diagram_ode_resolves_small_pure_ou_classes_at_unequal_times():
    model = replace(_system(gamma=.8, white=0.), t_min=0.)
    expansion = model.expand(["phi(x)", "phi(y)"], orders=[2])
    pairs = [[5., 1e-9], [5., 1e-12], [1e-9, 5.], [1e-12, 5.], [5., 5.]]
    # Direct Wick pairing with split GL48/64 of the finite-start OU
    # convolution. Reversing time labels exchanges the two X2 branches.
    forward = np.array([
        [2.77785655718947e-30, 2.70694356597813e-32, 3.66124066943185e-13,
         9.19855013286529e-13, 1.91809370004554e-50, 3.83618739836307e-50],
        [2.77785656128459e-39, 2.70694356265996e-41, 3.66124066595220e-16,
         9.19855012412299e-16, 1.91809370113828e-65, 3.83618740227483e-65],
    ])
    expected = np.concatenate((forward, forward[:, [0, 1, 4, 5, 2, 3]]))
    got = solve_diagram_curve(expansion, pairs, positions={"x": 0., "y": .81 / 1.1})
    np.testing.assert_allclose(got[:4], expected, rtol=1e-10, atol=0.)


def test_diagram_ode_resolves_short_and_long_observations_on_one_curve():
    # The exact white-noise Itô polynomial used above resolves both scales.
    amplitude = 1e25
    model = replace(_system(gamma=0., strength=0., white=1., coupling=amplitude), t_min=0.)
    expansion = model.expand(["phi(x)", "phi(y)"], orders=[2])
    times = np.array([[1e-12, 1e-12], [1e-12, 2e-12], [2e-12, 1e-12], [10., 10.], [10., 11.]])
    elapsed = np.min(times, axis=1)
    lag = np.abs(times[:, 1] - times[:, 0])
    want = amplitude**2 * elapsed * (
        1.75 * elapsed**3 + 3.5 * elapsed**2 * lag
        + 3.25 * elapsed * lag**2 + lag**3
    )
    positions = {"x": 0., "y": 0.}
    got = solve_diagram_curve(expansion, times, positions=positions)
    np.testing.assert_allclose(got.sum(axis=1), want, rtol=1e-11, atol=0.)
    with pytest.raises(ValueError, match="observation times span too many scales"):
        solve_diagram_curve(expansion, [[1e-90, 1e-90], [10., 10.]], positions=positions)

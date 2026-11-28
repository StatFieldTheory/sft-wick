"""Independent finite-time checks for the local second-order diagram ODE."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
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


def test_diagram_ode_bounds_its_explicit_solver_and_rejects_unsupported_noise():
    model = _system(gamma=0., sigma_t=1e-9)
    expansion = model.expand(["phi(x)", "phi(y)"], orders=[2])
    times = [[1., 1.1]]
    positions = {"x": 0., "y": .7}
    with pytest.raises(ValueError, match="explicit step budget"):
        solve_diagram_curve(expansion, times, positions=positions)
    with pytest.raises(ValueError, match="observation times must be real"):
        solve_diagram_curve(expansion, np.array([[1.+1j, 1.1]]), positions=positions)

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

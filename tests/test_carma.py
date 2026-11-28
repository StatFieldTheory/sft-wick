"""Positive spectral compression and independent two-time covariance checks."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pytest

from sft_wick import (
    ConstantImpulse,
    DampedCosineTemporal,
    DiagonalA,
    ExponentialTemporal,
    FieldSpec,
    GaussianNoise,
    GaussianSpatial,
    GaussianTemporal,
    LocalVertex,
    Matern32Temporal,
    SeparableTranslation,
    System,
)
from sft_wick._core.stationary_c import gaussian_phi
from sft_wick.evaluate import _probe_diagonal_cusp
from sft_wick.ext.carma import compress_spectrum, compress_temporal

_REFERENCE = Path(__file__).resolve().parents[1] / "examples" / "reference"
sys.path.insert(0, str(_REFERENCE))
import hormander_moments as hm  # noqa: E402
import ito_moments as im  # noqa: E402


@pytest.mark.parametrize(
    "original",
    [Matern32Temporal(lam=.8, sigma_t=.6), DampedCosineTemporal(lam=.8, sigma_t=.6, omega=3.1)],
)
def test_native_carma_recovers_stationary_kernel_and_drift(original):
    compressed = compress_temporal(original, max_modes=2)
    assert compressed.n_modes == 2
    times = np.r_[0., np.geomspace(2e-8, 30., 110)]
    np.testing.assert_allclose(compressed(times), [original(t) for t in times], rtol=0, atol=1e-12)
    a, b, h, p = compressed.state_space()
    np.testing.assert_allclose(a @ p + p @ a.T, -np.outer(b, b), rtol=0, atol=1e-12)
    assert (h @ p @ h) == pytest.approx(original(0), rel=0, abs=1e-12)

    frequency = np.linspace(0, 45, 500)
    is_matern = type(original) is Matern32Temporal
    if is_matern:
        rate = np.sqrt(3)/original.sigma_t
        density = 4*original.lam*rate**3/(frequency**2+rate**2)**2
    else:
        rate, omega = 1/original.sigma_t, original.omega
        density = original.lam*rate * (1/(rate**2 + (frequency-omega)**2)
                                       + 1/(rate**2 + (frequency+omega)**2))
    fitted = compress_spectrum(frequency, density, scale=2., max_modes=4, zero_cusp=is_matern)
    assert fitted.n_modes == 2
    np.testing.assert_allclose(fitted.spectrum(frequency), density, rtol=0, atol=1e-12)
    np.testing.assert_allclose(fitted(times), [original(t) for t in times], rtol=0, atol=1e-12)


def test_gaussian_certificate_and_finite_start_covariance():
    sigma = .45
    compressed = compress_temporal(GaussianTemporal(lam=1., sigma_t=sigma), max_modes=12)
    assert compressed.n_modes <= 12
    assert 0 < compressed.eps_sup <= 1e-8
    lags = np.r_[0., np.geomspace(1e-10, 30., 1200)]
    error = np.max(abs(compressed(lags) - np.exp(-.5*(lags/sigma)**2)))
    assert error <= compressed.eps_sup
    assert compressed.odd_derivative_jumps()[0] == 0
    assert compressed.odd_derivative_jumps()[1] != 0

    gamma = np.array([.8, 1.3])
    left = np.geomspace(1e-6, 50., 31)
    right = np.roll(left, 13)
    spatial = GaussianSpatial(.9)
    covariance = compressed.covariance(gamma, spatial, t_min=.5)
    got = covariance(0., left+.5, .6, right+.5)
    analytical = spatial(.6)*gaussian_phi(gamma, gamma, sigma, left[:, None], right[:, None])
    np.testing.assert_allclose(np.diagonal(got, axis1=-2, axis2=-1), analytical, rtol=0, atol=1e-8)
    with pytest.raises(ValueError, match="tolerance"):
        compress_temporal(GaussianTemporal(1., .45), max_modes=3, tol=1e-8)


def _sampled_gaussian(*, zero_cusp):
    frequency = np.linspace(0, 24, 400)
    density = np.sqrt(2*np.pi)*.45*np.exp(-.5*(frequency*.45)**2)
    return compress_spectrum(
        frequency, density, scale=np.sqrt(12)/.45, max_modes=4, zero_cusp=zero_cusp,
    )


def test_unconstrained_fit_leaves_a_first_derivative_jump():
    constrained = _sampled_gaussian(zero_cusp=True)
    unconstrained = _sampled_gaussian(zero_cusp=False)

    def check(kernel):
        system = System(
            field=FieldSpec("phi"), linear=DiagonalA(.8),
            noise=GaussianNoise(SeparableTranslation(kernel, GaussianSpatial(.9))),
        )
        return _probe_diagonal_cusp(system.build_propagator_model(), (0., .5))

    assert check(unconstrained)
    assert not check(constrained)
    assert abs(unconstrained.odd_derivative_jumps()[0]) > .01
    assert constrained.eps_sup is None

    def c_jump(kernel):
        covariance = kernel.covariance(.8, GaussianSpatial(.9), t_min=.5)

        def third(step):
            lag = np.arange(4)*step
            values = covariance(0., 2.+lag/2, 0., 2.-lag/2)[:, 0, 0]
            return values @ np.array([-1., 3., -3., 1.]) / step**3

        return 2*(2*third(.0005) - third(.001))

    assert c_jump(unconstrained) == pytest.approx(-unconstrained.odd_derivative_jumps()[0], abs=.001)
    assert abs(c_jump(constrained)) < .001


def _hierarchy_two_time(a, b, h, noise_initial, gamma, white, coupling, separation, t1, t2):
    """Independent monomial generator for the same compressed physical input."""
    n, k, points = len(gamma), len(b), 2
    d = n * points * (k+1)
    phi = {(i, q): i*points + q for i in range(n) for q in range(points)}
    eta = {key: slice(n*points+offset*k, n*points+(offset+1)*k)
           for key, offset in phi.items()}
    drift = np.zeros((d, d))
    diffusion = np.zeros((d, d))
    initial = np.zeros((d, d))
    nonlinear = np.zeros((d, d, d))
    for (i, q), p in phi.items():
        block = eta[i, q]
        drift[p, p] = -gamma[i]
        drift[p, block] = h
        drift[block, block] = a
        for j in range(n):
            for m in range(n):
                nonlinear[p, phi[j, q], phi[m, q]] = coupling[i, j, m]
        for r in range(points):
            other = eta[i, r]
            spatial = 1. if q == r else separation
            diffusion[block, other] = spatial * np.outer(b, b)
            initial[block, other] = spatial * noise_initial
            for j in range(n):
                diffusion[p, phi[j, r]] = white[i, j]
    sde = im.PolySDE(D=d, n_tags=1)
    sde.add_linear_drift(drift)
    sde.add_constant_diffusion(diffusion)
    sde.add_quadratic_drift(nonlinear, (1,))

    @lru_cache(maxsize=None)
    def gaussian(legs):
        if len(legs) == 0:
            return 1.
        if len(legs) % 2:
            return 0.
        return sum(initial[legs[0], other] * gaussian(legs[1:i] + legs[i+1:])
                   for i, other in enumerate(legs[1:], start=1)
                   if initial[legs[0], other])

    def seed(alpha, tag):
        if any(tag):
            return 0.
        return gaussian(tuple(i for i, k in enumerate(alpha) for _ in range(k)))

    return hm.two_time(sde, im.unit(d, phi[0, 0]), im.unit(d, phi[1, 1]),
                       [(2,)], t1, t2, initial=seed)[(2,)]


def _four_mode_values():
    approximate = _sampled_gaussian(zero_cusp=True)
    assert approximate.n_modes == 4
    rates = (.8, 1.3)
    white = np.array([[.02, 0.], [0., .04]])
    spatial = GaussianSpatial(.9)
    tensor = np.array([[[.18, .12], [.12, .27]], [[-.14, .09], [.09, .13]]])
    t0, t1, t2 = .5, 1.14, 1.77
    system = System(
        field=FieldSpec("phi", 2), linear=DiagonalA(rates),
        vertices=[LocalVertex("F", coupling=tensor)],
        noise=GaussianNoise(SeparableTranslation(approximate, spatial), ConstantImpulse(white)),
        t_min=t0,
    )
    covariance = approximate.covariance(rates, spatial, sigma2=white, t_min=t0)
    props = system.propagators(
        t_max=t2, c_closed_form=covariance, c_closed_form_vectorized=True, progress=False,
    )
    exp = system.expand(["phi_a(x)", "phi_b(y)"], orders=[2], progress=False)
    got = exp.evaluate(
        props, positions={"x": 0., "y": .53}, t_final=t2, component_pair=(0, 1),
        external_times={"x": t1, "y": t2}, method="gauss_legendre", n_gauss=20,
    ).by_order[2]
    want = _hierarchy_two_time(*approximate.state_space(), rates, white, tensor,
                               spatial(.53), t1-t0, t2-t0)
    return got, want


def test_four_mode_two_time_order_two_against_markov_hierarchy():
    got, want = _four_mode_values()
    assert abs(want) > 1e-5
    assert got == pytest.approx(want, rel=0, abs=1e-11)


def test_sampled_carma_validates_the_final_positive_spectrum():
    frequency = np.linspace(0., 30., 401)
    density = np.sqrt(2*np.pi)*(np.exp(-frequency**2/2) + .1*np.exp(-frequency**2/200))
    tolerance = 1e-5
    fitted = compress_spectrum(frequency, density, scale=1., sample_rtol=tolerance)
    residual = np.max(abs(fitted.spectrum(frequency) - density)) / np.max(density)
    assert fitted.sample_rel_error == residual
    assert 0 <= residual <= tolerance
    assert fitted.eps_sup is None
    assert fitted.n_modes <= 12
    assert not fitted.has_diagonal_cusp

    with pytest.raises(ValueError, match="cannot meet sample_rtol"):
        compress_spectrum(frequency, density, scale=1., max_modes=2, sample_rtol=tolerance)


def test_sampled_ou_with_one_state_and_an_independent_frequency_scale():
    frequency = np.linspace(0., 30., 401)
    density = 2/(1+frequency**2)
    for scale, budget in ((.5, 1), (1., 12)):
        fitted = compress_spectrum(
            frequency, density, scale=scale, max_modes=budget, zero_cusp=False,
        )
        assert fitted.n_modes == 1
        assert fitted.sample_rel_error < 1e-13
        assert fitted.eps_sup is None
        lag = np.array([0., .5, 2.])
        np.testing.assert_allclose(fitted(lag), np.exp(-lag), rtol=1e-13, atol=0.)


def test_native_damped_cosine_retains_physical_detuning():
    width = .7
    for carrier in (999990.1/width, 1000010.1/width):
        fitted = compress_temporal(DampedCosineTemporal(lam=1., sigma_t=width, omega=carrier))
        frequency = carrier + np.array([-1.285, -.25, 0., .4, 2.])/width
        want = width/(1 + ((frequency-carrier)*width)**2) + width/(1 + ((frequency+carrier)*width)**2)
        np.testing.assert_allclose(fitted.spectrum(frequency), want, rtol=1e-13, atol=0.)
        np.testing.assert_array_equal(fitted.spectrum(-frequency), fitted.spectrum(frequency))


def test_spectral_scales_and_invalid_real_inputs():
    wide = compress_temporal(ExponentialTemporal(lam=1., sigma_t=1e308))
    bright = compress_temporal(ExponentialTemporal(lam=1e200, sigma_t=1e150))
    result = wide.spectrum(np.array([-2., 2., np.inf]))
    np.testing.assert_allclose(result, [5e-309, 5e-309, 0.], rtol=1e-13, atol=0)
    assert bright.spectrum(1.) == pytest.approx(2e50, rel=1e-13, abs=0.)

    for width in (1., .7):
        for pole in (1e20, 1e75, 1e150):
            kernel = DampedCosineTemporal(lam=1., sigma_t=width, omega=pole)
            resonant = compress_temporal(kernel)
            # The other Lorentzian is negligible at either center. The
            # physical carrier survives multiplication by a non-binary width.
            np.testing.assert_allclose(
                resonant.spectrum([-pole, pole]), [width, width], rtol=1e-13, atol=0,
            )
            assert resonant.state_space()[0][1, 0] == pole
            assert resonant(1/pole) == pytest.approx(kernel(1/pole), rel=1e-13, abs=0.)

    omega = np.linspace(0., 1., 40)
    for dtype in (complex, object):
        invalid = np.full(omega.shape, np.complex128(1 + 1j), dtype=dtype)
        with pytest.raises(ValueError, match="must be real"):
            compress_spectrum(omega, invalid, scale=1., max_modes=4)
    with pytest.raises(ValueError, match="must be real"):
        wide.covariance(.8, GaussianSpatial(.9), sigma2=1. + 1j)
    cf = wide.covariance(.8, GaussianSpatial(.9))
    with pytest.raises(ValueError, match="finite time"):
        cf(0., np.nan, 1., 2.)

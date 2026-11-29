"""Positive spectral compression and independent two-time covariance checks."""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import sys

import mpmath as mp
import numpy as np
import pytest
from scipy.integrate import quad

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
from sft_wick.ext.carma import CarmaTemporal, _Mode, compress_spectrum, compress_temporal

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


def test_stationary_carma_preserves_exact_binary_phases_and_gram_positivity():
    times = np.array([.101, .111, .198, .199])
    width, carrier = .7, 1e20
    fitted = compress_temporal(DampedCosineTemporal(1., width, carrier))
    result = fitted(np.subtract.outer(times, times))
    with mp.workdps(100):
        reference = np.array([
            [mp.exp(-abs(mp.mpf(t) - mp.mpf(s)) / mp.mpf(width))
             * mp.cos(mp.mpf(carrier) * (mp.mpf(t) - mp.mpf(s))) for s in times]
            for t in times
        ], dtype=float)
    assert np.linalg.eigvalsh(result)[0] > 0.
    np.testing.assert_allclose(result, reference, atol=2e-15, rtol=0.)

    # The input phase need not fit in binary64 for its rotation to do so.
    width, carrier, lag = 1e154, 1e154, 2e154
    fitted = compress_temporal(DampedCosineTemporal(1., width, carrier))
    with mp.workdps(750):
        expected = float(mp.exp(-mp.mpf(lag) / mp.mpf(width)) * mp.cos(mp.mpf(carrier) * mp.mpf(lag)))
    assert fitted(lag) == pytest.approx(expected, abs=0., rel=2e-15)


def test_stationary_carma_combines_amplitude_before_rounding_attenuation():
    amplitude, lag = 1e300, 800.
    fitted = compress_temporal(ExponentialTemporal(amplitude, 1.))
    with mp.workdps(100):
        expected = float(mp.mpf(amplitude) * mp.exp(-lag))
    np.testing.assert_allclose(fitted([-lag, lag]), expected, atol=0., rtol=1e-13)


def test_carma_rejects_complex_scalar_options():
    omega = np.linspace(0., 5., 41)
    density = 2 / (1 + omega**2)
    complex_option = np.complex128(1. + 2j)
    with pytest.raises(ValueError, match="frequency scale must be real"):
        compress_spectrum(omega, density, scale=complex_option, zero_cusp=False)
    with pytest.raises(ValueError, match="tol must be real"):
        compress_temporal(ExponentialTemporal(1., 1.), tol=complex_option)

    boxed = np.empty((), dtype=object)
    boxed[()] = complex_option
    with pytest.raises(ValueError, match="sample_rtol must be real"):
        compress_spectrum(omega, density, scale=1., sample_rtol=boxed, zero_cusp=False)

    fitted = compress_spectrum(omega, density, scale=np.float64(1.0), zero_cusp=False)
    with pytest.raises(ValueError, match="t_min must be real"):
        fitted.covariance(.4, GaussianSpatial(.9), t_min=complex_option)
    covariance = fitted.covariance(.4, GaussianSpatial(.9), t_min=np.float64(1.0))
    assert covariance(0., 1., 0., 2.)[0, 0] == 0.0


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


def test_sampled_repeated_pole_covariance_is_invariant_under_time_rescaling():
    w = np.linspace(0., 15., 81)
    density = (1+.005*w**2/(1+w**2))/(1+w**2)**2
    reference = compress_spectrum(w, density, scale=1., max_modes=2)
    unit = 1e150
    wide = compress_spectrum(w/unit, density*unit*1e-300, scale=1/unit, max_modes=2)
    gamma = .6
    early, late = 1e5*unit, (1e5+1.3)*unit
    gap = (late-early)/unit
    # In ordinary units e^(-gamma * early/unit) is negligible. Use the
    # independent stationary convolution of the fitted temporal kernel.
    def integrand(v):
        return np.exp(-gamma*v)*(reference(abs(gap-v)) + reference(gap+v))

    expected = (quad(integrand, 0., gap)[0] + quad(integrand, gap, np.inf)[0])/(2*gamma)
    covariance = wide.covariance(gamma/unit, GaussianSpatial(.7))
    result = covariance(0., [early, late], 0., [late, early])[:, 0, 0]
    np.testing.assert_allclose(result, expected, rtol=2e-12, atol=0.)


@pytest.mark.parametrize("amplitude,width,age,gamma", [
    (1e300, 1., 1e-170, .7),
    (1e-300, 1e300, 1e170, 1e-300),
])
def test_finite_covariance_combines_amplitude_with_unrepresentable_area(amplitude, width, age, gamma):
    covariance = compress_temporal(ExponentialTemporal(amplitude, width)).covariance(gamma, GaussianSpatial(.7))
    # The two lag/age products are negligible, so R and the unit kernel
    # equal one to binary64 precision. Combine amplitude and only one age first.
    expected = (amplitude*age)*(2*age)
    result = covariance(0., [age, 2*age, 0.], 0., [2*age, age, age])[:, 0, 0]
    np.testing.assert_allclose(result, [expected, expected, 0.], rtol=1e-13, atol=0.)


def test_finite_covariance_combines_amplitude_with_underflowed_attenuation():
    amplitude, gamma, age, gap = 1e300, .75, 3.2, 1100.
    covariance = compress_temporal(ExponentialTemporal(amplitude, 1.)).covariance(gamma, GaussianSpatial(.7))

    def early_inner(right):
        def integrand(left):
            return np.exp(-gamma*(2*age-left-right) - abs(left-right))
        return quad(integrand, 0., age, points=[right])[0]

    early_square = quad(early_inner, 0., age)[0]
    late_strip = (-np.expm1(-(1+gamma)*age)/(1+gamma))*((-np.expm1(-(1-gamma)*gap))/(1-gamma))
    expected = np.exp(np.log(amplitude)-gamma*gap)*(early_square+late_strip)
    assert covariance(0., age+gap, 0., age)[0, 0] == pytest.approx(expected, rel=2e-13, abs=0.)


def test_finite_high_q_covariance_keeps_the_oscillatory_boundary_term():
    amplitude, omega = 1e80, 1e40
    covariance = compress_temporal(DampedCosineTemporal(amplitude, 1., omega)).covariance(0., GaussianSpatial(.7))
    left = np.array([.5, 1., 2., 2., 1.])
    right = np.array([.5, 1., 2., 1., 2.])
    early, gap = np.minimum(left, right), abs(left-right)
    decay = complex(1., -omega)
    # At zero drift the integrated forcing has stationary increments.
    # Combine its equal-time variances at the two ages and their gap
    # algebraically before evaluating the oscillatory terms.
    expected = amplitude*np.real(
        2*early/decay + (1.+np.exp(-decay*gap))*np.expm1(-decay*early)/decay**2,
    )
    np.testing.assert_allclose(covariance(0., left, 0., right)[:, 0, 0], expected, rtol=2e-13, atol=0.)


def test_finite_high_q_covariance_includes_shared_drive_sine_residue():
    carrier = 2**66
    scale = float(carrier**2)
    ou_weight = Fraction(1, 2*carrier)
    modes = (
        _Mode(-1.125, 0., ou_weight),
        _Mode(-.625, carrier, Fraction(3, 4), Fraction(carrier, 4), size=2),
    )
    covariance = CarmaTemporal(modes, scale, 1.).covariance(2., GaussianSpatial(1.))
    left, right = np.array([(1.3, .4), (.91, .91), (1.7, 2e-20), (.7, .8)]).T

    with mp.workdps(140):
        # Expand h(t) in conjugate exponentials. A single driving Wiener
        # process contributes every cross product to K(z)=∫h(v+z)h(v)dv.
        poles = mp.mpc(1.125), mp.mpc(.625, -carrier), mp.mpc(.625, carrier)
        weights = mp.mpf(1)/(2*carrier), mp.mpc(.375, -.125), mp.mpc(.375, .125)
        coefficients = [
            sum(w*v/(p+q) for q, v in zip(poles, weights)) for p, w in zip(poles, weights)
        ]
        assert coefficients[1].imag != 0

        def panel(rate, end):
            return -mp.expm1(-rate*end)/rate

        def filtered(t, s, p):
            # Integrate the first source variable at a fixed right source
            # time, then integrate that result over the second source time.
            a, b = p+2, p-2
            overlap = panel(-4, s)
            return mp.exp(-2*(t+s)) * (
                (overlap-panel(b, s))/a + (overlap-mp.exp(-b*t)*panel(-a, s))/b
            )

        expected = []
        for x, y in zip(left, right):
            t, s = sorted((mp.mpf(float(x)), mp.mpf(float(y))), reverse=True)
            expected.append(float(scale * mp.re(sum(
                weight*filtered(t, s, p) for weight, p in zip(coefficients, poles)
            ))))

    observed = covariance(0., left, 0., right)[:, 0, 0]
    np.testing.assert_allclose(observed, expected, rtol=2e-12, atol=8e-14)
    np.testing.assert_array_equal(observed, covariance(0., right, 0., left)[:, 0, 0])


def test_finite_high_q_covariance_preserves_the_phase_of_binary_time_labels():
    amplitude, omega = 1e40, 1e20
    left = 1.3
    for damping, right in ((2., .4), (2., 1e-22), (omega, .4)):
        covariance = compress_temporal(DampedCosineTemporal(amplitude, 1., omega)).covariance(
            damping, GaussianSpatial(.7),
        )
        # Compute the strip and triangles separately with enough precision
        # for their cancellations. mp.mpf(float) keeps the actual labels.
        with mp.workdps(110):
            u, d = mp.mpf(right), mp.mpf(left) - mp.mpf(right)
            g, z = mp.mpf(damping), mp.mpc(1., -omega)
            a, b = g+z, 2*g
            overlap = -mp.expm1(-b*u)/b
            divided = (mp.exp(-b*u)-mp.exp(-a*u))/(a-b)
            square = (overlap-divided)/a
            strip = (mp.exp(-g*d)-mp.exp(-z*d))*overlap/(z-g)
            expected = float(amplitude*mp.re(strip + (mp.exp(-z*d)+mp.exp(-g*d))*square))
        assert covariance(0., left, 0., right)[0, 0] == pytest.approx(expected, rel=2e-13, abs=0.)


@pytest.mark.parametrize("amplitude,omega,ages", [
    (4.720746555025045e33, 3.6959913571644627, [.85, 1.7, 3.4]),
    (1e34, 11., [2671802167912483., 4980533739582191.]),
])
def test_finite_high_q_covariance_is_psd_near_full_periods(amplitude, omega, ages):
    width = 1e125
    covariance = compress_temporal(DampedCosineTemporal(amplitude, width, omega)).covariance(
        0., GaussianSpatial(.7),
    )
    n = len(ages)
    got = covariance(0., np.repeat(ages, n), 0., np.tile(ages, n))[:, 0, 0].reshape(n, n)

    def reference(left, right):
        # Integrate the stationary kernel at zero drift, combining the
        # variances at both ages and their difference before rounding.
        u, d = mp.mpf(min(left, right)), abs(mp.mpf(right) - left)
        z = mp.mpc(1/mp.mpf(width), -omega)
        return float(amplitude*mp.re(2*u/z + (1+mp.exp(-z*d))*mp.expm1(-z*u)/z**2))

    with mp.workdps(140):
        expected = np.array([[reference(left, right) for right in ages] for left in ages])
    np.testing.assert_allclose(got, expected, rtol=2e-13, atol=0.)
    assert np.linalg.eigvalsh(got)[0] >= -8*np.finfo(float).eps*np.trace(got)


def test_finite_oscillatory_recurrence_with_weak_damping_preserves_variance():
    amplitude, width, omega = 1.1404748074751897e32, 1e125, .435727136420221
    damping = 3e-18
    ages = [14.42, 28.84]
    covariance = compress_temporal(DampedCosineTemporal(amplitude, width, omega)).covariance(
        damping, GaussianSpatial(.7),
    )
    got = covariance(0., np.repeat(ages, 2), 0., np.tile(ages, 2))[:, 0, 0].reshape(2, 2)

    def reference(left, right):
        u, d = mp.mpf(min(left, right)), abs(mp.mpf(right)-left)
        g, z = mp.mpf(damping), mp.mpc(1/mp.mpf(width), -omega)
        a, b = g+z, 2*g
        overlap = -mp.expm1(-b*u)/b
        triangle = (overlap-(mp.exp(-b*u)-mp.exp(-a*u))/(a-b))/a
        strip = (mp.exp(-g*d)-mp.exp(-z*d))*overlap/(z-g)
        return float(amplitude*mp.re(strip + (mp.exp(-z*d)+mp.exp(-g*d))*triangle))

    with mp.workdps(150):
        expected = np.array([[reference(left, right) for right in ages] for left in ages])
    np.testing.assert_allclose(got, expected, rtol=2e-13, atol=0.)
    assert np.linalg.eigvalsh(got)[0] >= -8*np.finfo(float).eps*np.trace(got)

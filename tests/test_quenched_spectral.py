"""Quenched site-cubic variance against independently propagated moments."""
from pathlib import Path
import sys

import numpy as np
import pytest

from sft_wick import QuenchedSpectral, SpectralDensity

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "reference"))
import ito_moments as im  # noqa: E402


def test_orthogonal_haar_against_rotated_ito_hierarchies():
    rates = np.array([0.3, 1.8])
    cubic = np.zeros((2, 2, 2, 2))
    cubic[0, 0, 0, 0] = cubic[1, 1, 1, 1] = -1
    targets = [(mono, (k,)) for k in range(3) for mono in ((2, 0), (0, 2))]
    coefficients = np.zeros(3)
    # The eigenbasis of a real symmetric 2x2 matrix has one angle, and
    # column sign flips leave A unchanged. Trapezoidal integration is exact
    # for this finite Fourier polynomial (at most ten O entries).
    for theta in np.arange(16) * (2 * np.pi / 16):
        a, b = np.cos(theta), np.sin(theta)
        rotation = np.array([[a, -b], [b, a]])
        sde = im.PolySDE(2, 1)
        sde.add_linear_drift(-(rotation * rates) @ rotation.T)
        sde.add_constant_diffusion(1.4 * np.eye(2))
        sde.add_cubic_drift(cubic, tag=(1,))
        result = im.solve(sde, targets, [1.5])
        for (mono, (k,)), value in result.items():
            coefficients[k] += value[0] / (16 * 2)

    model = QuenchedSpectral(SpectralDensity(rates, [1, 1]), noise_D=0.7, t_min=0.5)
    for k in range(3):
        got = model.variance_coefficient(2.0, k, size=2)
        assert got == pytest.approx(coefficients[k], abs=1e-11)


def test_first_haar_correction_is_the_conditional_size_slope():
    model = QuenchedSpectral(SpectralDensity([0.0, 1.5, 2.1], [1, 1, 1]), t_min=1.0)
    for order in (1, 2):
        def finite(size):
            return model.variance_coefficient(2.7, order, size=size)

        leading = model.variance_coefficient(2.7, order)
        slope = model.variance_coefficient(2.7, order, correction=True)
        n = 12000
        # Linear extrapolation removes the leading O(1/n) bias in the slope.
        estimate = 4 * n * (finite(2 * n) - leading) - n * (finite(n) - leading)
        assert abs(slope) > 0.01
        assert estimate == pytest.approx(slope, rel=2e-6, abs=0.0)


def test_slow_mode_at_its_own_relaxation_time():
    rate = 1e-14
    model = QuenchedSpectral(SpectralDensity.delta(rate))
    want = -np.expm1(-2.0) / (2 * rate)
    assert model.variance_coefficient(1 / rate, 0) == pytest.approx(want, rel=1e-14, abs=0.0)


def test_subnormal_rate_keeps_free_diffusion_at_short_times():
    model = QuenchedSpectral(SpectralDensity.delta(np.nextafter(0.0, 1.0)))
    for t in (0.1, 0.3):
        assert model.variance_coefficient(t, 0) == pytest.approx(t, rel=1e-15, abs=0.0)


def test_quenched_model_domain():
    density = SpectralDensity.delta(0.9)
    with pytest.raises(ValueError, match="orthogonal"):
        QuenchedSpectral(density, ensemble="unitary")
    with pytest.raises(ValueError, match="multiplicities"):
        QuenchedSpectral(SpectralDensity([0.2, 1.8], [1, 1])).variance_coefficient(
            1.0, 2, size=3)
    model = QuenchedSpectral(density, t_min=0.5)
    for t, order, kwargs in (
        (0.0, 1, {}), (1.0, 3, {}), (1.0, 1, {"n_gauss": False}),
        (1.0, 2, {"size": -1}), (1.0, 0, {"size": 2, "correction": True}),
    ):
        with pytest.raises(ValueError):
            model.variance_coefficient(t, order, **kwargs)

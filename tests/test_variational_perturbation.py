"""Check optimised perturbation against Itô moments and independent dynamics."""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal

import sft_wick as sw
from sft_wick._opt import hartree_shift, select_fac, select_pms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "reference"))
import ito_moments as im  # noqa: E402

START = 0.5
POSITION = {"x": 0.0, "y": 0.0}


def _system(rates, cubic, covariance, t_max=8.0):
    return sw.System(
        field=sw.FieldSpec("phi", len(rates)),
        linear=sw.DiagonalA(rates, t_max_cache=t_max, n_grid_cache=2001),
        vertices=(sw.LocalVertex("F", cubic),),
        noise=sw.GaussianNoise(
            sw.SeparableTranslation(sw.ExponentialTemporal(0.0, 1.0), sw.GaussianSpatial(1.0)),
            sw.ConstantImpulse(covariance),
        ),
        t_min=START,
    )


def _measure(system, t, *, orders=range(4), component_pair=(0, 0),
             n_gauss=12, c_closed_form="auto", vertex_types=None):
    observable = ("phi(x)", "phi(y)") if system.n_components == 1 else ("phi_a(x)", "phi_b(y)")
    props = system.propagators(
        t_max=t, diag_C=False, c_closed_form=c_closed_form,
        c_closed_form_only=True, progress=False,
    )
    expansion = system.expand(
        observable, orders=orders, target="connected", progress=False, diag_C=False,
    )
    return expansion.evaluate(
        props, t_final=t, positions=POSITION, vertex_types=vertex_types,
        component_pair=component_pair, method="gauss_legendre", n_gauss=n_gauss,
    )


def _ito_for_shift(rates, omega, cubic, diffusion):
    dim = len(rates)
    sde = im.PolySDE(D=dim, n_tags=2)
    sde.add_linear_drift(-np.diag(np.array(rates) + omega))
    sde.add_linear_drift(np.diag(omega), tag=(1, 0))
    sde.add_cubic_drift(cubic, tag=(1, 0))
    sde.add_constant_diffusion(diffusion)
    # Unit linear drift is equivalent to differentiating the negative
    # bare damping while holding the compensating vertex fixed.
    sde.add_linear_drift(np.eye(dim), tag=(0, 1))
    return sde


@pytest.mark.parametrize("dimension", [1, 2])
def test_delta_series_through_third_order_matches_tagged_ito(dimension):
    cubic = np.zeros((dimension,) * 4)
    cubic[0, 0, 0, 0] = -0.39
    if dimension == 2:
        cubic[0, 0, 0, 1] = -0.45
        cubic[1, 1, 0, 1] = 0.15
        cubic[1, 1, 1, 1] = -0.2
        rates, omega = [0.9, 1.2], np.array([0.27, 0.51])
        diffusion = np.array([[0.5, 0.1], [0.1, 0.7]])
    else:
        rates, omega = [1.0], np.array([0.45])
        diffusion = np.array([[0.6]])
    original = _system(rates, cubic, diffusion)
    shifted = original.with_variational_shift(omega)
    assert original.linear.gamma == rates
    assert len(original.vertices) == 1
    np.testing.assert_allclose(shifted.linear.gamma, rates + omega)
    np.testing.assert_array_equal(shifted.vertices[-1].coupling, np.diag(omega))

    components = (0, dimension - 1)
    sde = _ito_for_shift(rates, omega, cubic, diffusion)
    observable = im.unit(dimension, *components)
    targets = [(observable, (order, 0)) for order in range(4)]
    expected = im.solve(sde, targets, [2.0 - START])
    result = _measure(shifted, 2.0, component_pair=components)
    np.testing.assert_allclose(
        list(result.by_order.values()), [expected[k][0] for k in targets], atol=1e-8, rtol=0.0,
    )


def test_counterterm_is_negative_damping_derivative():
    gamma, omega = 1.0, 0.45
    cubic, sigma2 = np.full((1,) * 4, -0.39), [[0.6]]
    original = _system([gamma], cubic, sigma2)
    shifted = original.with_variational_shift(omega)
    mixed = _measure(shifted, 2.0, orders=[2], vertex_types="FW_opt").total

    def pure(rate):
        system = replace(original, linear=sw.DiagonalA([rate]))
        return _measure(system, 2.0, orders=[1]).total

    h = 1e-3
    a = gamma + omega
    derivative = (pure(a - 2*h) - 8*pure(a - h) + 8*pure(a + h) - pure(a + 2*h)) / (12*h)
    assert mixed == pytest.approx(-omega * derivative, abs=1e-7, rel=0.0)

    # Full strength cancels the counterterm only if the Gaussian rate moved.
    wrong = replace(shifted, linear=original.linear)
    good_coefficient = _measure(shifted, 2.0, orders=[1]).total
    bad_coefficient = _measure(wrong, 2.0, orders=[1]).total
    assert abs(good_coefficient - bad_coefficient) > 1e-3


def test_scalar_hartree_is_time_dependent_fac():
    a, g, variance_rate = 1.0, 3.0, 0.6
    shift = hartree_shift(a, g, variance_rate, t_min=START)
    system = _system([a], np.full((1,) * 4, -g), [[variance_rate]], t_max=2.0)
    shifted = system.with_variational_shift(shift)
    independent = solve_ivp(
        lambda _, v: variance_rate - 2.0 * (a + 3.0*g*v) * v,
        (START, 2.0), [0.0], method="DOP853", rtol=1e-13, atol=1e-15, dense_output=True,
    )
    assert independent.success
    grid = np.linspace(START, 2.0, 41)
    np.testing.assert_allclose([shift(t) / (3.0*g) for t in grid],
                               independent.sol(grid)[0], atol=1e-10, rtol=0.0)

    # Evaluate C from the induced Gaussian response and the original
    # white noise, without feeding the independent Hartree ODE to Wick.
    r_time = shifted.linear.build_R_callable()
    nodes, weights = leggauss(24)

    def c_closed_form(_x, t, _y, s):
        earlier = min(t, s)
        length = earlier - START
        times = START + 0.5 * length * (nodes + 1)
        past_r = np.array([r_time(earlier, u) for u in times])
        covariance = 0.5 * length * variance_rate * r_time(max(t, s), earlier) * (weights @ past_r**2)
        return np.array([[covariance]])

    result = _measure(shifted, 2.0, orders=[0, 1], n_gauss=32, c_closed_form=c_closed_form)
    assert result.by_order[0] == pytest.approx(independent.sol(2.0)[0], abs=1e-10, rel=0.0)
    assert result.by_order[1] == pytest.approx(0.0, abs=1e-10, rel=0.0)


def _fp_variance(points, durations, g=3.0, diffusion=0.3):
    """Independent no-flux finite-volume FP, exponentially fitted face flux."""
    x, h = np.linspace(-3.0, 3.0, points, retstep=True)
    potential = (x*x/2 + g*x**4/4) / diffusion
    jump = np.diff(potential)
    to_right = (diffusion/h**2) * jump / np.expm1(jump)
    to_left = (diffusion/h**2) * -jump / np.expm1(-jump)
    diagonal = np.zeros(points)
    diagonal[:-1] -= to_right
    diagonal[1:] -= to_left
    eigenvalues, modes = eigh_tridiagonal(
        diagonal, np.sqrt(to_right * to_left),
        select="i", select_range=(points - 28, points - 1),
    )
    # The reversible generator is symmetric in Gibbs-weighted coordinates.
    projection = (x*x * np.exp(-potential/2)) @ modes
    return (projection * modes[points // 2]) @ np.exp(eigenvalues[:, None] * durations)


def test_strict_pms_and_high_coupling_fokker_planck():
    rates, omega, g, variance_rate = [1.0], np.array([0.0]), 3.0, 0.6
    times = np.array([2.0, 8.0])
    durations = times - START
    cubic, diffusion = np.full((1,)*4, -g), np.array([[variance_rate]])
    system = _system(rates, cubic, diffusion)
    fp = _fp_variance(1601, durations)
    np.testing.assert_allclose(fp, _fp_variance(801, durations), atol=1e-7, rtol=0.0)

    @lru_cache(maxsize=256)
    def coefficients_and_derivatives(shift):
        sde = _ito_for_shift(rates, omega + shift, cubic, diffusion)
        targets = [((2,), (k, 0)) for k in range(4)] + [((2,), (k, 1)) for k in (2, 3)]
        values = im.solve(sde, targets, durations)
        return np.array([values[key] for key in targets])

    for index, t in enumerate(times):
        def coefficients(shift):
            return coefficients_and_derivatives(shift)[:4, index]

        # d/dOmega of the partial sum telescopes to a single insertion
        # on its final order. Each insertion tagged here has sign +1.
        def derivative2(shift):
            return -coefficients_and_derivatives(shift)[4, index]

        def derivative3(shift):
            return -coefficients_and_derivatives(shift)[5, index]

        refused = select_pms(coefficients, derivative2, (0.0, 6.0), order=2)
        assert not refused.accepted and refused.reason == "no root found in bracket"
        assert max(derivative2(x) for x in np.linspace(0.0, 6.0, 65)) < -4e-3
        result = select_pms(coefficients, derivative3, (0.0, 6.0), order=3)
        assert result.accepted and result.residual < 1e-11
        wick = _measure(system.with_variational_shift(result.shift), t, n_gauss=32)
        assert wick.total == pytest.approx(result.value, abs=1e-8, rel=0.0)
        assert abs(wick.total / fp[index] - 1.0) < 0.01


def test_root_selection_distinguishes_fac_and_pms():
    def coefficients(x):
        return [5.0 + x, (x - 1.125)**2]

    fac = select_fac(coefficients, (0.0, 2.0), order=1)
    assert fac.accepted
    assert fac.shift == pytest.approx(1.125)
    pms = select_pms(coefficients, lambda x: 1.0 + 2.0*(x - 1.125), (0.0, 2.0), order=1)
    assert pms.accepted
    assert pms.shift == pytest.approx(0.625)

    def disagree(x):
        return [x, (x - 0.4)*(x - 1.7)]

    result = select_fac(disagree, (0.0, 2.0), order=1)
    assert not result.accepted and result.reason == "roots disagree in the observable"
    assert result.roots == pytest.approx((0.4, 1.7))

    def sign_definite(x):
        return 1e-11 + (x - 0.777)**2

    for result in (
        select_pms(coefficients, sign_definite, (0.0, 2.0), order=1),
        select_fac(lambda x: [5.0, sign_definite(x)], (0.0, 2.0), order=1),
    ):
        assert not result.accepted and not result.roots


def test_variational_shift_validates_rate_shape_and_response():
    system = _system([1.0], np.zeros((1,)*4), [[0.6]])
    with pytest.raises(ValueError, match="one rate per component"):
        system.with_variational_shift([1.0, 2.0])
    with pytest.raises(ValueError, match="finite real"):
        system.with_variational_shift(1j)
    explicit = replace(system, explicit_R=lambda t, s: np.exp(s - t))
    with pytest.raises(ValueError, match="DiagonalA"):
        explicit.with_variational_shift(0.1)


def _time_dependent_base_rate(t):
    return 0.9 + 0.1 * t


@pytest.mark.heavy
def test_named_dynamic_shift_reuses_disk_cache_and_parallel_sweep(tmp_path):
    system = _system([1.0], np.full((1,)*4, -0.3), [[0.6]], t_max=1.0)
    linear = replace(system.linear, gamma=_time_dependent_base_rate, n_grid_cache=40)
    original = replace(system, linear=linear)

    def make_shifted():
        shift = hartree_shift(1.0, 0.3, 0.6, t_min=START)
        return original.with_variational_shift(shift, vertex_name="CounterShift")

    def build(shifted):
        expansion = shifted.expand(
            ("phi(x)", "phi(y)"), orders=[0, 1], cache_path=tmp_path, progress=False,
        )
        props = shifted.propagators(
            t_max=1.0, n_grid_t=20, table_rtol=None, cache_path=tmp_path, progress=False,
        )
        return expansion, props

    first, first_props = build(make_shifted())
    files = {path.name: path.stat().st_mtime_ns for path in tmp_path.glob("*.joblib")}
    # The expansion is structural. The table cache deliberately bypasses
    # callable rates unless the propagator identity recognises them.
    assert len(files) == 1 and next(iter(files)).startswith("expansion_")
    restored = pickle.loads(pickle.dumps(make_shifted()))
    second, second_props = build(restored)
    assert files == {path.name: path.stat().st_mtime_ns for path in tmp_path.glob("*.joblib")}
    sweep = dict(
        positions_grid={"x": [0.0], "y": [0.0]}, t_final_grid=[0.7, 0.8, 1.0],
        method="gauss_legendre", n_gauss=8, progress=False,
    )
    serial = first.sweep(first_props, n_jobs=1, **sweep)
    parallel = second.sweep(second_props, n_jobs=2, **sweep)
    assert "CounterShift" in parallel.to_dataframe().vertex_type.to_list()
    pd.testing.assert_frame_equal(serial.to_dataframe(), parallel.to_dataframe())

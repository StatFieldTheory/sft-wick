"""Shape emulation preserves a native polynomial's bare amplitude coordinates."""

from fractions import Fraction

import numpy as np
import pytest

from sft_wick.emulator import MomentPolynomialEmulator
from sft_wick.moment_polynomial import MomentPolynomial


BOX = {"elapsed": (0.5, 2.0), "scale": (1.0, 1.5)}


def _native(point):
    t, s = point
    return MomentPolynomial(
        ("F", "noise"), (1.0, 1.0), (0, 2),
        ((0, (0, 1), t + s**2), (2, (2, 2), t**2 * s), (2, (1, 1), -1.0)),
        (("source", "analytic"),),
    )


@pytest.fixture
def fitted():
    rng = np.random.default_rng(8137)
    calibration = rng.uniform([0.5, 1.0], [2.0, 1.5], (39, 2))
    grid = MomentPolynomialEmulator.training_grid(BOX, (4, 4))
    return MomentPolynomialEmulator.fit(
        BOX, (4, 4), training=map(_native, grid), calibration_points=calibration,
        calibration=map(_native, calibration), provenance="analytic",
    )


def test_polynomial_amplitudes_shape_and_box(fitted):
    point = [1.21, 1.3]
    amplitude = [-2.0, 0.4]
    expected = _native(point)
    polynomial, coefficient_errors = fitted.polynomial_at(point)
    assert polynomial.parameters == expected.parameters
    assert set(coefficient_errors) == {(order, powers) for order, powers, _ in expected.terms}
    assert polynomial(amplitude) == pytest.approx(expected(amplitude), abs=5e-15, rel=0)
    for order in (None, 0, 2):
        value, bound = fitted.estimate(point, amplitude, order=order)
        assert value == pytest.approx(expected(amplitude, order=order), abs=5e-15, rel=0)
        assert 0 <= bound < 1e-12
    assert fitted.evaluate([0.5, 1.5], amplitude) == pytest.approx(
        _native([0.5, 1.5])(amplitude), abs=5e-15, rel=0,
    )
    with pytest.raises(ValueError, match="inside"):
        fitted.evaluate([0.4, 1.1], amplitude)


def test_calibration_gate_and_explicit_fallback():
    def native(point):
        return MomentPolynomial(("amp",), (1.0,), (2,),
                                ((2, (1,), float(np.exp(2 * point[0]))),), ())

    bounds = {"shape": (0, 1)}
    grid = MomentPolynomialEmulator.training_grid(bounds, 1)
    points = np.random.default_rng(317).uniform(0, 1, (39, 1))
    emulator = MomentPolynomialEmulator.fit(
        bounds, 1, training=map(native, grid), calibration_points=points,
        calibration=map(native, points),
    )
    point, amplitudes = [0.4], [-1.0]
    estimate = emulator.estimate(point, amplitudes)
    assert estimate.error_bound >= abs(estimate.value - native(point)(amplitudes))
    hits = []

    def fallback(x, amplitude, order):
        hits.append((x, amplitude, order))
        return native(x)(amplitude, order=order)

    assert emulator.evaluate_or_exact(point, amplitudes, exact=fallback, atol=1e-5, order=2) == (
        native(point)(amplitudes, order=2)
    )
    assert hits == [(point, amplitudes, 2)]
    assert emulator.evaluate_or_exact(point, amplitudes, exact=fallback, atol=10.0) == estimate.value
    assert len(hits) == 1
    with pytest.raises(ValueError, match="separate"):
        MomentPolynomialEmulator.fit(
            bounds, 1, training=map(native, grid), calibration_points=grid,
            calibration=map(native, grid), coverage=0.5,
        )


def test_jit_amplitude_and_shape_derivatives_include_zero_amplitudes(fitted):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    x64 = getattr(jax, "enable_x64", None)
    if x64 is None:
        x64 = jax.experimental.enable_x64
    with x64():
        def value(t, amp):
            return fitted.evaluate_jax(jnp.array([t, 1.3]), jnp.array([amp, 0.4]))

        evaluate = jax.jit(jax.value_and_grad(value, argnums=(0, 1)))
        result, gradients = evaluate(1.21, 0.0)
        assert result == pytest.approx(0.4 * (1.21 + 1.3**2), abs=5e-15, rel=0)
        assert np.asarray(gradients) == pytest.approx([0.4, -0.4], abs=5e-15, rel=0)
        assert np.isnan(jax.jit(value)(2.1, 0.0))


def test_cancellation_agrees_with_native_amplitude_evaluation():
    p = MomentPolynomial(
        ("a",), (1.0,), (2,),
        ((2, (0,), 1e16), (2, (1,), 1.0), (2, (2,), -1e16)), (),
    )
    model = MomentPolynomialEmulator.fit(
        {"x": (0.0, 1.0)}, 1, training=(p, p),
        calibration_points=((0.25,), (0.75,)), calibration=(p, p), coverage=0.5,
    )
    assert model.estimate([0.5]) == (p(), 0.0)


def test_certificate_preserves_subnormal_exact_residual_before_scaling():
    p = MomentPolynomial._make(
        ("a",), (1.0,), (1,), {(1, (1,)): Fraction(3, 2**1076)}, (), preserve=True,
    )
    model = MomentPolynomialEmulator.fit(
        {"x": (0.0, 1.0)}, 1, training=(p, p),
        calibration_points=((0.25,), (0.75,)), calibration=(p, p), coverage=0.5,
    )
    at = [1e300]
    prediction, bound = model.estimate([0.5], at)
    assert 0 < abs(prediction - p(at)) <= bound
    assert model.evaluate_or_exact([0.5], at, exact=lambda _, amp, order: p(amp, order=order)) == p(at)


def test_jax_order_selection_excludes_overflowing_amplitude_powers():
    jax = pytest.importorskip("jax")
    p = MomentPolynomial(
        ("a",), (1.0,), (0, 3), ((0, (1,), 1.0), (3, (3,), 0.5)), (),
    )
    model = MomentPolynomialEmulator.fit(
        {"x": (0.0, 1.0)}, 1, training=(p, p),
        calibration_points=((0.25,), (0.75,)), calibration=(p, p), coverage=0.5,
    )
    x64 = getattr(jax, "enable_x64", None)
    if x64 is None:
        x64 = jax.experimental.enable_x64
    with x64():
        value_and_grad = jax.jit(jax.value_and_grad(lambda a: model.evaluate_jax([0.5], [a], order=0)))
        value, gradient = value_and_grad(1e160)
        assert value == 1e160 and gradient == 1.0


@pytest.mark.parametrize("coefficient,amplitude", [(1e300, 1e-200), (1e-300, -1e200)])
def test_jit_rescales_amplitude_weights_and_shape_cotangents(coefficient, amplitude):
    jax = pytest.importorskip("jax")

    def true(point):
        value = coefficient * (1 + point[0])
        return MomentPolynomial(("a",), (1.0,), (2,), ((2, (2,), value),), ())

    box = {"shape": (0.0, 1.0)}
    calibration = ((0.25,), (0.75,))
    model = MomentPolynomialEmulator.fit(
        box, 1, training=map(true, MomentPolynomialEmulator.training_grid(box, 1)),
        calibration_points=calibration, calibration=map(true, calibration), coverage=0.5,
    )
    expected = true([0.5])
    expected_shape_derivative = true([0.0])([amplitude])
    expected_amplitude_derivative = expected.grad([amplitude])[0]
    x64 = getattr(jax, "enable_x64", None)
    if x64 is None:
        x64 = jax.experimental.enable_x64
    with x64():
        estimate = jax.jit(lambda a: model.estimate_jax([0.5], [a]))(amplitude)
        evaluate = jax.jit(jax.value_and_grad(
            lambda shape, a: model.evaluate_jax([shape], [a]), argnums=(0, 1),
        ))
        value, (shape_derivative, amplitude_derivative) = evaluate(0.5, amplitude)
        assert value == pytest.approx(expected([amplitude]), rel=2e-14, abs=0.0)
        assert shape_derivative == pytest.approx(expected_shape_derivative, rel=2e-14, abs=0.0)
        assert amplitude_derivative == pytest.approx(expected_amplitude_derivative, rel=2e-14, abs=0.0)
        assert abs(estimate.value - expected([amplitude])) <= estimate.error_bound
        assert np.isfinite(estimate.error_bound)


def test_jit_distinguishes_subnormal_amplitude_from_exact_zero():
    jax = pytest.importorskip("jax")
    p = MomentPolynomial(("a",), (1.0,), (2,), ((2, (1,), 1e300),), ())
    model = MomentPolynomialEmulator.fit(
        {"x": (0.0, 1.0)}, 1, training=(p, p),
        calibration_points=((0.25,), (0.75,)), calibration=(p, p), coverage=0.5,
    )
    exact = model.evaluate([0.5], [1e-320])
    assert np.isfinite(exact) and exact > np.finfo(float).tiny
    x64 = getattr(jax, "enable_x64", None)
    if x64 is None:
        x64 = jax.experimental.enable_x64
    with x64():
        evaluate = jax.jit(lambda a: model.estimate_jax([0.5], [a]))
        assert evaluate(0.0) == (0.0, 0.0)
        result = evaluate(1e-320)
        assert np.isnan(result.value) and result.error_bound == np.inf


def test_exact_fallback_on_numerically_unavailable_approximation():
    def true(point):
        coefficient = 4.0 * (point[0] - 0.5)**2
        return MomentPolynomial(("a",), (1.0,), (2,), ((2, (2,), coefficient),), ())

    box = {"shape": (0.0, 1.0)}
    calibration = ((0.25,), (0.75,))
    grid = MomentPolynomialEmulator.training_grid(box, 1)
    model = MomentPolynomialEmulator.fit(
        box, 1, training=map(true, grid),
        calibration_points=calibration, calibration=map(true, calibration), coverage=0.5,
    )
    hits = []

    def exact(point, amplitudes, order):
        hits.append((point, amplitudes, order))
        return true(point).evaluate(amplitudes, order=order)

    assert model.evaluate_or_exact([0.5], [1e200], exact=exact, order=2) == 0.0
    with pytest.raises(ValueError, match="inside"):
        model.evaluate_or_exact([-0.5], [1e200], exact=exact, order=2)
    with pytest.raises(ValueError, match="order"):
        model.evaluate_or_exact([0.5], [1e200], exact=exact, order=1)
    assert hits == [([0.5], [1e200], 2)]


def test_jax_sum_retains_near_normal_weighted_cancellation():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    tiny = np.finfo(float).tiny
    poly = MomentPolynomial(
        ("a",), (1.0,), (0,),
        tuple((0, (i,), v) for i, v in enumerate((1.5 * tiny, -tiny, tiny))), (),
    )
    model = MomentPolynomialEmulator.fit(
        {"x": (0.0, 1.0)}, 1, training=[poly] * 2,
        calibration_points=[[0.2], [0.4], [0.6], [0.8]], calibration=[poly] * 4,
        coverage=0.75,
    )
    x64 = getattr(jax, "enable_x64", None)
    if x64 is None:
        x64 = jax.experimental.enable_x64
    with x64():
        evaluate = jax.jit(model.evaluate_jax)
        assert float(evaluate(jnp.array([0.3]), jnp.array([1.0]))) == 1.5 * tiny
        assert np.isnan(float(evaluate(jnp.array([-tiny / 2]), jnp.array([1.0]))))


@pytest.mark.parametrize("large,small", [(1.0, 1e-300), (1e300, 1e-300)])
def test_jax_sum_keeps_a_small_amplitude_derivative_beside_large_independent_term(large, small):
    jax = pytest.importorskip("jax")

    poly = MomentPolynomial(("a",), (1.0,), (0,), ((0, (0,), large), (0, (1,), small)), ())
    model = MomentPolynomialEmulator.fit(
        {"x": (0.0, 1.0)}, 1, training=[poly] * 2,
        calibration_points=[[0.2], [0.4], [0.6], [0.8]], calibration=[poly] * 4,
        coverage=0.75,
    )
    x64 = getattr(jax, "enable_x64", None)
    if x64 is None:
        x64 = jax.experimental.enable_x64
    with x64():
        evaluate = jax.jit(jax.value_and_grad(lambda a: model.evaluate_jax([0.3], [a])))
        value, derivative = evaluate(1.0)
        assert float(value) == large
        assert float(derivative) == pytest.approx(small, rel=1e-14, abs=0)

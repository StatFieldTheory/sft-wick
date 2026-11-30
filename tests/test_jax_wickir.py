"""Public JAX WickIR lowering, checked against physical moments."""

from copy import deepcopy
import json
from math import exp, expm1

import numpy as np
import pytest

import sft_wick as sw
from sft_wick.ir import to_ir
from sft_wick.workflow.specs import ConstantImpulse


@pytest.fixture
def backend():
    jax = pytest.importorskip("jax")
    from sft_wick import jax as wick_jax

    enable_x64 = getattr(jax, "enable_x64", None)
    if enable_x64 is None:
        enable_x64 = jax.experimental.enable_x64
    with enable_x64():
        yield jax, wick_jax


def _system(gamma, lam, sigma_t, sigma_x, S, F, t_min):
    return sw.System(
        field=sw.FieldSpec("phi", len(gamma)), linear=sw.DiagonalA(gamma=gamma),
        vertices=[sw.LocalVertex("F", coupling=F)],
        noise=sw.GaussianNoise(
            kappa2=sw.SeparableTranslation(
                temporal=sw.ExponentialTemporal(lam=lam, sigma_t=sigma_t),
                spatial=sw.GaussianSpatial(sigma_x=sigma_x),
            ),
            sigma2=ConstantImpulse(S),
        ),
        t_min=t_min,
    )


def _records(expansion, order, positions):
    return json.loads(json.dumps([
        to_ir(d, t_min=expansion.system.t_min, positions=positions,
              iso_R=False, iso_C=False, n_components=expansion.system.field.n_components)
        for d in expansion.diagrams(order)
    ]))


def test_brownian_local_drift_values_and_moving_boundary(backend):
    jax, wick_jax = backend
    import jax.numpy as jnp

    start, duration, rate, coupling = 0.41, 1.3, 0.47, 0.73
    # The scalar workflow uses a rank-three bare tensor and produces index-free IR.
    system = _system([0.0], 0.0, 0.6, 0.9, [[rate]], np.full((1, 1, 1), coupling), start)
    mean = system.expand(["phi(x)"], orders=[1], iso_R=False, diag_C=False)
    two = system.expand(["phi(x)", "phi(y)"], orders=[0, 2], iso_R=False, diag_C=False)
    positions = {"x": 0.0, "y": 0.7}
    programs = [wick_jax.lower(_records(e, k, positions), components={})
                for e, k in ((mean, 1), (two, 0), (two, 2))]

    def moments(f, s, time):
        theta = wick_jax.OUParameters(jnp.zeros(1), 0.0, 0.6, 0.9,
                                      s.reshape(1, 1), f.reshape(1, 1, 1))
        return jnp.stack([p.value(theta, time) for p in programs])

    expected = np.array([coupling * rate * duration**2 / 2, rate * duration,
                         7 / 4 * coupling**2 * rate**2 * duration**4])
    args = (jnp.array(coupling), jnp.array(rate), jnp.array(start + duration))
    assert np.asarray(jax.jit(moments)(*args)) == pytest.approx(expected, rel=0, abs=1e-13)
    jacobian = jax.jit(jax.jacrev(moments, argnums=(0, 1, 2)))(*args)
    assert np.asarray(jacobian) == pytest.approx(np.stack((
        expected * np.array([1, 0, 2]) / coupling,
        expected * np.array([1, 1, 2]) / rate,
        expected * np.array([2, 1, 4]) / duration,
    )), rel=0, abs=1e-13)
    assert np.asarray(moments(args[0], args[1], jnp.array(start))).tolist() == [0.0] * 3


def test_mixed_colored_and_white_wickir_matches_numpy_gl(backend):
    jax, wick_jax = backend
    gamma, lam, sigma_t, sigma_x = np.array([0.83, 1.21]), 0.4, 0.6, 0.9
    S = np.array([[0.50, 0.20], [0.20, 0.35]])
    F = np.array([[[0.30, -0.25], [0.10, 0.20]], [[-0.15, 0.35], [0.40, -0.20]]])
    system = _system(gamma, lam, sigma_t, sigma_x, S, F, 0.5)
    time_grid = np.array([1.9, 2.1])
    positions = {"x": 0.0, "y": 0.7}
    theta = wick_jax.OUParameters(gamma, lam, sigma_t, sigma_x, S, F)
    props = system.propagators(t_max=2.3, c_closed_form="auto", c_closed_form_only=True,
                               c_closed_form_vectorized=True, diag_C=False, progress=False)
    expansion = system.expand(["phi_a(x)", "phi_b(y)"], orders=[0, 2],
                              iso_R=False, diag_R=True, diag_C=False)
    for order in (0, 2):
        program = wick_jax.lower(_records(expansion, order, positions), components={"a": 0, "b": 1})
        actual = jax.jit(jax.vmap(program.value, in_axes=(None, 0)))(theta, time_grid)
        expected = [
            expansion.evaluate(props, positions=positions, t_final=t, component_pair=(0, 1),
                               orders=[order], method="gauss_legendre", n_gauss=12).total
            for t in time_grid
        ]
        assert np.asarray(actual) == pytest.approx(expected, rel=0, abs=1e-13)


def test_covariance_honors_exact_separation_and_narrow_width(backend):
    jax, wick_jax = backend
    gamma = np.array([0.83, 1.21])
    S, F = np.eye(2), np.ones((2, 2, 2))
    system = _system(gamma, 0.4, 0.6, 0.9, S, F, 0.5)
    e = system.expand(["phi_a(x)", "phi_b(y)"], orders=[0], iso_R=False, diag_C=False)
    programs = [
        wick_jax.lower(_records(e, 0, {"x": offset, "y": offset + 1}), components={"a": 0, "b": 0})
        for offset in (0, 2**53)
    ]
    coincident = wick_jax.lower(_records(e, 0, {"x": 0, "y": 0}), components={"a": 0, "b": 0})

    def cov(program, width):
        return program.value(wick_jax.OUParameters(gamma, 0.4, 0.6, width, S, F), 1.9)

    assert cov(programs[1], 0.9) == cov(programs[0], 0.9)
    for program in (*programs, coincident):
        value, tangent = jax.value_and_grad(lambda width: cov(program, width))(1e-200)
        assert np.isfinite(value)
        assert tangent == 0.0


def test_wickir_preserves_subnormal_separation_before_device_rounding(backend):
    jax, wick_jax = backend
    system = _system([1.0], 1.0, 0.5, 1.0, [[0.0]], np.zeros((1, 1, 1)), 0.0)
    e = system.expand(["phi(x)", "phi(y)"], orders=[0], iso_R=False, diag_C=False)

    # Both coordinates are normal and differ by about a third of the
    # spatial width. Flushing their subnormal difference to zero changes C.
    x, y, width = 3e-308, 4e-308, 3e-308
    physical = wick_jax.lower(_records(e, 0, {"x": x, "y": y}), components={})
    normalized = wick_jax.lower(_records(e, 0, {"x": 0.0, "y": (y - x) / width}), components={})
    theta = wick_jax.OUParameters([1.0], 1.0, 0.5, width, [[0.0]], [[[0.0]]])

    def run(program, w):
        return jax.jit(jax.value_and_grad(
            lambda q: program.value(theta._replace(sigma_x=q), 1.0)
        ))(w)

    actual, slope = run(physical, width)
    expected, normalized_slope = run(normalized, 1.0)
    # Compare host scalars so pytest does not access JAX's unsupported .flat.
    assert float(actual) == pytest.approx(float(expected), rel=1e-14, abs=0.0)
    assert float(slope * width) == pytest.approx(float(normalized_slope), rel=1e-14, abs=0.0)


def test_colored_ou_resonant_variance_is_invariant_to_clock_units(backend):
    jax, wick_jax = backend
    system = _system([1.0], 1.0, 1.0, 1.0, [[0.0]], np.zeros((1, 1, 1)), 0.0)
    expansion = system.expand(["phi(x)", "phi(y)"], orders=[0], iso_R=False, diag_C=False)
    program = wick_jax.lower(_records(expansion, 0, {"x": 0.0, "y": 0.0}), components={})
    value_and_time_slope = jax.jit(jax.value_and_grad(program.value, argnums=1))

    # At resonance a=gamma, C(t,t)=lam*[1-(1+2 gamma t)exp(-2 gamma t)]/(2 gamma**2).
    # Rescaling both the drift and the colored time scale leaves the bracket fixed.
    for duration, lam in ((1.0, 1.0), (1e-155, 1e300), (1e155, 1e-300)):
        theta = wick_jax.OUParameters([1.0 / duration], lam, duration, 1.0,
                                      [[0.0]], [[[0.0]]])
        value, slope = value_and_time_slope(theta, duration)
        wanted = (lam * duration) * duration * (1.0 - 3.0 * exp(-2.0)) / 2.0
        assert value == pytest.approx(wanted, rel=1e-13, abs=0.0)
        assert slope == pytest.approx((2.0 * lam * duration) * exp(-2.0), rel=1e-13, abs=0.0)

    # The short-width kernel can already represent this unit covariance.
    # A conservative color guard must still allow the amplitude to restore
    # its ordinary physical value and time derivative.
    short = wick_jax.OUParameters([0.0], 1e300, 1e-300, 1.0, [[0.0]], [[[0.0]]])
    value, slope = value_and_time_slope(short, 1.0)
    assert value == pytest.approx(2.0, rel=1e-14, abs=0.0)
    assert slope == pytest.approx(2.0, rel=1e-14, abs=0.0)


def test_colored_ou_combines_lag_attenuation_with_amplitude(backend):
    jax, wick_jax = backend
    from sft_wick.jax._ou import colored_covariance

    theta = jax.device_put(wick_jax.OUParameters(
        np.ones(1), 1e308, 1.0, 1.0, np.zeros((1, 1)), np.zeros((1, 1, 1)),
    ))
    value, time_slope = jax.jit(jax.value_and_grad(
        lambda late: colored_covariance(theta, 0, 1.0, late)
    ))(751.0)
    decay = (1e308 * exp(-375.0)) * exp(-375.0)
    expected = decay * (1.0 - 3.0 * exp(-2.0) - 750.0 * expm1(-2.0)) / 2.0
    assert value == pytest.approx(expected, rel=1e-13, abs=0.0)
    assert time_slope == pytest.approx(-expected - 0.5 * decay * expm1(-2.0), rel=1e-13, abs=0.0)

    # A normal finite diagram can contain propagator entries so small
    # they round to zero on the device. They must not invalidate the sweep.
    theta = wick_jax.OUParameters([1.0], 0.4, 1.0, 1.0, [[0.5]], [[[0.2]]])
    system = _system(*theta, 0.0)
    e = system.expand(["phi(x)", "phi(y)"], orders=[2], iso_R=False, diag_C=False)
    positions = {"x": 0.0, "y": 0.0}
    program = wick_jax.lower(_records(e, 2, positions), components={}, n_gauss=16)
    cache = system.propagators(t_max=1000.0, c_closed_form="auto", c_closed_form_only=True,
                               c_closed_form_vectorized=True, progress=False)
    times = np.array([800.0, 1000.0])
    expected = [
        e.evaluate(cache, positions=positions, t_final=t, method="gauss_legendre", n_gauss=16).total
        for t in times
    ]
    value = jax.jit(jax.vmap(program.value, in_axes=(None, 0)))(theta, times)
    # Absolute clocks at T=1000 differ by about 1e-13 when the
    # dimensionless and physical clocks are rounded before subtraction.
    np.testing.assert_allclose(value, expected, rtol=2e-13, atol=0.0)


def test_short_temporal_correlation_has_finite_covariance_derivative(backend):
    jax, wick_jax = backend
    gamma, S, F = np.zeros(1), np.full((1, 1), 0.5), np.ones((1, 1, 1))
    lam, start, duration = 0.4, 0.5, 1.6
    system = _system(gamma, lam, 0.6, 0.9, S, F, start)
    e = system.expand(["phi(x)", "phi(y)"], orders=[0], iso_R=False, diag_C=False)
    program = wick_jax.lower(_records(e, 0, {"x": 0, "y": 0}), components={})

    def cov(width):
        theta = wick_jax.OUParameters(gamma, lam, width, 0.9, S, F)
        return program.value(theta, start + duration)

    # At zero drift and tiny width, C_color = 2*lam*width*(duration - width)
    # up to the exponentially small finite-time correction.
    value, derivative = jax.jit(jax.value_and_grad(cov))(1e-200)
    assert value == pytest.approx(S.item() * duration, rel=0, abs=1e-13)
    assert derivative == pytest.approx(2 * lam * duration, rel=0, abs=1e-13)


def test_ou_covariance_scales_amplitudes_before_overflow(backend):
    jax, wick_jax = backend
    import jax.numpy as jnp

    system = _system([1.0], 0.0, 1.0, 1.0, [[1.0]], np.zeros((1, 1, 1)), 0.0)
    expansion = system.expand(["phi(x)", "phi(y)"], orders=[0], iso_R=False, diag_C=False)
    program = wick_jax.lower(_records(expansion, 0, {"x": 0.0, "y": 0.0}), components={})

    def variance(rate, noise, time, colored_amplitude=0.0):
        theta = wick_jax.OUParameters(jnp.array([rate]), colored_amplitude, 1.0, 1.0,
                                      noise.reshape(1, 1), jnp.zeros((1, 1, 1)))
        return program.value(theta, time)

    evaluate = jax.jit(jax.value_and_grad(variance, argnums=(0, 1, 2)))
    value, gradient = evaluate(1.0, 1e308, 3.0)
    wanted = -5e307 * expm1(-6.0)
    time_slope = 1e308 * exp(-6.0)
    assert float(value) == pytest.approx(wanted, rel=1e-14, abs=0.0)
    np.testing.assert_allclose(gradient, [3.0 * time_slope - wanted, wanted / 1e308, time_slope],
                               rtol=1e-13, atol=0.0)

    value, gradient = evaluate(2e155, 2e155, 5e155)
    assert value == 0.5
    np.testing.assert_allclose(gradient, [-2.5e-156, 2.5e-156, 0.0], rtol=1e-14, atol=0.0)
    # Even the sum of the rates can overflow while the variance is finite.
    value, (_, _, time_slope) = evaluate(1e308, 1e308, 1.0)
    assert value == 0.5
    assert time_slope == 0.0
    assert np.isnan(evaluate(1e-308, 1e-308, 1e308)[0])

    value, derivatives = jax.jit(jax.value_and_grad(variance, argnums=(2, 3)))(
        2.0, 1.0, 1e308, 0.0,
    )
    assert value == 0.25
    np.testing.assert_allclose(derivatives, [0.0, 1.0 / 6.0], rtol=1e-14, atol=0.0)

    tiny_system = _system([1.0], 0.0, 1.0, 1.0, [[1.0]], np.zeros((1, 1, 1)), -1e-310)
    tiny_expansion = tiny_system.expand(["phi(x)", "phi(y)"], orders=[0], iso_R=False, diag_C=False)
    with pytest.raises(ValueError, match="t_min must be normal binary64"):
        wick_jax.lower(_records(tiny_expansion, 0, {"x": 0.0, "y": 0.0}), components={})


def test_white_covariance_lag_attenuation_is_scaled_before_underflow(backend):
    jax, wick_jax = backend
    from sft_wick.jax._ou import white_covariance

    # The raw exponential exp(-750) flushes to zero in binary64, but its
    # attenuated covariance and lag derivative are both representable.
    S = np.array([[1e308, -1e308], [-1e308, 1e308]])
    theta = wick_jax.OUParameters(np.ones(2), 0.0, 1.0, 1.0, S, np.zeros((2, 2, 2)))
    theta = jax.device_put(theta)
    value, derivative = jax.jit(jax.value_and_grad(
        lambda late: white_covariance(theta, 0, 1, 1.0, late)
    ))(751.0)
    expected = (-0.5 * expm1(-2.0)) * (-1e308 * exp(-375.0)) * exp(-375.0)
    assert value == pytest.approx(expected, rel=1e-13, abs=0.0)
    assert derivative == pytest.approx(-expected, rel=1e-13, abs=0.0)


def test_lowering_rejects_unsupported_or_inconsistent_wire_context(backend):
    _, wick_jax = backend
    system = _system([0.83, 1.21], 0.4, 0.6, 0.9, np.eye(2), np.ones((2, 2, 2)), 0.5)
    expansion = system.expand(["phi_a(x)"], orders=[1], iso_R=False, diag_C=False)
    record, = _records(expansion, 1, {"x": 0.0})
    for section, key, value, message in (
        ("conventions", "iso_R", True, "explicit iso_R=False"),
        ("evaluation", "external_times", {"x": 1.9}, "pinned at t_final"),
        ("spatial_structure", "time_orderings", [], "inconsistent WickIR"),
        ("evaluation", "n_components", 3, "summation dimensions"),
    ):
        altered = deepcopy(record)
        altered[section][key] = value
        with pytest.raises(ValueError, match=message):
            wick_jax.lower([altered], components={"a": 0})
    with pytest.raises(ValueError, match="unbound"):
        wick_jax.lower([record], components={})


def test_tabulated_response_matches_numpy_and_differentiates_nodes(backend):
    jax, wick_jax = backend
    import jax.numpy as jnp

    grid = np.array([0.025, 0.05, 0.11, 0.14, 0.24, 0.61, 0.67, 0.96])
    values = grid**0.94 * np.exp(0.011 * np.sin(5 * np.log(grid)))
    model = sw.TabulatedR(grid, values)
    lowered = wick_jax.lower_response(model)
    late = np.array([0.012, 0.078, 0.17, 0.4, 0.96, 0.96 * (1 + 5e-13)])[:, None]
    early = np.array([0.003, 0.023, 0.032, 0.14, 0.61, 0.96])
    compiled = jax.jit(lowered)
    actual = compiled(late, early)
    expected = model.build_R_callable()(late, early)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)
    assert compiled(0.1, 0.1) == 0.0
    assert np.isnan(compiled(0.1, 0.0))
    assert np.isnan(compiled(3e-310, 1e-310))
    assert np.isnan(compiled(0.01, 1e-156))
    tiny = np.finfo(float).tiny
    with pytest.raises(ValueError, match="normal binary64"):
        wick_jax.lower_response(sw.TabulatedR(grid, values * tiny))

    def statistic(data):
        return jnp.sum(lowered(late, early, values=data))

    derivative = np.asarray(jax.jit(jax.grad(statistic))(values))
    step = 3e-6 * values[3]
    plus, minus = values.copy(), values.copy()
    plus[3] += step
    minus[3] -= step
    f_plus, f_minus = (sw.TabulatedR(grid, v).build_R_callable()(late, early).sum()
                       for v in (plus, minus))
    assert derivative[3] == pytest.approx((f_plus - f_minus) / (2 * step), abs=1e-7)
    # A common amplitude re-scaling leaves the response and its directional
    # derivative exactly invariant in real arithmetic.
    assert derivative @ values == pytest.approx(0.0, abs=1e-13)


def test_explicit_response_can_opt_in_to_an_array_namespace(backend):
    jax, _ = backend
    import jax.numpy as jnp

    def response(late, early, *, xp):
        return xp.exp(-(late - early))

    response.sft_wick_xp = True
    spec = sw.ExplicitR(response, vectorized=True)
    late, early = np.array([0.2, 0.7]), np.array([0.1, 0.5])
    baseline = spec.build_R_callable()(late, early)
    lowered = spec.build_R_callable(xp=jnp)
    np.testing.assert_allclose(jax.jit(lowered)(late, early), baseline, rtol=1e-15)
    assert jax.grad(lowered)(0.7, 0.5) == pytest.approx(-np.exp(-0.2), abs=1e-15, rel=0)
    with pytest.raises(TypeError, match="sft_wick_xp"):
        sw.ExplicitR(lambda t, s: t - s).build_R_callable(xp=jnp)


def test_fixed_ou_time_sweep_matches_general_diagram_program(backend):
    jax, wick_jax = backend
    gamma = np.ones(2)
    S = np.array([[0.50, 0.20], [0.20, 0.35]])
    F = np.array([[[0.30, -0.25], [0.10, 0.20]], [[-0.15, 0.35], [0.40, -0.20]]])
    system = _system(gamma, 0.4, 0.6, 0.9, S, F, 0.5)
    ex = system.expand(["phi_a(x)", "phi_b(y)"], orders=[0, 2],
                       iso_R=False, diag_R=True, diag_C=False)
    positions = {"x": 0.0, "y": 0.7}
    records = _records(ex, 0, positions) + _records(ex, 2, positions)
    program = wick_jax.lower(records, components={"a": 0, "b": 1})
    theta = wick_jax.OUParameters(gamma, 0.4, 0.6, 0.9, S, F)
    times = np.array([1.6, 1.9, 2.3])
    fixed = wick_jax.lower_fixed_ou(program, theta, time_bounds=(1.6, 2.3),
                                  fast_compile=jax.default_backend() == "cpu")
    generic = jax.vmap(program.value, in_axes=(None, 0))(theta, times)
    np.testing.assert_allclose(fixed.sweep(times), generic, rtol=1e-13, atol=0)
    with pytest.raises(ValueError, match="inside"):
        fixed.sweep([2.31])


def test_fixed_ou_refuses_spectrum_that_underflows_before_rescaling(backend):
    jax, wick_jax = backend
    S = np.diag([2e120, 0.0])
    F = np.zeros((2, 2, 2))
    F[0, 0, 0] = 1.0
    system = _system(np.ones(2), 0.0, 1.0, 1.0, S, F, 0.5)
    ex = system.expand(["phi_a(x)", "phi_b(y)", "phi_c(z)"], orders=[1],
                       iso_R=False, diag_C=False, target="connected")
    records = _records(ex, 1, {"x": 0.0, "y": 0.0, "z": 0.0})
    program = wick_jax.lower(records, components={"a": 0, "b": 0, "c": 0}, n_gauss=1)
    theta = wick_jax.OUParameters(np.ones(2), 0.0, 1.0, 1.0, S, F)
    values = jax.vmap(program.value, in_axes=(None, 0))(theta, np.array([560.5, 561.5]))
    assert np.all(np.asarray(values) > 0.0)
    with pytest.raises(ValueError, match="extreme fixed OU time range"):
        wick_jax.lower_fixed_ou(program, theta, time_bounds=(560.5, 561.5))

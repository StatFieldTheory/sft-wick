"""Fixed WickIR quadrature through the optional XLA backend."""

from dataclasses import replace
import json

import numpy as np
import pytest

import sft_wick as sw
from sft_wick.expressions import Propagator, Rational, Symbol
from sft_wick.ext.wickir_gl import compile_wickir_gl, evaluate_wickir_gl as evaluate_numpy
from sft_wick.ir import to_ir
from sft_wick.perturbation import DiagramTerm


@pytest.fixture
def evaluate_xla():
    jax = pytest.importorskip("jax")
    from sft_wick.jax import evaluate_wickir_gl

    enable_x64 = getattr(jax, "enable_x64", None)
    if enable_x64 is None:
        enable_x64 = jax.experimental.enable_x64
    with enable_x64():
        yield evaluate_wickir_gl


def _model(gamma, coupling, white, temporal, spatial, *, t_min=-0.23):
    return sw.System(
        field=sw.FieldSpec("phi", len(gamma)),
        linear=sw.DiagonalA(gamma=gamma),
        vertices=[sw.LocalVertex("F", coupling=coupling)],
        noise=sw.GaussianNoise(
            kappa2=sw.SeparableTranslation(temporal=temporal, spatial=spatial),
            sigma2=sw.ConstantImpulse(white),
        ),
        t_min=t_min,
    )


def _plan(system, terms, positions, components, *, chunk_size, iso_r=False, iso_c=False,
          t_final=1.36, n_gauss=4):
    count = system.n_components
    records = json.loads(json.dumps([
        to_ir(term, t_min=system.t_min, positions=positions, t_final=t_final,
              iso_R=iso_r, iso_C=iso_c, n_components=count)
        for term in terms
    ]))
    propagators = system.propagators(
        t_max=t_final, c_closed_form="auto", c_closed_form_only=True,
        c_closed_form_vectorized=True, diag_C=iso_c, progress=False,
    )
    return compile_wickir_gl(
        records, propagators=propagators, couplings=system.build_coupling_values(),
        components=components, positions=positions, t_final=t_final, n_gauss=n_gauss,
        gl_chunk_size=chunk_size,
    )


def test_plan_matches_native_direction_groups_and_owns_bindings():
    system = _model(
        [0.8], np.zeros((1, 1, 1)), [[0.0]],
        sw.ExponentialTemporal(lam=0.31, sigma_t=0.6), sw.GaussianSpatial(sigma_x=0.9),
    )
    term = DiagramTerm(
        propagators=(
            Propagator("R", "a", "a", "x", "v"), Propagator("R", "a", "a", "y", "v"),
            Propagator("C", "a", "a", "z", "v"),
        ),
        coupling_sum=Rational(-1, 1), rational_prefactor=Rational(1, 1),
        integration_vars=("v",), summation_indices=(), n_response=2,
    )
    props = system.propagators(t_max=1.5, c_closed_form_only=True, progress=False)
    positions = {"x": 0.8, "y": 0.8, "z": 0.15}
    components = {"a": 0}
    record = to_ir(
        term, iso_R=False, t_min=system.t_min, positions={"x": 0.8, "z": 0.15},
        t_final=1.0, external_times={"x": 1.0}, n_components=1,
    )
    kwargs = dict(
        propagators=props, couplings={}, components=components, positions=positions, t_final=1.0,
    )
    plan = compile_wickir_gl([record], **kwargs)
    expected, _ = term.build_integrand({}, components).integrate_moment_gauss_legendre(
        1.0, props.cache, positions=positions, n_gauss=16,
    )
    positions["x"] = 0.4
    with pytest.raises(TypeError):
        plan.diagrams[0].integrand.fixed_indices["a"] = 1
    assert np.asarray([expected]).tobytes() == evaluate_numpy(plan).tobytes()
    with pytest.raises(ValueError, match="conflicting|different"):
        compile_wickir_gl([record], **kwargs)


def test_plan_rejects_out_of_range_literal_before_device_gather():
    system = _model(
        [0.8], np.zeros((1, 1, 1)), [[0.0]],
        sw.ExponentialTemporal(lam=0.31, sigma_t=0.6), sw.GaussianSpatial(sigma_x=0.9),
    )
    term = DiagramTerm(
        propagators=(Propagator("C", "2", "2", "x", "y"),),
        coupling_sum=Rational(1, 1), rational_prefactor=Rational(1, 1),
        integration_vars=(), summation_indices=(), n_response=0,
    )
    with pytest.raises(ValueError, match="component .* out of bounds"):
        _plan(system, [term], {"x": 0.0, "y": 0.1}, {}, chunk_size=None)


def test_xla_refuses_propagated_initial_covariance(evaluate_xla):
    from sft_wick.jax import evaluate_wickir_gl_positions

    system = _model(
        [0.4], np.zeros((1, 1, 1)), [[0.0]],
        sw.ExponentialTemporal(lam=0.0, sigma_t=0.6), sw.GaussianSpatial(sigma_x=0.9),
        t_min=0.0,
    )
    system = replace(system, initial_state=sw.InitialState(covariance=[[2.0]]))
    term = DiagramTerm(
        propagators=(Propagator("C", "a", "a", "x", "y"),),
        coupling_sum=Rational(1, 1), rational_prefactor=Rational(1, 1),
        integration_vars=(), summation_indices=(), n_response=0,
    )
    plan = _plan(
        system, [term], {"x": 0.0, "y": 0.0}, {"a": 0},
        chunk_size=None, t_final=1.0,
    )
    np.testing.assert_allclose(evaluate_numpy(plan), [2.0 * np.exp(-0.8)], rtol=1e-14)
    with pytest.raises(ValueError, match="initial covariance"):
        evaluate_xla(plan)
    with pytest.raises(ValueError, match="initial covariance"):
        evaluate_wickir_gl_positions(
            [to_ir(term, t_min=0.0)], points=[{"x": 0.0, "y": 0.0}],
            propagators=system.propagators(t_max=1.0, c_closed_form_only=True, progress=False),
            couplings={}, components={"a": 0}, t_final=1.0,
        )


def test_xla_accepts_the_compact_native_closed_form_cache(evaluate_xla):
    from sft_wick._core.direct import ClosedFormPropagators
    from sft_wick.workflow.closed_forms import builtin_closed_form_for
    from sft_wick.workflow.propagators import Propagators

    system = _model(
        [0.4], np.zeros((1, 1, 1)), [[0.0]],
        sw.ExponentialTemporal(lam=0.31, sigma_t=0.6), sw.GaussianSpatial(sigma_x=0.9),
    )
    term = DiagramTerm(
        propagators=(Propagator("C", "a", "a", "x", "y"),),
        coupling_sum=Rational(1, 1), rational_prefactor=Rational(1, 1),
        integration_vars=(), summation_indices=(), n_response=0,
    )
    plan = compile_wickir_gl(
        [to_ir(term, t_min=system.t_min)],
        propagators=Propagators(
            ClosedFormPropagators(builtin_closed_form_for(system)),
            homogeneity="isotropic", is_lazy=False,
        ),
        couplings={}, components={"a": 0}, positions={"x": 0.0, "y": 0.0}, t_final=1.0,
    )
    expected = evaluate_numpy(plan)
    assert expected[0] > 0
    np.testing.assert_allclose(evaluate_xla(plan), expected, rtol=1e-12, atol=0.0)


def test_xla_matches_physical_gl_rows_through_order_four(evaluate_xla):
    f = np.array([[[0.30, -0.25], [0.10, 0.20]], [[-0.15, 0.35], [0.40, -0.20]]])
    system = _model(
        [0.72, 1.46], f, [[0.50, -0.27], [-0.27, 0.35]],
        sw.ExponentialTemporal(lam=0.41, sigma_t=0.61), sw.GaussianSpatial(sigma_x=0.91),
    )
    expansion = system.expand(
        ["phi_a(x)", "phi_b(y)"], orders=[0, 2, 4], iso_R=False, diag_R=True, diag_C=False,
    )
    # Select through the fourth order, with graph and chunk sizes that exercise
    # the trailing block and more than one ordering region.
    terms = [*expansion.diagrams(0), *expansion.diagrams(2), *expansion.diagrams(4)[::7]]
    assert len(terms) > len(expansion.diagrams(2)) + 1
    plan = _plan(system, terms, {"x": -0.21, "y": 0.68}, {"a": 0, "b": 1}, chunk_size=97)
    expected = evaluate_numpy(plan)
    values = evaluate_xla(plan)
    assert values.dtype == np.float64
    assert expected[0] < 0
    np.testing.assert_allclose(values, expected, rtol=1e-13, atol=0.0)


def test_xla_signed_brownian_mean(evaluate_xla):
    amplitude, white = -0.31, 0.73
    system = _model(
        [0.0], np.full((1, 1, 1), amplitude), [[white]],
        sw.ExponentialTemporal(lam=0.0, sigma_t=0.61), sw.ExponentialSpatial(sigma_x=0.91),
    )
    expansion = system.expand(["phi(x)"], orders=[1], iso_R=True, iso_C=True, diag_C=True)
    plan = _plan(system, expansion.diagrams(1), {"x": 0.7}, {}, chunk_size=2, iso_r=True, iso_c=True)
    expected = amplitude * white * (plan.t_final - system.t_min)**2 / 2
    assert evaluate_xla(plan) == pytest.approx([expected], rel=1e-13, abs=0.0)


def test_xla_uses_native_matrix_response_trace_selector(evaluate_xla):
    gamma = np.array([0.72, 1.46])
    system = _model(
        gamma, np.zeros((2, 2, 2)), np.zeros((2, 2)),
        sw.ExponentialTemporal(lam=0.0, sigma_t=0.61), sw.GaussianSpatial(sigma_x=0.91),
    )
    term = DiagramTerm(
        propagators=(Propagator("R", "", "1", "x", "v"),),
        coupling_sum=Symbol("source"), rational_prefactor=Rational(1, 1),
        integration_vars=("v",), summation_indices=(), n_response=1,
    )
    t_final = 1.36
    props = system.propagators(t_max=t_final, c_closed_form_only=True, progress=False)
    plan = compile_wickir_gl(
        [to_ir(term, t_min=system.t_min)], propagators=props, couplings={"source": 1j},
        components={"": 0}, positions={}, t_final=t_final,
    )
    expected = np.sum(-np.expm1(-gamma * (t_final - system.t_min)) / gamma)
    np.testing.assert_allclose(evaluate_numpy(plan), [expected], rtol=1e-13, atol=0)
    np.testing.assert_allclose(evaluate_xla(plan), [expected], rtol=1e-13, atol=0)


def test_xla_isotropic_exponential_space_and_scope(evaluate_xla):
    spatial = sw.ExponentialSpatial(sigma_x=0.91)
    for temporal in (
        sw.ExponentialTemporal(lam=0.41, sigma_t=0.61),
        sw.GaussianTemporal(lam=0.41, sigma_t=0.61),
    ):
        system = _model([1.1, 1.1], np.zeros((2, 2, 2)), np.eye(2), temporal, spatial)
        expansion = system.expand(
            ["phi_a(x)", "phi_a(y)"], orders=[0], iso_R=True, iso_C=True, diag_C=True,
        )
        plan = _plan(system, expansion.diagrams(0), {"x": -0.21, "y": 0.68}, {"a": 0},
                     chunk_size=None, iso_r=True, iso_c=True)
        if type(temporal) is sw.ExponentialTemporal:
            np.testing.assert_allclose(evaluate_xla(plan), evaluate_numpy(plan), rtol=1e-13)
        else:
            with pytest.raises(ValueError, match="native exponential temporal covariance"):
                evaluate_xla(plan)


@pytest.mark.parametrize(
    "gamma, lam, sigma_t, white, distance, t_final, order",
    [
        (1., 1e20, 0.7, 0., 720., 1., 0),
        (0., 1e150, 1e-300, 0., 0., 1e-20, 0),
        (1., 0., 0.7, 1., 0., 1418., 1),
    ],
    ids=("spatial-envelope", "temporal-integral", "response-times-jacobian"),
)
def test_xla_refuses_rescaled_subnormal_intermediate(
    evaluate_xla, gamma, lam, sigma_t, white, distance, t_final, order,
):
    system = _model(
        [gamma], np.ones((1, 1, 1)), [[white]],
        sw.ExponentialTemporal(lam=lam, sigma_t=sigma_t),
        sw.ExponentialSpatial(sigma_x=1.), t_min=0.,
    )
    observable = ["phi(x)"] if order else ["phi(x)", "phi(y)"]
    expansion = system.expand(observable, orders=[order], iso_R=True, iso_C=True, diag_C=True)
    plan = _plan(
        system, expansion.diagrams(order), {"x": 0., "y": distance}, {},
        chunk_size=None, iso_r=True, iso_c=True, t_final=t_final, n_gauss=1,
    )
    numpy_values = evaluate_numpy(plan)
    assert numpy_values.shape == (1,)
    assert np.finfo(float).tiny < abs(numpy_values[0]) < np.inf
    with pytest.raises(ValueError, match="XLA WickIR GL numeric range exceeded"):
        evaluate_xla(plan)


def _position_sweep_model(spatial, white=None):
    temporal = sw.ExponentialTemporal(lam=0.3, sigma_t=0.61)
    system = sw.System(
        field=sw.FieldSpec("phi", 2),
        linear=sw.DiagonalA(gamma=[0.81, 1.34]),
        noise=sw.GaussianNoise(
            kappa2=sw.SeparableTranslation(temporal=temporal, spatial=spatial),
            sigma2=None if white is None else sw.ConstantImpulse(white),
        ),
        t_min=-0.21,
    )
    options = dict(
        propagators=system.propagators(t_max=1.7, c_closed_form_only=True, progress=False),
        couplings={}, components={}, t_final=1.7, n_gauss=6, gl_chunk_size=29,
    )
    bare = DiagramTerm(
        propagators=(Propagator("C", "1", "1", "x", "y"),),
        coupling_sum=Rational(1, 1), rational_prefactor=Rational(1, 1),
        integration_vars=(), summation_indices=(), n_response=0,
    )
    dressed = DiagramTerm(
        propagators=(
            Propagator("R", "1", "1", "x", "v"), Propagator("R", "1", "1", "x", "w"),
            Propagator("C", "1", "1", "y", "v"), Propagator("C", "2", "2", "w", "y"),
            Propagator("C", "2", "2", "v", "w"),
        ),
        coupling_sum=Rational(-1, 1), rational_prefactor=Rational(1, 1),
        integration_vars=("v", "w"), summation_indices=(), n_response=2,
    )
    return system, (bare, dressed), options


@pytest.mark.parametrize("spatial", [sw.GaussianSpatial(0.91), sw.ExponentialSpatial(0.91)])
def test_positions_match_point_values_and_require_every_c_endpoint(evaluate_xla, spatial):
    from sft_wick.jax import evaluate_wickir_gl_positions

    system, (bare, dressed), options = _position_sweep_model(spatial)
    points = [{}, {"x": -0.2, "y": 0.4}, {"x": 0.33, "y": 2.7}]
    records = [to_ir(term, t_min=system.t_min) for term in (bare, dressed)]
    actual = evaluate_wickir_gl_positions(records, points=points, **options)
    expected = np.array([
        evaluate_numpy(compile_wickir_gl(records, positions=point, **options))
        for point in points
    ])
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0)
    factor = np.array([spatial(abs(p.get("x", 0) - p.get("y", 0))) for p in points])
    np.testing.assert_allclose(actual[:, 0] / actual[0, 0], factor, rtol=1e-14, atol=0)
    np.testing.assert_allclose(actual[:, 1] / actual[0, 1], factor**2, rtol=1e-14, atol=0)

    # Change one spatial endpoint while preserving its pinned clock and component.
    props = list(dressed.propagators)
    props[2] = replace(props[2], spatial_left="x")
    wrong = to_ir(replace(dressed, propagators=tuple(props)), t_min=system.t_min)
    mutated = evaluate_wickir_gl_positions([records[0], wrong], points=points, **options)
    np.testing.assert_allclose(mutated[0], actual[0], rtol=1e-13, atol=0)
    assert np.all(np.abs(mutated[1:, 1] - actual[1:, 1]) > 0.02 * actual[1:, 1])


def test_positions_sweep_refuses_noise_mixtures_and_fixed_bindings(evaluate_xla):
    from sft_wick.jax import evaluate_wickir_gl_positions

    spatial = sw.ExponentialSpatial(0.91)
    system, (bare, _), options = _position_sweep_model(spatial, white=np.eye(2))
    record = to_ir(bare, t_min=system.t_min)
    with pytest.raises(ValueError, match="pure colored"):
        evaluate_wickir_gl_positions([record], points=[{}], **options)

    system, (bare, _), options = _position_sweep_model(spatial)
    recorded = to_ir(bare, t_min=system.t_min, positions={"x": 0.3, "y": 0.2})
    with pytest.raises(ValueError, match="without bound positions"):
        evaluate_wickir_gl_positions([recorded], points=[{}], **options)
    with pytest.raises(ValueError, match="spatial factor leaves the normal"):
        evaluate_wickir_gl_positions([record], points=[{"x": 10000.0}], **options)

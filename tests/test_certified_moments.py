"""Independent finite-start integrals and the output contract of certified evaluation."""

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from math import nextafter

import numpy as np
import pytest

from sft_wick.ext.certified import evaluate, evaluate_ir, filtered_poisson_cumulant
from sft_wick.ir import to_ir
from sft_wick.workflow import (
    ConstantImpulse,
    DiagonalA,
    ExponentialSpatial,
    ExponentialTemporal,
    FieldSpec,
    GaussianNoise,
    GaussianSpatial,
    LocalVertex,
    SeparableTranslation,
    System,
)


def white_mean():
    noise = GaussianNoise(
        SeparableTranslation(
            ExponentialTemporal(lam=0, sigma_t=1), ExponentialSpatial(1)
        ),
        sigma2=ConstantImpulse(1),
    )
    system = System(
        FieldSpec("phi", 1),
        DiagonalA([3.125]),
        noise,
        vertices=(LocalVertex("F", np.ones((1, 1, 1))),),
    )
    expansion = system.expand(("phi(x)",), orders=[1], progress=False)
    props = system.propagators(t_max=1.5, c_closed_form_only=True, progress=False)
    return expansion, props


@pytest.mark.parametrize("n", [None, 8])
def test_white_mean_in_workflow_and_wickir(n):
    pytest.importorskip("flint")
    import mpmath as mp

    expansion, props = white_mean()
    point = dict(positions={"x": 0.5}, t_final=1.5)
    result = evaluate(expansion, props, n_gauss=n, report_bits=None, **point)
    ir = to_ir(expansion.diagrams(1)[0], n_components=1, **point)
    assert result.total == evaluate_ir(
        ir, props, expansion.system.build_coupling_values(), n_gauss=n, report_bits=None
    )
    (row,) = result.per_diagram
    assert row["certified"] and row["tight_lo"] == result.total.lo
    with mp.workdps(80):
        # Integral of R(t,s) * C(s,s) for unit white noise.
        ref = (-mp.expm1(-mp.mpf(3.125) * 1.5)) ** 2 / (2 * mp.mpf(3.125) ** 2)
        assert result.total.lo <= ref <= result.total.hi
    if n is None:
        assert nextafter(result.total.lo, float("inf")) == result.total.hi


def test_wickir_rechecks_spatial_context_and_native_eligibility():
    pytest.importorskip("flint")
    exp, props = white_mean()
    ir = to_ir(exp.diagrams(1)[0], t_final=1)
    bad = deepcopy(ir)
    bad["spatial_structure"]["direction_groups"] = []
    with pytest.raises(ValueError, match="spatial"):
        evaluate_ir(bad, props, exp.system.build_coupling_values())
    with pytest.raises(ValueError, match="static"):
        evaluate_ir(ir, props, {"F": lambda x: 1})


@pytest.mark.parametrize("gamma", [1.0, nextafter(1.0, 2.0), 2.0])
def test_filtered_poisson_resonance(gamma):
    pytest.importorskip("flint")
    import mpmath as mp

    times = (1.0, 1.25, 2.0)
    # Very close rates cancel in the expanded exponential basis.
    kwargs = dict(nu=1.0, h=-1.0, sigma_x=1.0, sigma_t=1.0, gamma=gamma, precision=320)
    result = filtered_poisson_cumulant((0.0, 0.0, 0.0), times, **kwargs)
    with mp.workdps(80):
        delta = mp.mpf(gamma) - 1

        def pulse(t):
            return mp.exp(-t) * (-mp.expm1(-delta * t) / delta if delta else t)

        ref = (
            -mp.mpf(2)
            / 3
            * (
                mp.fprod(pulse(t) for t in times) / 3
                + mp.quad(
                    lambda s: mp.fprod(pulse(t - s) for t in times), [0, min(times)]
                )
            )
        )
        assert result.lo <= result.tight_lo <= ref <= result.tight_hi <= result.hi
        assert (result.hi - result.lo) / abs(ref) < mp.mpf("1e-12")


def test_integer_vertex_residual_and_lossy_white_covariance():
    pytest.importorskip("flint")
    f = np.zeros((2, 2, 2), dtype=np.int64)
    f[0, 0, 0], f[0, 1, 1] = 2**53 + 1, -(2**53)
    noise = SeparableTranslation(ExponentialTemporal(0.0, 1.0), ExponentialSpatial(1.0))
    for diagonal in ([1, 1], [2**53 + 1, 2**53]):
        system = System(
            FieldSpec("phi", 2),
            DiagonalA([0.0, 0.0]),
            GaussianNoise(noise, ConstantImpulse(np.diag(diagonal))),
            vertices=(LocalVertex("F", f),),
        )
        exp = system.expand(("phi_a(x)",), orders=[1], progress=False)
        props = system.propagators(t_max=1.0, progress=False)
        if diagonal[0] == 1:
            # The two Brownian contractions have Var(phi)=s, so their sum
            # integrates to (F000 + F011)/2 even beyond binary64 integers.
            value = evaluate(
                exp, props, positions={"x": 0}, t_final=1.0, report_bits=None
            ).total
            assert value.lo == value.hi == 0.5
        else:
            with pytest.raises(ValueError, match="exactly represented"):
                evaluate(exp, props, positions={"x": 0}, t_final=1.0)


def test_free_covariance_translation_preserves_integer_coordinates():
    pytest.importorskip("flint")
    sys = System(
        FieldSpec("phi", 1),
        DiagonalA([1.0]),
        GaussianNoise(
            SeparableTranslation(ExponentialTemporal(1.0, 1.0), ExponentialSpatial(1.0))
        ),
    )
    exp = sys.expand(("phi(x)", "phi(y)"), orders=[0], progress=False)
    props = sys.propagators(t_max=1.0, progress=False)

    def interval(origin):
        return evaluate(
            exp,
            props,
            positions={"x": [origin + 1, 0.0], "y": [origin, 0.0]},
            t_final=1.0,
            report_bits=None,
        ).total

    assert interval(2**53) == interval(0)


def test_iso_ir_rejects_off_diagonal_noise_before_a_kronecker_zero():
    pytest.importorskip("flint")

    sys = System(
        FieldSpec("phi", 2),
        DiagonalA([1.0, 2.0]),
        GaussianNoise(
            SeparableTranslation(
                ExponentialTemporal(0.0, 1.0), ExponentialSpatial(1.0)
            ),
            ConstantImpulse([[1.0, 0.5], [0.5, 2.0]]),
        ),
    )
    isotropic = replace(sys, linear=DiagonalA([1., 1.]), noise=replace(sys.noise, sigma2=ConstantImpulse(1.)))
    exp = isotropic.expand(("phi_a(x)", "phi_b(y)"), orders=[0], iso_C=True, progress=False)
    props = sys.propagators(t_max=1.0, diag_C=False, progress=False)
    record = to_ir(exp.diagrams(0)[0], iso_C=True, t_final=0.5)
    with pytest.raises(ValueError, match="scalar covariance"):
        evaluate_ir(record, props, {}, fixed_indices={"a": 0, "b": 1})


def test_binary64_endpoints_include_subnormals_and_refuse_overflow():
    flint = pytest.importorskip("flint")
    import sys

    from sft_wick._ball_result import Enclosure

    with flint.ctx.workprec(160):
        for sign in (1, -1):
            small = Enclosure.from_ball(flint.arb((sign, -1080)), None)
            assert (small.lo, small.hi) == tuple(
                sorted((0.0, sign * nextafter(0.0, 1.0)))
            )
            outside = sign * (flint.arb(sys.float_info.max) + flint.arb((1, 968)))
            with pytest.raises(ArithmeticError, match="binary64"):
                Enclosure.from_ball(outside, None)


def brownian_system(n=1):
    return System(
        FieldSpec("phi", n),
        DiagonalA([0] * n),
        GaussianNoise(
            SeparableTranslation(ExponentialTemporal(0, 1), ExponentialSpatial(1)),
            ConstantImpulse(1),
        ),
    )


@pytest.mark.parametrize("n_gauss", [None, 8])
def test_response_position_comparison_uses_exact_coordinates(n_gauss):
    pytest.importorskip("flint")
    system = brownian_system()
    props = system.propagators(t_max=1, c_closed_form_only=True, progress=False)
    exp = system.expand(("phi(x)", "psi(y)"), orders=[0], progress=False)
    point = dict(t_final=1, external_times={"x": 1, "y": 0})
    options = dict(n_gauss=n_gauss, report_bits=None)
    large = 2**53
    for x, y in ((large + 1, np.float64(large)), (np.int64(large + 1), float(large))):
        with pytest.raises(ValueError, match="different positions"):
            evaluate(exp, props, positions={"x": x, "y": y}, **point, **options)

    delta = evaluate(
        exp, props, positions={"x": large, "y": np.float64(large)}, **point, **options
    ).total
    assert delta.lo == delta.hi == 1

    positions = {"x": [large + 1, 2**64], "y": [large + 1, float(2**64)]}
    term = exp.diagrams(0)[0]
    record = to_ir(term, positions=positions, **point)
    assert record["evaluation"]["rejection"] is None
    assert evaluate_ir(record, props, {}, **options) == delta

    # Revalidate diagnostics from older exports that promoted mixed vectors.
    record["evaluation"]["rejection"] = {
        "code": "r_group_position_conflict", "points": ["x", "y"]
    }
    assert evaluate_ir(record, props, {}, **options) == delta

    positions = {"x": [large + 1, 0.0], "y": [float(large), 0.0]}
    record = to_ir(term, positions=positions, **point)
    assert record["evaluation"]["rejection"]["code"] == "r_group_position_conflict"
    record["evaluation"]["rejection"] = None
    with pytest.raises(ValueError):
        evaluate_ir(record, props, {}, **options)


@pytest.mark.parametrize("kernel, reach", [(ExponentialSpatial, 650), (GaussianSpatial, 36)])
def test_colored_cache_requires_exact_spatial_kernel(kernel, reach):
    pytest.importorskip("flint")
    import mpmath as mp

    def model(spatial):
        return replace(
            brownian_system(),
            noise=GaussianNoise(SeparableTranslation(ExponentialTemporal(1, np.inf), spatial)),
        )

    large = 2**53
    source = model(kernel(large + 1))
    exp = source.expand(("phi(x)", "phi(y)"), orders=[0], progress=False)
    matched = model(kernel(np.uint64(large + 1)))
    different_type = GaussianSpatial if kernel is ExponentialSpatial else ExponentialSpatial
    point = dict(positions={"x": reach * large, "y": 0}, t_final=1)
    with mp.workdps(100):
        distance = mp.mpf(reach * large) / (large + 1)
        expected = mp.exp(-distance if kernel is ExponentialSpatial else -distance**2 / 2)
        for n_gauss in (None, 8):
            props = matched.propagators(t_max=1, c_closed_form_only=True, progress=False)
            good = evaluate(exp, props, n_gauss=n_gauss, report_bits=None, **point).total
            assert good.lo <= expected <= good.hi
            for other in (kernel(np.float64(large)), different_type(large + 1)):
                props = model(other).propagators(t_max=1, c_closed_form_only=True, progress=False)
                with pytest.raises(ValueError, match="exactly represent"):
                    evaluate(exp, props, n_gauss=n_gauss, **point)

    endpoints = np.iinfo(np.int64)
    integer_positions = {"x": endpoints.min, "y": endpoints.max}
    wrapped_positions = {
        name: Fraction(np.int64(value)) for name, value in integer_positions.items()
    }
    props = source.propagators(t_max=1, c_closed_form_only=True, progress=False)
    reference = evaluate(exp, props, positions=integer_positions, t_final=1).total
    assert evaluate(exp, props, positions=wrapped_positions, t_final=1).total == reference


@pytest.mark.parametrize("n_gauss", [None, 8])
def test_wickir_checks_phase_and_component_dimension(n_gauss):
    pytest.importorskip("flint")
    options = dict(n_gauss=n_gauss, report_bits=None)
    unit = brownian_system()
    props = unit.propagators(t_max=1, c_closed_form_only=True, progress=False)
    term = unit.expand(("phi(x)", "phi(y)"), orders=[0], progress=False).diagrams(0)[0]
    record = to_ir(term, t_final=1, positions={"x": 0, "y": 0})
    good = evaluate_ir(record, props, {}, **options)
    assert good.lo == good.hi == 1
    for count in ("n_response", "n_external_response"):
        invalid = deepcopy(record)
        invalid["diagram"][count] = 2
        with pytest.raises(ValueError, match="response counts disagree"):
            evaluate_ir(invalid, props, {}, **options)

    for n in (2, 3):
        tensor = np.zeros((n, n, n))
        tensor[0] = np.eye(n)
        system = replace(brownian_system(n), vertices=(LocalVertex("F", tensor),))
        term = system.expand(("phi_a(x)",), orders=[1], progress=False).diagrams(1)[0]
        record = to_ir(term, t_final=1, positions={"x": 0})
        assert "n_components" not in record["evaluation"]
        props = system.propagators(t_max=1, c_closed_form_only=True, progress=False)
        couplings = system.build_coupling_values()
        good = evaluate_ir(record, props, couplings, fixed_indices={"a": 0}, **options)
        assert good.lo <= n / 2 <= good.hi
        bad = deepcopy(record)
        bad["diagram"]["summation_indices"][0][1] = 5 - n
        with pytest.raises(ValueError, match=f"dimension {5 - n}, expected {n}"):
            evaluate_ir(bad, props, couplings, fixed_indices={"a": 0}, **options)


def test_filtered_poisson_preserves_numpy_integer_inputs():
    pytest.importorskip("flint")
    positions = np.array([2**64 - 2, 2**64 - 1], dtype=np.uint64)
    times = np.array([1, 2], dtype=np.int64)
    params = dict(nu=1, h=1, sigma_x=1, sigma_t=1, gamma=1)
    expected = filtered_poisson_cumulant([0, 1], [1, 2], **params, report_bits=None)
    assert expected.tight_lo > 0
    assert filtered_poisson_cumulant(
        positions, times, **{name: np.int64(v) for name, v in params.items()}, report_bits=None
    ) == expected

"""The types of ``functionals`` and time weights without a read-out.

``test_external_functionals.py`` holds the checks of weights together with
read-outs.  Here the component tuple is chosen with ``component_pair``, and the
values are compared with the same reference (``_weighted_reference.py``).
"""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError, dataclass, replace
from functools import lru_cache

import numpy as np
import pytest
from joblib import Parallel, delayed

import sft_wick as sw
import sft_wick._adaptive_gl as adaptive_gl
import sft_wick._dense_contraction as dense_contraction
import sft_wick._factorized_coupling as factorized
import sft_wick.ext._zero_coefficient as zero_coefficient
from sft_wick.ext._weighted_legs import weighted_integrands
from sft_wick.uq.estimators import MomentEstimator, MomentSample
from sft_wick.workflow import ExternalFunctional, Readout, TimeWeight
from sft_wick.workflow.functionals import WeightedLeg
from tests._weighted_cases import (
    COLORED,
    DECAY,
    DENSE,
    GL12,
    LAM,
    SIGMA_T,
    SIGMA_X,
    SIGNED,
    T_DENSE,
    T_END,
    T_LATE,
    T_MIN,
    Weight,
    callable_coupling,
    colored,
    dense,
    evaluate_options,
    record_contractions,
    reference,
    response_leg,
    signed,
)
from tests.test_matrix_r_batched import F_TENSOR, DenseR

ALL_FLAT = {"x": ExternalFunctional(time_weight=TimeWeight()),
            "y": ExternalFunctional(time_weight=TimeWeight())}


def _unit(pair):
    return {leg: tuple(np.eye(2)[a]) for leg, a in zip("xy", pair, strict=True)}


def _evaluate(case, weights, *, order, pair=(0, 1), **options):
    functionals = {
        leg: ExternalFunctional(time_weight=TimeWeight(weight.function))
        for leg, weight in weights.items()
        if isinstance(weight, Weight)
    }
    return case.expansion.evaluate(
        case.props, functionals=functionals, component_pair=pair,
        **evaluate_options(case, weights, order, T_END), **options,
    )


def _legs(weights, t_min):
    return {name: WeightedLeg.on_window(w, t_min, T_END) for name, w in weights.items()}


def _weigh(weight, **options):
    """``colored`` at order 0 with ``weight`` on x and y at ``t_final``."""
    functionals = {"x": ExternalFunctional(time_weight=weight)}
    case = colored()
    return case.expansion.evaluate(
        case.props, functionals=functionals, component_pair=(1, 1),
        **evaluate_options(case, {}, 0, T_END), **{**GL12, **options},
    )


# --------------------------------------------------------------------------
# the types
# --------------------------------------------------------------------------


def test_values_are_stored_as_floats_in_order():
    weight = TimeWeight(
        np.int64(2), support=[0, np.float32(1.5)], breakpoints=[1.25, 0.5, 1.25], t_final=2
    )
    assert (weight.weight, weight.support) == (2.0, (0.0, 1.5))
    assert (weight.breakpoints, weight.t_final) == ((0.5, 1.25), 2.0)
    assert {type(v) for v in (weight.weight, weight.t_final, *weight.support)} == {float}
    assert Readout(np.array([1, -0.4])).coefficients == (1.0, -0.4)
    assert TimeWeight() == TimeWeight(1.0, support=None, breakpoints=(), t_final=None)
    assert TimeWeight(t_final="any").t_final == "any"


@pytest.mark.parametrize("value", [TimeWeight(), Readout([1.0]),
                                   ExternalFunctional(readout=Readout([1.0]))])
def test_the_types_are_frozen(value):
    with pytest.raises(FrozenInstanceError):
        value.weight = 2.0


def test_the_options_of_a_weight_are_keywords():
    with pytest.raises(TypeError):
        TimeWeight(1.0, (0.0, 1.0))
    with pytest.raises(TypeError):
        ExternalFunctional(TimeWeight())


@pytest.mark.parametrize(
    "build,match",
    [
        (lambda: TimeWeight(True), "weight"),
        (lambda: TimeWeight("1.0"), "weight"),
        (lambda: TimeWeight(1.0 + 0.0j), "weight"),
        (lambda: TimeWeight(np.ones(2)), "weight"),
        (lambda: TimeWeight(math.nan), "weight"),
        (lambda: TimeWeight(10**400), "weight"),
        (lambda: TimeWeight(np.timedelta64(1, "ns")), "weight"),
        (lambda: TimeWeight(np.timedelta64(1, "s")), "weight"),
        (lambda: TimeWeight(support=np.array([1, 2], "datetime64[ns]")), r"support\[0\]"),
        (lambda: TimeWeight(breakpoints=np.array([1], "timedelta64[ns]")), r"breakpoints\[0\]"),
        (lambda: TimeWeight(support=(1.0,)), "support"),
        (lambda: TimeWeight(support=(1.0, 1.0)), "support"),
        (lambda: TimeWeight(support=(2.0, 1.0)), "support"),
        (lambda: TimeWeight(support=(0.0, math.inf)), "support"),
        (lambda: TimeWeight(support="01"), "support"),
        (lambda: TimeWeight(support={0.0, 1.0}), "support"),
        (lambda: TimeWeight(breakpoints=1.0), "breakpoints"),
        (lambda: TimeWeight(breakpoints=(1.0, math.nan)), r"breakpoints\[1\]"),
        (lambda: TimeWeight(breakpoints=(False,)), r"breakpoints\[0\]"),
        (lambda: TimeWeight(t_final="all"), "t_final"),
        (lambda: TimeWeight(t_final=True), "t_final"),
        (lambda: TimeWeight(t_final=math.inf), "t_final"),
        (lambda: Readout(()), "coefficients"),
        (lambda: Readout(1.0), "coefficients"),
        (lambda: Readout({1.0, 2.0}), "coefficients"),
        (lambda: Readout((1.0, True)), r"coefficients\[1\]"),
        (lambda: Readout((1.0, math.inf)), r"coefficients\[1\]"),
        (lambda: Readout(np.eye(2)), r"coefficients\[0\]"),
        (lambda: Readout([1.0, [2.0]]), r"coefficients\[1\]"),
        (lambda: Readout(np.array(1.0)), "coefficients"),
        (lambda: Readout(x for x in (1.0, 2.0)), "coefficients"),
        (lambda: ExternalFunctional(), "time_weight"),
        (lambda: ExternalFunctional(time_weight=1.0), "time_weight"),
        (lambda: ExternalFunctional(readout=(1.0, 0.0)), "readout"),
    ],
)
def test_invalid_values_are_refused(build, match):
    with pytest.raises((TypeError, ValueError), match=match):
        build()


# --------------------------------------------------------------------------
# the call
# --------------------------------------------------------------------------


FLAT_X = {"x": ExternalFunctional(time_weight=TimeWeight())}


@pytest.mark.parametrize(
    "functionals,options,match",
    [
        pytest.param({}, {}, "empty", id="empty"),
        pytest.param([("x", FLAT_X["x"])], {}, "mapping", id="not-a-mapping"),
        pytest.param({"x": TimeWeight()}, {}, "'x'", id="not-a-functional"),
        pytest.param({"z": FLAT_X["x"]}, {}, r"'z'.*\['x', 'y'\]", id="unknown-point"),
        pytest.param(FLAT_X, {"integrate_over": "all"}, "integrate_over", id="integrate_over"),
        pytest.param(FLAT_X, {"integrate_over": ()}, "integrate_over", id="nothing-swept"),
        pytest.param(FLAT_X, {"external_times": {"x": 1.0}}, "external_times", id="fixed-too"),
        pytest.param(
            {"x": ExternalFunctional(time_weight=TimeWeight(signed, t_final=T_LATE))}, {},
            "t_final", id="other-t_final",
        ),
        pytest.param(
            {"x": ExternalFunctional(time_weight=TimeWeight(
                signed, t_final=math.nextafter(T_END, 0.0)))}, {},
            "t_final", id="t_final-one-ulp-away",
        ),
    ],
)
def test_invalid_calls_are_refused(functionals, options, match):
    case = colored()
    call = {**evaluate_options(case, {}, 0, T_END), **GL12, **options}
    with pytest.raises((TypeError, ValueError), match=match) as error:
        case.expansion.evaluate(case.props, functionals=functionals, **call)
    assert "functionals" in str(error.value)


def test_two_operators_at_one_point_are_refused():
    case = colored()
    system = case.expansion.system
    expansion = system.expand(("phi_a(x)", "phi_b(x)"), orders=[0], progress=False)
    with pytest.raises(ValueError, match="functionals.*'x'"):
        expansion.evaluate(
            case.props, positions={"x": 0.0}, t_final=T_END, functionals=FLAT_X, **GL12
        )


@pytest.mark.parametrize("t_final", [None, "any", T_END])
def test_the_declared_t_final_may_be_omitted_any_or_equal(t_final):
    assert _weigh(TimeWeight(signed, t_final=t_final)).total == _weigh(TimeWeight(signed)).total


def test_a_constant_weight_does_not_depend_on_t_final():
    assert _weigh(TimeWeight(2.0, t_final=T_LATE)).total == 2.0 * _weigh(TimeWeight()).total


def test_wrappers_that_forward_options_refuse_functionals():
    case = colored()
    common = dict(orders=0, propagators=case.props, positions=case.positions, t_final=T_END)
    with pytest.raises(ValueError, match="sensitivity does not support functionals"):
        case.expansion.system.sensitivity(
            ("phi_a(x)", "phi_b(y)"), {"g": ("gamma", 0)}, functionals=FLAT_X, **common
        )
    estimator = MomentEstimator((0, 0), (1.0, 1.5), (MomentSample((0.0, 0.4)),))
    with pytest.raises(TypeError, match="functionals are not supported"):
        case.expansion.covariance(estimator, estimator, case.props, functionals=FLAT_X)


def test_covariance_takes_functionals_none_as_the_call_without_it():
    """As ``evaluate`` and ``sensitivity`` do; an empty mapping is still refused."""
    case = colored()
    estimator = MomentEstimator((0, 0), (1.0, 1.5), (MomentSample((0.0, 0.4)),))
    plain = case.expansion.covariance(estimator, estimator, case.props, order=0, n_time=2)
    assert plain.total != 0.0
    assert case.expansion.covariance(
        estimator, estimator, case.props, order=0, n_time=2, functionals=None) == plain
    with pytest.raises(TypeError, match="functionals are not supported"):
        case.expansion.covariance(estimator, estimator, case.props, functionals={})


def test_prepared_integrands_are_refused():
    """Other callers pass their own integrands, which carry no weight."""
    case = colored()
    with pytest.raises(ValueError, match="functionals"):
        case.expansion.evaluate(
            case.props, functionals=FLAT_X, _prepared=object(),
            **evaluate_options(case, {}, 0, T_END), **GL12,
        )


# --------------------------------------------------------------------------
# the weight function
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "weight",
    [
        pytest.param(lambda t: 1.0, id="scalar"),
        pytest.param(lambda t: t[:, None], id="extra-axis"),
        pytest.param(lambda t: t[1:], id="too-short"),
        pytest.param(lambda t: t > 1.0, id="boolean"),
        pytest.param(lambda t: t + 0j, id="complex"),
        pytest.param(lambda t: t.astype(object), id="object"),
        pytest.param(lambda t: t.astype(str), id="string"),
        pytest.param(lambda t: np.where(t > 1.0, np.nan, t), id="nan"),
        pytest.param(lambda t: np.where(t > 1.0, np.inf, t), id="inf"),
        pytest.param(lambda t: None, id="none"),
        pytest.param(lambda t: [1.0, [2.0]], id="ragged"),
        pytest.param(lambda t: np.ma.masked_greater(t, 1.0), id="masked"),
    ],
)
@pytest.mark.parametrize("method", ["gauss_legendre", "qmc_vectorized", "qmc_scalar", "nquad"])
def test_invalid_weight_values_are_refused(weight, method):
    with pytest.raises((TypeError, ValueError), match="functionals.*'x'"):
        _weigh(TimeWeight(weight), method=method, n_samples=2**6)


@pytest.mark.parametrize("method", ["gauss_legendre", "qmc_vectorized", "qmc_scalar", "nquad"])
def test_the_weight_receives_its_own_times(method):
    """Writing into the argument changes neither this weight nor the propagators."""
    seen = []

    def writes(t):
        seen.append((type(t), t.dtype, t.ndim, bool(t.min() >= T_MIN and t.max() <= T_END)))
        values = t - 1.2
        t[:] = -1.0
        return values

    options = dict(method=method, n_samples=2**6)
    assert _weigh(TimeWeight(writes), **options).total == _weigh(
        TimeWeight(signed), **options).total
    assert set(seen) == {(np.ndarray, np.dtype(np.float64), 1, True)}


@pytest.mark.filterwarnings("ignore:.*response propagator is retarded")
@pytest.mark.parametrize(
    "method,order",
    [("gauss_legendre", 0), ("gauss_legendre", 2), ("qmc_vectorized", 0),
     ("qmc_vectorized", 2), ("qmc_scalar", 0), ("qmc_scalar", 2), ("nquad", 0)],
)
def test_a_weight_is_not_called_where_its_leg_has_no_range(method, order):
    """x must be later than the response leg, which is fixed after ``t_final``.

    The batched integrators place such samples at that later time, outside
    the window, with a Jacobian of 0.
    """

    def refuse(t):
        raise AssertionError(f"called at {t}")

    weights = {"x": replace(SIGNED, function=refuse), "y": T_LATE}
    result = _evaluate(response_leg(), weights, order=order, method=method, n_samples=2**6)
    assert result.total == 0.0


def test_the_response_warning_names_a_time_weight():
    """With ``functionals``, ``integrate_over`` is refused, so it is no remedy."""
    with pytest.warns(UserWarning, match="retarded.*TimeWeight in `functionals`"):
        _evaluate(response_leg(), {"x": SIGNED, "y": T_LATE}, order=0, **GL12)


def test_the_scalar_integrand_is_zero_outside_the_window():
    """SciPy before 1.17 evaluates ``quad`` on an empty interval."""

    def refuse(t):
        raise AssertionError(f"called at {t}")

    case = colored()
    term = case.expansion.diagrams(0)[0]
    (integrand,) = weighted_integrands(
        [term], {}, {"a": 1, "b": 1}, _legs({"x": TimeWeight(refuse)}, T_MIN)
    )
    directions = integrand._resolve_group_x(
        integrand.spatial, case.positions, 0.0, where="test"
    )
    for x in (math.nextafter(T_MIN, 0.0), math.nextafter(T_END, T_LATE), T_LATE):
        assert integrand.evaluate({"x": x, "y": T_LATE}, directions, case.props.cache) == 0.0
    with pytest.raises(AssertionError, match="called"):
        integrand.evaluate({"x": T_END, "y": T_LATE}, directions, case.props.cache)


def test_parallel_workers_receive_the_weight_function():
    shift = 1.2
    weights = {"x": replace(SIGNED, function=lambda t: t - shift), "y": DECAY}
    serial, parallel = (
        _evaluate(colored(), weights, order=2, method="gauss_legendre", n_gauss=6, n_jobs=n)
        for n in (1, 2)
    )
    assert parallel.per_diagram == serial.per_diagram


TWO_TUPLES = (({"a": 0, "b": 1}, (("x", 1.0), ("y", 0.3))),
              ({"a": 1, "b": 0}, (("x", -0.4), ("y", 1.0))))


@pytest.mark.parametrize("readouts", [None, TWO_TUPLES], ids=["one-tuple", "read-out"])
@pytest.mark.parametrize("case", [dense, callable_coupling])
def test_workers_receive_plain_arrays(case, readouts):
    """joblib sends a large array as a memmap, which ``einsum`` would decline.

    The plan of a callable coupling would also stop reusing its static
    tensors.  ``max_nbytes`` makes every array large.
    """
    case = case()
    terms = [term for term in case.expansion.diagrams(2)
             if not case.k or case.expansion._vertex_type_label(term) == "FK"]
    (integrand,) = weighted_integrands(
        terms[:1], case.expansion.system.build_coupling_values(), {"a": 0, "b": 1},
        _legs({"x": TimeWeight(signed)}, case.model.t_min), "einsum", readouts=readouts,
    )

    def kinds(ig):
        arrays = [array for child in ig.children for array in (
            child.dynamic_coupling.static_values.values() if child.dynamic_coupling
            else [vars(child)["coupling_array"]])]
        return {type(array).__name__ for array in arrays}

    assert Parallel(n_jobs=2, max_nbytes=1)(
        delayed(kinds)(integrand) for _ in range(2)
    ) == [{"ndarray"}, {"ndarray"}]


def test_integer_weights_are_converted():
    assert _weigh(TimeWeight(lambda t: np.full(t.shape, 3))).total == pytest.approx(
        3.0 * _weigh(TimeWeight()).total, rel=1e-15, abs=0
    )


# --------------------------------------------------------------------------
# values
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({**GL12, "gl_chunk_size": 500}, id="chunked"),
        pytest.param({**GL12, "gl_chunk_size": None}, id="eager"),
        pytest.param({**GL12, "gl_error": True}, id="gl_error"),
        pytest.param({"method": "qmc_vectorized", "n_samples": 2**8}, id="qmc"),
        pytest.param({"method": "qmc_vectorized", "n_samples": 2**8, "qmc_replicas": 4},
                     id="replicas"),
        pytest.param({"method": "qmc_vectorized", "n_samples": 2**8, "qmc_replicas": 8,
                      "qmc_heavy_tail": True}, id="heavy-tail"),
        pytest.param({"method": "qmc_scalar", "n_samples": 2**5}, id="scalar"),
        pytest.param({**GL12, "n_gauss": 6, "propagator_cache_bytes": 2**20,
                      "propagator_cache_contract": "fixed_model"}, id="propagator-cache"),
        pytest.param({**GL12, "n_gauss": 6, "contraction_backend": "einsum"}, id="einsum"),
        pytest.param({**GL12, "n_gauss": 6, "contraction_backend": "factorized"},
                     id="factorized"),
        # Two diagrams or fewer run serially, so this case takes all of them.
        pytest.param({**GL12, "n_gauss": 6, "n_jobs": 2, "vertex_types": None},
                     id="two-jobs"),
    ],
)
@pytest.mark.parametrize("case", [colored, callable_coupling])
def test_a_weight_of_one_is_integrate_over_all(case, options):
    """Every value and error is bitwise the same."""
    case = case()
    call = {"component_pair": (0, 1), **evaluate_options(case, {}, 2, T_END), **options}
    weighted = case.expansion.evaluate(case.props, functionals=ALL_FLAT, **call)
    plain = case.expansion.evaluate(case.props, integrate_over="all", **call)
    assert weighted.total == plain.total != 0.0
    # A diagnosis of heavy tails replaces an error by NaN.
    np.testing.assert_equal(weighted.per_diagram, plain.per_diagram)
    np.testing.assert_equal(weighted.qmc_diagnostics, plain.qmc_diagnostics)


LAG = 0.31


@lru_cache(maxsize=None)
def _delayed():
    """``<phi(x)>`` at order 1, whose vertex reads the field ``LAG`` earlier."""
    system = sw.System(
        field=sw.FieldSpec("phi", n_components=1),
        linear=sw.DiagonalA(gamma=[0.8]),
        noise=sw.GaussianNoise(kappa2=sw.SeparableTranslation(
            temporal=sw.ExponentialTemporal(lam=LAM, sigma_t=SIGMA_T),
            spatial=sw.ExponentialSpatial(sigma_x=SIGMA_X),
        )),
        grouped_vertices=[
            sw.GroupedVertex("F", ("psi", "phi", "phi"), np.ones((1, 1, 1)), (0, 1, 1),
                             group_lags=((1, 0, LAG),))
        ],
        t_min=T_MIN,
    )
    return (
        system.expand(("phi(x)",), orders=[1], progress=False),
        system.propagators(t_max=T_END, n_grid_t=8, c_closed_form_only=True, progress=False),
    )


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({**GL12, "n_gauss": 6}, id="eager"),
        pytest.param({**GL12, "n_gauss": 6, "gl_chunk_size": 7}, id="chunked"),
        pytest.param({"method": "qmc_vectorized", "n_samples": 2**8}, id="qmc"),
        pytest.param({"method": "qmc_scalar", "n_samples": 2**6}, id="scalar"),
    ],
)
def test_a_delayed_vertex_and_a_weight_of_one(options):
    expansion, props = _delayed()
    call = dict(positions={"x": 0.0}, t_final=T_END, orders=[1], **options)

    def inside(t):
        assert t.size and T_MIN <= t.min() and t.max() <= T_END
        return np.ones_like(t)

    plain = expansion.evaluate(props, integrate_over="all", **call)
    weighted = expansion.evaluate(
        props, functionals={"x": ExternalFunctional(time_weight=TimeWeight(inside))}, **call
    )
    assert weighted.total == plain.total != 0.0


def test_a_weight_receives_the_time_of_its_leg():
    """The vertex time and its delayed time lie in the window too.

    The reference integrates ``(t - 1.2) <phi(t)>`` over separate
    evaluations, in two pieces: the first ``LAG`` after ``t_min`` gives 0.
    """
    expansion, props = _delayed()
    call = dict(positions={"x": 0.0}, orders=[1], **GL12)
    nodes, weights = np.polynomial.legendre.leggauss(12)
    expected = 0.0
    for start, stop in ((T_MIN, T_MIN + LAG), (T_MIN + LAG, T_END)):
        for node, weight in zip(nodes, weights, strict=True):
            t = start + (stop - start) * (node + 1) / 2
            value = expansion.evaluate(props, t_final=t, **call).total
            expected += weight * (stop - start) / 2 * signed(t) * value
    weighted = {"x": ExternalFunctional(time_weight=TimeWeight(signed))}
    result = expansion.evaluate(props, functionals=weighted, t_final=T_END, **call)
    assert result.total == pytest.approx(expected, rel=1e-10, abs=0)


def test_a_callable_coupling_in_chunks():
    case = callable_coupling()
    result = _evaluate(case, COLORED, order=2, gl_chunk_size=500, **GL12)
    assert result.total == pytest.approx(
        reference(case, COLORED, order=2, readouts=_unit((0, 1))), rel=1e-10, abs=0
    )


def test_a_callable_coupling_in_workers():
    """Two diagrams or fewer run serially, so this call takes all of them."""
    case = callable_coupling()
    functionals = {
        "x": ExternalFunctional(time_weight=TimeWeight(lambda t: t - 1.2)),
        "y": ExternalFunctional(time_weight=TimeWeight(2.0)),
    }
    serial, parallel = (
        case.expansion.evaluate(
            case.props, positions=case.positions, t_final=T_END, orders=[2],
            component_pair=(0, 1), functionals=functionals, method="gauss_legendre",
            n_gauss=6, n_jobs=n,
        )
        for n in (1, 2)
    )
    assert len(serial.per_diagram) > 2
    assert parallel.per_diagram == serial.per_diagram


@pytest.mark.parametrize("method", ["gauss_legendre", "qmc_vectorized", "qmc_scalar", "nquad"])
@pytest.mark.parametrize("x,y", [(2.0**-1000, 2.0**1000), (2.0**1000, 2.0**-1000)])
def test_weights_of_very_different_size(x, y, method):
    """A product that underflows must not be amplified by the next weight.

    On this short window the samples are about 1e-13, so multiplying them
    by ``2**-1000`` first would leave a subnormal number.
    """
    case, t_final = colored(), T_MIN + 1e-3
    options = dict(method=method, n_samples=2**6, component_pair=(1, 1),
                   **evaluate_options(case, {}, 0, t_final))
    product = case.expansion.evaluate(case.props, functionals={
        "x": ExternalFunctional(time_weight=TimeWeight(x)),
        "y": ExternalFunctional(time_weight=TimeWeight(lambda t: np.full(t.shape, y))),
    }, **options)
    plain = case.expansion.evaluate(case.props, functionals=ALL_FLAT, **options)
    assert product.total == plain.total != 0.0


@pytest.mark.parametrize(
    "case,weights,order,pair",
    [
        pytest.param(colored, COLORED, 0, (1, 1), id="order-0"),
        pytest.param(colored, COLORED, 2, (0, 1), id="order-2"),
        pytest.param(colored, {"x": SIGNED, "y": 1.3}, 2, (0, 1), id="y-earlier"),
        pytest.param(colored, {"x": T_LATE, "y": DECAY}, 2, (0, 1), id="x-later"),
        pytest.param(dense, DENSE, 0, (0, 1), id="dense-0"),
        pytest.param(dense, DENSE, 2, (0, 1), id="dense-2"),
        pytest.param(response_leg, DENSE, 0, (0, 1), id="response-leg-0"),
        pytest.param(response_leg, DENSE, 2, (0, 1), id="response-leg-2"),
        pytest.param(callable_coupling, COLORED, 2, (0, 1), id="callable-coupling"),
    ],
)
def test_gauss_legendre(case, weights, order, pair):
    case = case()
    result = _evaluate(case, weights, order=order, pair=pair, **GL12)
    assert result.total == pytest.approx(
        reference(case, weights, order=order, readouts=_unit(pair)), rel=1e-10, abs=0
    )


@pytest.mark.parametrize(
    "case,weights,order,pair",
    [
        pytest.param(colored, COLORED, 0, (1, 1), id="order-0"),
        pytest.param(response_leg, DENSE, 0, (0, 1), id="response-leg"),
    ],
)
def test_nquad(case, weights, order, pair):
    case = case()
    result = _evaluate(case, weights, order=order, pair=pair, method="nquad")
    assert result.total == pytest.approx(
        reference(case, weights, order=order, readouts=_unit(pair)), rel=1e-9, abs=0
    )


@pytest.mark.parametrize(
    "case,weights,order,pair,options",
    [
        pytest.param(colored, COLORED, 0, (1, 1),
                     {"method": "qmc_vectorized", "n_samples": 2**15}, id="order-0"),
        pytest.param(colored, COLORED, 2, (0, 1),
                     {"method": "qmc_vectorized", "n_samples": 2**15}, id="order-2"),
        pytest.param(colored, COLORED, 0, (1, 1),
                     {"method": "qmc_scalar", "n_samples": 2**12}, id="scalar"),
        pytest.param(callable_coupling, COLORED, 2, (0, 1),
                     {"method": "qmc_vectorized", "n_samples": 2**15,
                      "qmc_coupling_chunk_size": 512}, id="callable-coupling"),
        pytest.param(callable_coupling, COLORED, 2, (0, 1),
                     {"method": "qmc_scalar", "n_samples": 2**12},
                     id="callable-coupling-scalar"),
        pytest.param(response_leg, DENSE, 2, (0, 1),
                     {"method": "qmc_vectorized", "n_samples": 2**15}, id="response-leg"),
    ],
)
def test_qmc(case, weights, order, pair, options):
    case = case()
    ref = reference(case, weights, order=order, readouts=_unit(pair))
    result = _evaluate(
        case, weights, order=order, pair=pair, qmc_replicas=16, seed=7, **options
    )
    assert result.error < 2e-2 * abs(ref)
    assert abs(result.total - ref) < 5 * result.error


@pytest.mark.parametrize("backend", ["einsum", "factorized"])
def test_the_contraction_backend_is_used_as_without_weights(backend, monkeypatch):
    """Where a backend costs more it falls back to ``ordered``, so calls are counted."""
    contractions = record_contractions(monkeypatch)
    case = dense()
    call = dict(
        component_pair=(0, 1), method="gauss_legendre", n_gauss=8,
        contraction_backend=backend, **evaluate_options(case, {}, 2, T_END),
    )
    plain = case.expansion.evaluate(case.props, integrate_over="all", **call)
    expected = sum(contractions)
    contractions.clear()
    weighted = case.expansion.evaluate(case.props, functionals=ALL_FLAT, **call)
    assert sum(contractions) == expected > 0
    assert weighted.per_diagram == plain.per_diagram


def test_the_contraction_budget_is_used(monkeypatch):
    contractions = record_contractions(monkeypatch)
    case = dense()
    for limit, used in ((1, False), (2**26, True)):
        contractions.clear()
        case.expansion.evaluate(
            case.props, functionals=ALL_FLAT, component_pair=(0, 1), method="gauss_legendre",
            n_gauss=8, contraction_backend="einsum", contraction_max_bytes=limit,
            **evaluate_options(case, {}, 2, T_END),
        )
        assert contractions and any(contractions) == used


def test_the_factorized_budget_is_used():
    """A factorized child takes its budget from its builder only."""
    case = dense()
    call = dict(
        component_pair=(0, 1), method="gauss_legendre", n_gauss=6,
        contraction_backend="factorized", contraction_max_bytes=1000,
        **evaluate_options(case, {}, 2, T_END),
    )
    for legs in ({"integrate_over": "all"}, {"functionals": ALL_FLAT}):
        with pytest.raises(ValueError, match="contraction_max_bytes=1000"):
            case.expansion.evaluate(case.props, **legs, **call)


def test_the_automatic_rule_counts_the_nodes_of_every_piece(monkeypatch):
    """The first piece of 4 x 4 nodes uses the whole limit."""
    monkeypatch.setattr(adaptive_gl, "_MAX_POINTS", 16)
    case = colored()
    call = dict(component_pair=(1, 1), method="gauss_legendre", n_gauss="auto",
                **evaluate_options(case, {}, 0, T_END))
    for legs in ({"integrate_over": "all"}, {"functionals": ALL_FLAT}):
        with pytest.raises(ValueError, match="across kink pieces"):
            case.expansion.evaluate(case.props, **legs, **call)


@dataclass(frozen=True)
class BandC:
    """A constant covariance while both times lie in ``band``, and 0 elsewhere."""

    band: tuple[float, float]
    n: int = 2
    has_diagonal_kink = False

    def __call__(self, n1, t1, n2, t2):
        inside = [(self.band[0] < np.asarray(t)) & (np.asarray(t) < self.band[1])
                  for t in (t1, t2)]
        on = np.logical_and(*np.broadcast_arrays(*inside)).astype(float)
        return on[..., None, None] * (0.3 + 0.7 * np.eye(self.n))


@pytest.mark.parametrize("weight", [1.0, np.ones_like], ids=["constant", "function"])
@pytest.mark.parametrize(
    "backend,counted",
    [("ordered", True), ("einsum", True), ("factorized", True), ("factorized", False)],
)
def test_the_automatic_rule_does_not_return_a_false_zero(
    backend, counted, weight, monkeypatch
):
    """Every node misses a narrow covariance, and the coefficient is not 0.

    A factorized integrand holds a zero placeholder until it builds its
    coefficient, which must not be taken for a coefficient of 0.  When its
    budget is too small to count the nonzero entries, the count is 0, which
    is only a lower bound.
    """
    if not counted:
        monkeypatch.setattr(factorized, "coefficient_pattern", lambda *args: (0, None))
    for tensor, zero in ((F_TENSOR, False), (np.zeros_like(F_TENSOR), True)):
        system = sw.System(
            field=sw.FieldSpec("phi", n_components=2),
            linear=sw.ExplicitR(DenseR(), iso_R=False),
            noise=dense().expansion.system.noise,
            vertices=[sw.LocalVertex("F", tensor)],
            t_min=T_DENSE,
        )
        props = system.propagators(
            t_max=T_END, c_closed_form=BandC((1.3, 1.3003)), c_closed_form_only=True,
            c_closed_form_vectorized=True, diag_C=False, progress=False,
        )
        expansion = system.expand(
            ("phi_a(x)",), orders=[1], diag_R=False, diag_C=False, progress=False
        )
        call = dict(
            positions={"x": 0.0}, t_final=T_END, component_pair=(0,), gl_tol=1e-3,
            functionals={"x": ExternalFunctional(time_weight=TimeWeight(weight))},
            method="gauss_legendre", n_gauss="auto", contraction_backend=backend,
        )
        if zero:
            assert expansion.evaluate(props, **call).total == 0.0
        else:
            with pytest.raises(ValueError, match="sampled only zeros"):
                expansion.evaluate(props, **call)


def _vanishing_product():
    """Components 2 and 3 are driven by 0 and 1 only, so ``F[a, i, j] F[i, k, l]`` is 0.

    Neither factor is 0 throughout.  Returns the expansion, its propagators
    and the arguments of an automatic evaluation of ``<phi_3 phi_0>``.
    """
    tensor = np.zeros((4, 4, 4))
    tensor[2:, :2, :2] = np.random.default_rng(0).uniform(0.5, 1.0, (2, 2, 2))
    system = sw.System(
        field=sw.FieldSpec("phi", n_components=4),
        linear=sw.DiagonalA(gamma=[1.0, 1.1, 1.2, 1.3]),
        noise=sw.GaussianNoise(kappa2=sw.SeparableTranslation(
            sw.ExponentialTemporal(1.0, 1.0), sw.ExponentialSpatial(1.0)
        )),
        vertices=[sw.LocalVertex("F", tensor)],
        t_min=T_MIN,
    )
    props = system.propagators(
        t_max=T_END, c_closed_form=BandC((0.0, 3.0), 4), c_closed_form_only=True,
        c_closed_form_vectorized=True, diag_C=False, progress=False,
    )
    expansion = system.expand(
        ("phi_a(x)", "phi_b(y)"), orders=[2], diag_C=False, progress=False
    )
    call = dict(positions={"x": 0.0, "y": 0.0}, t_final=T_END, component_pair=(3, 0),
                method="gauss_legendre", n_gauss="auto")
    return expansion, props, call


@pytest.mark.parametrize(
    "backend,counted",
    [("ordered", True), ("factorized", True), ("factorized", False)],
)
def test_the_automatic_rule_returns_a_zero_that_no_factor_shows(
    backend, counted, monkeypatch
):
    """The coefficient is 0 with or without a count of the nonzero entries."""
    if not counted:
        monkeypatch.setattr(factorized, "coefficient_pattern", lambda *args: (0, None))
    expansion, props, call = _vanishing_product()
    result = expansion.evaluate(
        props, functionals=FLAT_X, contraction_backend=backend, **call
    )
    assert result.total == 0.0 and len(result.per_diagram) > 1


@pytest.mark.parametrize("forced", [True, False], ids=["factorized", "dense-when-cheaper"])
def test_a_weighted_zero_is_proved_as_an_unweighted_one(forced, monkeypatch):
    """The coefficient is 0, but its proof exceeds the work limit.

    With the factorized contraction forced, neither leg builds the dense
    coefficient, and both raise.  Otherwise a factorized integrand builds it
    while sampling where that is cheaper, and its zeros show without a
    proof.  The automatic rule tests the child of a weighted leg after it
    has sampled, so the two legs agree.
    """
    if forced:
        monkeypatch.setattr(dense_contraction, "backend_is_cheaper", lambda backend, ordered: True)
    monkeypatch.setattr(zero_coefficient, "_MAX_WORK", 0)
    expansion, props, call = _vanishing_product()
    outcomes = []
    for legs in ({"integrate_over": ["x"]}, {"functionals": FLAT_X}):
        try:
            result = expansion.evaluate(props, contraction_backend="factorized", **legs, **call)
        except ValueError as error:
            assert "sampled only zeros" in str(error)
            outcomes.append("refused")
        else:
            outcomes.append(result.total)
    assert outcomes[1] == outcomes[0]
    if forced:
        assert outcomes == ["refused", "refused"]


# --------------------------------------------------------------------------
# the rounding budget of the automatic rule
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "weights",
    [{"x": TimeWeight(signed)}, {"x": TimeWeight(signed), "y": TimeWeight(2.0)}],
    ids=["one", "two"],
)
def test_the_rounding_budget_counts_each_weight_once(weights):
    """Some order-2 diagrams are split, and each piece is observed once.

    ``dimensions`` stands for two operations, so one or two weights add one
    to it.  The underflow check reads the samples before they are weighted.
    """
    case = colored()
    terms = case.expansion.diagrams(2)
    values = case.expansion.system.build_coupling_values()
    weighted = weighted_integrands(
        terms, values, {"a": 0, "b": 1}, _legs(weights, T_MIN)
    )

    def observe(integrands):
        calls = []
        for integrand in integrands:
            integrand.integrate_moment_gauss_legendre(
                T_END, case.props.cache, t_min=T_MIN, n_gauss=4, positions=case.positions,
                integrate_over="all", _observe_gl_terms=lambda *args: calls.append(args),
            )
        return calls

    observed, plain = observe(weighted), observe([ig.children[0] for ig in weighted])
    assert len(observed) == len(plain) > len(terms)
    for (_, dimensions, before), (_, plain_dimensions, samples) in zip(
        observed, plain, strict=True
    ):
        assert dimensions == plain_dimensions + 1
        np.testing.assert_array_equal(before, samples)
    assert any(np.any(samples) for _, _, samples in plain)

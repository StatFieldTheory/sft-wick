"""Breakpoints, supports and exact zeros of time weights, without a read-out.

``test_time_weights.py`` holds the types and the smooth weights.  The values
are compared with the same reference (``_weighted_reference.py``), except for
delayed vertices, which are compared with an outer quadrature of separate
evaluations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import pytest

import sft_wick as sw
from sft_wick.ext._weighted_legs import weighted_integrands
from sft_wick.workflow import ExternalFunctional, TimeWeight
from sft_wick.workflow.functionals import leg_weights
from tests._weighted_cases import (
    DECAY,
    F,
    FLAT,
    FLAT_TERMS,
    GL12,
    LAM,
    QUADRATIC,
    SIGMA_T,
    SIGMA_X,
    SIGNED,
    SIGNED_TERMS,
    STEP,
    STEP_ON_SUPPORT,
    T_DENSE,
    T_END,
    T_LATE,
    T_MIN,
    Weight,
    callable_coupling,
    colored,
    decay,
    dense,
    dense_weight,
    evaluate_options,
    noise,
    reference,
    response_leg,
    signed,
    smooth,
    step,
)

#: :data:`STEP` on the window of the dense model.
DENSE_STEP = replace(
    STEP, pieces=((T_DENSE, 1.1, FLAT_TERMS), (1.1, T_END, ((2.5, 0, 0),)))
)
INSIDE = (math.nextafter(T_MIN, T_END), math.nextafter(T_END, T_MIN))
OUTSIDE = (math.nextafter(T_MIN, 0.0), math.nextafter(T_END, T_LATE))


def _unit(pair):
    return {leg: tuple(np.eye(2)[a]) for leg, a in zip("xy", pair, strict=True)}


def _functionals(weights):
    return {
        leg: ExternalFunctional(time_weight=TimeWeight(
            weight.function, support=weight.support, breakpoints=weight.breakpoints
        ))
        for leg, weight in weights.items()
        if isinstance(weight, Weight)
    }


def _evaluate(case, weights, *, order, pair=(0, 1), t_final=T_END, **options):
    return case.expansion.evaluate(
        case.props, functionals=_functionals(weights), component_pair=pair,
        **evaluate_options(case, weights, order, t_final), **options,
    )


def _check(case, weights, order, *, rel=1e-10, **options):
    """``order`` 0 vanishes for (0, 1) unless the covariance mixes components."""
    pair = (0, 1) if order or case.model.white is not None else (1, 1)
    result = _evaluate(case, weights, order=order, pair=pair, **options)
    assert result.total == pytest.approx(
        reference(case, weights, order=order, readouts=_unit(pair)), rel=rel, abs=0
    )


# --------------------------------------------------------------------------
# breakpoints
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n_gauss", [12, 16, 20])
def test_a_declared_breakpoint_keeps_spectral_convergence(n_gauss):
    _check(colored(), {"x": QUADRATIC, "y": STEP}, 0, rel=1e-12,
           method="gauss_legendre", n_gauss=n_gauss)


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize(
    "case,weights",
    [
        pytest.param(colored, {"x": QUADRATIC, "y": STEP}, id="no-fixed-leg"),
        pytest.param(colored, {"x": 1.3, "y": STEP}, id="earlier-fixed-leg"),
        pytest.param(colored, {"x": STEP, "y": T_LATE}, id="later-fixed-leg"),
        pytest.param(colored, {"x": STEP_ON_SUPPORT, "y": 1.1}, id="fixed-at-the-break"),
        pytest.param(dense, {"x": dense_weight(SIGNED), "y": DENSE_STEP}, id="dense"),
        pytest.param(response_leg, {"x": DENSE_STEP, "y": dense_weight(SIGNED)},
                     id="field-of-a-response"),
        pytest.param(response_leg, {"x": dense_weight(DECAY), "y": DENSE_STEP},
                     id="response"),
    ],
)
def test_breakpoints_reach_the_other_times(case, weights, order):
    _check(case(), weights, order, **GL12)


@pytest.mark.parametrize("chunk", [None, 500])
def test_a_breakpoint_beside_a_callable_coupling(chunk):
    _check(callable_coupling(), {"x": SIGNED, "y": STEP}, 2, gl_chunk_size=chunk, **GL12)


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize(
    "breakpoints",
    [
        pytest.param((T_MIN, T_END), id="ends"),
        pytest.param(INSIDE, id="one-ulp-inside"),
        pytest.param(OUTSIDE, id="one-ulp-outside"),
        pytest.param((-3.0, 0.2, 2.1, 50.0), id="outside"),
        pytest.param((1.4, 1.4, 0.9), id="repeated-and-unsorted"),
    ],
)
def test_breakpoints_do_not_change_a_smooth_weight(breakpoints, order):
    weights = {"x": replace(SIGNED, breakpoints=breakpoints),
               "y": replace(DECAY, breakpoints=breakpoints[:1])}
    _check(colored(), weights, order, **GL12)


def _steps_from(t, n):
    """``t`` moved by ``n`` rounding steps."""
    for _ in range(abs(n)):
        t = math.nextafter(t, math.copysign(math.inf, n))
    return t


@pytest.mark.parametrize("steps", [1, 8])
@pytest.mark.parametrize(
    "x,y",
    [
        pytest.param({"breakpoints": ("start",)}, {}, id="t_min"),
        pytest.param({"breakpoints": ("stop",)}, {}, id="t_final"),
        pytest.param({"breakpoints": (1.1, "1.1")}, {}, id="two-breakpoints"),
        pytest.param({"support": (0.9, 1.7), "breakpoints": ("0.9",)}, {}, id="support-start"),
        pytest.param({"support": (0.9, 1.7), "breakpoints": ("-1.7",)}, {}, id="support-end"),
        pytest.param({"breakpoints": (1.1,)}, {"breakpoints": ("1.1",)}, id="other-leg"),
        pytest.param({"breakpoints": ("1.3",)}, 1.3, id="fixed-leg"),
    ],
)
def test_cuts_that_differ_by_rounding_are_one(x, y, steps):
    """``auto`` refuses a piece of a few rounding steps, and a cut is no error.

    A text is the number it names, moved by ``steps`` (by ``-steps`` after a
    minus sign).
    """
    moved = {"start": _steps_from(T_MIN, steps), "stop": _steps_from(T_END, -steps)}

    def weight(options):
        times = tuple(
            t if not isinstance(t, str) else moved[t] if t in moved
            else _steps_from(abs(float(t)), int(math.copysign(steps, float(t))))
            for t in options.get("breakpoints", ())
        )
        return ExternalFunctional(time_weight=TimeWeight(
            signed, support=options.get("support"), breakpoints=times
        ))

    case = colored()
    functionals = {"x": weight(x)}
    fixed = {"y": y} if isinstance(y, float) else {}
    if not fixed:
        functionals["y"] = weight(y)
    call = dict(functionals=functionals, component_pair=(1, 1), method="gauss_legendre",
                **evaluate_options(case, fixed, 0, T_END))
    exact = case.expansion.evaluate(case.props, n_gauss=20, **call).total
    automatic = case.expansion.evaluate(case.props, n_gauss="auto", gl_tol=1e-6, **call)
    assert abs(automatic.total - exact) <= automatic.error < 2e-6 * abs(exact)


def _tw(weight, **declared):
    return ExternalFunctional(time_weight=TimeWeight(weight, **declared))


def _box(start, stop):
    return lambda t: np.where((start <= t) & (t < stop), 1 / (stop - start), 0.0)


BOX = (0.5, 0.5 + 5e-13)
NINE = (1.1, _steps_from(1.1, 9))
LATE = 1.3 - 3e-15
AUTO = {"method": "gauss_legendre", "n_gauss": "auto", "gl_tol": 1e-6}


@pytest.mark.parametrize(
    "case,fixed,first,second,options,rel",
    [
        pytest.param(  # 4500 rounding steps of 0.5, and 4 of t_min
            lambda: colored(t_min=-1000.0), {"y": 0.8}, {"x": _tw(_box(*BOX), breakpoints=BOX)},
            {"x": _tw(1 / (BOX[1] - BOX[0]), support=BOX)}, GL12, 1e-12, id="far-from-zero"),
        pytest.param(
            colored, {}, {"x": _tw(1.0, support=(1.0, 1.0001)),
                          "y": _tw(signed, breakpoints=(1.1, math.nextafter(1.1, 2.0)))},
            {"x": _tw(1.0, support=(1.0, 1.0001)), "y": _tw(signed, breakpoints=(1.1,))},
            AUTO, 2e-6, id="beside-a-narrow-support"),
        pytest.param(  # y < x = 1.3 keeps y within a few rounding steps
            response_leg, {"x": 1.3}, {"y": _tw(decay, support=(LATE, T_END))},
            {"y": _tw(decay, support=(LATE, 1.3))}, GL12, 1e-9, id="short-causal-range"),
        pytest.param(  # Gauss-Legendre nodes round onto the ends of the box
            colored, {"y": 1.3}, {"x": _tw(_box(*NINE), breakpoints=NINE)},
            {"x": _tw(1 / (NINE[1] - NINE[0]), support=NINE)}, {"method": "nquad"}, 1e-12,
            id="nine-steps"),
    ],
)
def test_declarations_of_one_weight_agree(case, fixed, first, second, options, rel):
    """Only a piece of a few rounding steps against a variable's range is left out."""
    case = case()
    totals = [
        case.expansion.evaluate(
            case.props, functionals=functionals, component_pair=(1, 1),
            **evaluate_options(case, fixed, 0, T_END), **options,
        ).total
        for functionals in (first, second)
    ]
    assert totals[1] != 0.0
    assert totals[0] == pytest.approx(totals[1], rel=rel, abs=0)


@pytest.mark.parametrize("method", ["gauss_legendre", "nquad"])
def test_hundreds_of_breakpoints(method):
    """A weight read from a table declares every node."""
    case = colored()
    totals = [
        case.expansion.evaluate(
            case.props, functionals={"x": _tw(signed, breakpoints=breakpoints)},
            component_pair=(1, 1), method=method, n_gauss=8,
            **evaluate_options(case, {"y": T_END}, 0, T_END),
        ).total
        for breakpoints in ((), tuple(np.linspace(T_MIN, T_END, 402)[1:-1]))
    ]
    assert totals[1] == pytest.approx(totals[0], rel=1e-10, abs=0)


def _two_steps(t):
    return np.where(t < 0.9, 2.0, np.where(t < 1.4, -0.5, 1.0))


@pytest.mark.parametrize("order", [0, 2])
def test_shared_and_several_breakpoints(order):
    weights = {
        "x": Weight(
            _two_steps,
            ((T_MIN, 0.9, ((2.0, 0, 0),)), (0.9, 1.4, ((-0.5, 0, 0),)),
             (1.4, T_END, FLAT_TERMS)),
            breakpoints=(0.9, 1.4),
        ),
        "y": Weight(
            lambda t: np.where(t < 0.9, 1.0, 2.5),
            ((T_MIN, 0.9, FLAT_TERMS), (0.9, T_END, ((2.5, 0, 0),))),
            breakpoints=(0.9,),
        ),
    }
    _check(colored(), weights, order, **GL12)


@pytest.mark.parametrize(
    "case,weights",
    [
        pytest.param(colored, {"x": QUADRATIC, "y": STEP}, id="step"),
        pytest.param(colored, {"x": STEP_ON_SUPPORT, "y": DECAY}, id="step-on-a-support"),
        pytest.param(response_leg, {"x": DENSE_STEP, "y": dense_weight(SIGNED)},
                     id="response-leg"),
    ],
)
def test_nquad_is_split_too(case, weights):
    _check(case(), weights, 0, rel=1e-9, method="nquad")


def test_breakpoints_do_not_split_qmc():
    """They change no sample, so every value and error is the same."""
    options = dict(order=2, method="qmc_vectorized", n_samples=2**8, seed=5)
    plain = replace(STEP, breakpoints=())
    assert (
        _evaluate(colored(), {"x": SIGNED, "y": STEP}, **options).per_diagram
        == _evaluate(colored(), {"x": SIGNED, "y": plain}, **options).per_diagram
    )


# --------------------------------------------------------------------------
# supports
# --------------------------------------------------------------------------


def _strict(start, stop):
    def weight(t):
        assert t.size and t.min() >= start and t.max() <= stop, "outside the support"
        return signed(t)

    return weight


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize(
    "support",
    [
        pytest.param((0.7, 1.6), id="inside"),
        pytest.param((0.2, 1.3), id="over-t_min"),
        pytest.param((1.0, 5.0), id="over-t_final"),
        pytest.param((-3.0, 9.0), id="whole-window"),
    ],
)
def test_support_is_cut_to_the_window(support, order):
    start, stop = max(support[0], T_MIN), min(support[1], T_END)
    weights = {"x": smooth(_strict(start, stop), SIGNED_TERMS, start, stop, support=support),
               "y": DECAY}
    _check(colored(), weights, order, **GL12)


@pytest.mark.parametrize("order,pair", [(0, (1, 1)), (2, (0, 1))])
def test_a_support_one_rounding_step_wide(order, pair):
    """Its value is the width times the value with x fixed there."""
    support = (1.3, math.nextafter(1.3, 2.0))
    narrow = {"x": replace(FLAT, support=support), "y": DECAY}
    options = dict(order=order, pair=pair, **GL12)
    fixed = _evaluate(colored(), {"x": support[0], "y": DECAY}, **options).total
    assert _evaluate(colored(), narrow, **options).total == pytest.approx(
        (support[1] - support[0]) * fixed, rel=1e-9, abs=0
    )


@pytest.mark.parametrize("order", [0, 2])
def test_supports_on_both_legs(order):
    """Order 0 pairs the two legs directly, with separate supports in time."""
    weights = {
        "x": smooth(_strict(0.7, 1.1), SIGNED_TERMS, 0.7, 1.1, support=(0.7, 1.1)),
        "y": smooth(1.0, FLAT_TERMS, 1.3, 1.8, support=(1.3, 1.8)),
    }
    _check(colored(), weights, order, **GL12)


@pytest.mark.parametrize(
    "options,limit",
    [
        pytest.param({"method": "nquad"}, None, id="nquad"),
        pytest.param({"method": "qmc_vectorized", "n_samples": 2**15}, 2e-2, id="qmc"),
        pytest.param({"method": "qmc_scalar", "n_samples": 2**13}, 1e-1, id="scalar"),
    ],
)
def test_support_on_the_other_integrators(options, limit):
    """QMC samples the whole window, so its error is larger with a support."""
    case = colored()
    weights = {"x": smooth(_strict(0.7, 1.6), SIGNED_TERMS, 0.7, 1.6, support=(0.7, 1.6)),
               "y": DECAY}
    if limit is None:
        _check(case, weights, 0, rel=1e-9, **options)
        return
    ref = reference(case, weights, order=0, readouts=_unit((1, 1)))
    result = _evaluate(case, weights, order=0, pair=(1, 1), qmc_replicas=16, seed=7, **options)
    assert result.error < limit * abs(ref)
    assert abs(result.total - ref) < 5 * result.error


@dataclass(frozen=True)
class Uncalled:
    """A coupling that must not be evaluated."""

    has_coincident_time_kinks = False

    def __call__(self, positions, times):
        raise AssertionError("the coupling was called")


@pytest.mark.parametrize("method", ["qmc_vectorized", "qmc_scalar"])
def test_samples_outside_the_support_evaluate_nothing(method):
    """Every sample misses a support that is 1e-12 wide."""

    def weight(t):
        raise AssertionError("the weight was called")

    weights = {"x": replace(SIGNED, function=weight, support=(1.2, 1.2 + 1e-12)), "y": DECAY}
    result = _evaluate(
        callable_coupling(Uncalled()), weights, order=2, method=method, n_samples=2**6
    )
    assert result.total == 0.0


def test_gauss_legendre_skips_the_pieces_outside_a_support():
    """They would use up the node limit of the automatic rule."""
    case = colored()
    functionals = _functionals({
        "x": replace(FLAT, support=(0.9, 1.2)), "y": replace(FLAT, support=(1.0, 1.6)),
    })
    legs = leg_weights(
        functionals, ["x", "y"], "test", t_min=T_MIN, t_final=T_END, integrate_over=None,
        external_times=None, method="gauss_legendre", n_gauss=4, gl_error=False, prepared=None,
    )
    for order, pair in ((0, (1, 1)), (2, (0, 1))):
        seen = []
        for integrand in weighted_integrands(
            case.expansion.diagrams(order), case.expansion.system.build_coupling_values(),
            dict(zip("ab", pair, strict=True)), legs,
        ):
            integrand.integrate_moment_gauss_legendre(
                T_END, case.props.cache, t_min=T_MIN, n_gauss=4, positions=case.positions,
                integrate_over="all",
                _observe_gl_terms=lambda weighted, *_: seen.append(np.any(weighted)),
            )
        assert seen and all(seen)


# --------------------------------------------------------------------------
# delayed vertices
# --------------------------------------------------------------------------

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


@pytest.mark.parametrize("method", ["gauss_legendre", "nquad"])
@pytest.mark.parametrize(
    "weight,edges",
    [
        pytest.param(TimeWeight(step, breakpoints=(1.1,)), (T_MIN, 1.1, T_END), id="step"),
        pytest.param(TimeWeight(signed, support=(0.95, 1.7)), (0.95, 1.7), id="support"),
        pytest.param(TimeWeight(step, support=(0.95, 1.7), breakpoints=(1.1,)),
                     (0.95, 1.1, 1.7), id="step-on-a-support"),
    ],
)
def test_a_delayed_vertex_is_split(weight, edges, method):
    """Delays use a different splitting code.

    The reference sums ``w(t) <phi(t)>`` over separate evaluations, split at
    the edges of the weight and where the delayed vertex starts.
    """
    expansion, props = _delayed()
    call = dict(positions={"x": 0.0}, orders=[1])
    nodes, quadrature = np.polynomial.legendre.leggauss(12)
    expected = 0.0
    edges = sorted({*edges, *(t for t in (T_MIN + LAG,) if edges[0] < t < edges[-1])})
    for start, stop in zip(edges, edges[1:], strict=False):
        for node, share in zip(nodes, quadrature, strict=True):
            t = start + (stop - start) * (node + 1) / 2
            value = expansion.evaluate(props, t_final=t, **GL12, **call).total
            expected += share * (stop - start) / 2 * weight.weight(np.array([t]))[0] * value
    result = expansion.evaluate(
        props, functionals={"x": ExternalFunctional(time_weight=weight)}, t_final=T_END,
        **{**GL12, "method": method}, **call,
    )
    assert result.total == pytest.approx(expected, rel=1e-9, abs=0)


@pytest.mark.parametrize("method", ["gauss_legendre", "nquad"])
@pytest.mark.parametrize(
    "breakpoints",
    [
        pytest.param((_steps_from(T_MIN, 1), _steps_from(T_END, -1)), id="ends"),
        pytest.param((1.1, _steps_from(1.1, 8)), id="two-breakpoints"),
    ],
)
def test_a_delayed_vertex_accepts_cuts_that_differ_by_rounding(breakpoints, method):
    """The delayed domain refuses a piece of a few rounding steps."""
    expansion, props = _delayed()
    totals = [
        expansion.evaluate(
            props, positions={"x": 0.0}, orders=[1], t_final=T_END,
            functionals={"x": ExternalFunctional(
                time_weight=TimeWeight(signed, breakpoints=times))},
            **{**GL12, "method": method},
        ).total
        for times in ((), breakpoints)
    ]
    assert totals[1] == pytest.approx(totals[0], rel=1e-12, abs=0)


@pytest.mark.parametrize(
    "method", ["gauss_legendre", pytest.param("nquad", marks=pytest.mark.heavy)])
def test_a_delayed_vertex_beside_a_narrow_support(method):
    """The piece of y between two close cuts is measured against y's own range."""
    system = sw.System(
        field=sw.FieldSpec("phi", n_components=1), linear=sw.DiagonalA(gamma=[0.7]),
        noise=noise(), t_min=T_MIN,
        grouped_vertices=[sw.GroupedVertex("L", ("psi", "phi"), np.ones((1, 1)), (0, 1),
                                           group_lags=((1, 0, LAG),))],
    )
    props = system.propagators(t_max=T_END, n_grid_t=8, c_closed_form_only=True, progress=False)
    totals = [
        system.expand(("phi(x)", "phi(y)"), orders=[1], progress=False).evaluate(
            props, positions={"x": 0.0, "y": 0.4}, t_final=T_END, orders=[1], method=method,
            n_gauss=12, functionals={"x": _tw(1.0, support=(1.2, 1.2001)),
                                     "y": _tw(signed, breakpoints=breakpoints)},
        ).total
        for breakpoints in ((1.3,), (1.3, math.nextafter(1.3, 2.0)))
    ]
    assert totals[1] == pytest.approx(totals[0], rel=1e-12, abs=0)


# --------------------------------------------------------------------------
# exact zeros
# --------------------------------------------------------------------------


def _uncalled(t):
    raise AssertionError("the weight was called")


ZERO = {
    "constant": TimeWeight(0.0),
    "negative-zero": TimeWeight(-0.0),
    "before": TimeWeight(_uncalled, support=(-3.0, 0.1)),
    "up-to-t_min": TimeWeight(_uncalled, support=(-3.0, T_MIN)),
    "from-t_final": TimeWeight(_uncalled, support=(T_END, 4.0)),
    "after": TimeWeight(_uncalled, support=(3.0, 4.0)),
}
MODES = {
    "gl": ({"method": "gauss_legendre"}, None),
    "gl_error": ({"method": "gauss_legendre", "gl_error": True}, "exact_zero"),
    "auto": ({"method": "gauss_legendre", "n_gauss": "auto"}, "exact_zero"),
    "qmc": ({"method": "qmc_vectorized"}, None),
    "replicas": ({"method": "qmc_vectorized", "qmc_replicas": 4}, "exact_zero"),
    "heavy-tail": ({"method": "qmc_vectorized", "qmc_replicas": 8, "qmc_heavy_tail": True},
                   "exact_zero"),
    "scalar": ({"method": "qmc_scalar"}, None),
    "nquad": ({"method": "nquad"}, None),
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", ZERO)
def test_an_exact_zero_calls_nothing(name, mode):
    """One row per diagram, with a zero error and the kind ``exact_zero``."""
    case, (options, kind) = callable_coupling(Uncalled()), MODES[mode]
    ticks = []
    result = case.expansion.evaluate(
        case.props, component_pair=(0, 1), n_samples=2**8, _progress_tick=lambda: ticks.append(1),
        functionals={"x": ExternalFunctional(time_weight=ZERO[name]),
                     "y": ExternalFunctional(time_weight=TimeWeight(_uncalled))},
        **evaluate_options(case, {}, 2, T_END), **options,
    )
    assert result.total == 0.0 and math.copysign(1.0, result.total) == 1.0
    assert [row["value"] for row in result.per_diagram] == [0.0, 0.0] == [
        row["error"] for row in result.per_diagram]
    assert [row.get("error_kind") for row in result.per_diagram] == [kind, kind]
    assert result.by_order == {2: 0.0} and result.by_vertex_type == {"FK": 0.0}
    assert result.error == (None if kind is None else 0.0)
    assert result.to_dict().get("error_kind") == kind
    assert result.qmc_diagnostics == {} and len(ticks) == 2
    if mode == "auto":
        assert {(row["n_gauss_used"], row["n_gauss_checked"])
                for row in result.per_diagram} == {(0, 0)}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "case,wrong",
    [
        pytest.param(colored, {"component_pair": (0, 5)}, id="component_pair"),
        pytest.param(colored, {"orders": [7]}, id="orders"),
        pytest.param(colored, {"vertex_types": "Q"}, id="vertex_types"),
        pytest.param(colored, {"positions": {"x": 0.0, "z": 1.0}}, id="positions"),
        pytest.param(response_leg, {"positions": {"x": 0.0, "y": 0.3}}, id="response-chain"),
        pytest.param(colored, {"external_times": {"z": 1.0}}, id="external_times"),
        pytest.param(colored, {"method": "simpson"}, id="method"),
        pytest.param(colored, {"method": "gauss_legendre", "n_gauss": 0}, id="n_gauss"),
        pytest.param(colored, {"method": "gauss_legendre", "n_gauss": "many"},
                     id="n_gauss-text"),
        pytest.param(colored, {"method": "gauss_legendre", "gl_chunk_size": 0},
                     id="gl_chunk_size"),
        pytest.param(colored, {"n_samples": -8}, id="n_samples"),
        pytest.param(colored, {"n_samples": 0}, id="no-samples"),
        pytest.param(colored, {"seed": "a"}, id="seed"),
        pytest.param(colored, {"qmc_coupling_chunk_size": 0}, id="qmc_coupling_chunk_size"),
        pytest.param(colored, {"n_jobs": 0}, id="n_jobs"),
        pytest.param(colored, {"contraction_backend": "x"}, id="contraction_backend"),
        pytest.param(colored, {"t_final": math.inf}, id="t_final-inf"),
        pytest.param(colored, {"t_final": math.nan}, id="t_final-nan"),
        pytest.param(lambda: colored(t_min=-math.inf), {}, id="t_min-inf"),
        pytest.param(colored, {"method": "gauss_legendre", "n_gauss": "auto", "gl_chunk_size": 0},
                     id="auto-gl_chunk_size"),
    ],
)
def test_an_exact_zero_hides_no_error(case, wrong):
    """The error is the one that a weight of 1 gives."""
    case, errors = case(), []
    for constant in (1.0, 0.0):
        functionals = {"x": ExternalFunctional(time_weight=TimeWeight(constant))}
        call = dict(functionals=functionals, t_final=T_END, positions=case.positions)
        with pytest.raises((TypeError, ValueError)) as error:
            case.expansion.evaluate(case.props, **{**call, **wrong})
        errors.append((type(error.value), str(error.value)))
    assert errors[0] == errors[1]


@pytest.mark.parametrize("method", ["gauss_legendre", "qmc_scalar"])
def test_an_exact_zero_in_workers(method):
    """Two diagrams or fewer run serially, and order 2 has six."""
    result = colored().expansion.evaluate(
        colored().props, functionals={
            "x": ExternalFunctional(time_weight=TimeWeight(0.0)),
            "y": ExternalFunctional(time_weight=TimeWeight(lambda t: t)),
        }, component_pair=(0, 1), method=method, n_samples=2**6, n_jobs=2,
        **evaluate_options(colored(), {}, 2, T_END),
    )
    assert result.total == 0.0 and len(result.per_diagram) == 6


class _SmoothC:
    """A closed-form C that declares no kink, so the integrators probe it."""

    def __init__(self):
        self.calls = 0

    def __call__(self, n1, t1, n2, t2):
        self.calls += 1
        return np.eye(2) * 0.3 * math.exp(-0.5 * (t1 - t2) ** 2 - abs(n1 - n2))


@pytest.mark.parametrize("options", [GL12, AUTO, {"method": "nquad"}], ids=["gl", "auto", "nquad"])
def test_an_exact_zero_reads_no_propagator(options):
    """A weight of 1 makes the integrators probe C for a kink."""
    calls = []
    for constant in (0.0, 1.0):
        system = sw.System(
            field=sw.FieldSpec("phi", n_components=2), linear=sw.DiagonalA(gamma=[1.0, 1.7]),
            noise=noise(), vertices=[sw.LocalVertex("F", F)], t_min=T_MIN,
        )
        c = _SmoothC()
        system.expand(("phi_a(x)", "phi_b(y)"), orders=[0], progress=False).evaluate(
            system.propagators(t_max=T_END, c_closed_form=c, c_closed_form_only=True,
                               progress=False),
            functionals={"x": _tw(constant), "y": _tw(1.0)}, positions={"x": 0.0, "y": 0.4},
            t_final=T_END, component_pair=(1, 1), **options,
        )
        calls.append(c.calls)
    assert calls[0] == 0 < calls[1]


def test_an_exact_zero_with_the_automatic_rule_in_eight_dimensions():
    """The node budget of the rule leaves no room for 9 nodes in 8 dimensions."""
    names = "abcdefgh"
    system = sw.System(field=sw.FieldSpec("phi", n_components=1),
                       linear=sw.DiagonalA(gamma=[1.3]), noise=noise(), t_min=T_MIN)
    result = system.expand(tuple(f"phi({n})" for n in names), orders=[0], progress=False).evaluate(
        system.propagators(t_max=T_END, n_grid_t=8, c_closed_form_only=True, progress=False),
        functionals={**{n: _tw(1.0) for n in names[:-1]}, "h": _tw(0.0)}, t_final=T_END,
        positions={n: 0.13 * i for i, n in enumerate(names)}, **AUTO,
    )
    assert result.total == 0.0 and len(result.per_diagram) == 105
    assert {(row["error_kind"], row["n_gauss_used"]) for row in result.per_diagram} == {
        ("exact_zero", 0)}


@pytest.mark.parametrize(
    "wrong",
    [{"gl_chunk_size": 0}, {"t_min": T_MIN - 0.3}, {"integrate_over": ("x", "y", "z")}],
    ids=["gl_chunk_size", "t_min", "integrate_over"],
)
def test_an_exact_zero_under_the_automatic_rule_checks_its_options(wrong):
    """``Expansion.evaluate`` checks these first; the integrand checks them for other callers."""
    case = colored()
    legs = leg_weights(
        {"x": _tw(0.0), "y": _tw(1.0)}, ["x", "y"], "test", t_min=T_MIN, t_final=T_END,
        integrate_over=None, external_times=None, method="gauss_legendre", n_gauss=8,
        gl_error=False, prepared=None,
    )
    integrand, = weighted_integrands(
        case.expansion.diagrams(0), case.expansion.system.build_coupling_values(),
        {"a": 1, "b": 1}, legs,
    )
    valid = {"t_min": T_MIN, "positions": case.positions, "integrate_over": ("x", "y"),
             "n_gauss": "auto"}
    assert integrand.integrate_moment_gauss_legendre(T_END, case.props.cache, **valid) == (0, 0)
    with pytest.raises(ValueError):
        integrand.integrate_moment_gauss_legendre(T_END, case.props.cache, **{**valid, **wrong})


@pytest.mark.parametrize("method", ["qmc_vectorized", "qmc_scalar"])
def test_an_exact_zero_from_one_sample(method):
    """One sample has no batch-means error, but an exact zero has no error at all."""
    case = colored()
    result = case.expansion.evaluate(
        case.props, functionals={"x": _tw(0.0), "y": _tw(1.0)}, component_pair=(1, 1),
        method=method, n_samples=1, **evaluate_options(case, {}, 0, T_END),
    )
    assert [(row["value"], row["error"]) for row in result.per_diagram] == [(0.0, 0.0)]


def test_a_zero_function_is_not_an_exact_zero():
    """Its values are unknown until it is called."""
    weights = {"x": replace(SIGNED, function=np.zeros_like), "y": DECAY}
    result = _evaluate(colored(), weights, order=2, gl_error=True, **GL12)
    assert result.total == 0.0
    assert {row["error_kind"] for row in result.per_diagram} == {"gl_delta"}
    with pytest.raises(ValueError, match="sampled only zeros"):
        _evaluate(colored(), weights, order=2, method="gauss_legendre", n_gauss="auto")


def test_a_diagram_that_is_zero_beside_others_keeps_the_kind_of_the_rest():
    """Only a result whose rows are all exact zeros has the kind ``exact_zero``."""
    result = _evaluate(
        colored(), {"x": SIGNED, "y": DECAY}, order=0, pair=(1, 1),
        method="gauss_legendre", n_gauss="auto",
    )
    assert result.to_dict()["error_kind"] == "gl_auto"

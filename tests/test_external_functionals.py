"""Time weights and read-outs of external legs against an independent reference.

``Expansion.evaluate(functionals=...)`` computes
``sum_a prod_i c_i[a_i] int prod_j w_j(t_j) dt_j G_a``.  Every weighted leg
has its own time on its support within ``[t_min, t_final]``, the weight is not
normalised, and a leg without a weight stays at its fixed time.

The reference (``_weighted_reference.py``) adds one state per leg to the moment
hierarchy of the same process and shares no code with the package.
``test_weighted_reference.py`` checks it, and ``_weighted_cases.py`` holds the
weights and the models.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pytest

from sft_wick.ext.graded_gl import RateGradedGL
from sft_wick.workflow import ExternalFunctional, Readout, TimeWeight
from tests._weighted_cases import (
    COLORED,
    DECAY,
    DENSE,
    FLAT,
    FLAT_TERMS,
    GL12,
    QUADRATIC,
    READOUTS,
    SIGNED,
    SIGNED_TERMS,
    STEP,
    STEP_ON_SUPPORT,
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
    smooth,
)

#: The read-outs that select the component pair (0, 1).
PAIR_01 = {"x": (1.0, 0.0), "y": (0.0, 1.0)}
GL16 = {"method": "gauss_legendre", "n_gauss": 16}


def _functionals(weights, readouts):
    out = {}
    for leg, weight in weights.items():
        fields = {}
        if isinstance(weight, Weight):
            fields["time_weight"] = TimeWeight(
                weight.function, support=weight.support, breakpoints=weight.breakpoints
            )
        if readouts is not None:
            fields["readout"] = Readout(readouts[leg])
        if fields:
            out[leg] = ExternalFunctional(**fields)
    return out


def _evaluate(case, weights, *, order, t_final=T_END, readouts=READOUTS, **options):
    """``weights``: a :class:`Weight` or a fixed time per leg."""
    return case.expansion.evaluate(
        case.props,
        functionals=_functionals(weights, readouts),
        **evaluate_options(case, weights, order, t_final),
        **options,
    )


# --------------------------------------------------------------------------
# weights and read-outs on every integrator
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "weights,order",
    [
        pytest.param({"x": QUADRATIC, "y": DECAY}, 0, id="smooth-0"),
        pytest.param({"x": QUADRATIC, "y": DECAY}, 2, id="smooth-2"),
        pytest.param(COLORED, 0, id="sign-change-0"),
        pytest.param(COLORED, 2, id="sign-change-2"),
        pytest.param({"x": QUADRATIC, "y": STEP}, 0, id="step-0"),
        pytest.param({"x": QUADRATIC, "y": STEP}, 2, id="step-2", marks=pytest.mark.heavy),
    ],
)
def test_weighted_readout(weights, order):
    case = colored()
    result = _evaluate(case, weights, order=order, **GL16)
    assert result.total == pytest.approx(
        reference(case, weights, order=order), rel=1e-10, abs=0
    )
    assert len(result.per_diagram) == len(case.expansion.diagrams(order))


@pytest.mark.parametrize(
    "case,weights,order,method,n_samples,limit",
    [
        pytest.param(colored, COLORED, 0, "qmc_vectorized", 2**15, 4e-5, id="order-0"),
        pytest.param(colored, COLORED, 2, "qmc_vectorized", 2**15, 1e-2, id="order-2"),
        pytest.param(colored, COLORED, 0, "qmc_scalar", 2**12, 1.5e-3, id="scalar"),
        pytest.param(colored, {"x": SIGNED, "y": 1.3}, 2, "qmc_vectorized", 2**15, 2e-3,
                     id="fixed-leg"),
        pytest.param(callable_coupling, COLORED, 2, "qmc_vectorized", 2**15, 1e-3,
                     id="callable-coupling"),
        pytest.param(response_leg, DENSE, 2, "qmc_vectorized", 2**15, 5e-3,
                     id="response-leg"),
    ],
)
def test_weighted_readout_by_qmc(case, weights, order, method, n_samples, limit):
    """The limits are 3 to 8 times the error of the combined samples.

    At order 0 the errors of the component tuples, added in quadrature, are 11
    times it (6 times on the scalar path), which the limits exclude.
    """
    case = case()
    ref = reference(case, weights, order=order)
    result = _evaluate(
        case, weights, order=order, method=method, n_samples=n_samples, qmc_replicas=16, seed=7
    )
    assert result.error < limit * abs(ref)
    assert abs(result.total - ref) < 5 * result.error


@pytest.mark.parametrize("order", [0, 2])
def test_gl_error_is_the_difference_of_the_combined_values(order):
    case, options = colored(), dict(order=order, method="gauss_legendre")
    result = _evaluate(case, COLORED, n_gauss=4, gl_error=True, **options)
    finer = _evaluate(case, COLORED, n_gauss=8, **options)
    for row, other in zip(result.per_diagram, finer.per_diagram, strict=True):
        assert row["error"] == pytest.approx(
            abs(row["value"] - other["value"]), rel=1e-8, abs=0
        )


@pytest.mark.parametrize("case", [colored, callable_coupling])
def test_scalar_and_vectorized_qmc_agree(case):
    case, weights = case(), {"x": SIGNED, "y": DECAY}
    options = dict(order=2, n_samples=2**7, seed=3)
    scalar = _evaluate(case, weights, method="qmc_scalar", **options)
    batched = _evaluate(case, weights, method="qmc_vectorized", **options)
    assert scalar.total != 0.0
    assert scalar.total == pytest.approx(batched.total, rel=1e-12, abs=0)


@pytest.mark.parametrize(
    "case,weights",
    [
        pytest.param(colored, {"x": SIGNED, "y": DECAY}, id="sign-change"),
        pytest.param(colored, {"x": QUADRATIC, "y": STEP}, id="step"),
        pytest.param(response_leg, DENSE, id="response-leg"),
    ],
)
def test_weighted_readout_by_nquad(case, weights):
    case = case()
    result = _evaluate(case, weights, order=0, method="nquad")
    assert result.total == pytest.approx(reference(case, weights, order=0), rel=1e-9, abs=0)


@pytest.mark.heavy
def test_order_4_with_one_weighted_leg():
    case = colored(orders=(4,))
    weights = {"x": QUADRATIC, "y": T_END}
    result = _evaluate(
        case, weights, order=4, readouts=None, component_pair=(0, 1),
        method="gauss_legendre", n_gauss=10,
    )
    assert result.total == pytest.approx(
        reference(case, weights, order=4, readouts=PAIR_01), rel=1e-10, abs=0
    )


# --------------------------------------------------------------------------
# models and fixed times
# --------------------------------------------------------------------------


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize(
    "weights",
    [
        pytest.param({"x": SIGNED, "y": 1.3}, id="y-earlier"),
        pytest.param({"x": SIGNED, "y": T_END}, id="y-at-t_final"),
        pytest.param({"x": SIGNED, "y": T_LATE}, id="y-later"),
        pytest.param({"x": 1.3, "y": STEP}, id="x-earlier-y-step"),
        pytest.param({"x": STEP_ON_SUPPORT, "y": 1.1}, id="y-at-a-breakpoint-in-a-support"),
        pytest.param({"x": T_END, "y": 1.3}, id="both-fixed"),
    ],
)
def test_legs_at_fixed_times(weights, order):
    """With both legs fixed, order 0 has no time left to integrate."""
    case = colored()
    result = _evaluate(case, weights, order=order, **GL12)
    assert result.total == pytest.approx(
        reference(case, weights, order=order), rel=1e-10, abs=0
    )


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize("observable", [("phi_a(x)", "phi_b(y)"), ("phi_a(x)", "psi_b(y)")])
def test_dense_response_and_external_response_leg(observable, order):
    case = dense(observable)
    result = _evaluate(case, DENSE, order=order, **GL12)
    assert result.total == pytest.approx(reference(case, DENSE, order=order), rel=1e-10, abs=0)


@pytest.mark.parametrize("chunk", [None, 100])
def test_callable_coupling(chunk):
    case, weights = callable_coupling(), {"x": SIGNED, "y": STEP}
    result = _evaluate(case, weights, order=2, gl_chunk_size=chunk, **GL12)
    assert result.total == pytest.approx(reference(case, weights, order=2), rel=1e-10, abs=0)


@dataclass(frozen=True)
class WrongPhase:
    """``K_000`` is real and large, and ``K_001`` has an imaginary part.

    Only ``F_000`` is not zero, so the component tuples (0, 0) and (0, 1) sum
    over the same internal indices.  A phase check that does not separate the
    tuples compares the imaginary part of one with the size of the other.
    """

    has_coincident_time_kinks = False

    def __call__(self, positions, times):
        values = np.zeros((np.shape(times)[1], 2, 2, 2), dtype=complex)
        values[:, 0, 0, 0] = 1e8
        values[:, 0, 0, 1] = 1.0 + 1e-3j
        return values


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"method": "gauss_legendre", "gl_chunk_size": None}, id="eager"),
        pytest.param({"method": "gauss_legendre", "gl_chunk_size": 100}, id="chunked"),
        pytest.param({"method": "qmc_vectorized", "n_samples": 2**8}, id="qmc"),
        pytest.param({"method": "qmc_scalar", "n_samples": 2**4}, id="scalar"),
    ],
)
def test_a_large_component_does_not_hide_a_wrong_phase_in_another(options):
    f = np.zeros((2, 2, 2))
    f[0, 0, 0] = 0.3
    case = callable_coupling(WrongPhase(), f.tobytes())
    with pytest.raises(ValueError, match="imaginary"):
        _evaluate(case, COLORED, order=2, readouts={"x": (1.0, 1.0), "y": (1.0, 1.0)}, **options)


# --------------------------------------------------------------------------
# breakpoints, supports and windows
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n_gauss", [12, 16, 20])
def test_a_declared_breakpoint_keeps_spectral_convergence(n_gauss):
    case, weights = colored(), {"x": QUADRATIC, "y": STEP}
    result = _evaluate(case, weights, order=0, method="gauss_legendre", n_gauss=n_gauss)
    assert result.total == pytest.approx(reference(case, weights, order=0), rel=1e-12, abs=0)


INNER = (math.nextafter(T_MIN, T_END), math.nextafter(T_END, T_MIN))
OUTER = (math.nextafter(T_MIN, 0.0), math.nextafter(T_END, T_LATE))


@pytest.mark.parametrize("order", [0, 2])
@pytest.mark.parametrize(
    "breakpoints",
    [
        pytest.param((T_MIN, T_END), id="ends"),
        pytest.param(INNER, id="one-ulp-inside"),
        pytest.param(OUTER, id="one-ulp-outside"),
        pytest.param((-3.0, 0.2, 2.1, 50.0), id="outside"),
        pytest.param((1.4, 1.4, 0.9), id="repeated-and-unsorted"),
    ],
)
def test_breakpoints_do_not_change_a_smooth_weight(breakpoints, order):
    case = colored()
    weights = {"x": replace(SIGNED, breakpoints=breakpoints),
               "y": replace(DECAY, breakpoints=breakpoints[:1])}
    result = _evaluate(case, weights, order=order, **GL12)
    assert result.total == pytest.approx(
        reference(case, weights, order=order), rel=1e-10, abs=0
    )


def _two_steps(t):
    return np.where(t < 0.9, 2.0, np.where(t < 1.4, -0.5, 1.0))


@pytest.mark.parametrize("order", [0, 2])
def test_shared_and_several_breakpoints(order):
    case = colored()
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
    result = _evaluate(case, weights, order=order, **GL12)
    assert result.total == pytest.approx(
        reference(case, weights, order=order), rel=1e-10, abs=0
    )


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

    def strict(t):
        assert t.size and t.min() >= start and t.max() <= stop, "called outside the support"
        return signed(t)

    case = colored()
    weights = {"x": smooth(strict, SIGNED_TERMS, start, stop, support=support), "y": DECAY}
    result = _evaluate(case, weights, order=order, **GL12)
    assert result.total == pytest.approx(
        reference(case, weights, order=order), rel=1e-10, abs=0
    )


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"method": "nquad"}, id="nquad"),
        pytest.param({"method": "qmc_vectorized", "n_samples": 2**15}, id="qmc"),
        pytest.param({"method": "qmc_scalar", "n_samples": 2**12}, id="scalar"),
    ],
)
def test_support_on_the_other_integrators(options):
    case = colored()
    weights = {"x": smooth(signed, SIGNED_TERMS, 0.7, 1.6, support=(0.7, 1.6)), "y": DECAY}
    ref = reference(case, weights, order=0)
    if options["method"] == "nquad":
        result = _evaluate(case, weights, order=0, **options)
        assert result.total == pytest.approx(ref, rel=1e-9, abs=0)
    else:
        result = _evaluate(case, weights, order=0, qmc_replicas=16, seed=7, **options)
        assert result.error < 2e-2 * abs(ref)
        assert abs(result.total - ref) < 5 * result.error


ZERO = {
    "constant": ({"x": replace(FLAT, function=0.0), "y": DECAY}, READOUTS),
    "function": ({"x": replace(FLAT, function=np.zeros_like), "y": DECAY}, READOUTS),
    "support-before": ({"x": replace(FLAT, support=(-3.0, 0.1)), "y": DECAY}, READOUTS),
    "support-after": ({"x": replace(FLAT, support=(3.0, 4.0)), "y": DECAY}, READOUTS),
    "support-at-t_final": ({"x": replace(FLAT, support=(T_END, 4.0)), "y": DECAY}, READOUTS),
    "readout": ({"x": SIGNED, "y": DECAY}, {**READOUTS, "x": (0.0, 0.0)}),
}


@pytest.mark.parametrize("method", ["gauss_legendre", "qmc_vectorized"])
@pytest.mark.parametrize("name", ZERO)
def test_exact_zero_keeps_one_row_per_diagram(name, method):
    case, (weights, readouts) = colored(), ZERO[name]
    result = _evaluate(case, weights, order=2, readouts=readouts, method=method, n_samples=2**8)
    assert result.total == 0.0
    rows = [(row["value"], row["error"]) for row in result.per_diagram]
    assert rows == [(0.0, 0.0)] * len(case.expansion.diagrams(2))


@pytest.mark.parametrize("name", ["constant", "support-before", "support-after"])
def test_exact_zero_with_the_automatic_rule(name):
    """The value is known to be 0, so the automatic rule is not asked to confirm it."""
    case, (weights, _) = colored(), ZERO[name]
    result = _evaluate(
        case, weights, order=2, readouts=None, component_pair=(0, 1),
        method="gauss_legendre", n_gauss="auto",
    )
    assert result.total == result.error == 0.0
    assert len(result.per_diagram) == len(case.expansion.diagrams(2))


@pytest.mark.parametrize("t_min", [0.0, -0.7, 1000.0])
def test_time_origin(t_min):
    case, t_final = colored(orders=(2,), t_min=t_min, t_max=t_min + 1.5), t_min + 1.5
    at = t_min + 0.6
    weights = {
        "x": smooth(lambda t: t - t_min - 0.7, ((1.0, 1, 0), (-0.7, 0, 0)), t_min, t_final),
        "y": Weight(
            lambda t: np.where(t < at, 1.0, 2.5),
            ((t_min, at, FLAT_TERMS), (at, t_final, ((2.5, 0, 0),))),
            breakpoints=(at,),
        ),
    }
    result = _evaluate(case, weights, order=2, t_final=t_final, **GL12)
    assert result.total == pytest.approx(reference(case, weights, order=2), rel=1e-10, abs=0)


@pytest.mark.parametrize("order", [0, 2])
def test_window_much_shorter_than_every_scale(order):
    case, t_final = colored(), T_MIN + 1e-3
    weights = {"x": replace(SIGNED, pieces=((T_MIN, t_final, SIGNED_TERMS),)),
               "y": replace(DECAY, pieces=((T_MIN, t_final, ((1.0, 0, 1),)),))}
    result = _evaluate(case, weights, order=order, t_final=t_final, **GL12)
    assert result.total == pytest.approx(
        reference(case, weights, order=order), rel=1e-10, abs=0
    )


def test_long_window_reports_its_gauss_legendre_error():
    """GL16 does not resolve a window of 100 today.

    The value must be right to 1e-10, or ``gl_error`` must be at least a tenth
    of its error.
    """
    t_final = 100.0
    case = colored(orders=(0,), t_max=t_final)
    weights = {"x": replace(SIGNED, pieces=((T_MIN, t_final, SIGNED_TERMS),)),
               "y": replace(DECAY, pieces=((T_MIN, t_final, ((1.0, 0, 1),)),))}
    ref = reference(case, weights, order=0)
    result = _evaluate(case, weights, order=0, t_final=t_final, gl_error=True, **GL16)
    assert abs(result.total - ref) < max(10 * result.error, 1e-10 * abs(ref))


# --------------------------------------------------------------------------
# the two sides of each dispatch, called directly
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_gauss,chunk",
    [(8, 4095), (9, 4096)],
    ids=["largest-default-eager-grid", "smallest-default-chunked-grid"],
)
def test_chunked_and_eager_gauss_legendre_agree(n_gauss, chunk):
    """Order 2 with two swept legs has four times.

    Eight nodes fill the default chunk of 4096, which is then evaluated
    eagerly, so a chunk of 4095 forces the chunked path at the same grid.
    """
    case, weights = colored(), {"x": SIGNED, "y": STEP}
    options = dict(order=2, method="gauss_legendre", n_gauss=n_gauss)
    eager = _evaluate(case, weights, gl_chunk_size=None, **options)
    chunked = _evaluate(case, weights, gl_chunk_size=chunk, **options)
    assert chunked.total == pytest.approx(eager.total, rel=1e-13, abs=0)


@pytest.mark.parametrize(
    "order,pair,weights",
    [
        pytest.param(0, (1, 1), {"x": SIGNED, "y": DECAY}, id="two-times"),
        pytest.param(0, (1, 1), {"x": QUADRATIC, "y": STEP}, id="two-times-step"),
        pytest.param(2, (0, 1), {"x": SIGNED, "y": T_END}, id="three-times",
                     marks=pytest.mark.heavy),
    ],
)
def test_automatic_and_fixed_gauss_legendre_agree(order, pair, weights):
    """The automatic rule checks itself with a different grid from three times on."""
    case = colored()
    readouts = {leg: tuple(np.eye(2)[a]) for leg, a in zip(weights, pair)}
    ref = reference(case, weights, order=order, readouts=readouts)
    options = dict(order=order, readouts=None, component_pair=pair, method="gauss_legendre")
    fixed = _evaluate(case, weights, n_gauss=12, **options)
    automatic = _evaluate(case, weights, n_gauss="auto", gl_tol=1e-6, **options)
    assert fixed.total == pytest.approx(ref, rel=1e-10, abs=0)
    assert abs(automatic.total - ref) <= automatic.error < 2e-6 * abs(ref)


@pytest.mark.parametrize("backend", ["einsum", "factorized"])
def test_contraction_backends_agree(backend, monkeypatch):
    """Both backends fall back to ``ordered`` where it costs less.

    The read-out must use them for each of its four component tuples as often
    as a single tuple does.
    """
    contractions = record_contractions(monkeypatch)
    case, options = dense(), dict(order=2, method="gauss_legendre", n_gauss=8)
    ordered = _evaluate(case, DENSE, **options)
    assert not contractions

    options["contraction_backend"] = backend
    _evaluate(case, DENSE, readouts=None, component_pair=(0, 1), **options)
    single = sum(contractions)
    contractions.clear()
    other = _evaluate(case, DENSE, **options)
    assert single > 0
    assert sum(contractions) == 4 * single
    assert other.total == pytest.approx(ordered.total, rel=1e-12, abs=0)


# --------------------------------------------------------------------------
# refusals
# --------------------------------------------------------------------------


@pytest.mark.parametrize("readouts", [None, READOUTS], ids=["weights", "weights-and-readouts"])
@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"method": "exact"}, id="exact"),
        pytest.param({"method": "gauss_legendre", "gl_error": "enhanced"}, id="enhanced"),
        pytest.param({"method": "gauss_legendre", "n_gauss": RateGradedGL(16)},
                     id="rate-graded"),
    ],
)
def test_unsupported_integrators_are_refused(options, readouts):
    with pytest.raises((NotImplementedError, ValueError), match="functionals"):
        _evaluate(colored(), COLORED, order=0, readouts=readouts, **options)


def test_automatic_gauss_legendre_is_refused_with_readouts():
    with pytest.raises((NotImplementedError, ValueError), match="functionals"):
        _evaluate(colored(), COLORED, order=0, method="gauss_legendre", n_gauss="auto")

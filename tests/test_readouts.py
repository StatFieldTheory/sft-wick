"""Read-outs of the external legs, beside ``test_external_functionals.py``.

A read-out replaces a leg's component index by real coefficients:
``sum_a prod_i c_i[a_i] G_a``.  The integrand sums the component tuples at
every sample, so these tests compare it with single tuples evaluated through
``component_pair``, and check the refusals and the result fields.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import sft_wick as sw
from sft_wick.moment_polynomial import MomentPolynomial
from sft_wick.workflow import ExternalFunctional, Readout, TimeWeight
from sft_wick.workflow._markov_embedding import EmbeddedProcess, ErlangDelay
from sft_wick.workflow.specs import ConstantImpulse
from tests._weighted_cases import (
    GL12,
    READOUTS,
    ContractedSource,
    T_END,
    T_MIN,
    callable_coupling,
    colored,
    decay,
    signed,
)


def _functionals(readouts, weights=(signed, decay)):
    """Time weights on x and y, or fixed legs where a weight is None."""
    return {
        leg: ExternalFunctional(
            time_weight=None if weight is None else TimeWeight(weight),
            readout=Readout(readouts[leg]),
        )
        for leg, weight in zip("xy", weights, strict=True)
    }


def _call(case, order, **options):
    return dict(positions=case.positions, t_final=T_END, orders=[order], **options)


def _pair_total(case, pair, order, weights=(signed, decay), **options):
    functionals = {leg: ExternalFunctional(time_weight=TimeWeight(weight))
                   for leg, weight in zip("xy", weights, strict=True) if weight is not None}
    fixed = {leg: 1.3 for leg, weight in zip("xy", weights, strict=True) if weight is None}
    return case.expansion.evaluate(
        case.props, functionals=functionals, component_pair=pair,
        **({"external_times": fixed} if fixed else {}), **_call(case, order, **options),
    ).total


# --------------------------------------------------------------------------
# values
# --------------------------------------------------------------------------

METHODS = {
    "gl": (2, GL12),
    "qmc": (2, {"method": "qmc_vectorized", "n_samples": 2**8, "seed": 5}),
    "scalar": (2, {"method": "qmc_scalar", "n_samples": 2**5, "seed": 5}),
    "nquad": (0, {"method": "nquad"}),
}


@pytest.mark.parametrize("method", METHODS)
def test_a_unit_read_out_is_its_component_pair(method):
    order, options = METHODS[method]
    case = colored()
    result = case.expansion.evaluate(
        case.props, functionals=_functionals({"x": (1.0, 0.0), "y": (0.0, 1.0)}),
        **_call(case, order, **options),
    )
    assert result.total == _pair_total(case, (0, 1), order, **options)


@pytest.mark.parametrize("method", METHODS)
def test_a_read_out_is_the_sum_of_its_component_pairs(method):
    """Each tuple's value times its coefficients, summed."""
    order, options = METHODS[method]
    case = colored()
    result = case.expansion.evaluate(
        case.props, functionals=_functionals(READOUTS), **_call(case, order, **options),
    )
    expected = math.fsum(
        READOUTS["x"][a] * READOUTS["y"][b] * _pair_total(case, (a, b), order, **options)
        for a in range(2) for b in range(2)
    )
    assert result.total == pytest.approx(expected, rel=1e-12, abs=1e-300)


def test_a_read_out_with_fixed_legs_only():
    """Order 0 with both legs fixed has no time to integrate."""
    case = colored()
    result = case.expansion.evaluate(
        case.props, functionals=_functionals(READOUTS, (None, None)),
        external_times={"x": 1.1, "y": 1.3}, **_call(case, 0, **GL12),
    )
    expected = math.fsum(
        READOUTS["x"][a] * READOUTS["y"][b] * case.expansion.evaluate(
            case.props, component_pair=(a, b), external_times={"x": 1.1, "y": 1.3},
            **_call(case, 0, **GL12),
        ).total
        for a in range(2) for b in range(2)
    )
    assert result.total == pytest.approx(expected, rel=1e-14, abs=0)


class _Recording:
    """``ContractedSource`` that records how many samples each call gets."""

    has_coincident_time_kinks = False

    def __init__(self):
        self.samples = []

    def __call__(self, positions, times):
        self.samples.append(np.shape(times)[-1])
        return ContractedSource()(positions, times)


RECORDING = _Recording()


def test_a_read_out_with_couplings_in_chunks():
    """Each component tuple contracts its own couplings, in chunks."""
    case = callable_coupling(RECORDING)
    options = {"method": "qmc_vectorized", "n_samples": 2**8, "seed": 5}
    totals, largest = [], []
    for chunk in (None, 64):
        RECORDING.samples.clear()
        totals.append(case.expansion.evaluate(
            case.props, functionals=_functionals(READOUTS), qmc_coupling_chunk_size=chunk,
            **_call(case, 2, **options),
        ).total)
        largest.append(max(RECORDING.samples))
    assert largest == [2**8, 64]
    assert totals[1] == pytest.approx(totals[0], rel=1e-12, abs=0)


@pytest.mark.parametrize("method", ["gauss_legendre", "qmc_scalar"])
def test_a_read_out_in_workers(method):
    """Order 2 has six diagrams, so two jobs run in workers."""
    case = colored()
    totals = [
        case.expansion.evaluate(
            case.props, functionals=_functionals(READOUTS), method=method, n_gauss=6,
            n_samples=2**5, seed=5, n_jobs=jobs, **_call(case, 2),
        ).total
        for jobs in (1, 2)
    ]
    assert totals[1] == totals[0]


def test_a_read_out_of_an_embedded_scalar_field():
    """A scalar observable of an embedded process has one component, named ``a``."""
    physical = sw.System(
        sw.FieldSpec(), sw.DiagonalA(gamma=[0.8]),
        sw.GaussianNoise(sw.SeparableTranslation(sw.ExponentialTemporal(0.0, 1.0),
                                                 sw.ExponentialSpatial(1.0)),
                         sigma2=ConstantImpulse([[0.5]])),
        t_min=T_MIN,
    )
    system = sw.embed_system(physical, EmbeddedProcess(ErlangDelay(0.94, stages=3)))
    expansion = system.expand(("phi(x)", "phi(y)"), orders=[0], diag_R=False, diag_C=False,
                              progress=False)
    assert [letter for _, letter, _ in expansion.observable_repr] == ["a", "a"]
    props = system.propagators(t_max=T_END, diag_C=False, progress=False)
    call = dict(positions={"x": 0.0, "y": 0.4}, t_final=T_END, orders=[0], **GL12)
    weighted = {leg: ExternalFunctional(time_weight=TimeWeight(decay), readout=Readout(c))
                for leg, c in (("x", (2.0,)), ("y", (-0.25,)))}
    plain = {leg: ExternalFunctional(time_weight=TimeWeight(decay)) for leg in "xy"}
    total = expansion.evaluate(props, functionals=weighted, **call).total
    assert total == pytest.approx(-0.5 * expansion.evaluate(
        props, functionals=plain, **call).total, rel=1e-14, abs=0)


# --------------------------------------------------------------------------
# exact zeros
# --------------------------------------------------------------------------


def _uncalled(t):
    raise AssertionError("the weight was called")


@pytest.mark.parametrize(
    "method,weights",
    [
        pytest.param("gauss_legendre", (_uncalled, decay), id="gl"),
        pytest.param("qmc_vectorized", (_uncalled, decay), id="qmc"),
        pytest.param("qmc_scalar", (_uncalled, decay), id="scalar"),
        pytest.param("nquad", (_uncalled, decay), id="nquad"),
        pytest.param("gauss_legendre", (None, None), id="fixed-legs"),
        pytest.param("qmc_scalar", (None, None), id="fixed-legs-scalar"),
    ],
)
def test_a_zero_read_out_is_an_exact_zero(method, weights):
    case = colored()
    result = case.expansion.evaluate(
        case.props, functionals=_functionals({**READOUTS, "x": (0.0, -0.0)}, weights),
        method=method, n_samples=2**5, gl_error=method == "gauss_legendre",
        **({"external_times": {"x": 1.1, "y": 1.3}} if weights[0] is None else {}),
        **_call(case, 0),
    )
    assert result.total == 0.0
    assert [(row["value"], row["error"]) for row in result.per_diagram] == [(0.0, 0.0)]
    kind = "exact_zero" if method == "gauss_legendre" else None
    assert [row.get("error_kind") for row in result.per_diagram] == [kind]


# --------------------------------------------------------------------------
# the size of the factors
# --------------------------------------------------------------------------


def _scaled(factor):
    return {leg: tuple(factor * c for c in values) for leg, values in READOUTS.items()}


def _legs(**legs):
    """``leg=(weight or None, read-out)``."""
    return {leg: ExternalFunctional(time_weight=None if weight is None else TimeWeight(weight),
                                    readout=Readout(readout))
            for leg, (weight, readout) in legs.items()}


EXTREMES = {
    # The factors of a leg cancel.
    "same-leg": (_legs(x=(1e160, _scaled(1e-160)["x"]), y=(1e160, _scaled(1e-160)["y"])),
                 _legs(x=(1.0, READOUTS["x"]), y=(1.0, READOUTS["y"])), {}),
    # Each leg's coefficient times its weight leaves the range of a float.
    "opposite-legs": (_legs(x=(1e-155, _scaled(1e-155)["x"]), y=(1e155, _scaled(1e155)["y"])),
                      _legs(x=(1.0, READOUTS["x"]), y=(1.0, READOUTS["y"])), {}),
    # G_10 vanishes at order 0, and its factors would overflow.
    "zero-tuple": (_legs(x=(1e300, (1e-300, 1e10)), y=(None, (1.0, 0.0))),
                   _legs(x=(1.0, (1.0, 0.0)), y=(None, (1.0, 0.0))), {"y": 1.3}),
}


@pytest.mark.parametrize("method", ["gauss_legendre", "qmc_scalar"])
@pytest.mark.parametrize("name", EXTREMES)
def test_extreme_coefficients_and_weights(name, method):
    """Only a product outside the range of a float is refused."""
    case, (first, second, fixed) = colored(), EXTREMES[name]
    totals = [
        case.expansion.evaluate(
            case.props, functionals=functionals, method=method, n_gauss=8, n_samples=2**5,
            seed=5, **({"external_times": fixed} if fixed else {}), **_call(case, 0),
        ).total
        for functionals in (first, second)
    ]
    assert totals[1] != 0.0
    assert totals[0] == pytest.approx(totals[1], rel=1e-14, abs=0)


@pytest.mark.parametrize("method", ["gauss_legendre", "qmc_scalar"])
def test_an_overflowing_read_out_names_its_components(method):
    case = colored()
    with pytest.raises(ValueError, match="read-out of components"):
        case.expansion.evaluate(
            case.props, functionals=_functionals(_scaled(1e300)), method=method,
            n_samples=2**5, **_call(case, 0),
        )


# --------------------------------------------------------------------------
# the result
# --------------------------------------------------------------------------


def test_the_result_names_the_read_out():
    case = colored()
    result = case.expansion.evaluate(
        case.props, functionals=_functionals(READOUTS), **_call(case, 2, **GL12),
    )
    assert result.component_pair == ()
    assert result.readout == READOUTS
    assert result.to_dict()["readout"] == READOUTS
    assert result.to_dict()["component_pair"] == ()
    assert "readout=" in repr(result)
    assert {key for row in result.per_diagram for key in row} == {
        "order", "diagram_idx", "vertex_type", "n_cross_C", "value", "error"}
    plain = case.expansion.evaluate(case.props, **_call(case, 0, **GL12))
    assert plain.readout is None and "readout" not in plain.to_dict()
    assert "readout" not in repr(plain)
    provenance = [dict(MomentPolynomial.from_result(
        case.expansion, r, parameters={"f": "F"}).provenance) for r in (result, plain)]
    assert provenance[0]["readout"] == tuple(READOUTS.items())
    assert "readout" not in provenance[1]


# --------------------------------------------------------------------------
# refusals
# --------------------------------------------------------------------------


@pytest.mark.parametrize("x", [(1.0, -0.4), (0.0, 0.0)], ids=["read-out", "zero-read-out"])
@pytest.mark.parametrize(
    "observable,readouts,options,match",
    [
        pytest.param(("phi_a(x)", "phi_b(y)"), {"x": (1.0, 0.0)}, {}, "every", id="partial"),
        pytest.param(("phi_a(x)", "phi_b(y)"), READOUTS, {"component_pair": (0, 1)},
                     "component_pair", id="component_pair"),
        pytest.param(("phi_a(x)", "phi_b(y)"), {**READOUTS, "y": (1.0, 2.0, 3.0)}, {},
                     "2 coefficients", id="length"),
        pytest.param(("phi_a(x)", "phi_a(y)"), READOUTS, {}, "letter", id="shared-letter"),
    ],
)
def test_read_outs_that_are_refused(observable, readouts, options, match, x):
    """A zero read-out is refused with the same error."""
    case = colored()
    expansion = case.expansion.system.expand(observable, orders=[0], progress=False)
    readouts = {**readouts, "x": x}
    functionals = {leg: ExternalFunctional(time_weight=TimeWeight(), readout=Readout(c))
                   for leg, c in readouts.items()}
    with pytest.raises(ValueError, match=match):
        expansion.evaluate(case.props, functionals=functionals, **_call(case, 0, **GL12),
                           **options)


def test_a_read_out_needs_no_time_weight():
    """A leg with a read-out only stays at its fixed time."""
    case = colored()
    with pytest.raises(ValueError, match="external_times"):
        case.expansion.evaluate(
            case.props, functionals=_functionals(READOUTS, (signed, None)),
            external_times={"x": 1.1}, **_call(case, 0, **GL12),
        )
    result = case.expansion.evaluate(
        case.props, functionals=_functionals(READOUTS, (None, decay)),
        external_times={"x": 1.1}, **_call(case, 0, **GL12),
    )
    assert result.total != 0.0 and np.isfinite(result.total)

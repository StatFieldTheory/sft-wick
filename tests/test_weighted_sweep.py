"""``Expansion.sweep`` with time weights and read-outs.

Every grid point is one ``evaluate`` call, whose values the other files check
against an independent reference.  These tests check that the new spelling
gives the rows of the old one where both exist, that parallel and reused
sweeps give the serial rows, and the checks that only a sweep can make.
"""

from __future__ import annotations

import warnings

import pytest
from joblib import Parallel, delayed

from sft_wick.ext._weighted_legs import weighted_integrands
from sft_wick.perturbation import DiagramTerm
from sft_wick.workflow import ExternalFunctional, Readout, TimeWeight
from sft_wick.workflow.functionals import WeightedLeg
from tests._weighted_cases import (
    READOUTS,
    T_DENSE,
    T_END,
    callable_coupling,
    colored,
    decay,
    dense,
    response_leg,
    signed,
)

GRID = dict(t_final_grid=[1.4, 1.7, T_END], orders=[0, 2], progress=False)
GL6 = {"method": "gauss_legendre", "n_gauss": 6, "gl_error": True}
RQMC = {"method": "qmc_vectorized", "n_samples": 2**8, "qmc_replicas": 4, "seed": 3}


def _grid(case):
    return {leg: [x] for leg, x in case.positions.items()}


def _tw(weight, readout=None, **declared):
    return ExternalFunctional(time_weight=TimeWeight(weight, **declared),
                              readout=None if readout is None else Readout(readout))


def _uncalled(t):
    raise AssertionError("the weight was called")


# --------------------------------------------------------------------------
# the old spellings
# --------------------------------------------------------------------------


@pytest.mark.parametrize("options", [GL6, RQMC], ids=["gl", "rqmc"])
def test_a_weight_of_one_sweeps_as_integrate_over(options):
    case = colored()
    call = dict(positions_grid=_grid(case), component_tuples=[(0, 1), (1, 1)], **GRID, **options)
    new = case.expansion.sweep(
        case.props, functionals={"x": ExternalFunctional(time_weight=TimeWeight())}, **call
    )
    old = case.expansion.sweep(case.props, integrate_over={"x"}, **call)
    assert new.rows == old.rows and new.readout is None


@pytest.mark.parametrize("options", [GL6, RQMC], ids=["gl", "rqmc"])
def test_a_unit_read_out_sweeps_as_its_component_tuple(options):
    case = colored()
    weights = {"x": signed, "y": decay}
    call = dict(positions_grid=_grid(case), **GRID, **options)
    new = case.expansion.sweep(case.props, functionals={
        leg: _tw(weights[leg], unit, t_final="any")
        for leg, unit in (("x", (0.0, 1.0)), ("y", (1.0, 0.0)))}, **call)
    old = case.expansion.sweep(case.props, component_tuples=[(1, 0)], functionals={
        leg: _tw(weight, t_final="any") for leg, weight in weights.items()}, **call)
    assert new.component_keys == () and new.readout == {"x": (0.0, 1.0), "y": (1.0, 0.0)}
    assert new.rows == [{k: v for k, v in row.items() if k not in ("a", "b")} for row in old.rows]
    assert new.totals().to_dict("records") == old.totals().drop(columns=["a", "b"]).to_dict(
        "records")


# --------------------------------------------------------------------------
# parallel and reused sweeps
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "jobs",
    [
        pytest.param({"reuse_integrands": True}, id="reused"),
        pytest.param({"n_jobs": 2}, id="grid-workers"),
        pytest.param({"reuse_integrands": True, "n_jobs": 2}, id="reused-grid-workers"),
        pytest.param({"reuse_integrands": True, "evaluate_n_jobs": 2}, id="reused-diagram-workers"),
    ],
)
def test_parallel_and_reused_read_out_sweeps_give_the_serial_rows(jobs):
    """Each grid point wraps the reused coefficients for its own t_final."""
    case = dense()
    functionals = {"x": _tw(signed, READOUTS["x"], t_final="any"),
                   "y": _tw(decay, READOUTS["y"], t_final="any")}
    call = dict(positions_grid=_grid(case), functionals=functionals, method="gauss_legendre",
                n_gauss=4, gl_error=True, contraction_backend="einsum", **GRID)
    serial = case.expansion.sweep(case.props, **call)
    assert case.expansion.sweep(case.props, **call, **jobs).rows == serial.rows


@pytest.mark.parametrize("case,reused", [(dense, 6), (callable_coupling, 6)],
                         ids=["static", "callable"])
def test_reused_read_outs_build_each_static_coefficient_once(case, reused, monkeypatch):
    """A diagram with a callable coupling is built again at every point.

    Order 2 of the callable model has 6 diagrams of F alone and 2 with K.
    """
    built = []
    original = DiagramTerm.build_integrand

    def spy(self, *args, **kwargs):
        built.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DiagramTerm, "build_integrand", spy)
    case = case()
    functionals = {"x": _tw(signed, READOUTS["x"], t_final="any"),
                   "y": _tw(decay, READOUTS["y"], t_final="any")}
    call = dict(positions_grid=_grid(case), functionals=functionals, t_final_grid=GRID[
        "t_final_grid"], orders=[2], method="gauss_legendre", n_gauss=3, progress=False)
    counts = []
    for reuse in (False, True):
        built.clear()
        case.expansion.sweep(case.props, reuse_integrands=reuse, **call)
        counts.append(len(built))
    diagrams, points = len(case.expansion.diagrams(2)), len(GRID["t_final_grid"])
    assert counts == [4 * diagrams * points, 4 * (reused + (diagrams - reused) * points)]


@pytest.mark.parametrize("backend", ["ordered", "factorized"])
def test_reused_weights_without_read_outs_give_the_serial_rows(backend):
    case = dense()
    call = dict(positions_grid=_grid(case), component_tuples=[(0, 1), (1, 0)],
                functionals={"x": _tw(signed, t_final="any"), "y": _tw(decay, t_final="any")},
                method="gauss_legendre", n_gauss=4, gl_error=True, contraction_backend=backend,
                **GRID)
    assert case.expansion.sweep(case.props, reuse_integrands=True, **call).rows == (
        case.expansion.sweep(case.props, **call).rows)


def test_a_reused_sweep_of_exact_zeros_builds_nothing(monkeypatch):
    """Without reuse, an exact zero builds no coefficient either."""
    built = []
    monkeypatch.setattr(DiagramTerm, "build_integrand", lambda *args, **kwargs: built.append(1))
    case = dense()
    sweep = case.expansion.sweep(
        case.props, positions_grid=_grid(case), reuse_integrands=True,
        functionals={"x": _tw(_uncalled, READOUTS["x"], support=(3.0, 4.0), t_final="any"),
                     "y": _tw(decay, READOUTS["y"], t_final="any")}, **GRID, **GL6)
    assert built == [] and {row["value"] for row in sweep.rows} == {0.0}


@pytest.mark.parametrize(
    "indices,backend",
    [pytest.param({"a": 0, "b": 1}, "ordered", id="backend"),
     pytest.param({"a": 1, "b": 0}, "einsum", id="components")],
)
def test_prepared_coefficients_must_match_their_call(indices, backend):
    case = dense()
    _, _, tasks = case.expansion._selection([0], None, "test")
    (prepared,) = case.expansion._prepare_weighted_sweep(
        tasks, [(0, 1)], None, {"contraction_backend": "einsum"}).values()
    legs = {"x": WeightedLeg.on_window(TimeWeight(), T_DENSE, T_END)}
    with pytest.raises(ValueError, match="other components or another backend"):
        weighted_integrands([dt for *_, dt in tasks], prepared.coupling_values, indices,
                            legs, backend, prepared=prepared)


def test_prepared_coefficients_of_another_expansion_are_refused():
    other = colored()
    _, _, tasks = other.expansion._selection([0], None, "test")
    (prepared,) = other.expansion._prepare_weighted_sweep(tasks, [(0, 1)], None, {}).values()
    case = dense()
    with pytest.raises(ValueError, match="another expansion"):
        case.expansion.evaluate(case.props, positions=case.positions, t_final=T_END,
                                component_pair=(0, 1), _prepared=prepared,
                                functionals={"x": ExternalFunctional(time_weight=TimeWeight())})


def test_reused_coefficients_reach_the_workers_as_plain_arrays():
    """joblib sends a large array as a memmap, which ``einsum`` would decline."""
    case = dense()
    _, _, tasks = case.expansion._selection([2], None, "test")
    tuples = (({"a": 0, "b": 1}, (("x", 1.0), ("y", 0.3))),
              ({"a": 1, "b": 0}, (("x", -0.4), ("y", 1.0))))
    (prepared,) = case.expansion._prepare_weighted_sweep(
        tasks, [None], tuples, {"contraction_backend": "einsum"}).values()

    def kinds(prepared):
        return {type(vars(child)["coupling_array"]).__name__
                for children in prepared.children if children for child in children}

    assert Parallel(n_jobs=2, max_nbytes=1)(
        delayed(kinds)(prepared) for _ in range(2)) == [{"ndarray"}, {"ndarray"}]


# --------------------------------------------------------------------------
# what a sweep checks
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "functionals,options,error,match",
    [
        pytest.param({"x": _tw(_uncalled, t_final="any")}, {"executor": "threads"},
                     NotImplementedError, "threads", id="threads"),
        pytest.param({"x": _tw(_uncalled, (1.0, 0.0), t_final="any"),
                      "y": _tw(decay, (0.0, 1.0), t_final="any")},
                     {"component_tuples": [(0, 1)]}, ValueError, "component_tuples",
                     id="read-out-and-component_tuples"),
        pytest.param({"x": _tw(_uncalled, (1.0, 0.0), t_final="any"),
                      "y": _tw(decay, (0.0, 1.0), t_final="any")},
                     {"component_pairs": [(0, 1)]}, ValueError, "component_pairs",
                     id="read-out-and-component_pairs"),
        pytest.param({"x": _tw(_uncalled)}, {}, ValueError, "t_final='any'",
                     id="one-t_final-only"),
        pytest.param({"x": _tw(_uncalled, t_final=T_END)}, {}, ValueError,
                     "declared for t_final", id="another-t_final"),
        pytest.param({"x": _tw(_uncalled, t_final=1.4)}, {}, ValueError,
                     "declared for t_final", id="a-later-t_final"),
        pytest.param({"x": _tw(_uncalled, t_final="any")}, {"external_times_grid": {"x": [1.0]}},
                     ValueError, "external_times", id="external_times_grid"),
        pytest.param({"x": _tw(_uncalled, t_final="any")}, {"integrate_over": {"y"}},
                     ValueError, "integrate_over", id="integrate_over"),
    ],
)
def test_a_sweep_checks_its_functionals_before_the_grid(functionals, options, error, match):
    case = colored()
    with pytest.raises(error, match=match):
        case.expansion.sweep(case.props, positions_grid=_grid(case), functionals=functionals,
                             **GRID, **GL6, **options)


def test_exact_zeros_at_some_grid_points():
    """The support begins after the first t_final."""
    case = colored()
    functionals = {"x": _tw(signed, READOUTS["x"], support=(1.5, 1.9), t_final="any"),
                   "y": _tw(decay, READOUTS["y"], t_final="any")}
    sweep = case.expansion.sweep(case.props, positions_grid=_grid(case),
                                 functionals=functionals, **GRID, **GL6)
    for t_final in GRID["t_final_grid"]:
        point = case.expansion.evaluate(case.props, positions=case.positions, t_final=t_final,
                                        functionals=functionals, orders=GRID["orders"], **GL6)
        rows = [row for row in sweep.rows if row["t_final"] == t_final]
        assert [(row["value"], row["error"], row["error_kind"]) for row in rows] == [
            (row["value"], row["error"], row["error_kind"]) for row in point.per_diagram]
    zero = [row for row in sweep.rows if row["t_final"] == 1.4]
    assert {(row["value"], row["error"], row["error_kind"]) for row in zero} == {
        (0.0, 0.0, "exact_zero")}
    totals = sweep.totals()
    assert set(totals[totals["t_final"] == 1.4]["error_kind"]) == {"exact_zero"}


def test_a_weighted_response_leg_is_not_held_at_t_final():
    """Held at every t_final, ``psi(y)`` would make every value 0."""
    case = response_leg()
    call = dict(positions_grid=_grid(case), **GRID, method="gauss_legendre", n_gauss=4)
    with pytest.warns(UserWarning, match="exactly 0"):
        case.expansion.sweep(case.props, **call)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        sweep = case.expansion.sweep(
            case.props, functionals={"y": _tw(decay, t_final="any")}, **call)
    assert any(row["value"] != 0.0 for row in sweep.rows)

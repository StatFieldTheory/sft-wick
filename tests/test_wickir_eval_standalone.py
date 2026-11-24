"""Standalone tests for ``validation/wickir_eval`` without importing ``sft_wick``.

This module exercises golden WickIR v1 fixtures, explicit rejection of
WickIR v1.1 delayed/grouped fields, structural-divergence reporting prior to
integration, exact analytic witnesses, bare-to-MSR conversion conventions,
and call-level refusal semantics using only the standard library and NumPy.
"""

from __future__ import annotations

from pathlib import Path

import copy
import json

import numpy as np
import pytest

from validation.wickir_eval import (
    SCHEMA_V1,
    SCHEMA_V1_1,
    WickIRError,
    analyze_diagram,
    bare_to_msr,
    check_structure,
    evaluate_diagram,
    load_record,
    record_digest,
    structural_digest,
)


def _zero_order_response_record(*, include_swept_ceiling: bool = True) -> dict:
    """Frozen v1 wheel export for <phi(x) psi(y)> with x pinned and y swept."""
    path = Path(__file__).parent / "fixtures" / "wickir_response_v1.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if not include_swept_ceiling:
        del record["conventions"]["observable_time"]["swept_external_ceiling"]
    return record


def _base_conventions(*, iso_R: bool, iso_C: bool, t_min: float) -> dict:
    conventions = _zero_order_response_record()["conventions"]
    conventions.update(iso_R=iso_R, iso_C=iso_C)
    conventions["observable_time"].update(t_min=t_min, integrate_over=None)
    return conventions


def test_zero_order_response_analytic_witness_and_legacy_v1_compat():
    exact = (np.exp(-0.8) - np.exp(-1.44)) / 0.8
    r_fn = lambda tl, tr: np.exp(-0.8 * (tl - tr))
    c_fn = lambda xl, tl, xr, tr: np.zeros((len(tl), 1, 1))

    rec = _zero_order_response_record(include_swept_ceiling=True)
    res = evaluate_diagram(
        json.dumps(rec),
        r_fn=r_fn,
        c_fn=c_fn,
        couplings={},
        n_gauss=12,
        n_gauss_refined=20,
    )
    assert res.value == pytest.approx(exact, rel=0.0, abs=1e-14)
    assert res.refined_value == pytest.approx(exact, rel=0.0, abs=1e-14)
    assert res.refinement_diff < 1e-14
    assert res.n_gauss == 12
    assert res.n_gauss_refined == 20

    # Early v1 record omitting swept_external_ceiling still caps swept y at t_final.
    legacy = _zero_order_response_record(include_swept_ceiling=False)
    assert record_digest(legacy) == "4357137c847f8499e7454d64655831ac5dc6746b6d4e93afd480d5f26a8ff667"
    legacy["spatial_structure"]["extra_diagnostic_note"] = "ignored"
    legacy["evaluation"]["extra_eval_note"] = {"custom": 123}
    res_legacy = evaluate_diagram(
        legacy, r_fn=r_fn, c_fn=c_fn, couplings={}, n_gauss=16
    )
    assert res_legacy.value == pytest.approx(exact, rel=0.0, abs=1e-14)
    assert structural_digest(load_record(rec)) == structural_digest(load_record(legacy))
    assert record_digest(rec) != record_digest(legacy)


def test_explicit_rejection_of_v1_1_schema_and_delayed_fields():
    rec = _zero_order_response_record()

    v11 = copy.deepcopy(rec)
    v11["schema"] = SCHEMA_V1_1
    v11["diagram"]["time_lags"] = [["y", "x", 0.25]]
    v11["diagram"]["group_templates"] = []
    with pytest.raises(WickIRError) as exc:
        load_record(v11)
    assert exc.value.code == "unsupported_v1_1_feature"

    # Even if schema header is still v1, delayed/grouped fields are refused.
    lag_in_v1 = copy.deepcopy(rec)
    lag_in_v1["diagram"]["time_lags"] = [["y", "x", 0.1]]
    with pytest.raises(WickIRError) as exc:
        load_record(lag_in_v1)
    assert exc.value.code == "unsupported_v1_1_feature"

    grp_in_v1 = copy.deepcopy(rec)
    grp_in_v1["diagram"]["group_templates"] = [
        ["V", ["y"], ["physical"], [0], "spacetime"]
    ]
    with pytest.raises(WickIRError) as exc:
        load_record(grp_in_v1)
    assert exc.value.code == "unsupported_v1_1_feature"

    td_in_v1 = copy.deepcopy(rec)
    td_in_v1["diagram"]["coupling_sum"] = {
        "type": "time_delta",
        "point": "y",
        "anchor": "x",
        "lag": 0.1,
    }
    with pytest.raises(WickIRError) as exc:
        load_record(td_in_v1)
    assert exc.value.code == "unsupported_v1_1_feature"

    unknown_schema = copy.deepcopy(rec)
    unknown_schema["schema"] = "wickir/v2"
    with pytest.raises(WickIRError) as exc:
        load_record(unknown_schema)
    assert exc.value.code == "unsupported_schema"


def test_structure_divergence_reported_before_numerical_evaluation():
    rec = _zero_order_response_record()
    rec["spatial_structure"]["time_orderings"] = [["x", "y"]]  # reversed!

    called = {"r": 0}

    def r_fn(tl, tr):
        called["r"] += 1
        return np.exp(-0.8 * (tl - tr))

    with pytest.raises(WickIRError) as exc:
        evaluate_diagram(
            rec,
            r_fn=r_fn,
            c_fn=lambda xl, tl, xr, tr: np.zeros((len(tl), 1, 1)),
            couplings={},
            diagram_id="witness-reversed-order",
        )
    assert exc.value.code == "structure_divergence"
    assert exc.value.details["field"] == "time_orderings"
    assert exc.value.details["diagram_id"] == "witness-reversed-order"
    assert called["r"] == 0

    # Corrupting direction_groups is also caught before numerics.
    rec2 = _zero_order_response_record()
    rec2["spatial_structure"]["direction_groups"] = [["x"], ["y"]]
    divs = check_structure(rec2, diagram_id="witness-split-group")
    assert len(divs) == 1
    assert divs[0].field == "direction_groups"
    assert divs[0].diagram_id == "witness-split-group"


def test_exact_zero_witnesses_ito_theta_and_external_kronecker():
    r_fn = lambda tl, tr: np.exp(-0.7 * (tl - tr))
    c_fn = lambda xl, tl, xr, tr: np.ones((len(tl), 2, 2))

    # Fixed endpoints with t_x == t_y => Theta(0) = 0 strictly.
    rec = _zero_order_response_record()
    rec["conventions"]["observable_time"]["integrate_over"] = None
    rec["evaluation"]["external_times"] = {"x": 1.0, "y": 1.0}
    res_eq = evaluate_diagram(rec, r_fn=r_fn, c_fn=c_fn, couplings={}, n_components=1)
    assert res_eq.value == 0.0

    # Reversed fixed times t_x < t_y => strictly zero.
    rec["evaluation"]["external_times"] = {"x": 0.6, "y": 0.9}
    res_rev = evaluate_diagram(rec, r_fn=r_fn, c_fn=c_fn, couplings={}, n_components=1)
    assert res_rev.value == 0.0

    # Unabsorbed self-loop R(y_0, y_0) => Theta(0) = 0 strictly (not a cycle error).
    self_r = {
        "schema": SCHEMA_V1,
        "conventions": _base_conventions(iso_R=True, iso_C=False, t_min=0.0),
        "diagram": {
            "propagators": [
                {
                    "type": "propagator",
                    "kind": "R",
                    "index_left": None,
                    "index_right": None,
                    "spatial_left": "y_0",
                    "spatial_right": "y_0",
                }
            ],
            "coupling_sum": {"type": "imaginary_unit"},
            "rational_prefactor": {"type": "rational", "numerator": 1, "denominator": 1},
            "integration_vars": ["y_0"],
            "summation_indices": [],
            "n_response": 1,
            "equal_time_aliases": [],
            "r_absorbed_pairs": [],
            "n_external_response": 0,
            "vertex_types": [],
        },
        "spatial_structure": None,
        "evaluation": {"positions": None, "external_times": None, "t_final": 1.0, "rejection": None, "n_components": 1},
    }
    res_self = evaluate_diagram(
        self_r, r_fn=r_fn, c_fn=c_fn, couplings={}, check_exported_structure=False
    )
    assert res_self.value == 0.0

    # Conflicting external KroneckerDelta (a != b) => exact zero.
    delta_rec = _zero_order_response_record()
    delta_rec["diagram"]["coupling_sum"] = {
        "type": "kronecker_delta",
        "index1": "a",
        "index2": "b",
    }
    delta_rec["evaluation"]["n_components"] = 2
    res_delta = evaluate_diagram(
        delta_rec,
        r_fn=r_fn,
        c_fn=c_fn,
        couplings={},
        fixed_indices={"a": 0, "b": 1},
        n_gauss=8,
    )
    assert res_delta.value == 0.0


def test_bare_to_msr_all_seven_conventions():
    arr = np.array([[2.0, -3.0], [5.0, 7.0]])
    assert np.allclose(bare_to_msr(arr, "local_drift"), -1j * arr)
    assert np.allclose(bare_to_msr(arr, "stratonovich_drift"), -1j * arr)
    assert np.allclose(bare_to_msr(arr, "multiplicative_covariance"), 0.5 * arr)
    assert np.allclose(bare_to_msr(arr, "initial_mean_observable"), 1j * arr)
    assert np.allclose(
        bare_to_msr(arr, "initial_mean_translated", parent_kind="local_drift"), -1j * arr
    )
    with pytest.raises(WickIRError, match="parent_kind"):
        bare_to_msr(arr, "initial_mean_translated")
    with pytest.raises(WickIRError, match="original rank"):
        bare_to_msr(arr, "initial_mean_translated", parent_kind="nonlocal_cumulant")
    assert np.allclose(
        bare_to_msr(2.0, "initial_mean_translated", parent_kind="nonlocal_cumulant", rank=3),
        1j / 3,
    )
    with pytest.raises(WickIRError, match="positive integer"):
        bare_to_msr(2.0, "nonlocal_cumulant")
    # Nonlocal cumulant: m=3 => -i^3/3! = +i/6; m=4 => -i^4/4! = -1/24
    k3 = np.ones((2, 2, 2))
    k4 = np.ones((2, 2, 2, 2))
    assert np.allclose(bare_to_msr(k3, "nonlocal_cumulant"), (1j / 6.0) * k3)
    assert np.allclose(bare_to_msr(k4, "nonlocal_cumulant"), (-1.0 / 24.0) * k4)
    # Kramers-Moyal takes explicit n_psi (never inferred from array ndim).
    assert np.allclose(bare_to_msr(arr, "kramers_moyal", n_psi=3), (1j / 6.0) * arr)
    with pytest.raises(WickIRError) as exc:
        bare_to_msr(arr, "kramers_moyal")
    assert exc.value.code == "invalid_provider_value"


def test_causal_cycle_and_alias_cycle_refusals():
    # Causal 2-cycle: R(y_0, y_1) and R(y_1, y_0).
    cyc = {
        "schema": SCHEMA_V1,
        "conventions": _base_conventions(iso_R=True, iso_C=False, t_min=0.0),
        "diagram": {
            "propagators": [
                {
                    "type": "propagator", "kind": "R",
                    "index_left": None, "index_right": None,
                    "spatial_left": "y_0", "spatial_right": "y_1",
                },
                {
                    "type": "propagator", "kind": "R",
                    "index_left": None, "index_right": None,
                    "spatial_left": "y_1", "spatial_right": "y_0",
                },
            ],
            "coupling_sum": {"type": "rational", "numerator": 1, "denominator": 1},
            "rational_prefactor": {"type": "rational", "numerator": 1, "denominator": 1},
            "integration_vars": ["y_0", "y_1"],
            "summation_indices": [],
            "n_response": 2,
            "equal_time_aliases": [],
            "r_absorbed_pairs": [],
            "n_external_response": 0,
            "vertex_types": [],
        },
        "spatial_structure": None,
        "evaluation": {"positions": None, "external_times": None, "t_final": 1.0, "rejection": None, "n_components": 1},
    }
    with pytest.raises(WickIRError) as exc:
        analyze_diagram(load_record(cyc))
    assert exc.value.code == "invalid_time_ordering"
    assert exc.value.details["points"] == ["y_0", "y_1"]

    # Alias cycle: y_0 -> y_1 -> y_0.
    alias_cyc = copy.deepcopy(cyc)
    alias_cyc["diagram"]["propagators"] = [cyc["diagram"]["propagators"][0]]
    alias_cyc["diagram"]["n_response"] = 1
    alias_cyc["diagram"]["equal_time_aliases"] = [["y_0", "y_1"], ["y_1", "y_0"]]
    with pytest.raises(WickIRError) as exc:
        analyze_diagram(load_record(alias_cyc))
    assert exc.value.code == "invalid_time_ordering"
    assert exc.value.details["points"] == ["y_0", "y_1"]


def test_call_refusals_positions_times_indices_and_providers():
    rec = _zero_order_response_record()
    r_fn = lambda tl, tr: np.exp(-0.8 * (tl - tr))
    c_fn = lambda xl, tl, xr, tr: np.zeros((len(tl), 1, 1))

    # 1. R group position conflict (external points x and y in same R group).
    with pytest.raises(WickIRError) as exc:
        evaluate_diagram(
            rec, r_fn=r_fn, c_fn=c_fn, couplings={},
            positions={"x": [0.0, 1.0], "y": [0.0, 2.0]},
        )
    assert exc.value.code == "r_group_position_conflict"
    assert exc.value.details["points"] == ["x", "y"]

    # Extra unknown position keys are ignored (matching main).
    ok = evaluate_diagram(
        rec, r_fn=r_fn, c_fn=c_fn, couplings={},
        positions={"x": [1.0, 2.0], "y": [1.0, 2.0], "z_extra": [9.0, 9.0]},
    )
    assert np.isfinite(ok.value)

    # 2. Unknown integrated point.
    with pytest.raises(WickIRError) as exc:
        evaluate_diagram(rec, r_fn=r_fn, c_fn=c_fn, couplings={}, integrate_over=["u"])
    assert exc.value.code == "invalid_integrated_points"
    assert exc.value.details["labels"] == ["u"]

    # 3. Unknown external_times key and overlap with integrate_over.
    with pytest.raises(WickIRError) as exc:
        evaluate_diagram(
            rec, r_fn=r_fn, c_fn=c_fn, couplings={}, external_times={"u": 0.5}
        )
    assert exc.value.code == "invalid_external_times"
    with pytest.raises(WickIRError) as exc:
        evaluate_diagram(
            rec, r_fn=r_fn, c_fn=c_fn, couplings={},
            integrate_over="all", external_times={"y": 0.5},
        )
    assert exc.value.code == "invalid_external_times"
    assert exc.value.details["labels"] == ["y"]

    # 4. Absorbed R with distinct explicit labels: refused for N>=2, allowed for N=1.
    abs_rec = {
        "schema": SCHEMA_V1,
        "conventions": _base_conventions(iso_R=True, iso_C=False, t_min=0.0),
        "diagram": {
            "propagators": [
                {
                    "type": "propagator", "kind": "R",
                    "index_left": "1", "index_right": "+1",
                    "spatial_left": "x", "spatial_right": "y",
                }
            ],
            "coupling_sum": {"type": "imaginary_unit"},
            "rational_prefactor": {"type": "rational", "numerator": 1, "denominator": 1},
            "integration_vars": ["y"],
            "summation_indices": [],
            "n_response": 1,
            "equal_time_aliases": [["y", "x"]],
            "r_absorbed_pairs": [["x", "y"]],
            "n_external_response": 0,
            "vertex_types": [],
        },
        "spatial_structure": None,
        "evaluation": {"positions": None, "external_times": None, "t_final": 1.0, "rejection": None},
    }
    res_n1 = evaluate_diagram(
        abs_rec, r_fn=r_fn, c_fn=c_fn, couplings={},
        n_components=1, check_exported_structure=False,
    )
    assert res_n1.value == pytest.approx(1.0, rel=0.0, abs=1e-14)
    with pytest.raises(WickIRError) as exc:
        evaluate_diagram(
            abs_rec, r_fn=r_fn, c_fn=c_fn, couplings={},
            n_components=2, check_exported_structure=False,
        )
    assert exc.value.code == "invalid_absorbed_r_indices"

    # 5. Incompatible iso_C and diag_C.
    c_rec = {
        "schema": SCHEMA_V1,
        "conventions": _base_conventions(iso_R=True, iso_C=True, t_min=0.0),
        "diagram": {
            "propagators": [
                {
                    "type": "propagator", "kind": "C",
                    "index_left": None, "index_right": None,
                    "spatial_left": "x", "spatial_right": "y",
                }
            ],
            "coupling_sum": {"type": "rational", "numerator": 1, "denominator": 1},
            "rational_prefactor": {"type": "rational", "numerator": 1, "denominator": 1},
            "integration_vars": [],
            "summation_indices": [],
            "n_response": 0,
            "equal_time_aliases": [],
            "r_absorbed_pairs": [],
            "n_external_response": 0,
            "vertex_types": [],
        },
        "spatial_structure": None,
        "evaluation": {"positions": {"x": 0.0, "y": 0.5}, "external_times": None, "t_final": 1.0, "rejection": None, "n_components": 2},
    }
    # Non-isotropic C fails iso_C check.
    with pytest.raises(WickIRError) as exc:
        evaluate_diagram(
            c_rec,
            r_fn=r_fn,
            c_fn=lambda xl, tl, xr, tr: np.broadcast_to(np.diag([1.0, 2.0]), (len(tl), 2, 2)),
            couplings={},
            check_exported_structure=False,
        )
    assert exc.value.code == "incompatible_iso_c"

    # Isotropic C returns common diagonal c (NOT trace 2*c).
    iso_ok = evaluate_diagram(
        c_rec,
        r_fn=r_fn,
        c_fn=lambda xl, tl, xr, tr: np.broadcast_to(3.5 * np.eye(2), (len(tl), 2, 2)),
        couplings={},
        check_exported_structure=False,
    )
    assert iso_ok.value == pytest.approx(3.5, rel=0.0, abs=1e-14)

    # diag_C=True refused when c_is_diagonal=False or C matrix has off-diagonal entries.
    with pytest.raises(WickIRError) as exc:
        evaluate_diagram(
            c_rec,
            r_fn=r_fn,
            c_fn=lambda xl, tl, xr, tr: np.broadcast_to(np.eye(2), (len(tl), 2, 2)),
            couplings={},
            diag_C=True,
            c_is_diagonal=False,
            check_exported_structure=False,
        )
    assert exc.value.code == "incompatible_diag_c"

    # Non-finite R provider refused.
    with pytest.raises(WickIRError) as exc:
        evaluate_diagram(
            rec,
            r_fn=lambda tl, tr: np.full_like(tl, np.nan),
            c_fn=c_fn,
            couplings={},
        )
    assert exc.value.code == "invalid_provider_value"

"""WickIR wire invariants and structure preflight, using only the standalone reader."""

import copy
import json

import numpy as np
import pytest

from tests.test_wickir_eval_standalone import _zero_order_response_record
from validation.wickir_eval import WickIRError, check_structure, evaluate_diagram, evaluate_expansion, load_record


def _evaluate(record):
    return evaluate_diagram(
        record, r_fn=lambda left, right: np.ones_like(left), c_fn=None, couplings={}
    )


def test_parsed_record_replay_uses_the_same_bytes_as_both_digests():
    parsed = load_record(_zero_order_response_record())
    parsed.raw["diagram"]["rational_prefactor"]["numerator"] = 2
    a, b = _evaluate(parsed), _evaluate(parsed.raw)
    assert a.value == b.value == pytest.approx(1.6)
    assert a.record_digest == b.record_digest
    assert a.structural_digest == b.structural_digest
    parsed.raw["schema"] = "wickir/v1.1"
    with pytest.raises(WickIRError, match="unsupported_v1_1_feature"):
        _evaluate(parsed)


@pytest.mark.parametrize("field,bad", [
    ("r_propagators", []),
    ("c_propagators", [["x", "y", None, None]]),
    ("direction_map", {"x": "n_x", "y": "n_y"}),
    ("direction_integration_vars", ["x"]),
    ("time_orderings", [["y", "x"], ["x", "x"]]),
    ("time_orderings", [["y"]]),
    ("equal_time_aliases", [["x", "y"], ["y", "x"]]),
    ("external_points", "xy"),
])
def test_corrupt_exported_field_is_located_before_any_diagram_runs(field, bad):
    rec = _zero_order_response_record()
    invalid = copy.deepcopy(rec)
    invalid["spatial_structure"][field] = bad
    issues = check_structure(invalid)
    assert issues and issues[0].field == field
    with pytest.raises(WickIRError, match="structure_divergence") as exc:
        evaluate_expansion([rec, invalid], r_fn=lambda *args: pytest.fail("early R call"),
                           c_fn=None, couplings={})
    assert exc.value.details["diagram_id"] == "diagram[1]"


def test_missing_structure_field_and_versioned_diagnostic():
    rec = _zero_order_response_record()
    rec["spatial_structure"].pop("r_propagators")
    assert check_structure(rec)[0].field == "r_propagators"
    rec["spatial_structure"]["time_lags"] = [["x", "y", 0.25]]
    with pytest.raises(WickIRError, match="unsupported_v1_1_feature"):
        load_record(rec)
    rec["spatial_structure"] = None
    rec["evaluation"]["extra_diagnostic"] = {"unrecognized": True}
    assert _evaluate(rec).value == pytest.approx(0.8)


@pytest.mark.parametrize("bad_key", ["n_response", "n_external_response"])
def test_phase_count_agrees_with_propagators(bad_key):
    rec = _zero_order_response_record()
    rec["diagram"][bad_key] = 3
    with pytest.raises(WickIRError, match="invalid_diagram_fields"):
        load_record(rec)


def test_external_response_count_retains_repeated_observable_legs():
    rec = _zero_order_response_record()
    rec["diagram"]["propagators"] *= 2
    rec["diagram"].update(n_response=2, n_external_response=2)
    assert load_record(rec).diagram.n_external_response == 2
    rec["diagram"]["n_external_response"] = 0
    with pytest.raises(WickIRError, match="n_external_response=2"):
        load_record(rec)


@pytest.mark.parametrize("field,values", [
    ("summation_indices", [["a", 2], ["a", 2]]),
    ("summation_indices", [["a", 2], ["a", 3]]),
    ("integration_vars", ["u", "u"]),
])
def test_dummy_variables_must_be_declared_once(field, values):
    record = _zero_order_response_record()
    record["diagram"][field] = values
    with pytest.raises(WickIRError, match=f"duplicate.*{field}"):
        load_record(record)


def test_cycle_diagnostic_excludes_points_between_two_cycles():
    from validation.wickir_eval import analyze_diagram

    record = _zero_order_response_record()
    template = record["diagram"]["propagators"][0]
    edges = [("a", "b"), ("b", "a"), ("b", "c"), ("c", "d"), ("d", "e"), ("e", "d")]
    record["diagram"].update(
        propagators=[dict(template, spatial_right=a, spatial_left=b) for a, b in edges],
        n_response=len(edges), n_external_response=0, integration_vars=list("abcde"),
    )
    with pytest.raises(WickIRError, match="invalid_time_ordering") as exc:
        analyze_diagram(record)
    assert exc.value.details["points"] == ["a", "b", "d", "e"]


@pytest.mark.parametrize("source,target", [("y", "x"), ("inner", "ghost")])
def test_time_alias_has_an_internal_left_and_a_known_target(source, target):
    rec = _zero_order_response_record()
    rec["diagram"]["integration_vars"] = ["inner"]
    rec["diagram"]["equal_time_aliases"] = [[source, target]]
    with pytest.raises(WickIRError, match="invalid_time_ordering"):
        _evaluate(rec)


@pytest.mark.parametrize("number", ["Infinity", "NaN", "1e999"])
def test_nonfinite_json_diagnostics_are_rejected_during_parsing(tmp_path, number):
    rec = _zero_order_response_record()
    rec["evaluation"]["positions"] = {"x": "value"}
    text = json.dumps(rec).replace('"value"', number)
    path = tmp_path / "record.json"
    path.write_text(text)
    for source in (text, text.encode(), path):
        with pytest.raises(WickIRError, match="invalid_record_fields"):
            load_record(source)


def test_comparison_preserves_edge_multiplicity_and_allows_representative_changes():
    rec = _zero_order_response_record()
    spatial = rec["spatial_structure"]
    spatial["direction_map"] = {"x": "other", "y": "other"}
    spatial["direction_groups"][0].reverse()
    spatial["diagnostic"] = {"new": [1, 2]}
    assert check_structure(rec) == []
    spatial["r_propagators"] *= 2
    assert [d.field for d in check_structure(rec)] == ["r_propagators"]


def test_structure_and_digest_helpers_read_edited_wire_consistently():
    from validation.wickir_eval import analyze_diagram, structural_digest

    p = load_record(_zero_order_response_record())
    old = analyze_diagram(p)
    p.raw["diagram"]["propagators"][0]["spatial_left"] = "z"
    fresh = load_record(p.raw)
    assert analyze_diagram(p) == analyze_diagram(fresh)
    assert check_structure(p, derived=old)
    p.raw["conventions"]["target"] = "connected"
    assert structural_digest(p) == structural_digest(load_record(p.raw))


def test_expansion_sum_keeps_a_small_term_between_opposite_diagrams():
    records = []
    for weight in (10**16, 1, -(10**16)):
        record = _zero_order_response_record()
        record["diagram"]["rational_prefactor"]["numerator"] = weight
        record["conventions"]["observable_time"]["integrate_over"] = None
        record["evaluation"]["external_times"] = {"x": 1.0, "y": 0.0}
        records.append(record)
    total, _ = evaluate_expansion(records, r_fn=lambda a, b: np.ones_like(a), c_fn=None, couplings={})
    assert total == 1.0


@pytest.mark.parametrize("member", ["schema", "coupling_sum"])
def test_duplicate_json_members_cannot_replace_schema_or_expression(member):
    record = json.dumps(_zero_order_response_record())
    hidden = '"wickir/v1.1"' if member == "schema" else '{"type": "time_delta"}'
    text = record.replace(f'"{member}":', f'"{member}": {hidden}, "{member}":', 1)
    with pytest.raises(WickIRError, match="duplicate JSON member"):
        load_record(text)

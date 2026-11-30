"""Independent reference values and calibrated replacement checks for release rows."""

from __future__ import annotations

from fractions import Fraction

from ._version_worker import _coordinate, _number


def validate_references(entries, cases):
    """Validate selectors and require provenance for every supplied numerical bound."""
    required = {"case", "where", "value", "source"}
    hard_bounds = {"baseline_bound", "candidate_bound", "bound_source"}
    calibration = {"replacement_atol", "calibration"}
    for ref in entries:
        keys = set(ref)
        if not required <= keys or keys - required - hard_bounds - calibration - {"reference_atol"}:
            raise ValueError("reference requires case, where, value, source and known options")
        if not isinstance(ref["case"], str) or ref["case"] not in cases:
            raise ValueError(f"reference names an unknown case: {ref['case']!r}")
        for group in (hard_bounds, calibration):
            if keys & group and not group <= keys:
                raise ValueError(f"reference must specify all of {sorted(group)} together")
        where = ref["where"]
        if not isinstance(where, dict) or not all(isinstance(k, str) and k for k in where):
            raise ValueError("reference where must be a mapping with string coordinate names")
        ref["where"] = {name: _coordinate(value) for name, value in where.items()}
        for field in keys & {"source", "bound_source", "calibration"}:
            if not isinstance(ref[field], str) or not ref[field].strip():
                raise ValueError(f"reference {field} needs a nonempty description")
        for field in keys & {"value", "reference_atol", "baseline_bound", "candidate_bound",
                             "replacement_atol"}:
            try:
                ref[field] = _number(ref[field], f"reference {field}")
            except OverflowError as exc:
                raise ValueError(f"reference {field} exceeds the binary64 range") from exc
            if field != "value" and ref[field] < 0:
                raise ValueError(f"reference {field} must be nonnegative")
    return entries


def _json_distance(distance):
    # Two finite binary64 values can differ by more than the float range.
    # In that case both operands (and the difference) are exact integers.
    try:
        return float(distance)
    except OverflowError:
        return int(distance)


def reference_check(row, ref, *, requires_bounds, gate, roundoff):
    """Compare measured distances; statistical estimates are never hard bounds."""
    classification = row["measured_classification"]
    row.update(reference=ref, reference_verdict="no reference",
               baseline_abs_error=None, candidate_abs_error=None)
    complete = row["baseline"] is not None and row["candidate"] is not None
    if not complete:
        row["reference_verdict"] = "not comparable"
    if ref is None or not complete:
        moved = classification not in ("bitwise", "round-off")
        if gate == "deprecation" or (gate == "default-change" and moved):
            return "missing a reference or a comparable value"
        return None

    # Exact arithmetic on the binary64 inputs makes the decision invariant
    # to intermediate overflow, underflow and cancellation near a tie.
    old, new, reference = map(Fraction, (row["baseline"]["value"], row["candidate"]["value"], ref["value"]))
    d_old, d_new = abs(old - reference), abs(new - reference)
    row.update(baseline_abs_error=_json_distance(d_old), candidate_abs_error=_json_distance(d_new))
    old_bound = Fraction(ref.get("baseline_bound", 0.0))
    new_bound = Fraction(ref.get("candidate_bound", 0.0))
    ref_bound = Fraction(ref.get("reference_atol", 0.0))
    unknown = requires_bounds and "bound_source" not in ref
    tol = Fraction(roundoff)
    old_round = tol * max(abs(old), abs(reference))
    new_round = tol * max(abs(new), abs(reference))
    # Each interval is the image of the allowed measurement and reference
    # ranges under absolute distance, padded by the value-scale rounding band.
    old_radius = old_bound + ref_bound + old_round
    new_radius = new_bound + ref_bound + new_round
    if classification in ("bitwise", "round-off"):
        verdict = "unchanged"
    elif unknown:
        verdict = "indeterminate"
    elif d_old + old_bound + ref_bound <= old_round and d_new + new_bound + ref_bound <= new_round:
        verdict = "unchanged"
    elif d_new + new_radius < d_old - old_radius:
        verdict = "toward reference"
    elif d_old + old_radius < d_new - new_radius:
        verdict = "away from reference"
    else:
        verdict = "indeterminate"
    row["reference_verdict"] = verdict

    if gate == "default-change" and verdict not in ("unchanged", "toward reference"):
        return verdict
    if gate == "deprecation":
        if "replacement_atol" not in ref or unknown:
            return "replacement needs a calibrated tolerance and certified sampling bounds"
        allowed = Fraction(ref["replacement_atol"])
        if abs(new - old) + old_bound + new_bound > allowed:
            return "replacement differs from the baseline beyond its calibrated tolerance"
        if d_new + new_bound + ref_bound > allowed:
            return "replacement differs from the reference beyond its calibrated tolerance"
    return None

"""Pure-JSON parser, validator, and canonical digest helpers for WickIR v1.

This module uses only the Python standard library.  It never executes Python
expressions, imports user modules, or imports ``sft_wick``.  Records using
``wickir/v1.1`` or carrying delayed/grouped fields (``time_lags``,
``group_templates``, or ``time_delta`` expression nodes) are rejected with the
stable code ``unsupported_v1_1_feature`` rather than silently ignoring lags.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

from .errors import WickIRError

__all__ = [
    "SCHEMA_V1",
    "SCHEMA_V1_1",
    "EXPECTED_BARE_TO_MSR",
    "PropagatorSpec",
    "DiagramRecord",
    "ConventionsRecord",
    "ParsedRecord",
    "canonical_json_bytes",
    "record_digest",
    "structural_digest",
    "load_record",
]

SCHEMA_V1 = "wickir/v1"
SCHEMA_V1_1 = "wickir/v1.1"
_STRUCTURAL_DIGEST_SCHEMA = "wickir-eval-structure/v1"

_RECORD_KEYS = frozenset(
    {"schema", "conventions", "diagram", "spatial_structure", "evaluation"}
)
_DIAGRAM_KEYS = frozenset(
    {
        "propagators",
        "coupling_sum",
        "rational_prefactor",
        "integration_vars",
        "summation_indices",
        "n_response",
        "equal_time_aliases",
        "r_absorbed_pairs",
        "n_external_response",
        "vertex_types",
    }
)
_V1_1_DIAGRAM_KEYS = frozenset({"time_lags", "group_templates"})

EXPECTED_BARE_TO_MSR: dict[str, str] = {
    "local_drift": "-i",
    "nonlocal_cumulant": "-(i^m)/m! (m=rank)",
    "multiplicative_covariance": "1/2",
    "stratonovich_drift": "-i",
    "kramers_moyal": "-(i^m)/m! (m=n_psi)",
    "initial_mean_observable": "+i",
    "initial_mean_translated": "inherit",
}

_CONVENTIONS_KEYS = frozenset(
    {
        "target",
        "ito",
        "theta_at_zero",
        "response_phase",
        "numeric_response_phase",
        "observable_phase",
        "R_endpoint_order",
        "iso_R",
        "iso_C",
        "iso_C_scalar",
        "coupling_input",
        "bare_to_msr",
        "observable_time",
    }
)
_OBS_TIME_REQUIRED = frozenset(
    {
        "t_min",
        "integrate_over",
        "default_pinned_time",
        "integration_ceiling",
    }
)
_OBS_TIME_ALLOWED = _OBS_TIME_REQUIRED | {"swept_external_ceiling"}

_EXPR_FIELDS: dict[str, frozenset[str]] = {
    "rational": frozenset({"type", "numerator", "denominator"}),
    "symbol": frozenset({"type", "name", "indices", "spatial_args", "local"}),
    "propagator": frozenset(
        {"type", "kind", "index_left", "index_right", "spatial_left", "spatial_right"}
    ),
    "sum": frozenset({"type", "terms"}),
    "product": frozenset({"type", "factors"}),
    "sum_over_index": frozenset({"type", "index_name", "dimension", "body"}),
    "integral_over": frozenset({"type", "variable", "body"}),
    "kronecker_delta": frozenset({"type", "index1", "index2"}),
    "dirac_delta": frozenset({"type", "arg1", "arg2"}),
    "imaginary_unit": frozenset({"type"}),
}


@dataclass(frozen=True)
class PropagatorSpec:
    """One directed R or undirected C propagator decoded from WickIR."""

    kind: str
    index_left: str | None
    index_right: str | None
    spatial_left: str
    spatial_right: str


@dataclass(frozen=True)
class DiagramRecord:
    """Validated ``diagram`` block of a WickIR v1 record."""

    propagators: tuple[PropagatorSpec, ...]
    coupling_sum: dict[str, Any]
    rational_numerator: int
    rational_denominator: int
    integration_vars: tuple[str, ...]
    summation_indices: tuple[tuple[str, int], ...]
    n_response: int
    equal_time_aliases: tuple[tuple[str, str], ...]
    r_absorbed_pairs: tuple[tuple[str, str], ...]
    n_external_response: int
    vertex_types: tuple[Any, ...]


@dataclass(frozen=True)
class ConventionsRecord:
    """Validated ``conventions`` block of a WickIR v1 record."""

    target: str
    response_phase: bool
    iso_R: bool | None
    iso_C: bool | None
    t_min: float
    integrate_over: str | tuple[str, ...] | None
    swept_external_ceiling: str


@dataclass(frozen=True)
class ParsedRecord:
    """Decoded views of a wire record. Public evaluation snapshots ``raw`` again.

    This lets callers edit the JSON and replay it with validation and hashes
    that describe exactly the input used in that call.
    """

    schema: str
    conventions: ConventionsRecord
    diagram: DiagramRecord
    spatial_structure: dict[str, Any] | None
    evaluation: dict[str, Any]
    raw: dict[str, Any]

    @property
    def t_min(self) -> float:
        return self.conventions.t_min


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _require_str(value: Any, context: str) -> str:
    if not isinstance(value, str):
        raise WickIRError("invalid_diagram_fields", f"{context} must be a string")
    return value


def _require_optional_str(value: Any, context: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise WickIRError(
            "invalid_diagram_fields", f"{context} must be a string or null"
        )
    return value


def _require_str_list(value: Any, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise WickIRError(
            "invalid_diagram_fields", f"{context} must be a list of strings"
        )
    return tuple(value)


def _require_str_pairs(value: Any, context: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, list):
        raise WickIRError("invalid_diagram_fields", f"{context} must be a list")
    out: list[tuple[str, str]] = []
    for item in value:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or not isinstance(item[0], str)
            or not isinstance(item[1], str)
        ):
            raise WickIRError(
                "invalid_diagram_fields",
                f"{context} entries must be two-element string arrays",
            )
        out.append((item[0], item[1]))
    return tuple(out)


def _validate_propagator(node: Any) -> PropagatorSpec:
    if not isinstance(node, dict) or node.get("type") != "propagator":
        raise WickIRError(
            "invalid_expression", "expected WickIR propagator object"
        )
    if set(node) != _EXPR_FIELDS["propagator"]:
        raise WickIRError(
            "invalid_expression", "invalid WickIR propagator fields"
        )
    kind = node["kind"]
    if kind not in ("R", "C"):
        raise WickIRError(
            "invalid_expression", f"propagator kind must be 'R' or 'C', got {kind!r}"
        )
    return PropagatorSpec(
        kind=kind,
        index_left=_require_optional_str(node["index_left"], "propagator.index_left"),
        index_right=_require_optional_str(node["index_right"], "propagator.index_right"),
        spatial_left=_require_str(node["spatial_left"], "propagator.spatial_left"),
        spatial_right=_require_str(node["spatial_right"], "propagator.spatial_right"),
    )


def _validate_rational(node: Any, context: str) -> tuple[int, int]:
    if not isinstance(node, dict) or node.get("type") != "rational":
        raise WickIRError("invalid_expression", f"{context} must be a rational node")
    if set(node) != _EXPR_FIELDS["rational"]:
        raise WickIRError("invalid_expression", f"invalid fields in {context}")
    num, den = node["numerator"], node["denominator"]
    if not (_is_int(num) and _is_int(den)):
        raise WickIRError(
            "invalid_expression", f"{context} numerator/denominator must be integers"
        )
    if den == 0:
        raise WickIRError(
            "invalid_expression", f"{context} denominator must be nonzero"
        )
    return num, den


def _validate_expr(node: Any) -> dict[str, Any]:
    if not isinstance(node, dict) or not isinstance(node.get("type"), str):
        raise WickIRError(
            "unknown_expression_type", "expression node must be a dict with string 'type'"
        )
    tag = node["type"]
    if tag == "time_delta":
        raise WickIRError(
            "unsupported_v1_1_feature",
            "expression node 'time_delta' requires WickIR v1.1 delayed-measure support",
            node_type=tag,
        )
    expected = _EXPR_FIELDS.get(tag)
    if expected is None:
        raise WickIRError(
            "unknown_expression_type",
            f"unknown WickIR v1 expression node type {tag!r}",
            node_type=tag,
        )
    if set(node) != expected:
        raise WickIRError(
            "invalid_expression",
            f"invalid fields for WickIR expression node {tag!r}",
            node_type=tag,
        )
    if tag == "rational":
        _validate_rational(node, "rational")
    elif tag == "symbol":
        _require_str(node["name"], "symbol.name")
        _require_str_list(node["indices"], "symbol.indices")
        _require_str_list(node["spatial_args"], "symbol.spatial_args")
        if type(node["local"]) is not bool:
            raise WickIRError("invalid_expression", "symbol.local must be a boolean")
    elif tag == "propagator":
        _validate_propagator(node)
    elif tag == "sum":
        if not isinstance(node["terms"], list):
            raise WickIRError("invalid_expression", "sum.terms must be a list")
        for child in node["terms"]:
            _validate_expr(child)
    elif tag == "product":
        if not isinstance(node["factors"], list):
            raise WickIRError("invalid_expression", "product.factors must be a list")
        for child in node["factors"]:
            _validate_expr(child)
    elif tag == "sum_over_index":
        _require_str(node["index_name"], "sum_over_index.index_name")
        if not _is_int(node["dimension"]) or node["dimension"] < 1:
            raise WickIRError(
                "invalid_expression",
                "sum_over_index.dimension must be a positive integer",
            )
        _validate_expr(node["body"])
    elif tag == "integral_over":
        _require_str(node["variable"], "integral_over.variable")
        _validate_expr(node["body"])
    elif tag == "kronecker_delta":
        _require_str(node["index1"], "kronecker_delta.index1")
        _require_str(node["index2"], "kronecker_delta.index2")
    elif tag == "dirac_delta":
        _require_str(node["arg1"], "dirac_delta.arg1")
        _require_str(node["arg2"], "dirac_delta.arg2")
    elif tag == "imaginary_unit":
        pass
    return node


def _validate_vertex_types(value: Any) -> tuple[Any, ...]:
    if not isinstance(value, list):
        raise WickIRError("invalid_diagram_fields", "vertex_types must be a list")
    out = []
    for entry in value:
        if not isinstance(entry, list) or len(entry) != 2:
            raise WickIRError(
                "invalid_diagram_fields", "vertex_types entries must be 2-element arrays"
            )
        points = _require_str_list(entry[0], "vertex_types.points")
        tpl = entry[1]
        if not isinstance(tpl, list) or len(tpl) != 6:
            raise WickIRError(
                "invalid_diagram_fields", "vertex_types template must have 6 entries"
            )
        name = _require_str(tpl[0], "vertex_types.template.name")
        if any(type(tpl[i]) is not bool for i in (1, 2, 3)):
            raise WickIRError(
                "invalid_diagram_fields",
                "vertex_types template flags must be booleans",
            )
        fields_raw = tpl[4]
        if not isinstance(fields_raw, list):
            raise WickIRError(
                "invalid_diagram_fields", "vertex_types template fields must be a list"
            )
        fields = []
        for field in fields_raw:
            if (
                not isinstance(field, list)
                or len(field) != 3
                or not isinstance(field[0], str)
                or not isinstance(field[1], str)
                or not _is_int(field[2])
            ):
                raise WickIRError(
                    "invalid_diagram_fields",
                    "vertex_types field entry must be [str, str, int]",
                )
            fields.append((field[0], field[1], field[2]))
        symmetry = _require_str(tpl[5], "vertex_types.template.leg_symmetry")
        out.append((points, (name, tpl[1], tpl[2], tpl[3], tuple(fields), symmetry)))
    return tuple(out)


def _validate_conventions(conv: Any) -> ConventionsRecord:
    if not isinstance(conv, dict):
        raise WickIRError("unsupported_conventions", "conventions must be a JSON object")
    if set(conv) != _CONVENTIONS_KEYS:
        raise WickIRError(
            "unsupported_conventions",
            "conventions keys do not match WickIR v1 specification",
            keys=sorted(conv),
        )
    if conv["ito"] is not True or not _is_int(conv["theta_at_zero"]) or conv["theta_at_zero"] != 0:
        raise WickIRError(
            "invalid_ito_convention",
            "WickIR v1 requires ito=true and integer theta_at_zero=0",
        )
    target = conv["target"]
    if target not in ("moment", "connected", "self_energy", "skeleton"):
        raise WickIRError(
            "unsupported_conventions", f"unsupported target {target!r}", target=target
        )
    if type(conv["response_phase"]) is not bool:
        raise WickIRError(
            "unsupported_conventions", "response_phase must be a boolean"
        )
    if conv["numeric_response_phase"] != "(-i)^n_response":
        raise WickIRError(
            "unsupported_conventions",
            f"unsupported numeric_response_phase {conv['numeric_response_phase']!r}",
        )
    if conv["observable_phase"] != "i^n_external_response":
        raise WickIRError(
            "unsupported_conventions",
            f"unsupported observable_phase {conv['observable_phase']!r}",
        )
    if conv["R_endpoint_order"] != ["physical", "response"]:
        raise WickIRError(
            "unsupported_conventions",
            f"unsupported R_endpoint_order {conv['R_endpoint_order']!r}",
        )
    for flag in ("iso_R", "iso_C"):
        if conv[flag] is not None and type(conv[flag]) is not bool:
            raise WickIRError(
                "unsupported_conventions", f"{flag} must be a boolean or null"
            )
    if conv["iso_C_scalar"] != "common_diagonal":
        raise WickIRError(
            "unsupported_conventions",
            f"unsupported iso_C_scalar {conv['iso_C_scalar']!r}",
        )
    if conv["coupling_input"] != "msr_adjusted":
        raise WickIRError(
            "unsupported_conventions",
            f"unsupported coupling_input {conv['coupling_input']!r}",
        )
    if conv["bare_to_msr"] != EXPECTED_BARE_TO_MSR:
        raise WickIRError(
            "unsupported_conventions", "unsupported bare_to_msr convention mapping"
        )
    obs_time = conv["observable_time"]
    if not isinstance(obs_time, dict):
        raise WickIRError(
            "unsupported_conventions", "observable_time must be a JSON object"
        )
    if not (_OBS_TIME_REQUIRED <= set(obs_time) <= _OBS_TIME_ALLOWED):
        raise WickIRError(
            "unsupported_conventions",
            "observable_time keys do not match WickIR v1 specification",
            keys=sorted(obs_time),
        )
    if not _is_finite_number(obs_time["t_min"]):
        raise WickIRError(
            "unsupported_conventions", "observable_time.t_min must be a finite number"
        )
    if obs_time["default_pinned_time"] != "t_final":
        raise WickIRError(
            "unsupported_conventions",
            f"unsupported default_pinned_time {obs_time['default_pinned_time']!r}",
        )
    if obs_time["integration_ceiling"] != "max(t_final, *external_times.values())":
        raise WickIRError(
            "unsupported_conventions",
            f"unsupported integration_ceiling {obs_time['integration_ceiling']!r}",
        )
    swept_ceiling = obs_time.get("swept_external_ceiling", "t_final")
    if swept_ceiling != "t_final":
        raise WickIRError(
            "unsupported_conventions",
            f"unsupported swept_external_ceiling {swept_ceiling!r}",
        )
    raw_io = obs_time["integrate_over"]
    if raw_io is None:
        io_val: str | tuple[str, ...] | None = None
    elif isinstance(raw_io, str):
        io_val = raw_io
    elif isinstance(raw_io, list) and all(isinstance(x, str) for x in raw_io):
        io_val = tuple(raw_io)
    else:
        raise WickIRError(
            "unsupported_conventions",
            "observable_time.integrate_over must be null, a string, or a list of strings",
        )
    return ConventionsRecord(
        target=target,
        response_phase=conv["response_phase"],
        iso_R=conv["iso_R"],
        iso_C=conv["iso_C"],
        t_min=float(obs_time["t_min"]),
        integrate_over=io_val,
        swept_external_ceiling=swept_ceiling,
    )


def _validate_diagram(diag: Any) -> DiagramRecord:
    if not isinstance(diag, dict):
        raise WickIRError("invalid_diagram_fields", "diagram must be a JSON object")
    v1_1_keys = sorted(_V1_1_DIAGRAM_KEYS & set(diag))
    if v1_1_keys:
        raise WickIRError(
            "unsupported_v1_1_feature",
            f"WickIR v1.1 fields {v1_1_keys} are not supported by the v1 evaluator",
            fields=v1_1_keys,
        )
    if set(diag) != _DIAGRAM_KEYS:
        raise WickIRError(
            "invalid_diagram_fields",
            "diagram keys do not match WickIR v1 specification",
            keys=sorted(diag),
        )
    if not isinstance(diag["propagators"], list):
        raise WickIRError("invalid_diagram_fields", "propagators must be a list")
    propagators = tuple(_validate_propagator(p) for p in diag["propagators"])
    coupling_sum = _validate_expr(diag["coupling_sum"])
    num, den = _validate_rational(diag["rational_prefactor"], "rational_prefactor")
    integration_vars = _require_str_list(diag["integration_vars"], "integration_vars")
    internal = set(integration_vars)
    if len(internal) != len(integration_vars):
        raise WickIRError("invalid_diagram_fields", "duplicate variable in integration_vars")
    raw_sums = diag["summation_indices"]
    if not isinstance(raw_sums, list):
        raise WickIRError("invalid_diagram_fields", "summation_indices must be a list")
    summation_indices: list[tuple[str, int]] = []
    for entry in raw_sums:
        if (
            not isinstance(entry, list)
            or len(entry) != 2
            or not isinstance(entry[0], str)
            or not _is_int(entry[1])
            or entry[1] < 1
        ):
            raise WickIRError(
                "invalid_diagram_fields",
                "summation_indices entries must be [str, positive int]",
            )
        summation_indices.append((entry[0], entry[1]))
    if len({name for name, _ in summation_indices}) != len(summation_indices):
        raise WickIRError("invalid_diagram_fields", "duplicate index in summation_indices")
    for count_field in ("n_response", "n_external_response"):
        val = diag[count_field]
        if not _is_int(val) or val < 0:
            raise WickIRError(
                "invalid_diagram_fields",
                f"{count_field} must be a non-negative integer",
            )
    n_r = sum(p.kind == "R" for p in propagators)
    # Response endpoints use their original spatial labels, even on absorbed
    # edges. Sweeping an observable or aliasing its time does not change its role.
    external_r = sum(p.kind == "R" and p.spatial_right not in internal for p in propagators)
    if diag["n_response"] != n_r or diag["n_external_response"] != external_r:
        raise WickIRError(
            "invalid_diagram_fields",
            f"expected n_response={n_r} and n_external_response={external_r}",
        )
    aliases = _require_str_pairs(diag["equal_time_aliases"], "equal_time_aliases")
    absorbed = _require_str_pairs(diag["r_absorbed_pairs"], "r_absorbed_pairs")
    vertex_types = _validate_vertex_types(diag["vertex_types"])
    return DiagramRecord(
        propagators=propagators,
        coupling_sum=coupling_sum,
        rational_numerator=num,
        rational_denominator=den,
        integration_vars=integration_vars,
        summation_indices=tuple(summation_indices),
        n_response=diag["n_response"],
        equal_time_aliases=aliases,
        r_absorbed_pairs=absorbed,
        n_external_response=diag["n_external_response"],
        vertex_types=vertex_types,
    )


def canonical_json_bytes(payload: Any) -> bytes:
    """Canonical ASCII JSON encoding with sorted keys and no NaN/Infinity."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def record_digest(record: dict[str, Any]) -> str:
    """SHA-256 of the complete JSON record."""
    return hashlib.sha256(canonical_json_bytes(record)).hexdigest()


def structural_digest(parsed: ParsedRecord) -> str:
    """Versioned SHA-256 of the diagram structure and conventions only.

    Excludes run-level coordinates, fixed times, coupling amplitudes, and
    exported diagnostic blocks (``spatial_structure`` and ``evaluation``).
    """
    return _structural_digest(load_record(parsed))


def _structural_digest(parsed: ParsedRecord) -> str:
    """Hash the validated snapshot used by this evaluation."""
    payload = {
        "schema": _STRUCTURAL_DIGEST_SCHEMA,
        "wire_schema": parsed.schema,
        "diagram": parsed.raw["diagram"],
        "conventions": {
            "target": parsed.conventions.target,
            "iso_R": parsed.conventions.iso_R,
            "iso_C": parsed.conventions.iso_C,
            "t_min": parsed.conventions.t_min,
            "integrate_over": (
                list(parsed.conventions.integrate_over)
                if isinstance(parsed.conventions.integrate_over, tuple)
                else parsed.conventions.integrate_over
            ),
            "swept_external_ceiling": parsed.conventions.swept_external_ceiling,
        },
    }
    return f"{_STRUCTURAL_DIGEST_SCHEMA}:{hashlib.sha256(canonical_json_bytes(payload)).hexdigest()}"


def _finite_json_float(value: str) -> float:
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"non-finite number {value}")
    return number


def _unique_json_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON member {key!r}")
        obj[key] = value
    return obj


def load_record(source: ParsedRecord | dict[str, Any] | str | bytes | Path) -> ParsedRecord:
    """Read a fresh validated snapshot of JSON or of a previously parsed record."""
    if isinstance(source, ParsedRecord):
        source = source.raw
    if isinstance(source, Path):
        source = source.read_bytes()
    try:
        if isinstance(source, dict):
            source = canonical_json_bytes(source)
        if not isinstance(source, (str, bytes)):
            raise TypeError(f"unsupported WickIR input {type(source).__name__}")
        raw = json.loads(source, parse_float=_finite_json_float, parse_constant=_finite_json_float,
                         object_pairs_hook=_unique_json_object)
    except (UnicodeDecodeError, TypeError, ValueError) as exc:
        raise WickIRError("invalid_record_fields", f"invalid JSON: {exc}") from exc

    if not isinstance(raw, dict):
        raise WickIRError("invalid_record_fields", "WickIR record must be a JSON object")
    schema = raw.get("schema")
    if schema == SCHEMA_V1_1:
        raise WickIRError(
            "unsupported_v1_1_feature",
            "schema 'wickir/v1.1' (grouped vertices / fixed delays) is not supported "
            "by the v1 evaluator; lags are never silently ignored",
            schema=schema,
        )
    if schema != SCHEMA_V1:
        raise WickIRError(
            "unsupported_schema",
            f"expected WickIR schema {SCHEMA_V1!r}, got {schema!r}",
            schema=schema,
        )
    if set(raw) != _RECORD_KEYS:
        raise WickIRError(
            "invalid_record_fields",
            "WickIR record must have keys schema, conventions, diagram, "
            "spatial_structure, evaluation",
            keys=sorted(raw),
        )
    spatial = raw["spatial_structure"]
    if spatial is not None and not isinstance(spatial, dict):
        raise WickIRError(
            "invalid_record_fields", "spatial_structure must be an object or null"
        )
    if spatial is not None:
        extended = _V1_1_DIAGRAM_KEYS.intersection(spatial)
        if extended:
            raise WickIRError(
                "unsupported_v1_1_feature",
                f"grouped/delayed spatial fields require WickIR v1.1: {sorted(extended)}",
            )
    evaluation = raw["evaluation"]
    if not isinstance(evaluation, dict):
        raise WickIRError("invalid_record_fields", "evaluation must be an object")

    conventions = _validate_conventions(raw["conventions"])
    diagram = _validate_diagram(raw["diagram"])
    return ParsedRecord(
        schema=schema,
        conventions=conventions,
        diagram=diagram,
        spatial_structure=spatial,
        evaluation=evaluation,
        raw=raw,
    )

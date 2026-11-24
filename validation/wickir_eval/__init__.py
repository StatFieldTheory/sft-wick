"""Structurally independent WickIR v1 evaluator (Python stdlib + NumPy only).

This package never imports ``sft_wick`` or any lowering/adapter module in
``validation/``.  It derives R direction groups, equal-time classes, and
causal time orderings directly from the serialized ``diagram`` block, reports
any structural divergence against ``spatial_structure`` before numerical
evaluation, explicitly rejects unsupported ``wickir/v1.1`` delayed/grouped
records, and uses conditional and causal-simplex Gauss-Legendre quadrature.
"""

from .algebra import (
    BARE_TO_MSR_KINDS,
    bare_to_msr,
    i_power,
    literal_component,
    observable_phase_factor,
    response_phase_factor,
)
from .errors import StructureDivergence, WickIRError
from .evaluator import (
    EvalResult,
    check_structure,
    evaluate_diagram,
    evaluate_expansion,
)
from .quadrature import DIAG_C_RTOL, ISO_C_RTOL, CallContext, resolve_call_context
from .schema import (
    EXPECTED_BARE_TO_MSR,
    SCHEMA_V1,
    SCHEMA_V1_1,
    ConventionsRecord,
    DiagramRecord,
    ParsedRecord,
    PropagatorSpec,
    canonical_json_bytes,
    load_record,
    record_digest,
    structural_digest,
)
from .structure import DerivedStructure, analyze_diagram, compare_structure

__all__ = [
    "BARE_TO_MSR_KINDS",
    "DIAG_C_RTOL",
    "EXPECTED_BARE_TO_MSR",
    "ISO_C_RTOL",
    "SCHEMA_V1",
    "SCHEMA_V1_1",
    "CallContext",
    "ConventionsRecord",
    "DerivedStructure",
    "DiagramRecord",
    "EvalResult",
    "ParsedRecord",
    "PropagatorSpec",
    "StructureDivergence",
    "WickIRError",
    "analyze_diagram",
    "bare_to_msr",
    "canonical_json_bytes",
    "check_structure",
    "compare_structure",
    "evaluate_diagram",
    "evaluate_expansion",
    "i_power",
    "literal_component",
    "load_record",
    "observable_phase_factor",
    "record_digest",
    "resolve_call_context",
    "response_phase_factor",
    "structural_digest",
]

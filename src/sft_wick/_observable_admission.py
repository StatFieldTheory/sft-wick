"""Admission checks for the public symbolic expansion entry points."""

from __future__ import annotations

from ._core.indices import literal_component


def check_literal_component_labels(observable) -> None:
    """Refuse an observable component label that is a numeric literal
    naming no component of its field.

    A literal label counts from 1 (:func:`~sft_wick.indices.literal_component`):
    ``phi('1', 'x')`` is component 0 and ``phi('N', 'x')`` component
    ``N - 1``.  Without this check an out-of-range literal reaches the
    arrays: ``phi('0', 'x')`` reads component ``-1``, which NumPy indexing
    wraps to the last component, and a label above ``N`` raises
    ``IndexError``, or gives 0 where only a Kronecker delta reads it
    (``iso_C``, ``iso_R``).

    The check runs when the diagrams are built, before any
    ``fixed_indices`` exist, so it refuses an out-of-range literal even
    when the evaluation would pin it.  A pin of an in-range literal takes
    precedence over its literal reading in every resolver; a letter label
    is the spelling whose component is chosen at evaluation time.

    Args:
        observable: the external operators.

    Raises:
        ValueError: if a component label parses as an integer outside
            ``1..n_components`` of its operator's field, pinned or not.
    """
    for op in observable:
        label = getattr(op, "component_index", None)
        if label is None:
            continue
        component = literal_component(label)
        n = op.field.n_components
        if component is None or 0 <= component < n:
            continue
        raise ValueError(
            f"observable operator {op!r}: the component label {label!r} is "
            f"a numeric literal, and literal labels count from 1 ('1' is "
            f"component 0), so it names no component of a field with "
            f"n_components={n}.  A numeric label must lie in 1..{n} even "
            f"when fixed_indices pins it.  Write a literal from 1 to {n}, or "
            f"a letter label such as 'a' and pin it through fixed_indices, "
            f"whose values count from 0."
        )


ROUTING_MODES = ("enumerate", "multiplicity")


def validate_routing(routing: str) -> None:
    if not isinstance(routing, str) or routing not in ROUTING_MODES:
        raise ValueError("routing must be 'enumerate' or 'multiplicity'")

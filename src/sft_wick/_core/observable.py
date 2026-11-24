"""Input validation for symbolic Wick expansion."""

from __future__ import annotations

from .indices import literal_component


def check_distinct_external_labels(observable, order: int = 1) -> None:
    """Refuse an observable whose external operators share a spatial
    label, at interacting orders.

    The spatial Wick engine (:func:`sft_wick.wick.wick_contract_spatial`)
    enumerates topologies keyed by spatial LABEL, and
    :func:`_enumerate_component_routings` recovers the operator-level
    pairings of each by permuting the operators at vertex points.  It
    leaves observable points alone, on the assumption that each carries
    exactly one operator.  Two externals sharing a label break that
    assumption, and the result is silently wrong, by a factor 2 in the
    order-2 F channel of demo2's system and not at all in its FK channel,
    so the error is not uniform.

    **Why this is a refusal and not a multiplicity fix.**  What the
    collapse loses is not a factor but a SUM over the assignments of
    external operators to legs, each carrying its own component-index
    routing::

        ("phi_a(x)", "phi_b(y)", "phi_c(z)")
            -> K_abc + K_acb + K_bac + K_bca + K_cab + K_cba
        ("phi_a(x)", "phi_b(x)", "phi_c(x)")
            -> K_abc

    Multiplying the survivor by ``3!`` reproduces the sum only for a
    coupling symmetric under all six permutations.  Supporting the
    spelling properly means keeping external operators distinguishable
    through the label-keyed enumeration, so every routing is enumerated
    rather than reconstructed from a count.

    **Order 0 is exempt, and is checked rather than assumed.**  The
    free-theory contraction keeps every routing even at coincident
    labels: ``<phi_a phi_b phi_c phi_d>`` gives
    ``C_ab C_cd + C_ac C_bd + C_ad C_bc`` either way, and the scalar
    ``<psi(w) phi(x) phi(x) phi(x)>`` gives ``3 R(x,w) C(x,x)`` against the
    distinct-label ``R(x,w)C(y,z) + R(y,w)C(x,z) + R(z,w)C(x,y)``.  The
    loss appears only once vertices are present, when the downstream
    diagram-isomorphism pass merges topologies that the external
    collapse has made isomorphic.  Order 0, which is what the
    equal-point Itô tests use, is left alone.

    The refusal at ``order >= 1`` is conservative: some channels there
    are unaffected (demo2's order-2 ``FK`` is exactly right at
    coincident labels while its ``F`` channel is low by 2).  Refusing a
    case that happens to be correct costs a user one rewrite; a silently
    wrong number is not detected at all.

    Coincident external POINTS are supported: give them distinct
    labels and equal positions, which is what every demo does.

    Args:
        observable: the external operators.
        order: the highest perturbative order being computed.  Order 0
            is exempt (see above).

    Raises:
        ValueError: if two or more external operators share a spatial
            label and ``order >= 1``.
    """
    if order < 1:
        return
    seen: dict[str, int] = {}
    for op in observable:
        arg = getattr(op, "spatial_arg", None)
        if arg is None:
            continue
        seen[arg] = seen.get(arg, 0) + 1
    repeated = sorted(lab for lab, n in seen.items() if n > 1)
    if not repeated:
        return
    lab = repeated[0]
    raise ValueError(
        f"{seen[lab]} external operators share the same spatial label "
        f"{lab!r}"
        + (
            f" (also: {', '.join(repr(x) for x in repeated[1:])})"
            if len(repeated) > 1
            else ""
        )
        + ".  This is not supported: the spatial contraction is keyed by "
        "label, so operators sharing one are collapsed without their "
        "distinct component-index routings, giving a silently wrong "
        "answer.  Give each external operator a DISTINCT label and set "
        "them to the same point through the `positions` argument of "
        "Expansion.evaluate / sweep -- e.g. "
        '("phi_a(x)", "phi_b(y)") with positions={"x": 0.0, "y": 0.0} '
        'instead of ("phi_a(x)", "phi_b(x)").'
    )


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

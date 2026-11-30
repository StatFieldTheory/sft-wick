"""Wick topology grouping and component routing."""

from __future__ import annotations

from collections.abc import Mapping

from .diagrams import _is_zero
from .expressions import (
    ZERO,
    Expr,
    Product,
    Propagator,
    Rational,
    Sum,
    canonical_edge,
)
from .fields import FieldOperator
from .propagators import propagator
from .simplify import (
    _apply_index_sub,
    _canonical_diagram_form,
    _match_propagators_after_spatial,
    _try_add_index_perm,
)
from .wick import (
    Pairing,
    SpatialSignature,
)


def _collect_grouped_wick(
    groups: dict[SpatialSignature, list[tuple[list[Propagator], Pairing]]],
    pure_coupling: Expr,
    internal_indices: set[str],
    integration_vars: frozenset[str],
    same_time_groups: tuple[tuple[str, ...], ...] = (),
    dimensions: Mapping[str, int] | None = None,
) -> Expr:
    """Pre-collect Wick contraction results grouped by spatial signature.

    Instead of building a huge Sum and relying on collect_by_diagram,
    this function:

    1. Computes component-index permutations within each spatial group.
    2. Merges spatial groups that share the same canonical diagram form
       (i.e. are related by integration-variable relabeling).
    3. Returns a compact Sum with one term per distinct Feynman diagram.

    The ``pure_coupling`` should be the coupling expression **without**
    the rational prefactor (so that ``_extract_diagram_records`` can
    cleanly separate coupling from prefactor).

    ``same_time_groups`` holds the legs of each ``equal_time`` vertex
    instance.  A merged diagram keeps the propagators and the
    ``equal_time_aliases`` of its first contraction, so a relabeling that
    moved a leg from one equal-time group to another would evaluate the
    other contractions with the wrong time structure; the canonical form
    therefore keeps the groups (see :func:`_canonical_diagram_form`).

    ``dimensions`` gives the range of each summed index; an index is
    renamed only onto one with the same range, which matters when fields
    with different component counts meet at one vertex.
    """
    from collections import defaultdict

    if not groups:
        return ZERO

    # --- Phase 1: Within each spatial group, collect component-index perms ---
    # Each spatial group's pairings share the same propagator spatial
    # positions but differ in component indices.
    spatial_collected: list[tuple[list[Propagator], list[dict[str, str]]]] = []

    for sig, group_entries in groups.items():
        ref_props = group_entries[0][0]
        perms: list[dict[str, str]] = [{}]  # identity for reference

        for props, _pairing in group_entries[1:]:
            comp_perm = _fast_component_match(
                ref_props,
                props,
                internal_indices,
                dimensions,
            )
            if comp_perm is not None:
                perms.append(comp_perm)
            else:
                # Fallback: treat as its own 1-element group
                spatial_collected.append((props, [{}]))

        spatial_collected.append((ref_props, perms))

    # --- Phase 2: Group by canonical diagram form ---
    canonical_groups: dict[
        tuple[tuple[str, str, str], ...],
        list[tuple[list[Propagator], list[dict[str, str]], dict[str, str]]],
    ] = defaultdict(list)

    for ref_props, perms in spatial_collected:
        canon, mapping = _canonical_diagram_form(
            ref_props,
            integration_vars,
            same_time_groups,
        )
        canonical_groups[canon].append((ref_props, perms, mapping))

    # --- Phase 3: Merge and build expression ---
    result_terms: list[Expr] = []

    for canon, entries in canonical_groups.items():
        ref_props_0, perms_0, mapping_0 = entries[0]
        ref_inv_0 = {v: k for k, v in mapping_0.items()}

        all_coupling_terms: list[Expr] = []

        for ref_props, perms, mapping in entries:
            # Spatial relabeling: map this entry's vars to the canonical ref
            spatial_perm: dict[str, str] = {}
            for orig, canon_name in mapping.items():
                target = ref_inv_0.get(canon_name, canon_name)
                if orig != target:
                    spatial_perm[orig] = target

            # Component-index matching between this entry's ref props and
            # the canonical group's ref props
            if ref_props is ref_props_0 and not spatial_perm:
                cross_comp_perm: dict[str, str] = {}
            else:
                cross_result = _match_propagators_after_spatial(
                    ref_props_0,
                    ref_props,
                    spatial_perm,
                    internal_indices,
                    dimensions,
                )
                if cross_result is None:
                    # Cannot merge: add each within-group perm separately
                    for wp in perms:
                        permuted = _apply_index_sub(pure_coupling, wp)
                        prop_expr = (
                            Product(tuple(ref_props))
                            if len(ref_props) > 1
                            else ref_props[0]
                        )
                        result_terms.append(Product((permuted, prop_expr)))
                    continue
                cross_comp_perm = cross_result

            cross_full = {**spatial_perm, **cross_comp_perm}

            # Compose cross-group perm with each within-group perm
            for wp in perms:
                total_perm: dict[str, str] = {}
                for k, v in wp.items():
                    total_perm[k] = cross_full.get(v, v)
                for k, v in cross_full.items():
                    if k not in total_perm:
                        total_perm[k] = v
                # Remove identity mappings
                total_perm = {k: v for k, v in total_perm.items() if k != v}
                all_coupling_terms.append(
                    _apply_index_sub(pure_coupling, total_perm)
                )

        # Build: (sum of permuted couplings) × (reference propagators)
        if len(all_coupling_terms) == 1:
            coupling_expr: Expr = all_coupling_terms[0]
        else:
            # Fast path: check if all are identical
            if all(t == all_coupling_terms[0] for t in all_coupling_terms[1:]):
                n_terms = len(all_coupling_terms)
                coupling_expr = Product((Rational(n_terms, 1), all_coupling_terms[0]))
            else:
                # Hash-based dedup instead of full simplify
                term_counts: dict[Expr, int] = {}
                for t in all_coupling_terms:
                    term_counts[t] = term_counts.get(t, 0) + 1
                deduped: list[Expr] = []
                for t, count in term_counts.items():
                    if count == 1:
                        deduped.append(t)
                    else:
                        deduped.append(Product((Rational(count, 1), t)))
                coupling_expr = deduped[0] if len(deduped) == 1 else Sum(tuple(deduped))

        prop_expr = (
            Product(tuple(ref_props_0)) if len(ref_props_0) > 1 else ref_props_0[0]
        )
        result_terms.append(Product((coupling_expr, prop_expr)))

    if not result_terms:
        return ZERO
    if len(result_terms) == 1:
        return result_terms[0]
    return Sum(tuple(result_terms))


def _enumerate_component_routings(
    ref_props: list[Propagator],
    rep_pairing: Pairing,
    all_ops: list[FieldOperator],
    vertex_points: frozenset[str],
) -> list[tuple[list[Propagator], Pairing]]:
    """Enumerate all component-index routings for a given spatial topology.

    Given a spatial topology (from ``wick_contract_spatial``), permute field
    operators at each vertex point among same-type edge slots to recover all
    distinct operator-level pairings within this topology.

    Returns a list of ``(propagator_list, pairing)`` suitable for feeding
    into ``_collect_grouped_wick``.
    """
    from itertools import permutations
    from itertools import product as cartesian_product

    n_edges = len(rep_pairing)

    # Step 1: Build edge slot structure from the representative pairing.
    # For each edge, record which operator fills the left and right slot,
    # and classify each slot by (spatial_point, field_type).
    # slots_at_point[spatial_point][field_type] = [(edge_idx, side), ...]
    slots_at_point: dict[str, dict[str, list[tuple[int, str]]]] = {}
    ops_at_slots: dict[str, dict[str, list[int]]] = (
        {}
    )  # same structure but stores op indices

    for edge_idx, (op_left, op_right) in enumerate(rep_pairing):
        prop = ref_props[edge_idx]
        if prop.kind == "R":
            # Left = phi, right = psi
            phi_pt = all_ops[op_left].spatial_arg
            psi_pt = all_ops[op_right].spatial_arg
            slots_at_point.setdefault(phi_pt, {}).setdefault("phi", []).append(
                (edge_idx, "left")
            )
            ops_at_slots.setdefault(phi_pt, {}).setdefault("phi", []).append(op_left)
            slots_at_point.setdefault(psi_pt, {}).setdefault("psi", []).append(
                (edge_idx, "right")
            )
            ops_at_slots.setdefault(psi_pt, {}).setdefault("psi", []).append(op_right)
        else:
            # C edge: both sides are phi
            left_pt = all_ops[op_left].spatial_arg
            right_pt = all_ops[op_right].spatial_arg
            slots_at_point.setdefault(left_pt, {}).setdefault("phi", []).append(
                (edge_idx, "left")
            )
            ops_at_slots.setdefault(left_pt, {}).setdefault("phi", []).append(op_left)
            slots_at_point.setdefault(right_pt, {}).setdefault("phi", []).append(
                (edge_idx, "right")
            )
            ops_at_slots.setdefault(right_pt, {}).setdefault("phi", []).append(op_right)

    # Step 2: At each vertex point, enumerate permutations of operators
    # among same-type slots. Observable points are fixed.
    per_point_perms: list[list[dict[tuple[int, str], int]]] = []
    point_keys: list[tuple[str, str]] = []  # (point, field_type)

    for point in sorted(slots_at_point.keys()):
        if point not in vertex_points:
            continue  # Observable point: no permutation
        for ftype in sorted(slots_at_point[point].keys()):
            slots = slots_at_point[point][ftype]
            ops = ops_at_slots[point][ftype]
            if len(ops) <= 1:
                continue  # Only one operator: no permutation needed
            # Enumerate all permutations of ops among slots
            point_perms: list[dict[tuple[int, str], int]] = []
            for perm_ops in permutations(ops):
                mapping: dict[tuple[int, str], int] = {}
                for slot, new_op in zip(slots, perm_ops):
                    mapping[slot] = new_op
                point_perms.append(mapping)
            per_point_perms.append(point_perms)
            point_keys.append((point, ftype))

    # Step 3: Cartesian product of per-point permutations
    if not per_point_perms:
        # No permutations possible: only the reference pairing
        return [(list(ref_props), rep_pairing)]

    # Build base assignment: slot → operator (from reference pairing)
    base_assign: dict[tuple[int, str], int] = {}
    for point in slots_at_point:
        for ftype in slots_at_point[point]:
            for slot, op_idx in zip(
                slots_at_point[point][ftype], ops_at_slots[point][ftype]
            ):
                base_assign[slot] = op_idx

    seen_pairings: set[tuple[tuple[int, int], ...]] = set()
    results: list[tuple[list[Propagator], Pairing]] = []

    for combo in cartesian_product(*per_point_perms):
        # Merge all per-point slot reassignments into the base
        assign = dict(base_assign)
        for point_mapping in combo:
            assign.update(point_mapping)

        # Build new pairing and propagators from the assignment
        new_pairs: list[tuple[int, int]] = []
        new_props: list[Propagator] = []
        for edge_idx in range(n_edges):
            prop = ref_props[edge_idx]
            left_op = assign[(edge_idx, "left")]
            right_op = assign[(edge_idx, "right")]
            new_pairs.append((left_op, right_op))
            new_props.append(
                propagator(prop.kind, all_ops[left_op], all_ops[right_op])
            )

        # De-duplicate: canonicalize the pairing
        canon_pairing = tuple(sorted(tuple(sorted(pair)) for pair in new_pairs))
        if canon_pairing in seen_pairings:
            continue
        seen_pairings.add(canon_pairing)
        results.append((new_props, tuple(new_pairs)))

    return results


def _fast_component_match(
    ref_props: list[Propagator],
    other_props: list[Propagator],
    internal_indices: set[str],
    dimensions: Mapping[str, int] | None = None,
) -> dict[str, str] | None:
    """Fast component-index matching for props with identical spatial structure.

    Unlike the general ``_match_propagators_after_spatial``, this assumes
    spatial positions are already identical (no spatial perm).  It groups
    propagators by their exact ``(kind, spatial_left, spatial_right)``
    tuple and only tries permutations within tied groups.
    """
    from collections import defaultdict
    from itertools import permutations as iterperms

    # Group both lists by exact spatial key (including C directionality)
    ref_by_key: dict[tuple, list[int]] = defaultdict(list)
    other_by_key: dict[tuple, list[int]] = defaultdict(list)
    for i, p in enumerate(ref_props):
        key = (p.kind, p.spatial_left, p.spatial_right)
        ref_by_key[key].append(i)
    for i, p in enumerate(other_props):
        key = (p.kind, p.spatial_left, p.spatial_right)
        other_by_key[key].append(i)

    # Also handle C symmetry: C(x,y) matches C(y,x)
    # First try exact match; if keys don't align, try with C flipped
    if set(ref_by_key.keys()) != set(other_by_key.keys()):
        # Re-group other with C-flipped keys
        other_by_key_flip: dict[tuple, list[tuple[int, bool]]] = defaultdict(list)
        for i, p in enumerate(other_props):
            if p.kind == "C":
                # Try canonical key
                ckey = canonical_edge("C", p.spatial_left, p.spatial_right)
                flipped = p.spatial_left > p.spatial_right
                other_by_key_flip[ckey].append((i, flipped))
            else:
                other_by_key_flip[(p.kind, p.spatial_left, p.spatial_right)].append(
                    (i, False)
                )

        ref_by_key_canon: dict[tuple, list[tuple[int, bool]]] = defaultdict(list)
        for i, p in enumerate(ref_props):
            if p.kind == "C":
                ckey = canonical_edge("C", p.spatial_left, p.spatial_right)
                flipped = p.spatial_left > p.spatial_right
                ref_by_key_canon[ckey].append((i, flipped))
            else:
                ref_by_key_canon[(p.kind, p.spatial_left, p.spatial_right)].append(
                    (i, False)
                )

        if set(ref_by_key_canon.keys()) != set(other_by_key_flip.keys()):
            return None

        # Use canonical matching with flip tracking
        perm: dict[str, str] = {}
        for key in ref_by_key_canon:
            ri_list = ref_by_key_canon[key]
            oi_list = other_by_key_flip[key]
            if len(ri_list) != len(oi_list):
                return None
            if len(ri_list) == 1:
                ri, r_flip = ri_list[0]
                oi, o_flip = oi_list[0]
                actual_flip = r_flip != o_flip
                if not _try_add_index_perm(
                    perm, ref_props[ri], other_props[oi], actual_flip, internal_indices,
                    dimensions,
                ):
                    return None
            else:
                # Try all permutations of the group
                found = False
                for op in iterperms(oi_list):
                    test_perm = dict(perm)
                    ok = True
                    for (ri, r_flip), (oi, o_flip) in zip(ri_list, op):
                        actual_flip = r_flip != o_flip
                        if not _try_add_index_perm(
                            test_perm,
                            ref_props[ri],
                            other_props[oi],
                            actual_flip,
                            internal_indices,
                            dimensions,
                        ):
                            ok = False
                            break
                    if ok:
                        perm = test_perm
                        found = True
                        break
                if not found:
                    return None
        return perm

    # Fast path: exact key match (no C flipping needed)
    perm = {}
    for key in ref_by_key:
        ri_list = ref_by_key[key]
        oi_list = other_by_key[key]
        if len(ri_list) != len(oi_list):
            return None
        if len(ri_list) == 1:
            ri, oi = ri_list[0], oi_list[0]
            if not _try_add_index_perm(
                perm, ref_props[ri], other_props[oi], False, internal_indices, dimensions
            ):
                return None
        else:
            found = False
            for op in iterperms(oi_list):
                test_perm = dict(perm)
                ok = True
                for ri, oi in zip(ri_list, op):
                    if not _try_add_index_perm(
                        test_perm,
                        ref_props[ri],
                        other_props[oi],
                        False,
                        internal_indices,
                        dimensions,
                    ):
                        ok = False
                        break
                if ok:
                    perm = test_perm
                    found = True
                    break
            if not found:
                return None
    return perm


def _extract_diagram_records(
    expr: Expr,
) -> list[tuple[tuple[Propagator, ...], Expr]]:
    """Extract ``(propagators, coupling_sum)`` from ``_collect_grouped_wick`` output.

    The output has a known structure: each diagram is a ``Product``
    whose factors include propagators and coupling expressions.  The
    ``Product`` constructor auto-flattens, so the factors may be
    interleaved.  We separate them by type.

    Records with identical propagator sets are merged (their couplings
    are summed).
    """
    from collections import defaultdict

    if _is_zero(expr):
        return []

    terms = list(expr.terms) if isinstance(expr, Sum) else [expr]

    raw_records: list[tuple[tuple[Propagator, ...], Expr]] = []
    for term in terms:
        if isinstance(term, Product):
            props: list[Propagator] = []
            coupling_factors: list[Expr] = []
            for f in term.factors:
                if isinstance(f, Propagator):
                    props.append(f)
                else:
                    coupling_factors.append(f)
            if not props:
                continue
            if coupling_factors:
                coupling: Expr = (
                    coupling_factors[0]
                    if len(coupling_factors) == 1
                    else Product(tuple(coupling_factors))
                )
            else:
                coupling = Rational(1)
            raw_records.append((tuple(props), coupling))
        elif isinstance(term, Propagator):
            raw_records.append(((term,), Rational(1)))

    # Merge records with identical propagator sets
    grouped: dict[tuple[Propagator, ...], list[Expr]] = defaultdict(list)
    for props_t, coupling in raw_records:
        grouped[props_t].append(coupling)

    records: list[tuple[tuple[Propagator, ...], Expr]] = []
    for props_t, couplings in grouped.items():
        if len(couplings) == 1:
            records.append((props_t, couplings[0]))
        else:
            records.append((props_t, Sum(tuple(couplings))))
    return records

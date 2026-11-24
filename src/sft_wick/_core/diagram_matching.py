"""Canonical equivalence of Wick propagator diagrams."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Mapping
from itertools import permutations

from .expressions import (
    DiracDelta,
    Expr,
    IntegralOver,
    KroneckerDelta,
    Product,
    Propagator,
    Sum,
    SumOverIndex,
    Symbol,
    TimeDelta,
    canonical_edge,
)


def _complete_permutation(
    perm: dict[str, str],
    dimensions: Mapping[str, int] | None = None,
) -> dict[str, str] | None:
    """Extend a renaming of dummy labels to a permutation of them.

    Matching propagators names only the labels they carry.  A label that
    lives in the coupling alone is still a dummy, and it has to move out of
    the way: ``{j: i}`` alone would turn ``F_ij`` into ``F_ii``.

    A summed index runs over its own range, so the labels that move out of
    the way are paired within one range of ``dimensions``.  Labels not in
    ``dimensions`` (points) form one more class.

    Returns ``None`` when two labels map to one, which no renaming of dummies
    does, or when a range cannot be closed.
    """
    images = set(perm.values())
    if len(images) != len(perm):
        return None
    dims = dimensions or {}
    free_images: dict[int | None, list[str]] = defaultdict(list)
    free_keys: dict[int | None, list[str]] = defaultdict(list)
    for name in sorted(images - perm.keys()):
        free_images[dims.get(name)].append(name)
    for name in sorted(perm.keys() - images):
        free_keys[dims.get(name)].append(name)
    out = dict(perm)
    for dim in set(free_images) | set(free_keys):
        if len(free_images[dim]) != len(free_keys[dim]):
            return None
        out.update(zip(free_images[dim], free_keys[dim]))
    return out


def _same_time_edges(
    same_time_groups: tuple[tuple[str, ...], ...],
    mapping: dict[str, str],
) -> list[tuple[str, str, str]]:
    """``("E", u, v)`` for every pair of legs in one equal-time group,
    after relabeling by ``mapping``."""
    edges: list[tuple[str, str, str]] = []
    for group in same_time_groups:
        mapped = sorted(mapping.get(v, v) for v in group)
        for i, u in enumerate(mapped):
            for v in mapped[i + 1:]:
                edges.append(("E", u, v))
    return edges


def _canonical_diagram_form(
    props: list[Propagator],
    integration_vars: frozenset[str],
    same_time_groups: tuple[tuple[str, ...], ...] = (),
) -> tuple[tuple[tuple[str, str, str], ...], dict[str, str]]:
    """Compute canonical graph form for a set of propagators.

    Tries all permutations of integration variables (internal spatial
    points), keeping external spatial variables fixed.  For each
    permutation, computes the sorted edge list using
    :func:`~sft_wick.expressions.canonical_edge`, then picks the lexicographically smallest.

    ``same_time_groups`` lists the leg labels of each ``equal_time``
    non-local vertex instance: the legs of one group share one time
    variable.  Each group enters the form as a clique of ``("E", u, v)``
    edges, so two contractions have the same form only if a relabeling
    maps every group onto a group.  The propagators alone do not record
    which legs share a time: two copies of an equal-time vertex whose
    legs meet six external points as {x1,x2,x3}{x4,x5,x6} and as
    {x1,x2,x4}{x3,x5,x6} have isomorphic propagator graphs and different
    time integrals.

    Returns ``(canonical_edges, best_mapping)`` where *best_mapping*
    maps original internal spatial variable names to the permuted names
    that produced the winning form.
    """
    # Collect all spatial variables appearing in propagators
    all_spatial: set[str] = set()
    for p in props:
        all_spatial.add(p.spatial_left)
        all_spatial.add(p.spatial_right)

    # Internal = integration variables that actually appear in propagators
    internal = sorted(all_spatial & integration_vars)

    # Trivial case: no internal variables to permute
    if not internal:
        form = tuple(sorted(
            [canonical_edge(p.kind, p.spatial_left, p.spatial_right)
             for p in props] + _same_time_edges(same_time_groups, {})
        ))
        return form, {}

    best_form: tuple[tuple[str, str, str], ...] | None = None
    best_mapping: dict[str, str] = {}

    # Try all permutations of internal variables (k! where k = |internal| ≤ 4
    # in practice, so at most 24 iterations).  Signature-based pruning is
    # deliberately avoided: local 1-hop signatures only capture graph
    # automorphisms, not the cross-graph relabelings needed for canonical
    # form minimization, and can incorrectly prevent the true minimum from
    # being found (e.g. when two nodes have different local degrees but the
    # graph is still isomorphic to another via a cross-signature permutation).
    for perm in permutations(internal):
        mapping: dict[str, str] = dict(zip(internal, perm))
        edges_list: list[tuple[str, str, str]] = []
        for p in props:
            sl = mapping.get(p.spatial_left, p.spatial_left)
            sr = mapping.get(p.spatial_right, p.spatial_right)
            edges_list.append(canonical_edge(p.kind, sl, sr))
        edges_list.extend(_same_time_edges(same_time_groups, mapping))
        form = tuple(sorted(edges_list))
        if best_form is None or form < best_form:
            best_form = form
            best_mapping = mapping

    assert best_form is not None
    return best_form, best_mapping


def _try_add_index_perm(
    perm: dict[str, str],
    ref_prop: Propagator,
    other_prop: Propagator,
    flipped: bool,
    internal_indices: Collection[str],
    dimensions: Mapping[str, int] | None = None,
) -> bool:
    """Try to add component-index mappings from other_prop to ref_prop.

    A renaming of dummy indices is a bijection.  An internal index that
    meets itself is recorded as ``i -> i``, so a later ``j -> i`` is
    refused: skipping the identity would let ``R_ai R_bi`` and
    ``R_aj R_bi`` merge.  Equal indices outside ``internal_indices`` are
    not renamed and need no entry.

    With ``dimensions``, an index is renamed only to one summed over the
    same range: ``sum_{i<2} sum_{j<3} F_ij R_aj`` is not
    ``sum_{i<2} sum_{j<3} F_ji R_ai``.
    """
    if flipped:
        pairs = [
            (ref_prop.index_left, other_prop.index_right),
            (ref_prop.index_right, other_prop.index_left),
        ]
    else:
        pairs = [
            (ref_prop.index_left, other_prop.index_left),
            (ref_prop.index_right, other_prop.index_right),
        ]
    for ref_idx, other_idx in pairs:
        if ref_idx is None and other_idx is None:
            continue
        if ref_idx == other_idx and ref_idx not in internal_indices:
            continue
        if other_idx not in internal_indices or ref_idx not in internal_indices:
            return False
        if dimensions is not None and dimensions.get(other_idx) != dimensions.get(ref_idx):
            return False
        if other_idx in perm:
            if perm[other_idx] != ref_idx:
                return False
        elif ref_idx in perm.values():
            return False
        else:
            perm[other_idx] = ref_idx
    return True


def _edge_key(p: Propagator) -> tuple:
    """A propagator as an edge, with ``C_ij(x, y) = C_ji(y, x)``."""
    left = (p.spatial_left, p.index_left or "")
    right = (p.spatial_right, p.index_right or "")
    if p.kind == "C" and right < left:
        left, right = right, left
    return (p.kind, left, right)


def _maps_edges_onto(
    ref_props: list[Propagator],
    other_props: list[Propagator],
    index_perm: dict[str, str],
    point_perm: dict[str, str],
) -> bool:
    """Whether renaming *other_props* gives *ref_props* exactly."""
    renamed = [_rename_dummies(p, index_perm, point_perm) for p in other_props]
    return Counter(map(_edge_key, renamed)) == Counter(map(_edge_key, ref_props))


def _rename_dummies(
    expr: Expr,
    index_perm: dict[str, str],
    point_perm: dict[str, str],
) -> Expr:
    """Rename dummy indices by *index_perm* and dummy points by *point_perm*.

    A merge renames dummies across a whole term, so a ``delta(y_0, z)``
    beside the propagators moves with ``y_0``.  The two renamings are kept
    apart: an index and a point may carry the same name.
    """
    def ix(name: str | None) -> str | None:
        return None if name is None else index_perm.get(name, name)

    def pt(name: str) -> str:
        return point_perm.get(name, name)

    if isinstance(expr, Symbol):
        indices = tuple(map(ix, expr.indices))
        points = tuple(map(pt, expr.spatial_args))
        if (indices, points) == (expr.indices, expr.spatial_args):
            return expr
        return Symbol(expr.name, indices, points, expr.local)
    if isinstance(expr, Propagator):
        renamed = (ix(expr.index_left), ix(expr.index_right),
                   pt(expr.spatial_left), pt(expr.spatial_right))
        if renamed == (expr.index_left, expr.index_right,
                       expr.spatial_left, expr.spatial_right):
            return expr
        return Propagator(expr.kind, *renamed)
    if isinstance(expr, KroneckerDelta):
        pair = (ix(expr.index1), ix(expr.index2))
        return expr if pair == (expr.index1, expr.index2) else KroneckerDelta(*pair)
    if isinstance(expr, TimeDelta):
        return TimeDelta(pt(expr.point), pt(expr.anchor), expr.lag)
    if isinstance(expr, DiracDelta):
        pair = (pt(expr.arg1), pt(expr.arg2))
        return expr if pair == (expr.arg1, expr.arg2) else DiracDelta(*pair)
    if isinstance(expr, Product):
        return Product(tuple(_rename_dummies(f, index_perm, point_perm) for f in expr.factors))
    if isinstance(expr, Sum):
        return Sum(tuple(_rename_dummies(t, index_perm, point_perm) for t in expr.terms))
    if isinstance(expr, SumOverIndex):
        return SumOverIndex(ix(expr.index_name), expr.dimension,
                            _rename_dummies(expr.body, index_perm, point_perm))
    if isinstance(expr, IntegralOver):
        return IntegralOver(pt(expr.variable),
                            _rename_dummies(expr.body, index_perm, point_perm))
    return expr


def _index_profile(
    props: list[Propagator],
    points: list[tuple[str, str]],
    internal_indices: Collection[str],
    dimensions: Mapping[str, int] | None,
) -> tuple[Counter, Counter]:
    """What a renaming of internal indices leaves unchanged in *props*.

    Each internal index is described by its range and the places it sits:
    the edge, and the side (left or right of an R, the point of a C, either
    side of a C at one point).  A renaming permutes the internal indices, so
    two lists it maps onto each other have the same multiset of
    descriptions and the same fixed indices in the same places.
    """
    places: dict[str, list[tuple]] = defaultdict(list)
    fixed: list[tuple] = []
    for p, (sl, sr) in zip(props, points):
        edge = canonical_edge(p.kind, sl, sr)
        if p.kind != "C":
            sides = ("left", "right")
        elif sl == sr:
            sides = ("either", "either")
        else:
            sides = (sl, sr)
        for name, side in ((p.index_left, sides[0]), (p.index_right, sides[1])):
            if name in internal_indices:
                places[name].append((edge, side))
            else:
                fixed.append((name, edge, side))
    dims = dimensions or {}
    return (
        Counter((dims.get(name), tuple(sorted(at))) for name, at in places.items()),
        Counter(fixed),
    )


def _components(
    slots: list[tuple[int, list[tuple[int, bool]]]],
    ref_props: list[Propagator],
    other_props: list[Propagator],
    internal_indices: Collection[str],
) -> list[list[int]]:
    """Split the slots into sets that share no candidate and no index.

    Slots that compete for one propagator, or whose propagators share an
    internal index on either side, constrain each other; anything else is
    matched on its own, so a search does not retry one part for every way
    of matching another.
    """
    parent = list(range(len(slots)))

    def find(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    owner: dict[tuple[str, object], int] = {}
    for k, (ri, options) in enumerate(slots):
        rp = ref_props[ri]
        labels = [("ref", n) for n in (rp.index_left, rp.index_right) if n in internal_indices]
        for oi, _ in options:
            op = other_props[oi]
            labels.append(("prop", oi))
            labels.extend(("other", n) for n in (op.index_left, op.index_right)
                          if n in internal_indices)
        for label in labels:
            if label in owner:
                parent[find(k)] = find(owner[label])
            else:
                owner[label] = k
    out: dict[int, list[int]] = defaultdict(list)
    for k in range(len(slots)):
        out[find(k)].append(k)
    return list(out.values())


def _match_propagators_after_spatial(
    ref_props: list[Propagator],
    other_props: list[Propagator],
    spatial_perm: dict[str, str],
    internal_indices: Collection[str],
    dimensions: Mapping[str, int] | None = None,
) -> dict[str, str] | None:
    """Find the component-index permutation after spatial relabeling.

    Applies *spatial_perm* to *other_props*' spatial arguments, then
    matches them to *ref_props* by ``(kind, spatial_left,
    spatial_right)``.  For C propagators that match with reversed
    spatial arguments (C symmetry), the component indices are swapped.
    ``C_ij(x, y) = C_ji(y, x)``, so a C at two equal points matches either
    way round; one with equal indices has one orientation to try.

    Two lists with different :func:`_index_profile` are refused at once.
    Otherwise each set of :func:`_components` is searched depth first:
    each reference propagator takes an unused propagator on the same edge,
    and the index renaming grows as it goes, so a choice that breaks it is
    dropped with everything after it.  The first renaming found is
    returned.

    Returns a dict ``{other_index -> ref_index}`` for internal
    indices, or ``None`` if no consistent matching exists.
    """
    remapped = [
        (
            spatial_perm.get(p.spatial_left, p.spatial_left),
            spatial_perm.get(p.spatial_right, p.spatial_right),
        )
        for p in other_props
    ]

    # Group both sides by (kind, canonical_spatial_left, canonical_spatial_right)
    # where canonical means sorted for C
    ref_groups: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for i, p in enumerate(ref_props):
        ref_groups[canonical_edge(p.kind, p.spatial_left, p.spatial_right)].append(i)
    other_groups: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for i, (p, (sl, sr)) in enumerate(zip(other_props, remapped)):
        other_groups[canonical_edge(p.kind, sl, sr)].append(i)

    if set(ref_groups) != set(other_groups):
        return None
    if any(len(ref_groups[key]) != len(other_groups[key]) for key in ref_groups):
        return None
    ref_points = [(p.spatial_left, p.spatial_right) for p in ref_props]
    if (_index_profile(ref_props, ref_points, internal_indices, dimensions)
            != _index_profile(other_props, remapped, internal_indices, dimensions)):
        return None

    def _orientations(ri: int, oi: int) -> tuple[bool, ...]:
        rp, op = ref_props[ri], other_props[oi]
        osl, osr = remapped[oi]
        if rp.kind != "C":
            return (False,) if (rp.spatial_left, rp.spatial_right) == (osl, osr) else ()
        if osl == osr:
            return (False,) if op.index_left == op.index_right else (False, True)
        return ((rp.spatial_left, rp.spatial_right) != (osl, osr),)

    # Each reference propagator with the propagators it can take on its own
    slots = [
        (ri, [
            (oi, flipped)
            for oi in other_groups[key]
            for flipped in _orientations(ri, oi)
            if _try_add_index_perm(
                {}, ref_props[ri], other_props[oi], flipped, internal_indices, dimensions,
            )
        ])
        for key in sorted(ref_groups) for ri in ref_groups[key]
    ]
    if any(not options for _, options in slots):
        return None
    if len({oi for _, options in slots for oi, _ in options}) != len(other_props):
        return None

    used: set[int] = set()

    def _search(order: list[int], k: int, perm: dict[str, str]) -> dict[str, str] | None:
        if k == len(order):
            return perm
        ri, options = slots[order[k]]
        for oi, flipped in options:
            if oi in used:
                continue
            new_perm = dict(perm)
            if not _try_add_index_perm(
                new_perm, ref_props[ri], other_props[oi], flipped,
                internal_indices, dimensions,
            ):
                continue
            used.add(oi)
            result = _search(order, k + 1, new_perm)
            used.discard(oi)
            if result is not None:
                return result
        return None

    perm: dict[str, str] = {}
    for part in _components(slots, ref_props, other_props, internal_indices):
        found = _search(part, 0, {})
        if found is None:
            return None
        perm.update(found)
    return perm

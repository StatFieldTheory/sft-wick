"""Spatial reduction and causal order of a diagram."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .diagrams import DiagramTerm

from .causal_times import _refuse_a_time_loop
from .shifted_times import normalize_lags

@dataclass(frozen=True)
class SpatialStructure:
    """Result of analyzing R-propagator connectivity and time orderings.

    R propagators of the form ``δ(n−n') Θ(t−t') R_time(t,t')`` identify
    directions along R-chains and impose causal time orderings.
    """

    #: Groups of spatial points connected by R propagators (share direction).
    direction_groups: tuple[frozenset[str], ...]

    #: spatial_point → representative direction variable name (e.g. ``'n_x'``).
    direction_map: dict[str, str]

    #: Time ordering pairs: ``(earlier_point, later_point)`` from R causality.
    #: ``R(a, b)`` with ``Θ(t_a − t_b)`` means ``t_b ≤ t_a``.
    time_orderings: tuple[tuple[str, str], ...]

    #: R propagators as ``(spatial_left, spatial_right)`` pairs.
    r_propagators: tuple[tuple[str, str], ...]

    #: C propagators: ``(spatial_left, spatial_right, index_left, index_right)``.
    c_propagators: tuple[tuple[str, str, str | None, str | None], ...]

    #: Time integration variables, topologically sorted (innermost first).
    #: For an ``equal_time`` non-local vertex, only the canonical
    #: representative leg appears here; the other (m-1) legs of that
    #: vertex are removed and their time values are read through the
    #: ``equal_time_aliases`` map below.
    time_integration_vars: tuple[str, ...]

    #: Surviving direction integration variables (one per R-component that
    #: contains only integration points; typically empty).
    direction_integration_vars: tuple[str, ...]

    #: External (non-integration) spatial points.
    external_points: tuple[str, ...]

    #: Maps non-representative internal spatial labels to their canonical
    #: time representative, propagated from
    #: ``DiagramTerm.equal_time_aliases``. The integration loops look up
    #: every leg's time via ``equal_time_aliases.get(label, label)`` so
    #: aliased legs share a single integration variable while keeping
    #: independent spatial labels. Empty tuple ⇒ no aliasing (original
    #: cross-spacetime cumulant behaviour).
    equal_time_aliases: tuple[tuple[str, str], ...] = ()

    #: ``(partner_label, leg_label)`` pairs identifying R-propagators
    #: whose factor has been absorbed into an upstream
    #: ``NonLocalVertex(already_R_contracted=True)`` callable.
    #: Propagated straight from ``DiagramTerm.r_absorbed_pairs``. The
    #: integrand R-product loop iterates over this set to **skip** the
    #: matching propagators (so the factor becomes 1 rather than
    #: ``R(t, t) = 0`` under Itô after the leg time aliases onto the
    #: partner's). The leg's time / direction collapse onto the
    #: partner's via the accompanying ``equal_time_aliases`` entries.
    r_absorbed_pairs: tuple[tuple[str, str], ...] = ()

    #: Positive lags, normalized to (delayed label, independent anchor, lag).
    time_lags: tuple[tuple[str, str, float], ...] = ()

def _topological_sort_times(
    integration_vars: tuple[str, ...],
    time_orderings: list[tuple[str, str]],
) -> list[str]:
    """Topological sort of integration time variables using causal ordering.

    Returns variables ordered so that the *innermost* integration variable
    (the one with the tightest bounds) comes first.  This is the reverse
    of the DAG order: leaves (earliest times) first.
    """
    # Build adjacency: earlier → later
    adj: dict[str, list[str]] = defaultdict(list)
    in_degree: dict[str, int] = {v: 0 for v in integration_vars}
    int_set = set(integration_vars)

    for earlier, later in time_orderings:
        if earlier in int_set and later in int_set:
            adj[later].append(earlier)
            in_degree[earlier] = in_degree.get(earlier, 0) + 1

    # Kahn's algorithm: start from nodes with in_degree 0 (latest times)
    queue = [v for v in integration_vars if in_degree[v] == 0]
    result: list[str] = []
    while queue:
        queue.sort()  # deterministic tie-breaking
        node = queue.pop(0)
        result.append(node)
        for neighbor in adj.get(node, []):
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    # result is latest-first; reverse to get innermost (earliest) first
    result.reverse()
    return result

def _alias_representatives(aliases: Any) -> dict[str, str]:
    """``{leg: the end of its chain of aliases}``.

    A leg of an equal-time vertex can be the partner of an absorbed leg, so an
    alias can name another alias.  Everything that reads an alias takes one
    step, and this map is what makes one step enough.
    """
    step = dict(aliases)

    def end(label: str) -> str:
        seen = {label}
        while step.get(label, label) not in seen:
            label = step[label]
            seen.add(label)
        return label

    return {leg: end(leg) for leg in step}


def analyze_spatial(dt: "DiagramTerm") -> SpatialStructure:
    """Analyze a DiagramTerm's propagator topology.

    Determines direction identification groups from R-propagator connectivity,
    time ordering constraints from R causality, and which integration variables
    survive after δ-function elimination.

    Raises:
        ValueError: The R propagators close a loop in time, naming its points.
    """
    integration_set = set(dt.integration_vars)
    # Equal-time non-local vertices share a single time integration
    # variable across their m legs. Build the alias map (leg → canonical
    # representative) and exclude the non-representatives from the
    # surviving time-integration set so the Jacobian is one factor of
    # ``width`` per vertex, not ``width^m``. Spatial labels remain
    # independent (each leg keeps its own direction / position).
    equal_time_aliases = _alias_representatives(
        getattr(dt, "equal_time_aliases", ()) or ()
    )
    time_integration_set = set(integration_set)
    for non_rep in equal_time_aliases:
        time_integration_set.discard(non_rep)

    lags = getattr(dt, "time_lags", ())
    if lags:
        lags = normalize_lags(lags, equal_time_aliases, time_integration_set)
        time_integration_set.difference_update(delayed for delayed, _, _ in lags)

    # Classify propagators
    r_props: list[tuple[str, str]] = []
    c_props: list[tuple[str, str, str | None, str | None]] = []
    for p in dt.propagators:
        if p.kind == "R":
            r_props.append((p.spatial_left, p.spatial_right))
        else:
            c_props.append(
                (p.spatial_left, p.spatial_right, p.index_left, p.index_right)
            )

    # --- Direction groups via union-find on R propagators ---
    all_points: set[str] = set()
    for p in dt.propagators:
        all_points.add(p.spatial_left)
        all_points.add(p.spatial_right)

    parent: dict[str, str] = {p: p for p in all_points}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # Prefer external point as root
            if rb not in integration_set and ra in integration_set:
                parent[ra] = rb
            else:
                parent[rb] = ra

    for sl, sr in r_props:
        union(sl, sr)

    # Build groups
    groups_dict: dict[str, set[str]] = defaultdict(set)
    for p in sorted(all_points):
        groups_dict[find(p)].add(p)

    direction_groups = tuple(frozenset(g) for g in groups_dict.values())

    # Direction map: each point → n_{representative}
    direction_map: dict[str, str] = {}
    direction_integration_vars: list[str] = []
    for group in direction_groups:
        # Pick representative: prefer external point, then lexicographic
        external = sorted(p for p in group if p not in integration_set)
        if external:
            rep = external[0]
        else:
            rep = sorted(group)[0]
            direction_integration_vars.append(rep)
        dir_name = f"n_{rep}"
        for p in group:
            direction_map[p] = dir_name

    # --- Time orderings from R causality ---
    # R(a, b): Θ(t_a − t_b) → t_b ≤ t_a → (earlier=b, later=a)
    time_orderings: list[tuple[str, str]] = []
    for sl, sr in r_props:
        time_orderings.append((sr, sl))  # (earlier, later)

    # --- Topological sort of integration time variables ---
    # Only the canonical equal-time representatives (and any non-equal-time
    # internals) appear in time_integration_set; the topo sort drops the
    # filtered non-representatives implicitly because they're absent from
    # the input list and from any (earlier, later) entry whose endpoint is
    # filtered (rewritten below). Time-orderings that touch a filtered
    # label are remapped to its canonical representative so causality
    # between an equal-time vertex and the rest of the diagram remains
    # captured by R-propagators on the surviving (representative) legs.
    time_orderings_collapsed: list[tuple[str, str]] = []
    for earlier, later in time_orderings:
        earlier_alias = equal_time_aliases.get(earlier, earlier)
        later_alias = equal_time_aliases.get(later, later)
        if earlier_alias == later_alias:
            # Same physical time after collapse: no ordering needed.
            continue
        time_orderings_collapsed.append((earlier_alias, later_alias))
    _refuse_a_time_loop(time_orderings_collapsed)
    sorted_time_vars = _topological_sort_times(
        tuple(sorted(time_integration_set)), time_orderings_collapsed
    )

    # --- External points ---
    external_points = tuple(sorted(p for p in all_points if p not in integration_set))

    return SpatialStructure(
        direction_groups=direction_groups,
        direction_map=direction_map,
        time_orderings=tuple(time_orderings_collapsed),
        r_propagators=tuple(r_props),
        c_propagators=tuple(c_props),
        time_integration_vars=tuple(sorted_time_vars),
        direction_integration_vars=tuple(sorted(direction_integration_vars)),
        external_points=external_points,
        equal_time_aliases=tuple(sorted(equal_time_aliases.items())),
        r_absorbed_pairs=tuple(getattr(dt, "r_absorbed_pairs", ()) or ()),
        time_lags=lags,
    )


_R_MISMATCH = {
    "scalar": (
        "{r} carries two different component indices, but the propagator "
        "cache's R is a scalar (cache.model.iso_R is True) and is multiplied "
        "in without their Kronecker delta, so the leg components would be "
        "summed instead of pinned.  Build the terms with "
        "compute_moment(..., iso_R=True) or diag_R=True; at L1, do not pass "
        "iso_R=False together with diag_R=False to System.expand."
    ),
    "matrix": (
        "{r} has no component index on one or both legs, which is how "
        "compute_moment(..., iso_R=True) writes a scalar R, but the "
        "propagator cache's R is a matrix (cache.model.iso_R is False), and "
        "an index-free R is evaluated as its trace: N times too large for R "
        "proportional to the N x N identity.  Build the terms with "
        "iso_R=False (diag_R=True keeps R diagonal), or use a cache whose R "
        "is a scalar."
    ),
    "absorbed": (
        "{r} is absorbed into an already_R_contracted vertex, so its factor "
        "is skipped, and what stands in for it is the Kronecker delta of its "
        "two component indices: the leg must carry its partner's index.  "
        "compute_moment writes that index on every absorbed leg; these terms "
        "were built another way (by hand, or by an earlier compute_moment, "
        "for instance loaded from an on-disk expansion cache), and "
        "evaluating them would sum the leg components instead of pinning "
        "them.  Rebuild them with compute_moment or System.expand."
    ),
}


def _kept_r_propagators(
    spatial: "SpatialStructure",
) -> tuple[tuple[str, str], ...]:
    """Return ``spatial.r_propagators`` minus any pair listed in
    ``spatial.r_absorbed_pairs``.

    Absorbed R-propagators contribute to direction grouping and time
    ordering (the leg label is union-find'd with its partner via the
    original R-propagator) but their R-factor has been folded into an
    upstream ``κ^(m)_R`` callable. The integrand R-product loops must
    skip them; calling this helper centralises the filter so every
    factor-multiplication site applies the same rule.
    """
    if not spatial.r_absorbed_pairs:
        return spatial.r_propagators
    absorbed = set(spatial.r_absorbed_pairs)
    return tuple(p for p in spatial.r_propagators if p not in absorbed)


def _retarded(t_left: Any, t_right: Any) -> Any:
    """Θ of an R propagator, on scalars or arrays: ``t_left > t_right``.  R is
    retarded, and strict by Itô, so equal times give 0 and so does a NaN."""
    return t_left > t_right


def _r_index_mismatch(dt: "DiagramTerm", iso_R: bool) -> str | None:
    """Why ``dt``'s R propagators cannot be evaluated against a scalar R
    (``iso_R``) or a matrix R, or ``None`` if they can.

    ``compute_moment`` writes an R propagator with two component indices
    (the default), one repeated index (``diag_R=True``) or none
    (``iso_R=True``).  The evaluators read those indices only for a matrix
    R, and they skip the factor of an R absorbed into an
    ``already_R_contracted`` vertex.  So a scalar R, ``R_ab = delta_ab R``,
    needs its delta applied to the terms; a matrix R needs the indices; and
    an absorbed R needs the delta whatever the cache holds.  Each of the
    three pairings that break this used to return a wrong number without an
    error.
    """
    absorbed = set(getattr(dt, "r_absorbed_pairs", ()) or ())
    for p in dt.propagators:
        if p.kind != "R":
            continue
        il, ir = p.index_left, p.index_right
        two = il is not None and ir is not None and il != ir
        if (p.spatial_left, p.spatial_right) in absorbed:
            kind = "absorbed" if two else None
        elif iso_R:
            kind = "scalar" if two else None
        else:
            kind = "matrix" if il is None or ir is None else None
        if kind:
            return _R_MISMATCH[kind].format(
                r=f"R({p.spatial_left}, {p.spatial_right}) with component "
                f"indices ({il}, {ir})"
            )
    return None


def _cache_r_type(cache: Any) -> bool | None:
    """``cache.model.iso_R``, or ``None`` when :func:`_r_index_mismatch` does
    not apply: a cache that declares no R type (a test double), or a single
    component, for which the delta is 1 and the trace is R's only entry."""
    model = getattr(cache, "model", None)
    iso_R = getattr(model, "iso_R", None)
    if iso_R is None or getattr(model, "n_components", None) == 1:
        return None
    return bool(iso_R)


def _conflicting_group_positions(
    spatial: "SpatialStructure",
    positions: Any,
) -> tuple[str, str] | None:
    """The first pair of points of ONE direction group that ``positions``
    places at different coordinates, or ``None`` when every group has a
    single position.

    A direction group is a set of points that R-propagators identify.  R
    carries ``δ(n − n')``, so all of them sit at the same spatial point
    and the group has one coordinate.  Candidates are compared in sorted
    order, so the pair the caller is told about does not itself depend on
    set iteration order.
    """
    if not positions:
        return None
    for group in spatial.direction_groups:
        named = [p for p in sorted(group) if p in positions]
        if len(named) < 2:
            continue
        first = np.asarray(positions[named[0]])
        for p in named[1:]:
            if not np.array_equal(np.asarray(positions[p]), first):
                return (named[0], p)
    return None


def _external_positions(spatial: "SpatialStructure", positions: Any) -> dict:
    """The entries of ``positions`` that name external points of the
    diagram.

    ``positions`` places external points.  A vertex point takes the
    coordinate of its direction group, the points that response
    propagators join, and that coordinate is the group's external
    point's.  A key that names a vertex point used to be read too: it
    replaced the group's coordinate when the external point had no entry,
    and at a different value it raised the conflicting-group error about a
    point the caller had not declared.  Since an observable may name its
    points like the vertex points (``y_0``), one positions dict serving
    several observables can hold such a key, and it is now ignored, like a
    key that names no point of the diagram.
    """
    if not positions:
        return {}
    return {p: positions[p] for p in spatial.external_points if p in positions}


def _require_one_position_per_group(
    spatial: "SpatialStructure",
    positions: Any,
    *,
    where: str,
) -> None:
    """Refuse two points of one direction group placed at two positions.

    The group has one coordinate, and the resolver would take whichever
    of the two it met first in a ``frozenset``, an order that changes
    with the labels and with ``PYTHONHASHSEED``, so the same physics
    spelled with different external names returns different numbers.

    Two *external* points share a group only when the observable carries
    a response leg (a ψ operator) or the action has a local vertex with
    two or more ψ legs (what
    :class:`~sft_wick.workflow.specs.MultiplicativeImpulse` lowers to);
    with one ψ leg per vertex no R chain can join two φ externals.
    """
    pair = _conflicting_group_positions(spatial, positions)
    if pair is None:
        return
    p, q = pair
    raise ValueError(
        f"{where}: the spatial points '{p}' and '{q}' are at different "
        f"positions ({positions[p]!r} and {positions[q]!r}), and a chain of "
        f"response propagators joins them in this diagram.  R carries "
        f"delta(n - n'), so the points of an R-connected group are one "
        f"spatial point with one coordinate; at two positions the diagram is "
        f"a delta function rather than a value, and the resolver would use "
        f"whichever of the two positions it met first in a frozenset, an "
        f"order that changes with the labels and with PYTHONHASHSEED.  Put "
        f"both points at one position, positions={{{p!r}: v, {q!r}: v}}; "
        f"distinct labels and distinct external_times are fine.  An R chain "
        f"joins two external points only when the observable carries a "
        f"response leg (a 'psi' operator) or a local vertex has two or more "
        f"psi legs (what MultiplicativeImpulse lowers to)."
    )

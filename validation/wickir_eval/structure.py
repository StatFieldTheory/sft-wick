"""Independent reconstruction of spatial direction groups and causal DAGs.

Everything here is derived purely from ``record.diagram`` (propagator list,
integration variables, equal-time aliases, and absorbed R pairs).  The
exported ``spatial_structure`` block is never used to construct groups,
orderings, or integration domains; :func:`compare_structure` only reads it
afterward as an independent cross-check.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Any

from .errors import StructureDivergence, WickIRError
from .schema import ParsedRecord, PropagatorSpec, load_record

__all__ = ["DerivedStructure", "analyze_diagram", "compare_structure"]


@dataclass(frozen=True)
class DerivedStructure:
    """Topology derived independently from ``diagram``."""

    direction_groups: tuple[frozenset[str], ...]
    point_to_group: dict[str, frozenset[str]]
    alias_rep: dict[str, str]
    time_classes: dict[str, frozenset[str]]
    r_propagators: tuple[PropagatorSpec, ...]
    kept_r_propagators: tuple[PropagatorSpec, ...]
    c_propagators: tuple[PropagatorSpec, ...]
    r_absorbed_pairs: tuple[tuple[str, str], ...]
    time_orderings: tuple[tuple[str, str], ...]
    time_integration_vars: tuple[str, ...]
    external_points: tuple[str, ...]
    has_equal_time_r: bool


def _resolve_aliases(
    aliases: tuple[tuple[str, str], ...],
) -> tuple[dict[str, str], dict[str, frozenset[str]]]:
    """Compute transitive equal-time representatives and reject alias cycles."""
    step: dict[str, str] = {}
    for leg, target in aliases:
        if leg in step and step[leg] != target:
            raise WickIRError(
                "invalid_time_ordering",
                f"equal_time_aliases maps {leg!r} to conflicting targets "
                f"{step[leg]!r} and {target!r}",
                points=[leg],
            )
        step[leg] = target

    rep: dict[str, str] = {}
    for leg in sorted(step):
        cur = leg
        path: list[str] = []
        seen: dict[str, int] = {}
        while cur in step and cur not in rep:
            if cur in seen:
                cycle = sorted(set(path[seen[cur] :]))
                raise WickIRError(
                    "invalid_time_ordering",
                    f"equal_time_aliases closes a cycle through {', '.join(cycle)}",
                    points=cycle,
                )
            seen[cur] = len(path)
            path.append(cur)
            cur = step[cur]
        root = rep.get(cur, cur)
        for member in path:
            rep[member] = root

    groups: dict[str, set[str]] = defaultdict(set)
    for leg, target in rep.items():
        groups[target].add(leg)
        groups[target].add(target)
    time_classes: dict[str, frozenset[str]] = {}
    for members in groups.values():
        frozen = frozenset(members)
        for p in frozen:
            time_classes[p] = frozen
    return rep, time_classes


def _check_dag(edges: set[tuple[str, str]]) -> None:
    """Verify directed causal edges ``(earlier, later)`` are acyclic."""
    if not edges:
        return
    nodes: set[str] = set()
    adj: dict[str, set[str]] = defaultdict(set)
    indeg: dict[str, int] = defaultdict(int)
    for earlier, later in edges:
        nodes.add(earlier)
        nodes.add(later)
        if later not in adj[earlier]:
            adj[earlier].add(later)
            indeg[later] += 1
            indeg.setdefault(earlier, 0)

    queue = deque(sorted(n for n in nodes if indeg[n] == 0))
    visited = 0
    while queue:
        u = queue.popleft()
        visited += 1
        for v in sorted(adj[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)

    if visited == len(nodes):
        return

    # Nodes on a path from one cycle to another survive the topological pass.
    # Only report a label if a nonempty directed path returns to it.
    def on_cycle(start: str) -> bool:
        pending = list(adj[start])
        seen = set()
        while pending:
            node = pending.pop()
            if node == start:
                return True
            if node not in seen:
                seen.add(node)
                pending.extend(adj[node] - seen)
        return False

    cycle_points = sorted(n for n in nodes if indeg[n] > 0 and on_cycle(n))
    raise WickIRError(
        "invalid_time_ordering",
        f"R propagators close a causal time loop through {', '.join(cycle_points)}",
        points=cycle_points,
    )


def analyze_diagram(parsed: ParsedRecord) -> DerivedStructure:
    """Derive direction groups, equal-time classes, and causal DAG from ``diagram``."""
    return _derive_structure(load_record(parsed))


def _derive_structure(parsed: ParsedRecord) -> DerivedStructure:
    diag = parsed.diagram
    integration_set = frozenset(diag.integration_vars)
    alias_rep, time_classes = _resolve_aliases(diag.equal_time_aliases)

    r_props: list[PropagatorSpec] = []
    c_props: list[PropagatorSpec] = []
    all_points: set[str] = set()
    for p in diag.propagators:
        all_points.add(p.spatial_left)
        all_points.add(p.spatial_right)
        if p.kind == "R":
            r_props.append(p)
        else:
            c_props.append(p)

    known_times = all_points | integration_set
    for leg, target in diag.equal_time_aliases:
        if leg not in integration_set or target not in known_times:
            raise WickIRError(
                "invalid_time_ordering",
                f"time alias {leg!r} → {target!r} needs an internal leg and a known target",
                points=[leg, target],
            )

    # Undirected union-find on all R edges (including absorbed R edges).
    parent: dict[str, str] = {p: p for p in all_points}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for p in r_props:
        union(p.spatial_left, p.spatial_right)

    buckets: dict[str, set[str]] = defaultdict(set)
    for p in sorted(all_points):
        buckets[find(p)].add(p)
    direction_groups = tuple(
        sorted((frozenset(g) for g in buckets.values()), key=lambda g: sorted(g))
    )
    point_to_group = {p: g for g in direction_groups for p in g}

    # Verify absorbed R pairs: each must correspond to an R propagator and share
    # an equal-time equivalence class via equal_time_aliases.
    r_edge_pairs = {(p.spatial_left, p.spatial_right) for p in r_props}
    absorbed_set = set(diag.r_absorbed_pairs)
    for left, right in diag.r_absorbed_pairs:
        if (left, right) not in r_edge_pairs:
            raise WickIRError(
                "invalid_absorbed_r_alias",
                f"absorbed R pair ({left!r}, {right!r}) does not match any R propagator",
                points=[left, right],
            )
        if alias_rep.get(left, left) != alias_rep.get(right, right):
            raise WickIRError(
                "invalid_absorbed_r_alias",
                f"absorbed R pair ({left!r}, {right!r}) lacks a matching equal-time alias",
                points=[left, right],
            )

    kept_r = tuple(
        p for p in r_props if (p.spatial_left, p.spatial_right) not in absorbed_set
    )

    # Strict causal ordering from unabsorbed R edges: R(left, right) => t_right < t_left.
    ordering_edges: set[tuple[str, str]] = set()
    has_equal_time_r = False
    for p in kept_r:
        earlier = alias_rep.get(p.spatial_right, p.spatial_right)
        later = alias_rep.get(p.spatial_left, p.spatial_left)
        if earlier == later:
            # Strict Ito Theta(0) = 0: unabsorbed R on a single time class vanishes.
            has_equal_time_r = True
            continue
        ordering_edges.add((earlier, later))

    _check_dag(ordering_edges)

    surviving_time_vars = tuple(
        sorted(v for v in integration_set if v not in alias_rep)
    )
    external_points = tuple(sorted(p for p in all_points if p not in integration_set))

    # Populate singleton time classes for any remaining known point.
    full_time_classes = dict(time_classes)
    for p in all_points | integration_set:
        full_time_classes.setdefault(p, frozenset((p,)))

    return DerivedStructure(
        direction_groups=direction_groups,
        point_to_group=point_to_group,
        alias_rep=alias_rep,
        time_classes=full_time_classes,
        r_propagators=tuple(r_props),
        kept_r_propagators=kept_r,
        c_propagators=tuple(c_props),
        r_absorbed_pairs=diag.r_absorbed_pairs,
        time_orderings=tuple(sorted(ordering_edges)),
        time_integration_vars=surviving_time_vars,
        external_points=external_points,
        has_equal_time_r=has_equal_time_r,
    )


def _labels(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValueError("expected an array of labels")
    return tuple(value)


def _rows(value: Any, width: int) -> list[tuple]:
    if not isinstance(value, list):
        raise ValueError("expected an array of rows")
    rows = []
    for row in value:
        if not isinstance(row, list) or len(row) != width:
            raise ValueError(f"expected a row with {width} entries")
        if any(not isinstance(x, str) and not (i >= 2 and x is None)
               for i, x in enumerate(row)):
            raise ValueError("invalid endpoint or index")
        rows.append(tuple(row))
    return rows


def _partition(groups) -> Counter:
    result = Counter()
    for group in groups:
        if not group or len(group) != len(set(group)):
            raise ValueError("expected a nonempty group of distinct labels")
        result[frozenset(group)] += 1
    return result


def _wire_partition(rows: Any) -> Counter:
    if not isinstance(rows, list):
        raise ValueError("expected an array of direction groups")
    return _partition(_labels(row) for row in rows)


def _map_partition(direction_map: Any) -> Counter:
    if not isinstance(direction_map, dict):
        raise ValueError("expected a direction map")
    buckets = defaultdict(list)
    for point, direction in direction_map.items():
        if not isinstance(direction, str):
            raise ValueError("expected a direction label")
        buckets[direction].append(point)
    return _partition(buckets.values())


def _covariance_edge(left, right, il, ir):
    # Transpose the two indices together with their space/time endpoints.
    return frozenset(((left, il), (right, ir)))


def compare_structure(
    derived: DerivedStructure,
    exported: dict[str, Any] | None,
    *,
    diagram_id: str | None = None,
) -> list[StructureDivergence]:
    """Compare the complete v1 summary independent of representative names.

    Edge lists carry propagator multiplicities. The strict causal graph is a
    relation on time classes and its integration order may permute unrelated
    variables. Extra diagnostic keys are forward compatible.
    """
    if exported is None:
        return [StructureDivergence("spatial_structure", "valid_structure", None, diagram_id)]
    issues = []

    def compare(field, expected, decode):
        if field in exported:
            try:
                actual = decode(exported[field])
            except (TypeError, ValueError, KeyError):
                actual = exported[field]
            else:
                if actual == expected:
                    return
        else:
            actual = "<missing>"
        issues.append(StructureDivergence(field, expected, actual, diagram_id))

    groups = _partition(derived.direction_groups)
    external = set(derived.external_points)
    compare("direction_groups", groups, _wire_partition)
    compare("direction_map", groups, _map_partition)
    compare("direction_integration_vars", Counter(g for g in groups if g.isdisjoint(external)),
            lambda v: Counter(derived.point_to_group[p] for p in _labels(v)))
    compare("external_points", Counter(derived.external_points), lambda v: Counter(_labels(v)))
    compare("r_propagators", Counter((p.spatial_left, p.spatial_right) for p in derived.r_propagators),
            lambda v: Counter(_rows(v, 2)))
    compare("c_propagators",
            Counter(_covariance_edge(p.spatial_left, p.spatial_right, p.index_left, p.index_right)
                    for p in derived.c_propagators),
            lambda v: Counter(_covariance_edge(*row) for row in _rows(v, 4)))
    compare("r_absorbed_pairs", Counter(derived.r_absorbed_pairs), lambda v: Counter(_rows(v, 2)))

    def alias_classes(rows):
        pairs = _rows(rows, 2)
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate alias")
        _, classes = _resolve_aliases(pairs)
        return set(classes.values())

    compare("equal_time_aliases", {g for g in derived.time_classes.values() if len(g) > 1},
            alias_classes)
    # From this point all labels have a class in the derived topology. A
    # failed alias comparison is already reported, independently of the DAG.
    time_class = derived.time_classes.__getitem__
    edges = {(time_class(a), time_class(b)) for a, b in derived.time_orderings}
    compare("time_orderings", edges,
            lambda v: {(time_class(a), time_class(b)) for a, b in _rows(v, 2)})

    def ordered_classes(value):
        classes = [time_class(p) for p in _labels(value)]
        order = {c: i for i, c in enumerate(classes)}
        if any(order[a] >= order[b] for a, b in edges if a in order and b in order):
            raise ValueError("integration sequence violates causal order")
        return Counter(classes)

    compare("time_integration_vars", Counter(map(time_class, derived.time_integration_vars)),
            ordered_classes)
    return issues

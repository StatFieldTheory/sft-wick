"""Orderly augmentation of typed Wick multigraphs with local leg symmetry."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from itertools import chain
from math import factorial, prod

from . import wick
from ._canonical import Keyer, SequenceLayout
from ._canonical_search import PointGraph, Search
from .expressions import Propagator
from .fields import FieldOperator
from ._connected import ConnectedIncidence

WeightedTopology = tuple[list[Propagator], wick.Pairing, int, int]


def _exact_quotient(total, subgroup):
    quotient, remainder = divmod(total, subgroup)
    if remainder:
        raise ArithmeticError("a stabiliser order does not divide its group order")
    return quotient


def _routing_count(slot_choices, r_edges, c_edges):
    """Local slot group divided by parallel edges and C-loop flips."""
    counts = chain(Counter(r_edges).values(), Counter(c_edges).values())
    parallel = prod(map(factorial, counts))
    return _exact_quotient(slot_choices, parallel << sum(a == b for a, b in c_edges))


class _PointImages:
    """Possible point images under typed relabellings, moving whole instances."""

    def __init__(self, layout, node):
        cells = {}
        ports, instance_colours = [], []
        attached = set()
        for colour, legs in zip(layout.colours[len(layout.labels):], layout.instance_legs):
            if not legs:
                continue
            block = tuple(node[layout.labels[j]] for j in legs)
            cells.setdefault(colour, []).append(block)
            ports.append(block)
            instance_colours.append(colour)
            attached.update(block)
        labels = sorted(node, key=node.__getitem__)
        point_colours = dict(zip(layout.labels, layout.colours))
        colours = [point_colours[label] for label in labels]
        for i, colour in enumerate(colours):
            if i not in attached:
                cells.setdefault(colour, []).append((i,))
        # Permuting fieldless vertices acts trivially on every edge. Omit
        # them from both the numerator group and its graph stabilisers.
        self.graph = PointGraph(labels, colours + instance_colours, ports, layout.n_r, layout.n_c)
        self.order = prod(factorial(len(cell)) for cell in cells.values())
        self.cells = tuple(cells.values())
        self.options = {}
        self.port = {}
        for blocks in self.cells:
            # All sources in a cell share their target lists. The leg order
            # stays attached to the instance even when label orders differ.
            targets = [sorted((b[j], b) for b in blocks) for j in range(len(blocks[0]))]
            for block in blocks:
                for v, choices in zip(block, targets):
                    self.options[v] = block, choices
                self.port.update((v, ~j) for j, v in enumerate(block))

    def twins(self, response, covariance):
        """Identify blocks whose transposition fixes this entire edge multiset."""
        incident = {block: [] for cell in self.cells for block in cell}
        for kind, edges in enumerate((response, covariance)):
            for u, v in edges:
                left, right = self.options[u][0], self.options[v][0]
                # Express the block's own endpoints by port (negative index),
                # preserving the exact point identities outside the block.
                for block in (left,) if left == right else (left, right):
                    a = self.port[u] if block == left else u
                    b = self.port[v] if block == right else v
                    if kind and a > b:
                        a, b = b, a
                    incident[block].append((kind, a, b))
        twins = {}
        for cell in self.cells:
            first = {}
            for block in cell:
                image = first.setdefault(tuple(sorted(incident[block])), block)
                twins.update(zip(block, image))
        return twins

    def fixes_completions(self, response, capacity):
        """Do all relabellings fix R and every remaining covariance endpoint?"""
        moving = [cell for cell in self.cells if len(cell) > 1]
        if any(capacity[v] for cell in moving for block in cell for v in block):
            return False
        twins = self.twins(response, ())
        return all(twins[b[0]] == twins[cell[0][0]] for cell in moving for b in cell)

    def first(self, response, covariance=()):
        """Is this the least sorted edge prefix? A smaller image also spoils every extension."""
        twins = self.twins(response, covariance)
        n = len(self.options)
        mapped = [-1] * n
        used = [False] * n

        def bind(v):
            if mapped[v] >= 0:
                return ()
            source, choices = self.options[v]
            for target, block in choices:
                if not used[target]:
                    pairs = tuple(zip(source, block))
                    for a, b in pairs:
                        mapped[a] = b
                        used[b] = True
                    return pairs
            raise AssertionError("partial vertex bijection has no extension")

        # A bijection sends distinct parallel-edge bundles to distinct
        # bundles. For the same endpoints the longer run is lexically first.
        rows = [tuple((a, b, -count) for (a, b), count in Counter(edges).items())
                for edges in (response, covariance)]
        masks = [(1 << len(part)) - 1 for part in rows]
        smaller = False

        def choices(depth):
            nonlocal smaller
            kind = int(depth >= len(rows[0]))
            index = depth - len(rows[0]) if kind else depth
            first, second, weight = rows[kind][index]
            candidates = masks[kind]
            explored = set()
            while candidates:
                bit = candidates & -candidates
                candidates ^= bit
                u, v, count = rows[kind][bit.bit_length() - 1]
                orientations = ((u, v), (v, u)) if kind and u != v else ((u, v),)
                for left, right in orientations:
                    # Exchanging unused twins preserves the current partial
                    # bijection and all remaining bundles. Try one such image.
                    pair = (left if mapped[left] >= 0 else ~twins[left],
                            right if mapped[right] >= 0 else ~twins[right], count)
                    if pair in explored:
                        continue
                    explored.add(pair)
                    one = bind(left)
                    x = mapped[left]
                    two = bind(right) if x == first else ()
                    image = (x, mapped[right], count)
                    if image < (first, second, weight):
                        smaller = True
                        yield
                    elif image == (first, second, weight):
                        masks[kind] ^= bit
                        yield
                        masks[kind] ^= bit
                    for a, b in chain(two, one):
                        mapped[a] = -1
                        used[b] = False

        # A strict improvement witnesses non-canonicity immediately. Equal
        # partial images extend the bijection without consuming Python frames.
        depth = len(rows[0]) + len(rows[1])
        stack = [choices(0)] if depth else []
        while stack:
            if next(stack[-1], False) is False:
                stack.pop()
            elif smaller:
                return False
            elif len(stack) < depth:
                stack.append(choices(len(stack)))
        return True


def _r_stabilizer(graph, r_edges):
    """Project automorphisms of the active response graph onto its points."""
    adj = [dict(row) for row in graph.base]
    for j, i in r_edges:
        adj[i][j] = adj[i].get(j, 0) + 1
        adj[j][i] = adj[j].get(i, 0) + (1 << graph.bits)
    search = Search(adj, 5 * graph.bits)
    search.descend(list(graph.col0), graph.k0, [])
    order = search.group_order()
    # Store at most 6! maps. Larger stabilisers use the same typed
    # prefix comparison for C, then the exact point order at the leaf.
    if order > 720:
        return None
    identity = tuple(range(len(adj)))
    group, queue = {identity}, [identity]
    for perm in queue:
        for g in search.gens:
            child = tuple(g[i] for i in perm)
            if child not in group:
                group.add(child)
                queue.append(child)
    if len(group) != order:
        raise ArithmeticError("point stabiliser generators do not reproduce the group order")
    return [g[:len(graph.node)] for g in queue]


def _canonical_c(prefix, group):
    """Reject a prefix with a smaller stabiliser image; count elements fixing it."""
    fixed = 1  # The identity always fixes the prefix.
    for g in group:
        image = sorted((g[a], g[b]) if g[a] <= g[b] else (g[b], g[a]) for a, b in prefix)
        if image < prefix:
            return 0
        fixed += image == prefix
    return fixed


def weighted_topologies(operators: Sequence[FieldOperator], layout: SequenceLayout,
                        keyer: Keyer, incidence: ConnectedIncidence | None,
                        *, prefix_filter=None) -> Iterator[WeightedTopology]:
    """Yield first Wick representatives with their routing and labelled multiplicities.

    In Wick order an R is (psi, phi), a C has its smaller endpoint first,
    and both edge lists are sorted. Deleting the last edge of the least
    image gives the least image of the parent: any smaller image of that
    prefix sorts before the proposed child, even after adding its last edge.
    Thus keeping just canonical extensions gives one path per typed class.
    A connected prefix filter can exclude closed components before the leaf.
    Without one, connectivity is checked on the completed representative.
    """
    if not operators or layout.n_c < 0:
        return
    if incidence is not None and not incidence.disjoint_labels:
        raise ValueError("weighted topologies require disjoint occurrence labels")
    phi, psi = wick._operators_at(operators)
    labels = sorted(phi.keys() | psi.keys(), key=wick._label_key)
    node = {label: i for i, label in enumerate(labels)}
    capacity = [len(phi.get(p, ())) for p in labels]
    sources = [i for i, p in enumerate(labels) for _ in psi.get(p, ())]
    slots = prod(factorial(len(s)) for s in (*phi.values(), *psi.values()))
    images = _PointImages(layout, node)
    order = images.order
    graph = images.graph
    r_edges: list[tuple[int, int]] = []
    c_edges: list[tuple[int, int]] = []

    def response(depth):
        b = sources[depth]
        lower = r_edges[-1][1] if depth and b == sources[depth - 1] else 0
        for a in range(lower, len(labels)):
            if a != b and capacity[a]:
                r_edges.append((b, a))
                # Reversing every edge preserves directed cycles.
                if not wick.r_vanishes(r_edges) and (order == 1 or images.first(r_edges)):
                    capacity[a] -= 1
                    yield
                    capacity[a] += 1
                r_edges.pop()

    connected = None
    if incidence is not None and type(incidence) is ConnectedIncidence and prefix_filter is not None:
        connected = prefix_filter(incidence, operators, labels)
        response = connected.filter(response, r_edges)
    for _ in wick._walk(len(sources), response):
        invariant = order == 1 or images.fixes_completions(r_edges, capacity)
        perms = [()] if invariant else _r_stabilizer(graph, r_edges)
        r_named = [(labels[a], labels[b]) for b, a in r_edges]
        nonidentity = perms[1:] if perms is not None else None
        stabilisers = [len(perms) if perms is not None else 0]

        def covariance(depth):
            a = next(i for i, n in enumerate(capacity) if n)
            capacity[a] -= 1
            lower = c_edges[-1][1] if depth and c_edges[-1][0] == a else a
            for b in range(lower, len(labels)):
                if capacity[b]:
                    c_edges.append((a, b))
                    fixed = (_canonical_c(c_edges, nonidentity) if nonidentity is not None
                             else images.first(r_edges, c_edges))
                    if fixed:
                        capacity[b] -= 1
                        stabilisers.append(fixed)
                        yield
                        stabilisers.pop()
                        capacity[b] += 1
                    c_edges.pop()
            capacity[a] += 1

        if connected is not None:
            covariance = connected.filter(covariance, c_edges)
        for _ in wick._walk(layout.n_c, covariance):
            c_named = [(labels[a], labels[b]) for a, b in c_edges]
            props, pairing = wick._representative(operators, phi, psi, r_named, c_named)
            if connected is None and incidence is not None and not incidence.accepts(pairing):
                continue
            aut = stabilisers[-1] if perms is not None else graph.search(props).group_order()
            copies = 1 if invariant else _exact_quotient(order, aut)
            yield props, pairing, _routing_count(slots, r_edges, c_edges), copies

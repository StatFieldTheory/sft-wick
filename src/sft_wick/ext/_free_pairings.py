"""Lazy free-field pairings in the operator order used by wick_contract."""

from collections import Counter
from graphlib import CycleError, TopologicalSorter
from itertools import combinations

from .. import wick


def _priority(need, give):
    return (0, need) if give >= need else (1, -give)


def _cover_graph(order, edges):
    """Remove redundant edges so that reductions depend only on precedence."""
    parents = {label: set() for label in order}
    children = {label: set() for label in order}
    for source, target in edges:
        parents[target].add(source)
        children[source].add(target)
    try:
        topo = tuple(TopologicalSorter(parents).static_order())
    except CycleError:
        return None
    if any(len(targets) > 1 for targets in children.values()):
        index = {label: i for i, label in enumerate(topo)}
        users = {label: len(parents[label]) for label in topo}
        descendants = {}
        for source in reversed(topo):
            reached = 0
            for target in sorted(children[source], key=index.__getitem__):
                bit = 1 << index[target]
                if reached & bit:
                    children[source].remove(target)
                    parents[target].remove(source)
                else:
                    reached |= bit | descendants[target]
                users[target] -= 1
                if not users[target]:
                    del descendants[target]
            if users[source]:
                descendants[source] = reached
    return children, parents


def _contract_series(demand, capacity, children, parents):
    """Compose inverted consecutive jobs when no other edge can separate them."""
    pending = list(children)
    while pending:
        u = pending.pop()
        if u not in children or len(children[u]) != 1:
            continue
        v, = children[u]
        if len(parents[v]) != 1:
            continue
        if _priority(demand[u], capacity[u]) < _priority(demand[v], capacity[v]):
            continue
        # In any schedule u M v, M is independent of both endpoints. As a
        # scalar job M precedes u or follows v in priority order, so move M
        # to that side without raising the required stock. The consecutive
        # pair needs enough to run u and then v, and releases their net gain.
        gain_u = capacity[u] - demand[u]
        need = max(demand[u], demand[v] - gain_u)
        capacity[u] = need + gain_u + capacity[v] - demand[v]
        demand[u] = need
        demand.pop(v, None)
        capacity.pop(v, None)
        children[u] = children.pop(v)
        del parents[v]
        for target in children[u]:
            parents[target].remove(v)
            parents[target].add(u)
        pending.append(u)
        pending.extend(parents[u])


def _chain_peers(order, demand, capacity, mandatory, children, parents):
    """Impose resource priority on unrelated jobs with the same external edges."""
    groups = {}
    for label in order:
        key = (frozenset(parents[label]), frozenset(children[label]))
        if mandatory is not None:
            key += (demand[label], capacity[label], mandatory[label])
        groups.setdefault(key, []).append(label)
    if len(groups) == len(order):
        return False
    # In a scalar schedule x M y, an intervening block between inverted
    # peers belongs before x or after y. Move M there, then exchange the
    # adjacent peers. With two budgets only identical jobs may exchange.
    # Outside edges enter the first peer and leave the last. Retaining all
    # the old transitive edges would conceal newly private series.
    first, last = {}, {}
    edges = set()
    for group in groups.values():
        for k in group:
            first[k], last[k] = group[0], group[-1]
        edges.update(zip(group, group[1:]))
    edges.update((last[u], first[v]) for u in order for v in children[u])
    for k in order:
        children[k].clear()
        parents[k].clear()
    for u, v in edges:
        children[u].add(v)
        parents[v].add(u)
    return True


def _closure(labels, neighbors):
    reached = set(labels)
    pending = list(reached)
    while pending:
        for other in neighbors[pending.pop()]:
            if other not in reached:
                reached.add(other)
                pending.append(other)
    return reached


def _cut_loss(optional, delta, parents):
    """Minimum missed gain plus paid loss over closed subsets of optional jobs."""
    import networkx as nx

    network = nx.DiGraph()
    source, sink = 0, 1
    node = {k: i for i, k in enumerate(optional, start=2)}
    network.add_nodes_from((source, sink))
    for k in optional:
        if delta[k] > 0:
            network.add_edge(source, node[k], capacity=delta[k])
        elif delta[k] < 0:
            network.add_edge(node[k], sink, capacity=-delta[k])
        for pred in parents[k]:
            if pred in optional:
                # An uncapacitated arc forces every accepted job to take its predecessor.
                network.add_edge(node[k], node[pred])
    return nx.minimum_cut_value(network, source, sink)


class _Stock:
    """One prefix budget over the jobs already reached by the relaxation."""

    def __init__(self, order, demand, release, initial):
        self.demand = demand
        self.delta = {k: release[k] - demand[k] for k in order}
        self.initial = self.total = self.optimistic = initial
        self.gains = set()

    def reach(self, label):
        change = self.delta[label]
        self.total += change
        if change > 0:
            self.optimistic += change
            self.gains.add(label)

    def can_fund(self, label, before, parents):
        # 'before' is compulsory. All currently reached jobs form an ideal
        # that excludes the label and its descendants. Its optional gains
        # can contribute only together with their own predecessors.
        need = self.demand[label]
        fixed = self.initial + sum(self.delta[k] for k in before)
        if fixed >= need:
            return True
        eligible = self.gains - before
        upper = fixed + sum(self.delta[k] for k in eligible)
        if upper < need:
            return False
        optional = _closure(eligible, parents) - before
        if fixed + sum(self.delta[k] for k in optional) >= need:
            return True
        return upper - _cut_loss(optional, self.delta, parents) >= need


def _reachable(order, children, parents, budgets):
    """Can every job be funded by ideals of previously reached jobs?"""
    pending = {k: len(parents[k]) for k in order}
    ready = {k for k in order if not pending[k]}
    waiting = set()
    visited = 0
    while ready:
        label = ready.pop()
        # The full reached set is an inexpensive candidate ideal. Otherwise
        # maximize each insufficient coordinate on closed subsets of that set.
        tight = [b for b in budgets if b.total < b.demand[label]]
        if any(b.optimistic < b.demand[label] for b in tight):
            waiting.add(label)
            continue
        if tight:
            before = _closure(parents[label], parents)
            if not all(b.can_fund(label, before, parents) for b in tight):
                waiting.add(label)
                continue
        visited += 1
        # New nonpositive jobs can unlock successors but cannot improve any
        # existing optional ideal. Only newly reached gains merit a retry.
        if waiting and any(b.delta[label] > 0 for b in budgets):
            ready.update(waiting)
            waiting.clear()
        for b in budgets:
            b.reach(label)
        for child in children[label]:
            pending[child] -= 1
            if not pending[child]:
                ready.add(child)
    return visited == len(order)


def _can_supply(demand, capacity, edges=(), *, mandatory=None):
    """Can earlier labels supply each residual demand while respecting fixed R edges?

    Given a topological order, a label consumes its demand before releasing
    its capacity. Available slots are interchangeable at that point. Without
    precedence constraints the optimal order places gains by increasing
    demand, then losses by decreasing capacity: exchanging an inverted pair
    never increases the initial supply needed for both.

    With mandatory slots, the same order must also fit each label's
    required outgoing slots into strictly later demands. Equivalently,
    prefixes must have sufficient capacity and suffixes sufficient demand.
    These bounds suffice because every earlier slot can serve every later
    label: the possible stock after a label is an interval, obtained by
    consuming its demand and adding any supply in [mandatory, capacity].
    """
    def priority(label):
        return _priority(demand[label], capacity[label])

    order = sorted(dict.fromkeys((*demand, *capacity)), key=priority)
    available = 0
    for label in order:
        if demand[label] > available:
            return False
        available += capacity[label] - demand[label]
    if mandatory is not None and not any(mandatory.values()):
        mandatory = None
    if mandatory is not None and not _can_supply(mandatory, demand):
        return False
    rank = {label: i for i, label in enumerate(order)}
    edges = set(edges)
    if all(rank[source] < rank[target] for source, target in edges):
        if mandatory is None:
            return True
        later_demand = 0
        for label in reversed(order):
            if mandatory[label] > later_demand:
                break
            later_demand += demand[label] - mandatory[label]
        else:
            return True

    graph = _cover_graph(order, edges)
    if graph is None:
        return False
    return _schedule(demand, capacity, mandatory, *graph)


def _schedule(demand, capacity, mandatory, following, incoming):
    """Reduce both ends and private series to a common fixed point."""
    if mandatory is None:
        demand, capacity = demand.copy(), capacity.copy()
    available = 0
    # Remaining demand minus all still-mandatory supplies in the suffix.
    spare = sum(demand.values()) - (sum(mandatory.values()) if mandatory is not None else 0)
    back_slack = sum(capacity.values()) - sum(demand.values())
    later_demand = 0

    while following:
        initial_size = len(following)
        # Removing an endpoint may expose a private series. Contracting a
        # series can in turn expose a dominant endpoint or change its cost.
        for label in tuple(following):
            need, give = demand[label], capacity[label]
            required = 0 if mandatory is None else mandatory[label]
            if (not incoming[label] and give >= need and available >= need
                    and (mandatory is None or (required >= need and spare >= need))):
                available += give - need
                spare += required - need
                for child in following[label]:
                    incoming[child].remove(label)
            elif (not following[label] and need >= give and need >= required
                    and back_slack >= give and later_demand >= required):
                back_slack += need - give
                later_demand += need - required
                for parent in incoming[label]:
                    following[parent].remove(label)
            else:
                continue
            del following[label], incoming[label]
        if mandatory is None:
            _contract_series(demand, capacity, following, incoming)
        if len(following) != initial_size:
            continue
        order = sorted(following, key=lambda k: _priority(demand[k], capacity[k]))
        if not _chain_peers(order, demand, capacity, mandatory, following, incoming):
            break
    else:
        return True

    # In a feasible extension, every job's prefix is an ideal inside the
    # closure seeded by the empty prefix. The complementary suffix obeys
    # the reverse budget. Each successful relaxation is only necessary.
    forward = [_Stock(order, demand, capacity, available)]
    backward = [_Stock(order, capacity, demand, back_slack)]
    if mandatory is not None:
        forward.append(_Stock(order, demand, mandatory, spare))
        backward.append(_Stock(order, mandatory, demand, later_demand))
    if not _reachable(order, following, incoming, forward):
        return False
    if not _reachable(order, incoming, following, backward):
        return False
    return _search(order, demand, capacity, mandatory, following, incoming, available, spare)


def _search(order, demand, capacity, mandatory, following, incoming, available, spare):
    """Search remaining topological orders subject to both prefix budgets."""
    pending = {k: len(incoming[k]) for k in order}
    bit = {label: 1 << i for i, label in enumerate(order)}
    mask = 0
    failed = set()

    def place(_level):
        nonlocal available, spare, mask
        for label in order:
            flag = bit[label]
            need = demand[label]
            if (mask & flag) or pending[label] or need > available or need > spare:
                continue
            nxt = mask | flag
            if nxt in failed:
                continue
            gain = capacity[label] - need
            suffix_gain = (mandatory[label] if mandatory is not None else 0) - need
            mask = nxt
            available += gain
            spare += suffix_gain
            for target in following[label]:
                pending[target] -= 1
            yield
            for target in following[label]:
                pending[target] += 1
            available -= gain
            spare -= suffix_gain
            mask ^= flag
            failed.add(nxt)
            if gain >= 0 and (mandatory is None or suffix_gain >= 0):
                # Moving a ready, affordable gain first leaves at least as
                # many slots for every other job and releases its successors.
                return

    return next(wick._walk(len(order), place), False) is None


def _partner_sets(phi, psi, labels):
    """Feasible subsets of phi operator indices, in lexicographic order."""
    demand = Counter(labels[i] for i in psi)
    supply = Counter(labels[i] for i in phi)
    if demand.keys().isdisjoint(supply):
        yield from combinations(phi, len(psi))
        return
    if not _can_supply(demand, supply):
        return
    if len(psi) == len(phi):
        yield tuple(phi)
        return
    chosen = []
    mandatory = Counter()

    def choose(level):
        start = chosen[-1] + 1 if chosen else 0
        stop = len(phi) - (len(psi) - level) + 1
        for pos in range(start, stop):
            label = labels[phi[pos]]
            mandatory[label] += 1
            if _can_supply(demand, supply, mandatory=mandatory):
                chosen.append(pos)
                yield
                chosen.pop()
            mandatory[label] -= 1
            supply[label] -= 1
        for pos in range(start, stop):
            supply[labels[phi[pos]]] += 1

    for _ in wick._walk(len(psi), choose):
        yield tuple(phi[pos] for pos in chosen)


def _covariances(indices):
    """Pair the first remaining operator with each successor, in place."""
    n = len(indices)
    head = n
    # Circular list with a sentinel. Each DFS frame removes two slots and
    # restores them on return. The search stack and the live list are linear.
    successor = list(range(1, n + 1)) + [0]
    pairs = []

    def choose(_level):
        first = successor[head]
        previous = head
        partner = successor[first]
        while partner != head:
            successor[previous] = successor[partner]
            pairs.append((indices[first], indices[partner]))
            yield
            pairs.pop()
            successor[previous] = partner
            previous, partner = partner, successor[partner]
        successor[head] = first

    for _ in wick._walk(n // 2, choose):
        yield tuple(pairs)


def free_pairings(operators):
    """Generate the eager R-partner-set, R-assignment, C-pairing order."""
    phi = [i for i, op in enumerate(operators) if op.is_physical]
    psi = [i for i, op in enumerate(operators) if op.is_response]
    if not operators or len(phi) < len(psi) or (len(phi) - len(psi)) % 2:
        return
    labels = tuple(op.spatial_arg for op in operators)
    response_pairs = []
    response_edges = []
    used = set()
    demand = Counter(labels[j] for j in psi)

    def assign(level):
        j = psi[level]
        demand[labels[j]] -= 1
        feasible = {}
        for i in partners:
            if i in used:
                continue
            source = labels[i]
            response_edges.append((source, labels[j]))
            supply[source] -= 1
            # Slots at the same label give the same residual DAG. Decide
            # once per label, then lift every feasible operator in order.
            if source not in feasible:
                feasible[source] = disjoint or (
                    not wick.r_vanishes(response_edges)
                    and _can_supply(demand, supply, response_edges)
                )
            if feasible[source]:
                used.add(i)
                response_pairs.append((i, j))
                yield
                response_pairs.pop()
                used.remove(i)
            supply[source] += 1
            response_edges.pop()
        demand[labels[j]] += 1

    for partners in _partner_sets(phi, psi, labels):
        supply = Counter(labels[i] for i in partners)
        disjoint = demand.keys().isdisjoint(supply)
        chosen = frozenset(partners)
        remaining = [i for i in phi if i not in chosen]
        for _ in wick._walk(len(psi), assign):
            for c_pairs in _covariances(remaining):
                yield (*response_pairs, *c_pairs)

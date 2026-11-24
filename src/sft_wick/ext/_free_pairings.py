"""Lazy free-field pairings in the operator order used by wick_contract."""

from collections import Counter
from graphlib import CycleError, TopologicalSorter
from heapq import heapify, heappop, heappush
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
    demand, capacity = demand.copy(), capacity.copy()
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
    return demand, capacity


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


def _can_fund(order, demand, release, children, parents, stock):
    """Can some predecessor-closed set fund each job, ignoring its own execution order?"""
    delta = {label: release[label] - demand[label] for label in order}
    gains = {k for k in order if delta[k] > 0}
    minimum = stock + sum(min(0, change) for change in delta.values())
    for label in order:
        need = demand[label]
        if minimum >= need:
            continue
        before = _closure(parents[label], parents)
        fixed = stock + sum(delta[k] for k in before)
        if fixed >= need:
            continue
        # All ancestors are compulsory. The job itself and its descendants
        # must still be absent. Other positive jobs may help only if their
        # own predecessors are present as well.
        eligible = gains - before - _closure([label], children)
        upper = fixed + sum(delta[k] for k in eligible)
        if upper < need:
            return False
        optional = _closure(eligible, parents) - before
        if fixed + sum(delta[k] for k in optional) >= need:
            continue
        # Some gains require losses that outweigh them. Find the best closed
        # subset when including all gains did not exhibit sufficient stock.
        if upper - _cut_loss(optional, delta, parents) < need:
            return False
    return True


def _reachable(order, rank, demand, capacity, following, degrees, stock):
    """Can every job run if all losses are free, keeping precedence and demand?"""
    pending = degrees.copy()
    ready = [(demand[k], rank[k], k) for k in order if not pending[k]]
    heapify(ready)
    visited = 0
    while ready and ready[0][0] <= stock:
        need, _, label = heappop(ready)
        stock += max(0, capacity[label] - need)
        visited += 1
        for child in following[label]:
            pending[child] -= 1
            if not pending[child]:
                heappush(ready, (demand[child], rank[child], child))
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
    following, incoming = graph
    if mandatory is None:
        demand, capacity = _contract_series(demand, capacity, following, incoming)
        order = sorted(following, key=priority)
    return _schedule(order, demand, capacity, mandatory, following, incoming)


def _schedule(order, demand, capacity, mandatory, following, incoming):
    """Peel resource-dominant endpoints before solving the residual problem."""
    in_deg = {k: len(incoming[k]) for k in order}
    out_deg = {k: len(following[k]) for k in order}

    def need_back_m(label):
        return mandatory[label] if mandatory is not None else 0

    available = 0
    # Remaining demand minus all still-mandatory supplies in the suffix.
    spare = sum(demand.values()) - (sum(mandatory.values()) if mandatory is not None else 0)
    # Dual suffix slacks: total surplus and accumulated later demand.
    back_slack = sum(capacity.values()) - sum(demand.values())
    later_demand = 0
    remaining = set(order)

    # A ready source with c >= d and m >= d improves both prefix slacks and
    # can be placed first. Dually, a sink with d >= c and d >= m improves both
    # suffix slacks and can be placed last when the suffix can afford it.
    progressed = True
    while progressed and remaining:
        progressed = False
        for label in order:
            if label not in remaining:
                continue
            need = demand[label]
            give = capacity[label]
            req = need_back_m(label)
            if (
                in_deg[label] == 0
                and give >= need
                and need <= available
                and (mandatory is None or (req >= need and need <= spare))
            ):
                remaining.remove(label)
                available += give - need
                spare += req - need
                for target in following[label]:
                    in_deg[target] -= 1
                progressed = True
            elif out_deg[label] == 0 and need >= give and need >= req and give <= back_slack and req <= later_demand:
                remaining.remove(label)
                back_slack += need - give
                later_demand += need - req
                for source in incoming[label]:
                    out_deg[source] -= 1
                progressed = True

    if not remaining:
        return True

    order = [label for label in order if label in remaining]
    following = {label: [t for t in following[label] if t in remaining] for label in order}
    incoming = {label: [s for s in incoming[label] if s in remaining] for label in order}
    # Necessity gate: the reduced core must have at least one affordable source
    # and at least one affordable sink.
    if not any(
        in_deg[label] == 0 and demand[label] <= available and demand[label] <= spare
        for label in order
    ):
        return False
    if not any(
        out_deg[label] == 0 and capacity[label] <= back_slack and need_back_m(label) <= later_demand
        for label in order
    ):
        return False

    # Relax losses on the DAG in each direction. Every genuinely feasible
    # schedule can still run with the extra stock. If even the relaxation
    # cannot reach a gain behind an unaffordable predecessor, reject the
    # whole prefix before enumerating subsets of unrelated jobs.
    if any(following.values()):
        rank = {label: i for i, label in enumerate(order)}
        if not _reachable(order, rank, demand, capacity, following, in_deg, available):
            return False
        if not _reachable(order, rank, capacity, demand, incoming, out_deg, back_slack):
            return False
        if not _can_fund(order, demand, capacity, following, incoming, available):
            return False
        if mandatory is not None and not _can_fund(order, demand, mandatory, following, incoming, spare):
            return False
    return _search(order, demand, capacity, mandatory, following, incoming, available, spare)


def _search(order, demand, capacity, mandatory, following, incoming, available, spare):
    """Search remaining topological orders subject to both prefix budgets."""
    pending = {k: len(incoming[k]) for k in order}
    # For labels with identical incident edges, consider an inverted pair
    # separated by a block of other labels. The block is one scalar job:
    # it needs its minimum initial stock and returns that stock plus its net
    # gain. In the priority order it belongs before the first label or after
    # the second. Exchange it to that side, then exchange the inverted pair.
    # Neither exchange raises the required stock or crosses a fixed edge.
    # With mandatory slots a second stock constraint applies: only jobs
    # identical in both resources may be exchanged without this argument.
    twins = {}
    for label in order:
        key = (frozenset(following[label]), frozenset(incoming[label]))
        if mandatory is not None:
            key += (demand[label], capacity[label], mandatory[label])
        previous = twins.get(key)
        if previous is not None:
            following[previous].append(label)
            pending[label] += 1
        twins[key] = label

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

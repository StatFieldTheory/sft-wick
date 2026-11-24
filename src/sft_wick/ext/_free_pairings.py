"""Lazy free-field pairings in the operator order used by wick_contract."""

from collections import Counter
from itertools import combinations

from .. import wick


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
        need, give = demand[label], capacity[label]
        return (0, need) if give >= need else (1, -give)

    order = sorted(dict.fromkeys((*demand, *capacity)), key=priority)
    available = 0
    for label in order:
        if demand[label] > available:
            return False
        available += capacity[label] - demand[label]
    if mandatory is not None and not _can_supply(mandatory, demand):
        return False
    rank = {label: i for i, label in enumerate(order)}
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

    # Extend the fixed DAG one label at a time. Search only the linear
    # extensions that can pay the next demand; operator permutations play
    # no part in this existence check.
    following = {label: [] for label in order}
    incoming = {label: [] for label in order}
    pending = Counter()
    for source, target in set(edges):
        following[source].append(target)
        incoming[target].append(source)
        pending[target] += 1
    # A zero-capacity sink can move to the end of any feasible order.
    # Doing so delays its consumption and leaves more later demand for
    # mandatory earlier slots. All such sinks fit there in any order
    # since the total capacity covers the total demand.
    order = [label for label in order if capacity[label] or following[label]]
    # Labels with identical counts and incident edges are interchangeable in
    # every linear extension; chaining each twin class collapses symmetric
    # subsets without changing feasibility.
    twins = {}
    for label in order:
        key = (
            demand[label],
            capacity[label],
            mandatory[label] if mandatory is not None else 0,
            frozenset(following[label]),
            frozenset(incoming[label]),
        )
        previous = twins.get(key)
        if previous is not None:
            following[previous].append(label)
            pending[label] += 1
        twins[key] = label
    bit = {label: 1 << i for i, label in enumerate(order)}
    mask = 0
    failed = set()
    available = 0
    # Remaining demand minus all still-mandatory supplies in the suffix.
    spare = sum(demand.values()) - (sum(mandatory.values()) if mandatory is not None else 0)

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

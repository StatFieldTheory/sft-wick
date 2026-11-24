"""Lazy free-field pairings in the operator order used by wick_contract."""

from collections import Counter
from itertools import combinations

from . import wick


def _can_supply(demand, capacity):
    """Can an acyclic assignment supply every demanded slot across labels?

    A label in topological order consumes its demand from earlier labels,
    then makes its own capacity available. Place gaining labels in order of
    increasing demand before losing labels in order of decreasing capacity.
    Swapping an inverted adjacent pair into that order never increases the
    initial supply needed for both. Unused slots are allowed.
    """
    jobs = [(demand[label], capacity[label]) for label in demand.keys() | capacity.keys()]
    jobs.sort(key=lambda job: (0, job[0]) if job[1] >= job[0] else (1, -job[1]))
    available = 0
    for required, supplied in jobs:
        if required > available:
            return False
        available += supplied - required
    return True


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
            # Reversing the R edges also gives an acyclic graph. All already
            # chosen phi slots must find partners in that reversed problem.
            if _can_supply(mandatory, demand) and _can_supply(demand, supply):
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
        for i in partners:
            if i in used:
                continue
            response_edges.append((labels[i], labels[j]))
            supply[labels[i]] -= 1
            # A legal edge may still take the only slot available to a later
            # response label. Discard that branch before permuting its operators.
            if (not wick.r_vanishes(response_edges)
                    and (disjoint or _can_supply(demand, supply))):
                used.add(i)
                response_pairs.append((i, j))
                yield
                response_pairs.pop()
                used.remove(i)
            supply[labels[i]] += 1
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

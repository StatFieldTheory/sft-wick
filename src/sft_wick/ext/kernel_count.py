"""Independent two-point pairing counter with no contraction-engine imports."""

from functools import lru_cache


def reference_kernel(edges, n_owners, skeleton):
    """Count crossing lines of vertex partitions, independently of graph cuts."""
    attached = [None, None]
    internal = []
    for a, b, response in edges:
        if min(a, b) < 2:
            if max(a, b) < 2 or not response:
                return False
            attached[min(a, b)] = max(a, b)
        elif a != b:
            internal.append((a, b))
    a, b = attached
    if a is None or b is None:
        return False
    # Hold attachment a outside. Each non-empty subset enumerates a cut once.
    others = tuple(i for i in range(2, n_owners) if i != a)
    for mask in range(1, 1 << len(others)):
        side = {v for i, v in enumerate(others) if mask & (1 << i)}
        crossing = sum((x in side) != (y in side) for x, y in internal)
        if not crossing or (b in side and crossing == 1):
            return False
        if skeleton and b not in side and crossing == 2:
            seen = {next(iter(side))}
            while True:
                reached = seen | {u for edge in internal if seen.intersection(edge)
                                  for u in edge if u in side}
                if reached == seen:
                    break
                seen = reached
            if seen == side:
                return False
    return True


def count_kernels(groups, *, skeleton):
    """Enumerate pair types, weighting each choice by its remaining slot count."""
    n_owners = len({owner for _, owner, _, _ in groups})
    sizes = [0] * n_owners
    for _, owner, phi, psi in groups:
        sizes[owner] += phi + psi
    if sizes[:2] != [1, 1]:
        raise ValueError("kernel targets need two single-slot external owners first")
    if n_owners == 2 or sum(sizes) % 2:
        return 0
    types, remaining = [], []
    for response in (True, False):
        for point, owner, phi, psi in groups:
            count = psi if response else phi
            if count:
                types.append((response, point, owner))
                remaining.append(count)
    edges = []
    # reach[p] contains every point reached by the directed R edges from p.
    n_points = len({point for point, *_ in groups})

    @lru_cache(maxsize=4096)
    def keep(canonical_edges):
        return reference_kernel(canonical_edges, n_owners, skeleton)

    def visit(reach):
        first = next((i for i, count in enumerate(remaining) if count), None)
        if first is None:
            return int(keep(tuple(sorted(edges))))
        response, point, owner = types[first]
        remaining[first] -= 1
        total = 0
        for j in range(first, len(remaining)):
            ways = remaining[j]
            is_psi, partner, other = types[j]
            if not ways or is_psi:
                continue
            if min(owner, other) < 2 and (max(owner, other) < 2 or not response):
                continue
            updated = reach
            if response:
                if reach[partner] & (1 << point):
                    continue
                updated = tuple(mask | reach[partner] if mask & (1 << point) else mask
                                for mask in reach)
            remaining[j] -= 1
            edges.append((min(owner, other), max(owner, other), response))
            total += ways * visit(updated)
            edges.pop()
            remaining[j] += 1
        remaining[first] += 1
        return total

    return visit(tuple(1 << point for point in range(n_points)))

"""Local numerical probes of coincidence planes for deterministic quadrature."""
from itertools import combinations
import warnings

import numpy as np

from ._coupling_samples import sample_coupling
from ._core.kink_geometry import _declared
from ._core.shifted_times import ShiftedBounds, ShiftedDomain, _closure

# Differences of five samples around the coincidence. A derivative jump of
# order p gives h**p while a smooth function gives at least one extra power.
_STENCILS = (
    (1, (0., 1., -2., 1., 0.)),
    (2, (-1., 2., 0., -2., 1.)),
    (3, (1., -4., 6., -4., 1.)),
)


def resolved_rungs(times, spacing, centre_error=0.):
    """Count consecutive five-point stencils with accurate clock increments.

    Two ratios need three rungs. A duplicated node (or a badly rounded step)
    carries no evidence for a derivative at that scale.
    """
    increments = np.diff(times, axis=-1)
    expected = spacing[..., None]
    good = np.all((expected > 0) & (np.abs(increments - expected) <= expected / 16), axis=(0, 2))
    good &= np.all(np.asarray(centre_error)[..., None] <= spacing / 16, axis=0)
    count = int(np.count_nonzero(np.logical_and.accumulate(good)))
    if count < 3:
        raise ValueError("the probe cannot resolve three step sizes at this clock precision")
    return count


def covariance_slices(spatial, positions, lower, ceiling, final, fixed, swept):
    """Physical time intervals and fixed ordinates for accessible C crossings."""
    domain = ShiftedDomain(spatial, spatial.time_integration_vars, swept,
                           fixed, final, ceiling, lower)
    matrix = domain.matrix
    for (left, right, _, _), position in zip(spatial.c_propagators, positions):
        i, j, c = domain.crossing(left, right)
        if i == j or matrix[i][j] <= c or matrix[j][i] <= -c:
            continue
        if i == 0 or j == 0:
            vary_left = i == 0
            moving, pinned = (left, right) if vary_left else (right, left)
            root, shift = domain.coordinates[moving]
            interval = (float(shift - matrix[root][0]), float(shift + matrix[0][root]))
            yield interval, position, (float(domain.coordinates[pinned][1]), vary_left)
        else:
            # On the diagonal both marginal projections constrain the common time.
            lo = max(domain.coordinates[label][1] - matrix[root][0]
                     for label, root in ((left, j), (right, i)))
            hi = min(domain.coordinates[label][1] + matrix[0][root]
                     for label, root in ((left, j), (right, i)))
            if lo < hi:
                yield (float(lo), float(hi)), position, None


def _rank_cells(matrix, comparisons):
    """Partition the crossing by attainable orderings of every companion."""
    stack = [(matrix, 0)]
    count = 0
    while stack:
        cell, start = stack.pop()
        for idx in range(start, len(comparisons)):
            i, j, c = comparisons[idx]
            # Closure gives the exact range of x[j] - x[i]. Only a strict
            # interior cut has two feasible children; impossible ranks are
            # never expanded, even when many clock orderings are constrained.
            if cell[i][j] > c and cell[j][i] > -c:
                for a, b, shift in ((i, j, c), (j, i, -c)):
                    half = [row.copy() for row in cell]
                    half[a][b] = shift
                    stack.append((_closure(half), idx + 1))
                break
        else:
            count += 1
            if count > 256:
                raise ValueError("the probe exceeds 256 feasible companion orderings")
            yield cell


def _crossing_samples(domain, pair, legs):
    """Perturb one free clock on both sides of a realizable coincidence."""
    matrix = domain.matrix
    anchor, moving, c = domain.crossing(*pair)
    if anchor == moving or matrix[anchor][moving] <= c or matrix[moving][anchor] <= -c:
        return
    if moving == 0:
        anchor, moving, c = moving, anchor, -c
    plane = [row.copy() for row in matrix]
    plane[anchor][moving], plane[moving][anchor] = c, -c
    plane = _closure(plane)
    # Draw the tied clock first. Its unit coordinate then covers its full
    # marginal interval in this chamber, before conditioning companions.
    keep = [0] + ([anchor] if anchor else [])
    keep.extend(j for j in range(1, len(plane)) if j not in (anchor, moving))
    projected = [[plane[i][j] for j in keep] for i in keep]
    # On the plane, the moving root is anchor + c. A companion may be
    # pinned or share *either* root with an offset. Compare physical times.
    leg_clocks = [domain.coordinates[leg] for leg in legs]
    # Other legs sharing the perturbed root move too. Isolate a stencil
    # from their crossings as well, preserving any exactly coincident ones.
    gaps = list(dict.fromkeys(
        (j, shift - (c + offset))
        for root, offset in leg_clocks if root == moving
        for j, shift in leg_clocks if j != moving and (j != anchor or shift != c + offset)
    ))
    # On this projection, companion-companion ties are boundaries too:
    # the coefficient of the jump can depend on their mutual ordering.
    clocks_by_leg = [
        (keep.index(anchor), shift + c) if j == moving else (keep.index(j), shift)
        for j, shift in leg_clocks
    ]
    comparisons = [
        (i, j, si - sj)
        for (i, si), (j, sj) in combinations(dict.fromkeys(clocks_by_leg), 2) if i != j
    ]
    axes = np.arange(len(keep) - 1)
    # The centre and opposite axis displacements span the face even after
    # dropping one vote. Each triangular time map preserves that rank.
    dim = len(axes)
    units = np.full((2 * dim + 1, dim), 0.5)
    units[1 + axes, axes] = 0.25
    units[1 + dim + axes, axes] = 0.75
    if dim:
        # Midpoints of 16 strata. Odd multipliers permute each coordinate's
        # strata and pair each row with its reflection. Along the first
        # clock every interval wider than 1/8 contains two distinct witnesses.
        # The other columns explore joint variation at fixed additional cost.
        strata = ((np.arange(16)[:, None] + 0.5) * (2 * axes + 1)) % 16 / 16
        units = np.vstack([units, strata])
    columns = {j: k for k, j in enumerate(keep[1:])}

    steps = 0.08 * 4.0 ** -np.arange(9)
    for cell in _rank_cells(projected, comparisons):
        bounds = ShiftedBounds(keep[1:], cell)
        if bounds.empty:
            continue
        others, _ = bounds.sample(units, columns)
        if (np.any(others[1 + axes, axes] >= others[0, axes])
                or np.any(others[1 + dim + axes, axes] <= others[0, axes])):
            raise ValueError("the probe cannot distinguish free time directions at this clock precision")
        if dim and np.any(np.diff(others[-16:, 0]) <= 0):
            raise ValueError("the probe cannot resolve temporal strata at this clock precision")
        roots = {0: np.zeros(len(others)), **dict(zip(keep[1:], others.T))}
        roots[moving] = roots[anchor] + float(c)
        width = np.minimum.reduce([
            np.minimum(roots[j] + float(matrix[j][moving]) - roots[moving],
                       roots[moving] - roots[j] + float(matrix[moving][j]))
            for j in keep
        ])
        # Stay on one side of every other leg crossing during the stencil.
        for j, gap in gaps:
            distance = (roots[j] - roots[anchor]) + float(gap)
            width = np.minimum(width, np.abs(distance))
        if np.any(width <= 0):
            raise ValueError("coincidence plane has no representable interior stencil")
        spacing = width[:, None] * steps
        offsets = spacing[:, :, None] * np.arange(-2, 3)
        times = []
        count = len(steps)
        for leg in legs:
            j, shift = domain.coordinates[leg]
            root = roots[j][:, None, None]
            sampled = (root + offsets if j == moving else np.broadcast_to(root, offsets.shape)) + float(shift)
            times.append(sampled)
        centres = [t[:, 0, 2] for t in times]
        # Reconstructing an affine leg must preserve both its independent
        # displacement and its strict order in this cell at clock precision.
        for (axis, _), time in zip(clocks_by_leg, centres):
            if axis and not (time[axis] < time[0] < time[dim + axis]):
                raise ValueError("the probe cannot resolve an independent leg at this clock precision")
        for first, second in combinations(range(len(legs)), 2):
            (i, si), (j, sj) = clocks_by_leg[first], clocks_by_leg[second]
            if (i, si) == (j, sj):
                continue
            early, late = (second, first) if cell[i][j] <= si - sj else (first, second)
            if np.any(centres[early] >= centres[late]):
                raise ValueError("the probe cannot order companion legs at this clock precision")
        left, right = (centres[legs.index(leg)] for leg in pair)
        for leg, sampled in zip(legs, times):
            if domain.coordinates[leg][0] == moving:
                count = min(count, resolved_rungs(sampled, spacing, np.abs(left - right)))
        yield np.stack(times)[:, :, :count], steps[:count]


def _stencil_values(name, fn, positions, times, chunk):
    """Read at most five tensor rows, honoring the quadrature batch limit."""
    chunk = min(chunk or 5, 5)
    blocks = []
    for start in range(0, 5, chunk):
        t = times[:, start:start + chunk].copy()
        value = sample_coupling(name, fn, positions, t)
        blocks.append(value.reshape(t.shape[1], -1))
    return np.concatenate(blocks) if len(blocks) > 1 else blocks[0]


def derivative_jump(centres, steps, *, stencils=_STENCILS, required_centres=2):
    """Stream adjacent differences; two plateau ratios identify a derivative jump."""
    powers = np.asarray([order for order, _ in stencils])[:, None]
    weights = np.asarray([weights for _, weights in stencils])
    votes = None
    for centre in centres:
        previous = level = plateau = None
        for rung, values in enumerate(centre):
            if not np.all(np.isfinite(values)):
                raise ValueError("nonfinite probe samples")
            if np.all(values == values[:1]):
                # A constant stencil has no usable differences of any order.
                previous = level = None
                continue
            diff = np.abs(np.einsum("ok,kc->oc", weights, values))
            noise = np.einsum("ok,kc->oc", np.abs(weights), np.abs(values))
            diff[diff <= (8 * np.finfo(float).eps) * noise] = np.nan
            if previous is not None:
                with np.errstate(over="ignore", invalid="ignore"):
                    ratio = (diff / previous) * (steps[rung-1] / steps[rung]) ** powers
                current = (ratio > 0.6) & (ratio < 1.7)
                if level is not None:
                    pair = level & current
                    plateau = pair if plateau is None else plateau | pair
                if plateau is not None:
                    plateau &= ~(ratio <= 0.6)
                level = current
            previous = diff
        if plateau is None:
            continue
        if required_centres == 1 and np.any(plateau):
            return True
        if votes is not None and np.any(votes & plateau):
            return True
        votes = plateau if votes is None else votes | plateau
    return False


def _coupling_jump(name, fn, positions, times, steps, chunk):
    centres = ((_stencil_values(name, fn, positions, stencil, chunk)
                for stencil in centre) for centre in times.transpose(1, 2, 0, 3))
    return derivative_jump(centres, steps, stencils=((0, (0., -1., 0., 1., 0.)), *_STENCILS),
                           required_centres=min(2, times.shape[1]))


def probed_coupling_pairs(integrand, lower, ceiling, final, fixed, swept,
                          positions, direction, chunk_size):
    """Return declared and detected pairs for one integration invocation."""
    pairs = list(integrand._coupling_kink_pairs)
    promise = integrand.dynamic_coupling
    domain = None
    spatial = integrand.spatial
    alias = dict(spatial.equal_time_aliases)
    detected = set()
    for name, fn in getattr(promise, "dynamic_values", {}).items():
        if _declared(fn, "has_coincident_time_kinks") is not None:
            continue
        legs = promise.spatial_args_by_name[name]
        clocks = tuple(alias.get(leg, leg) for leg in legs)
        labels = tuple(dict.fromkeys(clocks))
        for pair in combinations(labels, 2):
            key = (id(fn), frozenset(pair))
            if key in detected:
                continue
            if domain is None:
                domain = ShiftedDomain(spatial, spatial.time_integration_vars, swept,
                                       fixed, final, ceiling, lower)
                leg_x = integrand._leg_positions(positions, direction, where="coupling kink probe")
            try:
                positions_at_legs = np.array([leg_x[s] for s in legs])
                samples = _crossing_samples(domain, pair, clocks)
                if not any(_coupling_jump(name, fn, positions_at_legs, times, steps, chunk_size)
                           for times, steps in samples):
                    continue
            except Exception as exc:
                raise ValueError(
                    f"Cannot probe undeclared coupling {name!r} at {pair[0]} = {pair[1]}: {exc}. "
                    "Set has_coincident_time_kinks=True to split or False for a smooth coupling."
                ) from exc
            warnings.warn(f"Undeclared coupling kink in {name!r} at {pair[0]} = {pair[1]}; "
                          "splitting this plane. Set has_coincident_time_kinks=True "
                          "when all coincident leg times should be split.", UserWarning, stacklevel=3)
            detected.add(key)
            if pair not in pairs and pair[::-1] not in pairs:
                pairs.append(pair)
    return tuple(pairs)

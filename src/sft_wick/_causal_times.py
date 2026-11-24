"""Causal time-domain bounds, unit-cube time maps, and read-only batch time readers.

Every definition here is re-exported by :mod:`sft_wick.evaluate` to preserve
existing internal and L0 imports.  This module must not import
:mod:`sft_wick.evaluate`.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, NamedTuple

import numpy as np

from ._shifted_times import ShiftedBounds, ShiftedDomain, shifted_values
from .wick import r_vanishes


def _refuse_a_time_loop(time_orderings: list[tuple[str, str]]) -> None:
    """Raise ``ValueError`` when ``(earlier, later)`` edges close a loop.

    The Wick engines drop a loop of R, so this is reached by a hand-built
    :class:`~sft_wick.perturbation.DiagramTerm`, or by an L0 equal-time vertex
    with a phi leg, whose legs close a loop in time and not in labels.  No
    time ordering satisfies such a term and the integrators have no domain
    for it.  An equal-point R never reaches this: it has no edge here and
    gives 0 through Theta(0)=0.
    """
    if not r_vanishes((later, earlier) for earlier, later in time_orderings):
        return
    after = _causal_reachability(time_orderings)
    points = ", ".join(sorted(v for v, later in after.items() if v in later))
    raise ValueError(
        f"The R propagators of this diagram close a time loop through "
        f"{points}: no causal time ordering satisfies them.  Legs of an "
        f"equal-time vertex count as one time.  Leave the term out."
    )


def _causal_lower_bound_sources(
    spatial,
    int_vars,
    external_times: dict,
    t_min: float,
    swept: tuple = (),
    orderings=None,
) -> tuple[dict, dict]:
    """Lower limits on internal times from *external* response legs, split
    into a constant part and a *variable* part.

    A time ordering ``(earlier, later)`` from an R propagator can be expressed
    as an **upper** bound only when ``earlier`` is itself an integration
    variable (:func:`_causal_bounds`).  When ``earlier`` is an **external**
    point and ``later`` is internal, ``t_later >= t_earlier`` is a **lower**
    bound.  That case arises whenever the observable itself carries a
    response leg, since ``<phi(u) psi(y)> = R(u, y)`` forces ``t_u >= t_y``.

    ``external_times`` maps each **fixed** external point to its time, and
    ``swept`` names the externals the caller is sampling (``integrate_over``).
    An ordering from a swept external is still a lower bound, but its value
    is only known per sample, so it is reported as a *source name* rather
    than a number.

    Returns ``(const, sources)`` where

    * ``const[v]`` is the constant lower limit for internal variable ``v``
      with at least one such bound (``t_min`` folded in), and
    * ``sources[v]`` is a tuple of names drawn from ``swept`` that also
      bound ``v`` from below, so the caller can take a per-sample
      ``max(const[v], *[t(s) for s in sources[v]])``.

    Only names in ``swept`` become sources.  A point that is in neither
    ``external_times`` nor ``swept`` (an aliased leg of an ``equal_time``
    non-local vertex, say) is skipped exactly as before, so the caller
    never receives a name it has no column for.

    Every sampler in this module draws the integrated externals *before*
    any internal variable, and ``nquad`` places them outside every internal
    variable in ``all_vars``, so a source's value is always available by
    the time the bound is needed.

    ``orderings`` defaults to the diagram's causal structure.  The
    integrators that split the domain pass their own, the causal structure
    plus the orderings the split added: ``u ≥ t_x`` and ``u ≤ v`` make
    ``v ≥ t_x`` too, and only the caller knows the second.  Left out, the
    piece keeps ``v`` down to ``t_min`` and ``u``'s interval ``[t_x, v]``
    collapses to zero width below ``t_x``, a jump in ``v`` where the
    integrand had a weaker kink before the split, which costs more than
    the split buys (measured on demo 7's ``integrate_over={'x'}`` channel:
    3.9e-04 at 16 nodes against 4.6e-07 unsplit, and 1.7e-09 with the
    bound carried).
    """
    int_set = set(int_vars)
    swept_set = set(swept)
    orderings = spatial.time_orderings if orderings is None else orderings
    lowers: dict = {}
    sources: dict = {}
    # Direct constraints: (external earlier) -> (internal later).
    for earlier, later in orderings:
        if later in int_set and earlier not in int_set:
            t_e = external_times.get(earlier)
            if t_e is None:
                if earlier in swept_set:
                    sources.setdefault(later, set()).add(earlier)
            else:
                lowers[later] = max(lowers.get(later, t_min), float(t_e))

    # TRANSITIVE CLOSURE along internal edges.  A chain
    # ``ext -> v1 -> v2`` implies ``t_v2 >= t_v1 >= t_ext``, but only ``v1``
    # is named in a direct (external, internal) ordering.  Leaving ``v2`` at
    # ``t_min`` lets it range below ``t_ext``, at which point ``v1``'s interval
    # ``[t_ext, t_v2]`` inverts, nquad then integrates backwards and returns
    # a negative volume.  The internal orderings form a DAG, so this fixpoint
    # terminates; it is cheap because diagrams have very few vertices.
    # Variable sources propagate along the same edges and for the same
    # reason.
    changed = True
    while changed:
        changed = False
        for earlier, later in orderings:
            if earlier in int_set and later in int_set:
                lo_e = lowers.get(earlier)
                if lo_e is not None and lo_e > lowers.get(later, t_min):
                    lowers[later] = lo_e
                    changed = True
                src_e = sources.get(earlier)
                if src_e and not src_e <= sources.get(later, set()):
                    sources.setdefault(later, set()).update(src_e)
                    changed = True
    return lowers, {v: tuple(sorted(s)) for v, s in sources.items()}


def _resolve_external_times(
    spatial,
    ext_fixed,
    lambda_f: float,
    external_times=None,
    integrate_over=(),
) -> tuple[dict, float]:
    """``{fixed external point -> its time}`` plus the global time ceiling.

    ``lambda_f`` plays two distinct roles in this module and only one of them
    generalises:

    * the **sweep limit** for an integrated external, and the default upper
      bound for an internal variable with no causal parent; these stay tied
      to ``lambda_f`` (raised to the ceiling below when some external is
      pinned later than it), and
    * the **time of a fixed external point**, which ``external_times`` now
      overrides per point.  Conflating the two is why unequal external times
      were unreachable: an observable such as ``R(t, t')`` needs its two legs
      at different times, and every production integrator pinned them both.

    ``external_times=None`` reproduces the old behaviour exactly.

    Returns ``(times, ceiling)`` where ``ceiling = max(lambda_f, *times)``.
    An internal variable with no causal parent may still precede an external
    pinned beyond ``lambda_f``, so the default upper bound must cover it.

    Raises:
        ValueError: for an unknown point name, or for a point that is both
            pinned here and swept via ``integrate_over``.
    """
    if external_times:
        known = set(spatial.external_points)
        unknown = sorted(set(external_times) - known)
        if unknown:
            raise ValueError(
                f"external_times names unknown external point(s) {unknown}; "
                f"this diagram's external points are {sorted(known)}."
            )
        clash = sorted(set(external_times) & set(integrate_over or ()))
        if clash:
            raise ValueError(
                f"external point(s) {clash} appear in BOTH external_times and "
                f"integrate_over -- a point cannot be pinned at a fixed time "
                f"and swept at the same time."
            )
    et = external_times or {}
    times = {v: float(et.get(v, lambda_f)) for v in ext_fixed}
    ceiling = max([float(lambda_f), *times.values()]) if times else float(lambda_f)
    return times, ceiling


def _causal_reachability(time_orderings) -> dict:
    """``{node: set of nodes strictly later than it}``, transitively closed.

    Closing over the WHOLE ordering graph, not just edges whose endpoints are
    of one kind, is what makes the constraint table exhaustive.  Enumerating
    edge kinds by endpoint type ({fixed-ext, swept-ext, internal}^2) and
    handling each directly is how the branch previously missed three cells:
    swept -> internal -> swept, fixed-ext -> swept, and swept -> fixed-ext.
    """
    succ: dict = {}
    for e, l in time_orderings:
        succ.setdefault(e, set()).add(l)
        succ.setdefault(l, set())
    changed = True
    while changed:  # the ordering graph is a small DAG
        changed = False
        for n in list(succ):
            grown = set(succ[n])
            for m in succ[n]:
                grown |= succ.get(m, set())
            if grown != succ[n]:
                succ[n] = grown
                changed = True
    return succ


def _swept_external_order(
    spatial,
    ext_integrated,
    fixed_times=None,
    lambda_f=None,
    t_min=0.0,
    orderings=None,
) -> tuple:
    """Causal constraints ON the swept externals themselves.

    A swept external is drawn freely over ``[t_min, lambda_f]`` unless some
    ordering constrains it.  Three kinds do, and none is carried by
    ``_causal_lower_bound_sources`` (which needs the LATER endpoint internal)
    or by the parents of :func:`_causal_bounds` (which need the EARLIER one
    internal):

    * **swept -> swept**, directly or through internal vertices.  Both give
      ``t_later > t_earlier``; the mediated case is why this works off the
      transitive closure rather than the raw edge list.
    * **fixed-ext -> swept**: a constant lower bound at the fixed point's time.
    * **swept -> fixed-ext**: a constant upper bound at that time.

    Theta keeps the VALUE right in every case (the integrand vanishes on the
    unconstrained part), so these are quadrature concerns.  But they are the
    same jump-inside-the-domain that costs ``gauss_legendre`` its spectral
    convergence (measured 22% and 29% at the library default ``n_gauss=8``).

    Returns ``(order, lowers, const_lo, const_hi)``: the swept externals
    topologically sorted so every predecessor is drawn first, the swept
    predecessors of each, and its constant bounds.  With no constraint at all
    the order is the caller's own and the dicts are empty, so sampling stays
    bit-identical.

    ``orderings`` defaults to the diagram's causal structure.  The
    integrators that split the time domain pass their own, the causal
    structure plus the orderings the split added, so that an extra
    swept-to-swept ordering (which :func:`_kink_pairs` pairs and
    :func:`_kink_orientations` chooses) reaches the sampler.
    """
    ext_set = set(ext_integrated)
    orderings = spatial.time_orderings if orderings is None else orderings
    succ = _causal_reachability(tuple(orderings))
    fixed_times = fixed_times or {}

    lowers: dict = {}
    const_lo: dict = {}
    const_hi: dict = {}
    for v in ext_integrated:
        pre = [u for u in succ if v in succ.get(u, ()) and u != v]
        sw = [u for u in pre if u in ext_set]
        if sw:
            lowers[v] = sorted(sw)
        fx = [fixed_times[u] for u in pre if u in fixed_times]
        if fx:
            const_lo[v] = max([float(t_min)] + [float(t) for t in fx])
        post_fx = [fixed_times[u] for u in succ.get(v, ()) if u in fixed_times]
        if post_fx and lambda_f is not None:
            const_hi[v] = min([float(lambda_f)] + [float(t) for t in post_fx])

    if not lowers:
        return list(ext_integrated), {}, const_lo, const_hi

    # Kahn topological sort, stable in the caller's order.
    _refuse_a_time_loop(list(orderings))
    remaining = list(ext_integrated)
    placed: list = []
    placed_set: set = set()
    while remaining:
        ready = [
            v for v in remaining if all(src in placed_set for src in lowers.get(v, ()))
        ]
        for v in ready:
            placed.append(v)
            placed_set.add(v)
            remaining.remove(v)
    return placed, lowers, const_lo, const_hi


class _TimeBound(NamedTuple):
    """The range of one time variable of a causal domain.

    ``lo`` and ``hi`` are its constant limits; ``lower`` and ``upper`` name
    variables, drawn before it, that bound it too.
    """

    var: str
    lo: float
    hi: float
    lower: tuple[str, ...]
    upper: tuple[str, ...]


def _causal_bounds(
    spatial,
    internal,
    swept,
    fixed_times: dict,
    lambda_f: float,
    t_ceiling: float,
    t_min: float,
    orderings=None,
    cuts: tuple[dict, dict] = ({}, {}),
) -> list[_TimeBound] | ShiftedBounds:
    """The causal domain of a diagram: one :class:`_TimeBound` per variable,
    in draw order, the swept externals first.

    An ordering ``(earlier, later)`` bounds an internal ``earlier`` from
    above by ``later``: a sampled variable, or a fixed external at its own
    time, or ``t_ceiling`` with no parent.  Lower limits come from
    :func:`_causal_lower_bound_sources`, the swept externals' own limits
    from :func:`_swept_external_order`.  ``orderings`` defaults to the
    diagram's causal structure, and ``cuts`` holds the ``(upper, lower)``
    constant limits of :func:`_applied_cut_bounds`.

    A fixed delay instead gives affine inequalities between the independent
    times. Their projected bounds retain both the lag and zero prehistory.

    Every integrator reads the domain from here: the samplers through
    :func:`_causal_times`, ``nquad`` through :func:`_nquad_ranges`.
    """
    if getattr(spatial, "time_lags", ()):
        return ShiftedDomain(
            spatial, internal, swept, fixed_times, lambda_f, t_ceiling, t_min
        ).bounds()
    orderings = spatial.time_orderings if orderings is None else orderings
    cut_upper, cut_lower = cuts
    sampled = set(internal) | set(swept)
    draw_order, sw_lowers, sw_lo, sw_hi = _swept_external_order(
        spatial, swept, fixed_times, lambda_f, t_min, orderings=orderings
    )
    lowers, lower_srcs = _causal_lower_bound_sources(
        spatial, internal, fixed_times, t_min, swept=swept, orderings=orderings
    )
    bounds = []
    for name in draw_order:
        lo = max(float(t_min), float(sw_lo.get(name, t_min)))
        hi = float(sw_hi.get(name, lambda_f))
        bounds.append(
            _TimeBound(
                name,
                max(lo, cut_lower.get(name, lo)),
                min(hi, cut_upper.get(name, hi)),
                tuple(sw_lowers.get(name, ())),
                (),
            )
        )
    parents: dict[str, list[str]] = defaultdict(list)
    for earlier, later in orderings:
        if earlier in internal:
            parents[earlier].append(later)
    for var in internal:
        upper = [p for p in parents.get(var, ()) if p in sampled]
        limits = [
            fixed_times.get(p, lambda_f)
            for p in parents.get(var, ())
            if p not in sampled
        ]
        if var in cut_upper:
            limits.append(cut_upper[var])
        lo = float(lowers.get(var, t_min))
        bounds.append(
            _TimeBound(
                var,
                max(lo, cut_lower.get(var, lo)),
                min([t_ceiling, *limits]),
                lower_srcs.get(var, ()),
                tuple(upper),
            )
        )
    return bounds


def _causal_times(
    bounds: list[_TimeBound] | ShiftedBounds, u: np.ndarray, columns: dict[str, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Map samples ``u`` of the unit cube onto the domain ``bounds``.

    ``columns`` names the column of each variable.  Returns ``(times,
    jacobians)``.  A sample whose interval is empty sits at the lower limit
    with Jacobian 0.
    """
    if isinstance(bounds, ShiftedBounds):
        return bounds.sample(u, columns)
    times = np.empty_like(u)
    jacobians = np.ones(len(u))
    for var, lo, hi, lower, upper in bounds:
        col = columns[var]
        for src in upper:
            hi = np.minimum(hi, times[:, columns[src]])
        for src in lower:
            lo = np.maximum(lo, times[:, columns[src]])
        width = hi - lo
        valid = width > 0
        times[:, col] = np.where(valid, lo + u[:, col] * width, lo)
        jacobians = np.where(valid, jacobians * width, 0.0)
    return times, jacobians


def _read_only_times(times: np.ndarray) -> np.ndarray:
    """``times`` with its writeable flag cleared, returned for chaining.

    The batched integrators hand the cache's batch methods views of the
    time batches they read again for the next factor: columns of one
    ``(n_samples, n_vars)`` array, and fixed-time arrays shared by every
    point pinned at one time.  A user-written cache that formed the lag in
    place (``t1 -= t2``) would change every later factor of the sample;
    with the flag cleared the write raises ``ValueError``.  Nothing is
    copied, and the package's own batch methods only read these arguments.

    The arrays the package builds for one lookup and does not read again
    are read-only as well (``PropagatorCache.C_value``, the batched
    zero-dimensional branch), so such a write raises on every path rather
    than on some.  An array that belongs to the caller gets
    :func:`_read_only_view` instead, which leaves the caller's flag alone.
    """
    times.setflags(write=False)
    return times


def _batch_time_reader(
    times: np.ndarray,
    columns: dict[str, int],
    fixed_times: dict,
    fallback: float,
    equal_time_aliases,
    time_lags=(),
) -> Callable[[str], np.ndarray]:
    """``label -> (n_samples,)`` times, read-only (:func:`_read_only_times`).

    A sampled variable reads its column of ``times``, any other label its
    fixed time, or ``fallback``.  A leg of an equal-time vertex and an
    R-absorbed leg read their representative.
    """
    n_samples = len(times)
    _read_only_times(times)
    fixed = {
        v: _read_only_times(np.full(n_samples, t)) for v, t in fixed_times.items()
    }
    other = _read_only_times(np.full(n_samples, fallback))
    alias = dict(equal_time_aliases or ())

    def time_of(label: str) -> np.ndarray:
        label = alias.get(label, label)
        col = columns.get(label)
        return times[:, col] if col is not None else fixed.get(label, other)

    if time_lags:
        shifted = {
            label: _read_only_times(values)
            for label, values in shifted_values(time_of, time_lags).items()
        }

        def shifted_time_of(label):
            root = alias.get(label, label)
            if root in shifted:
                return shifted[root]
            return time_of(root)

        return shifted_time_of
    return time_of


def _nquad_ranges(bounds: list[_TimeBound] | ShiftedBounds, quad_vars: list[str]) -> list:
    """``ranges`` for ``scipy.integrate.nquad`` over ``quad_vars``, innermost
    first: ``(lo, hi)``, or a callable for a variable bounded by another.

    scipy calls ``ranges[i]`` with the values of the OUTER variables
    ``quad_vars[i+1:]``, so a source of ``quad_vars[i]`` sits at offset
    ``index(src) - i - 1`` of the arguments.  An interval that has collapsed
    returns ``(lo, lo)``: scipy would integrate ``hi < lo`` backwards and
    return a negative volume.
    """
    if isinstance(bounds, ShiftedBounds):
        return bounds.scipy_ranges(quad_vars)
    by_var = {b.var: b for b in bounds}

    def make_bound(bound: _TimeBound, cur_i: int) -> Callable:
        def bound_func(*later_args: float) -> tuple[float, float]:
            def outer(src: str, default: float) -> float:
                j = quad_vars.index(src) - cur_i - 1
                return later_args[j] if 0 <= j < len(later_args) else default

            hi = min([bound.hi] + [outer(s, bound.hi) for s in bound.upper])
            lo = max([bound.lo] + [outer(s, bound.lo) for s in bound.lower])
            return (lo, hi if hi > lo else lo)

        return bound_func

    ranges: list = []
    for i, var in enumerate(quad_vars):
        bound = by_var[var]
        if bound.lower or bound.upper:
            ranges.append(make_bound(bound, i))
        else:
            ranges.append((bound.lo, max(bound.lo, bound.hi)))
    return ranges

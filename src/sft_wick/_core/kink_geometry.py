"""Ordering and cutting the integration domain at propagator and coupling kinks."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .spatial import SpatialStructure

from .causal_times import _causal_reachability

def _later_sets(ivars: set, orderings) -> dict[str, set]:
    """``{v: every variable forced later than v}``: the transitive closure
    of the ``(earlier, later)`` edges among ``ivars``."""
    closed = _causal_reachability(
        tuple((e, l) for e, l in orderings if e in ivars and l in ivars)
    )
    return {v: closed.get(v, set()) for v in ivars}


def _kink_candidates(
    spatial: "SpatialStructure",
    c_kink: bool,
    orderings,
    coupling_pairs=(),
    keep=None,
    swept=(),
) -> list[tuple[str, str]]:
    """Pairs of time labels whose crossing kinks the integrand:

    * two parents of one integration variable: its upper bound
      ``min(parents)`` changes branch where they cross.  A vertex with
      several ψ legs at one time (an ``equal_time`` non-local vertex or a
      local vertex with two ψ legs) has such parents, and so can a
      variable that an earlier split placed below two others;
    * with ``c_kink``, the two ends of a C propagator, when C is kinked on
      its time diagonal (see :func:`_c_has_diagonal_kink`);
    * ``coupling_pairs``: two time arguments of a coupling callable that
      declares ``has_coincident_time_kinks`` (see
      :func:`_coupling_kink_candidates`).

    ``keep`` selects which labels count as a parent: :func:`_kink_pairs`
    passes the integration variables, :func:`_kink_constant_cuts` passes
    those and the externals pinned at a fixed time.  Both callers drop
    afterwards the pairs they cannot act on.
    """
    from itertools import combinations

    alias = dict(spatial.equal_time_aliases or ())
    ivars = set(spatial.time_integration_vars)
    keep = ivars.__contains__ if keep is None else keep
    parents: dict[str, set] = defaultdict(set)
    for earlier, lat in orderings:
        if earlier in ivars and keep(lat):
            parents[earlier].add(lat)
    candidates = [
        pair for ps in parents.values() for pair in combinations(sorted(ps), 2)
    ]
    if swept:
        # Internal lower limits and earliest-first swept external ranges
        # contain max(external predecessors), just as upper limits contain
        # min(parents). Resolve the same full closure as the bound mapping;
        # an earlier external can reach the variable through an internal.
        # Sorted: this order is the order of the pairs, so of the pieces
        # _sum_kink_pieces adds and of the cut it takes first, and a set of
        # labels iterates in an order PYTHONHASHSEED sets.
        reachable = _causal_reachability(tuple(orderings))
        for var in sorted(ivars | set(swept)):
            sources = [
                v
                for v in spatial.external_points
                if keep(v) and var in reachable.get(v, ())
            ]
            candidates.extend(combinations(sorted(sources), 2))
    if c_kink:
        candidates += [
            (alias.get(sp_l, sp_l), alias.get(sp_r, sp_r))
            for sp_l, sp_r, _il, _ir in spatial.c_propagators
        ]
    candidates += list(coupling_pairs)
    return candidates


def _split_vars(spatial: "SpatialStructure", swept=()) -> set:
    """The times an extra ordering can be placed between: the integration
    variables, plus the externals ``integrate_over`` sweeps.

    A swept external is drawn before every internal variable, so an
    ordering with one is carried by the mapping already, as an upper
    bound (``min(parents)``, the swept column) or a lower one (a
    :func:`_causal_lower_bound_sources` source).  Two swept externals are
    a pair as well: :func:`_swept_external_order` draws them, and the
    integrators that split pass it the orderings the split added, so an
    extra ordering reaches the sampler.
    """
    return set(spatial.time_integration_vars) | set(swept)


def _kink_pairs(
    spatial: "SpatialStructure",
    c_kink: bool,
    orderings=None,
    coupling_pairs=(),
    swept=(),
) -> list[tuple[str, str]]:
    """Times that ``orderings`` (default: the causal structure) leave
    unordered and whose crossing kinks the integrand inside the domain (the
    three sources are listed in :func:`_kink_candidates`).

    Both ends must be in :func:`_split_vars`.  A pair of two swept
    externals is kept when :func:`_swept_external_order` leaves their
    relative order open: only that function orders two swept externals in
    the samplers, and the integrators that split pass it the orderings the
    split added, so an extra ordering reaches it.  A kink between an
    integration variable and an external point pinned at a fixed time is a
    constant cut rather than an ordering; it is
    :func:`_kink_constant_cuts`.
    """
    orderings = spatial.time_orderings if orderings is None else orderings
    swept = set(swept)
    nodes = _split_vars(spatial, swept)
    later = _later_sets(nodes, orderings)
    candidates = _kink_candidates(
        spatial, c_kink, orderings, coupling_pairs, keep=nodes.__contains__, swept=swept
    )
    full_later: dict[str, set] | None = None
    pairs: list[tuple[str, str]] = []
    for a, b in candidates:
        if a == b or a not in nodes or b not in nodes:
            continue
        if a in swept and b in swept:
            # Two swept externals are drawn by _swept_external_order,
            # which reads the FULL causal closure: unlike _later_sets it
            # follows a chain through a point that is not itself a split
            # variable (a fixed external, say), and such a chain orders
            # the two just as firmly.  Split only a pair it leaves open.
            if full_later is None:
                full_later = _causal_reachability(tuple(orderings))
            if b in full_later.get(a, ()) or a in full_later.get(b, ()):
                continue
        elif b in later[a] or a in later[b]:
            continue
        pair = tuple(sorted((a, b)))
        if pair not in pairs:
            pairs.append(pair)
    return pairs


def _kink_orientations(
    spatial: "SpatialStructure", pairs: list[tuple[str, str]], orderings=None, swept=()
) -> list[tuple]:
    """Every order of the kink pairs consistent with ``orderings`` (default:
    the causal structure), each as a tuple of extra ``(earlier, later)``
    edges.  The sub-domains they define partition the domain.

    An orientation is dropped when it makes the causal closure cyclic.  The
    closure through the split variables is checked first; for a swept
    external a chain through a point that is not itself a split variable (a
    fixed external, say) also counts, because :func:`_swept_external_order`
    follows that chain when it draws the swept externals, and it refuses a
    loop (:func:`_refuse_a_time_loop`).
    """
    return list(_iter_kink_orientations(spatial, pairs, orderings, swept))


def _iter_kink_orientations(spatial, pairs, orderings=None, swept=()):
    """Yield admissible sectors in pair/sign order and prune cyclic prefixes."""
    orderings = tuple(spatial.time_orderings if orderings is None else orderings)
    nodes = _split_vars(spatial, swept)
    base = tuple((e, l) for e, l in orderings if e in nodes and l in nodes)

    pending = [()]
    while pending:
        extra = pending.pop()
        reachable = _later_sets(nodes, base + extra)
        if any(v in reachable[v] for v in nodes):
            continue
        if swept:
            full = _causal_reachability(orderings + extra)
            if any(v in full.get(v, ()) for v in swept):
                continue
        if len(extra) == len(pairs):
            yield extra
            continue
        a, b = pairs[len(extra)]
        pending.append(extra + ((b, a),))
        pending.append(extra + ((a, b),))


def _cut_bounds(extra_bounds) -> tuple[dict, dict]:
    """``({var: upper}, {var: lower})`` of the cuts made so far, each cut a
    ``(variable, "le" | "ge", time)`` triple."""
    upper: dict[str, float] = {}
    lower: dict[str, float] = {}
    for var, side, t_star in extra_bounds:
        target = upper if side == "le" else lower
        pick = min if side == "le" else max
        t_star = float(t_star)
        target[var] = t_star if var not in target else pick(target[var], t_star)
    return upper, lower


def _applied_cut_bounds(
    spatial: "SpatialStructure", orderings, extra_bounds, swept=()
) -> tuple[dict, dict]:
    """The cut constants the integrators fold into each variable's range,
    carried to the variables an ordering puts on the same side of the cut.

    ``v ≥ t*`` and ``v ≤ w`` give ``w ≥ t*``.  The causal mapping does not
    carry that on its own: an upper bound is ``min(parents)``, which carries
    a cut downwards, while a lower bound is per variable.  Left out, the
    piece above ``t*`` gives its outer variable a range that collapses to
    zero width at ``t*``: the kink is moved, not removed (measured on
    demo 6's ``F F`` channel at distinct external times: 5.5e-05 at 16
    nodes, machine precision with the bound carried).  ``v ≤ t*`` carries
    upwards for symmetry, where ``min(parents)`` already holds it.

    Empty in, empty out, so a diagram with no cut takes the mapping it
    always took.

    The variables are visited in sorted order, so the keys come in an order
    fixed by the inputs: :func:`_kink_constant_cuts` reads the lower bounds
    in that order and :meth:`DiagramIntegrand._sum_kink_pieces` takes the
    first cut it returns.
    """
    upper, lower = _cut_bounds(extra_bounds)
    if not upper and not lower:
        return upper, lower
    ivars = _split_vars(spatial, swept)
    later = _later_sets(ivars, orderings)
    out_up, out_lo = dict(upper), dict(lower)
    for v, t_star in lower.items():
        for w in sorted(later.get(v, ())):  # v ≤ w, so w ≥ t*
            out_lo[w] = max(out_lo[w], t_star) if w in out_lo else t_star
    for v, t_star in upper.items():
        for u in sorted(ivars):
            if v in later.get(u, ()):  # u ≤ v, so u ≤ t*
                out_up[u] = min(out_up[u], t_star) if u in out_up else t_star
    return out_up, out_lo


def _constant_bounds(
    spatial: "SpatialStructure",
    orderings,
    fixed_times,
    t_min: float,
    t_ceiling: float,
    extra_bounds=(),
    swept=(),
    swept_ceiling=None,
) -> tuple[dict, dict]:
    """``({var: upper}, {var: lower})``: the constants each integration
    variable is already held between, under ``orderings`` and the cuts made
    so far.

    An external pinned at its own time bounds every variable ordered
    against it, and the bound carries along the causal edges: ``u ≤ v`` and
    ``v ≤ t_y`` bound ``u`` by ``t_y`` too.  A variable whose bounds already
    put it on one side of a kink's time needs no cut there.  A lower bound
    that only a *swept* external carries is not a constant and is left out,
    which can only ask for a cut that turns out to be empty.
    """
    ivars = _split_vars(spatial, swept)
    upper = {
        v: float(
            swept_ceiling if v in swept and swept_ceiling is not None else t_ceiling
        )
        for v in ivars
    }
    lower = {v: float(t_min) for v in ivars}
    for earlier, lat in orderings:
        if earlier in ivars and lat in fixed_times:
            upper[earlier] = min(upper[earlier], float(fixed_times[lat]))
        if lat in ivars and earlier in fixed_times:
            lower[lat] = max(lower[lat], float(fixed_times[earlier]))
    cut_up, cut_lo = _cut_bounds(extra_bounds)
    for var, t_star in cut_up.items():
        if var in ivars:
            upper[var] = min(upper[var], t_star)
    for var, t_star in cut_lo.items():
        if var in ivars:
            lower[var] = max(lower[var], t_star)
    later = _later_sets(ivars, orderings)
    up = {v: min([upper[v]] + [upper[w] for w in later[v]]) for v in ivars}
    lo = {
        v: max([lower[v]] + [lower[w] for w in ivars if v in later[w]]) for v in ivars
    }
    return up, lo


def _kink_constant_cuts(
    spatial: "SpatialStructure",
    c_kink: bool,
    bounds: tuple[dict, dict],
    fixed_times,
    orderings=None,
    coupling_pairs=(),
    extra_bounds=(),
    swept=(),
) -> list[tuple[str, float]]:
    """``(variable, time)`` cuts: an integration variable whose range
    crosses a time at which the integrand, or the variable's own upper
    bound, is kinked.

    Sources:

    * the kinks of :func:`_kink_candidates` with one end an external in
      ``fixed_times`` instead of a second integration variable;
    * a cut already made on a variable ``v`` (``extra_bounds``, ``v ≤ t*``)
      is one more term in ``v``'s upper bound ``min(parents, t*)``, which
      changes branch where a *variable* parent crosses ``t*``, the same
      kink the two-parent rule of :func:`_kink_candidates` covers, with a
      constant for one of the parents.  Left out, cutting the inner
      variable only moves the kink onto the outer one.
    * a lower cut leaves ``max(swept_predecessor, t*)`` in a later
      variable's lower limit; that earlier swept external must also be cut.

    A constant is not an ordering between two variables, so the cut cannot
    be expressed as an extra edge: the two pieces are ``[t*, min(parents)]``
    and ``[t_min, min(t*, parents)]``, carried by the integrators'
    ``_extra_bounds``.  ``bounds`` is :func:`_constant_bounds`; a variable
    already held on one side of ``t*`` is skipped, which keeps a diagram
    whose kink lies on the boundary of its domain (every external at one
    time, the usual case) unsplit and bit-identical.
    """
    ivars = _split_vars(spatial, swept)
    upper, lower = bounds
    orderings = spatial.time_orderings if orderings is None else orderings
    candidates = _kink_candidates(
        spatial,
        c_kink,
        orderings,
        coupling_pairs,
        keep=lambda label: label in ivars or label in fixed_times,
        swept=swept,
    )
    cut_times: list[tuple[str, float]] = []
    for a, b in candidates:
        for var, other in ((a, b), (b, a)):
            if var not in ivars or other in ivars or other not in fixed_times:
                continue
            cut_times.append((var, float(fixed_times[other])))
    cut_upper, cut_lower = _cut_bounds(extra_bounds)
    for v, t_star in cut_upper.items():
        for earlier, lat in orderings:
            if earlier == v and lat in ivars:
                cut_times.append((lat, t_star))
    # Swept externals are drawn earliest-first, unlike internal variables.
    # A lower cut on a later variable leaves max(earlier_swept, t*) in its
    # range, kinked where that earlier sample crosses t*. The source can be
    # a transitive predecessor, as in an external-response/internal chain.
    if swept and cut_lower:
        reachable = _causal_reachability(tuple(orderings))
        # The applied bounds, so a variable that holds the cut only through
        # an ordering counts: ``v ≥ t*`` and ``v ≤ w`` with a swept ``s ≤ w``
        # leave ``max(s, t*)`` in ``w``'s range.
        _, applied_lower = _applied_cut_bounds(
            spatial, orderings, extra_bounds, swept=swept
        )
        for v, t_star in applied_lower.items():
            for source in swept:
                if v in reachable.get(source, ()):
                    cut_times.append((source, t_star))
    cuts: list[tuple[str, float]] = []
    for var, t_star in cut_times:
        if not lower[var] < t_star < upper[var]:
            continue
        if (var, t_star) not in cuts:
            cuts.append((var, t_star))
    return cuts


def _declared(fn: Any, attr: str) -> Any:
    """The value ``fn`` sets for ``attr``, looking through ``__wrapped__``
    when ``fn`` itself does not set it (the MSR factor wrapper
    :attr:`NonLocalVertex.msr_coupling` returns, or a ``functools.wraps``
    wrapper).  ``None`` when nothing in the chain sets it."""
    seen: set[int] = set()
    while fn is not None and id(fn) not in seen:
        seen.add(id(fn))
        value = getattr(fn, attr, None)
        if value is not None:
            return value
        fn = getattr(fn, "__wrapped__", None)
    return None


def _declares(fn: Any, attr: str) -> bool:
    """Whether the callable ``fn`` sets ``attr`` to a true value (see
    :func:`_declared`)."""
    return bool(_declared(fn, attr))


def _coupling_kink_candidates(
    spatial: "SpatialStructure",
    dynamic_coupling: Any,
) -> tuple[tuple[str, str], ...]:
    """Pairs of time variables at which a callable coupling is kinked.

    A coupling callable that sets ``has_coincident_time_kinks = True``
    declares that it is kinked wherever two of its time arguments
    coincide, as a ``min`` over leg times makes it (a raw cumulant of
    exponential pulses) or a ``min`` over partner times (an R-contracted
    cumulant).  Its time arguments are the legs of each of its occurrences
    (``DynamicCouplingPromise.spatial_args_by_name``) resolved through
    ``equal_time_aliases``, the way the integrators resolve them: a raw
    vertex's own leg times, the partner times of an
    ``already_R_contracted`` vertex, and the one shared time of an
    ``equal_time`` vertex, which gives no pair.  :func:`_kink_pairs` keeps
    the pairs of distinct integration variables that are still unordered.
    """
    if dynamic_coupling is None:
        return ()
    from itertools import combinations

    alias = dict(spatial.equal_time_aliases or ())
    out: list[tuple[str, str]] = []
    for key, fn in dynamic_coupling.dynamic_values.items():
        if not _declares(fn, "has_coincident_time_kinks"):
            continue
        legs = dynamic_coupling.spatial_args_by_name[key]
        out.extend(combinations([alias.get(leg, leg) for leg in legs], 2))
    return tuple(out)

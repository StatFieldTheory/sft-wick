"""``Expansion``: diagram-level view of the perturbative expansion.

Covers the steps between ``compute_moment`` and the final numeric
result: inspect diagrams, classify by vertex composition, draw, render
LaTeX, integrate point-by-point or as a sweep.
"""

from __future__ import annotations

import collections.abc
import itertools
import math
import numbers
import string
import sys
import warnings
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from functools import partial
from statistics import mean
from typing import Any, Iterable, Iterator, Literal, Mapping

import numpy as np


from sft_wick._adaptive_gl import _AutoGL, resolve_gl_order
from sft_wick._rate_gl import RateGradedGL
from sft_wick._plotting_api import ExpansionDrawing
from sft_wick._dense_contraction import DEFAULT_CONTRACTION_MAX_BYTES
from sft_wick._qmc_diagnostics import _validate_qmc_heavy_tail
from sft_wick.evaluate import DEFAULT_GL_CHUNK_SIZE
from sft_wick.evaluate import (
    _cache_has_spatial_table,
    _conflicting_group_positions,
    _external_positions,
    _full_grid_limits,
    _outside_table,
    _separation,
)
from sft_wick.expressions import IntegralOver, Product, Sum, SumOverIndex, Symbol
from sft_wick.perturbation import _collect_symbol_names

from ._messages import shown
from .functionals import ExternalFunctional, leg_readouts, leg_weights, sweep_functionals


SWEEP_EXECUTORS = ("loky", "threads")


def _check_sweep_columns(
    pos_keys, et_keys, comp_cols, *, qmc_replicas=None, gl_error=False,
) -> None:
    """Refuse a point whose column coincides with another.

    The row dict is flat, so such a column would silently OVERWRITE the
    other: an external named `final` shadowing the sweep's own `t_final`, a
    spatial point literally named `t_x`, or a spatial label `c` in a 3-point
    sweep, whose third component column is `c`.
    """
    fixed = {"t_final", *comp_cols, *_DIAGRAM_COLUMNS}
    if qmc_replicas is not None or gl_error:
        fixed.add("error_kind")
    if gl_error == "auto":
        fixed.update(("n_gauss_used", "n_gauss_checked"))
    if gl_error == "enhanced":
        fixed.add("gl_delta")
    clash = {f"t_{k}" for k in et_keys} & (set(pos_keys) | fixed)
    if clash:
        raise ValueError(
            f"external_times_grid would emit column(s) {sorted(clash)}, "
            f"which collide with existing sweep columns and would "
            f"silently overwrite them.  Rename the affected point(s)."
        )
    clash = set(pos_keys) & fixed
    if clash:
        raise ValueError(
            f"positions_grid key(s) {sorted(clash)} coincide with sweep "
            f"column(s) of the same name (t_final, the component columns "
            f"{list(comp_cols)}, or a per-diagram column) and would be "
            f"silently overwritten in the result rows.  Rename the "
            f"spatial label(s) in the observable."
        )


def _swept_points(integrate_over, points) -> set[str]:
    """The external points ``integrate_over`` sweeps.  An unknown name or a
    string other than ``"all"`` is left to
    :func:`sft_wick.evaluate._resolve_integrate_over` to refuse."""
    if integrate_over is None:
        return set()
    if isinstance(integrate_over, str):
        return set(points) if integrate_over == "all" else set()
    return {str(p) for p in integrate_over}


def _held_response_points(
    expansion, ext_times, integrate_over, t_final, t_min
) -> list[str]:
    """The response points of the observable that no physical external point
    can be later than, at one ``(external_times, t_final)`` setting.

    The R chain from an external response leg rises strictly in time and
    ends at a later external physical point, so one such point makes the
    value EXACTLY 0.  A point pinned by ``external_times`` sits at its time
    and any other unswept point at ``t_final``.  A point ``integrate_over``
    sweeps runs from ``t_min`` to the latest of ``t_final`` and the pinned
    times, the widest range the integrators can give it, so the test never
    calls a nonzero value 0.
    """
    response = expansion.system.field.response_name
    legs = [
        (name, str(sp))
        for (name, _comp, sp) in (expansion.observable_repr or ())
        if isinstance(name, str)
    ]
    swept = _swept_points(integrate_over, [sp for _name, sp in legs])
    pinned = {str(k): float(v) for k, v in (ext_times or {}).items()}
    if not set(pinned) <= {sp for _name, sp in legs} or set(pinned) & swept:
        # An unknown point, or one both pinned and swept: the evaluation
        # refuses it, so say nothing here.
        return []
    ceiling = max([float(t_final), *pinned.values()])

    def span(sp):
        if sp in swept:
            return float(t_min), ceiling
        t = pinned.get(sp, float(t_final))
        return t, t

    latest_phi = max(
        (span(sp)[1] for name, sp in legs if name != response), default=-math.inf
    )
    return sorted(
        {sp for name, sp in legs if name == response and span(sp)[0] >= latest_phi}
    )


def _guard_external_times(expansion, settings, integrate_over, t_min, label):
    """Warn once when a response point has no later physical external point.

    ``settings`` lists the ``(external_times, t_final)`` pairs the call
    evaluates: one for ``evaluate``, the grid's distinct pairs for ``sweep``.
    See :func:`_held_response_points` for the test.

    Before the response field was nameable this config could not be written
    at all; now the natural first attempt returns a full table of zeros with
    no hint why.
    """
    settings = list(settings)
    hits = [
        held
        for ext_times, t_final in settings
        if (held := _held_response_points(
            expansion, ext_times, integrate_over, t_final, t_min
        ))
    ]
    if not hits:
        return
    points = sorted({sp for held in hits for sp in held})
    scope = (
        "every value"
        if len(hits) == len(settings)
        else f"the values at {len(hits)} of the {len(settings)} "
        f"(external times, t_final) settings"
    )
    field = expansion.system.field
    warnings.warn(
        f"{label}: the observable carries a response leg "
        f"('{field.response_name}') at a point no external "
        f"'{field.name}' point can be later than ({', '.join(points)}), so "
        f"{scope} will be exactly 0: the response propagator is retarded and "
        f"needs a '{field.name}' point later than its response point.  Pin "
        f"the response point earlier, or a '{field.name}' point later, through "
        f"`external_times_grid` (sweep) or `external_times` (evaluate), or "
        f"sweep a held response point (`integrate_over`, or a TimeWeight in `functionals`).",
        UserWarning,
        stacklevel=3,
    )


def _time_settings(t_final_grid, external_times_grid) -> list[tuple[dict | None, float]]:
    """The distinct ``(external_times, t_final)`` pairs of a sweep grid, in
    sorted order: ``external_times`` is ``None`` when nothing is pinned."""
    keys = list(external_times_grid or {})
    combos = list(itertools.product(*(external_times_grid[k] for k in keys)))
    distinct = sorted(
        {
            (tuple(sorted(zip(keys, combo))), float(t_f))
            for t_f in t_final_grid
            for combo in combos
        }
    )
    return [(dict(pinned) or None, t_f) for pinned, t_f in distinct]


def _refuse_outside(times, lo, hi, late_text, early_text) -> None:
    """Refuse ``(name, time)`` pairs outside ``[lo, hi]``, those past ``hi``
    first; each text has one ``{}`` for the times."""
    outside = {k: v for k, v in times if _outside_table(float(v), lo, hi)}
    late = {k: v for k, v in outside.items() if float(v) > float(hi)}
    if late:
        raise ValueError(late_text.format(late))
    if outside:
        raise ValueError(early_text.format(outside))


def _guard_table_times(cache, times, label) -> None:
    """Refuse ``(name, time)`` pairs outside the table's ``[t_min, t_max]``.

    A cache with only a time table is left to its accessors: ``C_value`` goes
    to direct quadrature past the table, which is correct, and the batch
    accessors refuse.
    """
    t_range = getattr(cache, "_c_table_range", None)
    if not t_range or not _cache_has_spatial_table(cache):
        return
    t_min, t_max = t_range
    _refuse_outside(
        times,
        t_min,
        t_max,
        f"{label}: time(s) {{}} exceed the propagator table horizon "
        f"t_max={t_max}.  A lazy table would clamp to its edge and a "
        f"full-grid table extrapolate, either way a plausible but wrong "
        f"value; rebuild the propagators with a larger t_max.",
        f"{label}: time(s) {{}} precede the propagator table start "
        f"t_min={t_min}.  The table would extrapolate below it; use times "
        f"at or after the system's t_min.",
    )


def _guard_rate_times(cache, times, label) -> None:
    """Refuse ``(name, time)`` pairs outside the spline behind R, if R has
    one.  A table bounds every time by ``t_max``, which
    :meth:`System.propagators` keeps inside the spline; without one, as under
    ``c_closed_form_only``, nothing else does."""
    r_time = getattr(getattr(cache, "model", None), "R_time", None)
    t_range = getattr(r_time, "time_range", None)
    if not t_range:
        return
    lo, hi = t_range
    _refuse_outside(
        times,
        lo,
        hi,
        f"{label}: time(s) {{}} are past the cumulative-rate spline behind R, "
        f"which ends at t_max_cache={hi}, and would be extrapolated.  Raise "
        f"t_max_cache (and n_grid_cache with it).",
        f"{label}: time(s) {{}} are below the cumulative-rate spline behind "
        f"R, which starts at t_min_cache={lo}, and would be extrapolated.  "
        f"Use times at or after the system's t_min.",
    )


def _guard_table_positions(cache, positions, label) -> None:
    """Refuse positions past a full spatial grid; see
    :func:`~sft_wick.evaluate._full_grid_limits` for which caches have one."""
    r_max, x_max = _full_grid_limits(cache)
    if r_max is not None:
        for (p, a), (q, b) in itertools.combinations(positions.items(), 2):
            r = _separation(a, b)
            if _outside_table(r, 0.0, r_max):
                raise ValueError(
                    f"{label}: points {shown(p)} and {shown(q)} are {r} apart, past the "
                    f"propagator table limit r_max={r_max}.  The table would "
                    f"extrapolate; rebuild the propagators with a larger "
                    f"r_max, or leave r_max out for a lazy table."
                )
    if x_max is not None:
        for p, a in positions.items():
            if np.any(_outside_table(a, -x_max, x_max)):
                raise ValueError(
                    f"{label}: point {shown(p)} at {shown(a)} is past the propagator "
                    f"table limit x_max={x_max}.  The table would extrapolate; "
                    f"rebuild the propagators with a larger x_max, or leave "
                    f"x_max out for a lazy table."
                )


def _request_reads_R(system, orders, names) -> bool:
    """Whether a request can read R: a response leg among the field ``names``
    of its observable, or an order above 0 in a system with a vertex.

    The diagrams could say more, but ``sft-wick validate`` runs without them
    and must report what the run refuses and nothing else, so both go by
    this rule.  An order that holds no diagram (order 1 of a cubic vertex
    with two legs) therefore counts.
    """
    vertices = (
        system.vertices or system._all_nonlocal_vertices or system.multiplicative_vertices
        or system.km_vertices or system.grouped_vertices
    )
    return system._has_initial_mean or system.field.response_name in names or (
        bool(vertices) and any(order > 0 for order in orders)
    )


def _reads_R(expansion, orders) -> bool:
    """:func:`_request_reads_R` for ``orders`` of ``expansion``."""
    names = {name for (name, _comp, _sp) in expansion.observable_repr or ()}
    return _request_reads_R(expansion.system, orders, names)


def _guard_table_reach(
    expansion, propagators, positions, t_final, ext_times, reads_R, label
) -> None:
    """Refuse a point that names a time or position outside its tables.

    :meth:`~sft_wick.evaluate.PropagatorCache.C_at_batch` and the R callable
    refuse a read, and only a read.  This check goes by the request, which
    names the problem and stops a sweep before its first point, so it can
    refuse a time nothing reaches: a pinned psi later than its phi, or an
    integrated point that a pinned point caps.  ``t_final`` counts only when
    a point is left free: with every external pinned it is not read.  A point
    left out of ``positions`` is not checked: it sits at the default
    coordinate unless it shares a group with a point that has a position, and
    only the lookup can tell.

    ``Propagators`` exposes only build/cache/homogeneity/is_lazy, so the
    limits come from the cache itself.
    """
    cache = getattr(propagators, "cache", None)
    points = {str(sp) for (_name, _comp, sp) in expansion.observable_repr or ()}
    times = list((ext_times or {}).items())
    if not points <= {str(k) for k in ext_times or ()}:
        times.append(("t_final", t_final))
    _guard_table_times(cache, times, label)
    if reads_R:
        _guard_rate_times(cache, times, label)
    located = {k: v for k, v in (positions or {}).items() if str(k) in points}
    _guard_table_positions(cache, located, label)


def _guard_single_site(expansion, diagram_terms, positions) -> None:
    """Refuse external points at different positions that a diagram of a
    multiplicative-noise system joins through response propagators.

    R carries ``δ(n − n')``, so the points of one R-connected group share a
    position.  A group holds two external points only through a vertex with
    two ψ legs (or an external ψ), and a :class:`MultiplicativeImpulse`
    brings such vertices.  They are local: they describe one SDE per point,
    and say nothing about how the noise at two points is correlated.

    ``evaluate.py::_require_one_position_per_group`` refuses the same
    spelling for any system at the L0 entry points, so this is not the only
    thing standing between the user and the arbitrary pick; it fires first
    and says what the local vertices do not describe, which the general
    message cannot.
    """
    from .specs import MultiplicativeImpulse

    if not positions or not isinstance(
        expansion.system.noise.sigma2, MultiplicativeImpulse
    ):
        return
    for dt in diagram_terms:
        spatial = dt.analyze_spatial()
        pair = _conflicting_group_positions(
            spatial, _external_positions(spatial, positions)
        )
        if pair is None:
            continue
        p, q = pair
        raise ValueError(
            f"Expansion.evaluate: the external points '{p}' and '{q}' are at "
            f"different positions ({shown(positions[p])} and "
            f"{shown(positions[q])}), and a chain of response propagators "
            f"joins them in a diagram of this system.  A MultiplicativeImpulse "
            f"lowers to local vertices, so it describes one SDE per spatial "
            f"point; the value at two positions would depend on how the noise "
            f"at different points is correlated, which those vertices do not "
            f"describe.  Put the external points at one position (distinct "
            f"labels and distinct external_times are fine)."
        )


def _position_names(points, positions) -> tuple[list, list]:
    """``(unknown, missing)``: the names of ``positions`` that are no point
    of the observable, and the points it leaves out, each sorted."""
    unknown = sorted(str(k) for k in positions if k not in points)
    return unknown, sorted(set(points) - set(positions))


def _left_free(diagram, point, positions) -> bool:
    """Whether no external point of ``point``'s R-connected group in
    ``diagram`` has a position, so that ``point`` sits at the default
    coordinate."""
    spatial = diagram.analyze_spatial()
    for group in spatial.direction_groups:
        if point in group:
            return not set(group) & set(_external_positions(spatial, positions))
    return True


def _guard_point_names(expansion, propagators, diagram_terms, positions, label):
    """Refuse positions that leave a point at the default coordinate 0 next to
    what reads as a request for another.

    A misspelt or omitted name used to put the intended point at 0 and return
    the value for the wrong separation.  What stays: a name the observable
    does not use, next to a position for every point; no position at all, or
    every position at 0, where the left-out point sits with the others; a
    point whose R-connected group holds a point with a position, in every
    selected diagram; and a cache without spatial structure, unless a callable
    coupling reads the coordinate.
    """
    for _name, _comp, point in expansion.observable_repr or ():
        if positions and point not in positions:
            break
    else:
        return
    points = {str(sp) for (_name, _comp, sp) in expansion.observable_repr}
    unknown, missing = _position_names(points, positions)
    if not unknown and all(not np.any(v) for v in positions.values()):
        return
    system = expansion.system
    if not _cache_has_spatial_table(getattr(propagators, "cache", None)) and not any(
        callable(v.coupling)
        for v in (*system.vertices, *system.nonlocal_vertices, *system.km_vertices, *system.grouped_vertices)
    ):
        return
    free = [
        p for p in missing if any(_left_free(dt, p, positions) for dt in diagram_terms)
    ]
    if free:
        also = (
            f"  It also names {unknown}, which the observable does not."
            if unknown
            else ""
        )
        raise ValueError(
            f"{label}: no position for {free}, which the observable names.  A "
            f"point left out would sit at the default coordinate 0 and the "
            f"value would be the one for that separation; give every point a "
            f"position.{also}"
        )


def _position_pairs(axes) -> Iterator[tuple]:
    """The position pairs at which a diagram can read C on a grid of
    external positions: every position of one point with every position of
    another, in both orders, then every position with itself.

    ``axes`` holds one list of positions per external point.  Every point a
    C propagator ends at shares its position with an external point (the
    response propagators that lead from a vertex to an external point carry
    ``δ(n − n')``), so these are all the pairs.  Two positions of one point
    never meet in one grid point and are not paired.  The pairs are yielded
    one at a time: a sweep of two long axes has too many to hold.
    """
    axes = [list(axis) for axis in axes]
    for first, second in itertools.combinations(axes, 2):
        for a, b in itertools.product(first, second):
            yield a, b
            yield b, a
    for axis in axes:
        for a in axis:
            yield a, a


def _latest_time_read(expansion, t_finals, pinned_axes) -> float | None:
    """The latest external time a call reads: among the pinned ones, and
    ``t_final`` when a point is left free (the rule of
    :func:`_guard_table_reach`)."""
    points = {str(sp) for (_name, _comp, sp) in expansion.observable_repr or ()}
    times = [float(t) for axis in (pinned_axes or {}).values() for t in axis]
    if not points <= {str(k) for k in pinned_axes or ()}:
        times.extend(float(t) for t in t_finals)
    return max(times, default=None)


def _guard_diagonal_c(expansion, propagators, axes, t_hi, label) -> None:
    """Refuse ``diag_C`` when the noise of the system mixes components at
    the positions this call reads.

    :meth:`System.expand` and :meth:`System.propagators` probe a callable
    κ² or σ² at scalar positions and at times that do not depend on the
    call, and a kernel that raises there is let through.  The positions and
    the latest time ``t_hi`` are known here, so both kernels are read again
    at the pairs :func:`_position_pairs` yields from them, once per call:
    a sweep reads its whole grid before the first point and tells each
    point's ``evaluate`` not to.

    Two flags drop the off-diagonal entries of C, and either is enough: the
    one the expansion was built with (:attr:`Expansion.diag_C`), which
    merges the two indices of every C propagator, and ``model.diag_C`` of
    the propagator cache, whose lookups return ``C_aa``.  The kernels read
    are those of the cache's model, for the kinds the system declares as
    callables (:meth:`System._position_kernels`): a spectral cache holds a
    κ² of its own, a multiple of the identity, and the system's is not read
    for it.  A closed
    form of C is not read: under ``diag_C`` its diagonal is what every
    lookup takes.  A kernel that raises at a position counts as unknown
    there, as in the probes of :class:`System`, and is not refused.
    """
    from .system import _diag_c_refusal_at
    from ._tabulated_covariance import TabulatedC

    cache = getattr(propagators, "cache", None)
    model = getattr(cache, "model", None)
    c_fn = getattr(cache, "c_value_fn", None)
    if type(c_fn) is TabulatedC:
        c_fn._check_components(
            expansion.diag_C or getattr(model, "diag_C", False),
            bool(expansion._line_diagonals and expansion._line_diagonals[3]),
        )
        return
    flagged = [
        name
        for name, on in (
            ("set in System.expand", expansion.diag_C),
            ("set on the propagator tables", getattr(model, "diag_C", False)),
        )
        if on
    ]
    system = expansion.system
    if not flagged or t_hi is None or not system._position_kernels(model):
        return  # no flag, no time read, or no kernel to read
    located = {str(k): list(v) for k, v in (axes or {}).items()}
    points = dict.fromkeys(str(sp) for (_n, _c, sp) in expansion.observable_repr or ())
    hit = system._noise_offdiagonal_at(
        # A point left out sits at the default coordinate 0.
        _position_pairs([located.get(p, [0.0]) for p in points]),
        t_hi,
        model,
    )
    if hit is not None:
        raise ValueError(_diag_c_refusal_at(hit, label, " and ".join(flagged)))


@dataclass(frozen=True)
class _PreparedSweepPoint:
    """Static bindings for one component tuple, owned by one sweep call."""

    tasks: tuple
    coupling_values: dict
    integrands: tuple
    cross_counts: tuple


@dataclass(frozen=True)
class Expansion(ExpansionDrawing):
    """Result of :meth:`System.expand`.  Opaque to construct; use the
    accessors below.

    Attributes:
        system: the :class:`System` this expansion was built from.
        dts_by_order: ``{order: [DiagramTerm, ...]}``.
        orders: tuple of computed orders (sorted).
        observable_repr: hashable description of the observable.
        raw_result: the underlying :class:`PerturbativeResult`
            (advanced users).
        target: The diagram selection (see :meth:`System.expand`).
        diag_C: the ``diag_C`` flag :meth:`System.expand` built the diagrams
            with, or ``None`` when it is not recorded (an expansion pickled
            before the field existed).  :meth:`evaluate` and :meth:`sweep`
            read it to refuse a C with off-diagonal entries at their
            positions.
    """

    system: Any  # sft_wick.workflow.System (forward decl avoids cycle)
    dts_by_order: Mapping[int, list]
    orders: tuple
    observable_repr: tuple
    raw_result: Any
    # Default also applies when loading pre-target pickled expansions.
    target: str = "moment"
    # Likewise for expansions pickled before the flag was recorded.
    diag_C: bool | None = None
    _vertex_aliases: dict[str, str | None] | None = None
    _line_diagonals: tuple[bool, bool, bool, bool] | None = None

    def covariance(self, left, right, propagators, **kwargs):
        """Sampling covariance of two windowed physical moment estimators."""
        from sft_wick.uq.estimators import estimator_covariance

        return estimator_covariance(self, left, right, propagators, **kwargs)

    @property
    def certificate(self) -> Any:
        """The :class:`~sft_wick.CountCertificate` of
        ``System.expand(certify=True)``, read from :attr:`raw_result`, or
        ``None``.  An expansion read from a cache entry carries the
        certificate of the run that wrote the entry.  After
        :func:`dataclasses.replace` of ``dts_by_order`` it still describes
        ``raw_result``. A ``max_noise_power`` selection preserves the
        certificate of the expansion before selection."""
        return getattr(self.raw_result, "certificate", None)

    # --------------------------------------------------------------- #
    # Inspection
    # --------------------------------------------------------------- #

    def diagrams(self, order: int) -> list:
        """All :class:`DiagramTerm` objects at this order."""
        return list(self.dts_by_order[order])

    def amputated_terms(self, order: int):
        """Open both external response lines of this order's self-energy diagrams."""
        from ..ext.amputation import amputate

        if self.target not in ("self_energy", "skeleton"):
            raise ValueError("amputated_terms requires a self_energy or skeleton expansion")
        return tuple(amputate(term, self.observable_repr) for term in self.diagrams(order))

    def self_energy(self, grid, *, order=None, response=None, covariance=None, n_gauss=8,
                    propagators=None, backend="ordered"):
        """Evaluate one order's amputated kernels and local delta coefficients on a time grid."""
        from ..ext.self_energy import expansion_grid
        return expansion_grid(self, grid, order=order, response=response, covariance=covariance,
                              n_gauss=n_gauss, propagators=propagators, backend=backend)

    def summary(self) -> dict[int, dict[str, int]]:
        """Per-order count, plus a ``vertex_type`` histogram."""
        out: dict[int, dict[str, int]] = {}
        for o in self.orders:
            dts = self.dts_by_order[o]
            vtypes: dict[str, int] = defaultdict(int)
            ncross: dict[int, int] = defaultdict(int)
            for dt in dts:
                vtypes[self._vertex_type_label(dt)] += 1
                ncross[count_cross_group_c(dt)] += 1
            out[o] = {
                "n_diagrams": len(dts),
                "by_vertex_type": dict(vtypes),
                "by_n_cross_C": dict(ncross),
            }
        return out

    def by_vertex_type(self, order: int) -> dict[str, list]:
        """Group this order's diagrams by vertex composition label.

        Label format: the concatenation of the *unique sorted*
        coupling-symbol names appearing in the diagram's
        ``coupling_sum``.  E.g.:

        - A diagram using only the local ``F`` vertex → ``"F"``.
        - Order-2 diagram mixing local ``F`` and non-local ``K``
          (demo2 FK channel) → ``"FK"``.
        - Pure-``K`` diagram → ``"K"``.

        The label is a *set* of vertex types, not a multiset, matching
        demo2's classification convention.
        """
        groups: dict[str, list] = defaultdict(list)
        for dt in self.dts_by_order[order]:
            groups[self._vertex_type_label(dt)].append(dt)
        return dict(groups)

    def latex(self, order: int) -> str:
        """Concatenated LaTeX of every diagram at this order."""
        parts = []
        for dt in self.dts_by_order[order]:
            parts.append(dt.to_latex())
        return r"\; + \;".join(parts) if parts else "0"

    # --------------------------------------------------------------- #
    # Numerical evaluation
    # --------------------------------------------------------------- #

    def evaluate(
        self,
        propagators,
        *,
        positions: dict[str, Any],
        t_final: float,
        component_pair: tuple | None = None,
        orders: int | Iterable[int] | None = None,
        vertex_types: str | Iterable[str] | None = None,
        integrate_over: Any = None,
        functionals: Mapping[str, ExternalFunctional] | None = None,
        method: str = "qmc_vectorized",
        n_samples: int = 2**13,
        seed: int | None = 42,
        n_jobs: int = 1,
        n_gauss: int | Literal["auto"] | RateGradedGL = 8,
        external_times: dict[str, float] | None = None,
        _progress_tick: Any = None,
        _prepared: _PreparedSweepPoint | None = None,
        gl_chunk_size: int | None = DEFAULT_GL_CHUNK_SIZE,
        qmc_coupling_chunk_size: int | None = None,
        qmc_replicas: int | None = None,
        qmc_heavy_tail: bool = False,
        gl_error: bool | Literal["enhanced"] = False,
        gl_tol: float | None = None,
        propagator_cache_bytes: int | None = None,
        propagator_cache_contract: str | None = None,
        contraction_backend: str = "ordered",
        contraction_max_bytes: int = DEFAULT_CONTRACTION_MAX_BYTES,
        _lookup_cache: Any = None,
        _guard_response: bool = True,
        _guard_diagonal: bool = True,
    ):
        """Integrate the expansion at a single ``(positions, t_final,
        component_pair)`` point.  Returns a :class:`Result`.

        Args:
            propagators: :class:`Propagators` from
                :meth:`System.propagators`.
            positions: ``{spatial_arg: x_value}`` mapping, e.g.
                ``{"x": 0.0, "y": 0.5}``.  Give every point of the
                observable a position: ``ValueError`` if a point is left out
                while another sits away from 0 or a name is not a point of
                the observable, unless the point shares an R-connected group
                with a located point in every selected diagram, or the cache
                has no spatial structure and no vertex has a callable
                coupling, which reads the positions.  With no entry, or every
                entry at 0, a point left out sits at 0.  ``ValueError`` too
                when ``diag_C=True`` is set on the expansion or on the
                propagators and a callable κ² or σ² shows an off-diagonal
                component entry at a pair of these positions, at one of
                the time pairs read inside the window from ``t_min`` to the
                latest time of the call (in most windows 12 pairs, 22 in
                one longer than 4.1); a kernel that raises there is not
                refused, a mixing between the time pairs read is not seen,
                and a position that is not a real number, a real array, or
                a list or tuple of them is not read.
            t_final: upper time bound for external-time integration
                (``lambda_f``).  ``ValueError`` if a time read is outside
                the propagator table or a position past its full spatial
                grid; see :ref:`table-limits`.
            component_pair: component indices of the observable, one
                per operator in order: ``(a, b)`` for
                ``<phi_a(x) phi_b(y)>``, ``(a, b, c)`` for a 3-point
                observable.  ``None`` (default) is ``(0, ..., 0)``.  A
                tuple of the wrong length, or with an index outside
                ``0..N-1``, raises ``ValueError``, and so does a tuple
                that gives two operators sharing one component letter
                (``<phi_a(x) phi_a(y)>``) two different indices.  It must
                be ``None`` with read-outs.
            orders: subset of the expansion's orders, as one integer or a
                list of them; ``None`` uses all.  An order the expansion
                does not hold, an empty list, and a boolean, string or
                float raise.  A selected order at which the expansion holds
                no diagram is listed in ``by_order`` as 0.0.
            vertex_types: the vertex-composition labels to include, as one
                string (``"FK"``) or any other iterable of strings (a
                list, a set, a NumPy array); labels match
                :meth:`by_vertex_type` keys.  ``None`` ⇒ all.  A label no
                diagram at the selected orders carries raises
                ``ValueError`` naming the labels present, so a misspelt
                label cannot drop its channel.  Under the connected target
                a label such a diagram could carry (sorted names of at most
                that many of the system's vertices) is accepted instead,
                and its coefficient is the computed zero.  Useful for
                computing a single channel, or for
                skipping channels that require a bespoke
                integrator (e.g. non-local K whose coupling is
                spacetime-dependent; see demo2).
            integrate_over: Controls which **external** points have
                their time integrated.

                - ``None`` (default, the **physics observable**): all
                  externals held fixed at ``t_final``.  Matches the
                  equal-time correlator ``⟨φ(t_f) · φ(t_f)⟩`` that
                  is compared to MC data and demo notebooks.
                - ``"all"``: all externals integrated over
                  ``[t_min, t_final]``, the time-integrated moment
                  ``⟨∫φ(t)dt · ∫φ(t')dt'⟩``.  Natural e.g. for
                  weak-lensing line-of-sight integrals.
                - Iterable of external-point names: mixed, where those
                  listed are integrated, others fixed.  E.g.
                  ``{"x"}`` for a source integrated along the line
                  of sight × a detector field at ``t_final``.

            functionals: ``{point: ExternalFunctional}``.  A leg with a
                :class:`~sft_wick.workflow.TimeWeight` is integrated over its
                own time with that weight, and every other leg stays at its
                fixed time.  It replaces ``integrate_over``.  With a
                :class:`~sft_wick.workflow.Readout` on every operator, one
                coefficient per component, the value is
                ``sum_a prod_i c_i[a_i] G_a``; operators may then not share a
                component letter when the field has several components, and
                the result has ``component_pair=()`` and ``readout`` set.
                ``method='exact'``, ``RateGradedGL`` and
                ``gl_error='enhanced'`` are refused, and ``n_gauss='auto'``
                with read-outs.  The calling process builds the coefficients
                of all diagrams and component tuples first, so ``n_jobs``
                does not speed up that step.
            method: Time integrator. Vectorized QMC is the default for high
                dimensions. Gauss-Legendre integrates smooth, low-dimensional
                pieces between time-coincidence planes. Adaptive nquad is
                available for small dimensions and scalar QMC for comparison.
                See :ref:`integrator-choice` for costs and worked examples.
            n_samples, seed: forwarded to the integrator (QMC only).
            qmc_replicas: Use independent scrambled Sobol runs to estimate
                standard error. The total budget stays ``n_samples``, and
                each replica must get a power-of-two share. ``None`` uses
                the existing single scramble and batch-means estimator.
            qmc_heavy_tail: Diagnose sample concentration with independent
                scrambles. A flagged diagram keeps its estimate and reports
                an unavailable standard error.
            n_gauss: Nodes per dimension for fixed Gauss-Legendre quadrature.
                A RateGradedGL value requests the optional rate-graded fixed
                rule for native static diagonal responses.
                With ``"auto"``, each diagram selects and checks its own order.
            gl_tol: Relative integration tolerance in auto mode (default
                ``1e-4``). The result reports each diagram's estimated absolute
                error and the node counts used and checked.
            gl_error: Report the absolute difference to the same integral
                with four more nodes per dimension. The estimate retains
                the requested ``n_gauss`` resolution. With ``"enhanced"``,
                add an interlaced-rule residual estimate and the arithmetic
                budget. The original difference is reported in ``gl_delta``.
            gl_chunk_size: positive maximum GL nodes per batch (default
                4096), or ``None`` for the eager grid at any size.  A grid of
                at most this many nodes is the eager grid; a larger one is
                evaluated in blocks, which bounds temporary batch memory and
                keeps every quadrature node and causal/kink piece. Used only
                by ``method='gauss_legendre'``.
            qmc_coupling_chunk_size: optional positive dynamic coupling batch
                bound for vectorized QMC. Raw callbacks must be sample-separable
                with stable dtype and trailing shape. ``None`` keeps the full
                batch. R/C and final statistics remain whole; see
                :doc:`/user_guide/workflow` for memory and callback limits.
        """
        from .result import Result, _enhanced_gl_error, _gl_difference, _replica_standard_error
        from sft_wick.evaluate import (
            _execution_options,
            _read_integrate_over_once,
            _validate_gl_error,
            _validate_qmc_replicas,
        )

        self.system._check_initial_mean_method(method)
        qmc_replicas = _validate_qmc_replicas(qmc_replicas, n_samples, method)
        qmc_heavy_tail = _validate_qmc_heavy_tail(qmc_heavy_tail, qmc_replicas)
        gl_error = _validate_gl_error(gl_error, method, n_gauss)
        n_gauss = resolve_gl_order(n_gauss, method, gl_tol, report_orders=True)
        replica_options = {}
        if qmc_replicas is not None:
            if seed is not None and (
                isinstance(seed, (bool, np.bool_))
                or not isinstance(seed, (int, np.integer)) or seed < 0
            ):
                raise ValueError("RQMC seed must be a nonnegative integer or None.")
            parent = np.random.SeedSequence(seed)
            seed = int(parent.entropy)
            replica_options["_replica_seeds"] = tuple(
                int(child.generate_state(1, dtype=np.uint64)[0])
                for child in parent.spawn(qmc_replicas)
            )
            if qmc_heavy_tail:
                replica_options["_diagnose_tail"] = True

        execution = _execution_options(
            propagator_cache_bytes,
            propagator_cache_contract,
            contraction_backend,
            contraction_max_bytes,
        )
        # The guard reads it before the integrators do.
        integrate_over = _read_integrate_over_once(integrate_over)
        weights = readouts = children = None
        if functionals is not None:
            from ..ext._weighted_legs import PreparedChildren

            points = [point for _, _, point in self.observable_repr]
            if type(_prepared) is PreparedChildren:  # only a sweep makes it
                if any(self.dts_by_order[o][i] is not dt for o, i, _, dt in _prepared.tasks):
                    raise ValueError("Expansion.evaluate: the prepared integrands belong to "
                                     "another expansion.")
                children = _prepared
            weights = leg_weights(
                functionals, points, "Expansion.evaluate", t_min=float(self.system.t_min),
                t_final=t_final, integrate_over=integrate_over, external_times=external_times,
                method=method, n_gauss=n_gauss, gl_error=gl_error,
                prepared=None if children else _prepared,
            )
            readouts = leg_readouts(
                functionals, points, [letter for _, letter, _ in self.observable_repr],
                self.system._observable_components, component_pair, "Expansion.evaluate",
            )
            integrate_over = tuple(weights)

        # Collect tasks (diagram_term + metadata) up-front, in stable order,
        # then dispatch the whole batch to ``integrate_diagrams`` which handles
        # the sequential vs joblib loky path internally (n_jobs=1 stays serial,
        # bit-identical to the pre-refactor loop).
        if _prepared is None:
            orders_list, _vtype_filter, tasks = self._selection(
                orders, vertex_types, "Expansion.evaluate"
            )
        else:
            orders_list = self._orders_list(orders, "Expansion.evaluate")
            tasks = _prepared.tasks
        coupling_values = (
            self.system.build_coupling_values()
            if _prepared is None
            else _prepared.coupling_values
        )
        component_pair = _component_tuple(
            component_pair,
            self.observable_repr,
            self.system._observable_components,
            "Expansion.evaluate",
        )
        fi = _component_indices(component_pair, self.observable_repr)

        diagram_terms = [task[3] for task in tasks]

        from sft_wick.evaluate import integrate_diagrams

        # A cache built outside `System.propagators()` (see
        # `propagators_from_cache`) carries no record of which system it was
        # meant for.  An UNDER-counted one silently returns a wrong number
        # rather than failing, so check here, where both counts are known.
        _cache_model = getattr(getattr(propagators, "cache", None), "model", None)
        _cache_n = getattr(_cache_model, "n_components", None)
        if _cache_n is not None and int(_cache_n) != int(self.system.n_components):
            raise ValueError(
                f"the propagator cache has n_components={_cache_n} but the "
                f"expansion's system has {self.system.n_components}.  A "
                f"mismatched cache does not fail on its own -- it silently "
                f"returns a wrong number."
            )

        # Every time integral starts at the system's t_min, from which the
        # propagators were built.  Up to 0.4.2 t_min was not passed on and
        # the integrals started at 0.
        t_min = float(self.system.t_min)
        _cache_t_min = getattr(_cache_model, "t_min", None)
        if _cache_t_min is not None and float(_cache_t_min) != t_min:
            raise ValueError(
                f"the propagator cache was built with t_min={_cache_t_min} "
                f"but the expansion's system has t_min={t_min}."
            )

        if _guard_response:
            _guard_external_times(
                self,
                [(external_times, t_final)],
                integrate_over,
                t_min,
                "Expansion.evaluate",
            )
        _guard_point_names(
            self, propagators, diagram_terms, positions, "Expansion.evaluate"
        )
        _guard_table_reach(
            self,
            propagators,
            positions,
            t_final,
            external_times,
            _reads_R(self, orders_list),
            "Expansion.evaluate",
        )
        _guard_single_site(self, diagram_terms, positions)
        if _guard_diagonal:
            _guard_diagonal_c(
                self,
                propagators,
                {k: [v] for k, v in (positions or {}).items()},
                _latest_time_read(
                    self, [t_final], {k: [v] for k, v in (external_times or {}).items()}
                ),
                "Expansion.evaluate",
            )

        if isinstance(n_gauss, _AutoGL):
            gl_error = "auto"
        integrands = None if _prepared is None else _prepared.integrands
        exact_zero = weights is not None and (
            readouts == () or any(leg.is_zero for leg in weights.values()))
        if weights is not None:
            from ..ext._weighted_legs import weighted_integrands

            integrands = weighted_integrands(
                diagram_terms, coupling_values, fi, weights,
                contraction_backend, contraction_max_bytes, readouts, children,
            )
        _total, details = integrate_diagrams(
            diagram_terms,
            coupling_values=coupling_values,
            lambda_f=t_final,
            t_min=t_min,
            cache=propagators.cache if _lookup_cache is None else _lookup_cache,
            **execution,
            method=method,
            n_samples=n_samples,
            seed=seed,
            fixed_indices=fi,
            n_jobs=n_jobs,
            positions=positions,
            integrate_over=integrate_over,
            n_gauss=n_gauss,
            external_times=external_times,
            progress_tick=_progress_tick,
            _prepared_integrands=integrands,
            gl_chunk_size=gl_chunk_size,
            **replica_options,
            **({"_gl_error": gl_error} if gl_error else {}),
            **(
                {}
                if qmc_coupling_chunk_size is None
                else {"qmc_coupling_chunk_size": qmc_coupling_chunk_size}
            ),
        )

        per_diagram = []
        qmc_diagnostics = {}
        per_order: dict[int, float] = defaultdict(float)
        per_vtype: dict[str, float] = defaultdict(float)
        total = 0.0
        # Zero is a computed coefficient at an order no diagram reaches.
        per_order.update({order: 0.0 for order in self._zero_orders(orders_list)})
        for task_idx, ((order, i, vtype, dt), integrated) in enumerate(
            zip(tasks, details)
        ):
            n_cross_C = (
                count_cross_group_c(dt)
                if _prepared is None
                else _prepared.cross_counts[task_idx]
            )
            if qmc_replicas is None:
                val, detail = integrated
                if gl_error == "auto":
                    err = detail.error
                elif gl_error == "enhanced":
                    estimate = _enhanced_gl_error((({"value": val}, detail),))
                    err = estimate.error
                else:
                    err = _gl_difference(val, detail) if gl_error else detail
            else:
                val = mean(integrated.values)
                err = math.nan if integrated.heavy_tail else _replica_standard_error(
                    integrated.values
                )
                if integrated.diagnostics is not None:
                    qmc_diagnostics[(order, i)] = integrated.diagnostics._asdict()
            if exact_zero:
                val, err = 0.0, 0.0  # whatever the integrator made of no samples
            row = _diagram_row(order, i, vtype, n_cross_C, val, err)
            if qmc_replicas is not None:
                row["error_kind"] = "heavy_tail" if integrated.heavy_tail else "rqmc"
            elif gl_error == "auto":
                row.update(error_kind="gl_auto", n_gauss_used=detail.used,
                           n_gauss_checked=detail.checked)
            elif gl_error == "enhanced":
                row["error_kind"] = "gl_estimate"
                row["gl_delta"] = estimate.delta
            elif gl_error:
                row["error_kind"] = "gl_delta"
            if exact_zero and "error_kind" in row:
                row["error_kind"] = "exact_zero"
            per_diagram.append(row)
            per_order[order] += val
            per_vtype[vtype] += val
            total += val

        return Result(
            total=total,
            by_order=dict(per_order),
            by_vertex_type=dict(per_vtype),
            per_diagram=per_diagram,
            positions=dict(positions),
            t_final=t_final,
            component_pair=() if readouts is not None else tuple(component_pair),
            n_samples=n_samples,
            seed=seed,
            qmc_replicas=qmc_replicas,
            qmc_diagnostics=qmc_diagnostics,
            gl_error=gl_error,
            _replica_rows=(
                tuple((row, detail.values) for row, detail in zip(per_diagram, details))
                if qmc_replicas is not None else ()
            ),
            _refinement_rows=(
                tuple((row, detail[1]) for row, detail in zip(per_diagram, details))
                if gl_error else ()
            ),
            readout=None if readouts is None else {
                point: functionals[point].readout.coefficients for point in points
            },
        )

    def sweep(
        self,
        propagators,
        *,
        positions_grid: dict[str, list],
        t_final_grid: list,
        external_times_grid: dict[str, list] | None = None,
        component_pairs: Iterable[tuple] | None = None,
        component_tuples: Iterable[tuple] | None = None,
        orders: int | Iterable[int] | None = None,
        vertex_types: str | Iterable[str] | None = None,
        integrate_over: Any = None,
        functionals: Mapping[str, ExternalFunctional] | None = None,
        method: str = "qmc_vectorized",
        n_samples: int = 2**13,
        seed: int | None = 42,
        n_jobs: int = 1,
        evaluate_n_jobs: int = 1,
        n_gauss: int | Literal["auto"] | RateGradedGL = 8,
        progress: Any = None,
        reuse_integrands: bool = False,
        gl_chunk_size: int | None = DEFAULT_GL_CHUNK_SIZE,
        qmc_coupling_chunk_size: int | None = None,
        qmc_replicas: int | None = None,
        qmc_heavy_tail: bool = False,
        gl_error: bool | Literal["enhanced"] = False,
        gl_tol: float | None = None,
        propagator_cache_bytes: int | None = None,
        propagator_cache_contract: str | None = None,
        contraction_backend: str = "ordered",
        contraction_max_bytes: int = DEFAULT_CONTRACTION_MAX_BYTES,
        executor: Literal["loky", "threads"] = "loky",
    ):
        """Cartesian-product sweep over positions, t_final, external
        times and component tuples.

        Args:
            positions_grid: ``{spatial_arg: [list of values]}``.
                Each key's list is swept independently; result is the
                full Cartesian product.  E.g.
                ``{"x": [0.0], "y": [0.0, 0.5, 1.0]}``.  A point left out
                is refused as in :meth:`evaluate`, and so is ``diag_C`` on
                a κ² or σ² that shows a mixing of components at a pair of
                these positions that one grid point holds, or at one of
                them with itself.  They are read once for the whole grid,
                at the time pairs of :meth:`evaluate` for the latest time
                on the grid.
            t_final_grid: list of upper time bounds.  Also the default time
                for any external point not named in ``external_times_grid``.
            external_times_grid: ``{point: [times]}`` pinning external points
                at UNEQUAL times, swept as a further Cartesian axis (same
                shape as ``positions_grid``).  Required for two-time
                observables: with every external at one time, Θ kills the R
                joining them and any observable carrying a response leg is
                identically 0.  Each named point adds a ``t_<point>`` column
                to the result rows.  Omit to pin every external that
                ``integrate_over`` does not sweep at ``t_final``, which
                reproduces the pre-existing rows exactly.  Every grid
                point is checked against the propagator table before the
                first is integrated; see :ref:`table-limits`.
            component_pairs: the older name of ``component_tuples``,
                kept for 2-point observables; give one or the other.
            component_tuples: list of component-index tuples, one index
                per observable operator in order: ``(a, b, c)`` for
                ``<phi_a(x) phi_b(y) phi_c(z)>``.  The tuples are a
                further Cartesian axis, and each fills the component
                columns of the result rows, named by position: ``a``,
                ``b``, ``c``, ... whatever index letters the observable
                uses (a 2-point sweep keeps its ``a``, ``b`` columns).
                ``None`` for both arguments sweeps the single tuple
                ``(0, ..., 0)``.  A tuple of the wrong length, an index
                outside ``0..N-1``, a repeated tuple, or a tuple giving two
                operators that share a component letter two different
                indices raises ``ValueError``.
            orders, vertex_types: optional filters with the same semantics
                as in :meth:`evaluate`; only diagrams of these orders whose
                :meth:`_vertex_type_label` lies in the label set are
                integrated.  ``None`` ⇒ all orders and channels.  Both are
                checked before any grid point is integrated.  A selected
                order at which the expansion holds no diagram gets one row
                per grid point with ``value`` 0 and null diagram columns
                (under the connected target, every selected order no
                selected diagram reaches).
            functionals: as in :meth:`evaluate`, checked once for the whole
                grid.  A weight function needs ``TimeWeight(t_final='any')``
                when the grid has several ``t_final``; a number allows that
                one end time only.
                With read-outs there is no component axis:
                ``component_pairs`` and ``component_tuples`` must be None,
                the rows have no component columns, and the result has
                ``component_keys=()`` and ``readout`` set.
                ``executor='threads'`` is refused.
            n_jobs: parallelise over Cartesian-product grid points
                (``positions × t_final × external times × component
                tuples``).
                ``1`` (default) preserves the original sequential
                behaviour, bit-identical when seed is fixed.
                ``-1`` uses all available CPU cores.
            executor: ``'loky'`` uses the process executor. ``'threads'``
                requires a free-threaded Python with the GIL disabled and
                native, non-lazy translational propagators with static couplings. A
                shared propagator lookup cache is not supported in this mode.
            evaluate_n_jobs: parallelise over diagrams **inside** each
                grid point's :meth:`evaluate` call.  Mutually
                exclusive with ``n_jobs > 1`` (nested loky pools are
                not supported); the dispatcher raises if both are
                set.  Use ``n_jobs > 1`` when the sweep grid is
                large; use ``evaluate_n_jobs > 1`` when each grid
                point has many diagrams (typical at orders >= 2).
            method, n_samples, seed, n_gauss: integrator knobs;
                see :meth:`evaluate` for the recommendation matrix
                and :doc:`/user_guide/workflow` "Choosing an
                integrator".  ``'gauss_legendre'`` with ``n_gauss=8``
                is the right default for ``d ≤ 5`` smooth integrands
                (exponential convergence, deterministic, no seed).
            progress: progress-bar setting (``True`` / ``False`` /
                ``(desc, done, total)`` callable / ``None`` = inherit
                from the environment).  One bar spans every grid
                point × diagram; it advances per diagram on the serial
                path and per grid point under ``n_jobs > 1``.  See
                :mod:`sft_wick.progress`.  Never affects results.
            reuse_integrands: opt in to preparing static coupling tensors
                and spatial analysis once per component tuple for this sweep.
                Dynamic couplings use the ordinary preparation path.  Bindings
                are discarded on return; later sweeps observe updated tensors.
                Trades memory for reduced preparation time, including under
                either supported joblib parallelism mode.  Default ``False``.
            gl_chunk_size: positive GL batch bound (default 4096) or
                ``None``, with the same semantics as in :meth:`evaluate`.
                Each worker has its own batch arrays; the total memory
                depends on worker count.
            qmc_coupling_chunk_size: optional dynamic coupling batch bound,
                with the same contract as in :meth:`evaluate`. Each worker
                has its own arrays; this does not bound total process memory.
            qmc_replicas: Independent scrambles under the same contract as in
                :meth:`evaluate`. The parent seed is shared across grid points
                and recorded on the result when this mode is selected.
            qmc_heavy_tail: Refuse standard errors where the sample
                concentration diagnostic flags a contributing diagram.
            gl_error: Report the Gauss-Legendre convergence difference
                with the same meaning as in :meth:`evaluate`.

        Returns:
            :class:`SweepResult` with a pandas-friendly tidy table.
        """
        from sft_wick.evaluate import (
            _execution_options, _read_integrate_over_once, _validate_gl_error,
        )

        self.system._check_initial_mean_method(method)
        qmc_heavy_tail = _validate_qmc_heavy_tail(qmc_heavy_tail, qmc_replicas)
        gl_error = _validate_gl_error(gl_error, method, n_gauss)
        n_gauss = resolve_gl_order(n_gauss, method, gl_tol, report_orders=True)
        execution = _execution_options(
            propagator_cache_bytes,
            propagator_cache_contract,
            contraction_backend,
            contraction_max_bytes,
        )
        from sft_wick.progress import progress as _progress_scope

        with _progress_scope(progress):
            return self._sweep(
                propagators,
                **execution,
                positions_grid=positions_grid,
                t_final_grid=t_final_grid,
                external_times_grid=external_times_grid,
                component_pairs=component_pairs,
                component_tuples=component_tuples,
                orders=orders,
                vertex_types=vertex_types,
                # The guard and every grid point read it.
                integrate_over=_read_integrate_over_once(integrate_over),
                **({} if functionals is None else {"functionals": functionals}),
                method=method,
                n_samples=n_samples,
                seed=seed,
                n_jobs=n_jobs,
                evaluate_n_jobs=evaluate_n_jobs,
                **({"executor": executor} if executor != "loky" else {}),
                n_gauss=n_gauss,
                reuse_integrands=reuse_integrands,
                gl_chunk_size=gl_chunk_size,
                qmc_coupling_chunk_size=qmc_coupling_chunk_size,
                **({} if qmc_replicas is None else {"qmc_replicas": qmc_replicas}),
                **({"qmc_heavy_tail": True} if qmc_heavy_tail else {}),
                **({"gl_error": gl_error} if gl_error else {}),
            )

    def _sweep(
        self,
        propagators,
        *,
        positions_grid,
        t_final_grid,
        external_times_grid,
        component_pairs,
        component_tuples,
        orders,
        vertex_types,
        integrate_over,
        method,
        n_samples,
        seed,
        n_jobs,
        evaluate_n_jobs,
        n_gauss,
        reuse_integrands,
        gl_chunk_size,
        qmc_coupling_chunk_size=None,
        qmc_replicas=None,
        qmc_heavy_tail=False,
        gl_error=False,
        propagator_cache_bytes: int | None = None,
        propagator_cache_contract: str | None = None,
        contraction_backend: str = "ordered",
        contraction_max_bytes: int = DEFAULT_CONTRACTION_MAX_BYTES,
        executor: str = "loky",
        functionals=None,
    ):
        from sft_wick.evaluate import _execution_options, _propagator_scope

        if executor not in SWEEP_EXECUTORS:
            raise ValueError(f"sweep executor must be 'loky' or 'threads'; got {shown(executor)}")
        if functionals is not None and executor == "threads":
            raise NotImplementedError("Expansion.sweep: functionals does not support "
                                      "executor='threads'.")
        if executor == "threads":
            _check_threaded_sweep(self.system, propagators, propagator_cache_bytes)

        execution = _execution_options(
            propagator_cache_bytes,
            propagator_cache_contract,
            contraction_backend,
            contraction_max_bytes,
        )
        with _propagator_scope(
            propagators.cache, propagator_cache_bytes, propagator_cache_contract
        ) as lookup:
            return self._sweep_dispatch(
                propagators,
                _lookup_cache=None if lookup is propagators.cache else lookup,
                _execution=execution,
                positions_grid=positions_grid,
                t_final_grid=t_final_grid,
                external_times_grid=external_times_grid,
                component_pairs=component_pairs,
                component_tuples=component_tuples,
                orders=orders,
                vertex_types=vertex_types,
                integrate_over=integrate_over,
                **({} if functionals is None else {"functionals": functionals}),
                method=method,
                n_samples=n_samples,
                seed=seed,
                n_jobs=n_jobs,
                evaluate_n_jobs=evaluate_n_jobs,
                **({"executor": executor} if executor != "loky" else {}),
                n_gauss=n_gauss,
                reuse_integrands=reuse_integrands,
                gl_chunk_size=gl_chunk_size,
                qmc_coupling_chunk_size=qmc_coupling_chunk_size,
                **({} if qmc_replicas is None else {"qmc_replicas": qmc_replicas}),
                **({"qmc_heavy_tail": True} if qmc_heavy_tail else {}),
                **({"gl_error": gl_error} if gl_error else {}),
            )

    def _sweep_dispatch(
        self,
        propagators,
        *,
        positions_grid,
        t_final_grid,
        external_times_grid,
        component_pairs,
        component_tuples,
        orders,
        vertex_types,
        integrate_over,
        method,
        n_samples,
        seed,
        n_jobs,
        evaluate_n_jobs,
        n_gauss,
        reuse_integrands,
        gl_chunk_size,
        qmc_coupling_chunk_size=None,
        qmc_replicas=None,
        qmc_heavy_tail=False,
        gl_error=False,
        _lookup_cache=None,
        _execution=None,
        executor="loky",
        functionals=None,
    ):
        from .result import SweepResult
        from sft_wick.evaluate import (
            _validate_gl_chunk_size,
            _validate_qmc_coupling_chunk_size,
            _validate_qmc_replicas,
        )

        gl_chunk_size = _validate_gl_chunk_size(gl_chunk_size)
        qmc_coupling_chunk_size = _validate_qmc_coupling_chunk_size(
            qmc_coupling_chunk_size
        )
        qmc_replicas = _validate_qmc_replicas(qmc_replicas, n_samples, method)
        if qmc_replicas is not None and seed is None:
            seed = int(np.random.SeedSequence().entropy)

        if nested_jobs(evaluate_n_jobs, n_jobs):
            raise ValueError(
                "Specify exactly one of {n_jobs, evaluate_n_jobs} > 1; "
                "nested joblib loky pools are not supported."
            )
        if not isinstance(reuse_integrands, (bool, np.bool_)):
            raise TypeError("reuse_integrands must be a boolean.")

        # The diagrams each grid point integrates, checked before the grid.
        orders_list, vtype_filter, tasks = self._selection(
            orders, vertex_types, "Expansion.sweep"
        )
        zero_orders = self._zero_orders(orders_list)

        pos_keys = list(positions_grid.keys())
        pos_values = [positions_grid[k] for k in pos_keys]

        # The component axis: one index per observable operator, so a 3- or
        # 4-point observable sweeps triples or quadruples.  Up to 0.4.x the
        # grid loop unpacked every entry as a pair.
        comp_tuples = _resolve_component_tuples(
            component_pairs,
            component_tuples,
            self.observable_repr,
            self.system._observable_components,
            "Expansion.sweep",
        )
        comp_cols = component_columns(len(self.observable_repr))

        # ``external_times_grid`` mirrors ``positions_grid``: one list per
        # external point, swept as a further Cartesian axis.  This is what
        # makes two-time observables (R(t, t') and C(t, t'), the DMFT order
        # parameters) reachable declaratively; with every external pinned at
        # a single ``t_final``, Theta kills the R joining them and any
        # observable carrying an external response leg is identically 0.
        et_keys = list(external_times_grid.keys()) if external_times_grid else []
        et_values = [external_times_grid[k] for k in et_keys]
        if any(not v for v in et_values):
            raise ValueError(
                f"external_times_grid has an empty list for "
                f"{[k for k, v in zip(et_keys, et_values) if not v]}; the "
                f"Cartesian product would be empty and the sweep would return "
                f"no rows."
            )
        # A value listed twice on one axis puts the same grid point in the
        # sweep twice, and `totals()` then adds the two copies together; an
        # empty axis gives no rows.
        _check_axis("t_final_grid", t_final_grid)
        for k, v in zip(pos_keys, pos_values):
            _check_axis(f"positions_grid[{shown(k)}]", v)
        for k, v in zip(et_keys, et_values):
            _check_axis(f"external_times_grid[{shown(k)}]", v)
        legs = readouts = None
        zero = False
        if functionals is not None:
            points = [point for _, _, point in self.observable_repr]
            legs, readouts, zero = sweep_functionals(
                functionals, points, [letter for _, letter, _ in self.observable_repr],
                self.system._observable_components, t_final_grid=t_final_grid,
                component_pairs=component_pairs, component_tuples=component_tuples,
                label="Expansion.sweep", t_min=float(self.system.t_min),
                integrate_over=integrate_over, external_times=external_times_grid,
                method=method, n_gauss=n_gauss, gl_error=gl_error,
            )
            if readouts is not None:
                comp_tuples, comp_cols = [None], ()

        _check_sweep_columns(
            pos_keys, et_keys, comp_cols, qmc_replicas=qmc_replicas,
            gl_error="auto" if isinstance(n_gauss, _AutoGL) else gl_error,
        )

        # Flatten the Cartesian product to a list of grid-point tasks.
        reads_R = _reads_R(self, orders_list)
        grid_tasks: list[tuple[dict, Any, dict, tuple]] = []
        for pos_tuple in itertools.product(*pos_values):
            positions = dict(zip(pos_keys, pos_tuple))
            _guard_point_names(
                self, propagators, [t[3] for t in tasks], positions, "Expansion.sweep"
            )
            for t_f in t_final_grid:
                for et_tuple in (itertools.product(*et_values) if et_keys else [()]):
                    ext_times = dict(zip(et_keys, et_tuple)) or None
                    _guard_table_reach(
                        self,
                        propagators,
                        positions,
                        t_f,
                        ext_times,
                        reads_R,
                        "Expansion.sweep",
                    )
                    for comp in comp_tuples:
                        grid_tasks.append((positions, t_f, ext_times, comp))

        # One reading of the noise for the whole grid, before the first point;
        # each point's ``evaluate`` is told not to repeat it.
        _guard_diagonal_c(
            self,
            propagators,
            positions_grid,
            _latest_time_read(self, t_final_grid, external_times_grid),
            "Expansion.sweep",
        )

        # Warn once for the whole grid rather than once per grid point, which
        # would bury the message; each point's ``evaluate`` is told not to.
        _guard_external_times(
            self,
            _time_settings(t_final_grid, external_times_grid),
            integrate_over if legs is None else legs,
            float(self.system.t_min),
            "Expansion.sweep",
        )

        # A spatially structureless cache returns the same C at every
        # separation, so a positions sweep yields a column of identical
        # numbers beside a varying position column.  That is correct for a
        # disorder-averaged single-site cache such as ``spectral_cache`` and a
        # silent mistake for anyone who expected a separation dependence.
        #
        # The question is "does this SWEEP cover more than one distinct
        # configuration of external positions", which is knowable only here,
        # from the grid.  Asking it per grid point instead (does this one
        # point put its two externals at different places?) gets both halves
        # wrong: it says nothing about a sweep over a single position key, and
        # it fires on every ordinary single-separation ``evaluate(x != y)``.
        _configs = {
            tuple(
                sorted(
                    (k, tuple(np.atleast_1d(v).ravel().tolist())) for k, v in _p.items()
                )
            )
            for _p, _t, _e, _c in grid_tasks
        }
        if len(_configs) > 1 and not _cache_has_spatial_table(
            getattr(propagators, "cache", None)
        ):
            warnings.warn(
                f"Expansion.sweep: the propagator cache has no spatial "
                f"structure, so C is the same at every separation -- the "
                f"{len(_configs)} position configurations in this sweep will "
                f"all give identical values, apart from what a callable "
                f"coupling reads from its legs.  That is expected for a "
                f"disorder-averaged (single-site) cache such as "
                f"`spectral_cache`; it is a mistake if you expected a "
                f"separation dependence.",
                UserWarning,
                stacklevel=2,
            )

        # Diagrams per grid point, for the progress bar's total.
        n_diag = len(tasks)
        parallel = not sweep_runs_serially(n_jobs, len(grid_tasks))
        threaded = parallel and executor == "threads"
        prepared = (
            self._prepare_sweep(
                tasks,
                comp_tuples,
                **(
                    {}
                    if (_execution or {}).get("contraction_backend") != "factorized"
                    else {
                        "contraction_backend": "factorized",
                        "contraction_max_bytes": (_execution or {}).get(
                            "contraction_max_bytes", DEFAULT_CONTRACTION_MAX_BYTES
                        ),
                    }
                ),
            )
            if (reuse_integrands or threaded) and functionals is None
            else self._prepare_weighted_sweep(tasks, comp_tuples, readouts, _execution)
            if reuse_integrands and not zero
            else {}
        )

        def _eval_grid_point(task, tick=None):
            positions, t_f, ext_times, comp = task
            res = self.evaluate(
                propagators,
                **(_execution or {}),
                **({} if _lookup_cache is None else {"_lookup_cache": _lookup_cache}),
                positions=positions,
                t_final=t_f,
                external_times=ext_times,
                component_pair=comp,
                orders=orders_list,
                vertex_types=vtype_filter,
                integrate_over=integrate_over,
                method=method,
                n_samples=n_samples,
                seed=seed,
                n_jobs=evaluate_n_jobs,
                n_gauss=n_gauss,
                _progress_tick=tick,
                _prepared=prepared.get(comp),
                **({} if functionals is None else {"functionals": functionals}),
                _guard_response=False,
                _guard_diagonal=False,
                gl_chunk_size=gl_chunk_size,
                **({} if qmc_replicas is None else {"qmc_replicas": qmc_replicas}),
                **({"qmc_heavy_tail": True} if qmc_heavy_tail else {}),
                **({"gl_error": gl_error} if gl_error else {}),
                **(
                    {}
                    if qmc_coupling_chunk_size is None
                    else {"qmc_coupling_chunk_size": qmc_coupling_chunk_size}
                ),
            )
            if executor == "threads":
                _require_gil_disabled()
            return positions, t_f, ext_times, comp, res

        evaluate_point = _eval_grid_point
        if threaded and method == "gauss_legendre":
            from sft_wick._core.closed_forms import ClosedFormC
            from ._sweep_temporal import _SweepTimeFactors

            model = propagators.cache.c_value_fn
            if (
                type(model) is ClosedFormC
                and model.temporal_kind == "exponential"
                and model.sigma2 is None
            ):
                evaluate_point = partial(_SweepTimeFactors(model).run, _eval_grid_point)

        from sft_wick.progress import progress_bar

        desc = f"sweep ({len(grid_tasks)} grid points x {n_diag} diagrams)"
        with progress_bar(len(grid_tasks) * n_diag, desc, unit="diagram") as tick:
            if not parallel:
                # Sequential: bit-identical to the pre-refactor nested loops.
                results = [_eval_grid_point(t, tick) for t in grid_tasks]
            else:
                from joblib import Parallel, delayed

                backend = "threading" if threaded else "loky"
                gen = Parallel(n_jobs=n_jobs, backend=backend, return_as="generator")(
                    delayed(evaluate_point)(t) for t in grid_tasks
                )
                results = []
                for r in gen:
                    results.append(r)
                    tick(n_diag)

        if isinstance(n_gauss, _AutoGL):
            gl_error = "auto"
        rows = []
        replica_values = []
        fine_values = []
        if gl_error == "enhanced":
            from sft_wick._gl_error import _GLRefinement

            empty_refinement = _GLRefinement(0.0, 0.0, 0.0, 0.0)
        else:
            empty_refinement = 0.0
        for positions, t_f, ext_times, comp, res in results:
            # Hashable normalisation: d-dim vector positions arrive as
            # ``list`` or ``np.ndarray``; pandas ``groupby`` (used in
            # :meth:`SweepResult.totals`) factorises group keys via a
            # hash table, which rejects list-typed cells with
            # ``TypeError: unhashable type: 'list'``.  Coerce here so
            # downstream aggregation works for both scalar and d-dim
            # positions.
            hashable_positions = {
                k: _hashable_position(v) for k, v in positions.items()
            }
            # One column per observable operator, named by position.
            comp_fields = dict(zip(comp_cols, comp or ()))
            point_rows = list(res.per_diagram)
            present_orders = {row["order"] for row in point_rows}
            # Grid/order placeholders record exact zero coefficients; null
            # diagram metadata means they are not physical diagrams.
            point_rows.extend(
                _diagram_row(order, None, None, None, 0.0, 0.0)
                for order in zero_orders
                if order not in present_orders
            )
            if qmc_replicas is not None:
                replica_values.extend(values for _, values in res._replica_rows)
                for row in point_rows[len(res.per_diagram):]:
                    row["error_kind"] = "exact_zero"
                    replica_values.append((0.0,) * qmc_replicas)
            elif gl_error:
                fine_values.extend(value for _, value in res._refinement_rows)
                for row in point_rows[len(res.per_diagram):]:
                    row["error_kind"] = "exact_zero"
                    if gl_error == "auto":
                        row.update(n_gauss_used=0, n_gauss_checked=0)
                    if gl_error == "enhanced":
                        row["gl_delta"] = 0.0
                    fine_values.append(empty_refinement)
            for pd_row in point_rows:
                rows.append(
                    {
                        **hashable_positions,
                        "t_final": t_f,
                        # ``t_<point>`` rather than the bare name, which is
                        # already taken by that point's spatial position.
                        **{f"t_{k}": (ext_times or {}).get(k) for k in et_keys},
                        **comp_fields,
                        **pd_row,
                    }
                )
        return SweepResult(
            rows=rows,
            position_keys=tuple(pos_keys),
            external_time_keys=tuple(f"t_{k}" for k in et_keys),
            component_keys=comp_cols,
            qmc_replicas=qmc_replicas,
            gl_error=gl_error,
            seed=seed if qmc_replicas is not None else None,
            _replica_rows=tuple(zip(rows, replica_values)),
            _refinement_rows=tuple(zip(rows, fine_values)),
            _method=method,
            _vertex_degrees={
                (order, diagram_index): _vertex_degree(diagram.coupling_sum, self._vertex_aliases)
                for order, diagram_index, _, diagram in tasks
            },
            readout=None if readouts is None else {
                point: functionals[point].readout.coefficients for point in points
            },
        )

    # --------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------- #

    def _orders_list(self, orders, label):
        """The selected orders as a sorted list; every one must be an order
        of this expansion (it used to end in ``KeyError``)."""
        selected = _order_selection(orders, f"{label}: orders")
        if selected is None:
            return list(self.orders)
        refuse_absent_orders(selected, self.orders, label)
        return list(selected)

    def _zero_orders(self, orders_list):
        """The selected orders reported as a computed zero when no selected
        diagram reaches them: every one under the connected target, and
        under the moment target those at which the expansion holds no
        diagram (an odd order of a theory with only cubic vertices).

        ``evaluate`` lists them in ``by_order`` and ``sweep`` adds a zero
        row for each, so a sweep that selects only such orders has rows.
        A moment-target sweep of them used to return no row, and
        :meth:`SweepResult.totals` then raised ``KeyError`` after the
        propagators and the sweep had run.
        """
        if self.target != "moment":
            return list(orders_list)
        return [order for order in orders_list if not self.dts_by_order[order]]

    def _selection(self, orders, vertex_types, label):
        """``(orders_list, vtype_filter, tasks)`` for an ``orders`` /
        ``vertex_types`` selection, checked before anything is integrated."""
        orders_list = self._orders_list(orders, label)
        vtype_filter = _vertex_type_selection(vertex_types, f"{label}: vertex_types")
        tasks = self._evaluation_tasks(orders_list, vtype_filter, label)
        return orders_list, vtype_filter, tasks

    def _evaluation_tasks(self, orders, vtype_filter, label="Expansion.evaluate"):
        """``(order, i, label, diagram)`` for each selected diagram.

        Under the moment target, a requested vertex type that no diagram at
        these orders carries raises ``ValueError``.  It used to select
        nothing, so ``evaluate`` returned 0 for it and a sweep that selected
        nothing else failed in ``totals()``; next to other labels a
        misspelt one dropped its channel without a message.

        The connected target reports an order with no selected diagram as
        a computed zero (``evaluate`` fills it in, ``sweep`` adds a zero
        row), so there a label is accepted when a diagram at one of these
        orders could carry it: the sorted names of at most that many
        distinct vertices of the system.  A misspelt label, a vertex the
        system lacks, or more names than the order allows still raise.
        """
        tasks = []
        present = set()
        for order in orders:
            for i, dt in enumerate(self.dts_by_order[order]):
                vtype = self._vertex_type_label(dt)
                present.add(vtype)
                if vtype_filter is None or vtype in vtype_filter:
                    tasks.append((order, i, vtype, dt))
        absent = sorted(set(vtype_filter or ()) - present)
        possible = None
        if absent and self.target != "moment":
            possible = self._possible_labels(orders)
            absent = [lbl for lbl in absent if lbl not in possible]
        if absent:
            hint = (
                ""
                if possible is None
                else f"  Under the connected target a label a diagram at "
                f"these orders could carry gives a zero coefficient; those "
                f"labels are {sorted(possible)}."
            )
            raise ValueError(
                f"{label}: no diagram at order(s) {list(orders)} has the "
                f"vertex type(s) {absent}; the vertex types present are "
                f"{sorted(present)}.  A label joins the sorted names of a "
                f"diagram's distinct vertices: two F vertices give 'F', an F "
                f"and a K give 'FK', and an order-0 diagram gives ''.{hint}"
            )
        return tuple(tasks)

    def _possible_labels(self, orders) -> set:
        """Every label a diagram at one of ``orders`` could carry: ``''`` at
        order 0, else the sorted, joined names of at most ``max(orders)``
        distinct vertices (each vertex is one order)."""
        names = sorted(self._original_vertex_names(self.system.build_coupling_values()))
        out = {""} if 0 in orders else set()
        for k in range(1, min(max(orders, default=0), len(names)) + 1):
            out.update(
                vertex_type_label(c) for c in itertools.combinations(names, k)
            )
        return out

    def _prepare_sweep(
        self,
        tasks,
        component_tuples,
        *,
        contraction_backend="ordered",
        contraction_max_bytes=DEFAULT_CONTRACTION_MAX_BYTES,
    ):
        """Bind static diagrams only; no callable results or global cache.

        System specs contain mutable arrays despite their frozen wrappers.
        Reading MSR couplings here on every sweep avoids stale cross-call hits.
        Exact DiagramTerms retain ordered slots, aliases and absorbed R legs.
        """
        from sft_wick.evaluate import _build_execution_integrand

        cv = self.system.build_coupling_values()
        dynamic_names = {name for name, value in cv.items() if callable(value)}
        is_static = [
            not (_collect_symbol_names(dt.coupling_sum) & dynamic_names)
            for _order, _i, _vtype, dt in tasks
        ]
        cross_counts = tuple(count_cross_group_c(dt) for _o, _i, _v, dt in tasks)
        prepared = {}
        for comp in component_tuples:
            fi = _component_indices(comp, self.observable_repr)
            integrands = tuple(
                (
                    _build_execution_integrand(
                        dt, cv, fi, contraction_backend, contraction_max_bytes
                    )
                    if static
                    else None
                )
                for (_o, _i, _v, dt), static in zip(tasks, is_static)
            )
            prepared[comp] = _PreparedSweepPoint(tasks, cv, integrands, cross_counts)
        return prepared

    def _prepare_weighted_sweep(self, tasks, component_tuples, readouts, execution):
        """The children of the static diagrams, once per component tuple or read-out."""
        from ..ext._weighted_legs import PreparedChildren

        cv = self.system.build_coupling_values()
        dynamic = {name for name, value in cv.items() if callable(value)}
        static = [not (_collect_symbol_names(dt.coupling_sum) & dynamic) for *_, dt in tasks]
        counts = tuple(count_cross_group_c(dt) for *_, dt in tasks)
        execution = execution or {}
        return {comp: PreparedChildren.build(
            tasks, cv, counts, static,
            ((_component_indices(comp, self.observable_repr), ()),) if readouts is None
            else readouts, execution.get("contraction_backend", "ordered"),
            execution.get("contraction_max_bytes", DEFAULT_CONTRACTION_MAX_BYTES),
        ) for comp in component_tuples}

    def _original_vertex_names(self, names) -> set[str]:
        aliases = self._vertex_aliases
        if aliases is None:
            return set(names)
        result = {aliases.get(name, name) for name in names}
        result.discard(None)
        return result

    def _vertex_type_label(self, dt) -> str:
        """Extract the sorted unique coupling-symbol names from
        ``dt.coupling_sum`` and join them into a single string
        (matches demo2's convention: ``{'F'}`` → ``"F"``,
        ``{'F', 'K'}`` → ``"FK"``).  :class:`System` refuses vertex
        names for which two sets would get one label (``F``, ``K`` and
        ``FK``), so the label names one set of vertices."""
        return vertex_type_label(
            self._original_vertex_names(_collect_symbol_names(dt.coupling_sum))
        )


# =========================================================================
# Module-level helpers
# =========================================================================


def _vertex_degree(expr, aliases) -> tuple[tuple[str, int], ...] | None:
    """The common named-vertex multidegree of the coupling monomials."""

    def degree(node):
        if isinstance(node, Symbol):
            name = node.name if aliases is None else aliases.get(node.name, node.name)
            return Counter() if name is None else Counter({name: 1})
        if isinstance(node, Product):
            result = Counter()
            for factor in node.factors:
                next_degree = degree(factor)
                if next_degree is None:
                    return None
                result.update(next_degree)
            return result
        if isinstance(node, Sum):
            terms = iter(node.terms)
            common = degree(next(terms, None))
            if common is None or any(degree(term) != common for term in terms):
                return None
            return common
        if isinstance(node, (SumOverIndex, IntegralOver)):
            return degree(node.body)
        return Counter()

    result = degree(expr)
    return None if result is None else tuple(sorted(result.items()))


def count_cross_group_c(dt) -> int:
    """Number of C propagators whose endpoints land in distinct
    direction groups (same helper as
    :class:`tests.test_deductive_numerics.TestSpatialAwareCache` and
    :mod:`examples.demo1.validate_phase5`)."""
    spatial = dt.analyze_spatial()
    n = 0
    for p in dt.propagators:
        if p.kind != "C":
            continue
        d_l = spatial.direction_map[p.spatial_left]
        d_r = spatial.direction_map[p.spatial_right]
        if d_l != d_r:
            n += 1
    return n


def _component_indices(component_pair, observable_repr):
    """Build the ``fixed_indices`` dict for
    :meth:`DiagramTerm.build_integrand` from the observable's
    component-index names.

    For observable ``(phi_a(x), phi_b(y))`` this yields
    ``{"a": component_pair[0], "b": component_pair[1]}``.  For a
    scalar observable (no component indices), returns ``{}``.
    Operators sharing a letter write one entry; :func:`_component_tuple`
    has checked that they were given one index.
    """
    fi: dict[str, int] = {}
    for i, (name, comp, spatial) in enumerate(observable_repr):
        if comp is not None and i < len(component_pair):
            fi[comp] = int(component_pair[i])
    return fi


#: Per-diagram columns of a sweep row (the keys of ``Result.per_diagram``).
_DIAGRAM_COLUMNS = (
    "order",
    "diagram_idx",
    "vertex_type",
    "n_cross_C",
    "value",
    "error",
)


def _diagram_row(*values) -> dict:
    """The per-diagram columns of a sweep row, in their order."""
    return dict(zip(_DIAGRAM_COLUMNS, values))


def nested_jobs(expand_jobs, sweep_jobs) -> bool:
    """Whether two parallel layers would nest: joblib's loky backend has no
    nested process pools."""
    return int(expand_jobs) != 1 and int(sweep_jobs) != 1


class _ThreadedSweepUnavailable(ValueError):
    """The selected workflow cannot run as a threaded sweep."""


def _require_gil_disabled() -> None:
    if getattr(sys, "_is_gil_enabled", lambda: True)():
        raise _ThreadedSweepUnavailable(
            "executor='threads' requires free-threaded Python with the GIL "
            "disabled. Use executor='loky' if an extension such as pynauty "
            "has enabled the GIL."
        )


def _check_threaded_sweep(system, propagators, cache_bytes) -> None:
    from sft_wick.evaluate import PropagatorCache, PropagatorModel
    from ._propagator_identity import (
        _native_translation_model, native_closed_form_identity, native_propagator_identity,
    )
    from .propagators import Propagators

    _require_gil_disabled()
    if cache_bytes:
        raise _ThreadedSweepUnavailable(
            "executor='threads' cannot share propagator_cache_bytes across workers"
        )
    cache = propagators.cache if type(propagators) is Propagators else None
    if (
        type(cache) is not PropagatorCache
        or type(cache.model) is not PropagatorModel
        or not _native_translation_model(cache.model)
        or native_propagator_identity(system) is None
        or native_closed_form_identity(cache.c_value_fn) is None
        or any(callable(value) for value in system.build_coupling_values().values())
        or any(
            name in vars(cache)
            for name, method in vars(PropagatorCache).items()
            if callable(method)
        )
    ):
        raise _ThreadedSweepUnavailable(
            "executor='threads' requires native translational propagators and static couplings"
        )
    if propagators.is_lazy or any(
        value is not None for value in (
            cache._lazy_translation, cache._lazy_rotation, cache._lazy_general,
        )
    ):
        raise _ThreadedSweepUnavailable(
            "executor='threads' requires non-lazy propagators because rounded "
            "spatial keys use the first requested coordinates. Use a full C "
            "table, closed-form C, or executor='loky'."
        )


def sweep_runs_serially(n_jobs, n_points: int) -> bool:
    """Whether a sweep of ``n_points`` grid points runs in this process."""
    return int(n_jobs) == 1 or n_points <= 2


def component_columns(n_operators: int) -> tuple[str, ...]:
    """Sweep-row names of the component columns of an ``n``-operator
    observable: ``a`` for the first operator, ``b`` for the second, and so
    on, whatever index letters the observable itself uses.  A 2-point sweep
    therefore keeps its ``a``, ``b`` columns."""
    letters = string.ascii_lowercase
    if n_operators > len(letters):
        raise ValueError(
            f"an observable of {n_operators} operators needs more component "
            f"columns than the {len(letters)} letters a-z."
        )
    return tuple(letters[:n_operators])


def _observable_text(observable) -> str:
    """``<phi_a(x) phi_b(y)>`` from an observable repr, or from the
    operator strings themselves."""
    parts = []
    for op in observable:
        if isinstance(op, str):
            parts.append(op)
            continue
        name, comp, spatial = op
        if comp is None:
            parts.append(f"{name}({spatial})")
        elif isinstance(comp, str):
            parts.append(f"{name}_{comp}({spatial})")
        else:
            parts.append(f"{name}_{''.join(map(str, comp))}({spatial})")
    return "<" + " ".join(parts) + ">"


def _component_tuple(component, observable, n_components, label):
    """``component`` as a tuple of ints, one per observable operator;
    ``(0, ..., 0)`` for ``None``.

    ``observable`` is the expansion's ``observable_repr`` or the operator
    strings; only its length and its text are used.
    """
    n_ops = len(observable)
    zeros = (0,) * n_ops
    if component is None:
        return zeros
    if isinstance(component, (str, bytes)) or not hasattr(component, "__len__"):
        raise ValueError(
            f"{label}: component tuple {shown(component)} is not a sequence of "
            f"component indices; write e.g. {zeros}."
        )
    entries = tuple(component)
    if len(entries) != n_ops:
        raise ValueError(
            f"{label}: component tuple {shown(entries)} has {len(entries)} "
            f"{'entry' if len(entries) == 1 else 'entries'}, but the "
            f"observable {_observable_text(observable)} has {n_ops} "
            f"{'operator' if n_ops == 1 else 'operators'}; give one "
            f"component index per operator, e.g. {zeros}."
        )
    n = int(n_components)
    for c in entries:
        if isinstance(c, (bool, np.bool_)) or not isinstance(c, numbers.Integral):
            raise ValueError(
                f"{label}: component index {shown(c)} in {shown(entries)} is not "
                f"an integer."
            )
        if not 0 <= int(c) < n:
            raise ValueError(
                f"{label}: component index {int(c)} in {shown(entries)} is outside "
                f"0..{n - 1} (n_components = {n})."
            )
    out = tuple(int(c) for c in entries)
    _require_one_index_per_letter(out, observable, label)
    return out


def _component_letters(observable) -> tuple:
    """The component letter of each operator of ``observable`` (an
    ``observable_repr`` or the operator strings); ``None`` for an operator
    without one, or for a string that does not parse (the parser reports
    it later)."""
    from .system import _OBS_PATTERN

    letters = []
    for op in observable:
        if isinstance(op, str):
            m = _OBS_PATTERN.match(op)
            letters.append(None if m is None else m.group("comp"))
        else:
            letters.append(op[1])
    return tuple(letters)


def _require_one_index_per_letter(component, observable, label) -> None:
    """Refuse a component tuple that gives two operators sharing one
    component letter two different indices.

    The letter names the index, and the integrand reads one value per name
    (:func:`_component_indices`), so the later operator's index used to
    replace the earlier one's: ``<phi_a(x) phi_a(y)>`` asked for ``(0, 1)``
    returned the ``(1, 1)`` value in rows labelled ``a = 0, b = 1``.  A
    shared letter given one index is the same observable as distinct
    letters given that index twice, and stays legal.
    """
    first: dict = {}
    for pos, letter in enumerate(_component_letters(observable)):
        if letter is None:
            continue
        i = first.setdefault(letter, pos)
        if component[i] != component[pos]:
            raise ValueError(
                f"{label}: operators {i + 1} and {pos + 1} of the observable "
                f"{_observable_text(observable)} share the component letter "
                f"{shown(letter)}, so they carry one component index, but the "
                f"component tuple {tuple(component)} gives them "
                f"{component[i]} and {component[pos]}.  Give the operators "
                f"distinct letters to ask for distinct indices."
            )


def vertex_type_label(names: Iterable[str]) -> str:
    """The label of a diagram with vertices ``names``: the sorted distinct
    names, concatenated, and ``''`` at order 0."""
    return "".join(sorted(set(names)))


def _ambiguous_vertex_type_label(names):
    """Two distinct sets of ``names`` that the vertex-type label (the sorted
    names, concatenated; :meth:`Expansion._vertex_type_label`) does not
    tell apart, as sorted tuples, or ``None`` when the label is injective
    on the subsets of ``names``.

    Two such sets read one string as two strictly increasing sequences of
    names.  Dropping the names the two readings share at the start leaves
    two readings of a shorter string that differ in their first name, so
    one first name is a proper prefix of the other.  The search follows
    pairs of partial readings from there; a state is the name each reading
    used last and the text the shorter reading still has to cover, which
    is a suffix of a name, so there are finitely many.
    """
    names = sorted(set(names))
    queue = deque(
        ((u,), (v,), v[len(u):])
        for u in names
        for v in names
        if u != v and v.startswith(u)
    )
    seen = set()
    while queue:
        behind, ahead, rest = queue.popleft()
        state = (behind[-1], ahead[-1], rest)
        if state in seen:
            continue
        seen.add(state)
        for w in names:
            if w <= behind[-1]:
                continue
            if rest.startswith(w):
                if w == rest:
                    return tuple(sorted((behind + (w,), ahead)))
                queue.append((behind + (w,), ahead, rest[len(w):]))
            elif w.startswith(rest):
                queue.append((ahead, behind + (w,), w[len(rest):]))
    return None


def _resolve_component_tuples(
    component_pairs, component_tuples, observable, n_components, label
):
    """The component axis of a sweep, as a list of validated tuples.

    ``component_pairs`` is the older name of ``component_tuples``; ``None``
    for both gives the single tuple ``(0, ..., 0)``.
    """
    if component_pairs is not None and component_tuples is not None:
        raise ValueError(
            f"{label}: pass component_tuples or component_pairs, not both "
            f"(component_pairs is the older name of the same axis)."
        )
    given = component_tuples if component_tuples is not None else component_pairs
    zeros = (0,) * len(observable)
    if given is None:
        return [zeros]
    if isinstance(given, (str, bytes)) or not hasattr(given, "__iter__"):
        raise ValueError(
            f"{label}: the component axis must be a list of component "
            f"tuples, e.g. [{zeros}]; got {shown(given)}."
        )
    given = list(given)
    if not given:
        raise ValueError(
            f"{label}: the component axis is an empty list; the sweep would "
            f"return no rows."
        )
    out: list[tuple[int, ...]] = []
    for comp in given:
        if isinstance(comp, (str, bytes)) or not hasattr(comp, "__len__"):
            raise ValueError(
                f"{label}: the component axis must be a list of component "
                f"tuples, one index per observable operator, e.g. "
                f"[{zeros}]; got the entry {shown(comp)}."
            )
        t = _component_tuple(comp, observable, n_components, label)
        if t in out:
            raise ValueError(
                f"{label}: the component tuple {t} is listed twice; "
                f"totals() would add the repeated rows together."
            )
        out.append(t)
    return out


def refuse_absent_orders(selected, held, label) -> None:
    """Refuse an order of ``selected`` that the expansion does not hold."""
    absent = [o for o in selected if o not in held]
    if absent:
        raise ValueError(
            f"{label}: order(s) {absent} are not in the expansion; it holds "
            f"orders {list(held)}."
        )


def _is_integer(value) -> bool:
    """An integer that is not a boolean (``bool`` is an ``Integral``)."""
    return isinstance(value, numbers.Integral) and not isinstance(
        value, (bool, np.bool_)
    )


def _order_selection(orders, label, required=False):
    """``orders`` as a sorted tuple of distinct ints; ``None`` stays ``None``.

    One integer is one order (``--override sweep.orders=2`` gives one).  A
    boolean, a string, bytes, a float or another scalar raises
    ``TypeError``, and so does a list entry that is not an integer:
    iterating ``"2"`` used to give the order 2, ``b"2"`` the order 50, and
    ``int(2.5)`` gave 2.  An empty selection and a negative order raise
    ``ValueError``.  ``label`` names the argument, e.g. ``"sweep.orders"``;
    ``required`` marks one with no "every order" to fall back on
    (``System.expand``, ``expand.orders``), which changes the advice in that
    message.
    """
    if orders is None:
        return None
    if _is_integer(orders):
        entries = [orders]
    else:
        entries = _order_entries(orders, label, required)
    negative = sorted({int(o) for o in entries if int(o) < 0})
    if negative:
        raise ValueError(
            f"{label}: the orders {shown(negative)} in {shown(orders)} are "
            f"negative; an order counts interaction vertices and starts at 0."
        )
    return tuple(sorted({int(o) for o in entries}))


def _order_entries(orders, label, required):
    """The entries of a non-integer ``orders``, each an integer; see
    :func:`_order_selection`."""
    usage = (
        f"{label} must be an integer order or a list of them, e.g. 2 or "
        f"[0, 2]; got {shown(orders)}."
    )
    if isinstance(
        orders, (str, bytes, collections.abc.Mapping, numbers.Number, np.bool_)
    ):
        raise TypeError(usage)
    try:
        entries = list(orders)
    except TypeError:
        raise TypeError(usage) from None
    for o in entries:
        if not _is_integer(o):
            raise TypeError(
                f"{label}: the order {shown(o)} in {shown(orders)} is not an integer."
            )
    if not entries:
        if required:
            advice = "give at least one order, e.g. 2 or [0, 2]"
        elif label.startswith("sweep."):
            advice = "omit the key or write null for every order of the expansion"
        else:
            advice = "pass None for every order of the expansion"
        raise ValueError(f"{label} is empty, so it selects no order; {advice}.")
    return entries


def _vertex_type_selection(vertex_types, label):
    """``vertex_types`` as a frozenset of labels; ``None`` stays ``None``.

    A single string is one label: ``set("FK")`` used to select ``{"F",
    "K"}``, so ``vertex_types="FK"`` returned the F channel.  Any other
    iterable of strings (a list, tuple or set, a NumPy array such as
    ``df["vertex_type"].unique()``, a pandas ``Index``, a generator) is a
    set of labels.  Bytes, a mapping, a scalar and an entry that is not a
    string raise ``TypeError``, and an empty selection raises
    ``ValueError``.  ``label`` names the argument, e.g.
    ``"sweep.vertex_types"``.
    """
    if vertex_types is None:
        return None
    if isinstance(vertex_types, str):
        return frozenset((str(vertex_types),))
    usage = (
        f"{label} must be a vertex-type label such as 'FK' or a list of "
        f"labels such as ['F', 'FK']; got {shown(vertex_types)}."
    )
    if isinstance(vertex_types, (bytes, bytearray, collections.abc.Mapping)):
        raise TypeError(usage)
    try:
        entries = list(vertex_types)
    except TypeError:  # a scalar, or a 0-d array
        raise TypeError(usage) from None
    for v in entries:
        if not isinstance(v, str):
            raise TypeError(
                f"{label}: the entry {shown(v)} in {shown(vertex_types)} is not a "
                f"vertex-type label (a string such as 'FK')."
            )
    if not entries:
        raise ValueError(
            f"{label} is empty, so it selects no diagram; pass None for "
            f"every diagram."
        )
    return frozenset(str(v) for v in entries)


def _axis_key(value):
    """A hashable stand-in for one value of a sweep axis (a scalar or
    vector position, or a time)."""
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return repr(value)
    return tuple(arr.ravel().tolist()) if arr.ndim else float(arr)


def _axis_problem(values) -> str | None:
    """Why a sweep axis cannot be swept, or ``None``: an empty axis gives no
    rows, and a repeated value the same grid point twice, which ``totals()``
    adds together."""
    values = list(values)
    if not values:
        return (
            "is an empty list; the Cartesian product would be empty and the "
            "sweep would return no rows"
        )
    seen = set()
    for v in values:
        key = _axis_key(v)
        if key in seen:
            return (
                f"lists the value {shown(v)} twice; the sweep would evaluate "
                f"that grid point twice and totals() would add the two copies "
                f"together"
            )
        seen.add(key)
    return None


def _check_axis(name, values) -> None:
    """Refuse an axis :func:`_axis_problem` finds a problem with."""
    problem = _axis_problem(values)
    if problem is not None:
        raise ValueError(f"Expansion.sweep: {name} {problem}.")


def _hashable_position(value):
    """A position as a hashable row cell: a vector (a list, tuple or array
    of ndim >= 1) becomes a tuple, a scalar is kept.  A numpy scalar has a
    ``tolist`` method too, so testing for that method alone turned
    ``np.float64(0.5)`` into ``tuple(0.5)``, which raises."""
    if isinstance(value, (list, tuple)):
        return tuple(value)
    if np.ndim(value) > 0:
        return tuple(np.asarray(value).tolist())
    return value

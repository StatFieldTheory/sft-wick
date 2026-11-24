"""Numerical evaluation pipeline for DiagramTerm objects.

Provides the 4-step workflow:
1. Coupling coefficients: DiagramTerm.evaluate_coupling() (existing)
2. Spatial structure analysis: analyze_spatial()
3. Propagator evaluation: PropagatorModel + PropagatorCache
4. Contraction and integration: DiagramIntegrand
"""

from __future__ import annotations

from collections import OrderedDict
from copy import copy
from dataclasses import dataclass
from contextlib import contextmanager
from functools import cached_property, lru_cache, wraps
from threading import RLock
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, NamedTuple

import hashlib
import inspect
import itertools

import sys
import warnings

import numpy as np

from ._core import contraction as _contraction, gauss_legendre as _gl
from ._core import integrand as _integrand, reality as _reality
if TYPE_CHECKING:
    from .perturbation import DiagramTerm

from ._module_aliases import forward_writes as _forward_writes
from ._core.spatial import (
    _R_MISMATCH as _R_MISMATCH,
    _cache_r_type as _cache_r_type,
    _conflicting_group_positions as _conflicting_group_positions,
    _external_positions as _external_positions,
    _kept_r_propagators as _kept_r_propagators,
    _r_index_mismatch as _r_index_mismatch,
    _require_one_position_per_group as _require_one_position_per_group,
    _retarded as _retarded,
    SpatialStructure as SpatialStructure,
    _alias_representatives as _alias_representatives,
    _topological_sort_times as _topological_sort_times,
    analyze_spatial as analyze_spatial,
)
from ._core.kink_geometry import (
    _applied_cut_bounds as _applied_cut_bounds,
    _constant_bounds as _constant_bounds,
    _cut_bounds as _cut_bounds,
    _kink_candidates as _kink_candidates,
    _kink_constant_cuts as _kink_constant_cuts,
    _kink_orientations as _kink_orientations,
    _kink_pairs as _kink_pairs,
    _later_sets as _later_sets,
    _split_vars as _split_vars,
)
from ._core.reality import (
    _BATCH_REALITY_PROJECT as _BATCH_REALITY_PROJECT,
    _BatchRealityAccumulator as _BatchRealityAccumulator,
    _ISO_C_RTOL as _ISO_C_RTOL,
    _REALITY_FLOOR as _REALITY_FLOOR,
    _REALITY_TOL as _REALITY_TOL,
    _batch_reality_error as _batch_reality_error,
    _batch_reality_sizes as _batch_reality_sizes,
    _departs_relative as _departs_relative,
    _finite_or_raise as _finite_or_raise,
    _isotropic_C as _isotropic_C,
    _real_batch_or_raise as _real_batch_or_raise,
    _real_or_raise as _real_or_raise,
    _residue_negligible as _residue_negligible,
)
from ._core.gauss_legendre import (
    DEFAULT_GL_CHUNK_SIZE as _GL_DEFAULT,
    _gauss_legendre_unit_rule as _gauss_legendre_unit_rule,
    _gl_tensor_blocks as _gl_tensor_blocks,
    _sum_gl_block_totals as _sum_gl_block_totals,
)
from ._core.integrand import DiagramIntegrand as CoreDiagramIntegrand, _integration_t_min
from ._core.kink_geometry import (
    _coupling_kink_candidates as _coupling_kink_candidates,
    _declared, _declares as _declares,
)
from ._cache_accessors import (
    _package_batch_methods,
    _package_c_lookups,
    register_accessors as _register_accessors,
)
from ._shifted_times import (
    ShiftedBounds, ShiftedDomain as ShiftedDomain, delayed_times as delayed_times,
    normalize_lags as normalize_lags,
)
from ._shifted_times import shifted_values as shifted_values
from ._gl_error import _GLRefinement, _GLRoundoff
from ._qmc_diagnostics import (
    _TailDiagnostics,
    _is_heavy_tail,
    _tail_diagnostics,
    _weight_moments,
)
from .expressions import Propagator as Propagator
from .indices import (
    is_literal_component, literal_component as literal_component, pinned_component as pinned_component,
)
from .wick import r_vanishes as r_vanishes
from ._c_table_certificate import (
    CTableAccuracyError,
    measure_table,
    spatial_probes,
    validate_table_rtol,
)
from ._c_tables import (
    _DiagLineSpline,
    _MinLagInterp,
    _MinLagSpline,
    _MinLagTable as _MinLagTable,
    _diag_line_eval,
)
from ._causal_times import (
    _TimeBound as _TimeBound,
    _batch_time_reader as _batch_time_reader,
    _causal_bounds,
    _causal_lower_bound_sources as _causal_lower_bound_sources,
    _causal_reachability as _causal_reachability,
    _causal_times as _causal_times,
    _nquad_ranges,
    _read_only_times,
    _refuse_a_time_loop as _refuse_a_time_loop,
    _resolve_external_times as _resolve_external_times,
    _swept_external_order as _swept_external_order,
)
from ._eval_guards import (
    _full_grid_limits as _full_grid_limits,
    _own_copy,
    _positions_per_sample,
    _qmc_couplings_in_chunks as _qmc_couplings_in_chunks,
    _qmc_std_error as _qmc_std_error,
    _read_integrate_over_once,
    _read_only_view,
    _resolve_integrate_over as _resolve_integrate_over,
    _rotation_cos,
    _select_C_batch as _select_C_batch,
    _unique_time_pairs,
    _unit_vector,
    _validate_gl_chunk_size,
    _validate_gl_error as _validate_gl_error,
    _validate_qmc_coupling_chunk_size,
    _validate_qmc_replicas as _validate_qmc_replicas,
)
from ._propagator_lookup import (
    _PropagatorLookupCache,
    validate_cache_options,
    wrap_propagator_cache,
)
from ._dense_contraction import (
    DEFAULT_CONTRACTION_MAX_BYTES,
    try_static_contraction,
    validate_contraction_options,
)

# ---------------------------------------------------------------------------
# Step 2: Spatial Structure Analysis
# ---------------------------------------------------------------------------


#: ``ValueError`` text for each kind of :func:`_r_index_mismatch`.


#: Accepted ``c_method`` values and homogeneity modes, and the default grid
#: and node count of a C table.  The cache, :class:`Propagators`, the YAML
#: parser and the workflow schema read them from here.
C_METHODS = ("auto", "dblquad", "gauss_legendre")
HOMOGENEITIES = ("translation", "rotation", "general")
DEFAULT_N_GRID_T = 60
DEFAULT_C_N_GAUSS = 20

#: Default maximum number of Gauss-Legendre nodes evaluated per batch.
DEFAULT_GL_CHUNK_SIZE = _GL_DEFAULT

#: Significant digits of a lazy table's key.  A key relative to the value tells
#: small separations apart in any units.
LAZY_KEY_DIGITS = 13


def _closed_form_c(cache: Any) -> Any:
    """The callable that replaces the C quadrature of ``cache``, or ``None``."""
    return getattr(cache, "c_value_fn", None)


def _closed_form_value(value: Any, t1: Any, t2: Any) -> np.ndarray:
    """What a closed-form C returned, as a real array.

    A vectorised closed form called at a scalar time returns a batch of one,
    which loses its leading axis; a length-1 time array keeps it for the
    batched lookups.

    Raises:
        ValueError: for a complex array.  ``np.asarray(z, dtype=float)``
            would drop the imaginary part with only a ComplexWarning.
    """
    arr = np.asarray(value)
    if np.iscomplexobj(arr):
        raise ValueError(
            "a closed-form C must be real; got a complex array.  C is a "
            "covariance of a real field."
        )
    arr = arr.astype(float, copy=False)
    if arr.ndim == 3 and arr.shape[0] == 1 and np.ndim(t1) == 0 and np.ndim(t2) == 0:
        return arr[0]
    return arr


def _declared_c_kink(cache: Any) -> bool | None:
    """What the closed-form C of ``cache``, or else ``cache`` itself, says in
    ``has_diagonal_kink``.  ``None`` when neither says anything."""
    flag = _declared(_closed_form_c(cache), "has_diagonal_kink")
    if flag is None:
        flag = _declared(cache, "has_diagonal_kink")
    return None if flag is None else bool(flag)


def _c_has_diagonal_kink(
    cache: Any,
    times: tuple[float, float] | None = None,
    positions: tuple = (),
) -> bool:
    """Whether ``C(t1, t2)`` has a derivative jump on ``t1 = t2``.

    The first of these that applies decides:

    * a **declaration**: ``has_diagonal_kink`` on a closed-form C
      (``cache.c_value_fn``) or on a cache that computes its own C
      (:class:`~sft_wick.spectral.SpectralPropagatorCache`).  ``False`` is
      trusted as ``True`` is;
    * **white noise**: ``C = ∫_{t_min}^{min(t1, t2)} R σ² R``, whose first
      derivative jumps by ``σ² R`` across the diagonal.  An undeclared
      closed form on such a model is split too: a time-dependent σ² can
      keep the jump to a part of the range the probe does not sample;
    * an **undeclared closed-form C**, which replaces the κ² of the model,
      is probed (:func:`_probe_c_diagonal_kink`) on
      ``times = (t_min, t_max)`` at each ``(x1, x2)`` of ``positions``.
      The integrators pass the range and the points of the diagram
      (:meth:`DiagramIntegrand._c_kink_at`);
    * a **κ² with a ``|Δt|`` cusp** (:func:`_kappa2_kinks_c`), read at each
      ``(x1, x2)`` of ``positions`` as well, since a kernel can be smooth or
      vanish at the origin.

    The quadrature tables interpolate C rather than reproducing it, but the
    kink is in the tabulated values and the split still pays: demo 8
    measured order-2 ``⟨φ_0 φ_1⟩`` on a table at 1.4e-05 / 1.7e-06 (12 / 20
    nodes) with a damped-cosine κ² and 9.5e-07 / 1.5e-07 with the kink
    declared, where QMC sits at 1.9e-07.
    """
    declared = _declared_c_kink(cache)
    if declared is not None:
        return declared
    if _has_white_noise(cache):
        return True
    if _closed_form_c(cache) is not None:
        return _closed_form_c_kinks(cache, times, positions)
    return _kappa2_kinks_c(cache, positions, times)


def _has_white_noise(cache: Any) -> bool:
    """Whether the model of ``cache`` carries a white-noise ``σ²``."""
    return getattr(getattr(cache, "model", None), "sigma2", None) is not None


def _c_kink_is_probed(cache: Any) -> bool:
    """Whether :func:`_c_has_diagonal_kink` reaches the closed-form probe."""
    return (
        _declared_c_kink(cache) is None
        and not _has_white_noise(cache)
        and _closed_form_c(cache) is not None
    )


def _kappa2_kinks_c(
    cache: Any, positions: tuple = (), times: tuple[float, float] | None = None
) -> bool:
    """Whether the model's ``κ²`` leaves a kink on C's time diagonal.

    ``C = ∫∫ R κ² R`` over ``[t_min, t1] × [t_min, t2]``, so
    ``∂²C/∂t1∂t2 = R(t1, t1) κ²(t1, t2) R(t2, t2)``: a kernel smooth away
    from ``λ1 = λ2`` and cusped there (``λ e^{−|Δt|/σ_t}``, a damped cosine
    ``e^{−|Δt|/ℓ} cos(kΔt)``, the exponential-pulse cumulants of demos 3-4)
    puts a jump in C's **third** derivative on ``t1 = t2``, where white
    noise puts one in the first.  A Gaussian kernel, or any kernel
    differentiable at ``Δt = 0``, leaves C smooth and is kept out of the
    split.  A kernel much narrower than the spacing of the nodes is smooth
    only in name: its C reads as kinked to the rule and is not split (see
    :class:`~sft_wick.workflow.specs.GaussianTemporal`).

    The question is the one ``PropagatorCache._kappa2_has_diagonal_cusp``
    already answers for the C quadrature itself: the built-in kernels
    declare ``has_diagonal_cusp``, and any other callable is probed from
    one-sided differences at two step sizes.  This defers to it.  A
    cache with no κ² (a custom cache) answers False.
    """
    if getattr(getattr(cache, "model", None), "kappa2", None) is None:
        return False
    probe = getattr(cache, "_kappa2_has_diagonal_cusp", None)
    if not callable(probe):
        return False
    span = None if times is None else times[1] - times[0]
    try:
        if not positions:
            return bool(probe(span=span))
        return any(probe(pair, span) for pair in positions)
    except Exception:
        return False


#: Where :func:`_probe_c_diagonal_kink` samples ``t1``, as fractions of the
#: range, and its steps in ``t2``, as fractions of the range: a factor 4
#: apart, from a size that resolves the range down to where a ``|Δt|`` cusp
#: of relative size 1e-6 still stands above rounding.  The early times see a
#: cusp that dies out with time-limited noise, the late ones one that sets
#: in late.
_C_KINK_PROBE_TIMES = (0.05, 0.15, 0.37, 0.71, 0.93)
_C_KINK_PROBE_STEPS = tuple(0.02 * 4.0**-k for k in range(12))
#: ``(p, weights on C(t, t + k h), k = -2..2)``: the difference that isolates
#: a jump in the ``p``-th derivative of C across ``h = 0``.  It is ``O(h^p)``
#: on such a jump and ``O(h^(p+1))`` on a smooth function.
_C_KINK_STENCILS = (
    (1, (0.0, 1.0, -2.0, 1.0, 0.0)),
    (2, (-1.0, 2.0, 0.0, -2.0, 1.0)),
    (3, (1.0, -4.0, 6.0, -4.0, 1.0)),
)
#: A rung pair counts as level when the ratio lies in this band; it would be
#: 1 on a jump, 1/4 on a smooth function and above 1 once rounding dominates.
_C_KINK_LEVEL_BAND = (0.6, 1.7)
#: Nodes per piece of the rule in :func:`_cut_moves_c_integral`, and the
#: relative change of the integral that counts: above rounding and above the
#: noise of a C computed by quadrature to the usual tolerances.
_C_CUT_PROBE_NODES = 32
_C_CUT_PROBE_TOL = 1e-10
#: Position pairs remembered per cache by :func:`_closed_form_c_kinks`.
_C_KINK_MEMO_SIZE = 1024


def _closed_form_c_kinks(
    cache: Any, times: tuple[float, float] | None, positions: tuple
) -> bool:
    """:func:`_probe_c_diagonal_kink` over ``positions``, once per range and
    pair of positions on one cache object.  A range and a pair have their own
    answer, because a feature can lie past a shorter range: a sweep pays per
    ``t_final`` and pair, and a sweep with ``n_jobs > 1`` per grid point,
    since each task unpickles its own cache.  A callable that declares
    ``has_diagonal_kink`` is not probed."""
    if times is None:
        t_min = float(getattr(getattr(cache, "model", None), "t_min", 0.0))
        times = (t_min, t_min + 3.0)
    if not positions:
        probe = getattr(cache, "_probe_positions", None)
        positions = (probe() if callable(probe) else (0.0, 0.0),)
    memo = getattr(cache, "_c_kink_memo", None)
    if memo is None or len(memo) >= _C_KINK_MEMO_SIZE:
        memo = cache._c_kink_memo = {}
    for x1, x2 in positions:
        key = (
            float(times[0]),
            float(times[1]),
            np.asarray(x1, dtype=float).tobytes(),
            np.asarray(x2, dtype=float).tobytes(),
        )
        if key not in memo:
            memo[key] = _probe_c_diagonal_kink(cache, times, x1, x2)
        if memo[key]:
            return True
    return False


def _probe_c_diagonal_kink(
    cache: Any, times: tuple[float, float], x1: Any, x2: Any
) -> bool:
    """Numerically decide whether a closed-form C jumps in a derivative of
    order 1, 2 or 3 across ``t1 = t2``.

    Order 1 is a ``|t1 − t2|`` cusp, the white-noise case.  Order 3 is what
    a κ² cusp leaves (:func:`_kappa2_kinks_c`), so a hand-written C of an
    exponential kernel is found too.

    A smooth C that is narrower across the diagonal than a Gauss-Legendre
    rule can resolve integrates like a kinked one, so it counts as well, at
    any width, and so does a value that differs only at ``t1 = t2``
    (:func:`_cut_moves_c_integral`).  So does a C with no feature on the
    diagonal that varies too fast for the probe's nodes:
    ``1 / ((1 + t1)(1 + t2))`` from ``T = 30``, and
    ``0.1 e^{-(t1+t2)} cosh((t1-t2)/2) + 0.01`` from ``T = 155`` to ``579``.
    There the split costs accuracy at a fixed node count.

    The jump test follows :func:`_probe_diagonal_cusp`, which reads the same
    jump off κ² from two steps, but ranges over the steps
    :data:`_C_KINK_PROBE_STEPS`, because a C has no known time scale.  For
    each component and each stencil of :data:`_C_KINK_STENCILS`,
    ``|Δ_p(h)| / h^p`` is level in ``h`` on a jump and falls as ``h`` on a
    smooth function.  An entry has a jump at a time when two consecutive
    ratios are level and no finer rung falls again.  A rung whose
    difference is within rounding of its terms is
    skipped.  One entry must show the jump at two of the times: a C
    computed with noise above rounding gives ratios that are level by
    chance.

    Components are compared one by one, so a weak cusp in one entry is not
    judged against the scale of another.  A C that raises, or returns a
    value that is not finite, is treated as kinked (the safe side, as in
    :func:`_probe_diagonal_cusp`): at the same nodes a split on a C with no
    kink loses little, and one that is missed can lose a lot.

    Limits: a cusp below about 1e-6 of the size of C, relative to C's
    curvature over the range, is not seen.  A pulse of noise narrower than
    about 1e-3 of the range is not seen when it lies between the times, and
    one narrower than about 1e-4 is not seen at all.  A feature that vanishes
    on the diagonal itself is not seen below about 1e-4 of the range.
    """
    t_lo, t_hi = float(times[0]), float(times[1])
    span = t_hi - t_lo
    if not span > 0.0:
        return False
    steps = span * np.asarray(_C_KINK_PROBE_STEPS)
    offsets = np.arange(-2, 3, dtype=float)
    centres = t_lo + span * np.asarray(_C_KINK_PROBE_TIMES)
    t1 = np.repeat(centres, steps.size * offsets.size)
    t2 = t1 + np.tile(np.outer(steps, offsets).ravel(), centres.size)
    try:
        vals = _closed_form_samples(cache, t1, t2, x1, x2)
    except Exception:  # noqa: BLE001 (a user callable; see the docstring)
        return True
    if not np.all(np.isfinite(vals)):
        return True
    vals = vals.reshape(centres.size, steps.size, offsets.size, -1)
    for order, weights in _C_KINK_STENCILS:
        w = np.asarray(weights)
        diff = np.abs(np.einsum("k,abkc->abc", w, vals))
        terms = np.einsum("k,abkc->abc", np.abs(w), np.abs(vals))
        usable = diff > 8.0 * np.finfo(float).eps * terms
        scaled = diff / (steps**order)[None, :, None]
        hits = _level_at_finest_rungs(scaled, usable)
        if np.any(np.sum(hits, axis=0) >= 2):
            return True
    try:
        return _cut_moves_c_integral(cache, t_lo, t_hi, centres, x1, x2)
    except Exception:  # noqa: BLE001 (a user callable; see the docstring)
        return True


def _cut_moves_c_integral(
    cache: Any, t_lo: float, t_hi: float, centres: np.ndarray, x1: Any, x2: Any
) -> bool:
    """Whether a cut at ``s = t`` is worth having in ``∫ C(t, s) ds`` over the
    range, in any entry of C at any time ``t`` of ``centres``.

    The integrators ask this of a many-dimensional integral; here it is put
    to one line through the diagonal.  ``_C_CUT_PROBE_NODES`` nodes on the
    whole range are compared with as many on each side of the cut.  The count
    is twice what an integrator typically spends per piece, so a C that varies
    fast over the range is resolved both ways until it outruns those nodes
    (:func:`_probe_c_diagonal_kink` gives the limits), while a feature on the
    diagonal is resolved only by the cut.  A value that is not finite counts
    as a yes.

    Each time is moved to the nearest node of the whole-range rule.  An
    unsplit tensor rule puts the same nodes on both axes, so some of them lie
    exactly on ``t1 = t2`` and read a feature there at full height, however
    narrow it is, with an error of order ``1 / n`` where the feature has no
    weight in the integral.  The rule of the whole range here does the same,
    and the cut one has no node on the diagonal.
    """
    from numpy.polynomial.legendre import leggauss

    nodes, weights = leggauss(_C_CUT_PROBE_NODES)
    grid = 0.5 * (t_hi + t_lo) + 0.5 * (t_hi - t_lo) * nodes
    centres = grid[np.abs(grid[:, None] - centres).argmin(axis=0)]
    pieces = [(np.full(centres.shape, t_lo), np.full(centres.shape, t_hi))]
    pieces += [(np.full(centres.shape, t_lo), centres)]
    pieces += [(centres, np.full(centres.shape, t_hi))]
    halves = [0.5 * (hi - lo) for lo, hi in pieces]
    s = np.stack(
        [
            0.5 * (hi + lo)[:, None] + half[:, None] * nodes
            for (lo, hi), half in zip(pieces, halves)
        ],
        axis=1,
    )
    t = np.broadcast_to(centres[:, None, None], s.shape)
    vals = _closed_form_samples(cache, t.ravel(), s.ravel(), x1, x2)
    if not np.all(np.isfinite(vals)):
        return True
    vals = vals.reshape(s.shape + (-1,))
    w = np.stack(halves, axis=1)[:, :, None] * weights
    signed = np.einsum("abk,abkc->abc", w, vals)
    sizes = np.einsum("abk,abkc->abc", w, np.abs(vals))
    whole, cut = signed[:, 0], signed[:, 1] + signed[:, 2]
    floor = 8.0 * np.finfo(float).eps * (sizes[:, 0] + sizes[:, 1] + sizes[:, 2])
    return bool(np.any(np.abs(whole - cut) > _C_CUT_PROBE_TOL * np.abs(cut) + floor))


def _level_at_finest_rungs(scaled: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """For ``scaled`` of shape ``(times, rungs, entries)``, coarse to fine:
    whether two consecutive rung ratios are level with no fall after them.
    Returns ``(times, entries)``."""
    both = usable[:, :-1] & usable[:, 1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(both, scaled[:, 1:] / scaled[:, :-1], np.nan)
    lo, hi = _C_KINK_LEVEL_BAND
    level = (ratio > lo) & (ratio < hi)
    falling = ratio <= lo
    # falling_after[:, i] : a ratio finer than rung pair i falls.
    falling_after = np.logical_or.accumulate(falling[:, ::-1], axis=1)[:, ::-1]
    runs = level[:, :-1] & level[:, 1:]
    runs[:, :-1] &= ~falling_after[:, 2:]
    return np.any(runs, axis=1)


def _closed_form_samples(
    cache: Any, t1: np.ndarray, t2: np.ndarray, x1: Any, x2: Any
) -> np.ndarray:
    """``(n, ...)`` values the integrators would read from a closed-form C
    at the times ``(t1[i], t2[i])`` and fixed positions, through whichever
    contract the callable was given (see
    ``PropagatorCache._closed_form_at_batch_diag``)."""
    n = t1.size

    def batched(x: Any) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        return np.tile(arr, (n,) + (1,) * arr.ndim)

    if getattr(cache, "_closed_form_vectorized", False):
        full = np.asarray(
            _C_value_direct_on_copies(cache, batched(x1), t1, batched(x2), t2),
            dtype=float,
        )
    else:
        full = np.stack(
            [
                np.asarray(
                    _C_value_direct_on_copies(cache, x1, float(a), x2, float(b)),
                    dtype=float,
                )
                for a, b in zip(t1, t2)
            ]
        )
    if getattr(cache.model, "diag_C", False) and full.ndim == 3:
        return np.einsum("iaa->ia", full)
    return full


# ---------------------------------------------------------------------------
# Step 3: Propagator Model and Cache
# ---------------------------------------------------------------------------


#: Entries kept in ``PropagatorCache``'s ``C_value`` memo before the oldest is
#: evicted.  It used to be unbounded (described in comments as an LRU while
#: being a plain dict), so a long sweep grew it without limit.
_C_CACHE_MAXSIZE = 65536

#: Two times are treated as ON the C-table diagonal when they differ by no
#: more than this fraction of the table's span (or by rounding of the times).
#: C(t1,t2) has a derivative kink of exactly -sigma2(t) on t1 == t2 (the
#: integral's upper limit is min(t1,t2)), so the substitution error from using
#: the diagonal spline is sigma2 times the tolerance, orders below the table's
#: own accuracy.
_DIAG_TOL = 1e-9
#: Units of rounding of a time that two times of one point can differ by.
_DIAG_ROUNDING = 8.0 * np.finfo(float).eps

#: Tolerances of the ``dblquad`` and ``quad`` rule, under any given in
#: ``quad_opts``.  Relative only, as every other rule: scipy's default
#: ``epsabs=1.49e-8`` stops on the first samples of a small C, so C was not
#: linear in the amplitude of κ², off by a factor 3 at amplitude 1e-9.
_QUAD_TOLERANCES = {"epsabs": 0.0, "epsrel": 1.49e-8}

#: Relative slack on the limits of a C table.  A sampled time or a computed
#: separation can land a few ulps past a limit it equals; this is well above
#: that and far below any distance a table resolves.
_TABLE_EDGE_RTOL = 1e-12


@dataclass(frozen=True)
class PropagatorModel:
    """Physical propagator functions for numerical evaluation.

    The R propagator has the form::

        R_{ab}(n,t; n',t') = δ(n−n') Θ(t−t') R_time(t,t') δ_{ab}   [iso_R]
        R_{ab}(n,t; n',t') = δ(n−n') Θ(t−t') R_time_ab(t,t')        [general]

    The C propagator is computed from R and the 2-point cumulant κ^(2)::

        C_{ab}(n₁,t₁; n₂,t₂) = ∫∫ R_time(t₁,λ') κ_{ab}(n₁,λ'; n₂,λ'')
                                      R_time(t₂,λ'') dλ' dλ''

    Attributes:
        R_time: Callable ``(t_left, t_right) → scalar`` when ``iso_R=True``,
            or ``(t_left, t_right) → (N, N) array`` otherwise.  It need not
            vanish for ``t_left < t_right``: the integrators apply Θ, and C
            is 0 when a time is at or below ``t_min``.
        kappa2: Callable ``(n1, t1, n2, t2) → (N, N) array``.
            The 2-point cumulant.
        n_components: Number of field components.
        iso_R: Whether R is isotropic (proportional to identity).
        diag_C: Whether C is diagonal in component indices.
        t_min: Lower bound for the λ integrals in C computation.
    """

    R_time: Callable
    kappa2: Callable
    n_components: int
    iso_R: bool = True
    diag_C: bool = False
    t_min: float = 0.0
    # Optional white-noise component of the source-field correlation:
    #
    #   κ²(t1, x1; t2, x2) = kappa2_smooth + δ(t1 − t2) · sigma2(x1, t1, x2).
    #
    # ``sigma2`` is called as ``sigma2(n1, t, n2)``, with one time since
    # the δ collapses both, and returns an (N, N) matrix.  When provided,
    # ``C`` picks up an additional 1-D integral
    #
    #   C_white(t1, t2; x1, x2) =
    #       ∫_{t_min}^{min(t1,t2)} R(t1, τ) σ²(x1, τ, x2) R(t2, τ) dτ,
    #
    # evaluated by :meth:`PropagatorCache._C_value_direct` and the
    # :meth:`~PropagatorCache.C_value` dblquad fallback alongside the
    # existing 2-D ``kappa2_smooth`` integral.  All
    # ``precompute_C_table_*`` builders call ``_C_value_direct``, so
    # the white-noise term is automatically absorbed into every
    # homogeneity-mode spline with no caller-side changes.
    sigma2: Callable | None = None
    # Exact propagated covariance of the initial state, separate from the
    # integral of the driving noise and any closed form supplied for it.
    c_initial: Callable | None = None


def _polynomial_weights(x: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Lagrange weights on a short, dimensionless stencil."""
    weights = np.ones((len(x), len(nodes)))
    for k, node in enumerate(nodes):
        for l, other in enumerate(nodes):
            if k != l:
                weights[:, k] *= (x - other) / (node - other)
    return weights


class _MinLagGrid:
    """Physical samples and an auxiliary extension of a min-time/lag table.

    Only the triangle ``s + u <= t_max`` is sampled from the physical
    kernels.  The rectangular spline needs values beyond that triangle;
    these are polynomial continuations of *table values*, not evaluations
    of R, noise or a user C outside its declared domain.

    For each lag, continue the last four in-domain min-time samples.  The
    two shortest nonzero intervals get three extra samples in total, all
    inside the domain, so their continuation remains cubic.  At maximum
    lag the interval has zero length; continue the preceding lag columns
    instead, preserving its single physical node.  Every original physical
    grid node is retained exactly.  Small full grids use the available
    lower-degree stencil at the last column.
    """

    def __init__(self, ts: np.ndarray):
        self.n = n = len(ts)
        if n < 2:
            raise ValueError("C tables require at least two time grid nodes")
        span = float(ts[-1] - ts[0])
        self.points: list[tuple[float, float]] = []
        self.columns: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for j in range(n):
            count = n - j
            indices = list(range(count))
            if count == 2:
                indices.extend((1.0 / 3.0, 2.0 / 3.0))
            elif count == 3:
                indices.append(0.5)
            start = len(self.points)
            for i in indices:
                earlier = float(ts[0] + span * i / (n - 1))
                # i+j <= n-1 by construction.  Clamp only roundoff at
                # the physical upper boundary, never an out-of-domain node.
                later = float(min(ts[-1], ts[0] + span * (i + j) / (n - 1)))
                self.points.append((later, earlier))
            regular = np.arange(start, start + count)
            order = np.argsort(indices)[-4:]
            self.columns.append(
                (regular, start + order, np.asarray(indices, dtype=float)[order])
            )

    def complete(self, values: np.ndarray) -> np.ndarray:
        """Expand ``(physical samples, *spatial)`` to ``(s, u, *spatial)``."""
        n = self.n
        grid = np.empty((n, n) + values.shape[1:], dtype=values.dtype)
        for j, (regular, support, coords) in enumerate(self.columns):
            count = len(regular)
            grid[:count, j] = values[regular]
            if j < n - 1 and count < n:
                weights = _polynomial_weights(np.arange(count, n), coords)
                grid[count:, j] = np.tensordot(weights, values[support], axes=(1, 0))
        start = max(0, n - 5)
        weights = _polynomial_weights(np.array([n - 1]), np.arange(start, n - 1))[0]
        grid[1:, -1] = np.tensordot(grid[1:, start:-1], weights, axes=(1, 0))
        return grid


class _LazyTimeSplineCache:
    """Per-parameter-value 2-D ``(t1, t2)`` spline cache for lazy
    spatial evaluation.

    Backs the lazy mode of :class:`PropagatorCache` for each
    homogeneity symmetry: instead of pre-building an (n+1)-D spline
    over a pre-allocated parameter grid, this cache builds a 2-D
    time spline on demand for each distinct parameter value seen.

    Parameter semantics per mode:

    - ``translation``: key is ``r = |x1 − x2|`` (scalar ≥ 0).
    - ``rotation``: key is ``cos θ = x1·x2 / (|x1| |x2|)`` (scalar
      in ``[-1, 1]``).
    - ``general``: key is ``(x1_tuple, x2_tuple)``, a pair of
      tuples over all x dimensions.

    Memoization key: :func:`_lazy_key_separation` and
    :func:`_lazy_key_value`, so floating-point near-duplicates collapse and
    a key depends on no units.  Two pairs share a table when their
    separations agree to :data:`LAZY_KEY_DIGITS` digits, so a kernel that
    varies on less than 1e-12 of the separation itself is not resolved.
    """

    def __init__(
        self,
        parent: "PropagatorCache",
        t_max: float,
        n_grid_t: int,
        mode: str,
        n_jobs: int = 1,
    ):
        self.parent = parent
        self.t_max = t_max
        self.n_grid_t = n_grid_t
        self.mode = mode
        self.ts = np.linspace(parent.model.t_min, t_max, n_grid_t)
        #: Lag grid for the ``(min(t1,t2), |t1-t2|)`` reparameterisation.
        #: The kink of C is then the ``u = 0`` axis (a grid boundary), not a
        #: diagonal running through the cells.
        self.us = np.linspace(0.0, t_max - parent.model.t_min, n_grid_t)
        self._splines_by_key: dict = {}
        self._certificates: dict = {}
        #: Separable-translation shortcut (see :meth:`_build`): the
        #: ``(L, E)`` grids at zero separation divided by ``κ_x(0)``, built
        #: once and rescaled by ``κ_x(r)`` for every later ``r``.
        self._base_grids: tuple | None = None
        #: Number of times the full quadrature grid was actually built,
        #: exposed so tests and the cost estimator can count table builds.
        self.n_grid_builds: int = 0
        #: Parallel-worker count forwarded to :meth:`_build`.  ``1``
        #: (default) is serial; ``-1`` is all cores via
        #: :mod:`joblib.Parallel` with the ``loky`` backend.  Each
        #: on-demand build for a new parameter value pays a one-time
        #: worker-startup cost (~1 s) before the ``n_grid_t²``
        #: independent ``_C_value_direct`` calls fan out across
        #: cores.
        self.n_jobs = n_jobs

    def get_splines(self, x1_val, x2_val) -> list:
        """Return the list of per-component 2-D splines for this
        (x1, x2) pair.  Builds and memoizes on first call."""
        key = self._make_key(x1_val, x2_val)
        with self.parent._table_lock:
            if key in self._splines_by_key:
                return self._splines_by_key[key]
            parent = self.parent._table_candidate()
            candidate = copy(self)
            candidate.parent = parent
            if self.mode == "translation":
                parent._require_even_separation([(x1_val, x2_val)])
            try:
                splines = candidate._build(x1_val, x2_val)
                certificate = parent._certify_table(
                    self.ts,
                    [(x1_val, x2_val, lambda t1, t2: np.column_stack(
                        [spline(t1, t2, grid=False) for spline in splines]
                    ))],
                )
            finally:
                self.n_grid_builds = candidate.n_grid_builds
            self.parent._publish_table_rules(parent)
            self._base_grids = candidate._base_grids
            if certificate is not None:
                self._certificates[key] = certificate
            self._splines_by_key[key] = splines
            return splines

    def _make_key(self, x1_val, x2_val):
        """Derive the memoization key.  In translation mode the key is the
        separation, in rotation mode the distances of ``x2`` from ``x1`` and
        from its antipode, as unit vectors, which unlike a cosine resolve a
        small angle at both poles, and in general mode both endpoints with
        their separation."""
        if self.mode == "translation":
            # Translation invariance: C depends only on ``||x1 - x2||``.
            # Accept scalar or arbitrary-dimensional vector inputs;
            # the cache shape stays (t1, t2, r) regardless of d.
            return ("r", _lazy_key_separation(x1_val, x2_val))
        if self.mode == "rotation":
            u1, u2 = _unit_vector(x1_val), _unit_vector(x2_val)
            return (
                "angle",
                _lazy_key_separation(u1, u2),
                _lazy_key_separation(u1, -u2),
            )
        # general: keep both endpoints
        a = tuple(_lazy_key_value(v) for v in np.ravel(x1_val).tolist())
        b = tuple(_lazy_key_value(v) for v in np.ravel(x2_val).tolist())
        return ("xx", a, b, _lazy_key_separation(x1_val, x2_val))

    def _build(self, x1_val, x2_val) -> list:
        """Build 2-D ``(t1, t2)`` splines at this specific parameter value.

        Two shortcuts, both exact up to floating-point rounding:

        * **Separability** (translation mode, ``κ²(1, 2) = κ_t · κ_x(r)``,
          no white noise): ``C(r; t1, t2) = κ_x(r) · C(0; t1, t2)``, so the
          quadrature grid is built ONCE at zero separation and rescaled
          for every further ``r``.  The lazy cache used to redo the full
          ``n_grid_t²`` quadrature per distinct ``r``: 4× the work for a
          four-point moment, 12×+ in a positions sweep.
        * **Time symmetry**: the table stores the later-first value
          ``T_ab(s, u) = C_ab(s + u, s)`` with ``s = min(t1, t2)`` and
          ``u = |t1 - t2|``, and the lookup recovers the other order from
          ``C_ab(t1, t2) = C_ba(t2, t1)`` when the kernel declares it
          (:meth:`PropagatorCache._c_time_symmetric`).

        Whether either applies is decided by the parent cache
        (:meth:`PropagatorCache._lazy_spatial_factor` /
        :meth:`PropagatorCache._c_time_symmetric`); a user-supplied
        closed form or C callable gets neither, since nothing is known
        about its structure.

        Parallelises across grid points when :attr:`n_jobs` ≠ 1, with a
        progress bar in either case.
        """
        x1_arr = np.asarray(x1_val)
        x2_arr = np.asarray(x2_val)
        grids = egrids = None
        if self.mode == "translation":
            factor_fn = self.parent._lazy_spatial_factor()
            if factor_fn is not None:
                grids, egrids = self._grids_from_base(x1_arr, x2_arr, factor_fn)
        if grids is None:
            grids, egrids = self._grids_by_quadrature(x1_arr, x2_arr)
        return self._splines_from_grids(grids, egrids)

    def _grids_from_base(self, x1_arr, x2_arr, factor_fn):
        """Rescale the zero-separation grids by ``κ_x(r) / κ_x(0)``.

        Returns ``(None, None)`` (caller falls back to quadrature) when
        ``κ_x(0)`` vanishes, is not finite or raises, so the shortcut can never
        divide by zero.
        """
        f_r = float(factor_fn(_separation(x1_arr, x2_arr)))
        if self._base_grids is None:
            try:
                f0 = float(factor_fn(0.0))
            except Exception:  # noqa: BLE001 (a user callable)
                return None, None
            if not np.isfinite(f0) or f0 == 0.0:
                return None, None
            zero = np.zeros_like(np.asarray(x1_arr, dtype=float))
            base_L, base_E = self._grids_by_quadrature(zero, zero)
            self._base_grids = (
                [g / f0 for g in base_L],
                None if base_E is None else [g / f0 for g in base_E],
            )
        base_L, base_E = self._base_grids
        return (
            [f_r * g for g in base_L],
            None if base_E is None else [f_r * g for g in base_E],
        )

    def _grids_by_quadrature(self, x1_arr, x2_arr):
        """``(later_first, earlier_first)`` grids per stored entry from
        ``_C_value_direct``: ``C_aa`` under ``diag_C``, every ``C_ab``
        otherwise (see :meth:`PropagatorCache._c_table_entries`).

        Grid node ``(i, j)`` is ``L_ab(s_i, u_j) = C_ab(x1, s_i + u_j;
        x2, s_i)`` at ``s_i = ts[i]``, ``u_j = us[j]`` for the
        later-first table, and ``E_ab(s_i, u_j) = C_ab(x1, s_i; x2,
        s_i + u_j)`` for the earlier-first one, built when
        :meth:`PropagatorCache._need_earlier_first` says so; otherwise the caller recovers
        ``E`` from the transposed entry of the later-first table.

        :class:`_MinLagGrid` supplies only in-domain physical samples and
        extends their values for the rectangular spline.  No physical
        kernel is called beyond ``t_max``.
        """
        from .progress import progress_map

        parent = self.parent
        entries = parent._c_table_entries()
        layout = _MinLagGrid(self.ts)
        need_E = self.parent._need_earlier_first(self.mode)

        tasks = []
        for i, (later, earlier) in enumerate(layout.points):
            tasks.append((0, i, later, earlier))
            # At ``later == earlier`` both halves hold the same cell.
            if need_E and later != earlier:
                tasks.append((1, i, earlier, later))

        direct_kwargs = parent._table_kwargs(x1_arr, x2_arr, self.t_max)

        def _point(args):
            kind, i, t1, t2 = args
            C_mat = np.asarray(
                _C_value_direct_on_copies(
                    parent, x1_arr, t1, x2_arr, t2, **direct_kwargs
                )
            )
            return kind, i, np.array([C_mat[a, b] for a, b in entries])

        label = parent._c_source_label()
        results = progress_map(
            _point,
            tasks,
            f"C table ({label})",
            n_jobs=self.n_jobs,
            unit="cell",
        )
        self.n_grid_builds += 1

        grids = [np.empty(len(layout.points)) for _ in entries]
        egrids = [np.empty(len(layout.points)) for _ in entries] if need_E else None
        for kind, i, cvec in results:
            target = grids if kind == 0 else egrids
            for k, _e in enumerate(entries):
                target[k][i] = cvec[k]
        diagonal = [i for i, (later, earlier) in enumerate(layout.points)
                    if later == earlier]
        for e, g in zip(egrids or (), grids):
            e[diagonal] = g[diagonal]
        return (
            [layout.complete(g) for g in grids],
            None if egrids is None else [layout.complete(g) for g in egrids],
        )

    def _splines_from_grids(self, grids: list, egrids: list | None) -> list:
        from scipy.interpolate import RectBivariateSpline

        ts, us = self.ts, self.us
        raw = [RectBivariateSpline(ts, us, g) for g in grids]
        eraw = (
            None if egrids is None else [RectBivariateSpline(ts, us, g) for g in egrids]
        )
        entries = self.parent._c_table_entries()
        where = {e: k for k, e in enumerate(entries)}
        out = []
        for a, b in entries:
            if eraw is None:
                # E_ab = L_ba at a swap-invariant key (covariance).
                out.append(_MinLagSpline(raw[where[(a, b)]], raw[where[(b, a)]]))
            else:
                out.append(_MinLagSpline(raw[where[(a, b)]], eraw[where[(a, b)]]))
        return out


def _diag_line_interp(ts, values):
    """Picklable 1-D cubic interpolator for a C-table diagonal."""
    return _DiagLineSpline(ts, values)


#: The range :func:`_probe_diagonal_cusp` assumes when none is given, and the
#: times it reads, as fractions of the range.
_CUSP_PROBE_SPAN = 3.0
_CUSP_PROBE_TIMES = (0.07, 0.7 / 3.0, 0.52, 2.3 / 3.0, 0.95)
#: Gauss-Legendre nodes per panel of :func:`_graded_rule`, the count
#: :func:`select_graded_levels` compares it with, and the depths it tries,
#: down to ``4e-9`` of the interval.
_GRADED_PANEL_NODES = 8
_GRADED_CHECK_NODES = 12
_GRADED_LEVELS = (12, 16, 20, 24, 28)
#: Where :func:`_c_live_entries` reads the kernel: times on the range, and lags
#: as fractions of it, from the whole range to below the depths above.
_C_LIVE_TIMES = 32
_C_LIVE_LAGS = tuple(4.0**-k for k in range(15))
#: Rounding of one entry of C, as a fraction of the sum of the sizes of its
#: terms, when R mixes components (:func:`_c_rule_difference`).
_C_RULE_ROUNDING = 32.0 * float(np.finfo(float).eps)
#: Rules kept per cache by :meth:`PropagatorCache._c_rule`.  Above the pairs of
#: any table that can be built, which reads its rules cell by cell.
_C_RULE_MEMO_SIZE = 1 << 18
#: The rule of a pair where the kernel feeds no entry of C: there is nothing
#: to converge on, so the count is the starting one.
_ANY_C_RULE = ("gauss_legendre", None)


@lru_cache(maxsize=64)
def _leggauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Read-only Gauss-Legendre nodes and weights on ``[-1, 1]``."""
    from numpy.polynomial.legendre import leggauss

    nodes, weights = leggauss(int(n))
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


class _PerNodeCell(Exception):
    """A cell the batched contraction of :func:`_C_value_direct_gl` does not
    take: a κ² that is not an ``(N, N)`` array, or a κ² or R that is not
    finite.  The cell is evaluated node by node instead."""


def _in_order(terms: np.ndarray) -> np.ndarray:
    """``0 + terms[0] + terms[1] + ...``, added left to right as a ``+=``
    loop adds them: ``np.add.accumulate`` is sequential by definition, and
    ``np.sum`` promises no order."""
    start = np.zeros((1, *terms.shape[1:]))
    return np.add.accumulate(np.concatenate((start, terms)), axis=0)[-1]


def _C_value_direct_gl(
    model: "PropagatorModel",
    n1: Any,
    t1: float,
    n2: Any,
    t2: float,
    n_gauss: int = DEFAULT_C_N_GAUSS,
    graded_levels: int | None = None,
    graded_nodes: int = _GRADED_PANEL_NODES,
    term_sizes: bool = False,
) -> np.ndarray:
    """Gauss-Legendre evaluation of the C-propagator 2-D integral.

    Drop-in replacement for the ``scipy.integrate.dblquad`` path inside
    :meth:`PropagatorCache._C_value_direct` for the common case where
    κ² is smooth except for a folded ``|λ1 − λ2|`` cusp on the diagonal
    (the OU / exponential-temporal kernels used in demo1, demo2, and
    the test suite).

    Strategy: rather than apply a single tensor-product Gauss-Legendre
    rule on the rectangle ``[t_min, t1] × [t_min, t2]``, where the
    diagonal cusp ruins polynomial convergence and gives O(10%) error
    even at ``n_gauss=30``, we split the rectangle at ``λ1 = λ2``
    into 2 (square case) or 3 (rectangle case) sub-regions on each of
    which the integrand is smooth, then apply a fixed
    ``n_gauss × n_gauss`` rule per sub-region.

    Sub-regions for ``t_min ≤ λ1 ≤ t1, t_min ≤ λ2 ≤ t2``:

    * Let ``t_d = min(t1, t2)``.  In the square ``[t_min, t_d]²`` the
      diagonal cuts through.

      - Region A (lower triangle): ``λ2 ≤ λ1``, so ``|λ1−λ2|=λ1−λ2``.
      - Region B (upper triangle): ``λ1 ≤ λ2``, so ``|λ1−λ2|=λ2−λ1``.

    * Outside the square (only if ``t1 ≠ t2``):

      - If ``t1 > t2``: Region C is the strip
        ``t_d ≤ λ1 ≤ t1, t_min ≤ λ2 ≤ t2`` where ``λ1 > λ2``.
      - If ``t2 > t1``: Region C is the strip
        ``t_min ≤ λ1 ≤ t1, t_d ≤ λ2 ≤ t2`` where ``λ2 > λ1``.

    Each sub-region is handled by an iterated 1-D Gauss-Legendre rule:
    outer pass over ``λ1`` with ``n_gauss`` nodes, inner pass over
    ``λ2`` with ``n_gauss`` nodes whose interval depends on ``λ1`` for
    the triangular regions.

    For the triangular regions the inner integral has a node-dependent
    upper or lower bound; we map the inner ``[-1, 1]`` GL nodes onto
    that variable interval each time, accumulating the Jacobian.

    The white-noise δ-correlated piece (when ``model.sigma2`` is set)
    is added via a single 1-D Gauss-Legendre pass on
    ``[t_min, min(t1, t2)]``, where the integrand is smooth (no cusp).

    Args:
        model: The propagator model.
        n1, t1, n2, t2: As in :meth:`PropagatorCache._C_value_direct`.
        n_gauss: Number of GL nodes per dimension per sub-region.
        graded_levels: When set, every interval takes the composite rule
            :func:`_graded_rule` at this depth in place of ``n_gauss``
            nodes.  The sub-regions end on the diagonal and at ``t1`` and
            ``t2``, which is where a narrow kernel and a fast rate put all
            of the integral, so the panels shrink towards those features
            with no scale given.
        graded_nodes: Nodes per panel of that rule.
        term_sizes: Integrate ``Σ |R_ai κ_ij R_bj|`` in place of the signed
            sum, the size rounding of an entry of C is relative to.

    Returns:
        ``(N, N)`` array of C values, identical in shape and meaning
        to the dblquad path.
    """
    N = model.n_components
    t_min = model.t_min
    C_mat = np.zeros((N, N))

    if t1 <= t_min or t2 <= t_min:
        # Empty integration domain along at least one axis, so C = 0.
        return C_mat

    # 1-D GL nodes & weights on [-1, 1], reused across sub-regions.
    nodes, weights = _leggauss(n_gauss)

    def _rule(lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
        if graded_levels is not None:
            return _graded_rule(lo, hi, graded_levels, graded_nodes)
        half = 0.5 * (hi - lo)
        return 0.5 * (hi + lo) + half * nodes, half * weights

    # ---- helper: evaluate the R matrix at a single time pair ------ #
    def _r_mat(t_obs: float, lam: float) -> np.ndarray:
        """Return the full ``(N, N)`` response matrix ``R(t_obs, lam)``.

        For ``iso_R`` this is ``R_time * I``.  Otherwise ``R_time`` is
        expected to return the full matrix; note it is **not** in general
        diagonal in component indices; that holds only when the linear
        operator itself is diagonal in the chosen basis.  Using only the
        diagonal here silently corrupts C for any dense drift matrix
        (e.g. ``A = H + lambda`` with ``H = X^T X / N``).
        """
        rt = model.R_time(t_obs, lam)
        if model.iso_R:
            return float(rt) * np.eye(N)
        return np.asarray(rt, dtype=float)

    # ---- helper: evaluate κ² at a single time pair --------------- #
    def _kappa(lam1: float, lam2: float) -> np.ndarray:
        return np.asarray(_kappa2_at(model, n1, lam1, n2, lam2), dtype=float)

    # ---- helper: contract one (R(t1,lam1), kappa, R(t2,lam2)) ----- #
    # triple into the (N, N) per-point integrand value.
    def _integrand_block(
        r1: np.ndarray,
        kmat: np.ndarray,
        r2: np.ndarray,
    ) -> np.ndarray:
        # C_{ab} = sum_{c,d} R_{ac}(t1,l1) kappa_{cd}(l1,l2) R_{bd}(t2,l2)
        #        = [ R1 @ kappa @ R2^T ]_{ab}
        # The transpose is essential and invisible for symmetric R.
        # Do not "simplify" it away.
        kmat = np.asarray(kmat, dtype=float)
        if term_sizes:
            out = np.abs(r1) @ np.abs(kmat) @ np.abs(r2).T
        else:
            out = r1 @ kmat @ r2.T
        if model.diag_C:
            # Project onto the diagonal AFTER contracting, never before.
            return np.diag(np.diag(out))
        return out

    # ---- helper: integrate over a triangular region -------------- #
    # Region of the form  a_lo ≤ λ1 ≤ a_hi,  inner_lo(λ1) ≤ λ2 ≤ inner_hi(λ1).
    # Both ``a_lo, a_hi`` are scalars; ``inner_lo`` and ``inner_hi``
    # are callables of λ1.
    def _gl_region(
        lam1_lo: float,
        lam1_hi: float,
        inner_lo: Callable[[float], float],
        inner_hi: Callable[[float], float],
    ) -> np.ndarray:
        if lam1_hi <= lam1_lo:
            return np.zeros((N, N))
        lam1_pts, outer_w = _rule(lam1_lo, lam1_hi)

        acc = np.zeros((N, N))
        for k, lam1 in enumerate(lam1_pts):
            lo = inner_lo(float(lam1))
            hi = inner_hi(float(lam1))
            if hi <= lo:
                continue
            lam2_pts, inner_w = _rule(lo, hi)

            # A copy: it is kept while R(t2, ·) is called, and an R may
            # fill and return one buffer.
            r1m = np.array(_r_mat(t1, float(lam1)))
            inner_acc = np.zeros((N, N))
            for j, lam2 in enumerate(lam2_pts):
                kmat = _kappa(float(lam1), float(lam2))
                r2m = _r_mat(t2, float(lam2))
                inner_acc += inner_w[j] * _integrand_block(r1m, kmat, r2m)
            acc += outer_w[k] * inner_acc
        return acc

    # ---- the same region under iso_R, the arithmetic batched ----- #
    # R1 = r1 I and R2 = r2 I, so R1 @ κ @ R2^T adds only exact zeros to
    # (r1 κ) r2, entry by entry; that holds for finite values only, and a
    # κ² or R that is not finite takes the node-by-node region.  κ² and R
    # are called at the same nodes in the same order, and both sums run in
    # the order of the loop above, so the value is the same to the bit.
    off_diagonal = ~np.eye(N, dtype=bool)

    def _gl_region_iso(
        lam1_lo: float,
        lam1_hi: float,
        inner_lo: Callable[[float], float],
        inner_hi: Callable[[float], float],
    ) -> np.ndarray:
        if lam1_hi <= lam1_lo:
            return np.zeros((N, N))
        lam1_pts, outer_w = _rule(lam1_lo, lam1_hi)
        terms = []
        for k, lam1 in enumerate(lam1_pts):
            lam1 = float(lam1)
            lo, hi = inner_lo(lam1), inner_hi(lam1)
            if hi <= lo:
                continue
            lam2_pts, inner_w = _rule(lo, hi)
            r1 = float(model.R_time(t1, lam1))
            ks = np.empty((len(lam2_pts), N, N))
            r2s = np.empty(len(lam2_pts))
            for j, lam2 in enumerate(lam2_pts):
                kmat = _kappa(lam1, float(lam2))
                if kmat.shape != (N, N):
                    raise _PerNodeCell
                ks[j] = kmat
                r2s[j] = float(model.R_time(t2, float(lam2)))
            if not (
                np.isfinite(r1) and np.all(np.isfinite(ks)) and np.all(np.isfinite(r2s))
            ):
                raise _PerNodeCell
            if term_sizes:
                blocks = (abs(r1) * np.abs(ks)) * np.abs(r2s)[:, None, None]
            else:
                blocks = (r1 * ks) * r2s[:, None, None]
            if model.diag_C:
                blocks[:, off_diagonal] = 0.0
            terms.append(outer_w[k] * _in_order(inner_w[:, None, None] * blocks))
        return _in_order(np.asarray(terms)) if terms else np.zeros((N, N))

    t_d = min(t1, t2)

    def _regions(region: Callable[..., np.ndarray]) -> np.ndarray:
        out = np.zeros((N, N))
        # Region A: t_min ≤ λ2 ≤ λ1 ≤ t_d  (lower triangle, λ1 > λ2).
        if t_d > t_min:
            out += region(
                t_min,
                t_d,
                inner_lo=lambda _l1: t_min,
                inner_hi=lambda l1: l1,
            )
            # Region B: t_min ≤ λ1 ≤ λ2 ≤ t_d  (upper triangle, λ1 < λ2).
            out += region(
                t_min,
                t_d,
                inner_lo=lambda l1: l1,
                inner_hi=lambda _l1: t_d,
            )

        # Region C: outside the square (only if t1 != t2).
        if t1 > t2:
            # λ1 ∈ [t_d, t1], λ2 ∈ [t_min, t2] = [t_min, t_d].  λ1 > λ2.
            out += region(
                t_d,
                t1,
                inner_lo=lambda _l1: t_min,
                inner_hi=lambda _l1: t_d,
            )
        elif t2 > t1:
            # λ2 ∈ [t_d, t2], λ1 ∈ [t_min, t1] = [t_min, t_d].  λ2 > λ1.
            out += region(
                t_min,
                t_d,
                inner_lo=lambda _l1: t_d,
                inner_hi=lambda _l1: t2,
            )
        return out

    if model.iso_R:
        try:
            C_mat = _regions(_gl_region_iso)
        except _PerNodeCell:
            C_mat = _regions(_gl_region)
    else:
        C_mat = _regions(_gl_region)

    # ---- White-noise δ piece: 1-D GL on [t_min, min(t1, t2)] ----- #
    if model.sigma2 is not None:
        t_upper = t_d
        if t_upper > t_min:
            tau_pts, tau_w = _rule(t_min, t_upper)
            for k, tau in enumerate(tau_pts):
                tau_f = float(tau)
                r1m = np.array(_r_mat(t1, tau_f))  # kept; see above
                r2m = _r_mat(t2, tau_f)
                sig = np.asarray(_sigma2_at(model, n1, tau_f, n2), dtype=float)
                C_mat += tau_w[k] * _integrand_block(r1m, sig, r2m)

    return C_mat


def _graded_rule(
    lo: float, hi: float, levels: int, nodes: int = _GRADED_PANEL_NODES
) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights on ``[lo, hi]`` from panels halved towards both ends.

    The panels are ``levels`` on each side, the smallest ``2^-levels`` of the
    interval, with ``nodes`` Gauss-Legendre nodes each.
    """
    x, w = _leggauss(nodes)
    towards_lo = 2.0 ** -np.arange(levels, 0, -1, dtype=float)
    edges = np.concatenate(([0.0], towards_lo, 1.0 - towards_lo[-2::-1], [1.0]))
    edges = lo + (hi - lo) * edges
    half = 0.5 * np.diff(edges)
    mid = 0.5 * (edges[:-1] + edges[1:])
    return (mid[:, None] + half[:, None] * x).ravel(), (half[:, None] * w).ravel()


def _probe_diagonal_cusp(
    model: "PropagatorModel", positions: tuple, span: float = _CUSP_PROBE_SPAN
) -> bool:
    """Numerically decide whether ``κ²`` has a derivative jump at ``λ1 = λ2``
    on the range of length ``span`` from ``t_min``.

    ``J(h) = |κ(λ, λ+h) + κ(λ, λ−h) − 2 κ(λ, λ)| / h`` is the jump of the
    one-sided derivatives.  For a smooth kernel it is ``O(h)``; for a
    ``|Δ|`` cusp it tends to a constant.  Compare ``h`` and ``h / 4``, at
    the times :data:`_CUSP_PROBE_TIMES`.  A cusp present at none of them is
    not seen.  Entries are judged one by one, each on its own scale, so a
    weak cusp beside a strong smooth entry is seen.
    """
    n1, n2 = positions
    t_min = float(model.t_min)
    unit = float(span) / _CUSP_PROBE_SPAN
    try:
        coarse, fine = [], []
        for f in _CUSP_PROBE_TIMES:
            lam0 = t_min + f * float(span)
            for h, vals in ((1e-3 * unit, coarse), (2.5e-4 * unit, fine)):
                # ``np.array`` copies: a κ² that fills and returns one
                # buffer would otherwise make the three values one array.
                k0 = np.array(_kappa2_at(model, n1, lam0, n2, lam0), dtype=float)
                kp = np.array(_kappa2_at(model, n1, lam0, n2, lam0 + h), dtype=float)
                km = np.array(_kappa2_at(model, n1, lam0, n2, lam0 - h), dtype=float)
                scale = np.maximum(np.abs(k0), 1e-300)
                vals.append(np.abs(kp + km - 2.0 * k0) / h / scale)
    except Exception:
        return True
    j_h, j_h4 = unit * sum(coarse), unit * sum(fine)
    return bool(np.any((j_h4 >= 1e-9) & (j_h4 > 0.5 * j_h)))


def _c_table_entries(n_components: int, diag_C: bool) -> tuple:
    """``(a, b)`` component pairs a C table stores, in storage order.

    Under ``diag_C`` the diagonal ``C_aa`` only; otherwise every ``C_ab``,
    row-major, which is what an off-diagonal C (a dense R, a
    component-mixing κ², a matrix σ²) needs.
    """
    n = int(n_components)
    if diag_C:
        return tuple((a, a) for a in range(n))
    return tuple((a, b) for a in range(n) for b in range(n))


#: Times, as fractions of a table's range, at which :func:`_noise_reads_alike`
#: reads κ² and σ².  Irregular, so that no periodic time dependence vanishes
#: at all of them.
_NOISE_PROBE_TIMES = (0.03, 0.17, 0.38, 0.59, 0.76, 0.97)


def _noise_reads_alike(
    model: "PropagatorModel", pair: tuple, other: tuple, t_range: tuple
) -> bool:
    """Whether κ² and σ² take the same values at two pairs of positions, each
    entry to 1e-12 of its own size, at every pair of
    :data:`_NOISE_PROBE_TIMES` in ``t_range``.

    A dependence on position that vanishes at all of those times is not seen.
    """
    lo, hi = t_range
    times = [lo + f * (hi - lo) for f in _NOISE_PROBE_TIMES]

    def alike(u: Any, v: Any) -> bool:
        u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        return bool(np.all(np.abs(u - v) <= 1e-12 * np.maximum(np.abs(u), np.abs(v))))

    for t1, t2 in itertools.product(times, times):
        # A copy: a κ² may fill and return one buffer.
        first = np.array(_kappa2_at(model, pair[0], t1, pair[1], t2), dtype=float)
        if not alike(first, _kappa2_at(model, other[0], t1, other[1], t2)):
            return False
    if model.sigma2 is None:
        return True
    return all(
        alike(
            np.array(_sigma2_at(model, pair[0], t, pair[1]), dtype=float),
            _sigma2_at(model, other[0], t, other[1]),
        )
        for t in times
    )


#: Fractions of a table's range at which :func:`_c_probe_cells` reads the
#: diagonal, between the extreme cells, and the lags of its off-diagonal cells.
#: Irregular, as :data:`_NOISE_PROBE_TIMES`.
_C_PROBE_DIAGONAL = (0.08, 0.17, 0.26, 0.35, 0.43, 0.58, 0.67, 0.76, 0.84, 0.92)
_C_PROBE_LAGS = (0.2, 0.35, 0.7)
_C_EXTREME_CELLS = 5


def select_gl_node_count(
    model: "PropagatorModel",
    t_max: float,
    *,
    n_start: int = 20,
    n_max: int = 110,
    tol: float = 1e-8,
    growth: float = 1.5,
    positions: tuple | None = None,
    unchecked: set | None = None,
    live: tuple | None = None,
    raised: list | None = None,
) -> int | None:
    """Smallest Gauss-Legendre node count that is converged for a table
    reaching ``t_max``, or ``None`` if none up to ``n_max`` is.

    A fixed-node tensor-product rule loses accuracy as the integrand's
    exponential rates times the interval length grow: for the demo1
    kernel (``γ = 1``, ``σ_t = 0.3``) ``n_gauss = 20`` is at 1e-12 for
    ``t_max = 15`` but 1e-5 at 30 and 2e-2 at 100.  Rather than trust a
    number, this probes the cells of :func:`_c_probe_cells`, the extreme ones
    first since most kernels fail there, and accepts ``n`` when the rule agrees
    with its ``growth × n`` refinement to ``tol`` relative at every probe
    (:func:`_c_rule_difference` says how).  This is the nested-rule
    convergence test every adaptive quadrature runs, applied once per
    table instead of per cell; it costs a few tens of GL evaluations, each
    the price of one table cell.

    ``positions`` is the pair ``(n1, n2)`` to probe at, the origin by default.
    ``unchecked`` collects the entries the accepted comparison could not
    check (:func:`_c_rule_difference`).

    Returns ``None``, meaning "try :func:`select_graded_levels`", when the
    cap is reached or the kernel raises on the probe positions.  The cap is
    ``n_max``, or the refinement of ``n_start`` when that is larger, so a
    start of any size is tested at least once.

    A feature narrower than the node spacing that neither rule lands on can
    leave both rules with the same wrong value, on the diagonal too: a spike
    narrower than about
    ``1e-8`` of the interval leaves ``n = 20`` and ``n = 30`` in agreement, so
    the :func:`select_graded_levels` that would resolve it is never reached.
    White noise is the spelling for such a kernel.

    ``t_max`` is converted to a float first: the probe cells pass it to
    ``R_time`` at every node, and a 0-d array would let an ``R_time`` that
    writes into its time argument move the caller's ``t_max``.

    ``live`` is :func:`_c_live_entries` at these positions up to ``t_max``,
    when the caller has it.  A cell is evaluated once per count: the second
    pass reads the extreme cells of the first.  ``raised`` collects the
    exception that ended the search, when one did.
    """
    import math

    t_max = float(t_max)
    t_min = float(model.t_min)
    if t_max <= t_min:
        return int(n_start)
    probes = _c_probes(t_min, t_max, positions)
    values: dict[tuple[int, int], np.ndarray] = {}

    def value(i: int, n: int) -> np.ndarray:
        if (i, n) not in values:
            values[i, n] = _C_value_direct_gl(model, *probes[i], n_gauss=n)
        return values[i, n]

    def refined(count: int) -> int:
        return max(count + 2, int(math.ceil(growth * count)))

    cap = max(int(n_max), refined(int(n_start)))

    def converged(n: int, n_cells: int, report: set | None) -> int | None:
        check = _c_rule_check(model, probes[:n_cells], live=live, n_gauss=n)
        while True:
            n_ref = refined(n)
            if n_ref > cap:
                return None
            vals = [value(i, n) for i in range(n_cells)]
            refs = [value(i, n_ref) for i in range(n_cells)]
            worst = _c_rule_difference(vals, refs, check, tol, report)
            if worst is None:
                return None
            if worst <= tol:
                return n
            n = n_ref

    try:
        n = converged(int(n_start), _C_EXTREME_CELLS, None)
        return None if n is None else converged(n, len(probes), unchecked)
    except Exception as exc:
        if raised is not None:
            raised.append(exc)
        return None


def select_graded_levels(
    model: "PropagatorModel",
    t_max: float,
    *,
    tol: float = 1e-8,
    positions: tuple | None = None,
    unchecked: set | None = None,
    live: tuple | None = None,
    raised: list | None = None,
) -> int | None:
    """Smallest depth of :func:`_graded_rule` that is converged for a table
    reaching ``t_max``, or ``None`` if none is.

    The rule of last resort under ``c_method='auto'``, for a kernel or a rate
    so narrow against the horizon that :func:`select_gl_node_count` gives up.
    The test is the one that function runs, in two steps.  Depths of
    :data:`_GRADED_LEVELS` are compared first, which settles the panels at
    the ends.  Those depths share every interior panel, so their agreement
    says nothing about a kink or a ridge inside the interval: the depth found
    is then compared with the same panels at :data:`_GRADED_CHECK_NODES`
    nodes, and a disagreement there returns ``None``, since more depth adds
    nothing in the interior.  An integral that comes out 0 where the kernel
    feeds that entry (:func:`_c_live_entries`) is a feature no depth has
    reached yet, so the search goes on.

    ``positions``, ``unchecked``, ``live`` and ``raised`` are as in
    :func:`select_gl_node_count`, and a cell is likewise evaluated once per
    rule.
    """
    t_max = float(t_max)
    probes = _c_probes(float(model.t_min), t_max, positions)
    memo: dict[tuple[int, int, int], np.ndarray] = {}

    def values(
        n_cells: int, levels: int, nodes: int = _GRADED_PANEL_NODES
    ) -> list[np.ndarray]:
        for i in range(n_cells):
            if (i, levels, nodes) not in memo:
                memo[i, levels, nodes] = _C_value_direct_gl(
                    model, *probes[i], graded_levels=levels, graded_nodes=nodes
                )
        return [memo[i, levels, nodes] for i in range(n_cells)]

    def converged(n_cells: int, start: int, report: set | None) -> int | None:
        depths = [d for d in _GRADED_LEVELS if d >= start]
        check = _c_rule_check(
            model, probes[:n_cells], live=live, graded_levels=depths[0]
        )
        vals = values(n_cells, depths[0])
        for levels, finer in zip(depths[:-1], depths[1:]):
            refs = values(n_cells, finer)
            worst = _c_rule_difference(vals, refs, check)
            if worst is not None and worst <= tol:
                checked = values(n_cells, levels, _GRADED_CHECK_NODES)
                worst = _c_rule_difference(vals, checked, check, tol, report)
                return levels if worst is not None and worst <= tol else None
            vals = refs
        return None

    try:
        levels = converged(_C_EXTREME_CELLS, _GRADED_LEVELS[0], None)
        return None if levels is None else converged(len(probes), levels, unchecked)
    except Exception as exc:
        if raised is not None:
            raised.append(exc)
        return None


def _c_probe_cells(t_min: float, t_max: float) -> list[tuple[float, float]]:
    """The cells a rule of C is tested at, for a table reaching ``t_max``.

    First the :data:`_C_EXTREME_CELLS` extreme cells: the deep corner, its
    mid-table neighbours and the thinnest strip.  Then the diagonal at :data:`_C_PROBE_DIAGONAL`, since a cell
    sees κ² only within a few decay times of ``R`` before it.  The last row and
    column at the lags of :data:`_C_PROBE_LAGS`, on both sides, since κ² need
    not be symmetric in time.

    A diagonal cell sees a feature of κ² down to the tolerance over
    ``log(1 / tol) / (2 rate)``, so the diagonal covers a table up to a rate
    times its range of about 100.  Beyond that, or for a feature away from the
    diagonal at positions where κ² is not a covariance of one field, an
    interior feature can go unread.
    """
    span = t_max - t_min
    h = span / 60.0
    mid = t_min + 0.5 * span
    extreme = [
        (t_max, t_max),
        (t_max, mid),
        (mid, mid),
        (t_max, t_min + h),
        (t_min + h, t_min + h),
    ]
    lags = [(t_max, t_max - lag * span) for lag in _C_PROBE_LAGS]
    return [
        *extreme,
        *((t_min + f * span, t_min + f * span) for f in _C_PROBE_DIAGONAL),
        *lags,
        *((t2, t1) for t1, t2 in [*lags, (t_max, mid), (t_max, t_min + h)]),
    ]


def _c_probes(t_min: float, t_max: float, positions: tuple | None) -> list[tuple]:
    """``(n1, t1, n2, t2)`` at the probe cells, at one pair of positions."""
    n1, n2 = (np.asarray(0.0), np.asarray(0.0)) if positions is None else positions
    return [(n1, t1, n2, t2) for t1, t2 in _c_probe_cells(t_min, t_max)]


def _c_rule_horizon(t_min: float, t: float) -> float:
    """The horizon a rule for a cell reaching ``t`` is worked out for:
    ``t_min`` plus the first power of 2 above ``t - t_min``.  Every cell below
    it shares the answer, and the answer depends on nothing but ``t``."""
    import math

    exponent = math.frexp(t - t_min)[1]
    return max(t, t_min + math.ldexp(1.0, min(exponent, 1023)))


def _position_key(x: Any) -> tuple:
    """A hashable stand-in for a position, for the memos on a cache."""
    arr = np.asarray(x, dtype=float)
    return arr.shape, arr.tobytes()


def _pair_key(n1: Any, n2: Any) -> tuple:
    """A hashable stand-in for a pair of positions."""
    return _position_key(n1), _position_key(n2)


#: Characters of a user callable's error a warning quotes.
_MAX_ERROR_CHARS = 500


def _error_text(exc: BaseException) -> str:
    """``Type: message`` of an error from a user callable, cut to
    :data:`_MAX_ERROR_CHARS` characters, since its message can be any size.
    The type alone when its ``str`` raises."""
    try:
        text = f"{type(exc).__name__}: {exc}"
    except Exception:  # noqa: BLE001 (a user exception's __str__)
        return type(exc).__name__
    if len(text) <= _MAX_ERROR_CHARS:
        return text
    return f"{text[:_MAX_ERROR_CHARS]}... ({len(text)} characters)"


def _combined_c_rule(rules: Any, n_start: int) -> tuple[str, int | None]:
    """What several pairs' rules come to, for a label.

    The graded rule, at the largest depth, when any pair takes it, else
    Gauss-Legendre at the largest count.  ``dblquad`` when every pair takes
    it, and ``'auto'`` when only some do, since no one rule then describes
    the table.  Each pair uses its own rule whatever this says.
    """
    methods = [method for method, _ in rules]
    if "dblquad" in methods:
        return ("dblquad", None) if set(methods) == {"dblquad"} else ("auto", None)
    method = "graded" if "graded" in methods else "gauss_legendre"
    return method, max(n or n_start for m, n in rules if m == method)


def _c_live_entries(
    model: "PropagatorModel", n1: Any, n2: Any, t_hi: float
) -> tuple[np.ndarray, bool]:
    """``(N, N)`` mask of the entries of C the kernel feeds at ``(n1, n2)``,
    and whether R mixes components.

    An entry of C can only be 0 for a real reason when it is off here, so
    this is what tells a C that is 0 from a feature no rule has reached.  κ²
    (and σ²) are read at :data:`_C_LIVE_TIMES` times on ``[t_min, t_hi]`` and
    at lags from :data:`_C_LIVE_LAGS` around each, and R at those lags gives
    which components an entry reaches through.

    A kernel that reads 0 at all of them counts as 0, so a pulse in absolute
    time narrower than about 1/32 of the range and missed by every rule too
    comes out 0.  A kernel that raises feeds everything: the caller finds out
    what the rule does with it.
    """
    N = int(model.n_components)
    t_lo = float(model.t_min)
    span = t_hi - t_lo
    if not span > 0.0:
        return np.zeros((N, N), dtype=bool), False
    times = t_lo + span * (np.arange(_C_LIVE_TIMES) + 0.5) / _C_LIVE_TIMES
    lags = span * np.asarray(_C_LIVE_LAGS)
    kernel = np.zeros((N, N), dtype=bool)
    reach = np.eye(N, dtype=bool)
    try:
        for s in times:
            s = float(s)
            kernel |= _nonzero_entries(_kappa2_at(model, n1, s, n2, s), N)
            if model.sigma2 is not None:
                kernel |= _nonzero_entries(_sigma2_at(model, n1, s, n2), N)
            for lag in lags:
                lag = float(lag)
                for other in (s - lag, s + lag):
                    if t_lo <= other <= t_hi:
                        kernel |= _nonzero_entries(
                            _kappa2_at(model, n1, s, n2, other), N
                        )
                        kernel |= _nonzero_entries(
                            _kappa2_at(model, n1, other, n2, s), N
                        )
                if not model.iso_R and t_lo <= s - lag:
                    reach |= _nonzero_entries(model.R_time(s, s - lag), N)
    except Exception:  # noqa: BLE001 (a user callable; see the docstring)
        return np.ones((N, N), dtype=bool), not model.iso_R
    live = (reach.astype(float) @ kernel.astype(float) @ reach.T.astype(float)) > 0.0
    mixes = bool(np.any(reach & ~np.eye(N, dtype=bool)))
    return (live & np.eye(N, dtype=bool) if model.diag_C else live), mixes


def _nonzero_entries(value: Any, N: int) -> np.ndarray:
    """``(N, N)`` mask of where ``value``, a matrix or a number, is not 0;
    not finite counts as not 0."""
    return np.broadcast_to(np.asarray(value, dtype=float) != 0.0, (N, N))


def _c_rule_check(
    model: "PropagatorModel", probes: list, live: tuple | None = None, **rule: Any
) -> tuple[np.ndarray, np.ndarray]:
    """What the comparison of two rules needs at ``probes``, the cells of one
    pair of positions: the mask of :func:`_c_live_entries`, and the size of the
    terms of each entry at each cell under ``rule`` (keywords of
    :func:`_C_value_direct_gl`), or zeros when R does not mix components and no
    entry adds up across them.

    ``live`` is what :func:`_c_live_entries` returns for these positions up to
    the latest time of ``probes``, when the caller has it.
    """
    n1, n2 = probes[0][0], probes[0][2]
    t_hi = max(max(float(p[1]), float(p[3])) for p in probes)
    N = int(model.n_components)
    live, mixes = _c_live_entries(model, n1, n2, t_hi) if live is None else live
    sizes = (
        np.stack(
            [_C_value_direct_gl(model, *p, term_sizes=True, **rule) for p in probes]
        )
        if mixes
        else np.zeros((len(probes), N, N))
    )
    return live, sizes


def _c_rule_difference(
    vals: list,
    refs: list,
    check: tuple[np.ndarray, np.ndarray],
    tol: float = 0.0,
    unchecked: set | None = None,
) -> float | None:
    """Worst relative difference of two rules over the probe cells of one pair
    of positions, or ``None`` when they say nothing about C.

    Each entry is judged on its own scale, with cells below ``1e-6`` of that
    scale judged against that floor: a component far weaker than another is a
    separate integral, and its error is not small because the other is large.
    When R mixes components an entry is a sum over them that can cancel, so a
    difference within rounding of the size of that entry's own terms does not
    count.  A term of another entry is no part of this one's rounding, whatever
    R does elsewhere.

    That allowance is what can be checked at all.  When the rules agree to
    ``tol`` and the allowance is above ``tol`` times an entry, the entry
    ``(a, b)`` goes into ``unchecked``.

    ``None`` when a value is not finite, or when an entry the kernel feeds
    (``check``) is 0 under both rules, since that says only that neither rule
    reached it.  An entry the kernel does not feed is 0 and needs no rule.  The
    term sizes are read once, under the first rule tried: a size that rule
    misses gives less allowance, so the search goes on.
    """
    live, sizes = check
    v = np.stack([np.asarray(x, dtype=float) for x in vals])
    r = np.stack([np.asarray(x, dtype=float) for x in refs])
    if not (np.all(np.isfinite(v)) and np.all(np.isfinite(r))):
        return None
    scale = np.max(np.maximum(np.abs(v), np.abs(r)), axis=0)
    if np.any(live & (scale == 0.0)):
        return None
    seen = scale > 0.0
    if not np.any(seen):
        return 0.0
    floor = np.maximum(np.abs(r), 1e-6 * scale)
    noise = _C_RULE_ROUNDING * sizes
    excess = np.maximum(np.abs(v - r) - noise, 0.0)
    worst = float(np.max((excess / np.where(seen, floor, 1.0))[:, seen]))
    if unchecked is not None and worst <= tol:
        hidden = seen & np.any(noise > tol * floor, axis=0)
        unchecked.update((int(a), int(b)) for a, b in zip(*np.nonzero(hidden)))
    return worst


def _kappa2_at(model: "PropagatorModel", n1: Any, l1: float, n2: Any, l2: float):
    """``model.kappa2(n1, l1, n2, l2)`` on copies of the two positions.

    A quadrature hands every node of one C value the same two position
    objects, and the probes hand κ² the caller's positions.  A κ² that
    writes into its arguments (``n1 -= n2``) would otherwise change every
    later node with no error, as :func:`_C_value_direct_on_copies`
    prevents for C hooks.  Scalars pass unchanged (:func:`_own_copy`).
    """
    return model.kappa2(_own_copy(n1), l1, _own_copy(n2), l2)


def _sigma2_at(model: "PropagatorModel", n1: Any, t: float, n2: Any):
    """``model.sigma2(n1, t, n2)`` on copies of the two positions; see
    :func:`_kappa2_at`."""
    return model.sigma2(_own_copy(n1), t, _own_copy(n2))


def _C_value_direct_on_copies(
    cache: "PropagatorCache", n1: Any, t1: Any, n2: Any, t2: Any, **kwargs: Any
) -> np.ndarray:
    """``cache._C_value_direct`` on copies of its array and list arguments.

    ``_C_value_direct`` may run user code: ``c_value_fn``, the closed
    form of ``Propagators.build(c_closed_form=...)``, or an override.
    Every lookup that reaches it goes through here, so that code may
    write into its position and time arguments.  Without the copies it
    would receive the caller's position arrays, a table builder's
    position reused for every cell, or an integrator's time batch read
    again later, and a write would change later values with no error.
    The two positions are copied separately, so they are distinct
    objects even when the caller passed one object for both.  Values
    are unchanged.

    A module function, not a method: a subclass overriding a copying
    method would receive the caller's objects again (an override that
    formed ``n1 -= n2`` and then called the base method took the order-2
    value to zero).  A subclass changes ``_C_value_direct``, which always
    receives the copies.
    """
    return cache._C_value_direct(
        _own_copy(n1), _own_copy(t1), _own_copy(n2), _own_copy(t2), **kwargs
    )


def _table_slack(lo: float, hi: float) -> float:
    """How far past ``[lo, hi]`` a value still counts as at the end."""
    return _TABLE_EDGE_RTOL * max(abs(lo), abs(hi))


def _outside_table(values: Any, lo: float, hi: float) -> Any:
    """Where ``values`` lie outside ``[lo, hi]`` by more than rounding.

    A NaN is not outside: it stays a NaN, which the integrators refuse.
    """
    lo, hi = float(lo), float(hi)
    slack = _table_slack(lo, hi)
    values = np.asarray(values, dtype=float)
    return (values < lo - slack) | (values > hi + slack)


def _refuse_past_table(
    name: str, values: Any, lo: float, hi: float, remedy: str
) -> None:
    """Raise if any of ``values`` is outside a table's ``[lo, hi]``.

    Past its limits a lazy table clamps to the edge and a full-grid table
    extrapolates, so either would return a plausible number.

    Raises:
        ValueError: naming the first such value.
    """
    outside = _outside_table(values, lo, hi)
    if np.any(outside):
        first = np.asarray(values, dtype=float)[outside].flat[0]
        raise ValueError(
            f"C lookup at {name}={float(first)} is outside the propagator "
            f"table, which covers [{float(lo)}, {float(hi)}]; the table would "
            f"return a clamped or extrapolated value.  {remedy}"
        )


def _separation(x1: Any, x2: Any) -> float:
    """``|x1 - x2|`` of two scalar or vector positions."""
    diff = np.asarray(x1, dtype=float) - np.asarray(x2, dtype=float)
    return float(abs(diff)) if diff.ndim == 0 else float(np.linalg.norm(diff))


def _lazy_key_value(value: float) -> float:
    """``value`` to :data:`LAZY_KEY_DIGITS` significant digits."""
    return float(f"{value:.{LAZY_KEY_DIGITS - 1}e}")


def _lazy_key_separation(x1: Any, x2: Any) -> float:
    """``|x1 - x2|`` as a key, by :func:`_lazy_key_value`.  It has no floor
    tied to the size of the positions, which would move with the origin."""
    return _lazy_key_value(_separation(x1, x2))


def _separation_batch(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """``|x1 - x2|`` per sample, of ``(n,)`` scalars or ``(n, d)`` vectors."""
    diff = x1 - x2
    return np.abs(diff) if diff.ndim == 1 else np.linalg.norm(diff, axis=-1)


_LAZY_TABLE_ATTRS = ("_lazy_translation", "_lazy_rotation", "_lazy_general")


def _with_c_table_lock(*, bypass_direct=False):
    def lock(method):
        @wraps(method)
        def locked(self, *args, **kwargs):
            if bypass_direct and self._closed_form_only:
                return method(self, *args, **kwargs)
            with self._table_lock:
                return method(self, *args, **kwargs)
        return locked
    return lock


def _stage_c_table(build):
    """Give a builder isolated state until its table can be published."""
    @_with_c_table_lock()
    @wraps(build)
    def staged(self, *args, **kwargs):
        candidate = self._table_candidate(copy_lazy=True)
        build(candidate, *args, **kwargs)
        for name in _LAZY_TABLE_ATTRS:
            lazy = getattr(candidate, name)
            if lazy is not None:
                lazy.parent = self
        # Publish all selectors, rules and their corresponding interpolators
        # while the lookup lock is held.
        self.__dict__.update(PropagatorCache.__getstate__(candidate))
    return staged


class PropagatorCache:
    """Evaluates and caches propagator values.

    Computes C via double integration of ``R · κ · R`` and caches results
    to avoid redundant quadrature.

    Args:
        model: The physical propagator model.
        quad_opts: Options passed to ``scipy.integrate.dblquad``, over
            :data:`_QUAD_TOLERANCES` (e.g. ``{'epsrel': 1e-10}``).
    """

    def __init__(
        self,
        model: PropagatorModel,
        quad_opts: dict | None = None,
        homogeneity: str = "translation",
        interp_method: str = "linear",
        c_method: str = "auto",
        n_gauss: int = DEFAULT_C_N_GAUSS,
        c_value_fn: Callable | None = None,
        table_rtol: float | None = None,
    ):
        """Initialise the propagator cache.

        Args:
            model: Propagator model specifying R and κ².
            quad_opts: Options forwarded to ``scipy.integrate.dblquad``, over
                :data:`_QUAD_TOLERANCES`.  An entry of C that cancels to 0
                cannot meet a relative tolerance, so scipy warns on it unless
                ``epsabs`` is given.
            table_rtol: Positive tolerance in units of component covariance
                for deterministic C-table probes. None keeps the low-level
                approximation path without checking a certificate.
            c_value_fn: Optional ``(n1, t1, n2, t2) -> (N, N)`` callable that
                **replaces** the quadrature construction of C entirely.

                By default C is *derived* from R and the noise cumulant as
                ``C = ∫∫ R κ R``.  That relation does not hold for every
                physically meaningful propagator pair, notably a
                disorder-averaged (DMFT) solution, where
                ``⟨R κ R⟩ ≠ ⟨R⟩ κ ⟨R⟩``, so such a C must be supplied
                directly.  This is the public, L0 equivalent of the L1
                ``Propagators.build(c_closed_form=..., c_closed_form_only=True)``
                route; previously it required subclassing and overriding
                :meth:`_C_value_direct`.

                It is consulted by :meth:`_C_value_direct`, hence by
                :meth:`C_value`, :meth:`C_diagonal` and every
                ``precompute_C_table_*`` builder.  Array and list
                arguments reach it as copies, so it may write into them
                (:func:`_C_value_direct_on_copies`).  The copies are
                shallow: the entries of a nested list or an object array
                are the caller's.
            c_method: Quadrature method used by :meth:`_C_value_direct`
                (and therefore by every ``precompute_C_table_*`` builder).

                - ``'auto'`` (default): each pair of positions has its
                  own rule (:meth:`_c_rule`): Gauss-Legendre at the
                  count :func:`select_gl_node_count` finds, which
                  refines the rule until it agrees with itself at the
                  probe cells up to the horizon.  When no node count
                  up to the cap converges it takes the graded rule of
                  :func:`select_graded_levels`, then ``'dblquad'`` with
                  a warning for that pair.  A direct :meth:`C_value`
                  call takes the rule of its pair at the table's
                  horizon, or, before any table and past it, at a
                  horizon worked out from the cell.
                - ``'gauss_legendre'``: tensor-product Gauss-Legendre
                  with diagonal-aware sub-region splitting at
                  ``λ1 = λ2`` and exactly ``n_gauss`` nodes, with no
                  convergence check.  ~10-1000× faster than
                  ``'dblquad'`` on smooth κ² with a single ``|λ1−λ2|``
                  cusp on the diagonal (the demo1/demo2 OU-style
                  kernels).  See :func:`_C_value_direct_gl`.  Its
                  accuracy at fixed ``n_gauss`` degrades as
                  ``(γ + 1/σ_t) · t_max`` grows (measured: 1e-12 at
                  ``t_max = 15``, 1e-5 at 30, 2e-2 at 100 for the
                  demo1 kernel with ``n_gauss=20``), which is why
                  ``'auto'`` re-checks instead of trusting 20.
                - ``'dblquad'``: adaptive 2-D quadrature via
                  :func:`scipy.integrate.dblquad`, 10-250 ms per call,
                  with no convergence check.  It stops when its first
                  samples agree, so a kernel far narrower than the
                  interval can come back wrong by any factor with a small
                  error estimate.

                Each ``precompute_C_table_*`` builder also accepts a
                local ``c_method`` kwarg that overrides this default
                for the duration of the build.
            n_gauss: Number of Gauss-Legendre nodes per dimension per
                sub-region for ``c_method='gauss_legendre'``, and the
                STARTING node count for ``'auto'``.  Default ``20``.
                Cost scales as ``n_gauss²`` per sub-region (3
                sub-regions for ``t1 ≠ t2``, 2 for ``t1 = t2``).
            homogeneity: Physical assumption about how C depends on the
                spatial coordinates.  Determines which
                ``precompute_C_table_*`` builder is valid.

                - ``'translation'`` (default): C depends only on
                  ``|x1 − x2|``.  Appropriate for translation-invariant
                  (spatially stationary) noise, the most common case.
                  Build via :meth:`precompute_C_table_translation`.
                - ``'rotation'``: C depends only on ``x1 · x2``.
                  Appropriate when x is a unit direction vector (e.g.
                  on the sphere).  Build via
                  :meth:`precompute_C_table_rotation`.
                - ``'general'``: no symmetry assumed; C is evaluated on
                  a full 4-D grid in ``(t1, t2, x1, x2)``.  Build via
                  :meth:`precompute_C_table_general`.

                When a spatial builder is called with its ``*_grid``
                argument left ``None``, the cache enters **lazy mode**
                for that symmetry: 2-D ``(t1, t2)`` splines are built
                on-demand for each distinct parameter value queried,
                and memoized.  This is the right default for
                moment-at-fixed-points workflows where only a few
                distinct parameter values ever appear.
            interp_method: ``RegularGridInterpolator`` method used by
                the three full-grid spline builders
                (``precompute_C_table_translation``,
                ``precompute_C_table_rotation``,
                ``precompute_C_table_general``).

                - ``'linear'`` (default, safe): O(h²) accuracy,
                  monotone, never overshooting or flipping sign even on
                  steeply-decaying C tails. Required when C spans
                  many orders of magnitude across the r-grid (the
                  typical cosmological setting; see
                  ``tests/test_evaluate_interpolation_accuracy.py``).
                - ``'cubic'``: O(h⁴) accuracy on smooth, well-sampled
                  grids; only safe when the user knows their C is
                  bounded away from grid-induced sign-flip artefacts.

                ``RegularGridInterpolator`` accepts any other method
                name supported by the installed scipy (e.g.
                ``'quintic'``, ``'pchip'``, ``'nearest'``); they are
                forwarded as-is and validated lazily on table build.
        """
        if homogeneity not in HOMOGENEITIES:
            raise ValueError(
                f"homogeneity must be 'translation', 'rotation', or "
                f"'general'; got {homogeneity!r}"
            )
        if c_method not in C_METHODS:
            raise ValueError(
                f"c_method must be 'auto', 'dblquad' or 'gauss_legendre'; "
                f"got {c_method!r}"
            )
        if int(n_gauss) < 2:
            raise ValueError(f"n_gauss must be >= 2; got {n_gauss!r}")
        self.model = model
        self.quad_opts = {**_QUAD_TOLERANCES, **(quad_opts or {})}
        self.homogeneity = homogeneity
        self.interp_method = interp_method
        self.c_method = c_method
        self.n_gauss = int(n_gauss)
        self.table_rtol = validate_table_rtol(table_rtol)
        self._table_certificate = None
        self._table_lock = RLock()
        #: Rules of :meth:`_c_rule`, by pair of positions and horizon.
        self._c_rules: dict = {}
        #: The error that ended a search of those that ended in one, as text.
        self._c_rule_raised: dict = {}
        #: What has been warned about, so each warning comes once.
        self._c_rule_warnings: set = set()
        #: The rules of the last table: pair of positions to rule under
        #: ``'auto'``, the one rule under the key ``None`` otherwise.
        self._table_rules: dict = {}
        #: The ``t_max`` of that table when ``'auto'`` chooses its rules.
        self._table_horizon: float | None = None
        #: Optional user-supplied C, bypassing the ``∫∫ R κ R`` construction.
        self.c_value_fn = c_value_fn

        # Closed-form-only path: skip every spline and route C lookups
        # directly through ``self._C_value_direct``. Set by
        # ``Propagators.build()`` when both ``c_closed_form`` and
        # ``c_closed_form_only=True`` are passed; the user's analytical
        # C function then becomes the lookup function with no
        # interpolation error. ``closed_form_vectorized`` flags whether
        # the user's c_fn accepts batched (n,)-shape t and (n,)- or
        # broadcast-scalar n inputs and returns ``(n, N, N)``; if not,
        # the per-sample fallback is used (slow, but correct).
        self._closed_form_only: bool = False
        self._closed_form_vectorized: bool = False

        #: Bounded LRU memo for ``C_value`` (``move_to_end`` on every hit,
        #: eviction from the cold end).  It was an UNBOUNDED plain dict
        #: described in comments as an LRU, so on a long sweep it grew without
        #: limit.  The bound is on entry COUNT: one entry is an
        #: ``(N, N)`` correlator, so the memory ceiling scales as N^2 and a
        #: large-N run should lower :data:`_C_CACHE_MAXSIZE` or call
        #: :meth:`clear_cache`.  Excluded from pickling; see
        #: :meth:`__getstate__`.
        self._c_cache: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
        # Legacy 2-D (t1, t2) spline at fixed x, still populated by
        # ``precompute_C_table`` for backward compatibility.
        self._c_splines: list | None = None
        #: 1-D splines of C(t, t) harvested from the same grid; see
        #: ``precompute_C_table``.  The 2-D tensor-product spline is C^2 by
        #: construction and cannot represent the diagonal kink.
        self._c_diag_splines: list | None = None
        self._c_table_range: tuple[float, float] | None = None
        self._c_legacy_table_range: tuple[float, float] | None = None

        # Full N-D spatial splines, populated by precompute_C_table_*
        # with an explicit parameter grid:
        self._c_translation_splines: list | None = None  # 3-D (t1,t2,r)
        self._c_translation_r_range: tuple[float, float] | None = None
        self._c_rotation_splines: list | None = None  # 3-D (t1,t2,cos)
        self._c_general_interpolators: list | None = None  # 4-D
        self._c_general_axes: tuple | None = None

        # Lazy per-parameter-value 2-D (t1, t2) spline caches.  A
        # :class:`_LazyTimeSplineCache` is attached when the user
        # calls a ``precompute_C_table_*`` method without a parameter
        # grid (see ``lazy mode`` in the docstring).  Keyed by
        # rounded parameter value (r, cos, or (x1, x2)).
        self._lazy_translation: _LazyTimeSplineCache | None = None
        self._lazy_rotation: _LazyTimeSplineCache | None = None
        self._lazy_general: _LazyTimeSplineCache | None = None

    def R_time(self, t_left: float, t_right: float) -> float | np.ndarray:
        """Evaluate R_time(t_left, t_right), the RAW model accessor.

        Returns scalar if ``model.iso_R=True``, else ``(N, N)`` array.

        Θ is **not** applied here.  This is the single authoritative
        statement of the convention, which used to be described three
        inconsistent ways across this module:

        * ``R_time`` is Θ-stripped, so a model author writes only the
          retarded branch and never has to encode the step function.
        * Θ is applied at **diagram evaluation**, by every consumer that
          multiplies R factors together: :meth:`R_product`,
          ``DiagramIntegrand._evaluate_r_product_general``, and the batched
          :meth:`R_time_batch` and :meth:`R_matrix_batch`, which share
          :meth:`_causal_R`.  Each asks :func:`_retarded`, and none calls
          this method for an acausal pair.
        * The older claim that "the integration domain handles causality"
          holds only where an integration domain exists.  An R propagator
          joining two *fixed external* points has none; see
          :meth:`R_product`.

        Callers wanting the physical, Θ-enforced propagator should use
        :meth:`R_time_batch` (or evaluate a diagram), not this method.
        """
        return self.model.R_time(t_left, t_right)

    def R_product(
        self,
        r_pairs: tuple[tuple[str, str], ...],
        times: dict[str, float],
    ) -> float:
        """Product of R_time over all R propagator pairs.

        Only valid when ``model.iso_R=True`` (R is scalar).

        Retardation is enforced here.  ``R_time`` itself is the raw model
        accessor and does not apply Θ ("the integration domain
        handles causality"), but that only holds when there *is* an
        integration domain.  An R propagator joining two **fixed external**
        points has none: at order 0, ``<phi(t_x) psi(t_y)>`` would otherwise
        evaluate to the unbounded acausal ``exp(+mu (t_y - t_x))`` for
        ``t_y > t_x``.  Under the Itô prescription equal times give 0 as well.
        """
        result = 1.0
        for sl, sr in r_pairs:
            t_l, t_r = times[sl], times[sr]
            if not _retarded(t_l, t_r):
                return 0.0
            result *= float(self.R_time(t_l, t_r))
        return result

    @_with_c_table_lock()
    def C_value(
        self,
        n1: Any,
        t1: float,
        n2: Any,
        t2: float,
    ) -> np.ndarray:
        """Compute the full C matrix ``C_{ab}(n1, t1; n2, t2)``.

        If :meth:`precompute_C_table` has been called and ``t1``, ``t2``
        are within the table range, uses fast spline interpolation.
        Otherwise evaluates the integral by :meth:`_C_value_direct`::

            C_{ab} = ∫_{t_min}^{t1} dλ' ∫_{t_min}^{t2} dλ''
                     R_time(t1,λ') κ_{ab}(n1,λ'; n2,λ'') R_time(t2,λ'')

        A spatial table takes precedence and has no such fallback: a point
        outside it is refused, as in :meth:`C_at_batch`.

        Returns:
            ``(N, N)`` array.
        """
        # Fast path (spatial-aware): route through C_at_batch which
        # dispatches on ``homogeneity`` + full/lazy table presence.
        # Only used when a spatial table has actually been built;
        # otherwise fall through to the legacy/direct paths so the
        # plain ``PropagatorCache(model)`` + legacy ``precompute_C_table``
        # flow stays bit-identical to before.
        if _built_spatial_table(self):
            N = self.model.n_components
            # Read-only, as every time array passed to a batch method is
            # (see _read_only_times): an override of C_at_batch that writes
            # into its time arguments raises here as on the integrators.
            t1_arr = _read_only_times(np.array([t1], dtype=float))
            t2_arr = _read_only_times(np.array([t2], dtype=float))
            # n1, n2 may be scalars or arrays (e.g. np.float64 or
            # small np.ndarray); converted so the downstream
            # rotation/general paths see consistent shape.  Copies, not
            # views: the caller reads its positions again, and an override
            # of C_at_batch may write into its position arguments.
            x1_arr = (
                np.array(n1, dtype=float).reshape(1, -1)
                if np.ndim(n1) > 0
                else np.array([float(n1)])
            )
            x2_arr = (
                np.array(n2, dtype=float).reshape(1, -1)
                if np.ndim(n2) > 0
                else np.array([float(n2)])
            )
            if x1_arr.ndim == 2 and x1_arr.shape[-1] == 1:
                x1_arr = x1_arr.ravel()
                x2_arr = x2_arr.ravel()
            c_tab = self.C_at_batch(t1_arr, t2_arr, x1_arr, x2_arr)[0]
            if c_tab.ndim == 2:
                # Full table (diag_C=False): every C_ab is stored.
                return np.array(c_tab, dtype=float)
            C_mat = np.zeros((N, N))
            for a in range(N):
                C_mat[a, a] = c_tab[a]
            return C_mat

        # Fast path (legacy time-only): 2-D spline table
        if self._c_splines is not None and self._legacy_table_serves_model():
            lo, hi = self._c_table_range  # type: ignore[misc]
            if lo <= t1 <= hi and lo <= t2 <= hi:
                return _owned_lookup(
                    self,
                    PropagatorCache._C_value_from_table,
                    self._C_value_from_table(t1, t2),
                )

        # Check the (n1, t1, n2, t2) memo
        # Key on CONTENTS, not id().  `id()` is unique only among LIVE
        # objects: CPython recycles the address of a freed temporary, so two
        # different position arrays could collide and the memo then returned
        # one separation's C for another.
        #
        # A fixed-size digest, rather than the raw bytes: the digest is 16
        # bytes whatever the array's size, so there is no size cutoff, no
        # escape-hatch sentinel, and no "is this key cacheable" question to
        # get wrong.  An earlier version answered it with a membership test
        # that saw only the key's top level, so an oversized array nested in a
        # list left the sentinel buried inside and two different positions
        # shared a key.  Removing the special case removes that whole class.
        # ``tobytes()`` already serialises in C order whatever the array's
        # memory layout, so it normalises strides on its own.  Do NOT route it
        # through ``np.ascontiguousarray`` first: that downcasts an ndarray
        # SUBCLASS to a base array, discarding the subclass's own ``tobytes``
        # (a masked array then keys on its raw buffer, and two positions
        # differing only in their mask share one entry).
        cacheable = True

        def _cache_key_part(obj):
            nonlocal cacheable
            if isinstance(obj, np.ndarray):
                if obj.dtype.kind == "O":
                    # An object array's buffer is raw PyObject POINTERS, and
                    # an address is unique only among LIVE objects.  CPython
                    # recycles a freed temporary's address, so two different
                    # positions would collide.  Refuse rather than guess.
                    cacheable = False
                    return None
                return (
                    type(obj).__name__,
                    obj.shape,
                    obj.dtype.str,
                    hashlib.blake2b(obj.tobytes(), digest_size=16).digest(),
                )
            if isinstance(obj, (list, tuple)):
                return tuple(_cache_key_part(v) for v in obj)
            return obj

        cache_key = (_cache_key_part(n1), t1, _cache_key_part(n2), t2)
        # ``cacheable`` is set from INSIDE the recursion, so an object array
        # nested in a list is caught too.  An earlier version tested only the
        # key's top level and let nested cases share an entry.
        if cacheable:
            hit = self._c_cache.get(cache_key)
            if hit is not None:
                return hit

        # Delegate to ``_C_value_direct`` (which adds the white-noise
        # 1-D contribution when ``model.sigma2`` is set), then store
        # in the per-arg memo.
        # COPY on both branches.  ``_C_value_direct`` ends in
        # ``np.asarray(...)``, which is the identity for a float64 array, so
        # without the copy the result is the C hook's own object.  A
        # ``c_value_fn`` that fills and returns one preallocated buffer would
        # then change an earlier result at the next lookup, on the branch that
        # skips the memo (object-dtype positions) too, and freezing the result
        # would flip the flag on the user's buffer or on a module-level
        # constant correlator.
        C_mat = np.array(_C_value_direct_on_copies(self, n1, t1, n2, t2), copy=True)
        if self.model.diag_C and C_mat.ndim == 2:
            # A user C may hold C_ab; the batched reads and the tables keep
            # C_aa only, so this read does too.
            C_mat = np.diag(np.diag(C_mat))
        if cacheable:
            # Handed out read-only: the array returned IS the memo entry, so a
            # caller doing ``C += x`` would silently rewrite every later
            # lookup.  Failing loudly beats corrupting the cache.
            C_mat.flags.writeable = False
            self._c_cache[cache_key] = C_mat
            if len(self._c_cache) > _C_CACHE_MAXSIZE:
                self._c_cache.popitem(last=False)
        return C_mat

    @_with_c_table_lock()
    def C_diagonal(
        self,
        n: Any,
        t1: float,
        n_prime: Any | None = None,
        t2: float | None = None,
    ) -> np.ndarray:
        """Return diagonal ``[C_{00}, C_{11}, …]`` as a 1D array.

        If ``n_prime`` and ``t2`` are None, uses equal-point ``C(n,t; n,t)``.
        Uses spline table when available for fast lookup.
        """
        if n_prime is None:
            n_prime = n
        if t2 is None:
            t2 = t1
        # Fast path: legacy time-only spline table, but ONLY when there is
        # no spatial table.  `C_value` checks the spatial table FIRST, so
        # taking the legacy one here regardless meant the two accessors
        # disagreed by ~38% whenever both tables were present: this one is
        # position-blind, that one is not.  Same precedence in both now.
        if (
            self._c_splines is not None
            and self.model.diag_C
            and not _cache_has_spatial_table(self)
        ):
            lo, hi = self._c_table_range  # type: ignore[misc]
            if lo <= t1 <= hi and lo <= t2 <= hi:
                return _owned_lookup(
                    self,
                    PropagatorCache._C_diagonal_from_table,
                    self._C_diagonal_from_table(t1, t2),
                )
        # Copies for an overridden C_value (see _c_lookup_positions).
        n, n_prime = _c_lookup_positions(self, "C_value", n, n_prime)
        C_mat = self.C_value(n, t1, n_prime, t2)
        return np.diag(C_mat)

    def __getstate__(self) -> dict:
        """Pickle without the ``C_value`` memo.

        Every parallel builder (``precompute_C_table_translation`` /
        ``_rotation`` / ``_general``) dispatches a closure that references
        ``self``, so the whole cache object is serialised into each worker
        payload.  A full memo is tens of megabytes at a modest number of
        components and grows as N^2, and a worker cannot benefit from the
        parent's entries anyway; it recomputes what it needs.
        """
        state = self.__dict__.copy()
        state["_c_cache"] = OrderedDict()
        state.pop("_table_lock", None)
        return state

    def __setstate__(self, state: dict) -> None:
        """Refuse a cache pickled by an earlier release, whose rule state
        this one cannot read.  ``load_or_compute`` rebuilds such a file."""
        if "_c_cache" in state and "_table_horizon" not in state:
            raise ValueError(
                "this PropagatorCache was pickled by an earlier release of "
                "sft-wick, and a pickled cache does not cross releases.  "
                "Rebuild it, or use cache_path, which does."
            )
        self.__dict__.update(state)
        self.__dict__.setdefault("_c_rule_raised", {})
        self.__dict__.setdefault("table_rtol", None)
        self.__dict__.setdefault("_table_certificate", None)
        self.__dict__.setdefault("_c_legacy_table_range", state.get("_c_table_range"))
        self._table_lock = RLock()

    def _table_candidate(self, *, copy_lazy=False):
        candidate = copy(self)
        for name in ("_table_rules", "_c_rules", "_c_rule_raised", "_c_rule_warnings"):
            setattr(candidate, name, getattr(self, name).copy())
        if copy_lazy:
            for name in _LAZY_TABLE_ATTRS:
                lazy = getattr(self, name)
                if lazy is not None:
                    staged = copy(lazy)
                    staged.parent = candidate
                    staged._splines_by_key = lazy._splines_by_key.copy()
                    staged._certificates = getattr(lazy, "_certificates", {}).copy()
                    setattr(candidate, name, staged)
        return candidate

    def _publish_table_rules(self, candidate):
        self._table_rules = candidate._table_rules
        self._c_rules = candidate._c_rules
        self._c_rule_raised = candidate._c_rule_raised
        self._c_rule_warnings = candidate._c_rule_warnings

    @property
    def table_certificates(self) -> dict:
        """Successful measurements, by lazy spatial key or None for a full table."""
        with self._table_lock:
            for name in _LAZY_TABLE_ATTRS:
                lazy = getattr(self, name)
                if lazy is not None:
                    return getattr(lazy, "_certificates", {}).copy()
            if self._table_certificate is not None:
                return {None: self._table_certificate}
            return {}

    @_with_c_table_lock()
    def clear_cache(self) -> None:
        """Clear the C value cache and spline table, and the rules of that
        table.  A spatial table stays, with its range and rules."""
        self._c_cache.clear()
        self._c_splines = None
        self._c_splines_entries = None
        self._c_diag_splines = None
        self._c_legacy_table_range = None
        if not _cache_has_spatial_table(self):
            self._c_table_range = None
            self._table_rules = {}
            self._table_horizon = None
            self._table_certificate = None

    @_stage_c_table
    def precompute_C_table(
        self,
        t_max: float,
        n_grid: int = 100,
        direction: Any = 0,
    ) -> None:
        """Pre-compute C on a grid and build spline interpolators.

        For ``iso_R + diag_C`` with direction-independent ``kappa2``,
        ``C_{aa}(t1, t2)`` depends only on ``(t1, t2)``.  This method
        evaluates C on an ``n_grid × n_grid`` grid under ``c_method``,
        then builds a :class:`~scipy.interpolate.RectBivariateSpline`
        for each diagonal component, and for every ``C_ab`` when the model
        has ``diag_C=False``.

        After calling this, :meth:`C_value` and :meth:`C_diagonal`
        use fast spline interpolation instead of direct quadrature.

        Args:
            t_max: Upper bound of the time grid.
            n_grid: Number of grid points per axis (default 100).
            direction: Direction value to use for kappa2 evaluation.
        """
        from scipy.interpolate import RectBivariateSpline

        # A float, not the caller's object: the table keeps it as its range,
        # as in precompute_C_table_translation.
        t_max = float(t_max)
        # The grid is read through C_value, which serves a table first.
        self.clear_cache()
        m = self.model
        t_min = m.t_min
        ts = np.linspace(t_min, t_max, n_grid)
        entries = self._c_table_entries()
        spatial_table = _cache_has_spatial_table(self)
        if not spatial_table:
            self._resolve_build_method(None, None, t_max, [(direction, direction)])

        # One grid per stored entry: C_aa, or every C_ab under diag_C=False.
        grids = [np.zeros((n_grid, n_grid)) for _ in entries]

        for i in range(n_grid):
            for j in range(n_grid):
                # ``direction`` is both ends of every node: copies for an
                # overridden C_value (see _c_lookup_positions).
                x1, x2 = _c_lookup_positions(self, "C_value", direction, direction)
                C_mat = self.C_value(x1, ts[i], x2, ts[j])
                for k, (a, b) in enumerate(entries):
                    grids[k][i, j] = C_mat[a, b]

        self._c_splines = [RectBivariateSpline(ts, ts, g) for g in grids]
        self._c_splines_entries = entries
        # Harvest the i == j entries into a separate 1-D spline.  Zero extra
        # quadrature: they are already in ``grids``.
        #
        # ``C(t1,t2) = int_0^{min(t1,t2)} R(t1,l) sigma2(l) R(t2,l) dl`` has a
        # derivative discontinuity of exactly ``-sigma2(t)`` on the diagonal:
        # approaching from t1 < t2 the moving upper limit contributes an extra
        # ``R(t1,t1) sigma2(t1) R(t2,t1)``, absent from the other side.  A
        # tensor-product spline is C^2 everywhere, so it smears that kink and
        # stops converging there: measured 22.3% relative error at n_grid=41
        # and still 21.4% at n_grid=321, i.e. p = 0.009, no convergence at all,
        # while the same table is clean O(h^4) away from the diagonal.  Every
        # tadpole evaluates C(s,s), exactly on the kink.
        #
        # Along the diagonal itself ``t -> C(t,t)`` is smooth, so a 1-D cubic
        # spline restores O(h^4).
        self._c_diag_splines = [_diag_line_interp(ts, np.diag(g)) for g in grids]
        self._c_legacy_table_range = (t_min, t_max)
        if not spatial_table:
            self._c_table_range = self._c_legacy_table_range
        self._c_table_direction = direction
        if self.table_rtol is not None:
            a, b = np.array(entries).T

            def legacy_lookup(times1, times2):
                return np.array([
                    self._C_value_from_table(t1, t2)[a, b]
                    for t1, t2 in zip(times1, times2)
                ])

            certificate = self._certify_table(
                ts, [(direction, direction, legacy_lookup)]
            )
            if not spatial_table:
                self._table_certificate = certificate

    @property
    def has_table(self) -> bool:
        """Whether a pre-computed C table is available."""
        return self._c_splines is not None

    def _on_diagonal(self, t1, t2):
        """Whether ``t1`` and ``t2`` are the same time on the legacy table.

        The tolerance is a fraction of the table's span, so it does not move
        with the origin of time, or rounding of the times where that is larger.
        """
        lo, hi = self._c_legacy_table_range or self._c_table_range
        rounding = _DIAG_ROUNDING * max(abs(lo), abs(hi))
        tol = max(_DIAG_TOL * (hi - lo), rounding)
        return np.abs(np.asarray(t1) - np.asarray(t2)) <= tol

    def _legacy_entries(self) -> tuple:
        """The ``(a, b)`` pairs the legacy table stores, in storage order.

        A table pickled before the pairs were recorded holds ``C_aa``.
        """
        entries = getattr(self, "_c_splines_entries", None)
        if entries is None:
            return _c_table_entries(self.model.n_components, True)
        return entries

    def _legacy_table_serves_model(self) -> bool:
        """Whether the legacy table holds every entry :meth:`C_value`
        returns: ``C_aa`` under ``diag_C``, every ``C_ab`` otherwise."""
        if self.model.diag_C:
            return True
        return len(self._legacy_entries()) == self.model.n_components**2

    def _legacy_diag_ks(self) -> list:
        """Positions of ``C_00, C_11, …`` among the legacy table's entries."""
        where = {e: k for k, e in enumerate(self._legacy_entries())}
        return [where[(a, a)] for a in range(self.model.n_components)]

    def _C_diagonal_from_table(self, t1: float, t2: float) -> np.ndarray:
        """Look up C diagonal from spline table.

        Routes equal times through the 1-D diagonal spline: the 2-D spline
        cannot represent the kink there (see ``precompute_C_table``).
        """
        # Read-only views for _on_diagonal, which a subclass may override and
        # after which the times are read again (see _read_only_view).
        t1, t2 = _read_only_view(t1), _read_only_view(t2)
        ks = self._legacy_diag_ks()
        if self._c_diag_splines is not None and self._on_diagonal(t1, t2):
            t = 0.5 * (float(t1) + float(t2))
            return np.array(
                [float(_diag_line_eval(self._c_diag_splines[k], t)[0]) for k in ks]
            )
        # ``np.squeeze`` keeps this robust across SciPy versions: newer
        # SciPy returns a 1-element 1-D array from a scalar ``grid=False``
        # call, and ``float()`` on a non-0-D array raises under NumPy >= 2.
        return np.array(
            [
                float(np.squeeze(self._c_splines[k](t1, t2, grid=False)))  # type: ignore[index]
                for k in ks
            ]
        )

    def _C_value_from_table(self, t1: float, t2: float) -> np.ndarray:
        """Look up C matrix from spline table: every stored entry, zeros
        elsewhere (the off-diagonal of a ``diag_C`` table).

        Shares :meth:`_C_diagonal_from_table`'s diagonal-kink routing so the
        two accessors cannot disagree about C(t, t).
        """
        # Read-only views for _on_diagonal (see _C_diagonal_from_table).
        t1, t2 = _read_only_view(t1), _read_only_view(t2)
        N = self.model.n_components
        C_mat = np.zeros((N, N))
        entries = self._legacy_entries()
        if all(a == b for a, b in entries):
            diag = self._C_diagonal_from_table(t1, t2)
            for a in range(N):
                C_mat[a, a] = diag[a]
            return C_mat
        on = self._c_diag_splines is not None and self._on_diagonal(t1, t2)
        t = 0.5 * (float(t1) + float(t2))
        for k, (a, b) in enumerate(entries):
            if on:
                C_mat[a, b] = float(_diag_line_eval(self._c_diag_splines[k], t)[0])
            else:
                C_mat[a, b] = float(
                    np.squeeze(self._c_splines[k](t1, t2, grid=False))
                )  # type: ignore[index]
        return C_mat

    # --- Vectorized methods for batch evaluation ---

    def _refuse_times_past_table(self, t1: np.ndarray, t2: np.ndarray, *, legacy=False) -> None:
        """Raise if a time is outside ``_c_table_range``, if there is one."""
        limits = (self._c_legacy_table_range or self._c_table_range
                  if legacy else self._c_table_range)
        if limits is None:
            return
        lo, hi = limits
        remedy = "Rebuild the propagators with a t_max that covers it."
        _refuse_past_table("t1", t1, lo, hi, remedy)
        _refuse_past_table("t2", t2, lo, hi, remedy)

    @_with_c_table_lock()
    def C_diagonal_batch(
        self,
        t1: np.ndarray,
        t2: np.ndarray,
    ) -> np.ndarray:
        """Evaluate diagonal C at arrays of time pairs.

        Requires :meth:`precompute_C_table` to have been called.

        Args:
            t1: Array of shape ``(n,)``, the first time coordinates.
            t2: Array of shape ``(n,)``, the second time coordinates.

        Returns:
            Array of shape ``(n, N)`` where ``N`` is the number of
            field components.  ``result[s, a]`` is ``C_{aa}(t1[s], t2[s])``.

        Raises:
            ValueError: if a time is outside the table.
        """
        if self._c_splines is None:
            raise RuntimeError("C_diagonal_batch requires precompute_C_table()")
        # Read-only views for _on_diagonal, which a subclass may override
        # (see _read_only_view).
        t1 = _read_only_view(np.asarray(t1))
        t2 = _read_only_view(np.asarray(t2))
        self._refuse_times_past_table(t1, t2, legacy=True)
        n = len(t1)
        N = self.model.n_components
        ks = self._legacy_diag_ks()
        result = np.empty((n, N))
        for a, k in enumerate(ks):
            result[:, a] = self._c_splines[k](t1, t2, grid=False)
        if self._c_diag_splines is not None:
            # Tadpoles evaluate C(s, s): both legs are the SAME sampled time,
            # so this mask is hit exactly, not approximately.
            on_diag = self._on_diagonal(t1, t2)
            if np.any(on_diag):
                td = 0.5 * (
                    np.asarray(t1, dtype=float)[on_diag]
                    + np.asarray(t2, dtype=float)[on_diag]
                )
                for a, k in enumerate(ks):
                    result[on_diag, a] = _diag_line_eval(self._c_diag_splines[k], td)
        return result

    @_with_c_table_lock()
    def C_matrix_batch(
        self,
        t1: np.ndarray,
        t2: np.ndarray,
    ) -> np.ndarray:
        """Evaluate the full C matrix at arrays of time pairs.

        The ``(n, N, N)`` counterpart of :meth:`C_diagonal_batch`, from the
        same :meth:`precompute_C_table` table: every ``C_ab`` when it was
        built for ``diag_C=False``, the diagonal (zeros elsewhere) for a
        ``diag_C`` table.  The batched integrators call it in place of
        :meth:`C_diagonal_batch` when ``model.diag_C`` is False.
        """
        if not isinstance(self._c_splines, (list, tuple)):
            raise RuntimeError("C_matrix_batch requires precompute_C_table()")
        # Read-only views for _on_diagonal (see _read_only_view).
        t1a = _read_only_view(np.atleast_1d(np.asarray(t1, dtype=float)))
        t2a = _read_only_view(np.atleast_1d(np.asarray(t2, dtype=float)))
        self._refuse_times_past_table(t1a, t2a, legacy=True)
        n = len(t1a)
        N = self.model.n_components
        result = np.zeros((n, N, N))
        on_diag = (
            self._on_diagonal(t1a, t2a)
            if self._c_diag_splines is not None
            else np.zeros(n, bool)
        )
        td = 0.5 * (t1a[on_diag] + t2a[on_diag])
        for k, (a, b) in enumerate(self._legacy_entries()):
            col = np.array(self._c_splines[k](t1a, t2a, grid=False), dtype=float)
            if np.any(on_diag):
                col[on_diag] = _diag_line_eval(self._c_diag_splines[k], td)
            result[:, a, b] = col
        return result

    def R_time_batch(self, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
        """Evaluate R_time at arrays of time pairs (iso_R only; a
        matrix-valued R goes through :meth:`R_matrix_batch`).

        Args:
            t1: Array of shape ``(n,)``, the left times.
            t2: Array of shape ``(n,)``, the right times.

        Returns:
            Array of shape ``(n,)``.  R(t1, t2) = Θ(t1−t2) × R_time(t1, t2).
        """
        return self._causal_R(t1, t2, ())

    def _causal_R(self, t1: Any, t2: Any, entry: tuple) -> np.ndarray:
        """``Θ(t1 − t2) R_time(t1, t2)`` per time pair, each value of shape
        ``entry``: ``()`` for a scalar R, ``(N, N)`` for a matrix R.

        Θ is applied here: an R propagator joining two fixed external points
        has no integration domain to enforce it (see :meth:`R_product`).

        The user's R_time is called ONLY on the causal pairs, matching
        :meth:`R_product` and ``_evaluate_r_product_general``, which
        short-circuit before calling it.  Evaluating everywhere and masking
        afterwards would give the same number, but a spurious exception or
        RuntimeWarning through this path alone for a model whose R_time
        raises or overflows on acausal input.

        A callable flagged ``vectorized`` is called once on the arrays of
        causal pairs; any other once per distinct causal pair (on a
        Gauss-Legendre grid most samples repeat a pair).
        """
        t1a, t2a = np.broadcast_arrays(
            np.asarray(t1, dtype=float), np.asarray(t2, dtype=float)
        )
        shape = t1a.shape
        t1a, t2a = t1a.reshape(-1), t2a.reshape(-1)
        out = np.zeros((t1a.shape[0], *entry))
        causal = _retarded(t1a, t2a)
        R = self.model.R_time
        if causal.any() and getattr(R, "vectorized", False):
            tl, tr = t1a[causal], t2a[causal]
            vals = np.asarray(R(tl, tr), dtype=float)
            if vals.shape != (tl.shape[0], *entry):
                kind = "a scalar R (iso_R)"
                if entry:
                    kind = "a matrix R (model.iso_R is False)"
                raise ValueError(
                    f"a vectorized R_time with {kind} must return shape "
                    f"{(tl.shape[0], *entry)} for {tl.shape[0]} time pairs; "
                    f"got shape {vals.shape}."
                )
            out[causal] = vals
        elif causal.any():
            uniq, inverse = _unique_time_pairs(t1a[causal], t2a[causal])
            vals = np.empty((uniq.shape[0], *entry))
            for k, (tl, tr) in enumerate(uniq):
                value = R(float(tl), float(tr))
                if entry:
                    value = np.asarray(value, dtype=float)
                    if value.shape != entry:
                        raise ValueError(
                            f"a matrix-valued R (model.iso_R is False) must "
                            f"return an {entry} array from R_time; got shape "
                            f"{value.shape} at t = ({tl!r}, {tr!r})."
                        )
                else:
                    value = float(value)
                vals[k] = value
            out[causal] = vals[inverse]
        return out.reshape(shape + entry)

    def R_matrix_batch(self, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
        """Evaluate a matrix-valued R at arrays of time pairs.

        The ``iso_R=False`` counterpart of :meth:`R_time_batch`, used by the
        batched integrators: ``out[s] = Θ(t1[s] − t2[s]) R_time(t1[s], t2[s])``
        with the strict test of :meth:`R_time_batch` (Itô: equal times give
        0).  ``model.R_time`` is called only on causal pairs, and once per
        distinct pair: on a tensor-product Gauss-Legendre grid an R that
        touches a fixed external point takes as many distinct values as its
        other end has nodes, so most samples reuse an evaluation.

        Args:
            t1: Array of shape ``(n,)``, the left times.
            t2: Array of shape ``(n,)``, the right times.

        Returns:
            Array of shape ``(n, N, N)``.

        Raises:
            ValueError: if ``R_time`` does not return an ``(N, N)`` matrix.
        """
        N = int(self.model.n_components)
        return self._causal_R(t1, t2, (N, N))

    # ------------------------------------------------------------------ #
    # Quadrature-method resolution and kernel structure
    # ------------------------------------------------------------------ #

    def _direct_is_overridden(self) -> bool:
        """Whether a subclass replaced :meth:`_C_value_direct` (legacy
        extension point).  Such a cache computes C its own way: no
        quadrature is chosen for it and no quadrature kwargs are passed,
        so overrides with the original 4-argument signature keep working.
        """
        return type(self)._C_value_direct is not PropagatorCache._C_value_direct

    @property
    def c_method_resolved(self) -> str:
        """The method of the last table build, from the rules of its pairs.

        ``'closed_form'`` when a C callable replaces the quadrature,
        ``'custom'`` when a subclass overrides :meth:`_C_value_direct`, else
        what :func:`_combined_c_rule` makes of the last table.  With no table,
        or a lazy one that has decided nothing yet, the setting: ``'auto'``
        means the rule is worked out per position, which is also the answer
        for a table that takes ``dblquad`` at some pairs only.
        """
        if self.c_value_fn is not None:
            return "closed_form"
        if self._direct_is_overridden():
            return "custom"
        return self._reported_rule()[0]

    @property
    def n_gauss_resolved(self) -> int | None:
        """Largest node count of the last table's pairs when the rule is
        Gauss-Legendre, else ``None``.  The count given, under an explicit
        method."""
        if self.c_method_resolved != "gauss_legendre":
            return None
        return self._reported_rule()[1]

    @property
    def graded_levels_resolved(self) -> int | None:
        """Largest depth of the last table's pairs under the graded rule, else
        ``None``.  Pairs of that table that converged at a count stay on it."""
        if self.c_method_resolved != "graded":
            return None
        return self._reported_rule()[1]

    def _reported_rule(self) -> tuple[str, int | None]:
        """:func:`_combined_c_rule` of the last table, or the setting."""
        if self._table_rules:
            return _combined_c_rule(self._table_rules.values(), self.n_gauss)
        gauss = self.c_method == "gauss_legendre"
        return self.c_method, self.n_gauss if gauss else None

    def resolve_c_method(
        self, t_max: float, positions: list | None = None
    ) -> tuple[str, int | None]:
        """The rule of a table reaching ``t_max``, without building it.

        Explicit settings are returned as they are.  ``'auto'`` combines
        (:func:`_combined_c_rule`) the rules of :meth:`_c_rule` at
        ``positions``, a list of ``(n1, n2)`` pairs, by default the origin.

        A subclass may override this to pick the rule of every table, lazy
        ones included.  An override that takes ``(self, t_max)`` is called
        with ``t_max`` alone.
        """
        if self.c_value_fn is not None:
            return "closed_form", None
        if self._direct_is_overridden():
            return "custom", None
        if self.c_method != "auto":
            gauss = self.c_method == "gauss_legendre"
            return self.c_method, self.n_gauss if gauss else None
        pairs = positions or [self._probe_positions()]
        return _combined_c_rule(
            [self._c_rule(n1, n2, t_max) for n1, n2 in pairs], self.n_gauss
        )

    def _c_rule(
        self, n1: Any, n2: Any, t_max: float, warn: bool = True
    ) -> tuple[str, int | None]:
        """The rule of C at positions ``(n1, n2)`` up to ``t_max``.

        The one place the rule is decided under ``'auto'``: a function of
        these arguments, and the memo only saves repeating it.  Full tables ask
        per pair, lazy tables per position, direct cells per cell.  A pair that
        ends in ``dblquad`` warns once, unless ``warn`` is false.  The pairs of
        a kernel that is not separable are independent of one another, and
        those of a separable one share :meth:`_origin_rule` when it has one.
        """
        t_max = float(t_max)  # the probes hand it to R_time
        pair = _pair_key(n1, n2)
        if pair != _pair_key(*self._probe_positions()):
            shared = self._origin_rule(t_max, warn)
            if shared is not None:
                return shared
        memo = self._c_rules
        if len(memo) >= _C_RULE_MEMO_SIZE:
            memo.clear()
            self._c_rule_raised.clear()
        if (pair, t_max) not in memo:
            rule, hidden, raised = self._find_c_rule(n1, n2, t_max)
            self._warn_unchecked(hidden, n1, n2)
            self._record_rule(pair, t_max, rule, raised)
        rule = memo[pair, t_max]
        if warn and rule[0] == "dblquad":
            self._warn_no_rule(n1, n2, t_max)
        return rule

    def _record_rule(
        self, pair: tuple, t_max: float, rule: tuple, raised: str | None
    ) -> None:
        """Keep the rule a search found, and the error that ended it."""
        self._c_rules[pair, t_max] = rule
        if raised is None:
            self._c_rule_raised.pop((pair, t_max), None)
        else:
            self._c_rule_raised[pair, t_max] = raised

    def _origin_rule(self, t_max: float, warn: bool) -> tuple[str, int | None] | None:
        """The rule the origin gives every pair of a separable κ² with no σ²,
        whose pairs differ by a factor.

        ``None`` for any other kernel, and where the origin says nothing about
        the other pairs: the kernel vanishes there, is not finite there, or
        raises there.  Otherwise no rule at the origin means none at any pair,
        and the search is not repeated.
        """
        if self._c_time_shape_depends_on_position():
            return None
        origin = self._probe_positions()
        rule = self._c_rule(*origin, t_max, warn=False)
        if rule == _ANY_C_RULE:
            return None
        if rule[0] == "dblquad":
            if not self._c_is_finite_at(*origin, t_max):
                return None
            if warn:
                self._warn_no_rule(*origin, t_max)
        return rule

    def _c_is_finite_at(self, n1: Any, n2: Any, t_max: float) -> bool:
        """Whether C can be read at these positions at all."""
        try:
            value = _C_value_direct_gl(self.model, n1, t_max, n2, t_max, n_gauss=2)
        except Exception:  # noqa: BLE001 (a user callable)
            return False
        return bool(np.all(np.isfinite(value)))

    def _find_c_rule(
        self, n1: Any, n2: Any, t_max: float
    ) -> tuple[tuple[str, int | None], set, str | None]:
        """Gauss-Legendre at the count that converges, else the graded rule at
        the depth that does, else ``dblquad``; the entries of C the accepted
        comparison could not check; and, for ``dblquad``, the error R, κ² or
        σ² raised that ended the search, as bounded text, or ``None``.

        ``dblquad`` stops when its first samples agree, and those miss a
        ridge or a boundary layer far narrower than the interval, so it can
        return a value off by any factor with a small error estimate.  The
        graded rule puts its panels on those features.

        Whether a rule exists is the only test: the time taken is not
        compared, so the choice does not depend on machine load.
        """
        pair = (n1, n2)
        hidden: set = set()
        raised: list = []
        t_max = float(t_max)
        live = (
            _c_live_entries(self.model, n1, n2, t_max)
            if t_max > float(self.model.t_min)
            else None
        )
        count = select_gl_node_count(
            self.model,
            t_max,
            n_start=self.n_gauss,
            positions=pair,
            unchecked=hidden,
            live=live,
            raised=raised,
        )
        if count is None:
            levels = select_graded_levels(
                self.model,
                t_max,
                positions=pair,
                unchecked=hidden,
                live=live,
                raised=raised,
            )
            rule = ("dblquad", None) if levels is None else ("graded", int(levels))
        elif count == self.n_gauss and not np.any(
            (live or _c_live_entries(self.model, n1, n2, t_max))[0]
        ):
            rule = _ANY_C_RULE
        else:
            rule = ("gauss_legendre", int(count))
        error = _error_text(raised[-1]) if raised and rule[0] == "dblquad" else None
        return rule, hidden, error

    def _warn_unchecked(self, hidden: set, n1: Any, n2: Any) -> None:
        """Warn once that entries of C could not be checked."""
        if hidden and "unchecked" not in self._c_rule_warnings:
            self._c_rule_warnings.add("unchecked")
            warnings.warn(
                f"c_method='auto': the terms of entries {sorted(hidden)} of C "
                f"at {self._shown_pair(n1, n2)} cancel, and their rounding is "
                f"above the tolerance of the convergence check, so these "
                f"entries cannot be checked to that tolerance.",
                stacklevel=3,
            )

    def _cell_rule(self, n1: Any, t1: Any, n2: Any, t2: Any) -> tuple[str, int | None]:
        """:meth:`_c_rule` for one direct evaluation under ``'auto'``.

        Inside a table the horizon is the table's, so the cell is what the
        table holds.  Otherwise it is :func:`_c_rule_horizon`, which depends on
        ``t1`` and ``t2`` alone, shared by all the cells below it.  A kink or a
        kernel past a limit at that horizon says nothing about this cell, so
        when no rule is found there the cell's own horizon decides, each such
        cell paying for all the steps, tens of seconds on a kernel that reaches
        their end.  A table or an explicit ``c_method`` avoids that.
        """
        t1, t2 = float(t1), float(t2)
        t_min = float(self.model.t_min)
        if min(t1, t2) <= t_min:
            return _ANY_C_RULE  # empty domain, C = 0
        t = max(t1, t2)
        if self._table_horizon is not None and t <= self._table_horizon:
            return self._c_rule(n1, n2, self._table_horizon)
        horizon = _c_rule_horizon(t_min, t)
        rule = self._c_rule(n1, n2, horizon, warn=False)
        if rule[0] == "dblquad":
            rule = self._c_rule(n1, n2, t, warn=False)
        if rule[0] == "dblquad":
            self._warn_no_rule(n1, n2, t, horizon)
        return rule

    def _warn_no_rule(
        self, n1: Any, n2: Any, t_max: float, horizon: float | None = None
    ) -> None:
        """Warn once per pair and ``horizon`` that C takes ``dblquad`` there."""
        key = (_pair_key(n1, n2), t_max if horizon is None else horizon)
        if key not in self._c_rule_warnings:
            self._c_rule_warnings.add(key)
            warnings.warn(self._no_rule_message(n1, n2, t_max), stacklevel=3)

    @staticmethod
    def _shown_pair(n1: Any, n2: Any) -> str:
        """The positions, bounded, for a message."""
        a, b = (np.array2string(np.asarray(x), threshold=6) for x in (n1, n2))
        return f"positions ({a}, {b})"

    def _no_rule_message(self, n1: Any, n2: Any, t_max: float) -> str:
        """Why C falls back to ``dblquad``: a search that an error ended was
        not a search that failed to converge, and saying no rule converged
        would send the reader to the wrong cause.  The error is the one the
        search met, kept by :meth:`_record_rule`."""
        where = self._shown_pair(n1, n2)
        # A pair with no search of its own took the origin's rule
        # (:meth:`_origin_rule`), so the origin's search is the one to quote.
        searched = _pair_key(n1, n2)
        if (searched, float(t_max)) not in self._c_rules:
            searched = _pair_key(*self._probe_positions())
        raised = self._c_rule_raised.get((searched, float(t_max)))
        if raised is not None:
            return (
                f"c_method='auto': R, κ² or σ² raised {raised} at {where} "
                f"while the rules of C up to t={t_max:g} were tested, so C falls "
                f"back to dblquad there.  dblquad calls the same R, κ² and σ², "
                f"so it raises the same error where it reaches the same times; "
                f"where it does not, its value is not checked and can be wrong "
                f"by any factor."
            )
        return (
            f"c_method='auto': no Gauss-Legendre rule converged on C at {where} "
            f"up to t={t_max:g}, tensor or graded, so C falls back to dblquad "
            f"there, whose value is not checked and can be wrong by any factor "
            f"when the kernel or a rate is narrow against the horizon.  A kink "
            f"or a step inside the interval also ends here.  Compare with a "
            f"closed form, or shorten the horizon."
        )

    def _c_time_shape_depends_on_position(self) -> bool:
        """Whether a rule converged at one pair of positions can fail at
        another.  A separable κ² with no σ² differs between positions by a
        factor, which its class declares (``_time_shape_is_shared``); any other
        kernel may be narrower somewhere else.  Any σ², a ``ConstantImpulse``
        included, counts as position dependent: its term does not scale with
        the spatial factor of κ², so an entry where the two cancel at one pair
        need not cancel at the origin, and a separable kernel with σ² searches
        once per pair of a full table and once per position a lazy one reads."""
        return self.model.sigma2 is not None or not getattr(
            self.model.kappa2, "_time_shape_is_shared", False
        )

    def _resolve_build_method(
        self, c_method, n_gauss, t_max, positions=None, n_jobs=1
    ) -> tuple[str, int | None]:
        """Set the rules of a table reaching ``t_max`` and return what they
        come to.  Per-build override, then the instance's setting, then
        ``'auto'``.

        Under ``'auto'`` ``n_gauss`` is not a node count: the refinement starts
        from the instance's ``n_gauss``.  An explicit ``'gauss_legendre'``, per
        build or on the instance, uses exactly the count given.  ``positions``
        are the position pairs of a full table's grid, each with its rule.
        """
        self._table_horizon = None
        if c_method == "gauss_legendre":
            rule = c_method, int(self.n_gauss if n_gauss is None else n_gauss)
        elif c_method == "dblquad":
            rule = c_method, None
        elif c_method is not None and c_method != "auto":
            raise ValueError(
                f"c_method must be 'auto', 'dblquad' or 'gauss_legendre'; "
                f"got {c_method!r}"
            )
        elif (
            self.c_method == "auto"
            and self.c_value_fn is None
            and not self._direct_is_overridden()
            and type(self).resolve_c_method is PropagatorCache.resolve_c_method
        ):
            self._table_horizon = float(t_max)
            self._table_rules = self._auto_table_rules(
                float(t_max), positions, n_jobs
            )
            return self._reported_rule()
        else:
            rule = self._resolve_with_positions(t_max, positions)
            if n_gauss is not None and self.c_method == rule[0] == "gauss_legendre":
                rule = rule[0], int(n_gauss)
        self._table_rules = {None: rule}
        return rule

    def _auto_table_rules(
        self, t_max: float, positions: list | None, n_jobs: int = 1
    ) -> dict:
        """The rules of a table under ``'auto'``, by pair.

        A lazy table has no positions yet, and starts from the origin's rule
        when that says anything for the positions to come.  A kernel can raise
        on the scalar probe, be infinite there, or vanish there, and then only
        the positions read have rules, so nothing is warned about here.
        """
        if positions is not None:
            if n_jobs != 1 and self._c_time_shape_depends_on_position():
                self._find_c_rules(t_max, positions, n_jobs)
            return {_pair_key(a, b): self._c_rule(a, b, t_max) for a, b in positions}
        origin = self._probe_positions()
        rule = self._origin_rule(t_max, warn=True)
        if rule is None:
            rule = self._c_rule(*origin, t_max, warn=False)
            if rule == _ANY_C_RULE or rule[0] == "dblquad":
                return {}
        return {_pair_key(*origin): rule}

    def _find_c_rules(self, t_max: float, positions: list, n_jobs: int) -> None:
        """Fill the memo of :meth:`_c_rule` for ``positions`` across ``n_jobs``
        workers.  The warnings stay in this process."""
        from .progress import progress_map

        memo = self._c_rules
        todo = [p for p in positions if (_pair_key(*p), t_max) not in memo]
        found = progress_map(
            lambda pair: self._find_c_rule(*pair, t_max),
            todo,
            "C rules",
            n_jobs=n_jobs,
            unit="pair",
        )
        for pair, (rule, hidden, raised) in zip(todo, found):
            self._warn_unchecked(hidden, *pair)
            self._record_rule(_pair_key(*pair), t_max, rule, raised)

    def _resolve_with_positions(
        self, t_max: float, positions: list | None
    ) -> tuple[str, int | None]:
        """:meth:`resolve_c_method`, leaving ``positions`` out for an override
        whose signature does not take them."""
        try:
            inspect.signature(self.resolve_c_method).bind(t_max, positions)
        except TypeError:
            return self.resolve_c_method(t_max)
        return self.resolve_c_method(t_max, positions)

    def _table_kwargs(self, x1: Any, x2: Any, t_max: float) -> dict:
        """Keywords of ``_C_value_direct`` for a cell at ``(x1, x2)`` of a
        table reaching ``t_max``, whose pair then counts as read by it."""
        if self._table_horizon is None:
            return self._direct_kwargs(*self._table_rules[None])
        rule = self._c_rule(x1, x2, t_max)
        self._table_rules[_pair_key(x1, x2)] = rule
        return self._direct_kwargs(*rule)

    def _direct_kwargs(self, method: str, n_gauss: int | None) -> dict:
        """Keyword arguments for ``_C_value_direct`` under ``method``.

        None for ``dblquad`` on an override of ``_C_value_direct``, or for a
        closed form, so subclasses with the legacy 4-argument signature keep
        working.
        """
        if method in ("gauss_legendre", "graded"):
            return {"method": method, "n_gauss": int(n_gauss or self.n_gauss)}
        if method == "dblquad" and not self._direct_is_overridden():
            return {"method": method}
        return {}

    def _require_even_separation(self, pairs: list[tuple]) -> None:
        """Raise ``ValueError`` when a translation table would give one value
        to the two orientations of a separation.

        Such a table is keyed on ``|x1 − x2|``, which holds for noise even in
        ``x1 − x2``.  A moving pattern ``κ²(x − y − v(t − t'))`` is translation
        invariant and not even: the table returned the orientation it read
        first.  Each pair is read in both orders (:func:`_noise_reads_alike`).
        A closed-form C replaces the noise and a kernel that cannot be read at
        a pair is not judged.
        """
        if _closed_form_c(self) is not None:
            return
        for x1, x2 in pairs:
            try:
                alike = _noise_reads_alike(
                    self.model, (x1, x2), (x2, x1), self._c_table_range
                )
            except Exception:  # noqa: BLE001 (a user callable or a stand-in)
                continue
            if not alike:
                raise ValueError(
                    f"homogeneity='translation' keys C on |x1 - x2|, and the "
                    f"noise reads differently at positions ({x1!r}, {x2!r}) and "
                    f"({x2!r}, {x1!r}) at equal times.  Use "
                    f"homogeneity='general'."
                )

    def _probe_positions(self) -> tuple:
        """``(n1, n2)`` the node-count probe evaluates κ² at."""
        if self.homogeneity == "rotation":
            v = np.array([0.0, 0.0, 1.0])
            return v, v
        return np.asarray(0.0), np.asarray(0.0)

    def _c_source_label(self) -> str:
        """Short description of how C is evaluated, for progress bars."""
        m = self.c_method_resolved
        if m == "closed_form":
            return "closed form"
        if m == "custom":
            return "custom C"
        if m == "gauss_legendre":
            return f"Gauss-Legendre n={self.n_gauss_resolved}"
        if m == "graded":
            return f"graded Gauss-Legendre, {self.graded_levels_resolved} levels"
        if m == "auto":
            return "rule chosen per position"
        return "dblquad"

    def _lazy_spatial_factor(self) -> Callable | None:
        """``r ↦ κ_x(r)`` when C factorises as ``κ_x(r) · C(0; t1, t2)``.

        True for a separable translation-invariant ``kappa2`` (the L1
        :class:`~sft_wick.workflow.specs.SeparableTranslation`) and for a
        closed form that declares ``separable_translation``, such as
        :class:`~sft_wick.workflow.closed_forms.ClosedFormC`.  A white-noise
        term of either adds an ``r``-independent term that would break the
        scaling.  Any other C is opaque.
        """
        if self._direct_is_overridden() or self.model.c_initial is not None:
            return None
        c_fn = _closed_form_c(self)
        if c_fn is not None:
            source, sigma2 = c_fn, getattr(c_fn, "sigma2", None)
        else:
            source, sigma2 = self.model.kappa2, self.model.sigma2
        if (
            sigma2 is None
            and getattr(source, "separable_translation", False)
            and hasattr(source, "spatial_factor")
        ):
            return source.spatial_factor
        return None

    def _kappa2_has_diagonal_cusp(
        self, positions: tuple | None = None, span: float | None = None
    ) -> bool:
        """Whether ``κ²(λ1, λ2)`` has a derivative jump on ``λ1 = λ2``.

        Decides whether the dblquad path splits the rectangle at the
        diagonal.  Splitting is what makes a stationary ``|λ1 − λ2|``
        kernel fast and accurate (7 ms and 1e-10 instead of 74-245 ms and
        2e-6), but on a SMOOTH kernel the three variable-limit pieces cost
        scipy 10-250× more evaluations than the one rectangle (measured
        0.2 ms → 8-50 ms), so the choice must be made per kernel.  The
        built-in kernels say so themselves (``has_diagonal_cusp``); any
        other callable is probed once: the jump ``|κ'(0⁺) − κ'(0⁻)|`` is
        estimated from one-sided differences at two step sizes and called
        a cusp when it does not shrink with the step.  A kernel that
        raises on the probe is treated as having a cusp (the safe side).

        The probe reads κ² at one pair of positions, ``positions`` or else
        :meth:`_probe_positions`, and at times across a range of length
        ``span``.  A kernel can vanish or be smooth at the origin and not
        elsewhere, or on part of a range, so the answer is kept per pair
        and per range.
        """
        flag = getattr(self.model.kappa2, "has_diagonal_cusp", None)
        if flag is not None:
            return bool(flag)
        n1, n2 = self._probe_positions() if positions is None else positions
        span = _CUSP_PROBE_SPAN if span is None else float(span)
        key = (_position_key(n1), _position_key(n2), span)
        memo = self.__dict__.setdefault("_cusp_memo", {})
        if len(memo) >= _C_KINK_MEMO_SIZE:
            memo.clear()
        if key not in memo:
            memo[key] = bool(_probe_diagonal_cusp(self.model, (n1, n2), span))
        return memo[key]

    def _c_time_symmetric(self) -> bool:
        """Whether a C table is fixed by its cells with ``t2 ≥ t1``, through
        ``C_ab(t1, t2) = C_ba(t2, t1)``.

        This takes ``κ_ij(s1, s2) = κ_ji(s2, s1)``, which no finite set of
        reads can establish for a callable: a kernel can be one-sided only
        past the lags read, or at a separation of its own.  So it is taken
        from the kernel's own ``symmetric_in_time``, which the built-in even
        temporal kernels declare, or from a closed form that declares
        ``separable_translation`` (for ``C_aa`` only).  With ``diag_C=False``
        a σ² has to declare ``is_symmetric`` as well.
        """
        if self._direct_is_overridden():
            return False
        c_fn = _closed_form_c(self)
        if c_fn is not None:
            return self.model.diag_C and bool(
                getattr(c_fn, "separable_translation", False)
            )
        return bool(getattr(self.model.kappa2, "symmetric_in_time", False)) and (
            self.model.diag_C
            or self.model.sigma2 is None
            or getattr(self.model.sigma2, "is_symmetric", False)
        )

    # ------------------------------------------------------------------ #
    # Table layout: C_aa under diag_C, every C_ab otherwise
    # ------------------------------------------------------------------ #

    def _c_table_entries(self) -> tuple:
        """``(a, b)`` pairs every table of this cache stores: ``C_aa`` under
        ``model.diag_C``, every ``C_ab`` otherwise (see
        :func:`_c_table_entries`)."""
        return _c_table_entries(self.model.n_components, self.model.diag_C)

    def _assemble_C(self, columns: list, n: int) -> np.ndarray:
        """One ``(n,)`` column per stored entry → ``(n, N)`` diagonals under
        ``diag_C``, ``(n, N, N)`` matrices otherwise."""
        N = self.model.n_components
        entries = self._c_table_entries()
        if self.model.diag_C:
            out = np.empty((n, N))
            for (a, _b), col in zip(entries, columns):
                out[:, a] = col
            return out
        out = np.empty((n, N, N))
        for (a, b), col in zip(entries, columns):
            out[:, a, b] = col
        return out

    def _need_earlier_first(self, mode: str) -> bool:
        """Whether a table of ``mode`` stores the earlier-first half ``E``.

        Where ``C_ab(t1, t2) = C_ba(t2, t1)`` is declared, the earlier-first
        value at a swap-invariant spatial key (translation's ``r``, rotation's
        ``cos``) is the later-first value of the transposed entry, so one grid
        covers both orders.  General keys are not swap invariant.
        """
        return mode == "general" or not self._c_time_symmetric()

    def _certificate_reference(self, x1, t1, x2, t2):
        c_fn = _closed_form_c(self)
        if c_fn is not None and self._closed_form_vectorized:
            left, right = np.asarray(x1), np.asarray(x2)
            driven = np.asarray(c_fn(
                np.broadcast_to(left, (len(t1), *left.shape)).copy(), t1.copy(),
                np.broadcast_to(right, (len(t2), *right.shape)).copy(), t2.copy(),
            ), dtype=float)
            return self._with_initial_covariance(driven, t1, t2)
        if c_fn is not None or self._direct_is_overridden():
            return np.stack([
                np.array(_C_value_direct_on_copies(self, x1, a, x2, b), copy=True)
                for a, b in zip(t1, t2)
            ])

        # Distinct nodes from those used to fill the table. In particular,
        # re-running the construction at its own knots would miss quadrature
        # error exactly, even when the table interpolates each knot correctly.
        method, count = self._reported_rule()
        if method == "gauss_legendre":
            reference_rule = {"n_gauss": max(32, 2 * int(count or self.n_gauss))}
        else:
            levels = int(count or _GRADED_LEVELS[0])
            reference_rule = {"graded_levels": levels + 2,
                              "graded_nodes": _GRADED_CHECK_NODES}
        driven = np.stack([
            _C_value_direct_gl(
                self.model, _own_copy(x1), a, _own_copy(x2), b, **reference_rule,
            )
            for a, b in zip(t1, t2)
        ])
        return self._with_initial_covariance(driven, t1, t2)

    def _certify_table(self, ts, knots, off_knots=(), joint=()):
        if self.table_rtol is None:
            return None
        certificate = measure_table(
            self.table_rtol,
            ts,
            self._c_table_entries(),
            self._certificate_reference,
            (knots, off_knots, joint),
        )
        if certificate.estimate > certificate.tolerance:
            raise CTableAccuracyError(certificate)
        return certificate

    def _certify_full_table(self, t_max, n_grid_t, axes, positions, splines):
        if self.table_rtol is None:
            return None

        def sample(coordinates):
            x1, x2 = positions(coordinates)

            def lookup(t1, t2):
                spatial_columns = np.broadcast_to(coordinates, (len(t1), len(axes)))
                points = np.column_stack((t1, t2, spatial_columns))
                return np.column_stack([interp(points) for interp in splines])

            return x1, x2, lookup

        ts = np.linspace(self.model.t_min, t_max, n_grid_t)
        knots, off_knots, joint = spatial_probes(axes)
        return self._certify_table(
            ts, [sample(p) for p in knots], [sample(p) for p in off_knots],
            [sample(p) for p in joint],
        )

    def _tabulate(
        self,
        shape: tuple,
        cells: list,
        t_max: float,
        desc: str,
        n_jobs: int,
    ) -> list:
        """Evaluate ``_C_value_direct`` at ``cells``; one grid of ``shape``
        per stored entry.

        Args:
            cells: ``(index, x1, t1, x2, t2)`` per evaluated cell.
            t_max: The table's horizon, for the rule of each pair
                (:meth:`_table_kwargs`).
        """
        from .progress import progress_map

        entries = self._c_table_entries()
        c_fn = _closed_form_c(self)

        if c_fn is not None and self._closed_form_vectorized and not self._direct_is_overridden():
            def batch(points):
                indices, x1, t1, x2, t2 = zip(*points)
                values = np.array(c_fn(
                    np.array(x1), np.array(t1), np.array(x2), np.array(t2),
                ), dtype=float, copy=True)
                count = self.model.n_components
                if values.shape != (len(indices), count, count):
                    raise ValueError(
                        "a vectorized closed-form C must return (n, N, N) "
                        "on a batch of table knots"
                    )
                return (
                    tuple(np.asarray(indices, dtype=int).T),
                    self._with_initial_covariance(values, t1, t2),
                )

            batches = [cells[start:start + 4096] for start in range(0, len(cells), 4096)]
            grids = [np.zeros(shape) for _ in entries]
            for target, values in progress_map(batch, batches, desc, n_jobs=n_jobs, unit="batch"):
                for grid, (a, b) in zip(grids, entries):
                    grid[target] = values[:, a, b]
            return grids

        def _point(args):
            idx, x1, t1, x2, t2 = args
            C_mat = np.asarray(
                _C_value_direct_on_copies(
                    self, x1, t1, x2, t2, **self._table_kwargs(x1, x2, t_max)
                )
            )
            return idx, np.array([C_mat[a, b] for a, b in entries])

        results = progress_map(_point, cells, desc, n_jobs=n_jobs, unit="cell")
        grids = [np.zeros(shape) for _ in entries]
        for idx, cvec in results:
            for k in range(len(entries)):
                grids[k][idx] = cvec[k]
        return grids

    def _full_table(
        self,
        t_max: float,
        n_grid_t: int,
        axes: tuple,
        positions_at: Callable[[tuple], tuple],
        mode: str,
        grid_name: str,
        n_jobs: int,
    ) -> list:
        """One :class:`_MinLagInterp` per stored entry of a full table on
        ``(s, u, *axes)``.

        The later-first ``L_ab = C_ab(x1, s+u; x2, s)`` has its kink on
        ``u = 0``, a grid boundary, so no cell straddles it.  The earlier
        half ``E_ab`` is built only where :meth:`_need_earlier_first` says so.
        Otherwise ``E_ab = L_ba``.

        Args:
            axes: the spatial axes.
            positions_at: spatial index ``->`` ``(x1, x2)``.
            mode: the table's kind, ``translation``, ``rotation`` or ``general``.
            grid_name: names the grid on the progress bar.
        """
        from scipy.interpolate import RegularGridInterpolator

        ts = np.linspace(self.model.t_min, t_max, n_grid_t)
        us = np.linspace(0.0, t_max - self.model.t_min, n_grid_t)
        layout = _MinLagGrid(ts)
        shape = (len(layout.points), *(len(axis) for axis in axes))

        # At ``later == earlier`` the two halves hold the same cell.
        diagonal = [i for i, (later, earlier) in enumerate(layout.points)
                    if later == earlier]

        def half(later_first: bool) -> list:
            cells = []
            for i, (later, earlier) in enumerate(layout.points):
                if not later_first and later == earlier:
                    continue
                t1, t2 = (later, earlier) if later_first else (earlier, later)
                for k in np.ndindex(*shape[1:]):
                    x1, x2 = positions_at(k)
                    cells.append(((i, *k), x1, t1, x2, t2))
            return self._tabulate(
                shape,
                cells,
                t_max,
                f"C table ({self._c_source_label()}, full {grid_name}-grid)",
                n_jobs,
            )

        grids = half(True)
        egrids = half(False) if self._need_earlier_first(mode) else None
        for e, g in zip(egrids or (), grids):
            e[diagonal] = g[diagonal]

        # Default 'linear' (set in PropagatorCache.__init__): tensor-product
        # cubic on a steeply decaying C produces sign flips and O(1)
        # overshoot in the tail; linear is monotone and safe. Users with
        # smooth C and dense grids can opt into cubic via
        # interp_method='cubic'. See tests/test_evaluate_interpolation_accuracy.py.
        def interpolators(halves: list) -> list:
            return [
                RegularGridInterpolator(
                    (ts, us, *axes),
                    layout.complete(g),
                    bounds_error=False,
                    fill_value=None,
                    method=self.interp_method,
                )
                for g in halves
            ]

        entries = self._c_table_entries()
        where = {e: k for k, e in enumerate(entries)}
        raw = interpolators(grids)
        if egrids is None:
            return [
                _MinLagInterp(raw[where[(a, b)]], raw[where[(b, a)]])
                for a, b in entries
            ]
        eraw = interpolators(egrids)
        return [
            _MinLagInterp(raw[where[(a, b)]], eraw[where[(a, b)]])
            for a, b in entries
        ]

    # ------------------------------------------------------------------ #
    # Spatial-aware extension: (t, x) coordinates via homogeneity modes
    # ------------------------------------------------------------------ #

    @_stage_c_table
    def precompute_C_table_translation(
        self,
        t_max: float,
        n_grid_t: int = 60,
        r_max: float | None = None,
        n_grid_r: int | None = None,
        n_jobs: int = 1,
        c_method: str | None = None,
        n_gauss: int | None = None,
    ) -> None:
        """Enable spatial support under the translation-invariance
        assumption:

            ``C(t1, t2; x1, x2)`` depends only on ``|x1 − x2|``.

        Two operating modes depending on whether ``r_max`` and
        ``n_grid_r`` are supplied:

        **Lazy mode (default, recommended for fixed-point moments)**
            ``r_max=None`` and ``n_grid_r=None``.  No r-grid is
            pre-computed.  When :meth:`C_at_batch` encounters a new
            ``r = |x1−x2|`` value it builds and caches a 2-D
            ``(t1, t2)`` spline on demand.  For a moment calculation
            at fixed external points ``(x_1, …, x_n)`` there are at
            most ``O(n²)`` distinct r-values, so lazy mode does far
            less work than a densely-sampled r-grid, particularly when
            the underlying ``_C_value_direct`` is
            ``scipy.integrate.dblquad`` (expensive).

        **Full-grid mode (right for sweeping r curves)**
            Both ``r_max`` and ``n_grid_r`` provided.  A 3-D
            ``(t1, t2, r)`` spline is built up-front over the full
            range, giving O(1) evaluation per query, faster once
            ``n_distinct_r >> n_grid_r``.  Appropriate when the user
            will plot ``C`` or a derived observable as a function of
            r over a continuous range.

        Args:
            t_max: upper bound of the (t1, t2) time grid.
            n_grid_t: grid size along each time axis.
            r_max: upper bound of the r = ``|x1-x2|`` grid
                (full-grid mode); :meth:`C_at_batch` refuses a separation
                past it.  ``None`` ⇒ lazy mode.
            n_grid_r: grid size along r (full-grid mode).
                ``None`` ⇒ lazy mode.
            n_jobs: parallel workers for grid-point ``_C_value_direct``
                evaluations.  ``1`` serial, ``-1`` all cores via
                :mod:`joblib` (``loky`` backend).  Applies in **both**
                full-grid mode (fans out across the 3-D ``(t1, t2, r)``
                grid) **and** lazy mode (fans out across each on-demand
                2-D ``(t1, t2)`` build; each new r pays a ~1 s worker
                startup cost).
            c_method: Quadrature method passed to
                :meth:`_C_value_direct` for every grid-point
                evaluation, in both full-grid and lazy mode.  ``None``
                (default) uses the cache instance's setting, resolving
                ``'auto'`` for this ``t_max`` (see
                :meth:`resolve_c_method`); ``'dblquad'`` /
                ``'gauss_legendre'`` override it for this build.
            n_gauss: Per-dimension GL node count for an explicit
                ``'gauss_legendre'``; ``None`` uses the instance's value.
                Not used under ``'auto'``, where the count is the
                converged one.

        Requires ``self.homogeneity == 'translation'``.

        Side effect: sets either ``_c_translation_splines`` (full)
        or ``_lazy_translation`` (lazy).

        Raises:
            ValueError: if the noise is not even in ``x1 − x2`` at a
                separation the table reads, full or lazy; see
                :meth:`_require_even_separation`.
        """
        if self.homogeneity != "translation":
            raise RuntimeError(
                f"precompute_C_table_translation requires "
                f"homogeneity='translation', got {self.homogeneity!r}"
            )

        # A float, not the caller's object: the table keeps it as its range
        # and the method probe hands it to R_time (select_gl_node_count).
        t_max = float(t_max)
        m = self.model
        t_min = m.t_min
        self._c_table_range = (t_min, t_max)
        self._c_translation_splines = None
        self._c_translation_r_range = None
        self._lazy_translation = None
        self._table_certificate = None
        if r_max is not None and n_grid_r is not None:
            self._require_even_separation(
                [(0.0, r) for r in np.linspace(0.0, float(r_max), n_grid_r)]
            )
        self._resolve_build_method(
            c_method,
            n_gauss,
            t_max,
            None
            if r_max is None or n_grid_r is None
            else [
                (np.asarray(0.0), np.asarray(r))
                for r in np.linspace(0.0, float(r_max), n_grid_r)
            ],
            n_jobs,
        )

        # Lazy mode: defer per-r spline construction to first query.
        if r_max is None or n_grid_r is None:
            self._lazy_translation = _LazyTimeSplineCache(
                self,
                t_max,
                n_grid_t,
                mode="translation",
                n_jobs=n_jobs,
            )
            return

        # Full-grid mode: build the 3-D (t1, t2, r) spline now.
        rs = np.linspace(0.0, r_max, n_grid_r)
        # TODO(d-dim): replace scalar r with np.ndarray x_diff
        self._c_translation_splines = self._full_table(
            t_max,
            n_grid_t,
            (rs,),
            lambda k: (np.asarray(0.0), np.asarray(rs[k[0]])),
            "translation",
            "r",
            n_jobs,
        )
        self._c_translation_r_range = (0.0, r_max)
        self._table_certificate = self._certify_full_table(
            t_max, n_grid_t, (rs,), lambda p: (np.asarray(0.0), np.asarray(p[0])),
            self._c_translation_splines,
        )

    @_stage_c_table
    def precompute_C_table_rotation(
        self,
        t_max: float,
        n_grid_t: int = 60,
        n_grid_cos: int | None = None,
        n_jobs: int = 1,
        c_method: str | None = None,
        n_gauss: int | None = None,
    ) -> None:
        """Enable spatial support under the rotation-invariance
        assumption:

            ``C(t1, t2; x1, x2)`` depends only on ``x1 · x2``, so it is even
            under swapping the points.  This is not checked: a kernel with a
            term in the signed angle takes one value for both orientations,
            and on a lazy table the orientation read first.

        Appropriate when ``x`` is a unit direction vector (e.g. on
        the sphere).  The effective spatial parameter is
        ``cos θ ∈ [−1, 1]``.

        Two modes, analogous to
        :meth:`precompute_C_table_translation`:

        - Lazy (``n_grid_cos=None``): 2-D ``(t1, t2)`` splines built
          on demand per distinct ``cos θ`` value.  Best when only
          a few ``cos θ`` values arise (e.g. a fixed-set moment
          calculation).
        - Full-grid (``n_grid_cos`` integer): 3-D
          ``(t1, t2, cos)`` spline over the whole ``cos ∈ [−1, 1]``
          range.  Best for angular-correlation sweeps.

        Under the hood, the reference evaluation at a specific
        ``cos θ`` uses two representative unit vectors
        ``e_1 = (1, 0, …)`` and ``e_2`` chosen so that
        ``e_1 · e_2 = cos θ`` (a 2-D rotation of ``e_1``).

        Args:
            n_jobs: parallel workers for grid-point
                ``_C_value_direct`` evaluations; applies in **both**
                full-grid (fans out across the 3-D ``(t1, t2, cos)``
                grid) and lazy mode (fans out across each on-demand
                2-D build).  ``1`` serial, ``-1`` all cores via
                :mod:`joblib`.
            c_method: ``None`` (default, the instance's setting),
                ``'dblquad'`` or ``'gauss_legendre'``, forwarded to
                :meth:`_C_value_direct` for every full-grid point.  See
                :meth:`precompute_C_table_translation` for details.
            n_gauss: Per-dim GL node count for an explicit
                ``c_method='gauss_legendre'``; ``None`` uses the
                instance's value.  Not used under ``'auto'``.

        Requires ``self.homogeneity == 'rotation'``.
        """
        if self.homogeneity != "rotation":
            raise RuntimeError(
                f"precompute_C_table_rotation requires "
                f"homogeneity='rotation', got {self.homogeneity!r}"
            )

        t_max = float(t_max)  # see precompute_C_table_translation
        m = self.model
        t_min = m.t_min
        self._c_table_range = (t_min, t_max)
        self._c_rotation_splines = None
        self._lazy_rotation = None
        self._table_certificate = None

        def _rep_vectors(cos_val):
            """Return a pair of unit vectors with dot product cos_val.

            We use the 2-D representation ``e_1 = (1, 0)`` and
            ``e_2 = (cos, sin)`` where ``sin = √(1 − cos²)``.  This
            is sufficient when ``kappa2`` depends only on ``x1·x2``
            (rotation invariance makes the ambient dimension
            irrelevant).
            """
            c = float(cos_val)
            c = max(-1.0, min(1.0, c))
            s = float(np.sqrt(max(0.0, 1.0 - c * c)))
            return np.array([1.0, 0.0]), np.array([c, s])

        self._resolve_build_method(
            c_method,
            n_gauss,
            t_max,
            None
            if n_grid_cos is None
            else [_rep_vectors(c) for c in np.linspace(-1.0, 1.0, n_grid_cos)],
            n_jobs,
        )

        if n_grid_cos is None:
            self._lazy_rotation = _LazyTimeSplineCache(
                self,
                t_max,
                n_grid_t,
                mode="rotation",
                n_jobs=n_jobs,
            )
            return

        coses = np.linspace(-1.0, 1.0, n_grid_cos)
        reps = [_rep_vectors(c) for c in coses]
        self._c_rotation_splines = self._full_table(
            t_max,
            n_grid_t,
            (coses,),
            lambda k: reps[k[0]],
            "rotation",
            "cos",
            n_jobs,
        )
        self._table_certificate = self._certify_full_table(
            t_max, n_grid_t, (coses,), lambda p: _rep_vectors(p[0]),
            self._c_rotation_splines,
        )

    @_stage_c_table
    def precompute_C_table_general(
        self,
        t_max: float,
        n_grid_t: int = 40,
        x_max: float | None = None,
        n_grid_x: int | None = None,
        n_jobs: int = 1,
        c_method: str | None = None,
        n_gauss: int | None = None,
    ) -> None:
        """Pre-compute C with no spatial symmetry assumed.

        Two modes:

        - Lazy (``x_max=None`` or ``n_grid_x=None``): 2-D
          ``(t1, t2)`` splines built on demand per distinct
          ``(x1, x2)`` pair.  Best for fixed-point moments where
          only a handful of pairs occur.
        - Full-grid: 4-D ``(t1, t2, x1, x2)`` interpolator over the
          pre-allocated grid.  Build cost is
          ``n_grid_t² · n_grid_x²`` independent ``_C_value_direct``
          calls; strongly consider ``n_jobs=-1``.  :meth:`C_at_batch`
          refuses a position past ``x_max`` on either side.

        Args:
            n_jobs: parallel workers for ``_C_value_direct``
                evaluations; applies in **both** full-grid (fans out
                across the 4-D grid) and lazy mode (fans out across
                each on-demand 2-D build).  ``1`` serial, ``-1`` all
                cores via :mod:`joblib`.
            c_method: ``None`` (default, the instance's setting),
                ``'dblquad'`` or ``'gauss_legendre'``, forwarded to
                :meth:`_C_value_direct` for every full-grid point.  See
                :meth:`precompute_C_table_translation` for details.
            n_gauss: Per-dim GL node count for an explicit
                ``c_method='gauss_legendre'``; ``None`` uses the
                instance's value.  Not used under ``'auto'``.

        Requires ``self.homogeneity == 'general'``.
        """
        if self.homogeneity != "general":
            raise RuntimeError(
                f"precompute_C_table_general requires "
                f"homogeneity='general', got {self.homogeneity!r}"
            )

        t_max = float(t_max)  # see precompute_C_table_translation
        m = self.model
        t_min = m.t_min
        self._c_table_range = (t_min, t_max)
        self._c_general_interpolators = None
        self._c_general_axes = None
        self._lazy_general = None
        self._table_certificate = None
        self._resolve_build_method(
            c_method,
            n_gauss,
            t_max,
            None
            if x_max is None or n_grid_x is None
            else [
                (np.asarray(a), np.asarray(b))
                for a in np.linspace(-float(x_max), float(x_max), n_grid_x)
                for b in np.linspace(-float(x_max), float(x_max), n_grid_x)
            ],
            n_jobs,
        )

        if x_max is None or n_grid_x is None:
            self._lazy_general = _LazyTimeSplineCache(
                self,
                t_max,
                n_grid_t,
                mode="general",
                n_jobs=n_jobs,
            )
            return

        xs = np.linspace(-x_max, x_max, n_grid_x)
        # TODO(d-dim): x1, x2 would be vectors
        self._c_general_interpolators = self._full_table(
            t_max,
            n_grid_t,
            (xs, xs),
            lambda k: (np.asarray(xs[k[0]]), np.asarray(xs[k[1]])),
            "general",
            "x",
            n_jobs,
        )
        self._c_general_axes = (
            np.linspace(t_min, t_max, n_grid_t),
            np.linspace(0.0, t_max - t_min, n_grid_t),
            xs,
            xs,
        )
        self._table_certificate = self._certify_full_table(
            t_max, n_grid_t, (xs, xs), lambda p: (np.asarray(p[0]), np.asarray(p[1])),
            self._c_general_interpolators,
        )

    def _C_value_direct(
        self,
        n1: Any,
        t1: float,
        n2: Any,
        t2: float,
        method: str | None = None,
        n_gauss: int | None = None,
    ) -> np.ndarray:
        """Direct C from the driven and, when specified, boundary terms."""
        initial = self.model.c_initial
        boundary = None if initial is None else initial(t1, t2)
        driven = self._C_driver_value_direct(n1, t1, n2, t2, method, n_gauss)
        return driven if boundary is None else self._add_initial_covariance(driven, boundary)

    def _with_initial_covariance(self, driven, t1, t2):
        initial = self.model.c_initial
        return driven if initial is None else self._add_initial_covariance(
            driven, initial(t1, t2)
        )

    @staticmethod
    def _add_initial_covariance(driven, boundary):
        if driven.shape != boundary.shape:
            raise ValueError(
                f"the driven covariance must return shape {boundary.shape} "
                f"with an initial covariance; got {driven.shape}"
            )
        return driven + boundary

    def _C_driver_value_direct(
        self,
        n1: Any,
        t1: float,
        n2: Any,
        t2: float,
        method: str | None = None,
        n_gauss: int | None = None,
    ) -> np.ndarray:
        """Direct quadrature evaluation of C without consulting any cache.

        Needed so the ``precompute_C_table_{translation,rotation,general}``
        builders aren't contaminated by the spline cache they are
        themselves populating.

        When ``model.sigma2`` is provided, the full κ² is
        ``κ²_smooth + δ(t1−t2) · σ²(t; x1, x2)``.  The δ collapses one
        time integral so C picks up an extra 1-D piece::

            C_white[a,b] = ∫_{t_min}^{min(t1,t2)} R(t1,τ) σ²[a,b](τ;
                            n1, n2) R(t2,τ) dτ

        which is added to the usual 2-D dblquad result.

        Args:
            method: ``'dblquad'``, ``'gauss_legendre'`` or ``'graded'``.
                ``None`` (default) uses :attr:`c_method`.
            n_gauss: Override per-dim node count for the Gauss-Legendre
                method, or depth of the graded one.  ``None`` (default)
                uses :attr:`n_gauss` or the first of :data:`_GRADED_LEVELS`.

        With no method, the instance's explicit setting stands, and ``'auto'``
        takes :meth:`_cell_rule`, or Gauss-Legendre at ``n_gauss`` when a count
        was given.  The cells of a build name their method and count, so a
        per-build method reaches them alone, whether the build ended or not.
        """
        c_fn = _closed_form_c(self)
        if c_fn is not None:
            # User-supplied C replaces the whole quadrature construction.
            if self._closed_form_vectorized and np.ndim(t1) == np.ndim(t2) == 0:
                value = c_fn(
                    _positions_per_sample(n1, 1), np.atleast_1d(t1),
                    _positions_per_sample(n2, 1), np.atleast_1d(t2),
                )
                return _closed_form_value(value, t1, t2)
            return _closed_form_value(c_fn(n1, t1, n2, t2), t1, t2)

        m = self.model
        N = m.n_components
        t_min = m.t_min
        C_mat = np.zeros((N, N))
        if t1 <= t_min or t2 <= t_min:
            # No noise has accumulated.  An R_time need not vanish for
            # t_left < t_right (see PropagatorModel), so the rules below would
            # return the integral of a backward domain.
            return C_mat

        if method is None or method == "auto":
            if self.c_method != "auto":
                method = self.c_method
            elif n_gauss is not None:
                method = "gauss_legendre"
            else:
                method, n_gauss = self._cell_rule(n1, t1, n2, t2)
        if method == "gauss_legendre":
            return _C_value_direct_gl(
                self.model,
                n1,
                t1,
                n2,
                t2,
                n_gauss=int(n_gauss or self.n_gauss),
            )
        if method == "graded":
            return _C_value_direct_gl(
                self.model,
                n1,
                t1,
                n2,
                t2,
                graded_levels=int(n_gauss or _GRADED_LEVELS[0]),
            )
        if method != "dblquad":
            raise ValueError(
                f"unknown c_method {method!r}; expected 'dblquad', "
                f"'gauss_legendre' or 'graded'"
            )

        from scipy.integrate import dblquad, quad as _quad

        # ``R`` is a full matrix whenever the linear operator is not diagonal
        # in the chosen component basis.  Contract
        #     C_{ab} = sum_{c,d} R_{ac}(t1,l1) kappa_{cd}(l1,l2) R_{bd}(t2,l2)
        # i.e. row ``a`` of R(t1,·) against kappa against row ``b`` of R(t2,·).
        # Using only R[a,a] is correct solely for diagonal R.
        def _row(t_obs: float, lam: float, idx: int) -> np.ndarray:
            rt = m.R_time(t_obs, lam)
            if m.iso_R:
                row = np.zeros(N)
                row[idx] = float(rt)
                return row
            return np.asarray(rt, dtype=float)[idx, :]

        # Integrate the rectangle ``[t_min, t1] × [t_min, t2]`` as the three
        # cusp-free pieces used by the Gauss-Legendre path (the two
        # triangles of the square ``[t_min, min(t1,t2)]²`` on either side
        # of ``λ1 = λ2``, plus the strip outside it) rather than in one
        # go.  Stationary κ² has a ``|λ1 − λ2|`` cusp on that diagonal,
        # and an adaptive rule straddling it both stalls (per-call cost
        # rising from 74 to 245 ms with ``t`` on the demo1 kernel) and
        # reports roundoff: measured 2e-6 relative error at
        # ``epsrel=1e-10`` against the closed form, versus 1e-10 for the
        # split.  The union of the pieces is the same rectangle, so a κ²
        # without a cusp is unaffected.
        def _split_dblquad(integrand) -> float:
            span = _c_rule_horizon(t_min, max(t1, t2)) - t_min
            if not self._kappa2_has_diagonal_cusp((n1, n2), span):
                val, _ = dblquad(integrand, t_min, t1, t_min, t2, **self.quad_opts)
                return val
            t_d = min(t1, t2)
            total, _ = dblquad(
                integrand,
                t_min,
                t_d,
                lambda l1: t_min,
                lambda l1: l1,
                **self.quad_opts,
            )
            val, _ = dblquad(
                integrand,
                t_min,
                t_d,
                lambda l1: l1,
                lambda l1: t_d,
                **self.quad_opts,
            )
            total += val
            if t1 > t2:
                val, _ = dblquad(
                    integrand,
                    t_d,
                    t1,
                    lambda l1: t_min,
                    lambda l1: t_d,
                    **self.quad_opts,
                )
                total += val
            elif t2 > t1:
                val, _ = dblquad(
                    integrand,
                    t_min,
                    t_d,
                    lambda l1: t_d,
                    lambda l1: t2,
                    **self.quad_opts,
                )
                total += val
            return total

        if m.diag_C:
            for a in range(N):

                def integrand(lam2: float, lam1: float, _a: int = a) -> float:
                    kappa_mat = np.asarray(
                        _kappa2_at(m, n1, lam1, n2, lam2), dtype=float
                    )
                    return float(_row(t1, lam1, _a) @ kappa_mat @ _row(t2, lam2, _a))

                C_mat[a, a] = _split_dblquad(integrand)
        else:
            for a in range(N):
                for b in range(N):

                    def integrand(
                        lam2: float, lam1: float, _a: int = a, _b: int = b
                    ) -> float:
                        kappa_mat = np.asarray(
                            _kappa2_at(m, n1, lam1, n2, lam2), dtype=float
                        )
                        return float(
                            _row(t1, lam1, _a) @ kappa_mat @ _row(t2, lam2, _b)
                        )

                    C_mat[a, b] = _split_dblquad(integrand)

        # --- White-noise (δ-correlated) component: 1-D integral ---
        if m.sigma2 is not None:
            t_upper = min(t1, t2)
            if m.diag_C:
                for a in range(N):

                    def w_integrand(tau: float, _a: int = a) -> float:
                        sig = np.asarray(_sigma2_at(m, n1, tau, n2), dtype=float)
                        return float(_row(t1, tau, _a) @ sig @ _row(t2, tau, _a))

                    wval, _ = _quad(
                        w_integrand,
                        t_min,
                        t_upper,
                        **self.quad_opts,
                    )
                    C_mat[a, a] += wval
            else:
                for a in range(N):
                    for b in range(N):

                        def w_integrand(tau: float, _a: int = a, _b: int = b) -> float:
                            sig = np.asarray(_sigma2_at(m, n1, tau, n2), dtype=float)
                            return float(_row(t1, tau, _a) @ sig @ _row(t2, tau, _b))

                        wval, _ = _quad(
                            w_integrand,
                            t_min,
                            t_upper,
                            **self.quad_opts,
                        )
                        C_mat[a, b] += wval

        return C_mat

    @_with_c_table_lock(bypass_direct=True)
    def C_at_batch(
        self,
        t1: np.ndarray,
        t2: np.ndarray,
        x1: np.ndarray | float,
        x2: np.ndarray | float,
    ) -> np.ndarray:
        """Batch-evaluate C at arbitrary ``(t1, t2, x1, x2)`` arrays.

        Dispatches on :attr:`homogeneity`:

        - ``'translation'``: C depends only on ``|x1 − x2|``.  Uses
          the 3-D ``(t1, t2, r)`` full-grid spline if built via
          ``precompute_C_table_translation(r_max=..., n_grid_r=...)``;
          otherwise uses a lazy per-r 2-D spline cache; otherwise
          (legacy 2-D spline only) falls back to
          :meth:`C_diagonal_batch`, where x is ignored.
        - ``'rotation'``: C depends only on ``x1 · x2 / (|x1| |x2|)``.
          Uses the 3-D ``(t1, t2, cos)`` spline or per-cos lazy cache.
        - ``'general'``: 4-D ``(t1, t2, x1, x2)`` spline, or a lazy
          per-pair 2-D cache.

        Args:
            t1, t2: Time arrays of shape ``(n,)``.
            x1, x2: Spatial coordinates, each one of: a scalar (one
                point for every sample); shape ``(n,)`` (one scalar
                position per sample); shape ``(d,)`` with ``d != n``
                (one fixed point in d dimensions); shape ``(n, d)``
                (one point per sample).  A 1-D array of length ``n`` is
                always read as ``n`` scalar positions, so a fixed
                d-vector on a batch of ``n == d > 1`` samples must be
                passed as ``(n, d)``, which
                :func:`_C_at_fixed_positions` does.

        Returns:
            ``(n, N)``, the diagonal C values per component, when
            ``model.diag_C``; ``(n, N, N)``, every entry, otherwise.

        Raises:
            ValueError: if a sample is outside the table it reads: a time
                outside ``[t_min, t_max]``, a separation past ``r_max`` or a
                position past ``x_max`` on a full spatial grid.  A value
                within rounding of a limit is read at the limit.
        """
        # Read-only views: the time-table fallback hands these arrays to a
        # C_diagonal_batch or C_matrix_batch that a subclass may override,
        # and the table branches to _lazy_lookup and
        # _closed_form_at_batch_diag (see _read_only_view).
        t1 = _read_only_view(np.atleast_1d(np.asarray(t1)))
        t2 = _read_only_view(np.atleast_1d(np.asarray(t2)))
        # The positions reach _lazy_lookup or _closed_form_at_batch_diag as
        # the caller's arrays (one object for both ends when the caller passed
        # one).  An override of either may write into them, so it gets
        # copies.  The integrators pass copies already (_C_at_fixed_positions)
        # and the package's own delegates only read them.
        if _overrides(
            self,
            PropagatorCache._lazy_lookup,
            PropagatorCache._closed_form_at_batch_diag,
        ):
            x1, x2 = _own_copy(x1), _own_copy(x2)

        # Closed-form-only: skip every spline and call the user's
        # analytical C function directly. Used by
        # ``Propagators(c_closed_form=..., c_closed_form_only=True)``;
        # gives machine-precision agreement with the analytical C
        # (no interpolation error). The vectorised contract is the
        # fast path; the per-sample fallback runs a Python loop and
        # is only practical for small sweeps.
        if self._closed_form_only:
            return self._closed_form_at_batch_diag(t1, t2, x1, x2)
        self._refuse_times_past_table(t1, t2)
        n = len(t1)

        x1_b = _positions_per_sample(x1, n)
        x2_b = _positions_per_sample(x2, n)

        if self.homogeneity == "translation":
            # Full-grid 3-D (t1, t2, r) spline takes precedence.
            if self._c_translation_splines is not None:
                r = _separation_batch(x1_b, x2_b)
                if self._c_translation_r_range is not None:
                    _refuse_past_table(
                        "r",
                        r,
                        *self._c_translation_r_range,
                        "Rebuild the propagators with a larger r_max, or "
                        "leave r_max out for a lazy table.",
                    )
                pts = np.stack([t1, t2, r], axis=-1)
                return self._assemble_C(
                    [itp(pts) for itp in self._c_translation_splines], n
                )
            if self._lazy_translation is not None:
                return self._lazy_lookup(
                    self._lazy_translation,
                    t1,
                    t2,
                    x1_b,
                    x2_b)
            # Fall back to legacy 2-D (t1, t2) spline, where x is
            # effectively ignored (r=0 assumed).  Matches behaviour
            # of users who only called the legacy
            # :meth:`precompute_C_table`.
            return _time_table_C_batch(self, t1, t2)

        if self.homogeneity == "rotation":
            if self._c_rotation_splines is not None:
                # cos per sample
                cosv = np.empty(n)
                for k in range(n):
                    cosv[k] = _rotation_cos(x1_b[k], x2_b[k])
                pts = np.stack([t1, t2, cosv], axis=-1)
                return self._assemble_C(
                    [itp(pts) for itp in self._c_rotation_splines], n
                )
            if self._lazy_rotation is not None:
                return self._lazy_lookup(
                    self._lazy_rotation,
                    t1,
                    t2,
                    x1_b,
                    x2_b)
            raise RuntimeError(
                "homogeneity='rotation' but no rotation table has "
                "been built — call precompute_C_table_rotation() first"
            )

        # homogeneity == "general"
        if self._c_general_interpolators is not None:
            # Full-grid general mode is built over a 1-D x axis
            # (precompute_C_table_general uses ``np.linspace(-x_max,
            # x_max, n_grid_x)``). Extending the grid to d dimensions
            # would yield a (2 + 2d)-D spline whose build cost scales
            # as ``n_grid_x ** (2d)``, exponentially expensive even
            # for d=2. Reject vector inputs in full-grid mode and
            # direct the user to lazy mode, which already supports
            # d-dim via dict-keyed memoisation.
            if x1_b.ndim > 1 or x2_b.ndim > 1:
                raise NotImplementedError(
                    "general-mode full-grid C tables only support "
                    "scalar (1-D) spatial coordinates because the "
                    "spline grid scales as n_grid_x**(2d). Use lazy "
                    "mode (omit x_max / n_grid_x in "
                    "precompute_C_table_general) for d-dim inputs."
                )
            if self._c_general_axes is not None:
                xs = self._c_general_axes[2]
                remedy = (
                    "Rebuild the propagators with a larger x_max, or leave "
                    "x_max out for a lazy table."
                )
                _refuse_past_table("x1", x1_b, xs[0], xs[-1], remedy)
                _refuse_past_table("x2", x2_b, xs[0], xs[-1], remedy)
            pts = np.stack([t1, t2, x1_b, x2_b], axis=-1)
            return self._assemble_C(
                [itp(pts) for itp in self._c_general_interpolators], n
            )
        if self._lazy_general is not None:
            return self._lazy_lookup(
                self._lazy_general,
                t1,
                t2,
                x1_b,
                x2_b)
        raise RuntimeError(
            "homogeneity='general' but no general table has been "
            "built — call precompute_C_table_general() first"
        )

    def _closed_form_at_batch_diag(
        self,
        t1: np.ndarray,
        t2: np.ndarray,
        x1,
        x2,
    ) -> np.ndarray:
        """Direct lookup for ``closed_form_only=True``: skips every
        spline, calls ``self._C_value_direct`` (the user's c_fn), and
        returns either per-sample diagonals or full matrices.

        When ``model.diag_C`` is true the return shape is ``(n, N)``.
        Otherwise the full-matrix return shape is ``(n, N, N)``.

        Two contracts:

        * **Vectorised** (``self._closed_form_vectorized = True``):
          single call ``c_fn(x1, t1, x2, t2) -> (n, N, N)``.  Recommended
          for sweep performance.
        * **Per-sample** (default): Python loop calling
          ``c_fn(x1_i, t1_i, x2_i, t2_i) -> (N, N)`` per sample.
          Always correct, but ~50-100x slower than the vectorised
          path on typical workloads; only practical for small
          point evaluations or testing.
        """
        N = self.model.n_components
        n = len(t1)

        # Per-sample arrays, so the loop body can always slice ``x1_b[i]``.
        x1_b = _positions_per_sample(x1, n)
        x2_b = _positions_per_sample(x2, n)

        if self._closed_form_vectorized:
            full = np.asarray(_C_value_direct_on_copies(self, x1_b, t1, x2_b, t2))
            if full.ndim != 3 or full.shape[0] != n:
                raise ValueError(
                    f"vectorised closed-form c_fn must return shape "
                    f"(n, N, N); got {full.shape} for n={n}, N={N}."
                )
            # Owned copies, never the hook's array or a view of it: the
            # integrators keep several lookups alive at once (one per C
            # factor), so a hook that fills and returns one preallocated
            # buffer would otherwise turn every earlier factor into the
            # last one.  The per-sample path below and C_value's memo
            # copy too.
            if not self.model.diag_C:
                return full.astype(float, copy=True)
            # Diagonal per sample: result[i, a] = full[i, a, a].
            return np.einsum("iaa->ia", full).astype(float, copy=True)

        # Per-sample fallback. Slow but always correct.
        if self.model.diag_C:
            result = np.empty((n, N), dtype=float)
            for i in range(n):
                xi = x1_b[i]
                xj = x2_b[i]
                C_mat = np.asarray(
                    _C_value_direct_on_copies(self, xi, t1[i], xj, t2[i])
                )
                result[i] = np.diag(C_mat)
            return result

        result_full = np.empty((n, N, N), dtype=float)
        for i in range(n):
            xi = x1_b[i]
            xj = x2_b[i]
            result_full[i] = np.asarray(
                _C_value_direct_on_copies(self, xi, t1[i], xj, t2[i])
            )
        return result_full

    def _lazy_lookup(
        self,
        lazy: "_LazyTimeSplineCache",
        t1: np.ndarray,
        t2: np.ndarray,
        x1: np.ndarray,
        x2: np.ndarray,
    ) -> np.ndarray:
        """Look up C via per-parameter 2-D lazy splines, grouping
        samples by memoization key so each distinct parameter value
        triggers at most one spline build.  ``(n, N)`` under ``diag_C``,
        ``(n, N, N)`` otherwise (see :meth:`_assemble_C`)."""
        n = len(t1)
        columns = [np.empty(n) for _ in self._c_table_entries()]
        if n == 1:
            splines = lazy.get_splines(x1[0], x2[0])
            for e, col in enumerate(columns):
                col[0] = splines[e](t1, t2, grid=False)[0]
            return self._assemble_C(columns, n)
        _, firsts, inverse, counts = np.unique(
            np.column_stack((x1, x2)),
            axis=0,
            return_index=True,
            return_inverse=True,
            return_counts=True,
        )
        order = np.argsort(np.asarray(inverse).reshape(-1), kind="stable")
        samples = np.split(order, np.cumsum(counts)[:-1])
        seen: dict = {}
        for k, at_pair in zip(firsts, samples):
            key = lazy._make_key(x1[k], x2[k])
            seen.setdefault(key, (k, []))[1].append(at_pair)
        for rep_k, parts in seen.values():
            splines = lazy.get_splines(x1[rep_k], x2[rep_k])
            sel = np.concatenate(parts)
            t1_sel = t1[sel]
            t2_sel = t2[sel]
            for e, col in enumerate(columns):
                col[sel] = splines[e](t1_sel, t2_sel, grid=False)
        return self._assemble_C(columns, n)


# ---------------------------------------------------------------------------
# Step 4: Contraction & Integration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DynamicCouplingPromise:
    """Defers coupling-tensor materialisation to QMC-sample time.

    When any entry in ``coupling_values`` is a callable (e.g. a
    spacetime-dependent non-local vertex such as demo2's
    ``κ^{(3)}(x₁,t₁; x₂,t₂; x₃,t₃)``), the usual pre-QMC
    :meth:`DiagramTerm.evaluate_coupling` path doesn't apply, since
    the callable's output changes with each sample's QMC time
    coordinates.  This class packages everything needed for the
    per-sample path:

    - the list of static (``ndarray``) symbol values,
    - the dynamic (callable) values, keyed by **leg order**: each
      distinct ``(name, spatial_args)`` occurrence of a callable symbol
      in the ``coupling_sum`` has its own key (``K@0``, ``K@1``, ...;
      see :func:`~sft_wick.perturbation._split_callable_occurrences`),
    - for each key, the ψ-leg spatial labels in that occurrence's leg
      order, so we can look up each leg's time and position per sample,
    - the parent :class:`DiagramTerm` with its ``coupling_sum``
      rewritten to those keys, so that every term reads the tensor
      evaluated at its own legs.

    The per-sample evaluator :meth:`evaluate_at` materialises the
    dynamic tensors using the sample's ``(times, positions)`` and
    then delegates to the static-path
    :meth:`DiagramTerm.evaluate_coupling` with a fully-numeric
    ``coupling_values`` dict, so the contraction code stays the
    same.
    """

    #: The parent :class:`DiagramTerm`, with each callable symbol in its
    #: ``coupling_sum`` renamed to its per-leg-order key (see
    #: :meth:`DiagramTerm.build_integrand`).
    diagram_term: Any

    #: Static coupling values: already materialised arrays.
    static_values: dict

    #: Dynamic coupling values: a mapping ``key -> callable(n_list,
    #: t_list)`` returning an ``ndarray``.  One callable appears under
    #: one key per leg order at which its symbol occurs.
    dynamic_values: dict

    #: Per-key tuple of ψ-leg spatial labels, in the leg order of that
    #: occurrence in the diagram's ``coupling_sum``.
    spatial_args_by_name: dict

    #: Component-index pins forwarded from ``build_integrand``.
    fixed_indices: dict

    def evaluate_at(
        self,
        times: dict,
        positions: dict,
    ) -> np.ndarray:
        """Materialise the dynamic callables at this sample's
        ``(times, positions)`` and return the per-sample
        ``coupling_array``.

        Args:
            times: ``{spatial_label: time_value}`` for all spatial
                labels referenced by any dynamic symbol's legs.
            positions: ``{spatial_label: position_value}`` same.
        """
        sample_cv = dict(self.static_values)
        for name, fn in self.dynamic_values.items():
            legs = self.spatial_args_by_name[name]
            t_list = np.array([times[s] for s in legs], dtype=float)
            n_list = np.array([positions[s] for s in legs], dtype=float)
            if getattr(fn, "vectorized", False):
                # A callable declared under the BATCHED contract expects
                # ``(m_legs, n_samples)`` and returns
                # ``(n_samples,) + kappa_shape``.  Calling it with the
                # per-sample ``(m_legs,)`` arrays instead would hand it the
                # wrong contract silently, and some such callables
                # broadcast and return a plausible wrong shape rather
                # than raising.  Run it
                # as a batch of one and unwrap.  ``np.array`` copies, here
                # and below: the tensors of every symbol stay alive until
                # the contraction, so a callable that fills and returns one
                # buffer would give every symbol the last one's values.
                stacked = np.array(fn(n_list[:, None], t_list[:, None]))
                if stacked.shape[0] != 1:
                    raise ValueError(
                        f"vectorized callable {name!r} returned shape "
                        f"{stacked.shape}; expected a leading axis of "
                        f"length 1 for a single-sample evaluation."
                    )
                sample_cv[name] = stacked[0]
            else:
                sample_cv[name] = np.array(fn(n_list, t_list))
        return self.diagram_term.evaluate_coupling(
            sample_cv,
            self.fixed_indices,
        )

    @cached_property
    def _scalar_probe_candidate(self):
        """Only immutable structure is cached; each numeric proof stays live."""
        from .perturbation import DiagramTerm
        from .expressions import Product, Sum

        dt = self.diagram_term
        if type(dt) is not DiagramTerm:
            return False
        expr = dt.coupling_sum
        return (
            type(expr) is Sum and type(expr.terms) is tuple and len(expr.terms) >= 4
        ) or (
            type(expr) is Product
            and type(expr.factors) is tuple
            and len(expr.factors) >= 4
        )

    def evaluate_at_batch(
        self,
        label_t: dict,
        label_x: dict,
        n_samples: int,
    ) -> np.ndarray:
        """Vectorised batch evaluator, returning the per-sample
        coupling as a complex array of shape ``(n_samples,) +
        prop_shape``, where ``prop_shape`` is the shape of the
        diagram's surviving :attr:`DiagramTerm.propagator_indices`
        (so ``(n_samples,)`` when the contraction is fully scalar).

        ``label_t`` and ``label_x`` map every spatial label appearing
        in any dynamic symbol's legs to a ``(n_samples,)`` time
        array / position respectively. Each ``label_x`` entry may be:

        * a scalar (the historical / 1-D translation case), which produces
          a per-leg broadcast of shape ``(n_samples,)``;
        * a ``(d,)`` vector (e.g. a 3-D unit vector under
          ``homogeneity='rotation'``), which produces a per-leg broadcast
          of shape ``(n_samples, d)``.

        The user callable then sees per-leg slices of shape ``(m,)`` or
        ``(m, d)`` respectively (or, in the vectorised contract below,
        ``(m, n_samples)`` / ``(m, n_samples, d)``). All legs of one
        symbol must have the same position shape; mixing scalar and
        vector legs raises from ``np.stack``.

        Per-symbol fast path: when the user marks a callable
        ``vectorized=True`` (e.g. via
        :class:`~sft_wick.workflow.specs.NonLocalVertex(coupling_vectorized=True)`
        or by setting ``fn.vectorized = True``), the wrapped
        callable receives ``(m_legs, n_samples)`` arrays (or
        ``(m_legs, n_samples, d)`` for d-dim positions) in a single
        call and returns a tensor of shape
        ``(n_samples,) + (N,)*order``. Otherwise the callable is
        called directly, once per sample: ``n_samples`` calls per leg
        order, whether or not the contraction falls back to the
        per-sample loop described next.

        Either way, the symbolic contraction itself runs once over
        the whole sample axis via
        :meth:`DiagramTerm.evaluate_coupling_batched`, falling back
        to a per-sample :meth:`DiagramTerm.evaluate_coupling` loop
        when the batched evaluator meets a node type it cannot
        handle.

        **Propagator-indexed output.**  When the contraction does not
        collapse to a scalar (a κ leg index survives onto a C
        propagator, as in demo2's order-4 F³κ³ diagrams), the
        returned array keeps those axes.  Callers must then contract
        it against the C-propagator product one index assignment at a
        time, exactly as the static branch does; see
        :meth:`DiagramIntegrand._dynamic_values`.  Before 0.4.0 this
        case raised ``NotImplementedError``; the static-vs-dynamic
        agreement that replaced it is locked by ``DC1`` in
        ``tests/test_dynamic_coupling.py``.
        """
        # Pre-build (m, n_samples) leg arrays once per symbol, so the
        # per-sample loop only does scalar slicing.
        per_symbol_legs: dict = {}
        for name in self.dynamic_values:
            legs = self.spatial_args_by_name[name]
            t_2d = np.stack(
                [np.asarray(label_t[s], dtype=float) for s in legs],
                axis=0,
            )  # shape (m, n_samples)
            leg_x_arrs = []
            for s in legs:
                x_val = np.asarray(label_x[s], dtype=float)
                # Positions per leg are *fixed* across samples (they
                # are the integration's external coordinates), so we
                # broadcast a leading sample axis of length n_samples.
                #
                # Two regimes:
                # * scalar position (x_val.ndim == 0): broadcast to
                #   (n_samples,), the historical case; produces a
                #   final n_arr of shape (m, n_samples) and a per-
                #   sample slice of shape (m,) for the user callable.
                # * d-dim vector position (x_val.ndim >= 1): broadcast
                #   to (n_samples, *x_val.shape); produces a final
                #   n_arr of shape (m, n_samples, *vec_shape) and a
                #   per-sample slice of shape (m, *vec_shape) for the
                #   user callable.  The user callable is responsible
                #   for handling its own per-leg position shape.
                if x_val.ndim == 0:
                    leg_x_arrs.append(np.full((n_samples,), float(x_val)))
                else:
                    leg_x_arrs.append(
                        np.broadcast_to(x_val[None, ...], (n_samples,) + x_val.shape)
                    )
            # Mixing scalar and vector legs (or different vector dims
            # across legs) makes ``np.stack`` raise, a clear shape
            # error that is more useful than a silent broadcast.
            n_arr = np.stack(leg_x_arrs, axis=0)
            # scalar legs -> (m, n_samples)
            # d-dim legs  -> (m, n_samples, *vec_shape)
            per_symbol_legs[name] = (n_arr, t_2d)

        # Build each dynamic symbol's per-sample tensors once, as a stack
        # of shape (n_samples, *kappa_shape): one call for a vectorised
        # callable, one call per sample for any other.  The sample-0
        # probe, the batched contraction and the per-sample fallback
        # loop below all read these stacks, so no sample is evaluated
        # twice.
        per_sample_tensors: dict = {}
        for name, fn in self.dynamic_values.items():
            n_arr, t_2d = per_symbol_legs[name]
            if getattr(fn, "vectorized", False):
                # A copy, as in :meth:`evaluate_at`: every stack stays alive
                # until the contraction.
                stacked = np.array(fn(n_arr, t_2d))
                if stacked.shape[0] != n_samples:
                    raise ValueError(
                        f"vectorized callable {name!r} returned shape "
                        f"{stacked.shape}; expected leading axis of "
                        f"length n_samples={n_samples}."
                    )
            else:
                sample0 = np.asarray(fn(n_arr[:, 0], t_2d[:, 0]))
                stacked = np.empty(
                    (n_samples,) + sample0.shape,
                    dtype=sample0.dtype,
                )
                stacked[0] = sample0
                for s in range(1, n_samples):
                    stacked[s] = np.asarray(fn(n_arr[:, s], t_2d[:, s]))
            per_sample_tensors[name] = stacked

        # Keep scalar-first errors unless native shape/index/arithmetic checks
        # prove sample zero succeeds. No tensor callbacks are repeated.
        sample_cv0 = dict(self.static_values)
        for name, stacked in per_sample_tensors.items():
            sample_cv0[name] = stacked[0]
        prop_shape = None
        if self._scalar_probe_candidate:
            from ._coupling_probe import known_scalar_shape

            prop_shape = known_scalar_shape(
                self.diagram_term,
                sample_cv0,
                self.fixed_indices,
                n_samples,
            )
        coup0 = None
        if prop_shape is None:
            coup0 = np.asarray(
                self.diagram_term.evaluate_coupling(
                    sample_cv0,
                    self.fixed_indices,
                )
            )
            prop_shape = coup0.shape
        out_shape = (n_samples,) + prop_shape

        # ------------------------------------------------------------
        # Vectorised fast path (default).
        # ------------------------------------------------------------
        # Contract the stacks with one call to
        # ``DiagramTerm.evaluate_coupling_batched``, replacing the
        # inner ``n_samples`` calls to ``_eval_symbolic`` with one
        # vectorised pass.
        #
        # If the symbolic ``coupling_sum`` contains a node type the
        # batched evaluator cannot handle (e.g. a ``Propagator`` or
        # ``IntegralOver`` slipped into a coupling expression), the
        # batched path raises ``NotImplementedError`` and we fall
        # back to the original per-sample loop below.  This mirrors
        # the safety net documented in
        # :func:`sft_wick.perturbation._eval_symbolic_batched`.
        batched_cv = {**self.static_values, **per_sample_tensors}
        try:
            couplings = self.diagram_term.evaluate_coupling_batched(
                batched_cv,
                n_samples=n_samples,
                fixed_indices=self.fixed_indices,
            )
            # ``evaluate_coupling_batched`` returns shape
            # ``(n_samples,) + prop_shape``.  Cross-check it against
            # the shape the sample-0 probe produced: a mismatch means
            # the batched evaluator disagreed with the scalar one, and
            # the scalar loop below is the trustworthy route.
            if couplings.shape != out_shape:
                raise NotImplementedError(
                    "evaluate_coupling_batched returned shape "
                    f"{couplings.shape}, expected {out_shape}; "
                    "falling back to the per-sample loop."
                )
            return np.ascontiguousarray(couplings).astype(complex, copy=False)
        except NotImplementedError:
            pass  # fall through to scalar per-sample loop below

        if coup0 is None:
            coup0 = np.asarray(
                self.diagram_term.evaluate_coupling(
                    sample_cv0,
                    self.fixed_indices,
                )
            )
            out_shape = (n_samples,) + coup0.shape
        couplings = np.empty(out_shape, dtype=complex)
        couplings[0] = coup0
        for s in range(1, n_samples):
            sample_cv = dict(self.static_values)
            for name, stacked in per_sample_tensors.items():
                sample_cv[name] = stacked[s]
            couplings[s] = np.asarray(
                self.diagram_term.evaluate_coupling(
                    sample_cv,
                    self.fixed_indices,
                )
            )
        return couplings


@dataclass(frozen=True)
class DiagramIntegrand(CoreDiagramIntegrand):
    """A prepared diagram with table, callable-coupling and optional solver support."""

    diagram_term: DiagramTerm
    _contraction_max_bytes: int = DEFAULT_CONTRACTION_MAX_BYTES

    @staticmethod
    def _own_batch(cache, name, value):
        return _owned_batch(cache, name, value)

    @staticmethod
    def _lookup_positions(cache, name, left, right):
        return _c_lookup_positions(cache, name, left, right)

    @staticmethod
    def _r_times(cache, times):
        return _r_product_times(cache, times)

    def _check_table(self, cache, directions):
        if _time_only_table(cache):
            _require_time_table_holds(cache, self._c_position_pairs(directions))

    def _try_dense_contraction(self, *args):
        if _native_dense_integrand(self):
            return try_static_contraction(*args, self._contraction_max_bytes)
        return None

    _batch_reduction_helpers = tuple(
        (name, inspect.getattr_static(CoreDiagramIntegrand, name))
        for name in ("_r_factor", "_c_product", "_resolve_component")
    )

    def _require_c_sees_positions(
        self, cache: Any, positions: Any, direction: Any
    ) -> None:
        """:func:`_require_time_table_holds` at this diagram's positions."""
        if _time_only_table(cache):
            group_x = self._resolve_group_x(self.spatial, positions, direction)
            _require_time_table_holds(cache, self._c_position_pairs(group_x))

    def _c_kink_at(
        self, cache: Any, t_min: float, t_max: float, positions: Any, direction: Any
    ) -> bool:
        """:func:`_c_has_diagonal_kink` for this diagram: an undeclared
        closed-form C is probed on ``[t_min, t_max]``, where ``t_max`` is the
        time ceiling of the domain (:func:`_resolve_external_times`), so a
        pinned external past ``t_final`` is covered, at the positions the
        integrators read this diagram's C propagators at, which are the
        position of the table on a time-only table and the positions of the
        direction groups on any other cache, and so is a κ² that declares
        nothing.  No C propagator, no question."""
        spatial = self.spatial
        if not spatial.c_propagators:
            return False
        kernel = getattr(getattr(cache, "model", None), "kappa2", None)
        if not _c_kink_is_probed(cache) and (
            kernel is None or getattr(kernel, "has_diagonal_cusp", None) is not None
        ):
            return _c_has_diagonal_kink(cache)
        if _time_only_table(cache):
            at_table = getattr(cache, "_c_table_direction", direction)
            pairs = [(at_table, at_table)]
        else:
            group_x = self._resolve_group_x(spatial, positions, direction)
            pairs = self._c_position_pairs(group_x)
        return _c_has_diagonal_kink(cache, (t_min, t_max), tuple(pairs))

    def _c_lookup(
        self, cache: Any, positions: Any, direction: Any, where: str
    ) -> Callable:
        """``(sp_l, sp_r, t_l, t_r) -> C batch``: at the positions of the two
        direction groups on a cache with a spatial table, by time on any
        other."""
        if not _cache_has_spatial_table(cache):
            return lambda _sp_l, _sp_r, t_l, t_r: _time_table_C_batch(cache, t_l, t_r)
        group_x = self._resolve_group_x(self.spatial, positions, direction, where=where)
        at = self.spatial.direction_map

        def lookup(sp_l: str, sp_r: str, t_l: np.ndarray, t_r: np.ndarray):
            return _C_at_fixed_positions(
                cache, t_l, t_r, group_x[at[sp_l]], group_x[at[sp_r]]
            )

        return lookup

    def _batch_reduction_memos(
        self,
        couplings: np.ndarray,
        c_batches: list,
        r_batches: list,
        r_product: np.ndarray,
        jacobians: np.ndarray | None,
        prop_idx: tuple,
    ) -> tuple[dict | None, dict | None]:
        """Empty, invocation-local reduction memos, or the original path.

        No numeric reduction or support scan happens here. Ordinary labels
        establish whether a reduction can recur; the original loop still
        resolves every assignment and validates only the factors it reaches.
        Subclasses/object arrays and custom index metadata can mutate borrowed
        buffers while being inspected, so retain their uncached behavior.
        """
        if (
            type(self) is not DiagramIntegrand
            or not prop_idx
            or type(self.fixed_indices) is not dict
        ):
            return None, None
        # A cheap, pure structural rejection precedes the full cache guards.
        # It neither reads numerical arrays nor invokes custom metadata.
        if (
            type(prop_idx) is not tuple
            or any(
                type(item) is not tuple or len(item) != 2 or type(item[0]) is not str
                for item in prop_idx
            )
            or any(type(label) is not str for label in self.fixed_indices)
        ):
            return None, None
        names = {name for name, _ in prop_idx}
        fi = self.fixed_indices

        def resolved(label):
            if type(label) is not str:
                return False
            if label in names:
                return True
            if label in fi:
                return type(fi[label]) is int or type(fi[label]) is bool
            return is_literal_component(label)

        if all(resolved(il) and resolved(ir) for _, il, ir in c_batches) and all(
            resolved(il) and resolved(ir) for _, il, ir, _ in r_batches
        ):
            return None, None
        for name, native in DiagramIntegrand._batch_reduction_helpers:
            if (
                name in self.__dict__
                or inspect.getattr_static(DiagramIntegrand, name) is not native
            ):
                return None, None
        index_types = (
            int,
            bool,
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
        )
        if (
            type(prop_idx) is not tuple
            or any(
                type(item) is not tuple
                or len(item) != 2
                or type(item[0]) is not str
                or type(item[1]) not in index_types
                for item in prop_idx
            )
            or not any(dim > 1 for _, dim in prop_idx)
        ):
            return None, None
        fi = self.fixed_indices
        labels = [name for name, _ in prop_idx]
        labels.extend(fi)
        labels.extend(label for _, il, ir in c_batches for label in (il, ir))
        labels.extend(label for _, il, ir, _ in r_batches for label in (il, ir))
        if any(label is not None and type(label) is not str for label in labels) or any(
            value is not None and type(value) not in index_types
            for value in fi.values()
        ):
            return None, None
        idx = {**fi, **{name: 0 for name, _ in prop_idx}}

        def unresolved(label):
            return self._resolve_component(label, idx) is None

        has_c = any(
            (il is None and ir is None) or unresolved(il) or unresolved(ir)
            for _, il, ir in c_batches
        )
        has_r = any(
            not (il and ir) or unresolved(il) or unresolved(ir)
            for _, il, ir, _ in r_batches
        )
        if not (has_c or has_r):
            return None, None
        from .perturbation import DiagramTerm

        if (
            type(self.diagram_term) not in (DiagramTerm, SimpleNamespace)
            or type(self._e_psi) not in index_types
        ):
            return None, None
        arrays = [couplings, r_product]
        if jacobians is not None:
            arrays.append(jacobians)
        arrays.extend(c for c, _, _ in c_batches)
        arrays.extend(array for r, _, _, nz in r_batches for array in (r, nz))
        if any(
            type(array) is not np.ndarray or array.dtype.kind not in "biufc"
            for array in arrays
        ):
            return None, None
        return ({} if has_r else None), ({} if has_c else None)

    def make_scipy_integrand(
        self,
        external_times: dict[str, float],
        external_directions: dict[str, Any],
        cache: PropagatorCache,
    ) -> Callable:
        """Return a callable for ``scipy.integrate.nquad``.

        The returned function accepts the integration time variables as
        positional arguments in the order of
        ``spatial.time_integration_vars`` and returns the integrand value.
        External times and directions are baked in.

        Args:
            external_times: ``{point_name: time}`` for external spatial points.
            external_directions: ``{direction_var: value}`` for all independent
                direction variables, or the point-keyed spelling of
                :meth:`evaluate`.
            cache: A :class:`PropagatorCache`.

        Returns:
            Callable ``f(*time_args) → float``.  A spacetime-dependent
            (callable) coupling is evaluated at every call, as in
            :meth:`integrate_moment_nquad`.
        """
        spatial = self.spatial
        int_vars = spatial.time_integration_vars
        dyn = self.dynamic_coupling is not None
        at = spatial.direction_map
        groups = {at[p]: x for p, x in external_directions.items() if p in at}
        leg_x = self._legs_at({**groups, **external_directions}, 0.0) if dyn else None

        def integrand(*time_args: float) -> float:
            times = dict(external_times)
            for var, val in zip(int_vars, time_args):
                times[var] = val
            ca = self.dynamic_coupling_array(times, leg_x) if dyn else None
            result = self.evaluate(times, external_directions, cache, coupling_array=ca)
            return _real_or_raise(result, self._e_psi, where=" (make_scipy_integrand)")

        return integrand

    def integration_bounds(
        self,
        external_times: dict[str, float],
        t_min: float,
    ) -> list:
        """Return integration bounds for ``scipy.integrate.nquad``.

        Time ordering constraints from R causality translate to
        variable-dependent bounds.  For ``nquad``, bounds can be callables.

        The variables are ordered as ``spatial.time_integration_vars``,
        which :func:`_topological_sort_times` emits **earliest time first**,
        so ``int_vars[0]`` is scipy's *innermost* integral.

        The domain is :func:`_causal_bounds` with the latest external time as
        ceiling, and the ranges are :func:`_nquad_ranges`, as in
        :meth:`integrate_moment_nquad`.

        Args:
            external_times: Time of each external point.
            t_min: The lower time limit, ``t_min`` of the propagator model.
                It has no default: this method holds no cache to read it from.

        Returns:
            List of bounds, one per integration variable.  Each is either
            ``(lo, hi)`` or a callable for dependent bounds.
        """
        int_vars = list(self.spatial.time_integration_vars)
        ceiling = max(external_times.values()) if external_times else 1.0
        bounds = _causal_bounds(
            self.spatial, list(reversed(int_vars)) if self.spatial.time_lags else int_vars,
            (), external_times, ceiling, ceiling, t_min
        )
        return _nquad_ranges(bounds, int_vars)

    def to_latex(self) -> str:
        r"""Render the decomposed integrand with explicit coordinates.

        Shows direction identifications, time-ordered integrals,
        factored R product, and the component sum over C propagators.
        """
        from .expressions import _latex_index

        spatial = self.spatial
        dt = self.diagram_term
        parts: list[str] = []

        # --- Direction identification note ---
        for group in spatial.direction_groups:
            if len(group) > 1:
                rep = None
                for p in sorted(group):
                    if p in spatial.external_points:
                        rep = p
                        break
                if rep is None:
                    rep = sorted(group)[0]
                others = sorted(group - {rep})
                if others:
                    parts.append(
                        rf"\text{{[all directions}} = \hat{{n}}_{{{_latex_index(rep)}}}]"
                    )

        # Aliased labels still appear in R and C, although their clocks
        # are absent from the integration measure.
        clock_relations = [
            rf"t_{{{_latex_index(label)}}}=t_{{{_latex_index(root)}}}"
            for label, root in spatial.equal_time_aliases
        ]
        for label, root, lag in spatial.time_lags:
            amount = str(lag)
            if "e" in amount:
                mantissa, exponent = amount.split("e")
                amount = rf"{mantissa}\times 10^{{{int(exponent)}}}"
            clock_relations.append(
                rf"t_{{{_latex_index(label)}}}=t_{{{_latex_index(root)}}}-{amount}"
            )
        if clock_relations:
            parts.append(r"\left[" + r",\; ".join(clock_relations) + r"\right]")

        # --- Time-ordered integrals ---
        body_parts: list[str] = []

        # R product
        r_strs = []
        for sl, sr in _kept_r_propagators(spatial):
            r_strs.append(rf"R(t_{{{_latex_index(sl)}}}, t_{{{_latex_index(sr)}}})")
        if r_strs:
            body_parts.append(" ".join(r_strs))

        # Summation + C factors
        prop_idx = dt.propagator_indices
        sum_prefix = ""
        for name, dim in prop_idx:
            sum_prefix += rf"\sum_{{{_latex_index(name)}=1}}^{{{dim}}} "

        c_strs = []
        for sp_l, sp_r, il, ir in spatial.c_propagators:
            dir_l = spatial.direction_map[sp_l]
            dir_r = spatial.direction_map[sp_r]
            idx_str = ""
            if il is not None and ir is not None:
                idx_str = f"_{{{_latex_index(il)}{_latex_index(ir)}}}"
            c_strs.append(
                rf"C{idx_str}({dir_l}, t_{{{_latex_index(sp_l)}}};\, "
                rf"{dir_r}, t_{{{_latex_index(sp_r)}}})"
            )

        coeff_str = r"\mathrm{coeff}"
        if prop_idx:
            idx_sub = ",".join(_latex_index(n) for n, _ in prop_idx)
            coeff_str = rf"\mathrm{{coeff}}_{{{idx_sub}}}"

        inner = rf"{sum_prefix}{coeff_str} " + " ".join(c_strs)
        body_parts.append(inner)

        body = r" \cdot ".join(body_parts)

        # Wrap with time integrals
        for var in reversed(list(spatial.time_integration_vars)):
            body = rf"\int \mathrm{{d}}t_{{{_latex_index(var)}}}\, {body}"

        result = body
        if parts:
            result = " ".join(parts) + r" \quad " + body

        return result

    def integrate_moment_qmc(
        self,
        lambda_f: float,
        cache: PropagatorCache,
        t_min: float | None = None,
        direction: Any = 0,
        n_samples: int = 2**14,
        seed: int | None = None,
        positions: dict[str, float] | None = None,
        integrate_over: Any = None,
        external_times: dict[str, float] | None = None,
        *,
        _estimate_error: bool = True,
        _observe_weights: Callable | None = None,
    ) -> tuple[float, float]:
        """Integrate over all time variables using Quasi-Monte Carlo.

        Scalar-loop sibling of
        :meth:`integrate_moment_qmc_vectorized`; see that method's
        docstring for the ``integrate_over`` kwarg semantics.
        """
        from .ext.qmc import integrate_moment_qmc

        return integrate_moment_qmc(
            self, lambda_f, cache,
            t_min=t_min, direction=direction, n_samples=n_samples,
            seed=seed, positions=positions, integrate_over=integrate_over, external_times=external_times,
            _estimate_error=_estimate_error, _observe_weights=_observe_weights,
        )

    def integrate_moment_qmc_vectorized(
        self,
        lambda_f: float,
        cache: PropagatorCache,
        t_min: float | None = None,
        direction: Any = 0,
        n_samples: int = 2**14,
        seed: int | None = None,
        positions: dict[str, float] | None = None,
        integrate_over: Any = None,
        external_times: dict[str, float] | None = None,
        qmc_coupling_chunk_size: int | None = None,
        *,
        _estimate_error: bool = True,
        _observe_weights: Callable | None = None,
    ) -> tuple[float, float]:
        """Vectorized QMC integration, with no Python loop over samples.

        Same algorithm as :meth:`integrate_moment_qmc` but evaluates
        all Sobol samples simultaneously using batch propagator lookups.
        Requires ``precompute_C_table`` for the batch C evaluation.

        For the ``iso_R + diag_C`` case with scalar coupling (no
        propagator indices), the integrand at each sample is::

            coupling × prod_R R(t_l, t_r) × prod_C C_diag(t_l, t_r)

        where all R and C values are looked up in batch.

        Args:
            qmc_coupling_chunk_size: Optional positive maximum rows per
                dynamic coupling batch. Every raw symbol callback must be
                sample-separable with stable dtype and trailing shape; a
                ``vectorized=True`` attribute alone does not establish this.
                ``None`` keeps the original single call. Static couplings,
                zero-dimensional integrals and caps at least ``n_samples``
                keep their original path. R/C, contracted coupling output,
                samples and final statistics still use the complete batch.
                See :doc:`/user_guide/workflow` for callback and memory limits.
            positions: Optional mapping ``{point_name: spatial_coord}``
                (e.g. ``{'x': 0.0, 'y': 0.5}``).  When the cache has a
                spatial table built (any :attr:`~PropagatorCache.homogeneity`
                kind), the x-coordinate of each propagator endpoint is
                derived from its direction group's external-point
                position and flows through ``cache.C_at_batch``.  A
                zero-dimensional diagram passes it to ``C_value``.  A
                time-only table has no x-dependence and does not read it.
                A callable coupling reads it on every cache.
            integrate_over: Controls which **external** points have
                their time integrated over ``[t_min, lambda_f]``.

                - ``None`` (default, physics observable):
                  **all externals held fixed at ``lambda_f``**.
                  This gives the equal-time correlator
                  ``⟨φ(t_f) φ(t_f)⟩`` that demo notebooks and MC
                  data compare against.
                - ``"all"``: all externals integrated, giving the
                  time-integrated moment
                  ``⟨∫₀^{t_f}φ(t) dt · ∫₀^{t_f}φ(t') dt'⟩``.
                  Useful e.g. for weak-lensing line-of-sight
                  integrals of the Sachs field.
                - Iterable of external point names (subset):
                  those listed are integrated, the rest fixed at
                  ``lambda_f``.  Enables mixed observables such as
                  an integrated source × a detector field.

                Internal vertex times are always integrated; their
                causal parent-map uses the (possibly fixed)
                external times as upper bounds.

        Returns:
            ``(estimate, std_error)``
        """
        from .ext.qmc import integrate_moment_qmc_vectorized

        return integrate_moment_qmc_vectorized(
            self, lambda_f, cache,
            t_min=t_min, direction=direction, n_samples=n_samples,
            seed=seed, positions=positions, integrate_over=integrate_over, external_times=external_times, qmc_coupling_chunk_size=qmc_coupling_chunk_size,
            _estimate_error=_estimate_error, _observe_weights=_observe_weights,
        )

    def integrate_moment_nquad(
        self,
        lambda_f: float,
        cache: PropagatorCache,
        t_min: float | None = None,
        direction: Any = 0,
        positions: dict[str, float] | None = None,
        integrate_over: Any = None,
        external_times: dict[str, float] | None = None,
        _extra_orderings: tuple = (),
        _extra_bounds: tuple = (),
        _shifted_panel: ShiftedBounds | None = None,
    ) -> tuple[float, float]:
        """Integrate over time variables using nested adaptive
        quadrature.

        The time domain is split where the integrand is kinked, as in
        :meth:`integrate_moment_gauss_legendre`: each consistent order of
        the kink pairs is integrated as its own causal sub-simplex
        (``_extra_orderings``), a kink against an external point pinned at
        a fixed time cuts the variable's range in two (``_extra_bounds``),
        the split repeats inside each piece until no kink is left, and the
        values and error estimates are added.  Each piece is smooth, so the
        adaptive rule reaches its tolerance without subdividing along a
        kink.  A diagram with no kink takes the unsplit path unchanged.

        See :meth:`integrate_moment_qmc_vectorized` for the
        ``integrate_over`` kwarg semantics (external-time partition
        into integrated vs fixed-at-``lambda_f``).

        A spacetime-dependent (callable) coupling is evaluated at every
        point the quadrature visits, through
        :meth:`dynamic_coupling_array`, as the scalar QMC loop does: the
        callable is called once per integrand evaluation and per coupling
        symbol (one per leg order and leg set, see
        :meth:`~sft_wick.perturbation.DiagramTerm.build_integrand`).
        """
        from scipy.integrate import nquad as _nquad

        t_min = self._admit(cache, t_min, positions, direction)
        spatial = self.spatial
        int_vars = list(spatial.time_integration_vars)
        ext_integrated, fixed_times, t_ceiling = self._split_externals(
            integrate_over, lambda_f, external_times
        )

        directions = self._resolve_group_x(
            spatial,
            positions,
            direction,
            where="DiagramIntegrand.integrate_moment_nquad",
        )

        if not int_vars and not ext_integrated:
            val = self._evaluate_zero_dimensional(
                lambda_f,
                cache,
                direction=direction,
                positions=positions,
                external_times=external_times,
            )
            return (val, 0.0)

        # A spacetime-dependent (callable) coupling leaves the static
        # ``coupling_array`` as a zeros placeholder, so every point the
        # quadrature visits materialises its own coupling tensor, as the
        # scalar QMC loop does.  Up to 0.5.0 this method refused callable
        # couplings instead (before 2026-04 it silently returned 0).
        dyn = self.dynamic_coupling is not None
        leg_x = (
            self._leg_positions(
                positions, direction, where="DiagramIntegrand.integrate_moment_nquad"
            )
            if dyn
            else None
        )

        # Split at kinks until none is left (see
        # integrate_moment_gauss_legendre).  An extra ordering bounds its
        # earlier variable by the later one, so the internals are re-sorted
        # innermost-first under the orderings added so far.
        time_orderings = list(spatial.time_orderings) + list(_extra_orderings)
        c_kink = _shifted_panel is None and self._c_kink_at(
            cache, t_min, t_ceiling, positions, direction
        )
        split = None if _shifted_panel is not None else self._sum_kink_pieces(
            lambda orderings, cuts, **panel: self.integrate_moment_nquad(
                lambda_f,
                cache,
                t_min=t_min,
                direction=direction,
                positions=positions,
                integrate_over=ext_integrated,
                external_times=external_times,
                _extra_orderings=orderings,
                _extra_bounds=cuts,
                **panel,
            ),
            c_kink,
            time_orderings,
            fixed_times,
            t_min,
            t_ceiling,
            lambda_f,
            ext_integrated,
            _extra_orderings,
            _extra_bounds,
        )
        if split is not None:
            return split
        if _extra_orderings:
            int_vars = _topological_sort_times(
                tuple(spatial.time_integration_vars), time_orderings
            )
        bounds = _shifted_panel or _causal_bounds(
            spatial,
            int_vars,
            ext_integrated,
            fixed_times,
            lambda_f,
            t_ceiling,
            t_min,
            orderings=time_orderings,
            cuts=_applied_cut_bounds(
                spatial, time_orderings, _extra_bounds, swept=ext_integrated
            ),
        )
        # Quadrature variables = internals + integrated externals.  scipy's
        # nquad integrates index 0 innermost, and a variable can only be
        # bounded by one at a HIGHER index, so a swept-to-swept causal ordering
        # needs the EARLIER external placed last.  The bounds draw them
        # earliest-first; with no such ordering they stay in the caller's
        # order.
        if _shifted_panel is not None:
            all_vars = list(reversed(_shifted_panel.names))
        else:
            swept = bounds[: len(ext_integrated)]
            ext_ordered = [b.var for b in swept]
            if any(b.lower for b in swept):
                ext_ordered.reverse()
            all_vars = int_vars + ext_ordered

        def f(*args: float) -> float:
            times = dict(fixed_times)
            for i, var in enumerate(all_vars):
                times[var] = args[i]
            ca = self.dynamic_coupling_array(times, leg_x) if dyn else None
            result = self.evaluate(times, directions, cache, coupling_array=ca)
            return _real_or_raise(result, self._e_psi, where=" (nquad)")

        integrand = f
        if isinstance(bounds, ShiftedBounds):
            def shifted_f(*args: float) -> float:
                bounds.check_scipy_sample(args)
                return f(*args)

            integrand = shifted_f
        val, err = _nquad(integrand, _nquad_ranges(bounds, all_vars))
        return (val, err)


def _native_dense_integrand(integrand):
    """Whether the ``"einsum"`` backend may contract this integrand.

    The backend accepts the package's own classes only.  Replacing their
    methods or the module's helpers at run time is unsupported.
    """
    from .perturbation import DiagramTerm

    return (
        type(integrand) is DiagramIntegrand
        and type(integrand.diagram_term) is DiagramTerm
    )


def _native_execution_integrand(integrand):
    if _native_dense_integrand(integrand):
        return True
    module = sys.modules.get("sft_wick._factorized_coupling")
    return module is not None and module.native_factorized_integrand(integrand)


def _build_execution_integrand(
    dt,
    coupling_values,
    fixed_indices,
    contraction_backend="ordered",
    contraction_max_bytes=DEFAULT_CONTRACTION_MAX_BYTES,
):
    from .perturbation import (
        DiagramTerm,
        _NATIVE_BUILD_INTEGRAND,
        _NATIVE_BUILD_INTEGRAND_CODE,
    )

    from types import MethodType

    builder = dt.build_integrand
    if (
        contraction_backend == "factorized"
        and type(dt) is DiagramTerm
        and type(builder) is MethodType
        and builder.__self__ is dt
        and builder.__func__ is _NATIVE_BUILD_INTEGRAND
        and "build_integrand" not in object.__getattribute__(dt, "__dict__")
        and DiagramTerm.__dict__.get("build_integrand") is _NATIVE_BUILD_INTEGRAND
        and _NATIVE_BUILD_INTEGRAND.__code__ is _NATIVE_BUILD_INTEGRAND_CODE
    ):
        return builder(
            coupling_values,
            fixed_indices,
            contraction_backend=contraction_backend,
            contraction_max_bytes=contraction_max_bytes,
        )
    return builder(coupling_values, fixed_indices)


def _execution_options(
    propagator_cache_bytes=None,
    propagator_cache_contract=None,
    contraction_backend="ordered",
    contraction_max_bytes=DEFAULT_CONTRACTION_MAX_BYTES,
):
    """Validate before callbacks; omit default keywords for compatible adapters."""
    validate_cache_options(propagator_cache_bytes, propagator_cache_contract)
    validate_contraction_options(contraction_backend, contraction_max_bytes)
    choices = {}
    if propagator_cache_bytes is not None:
        choices["propagator_cache_bytes"] = propagator_cache_bytes
    if propagator_cache_contract is not None:
        choices["propagator_cache_contract"] = propagator_cache_contract
    if contraction_backend != "ordered":
        choices["contraction_backend"] = contraction_backend
    if contraction_max_bytes != DEFAULT_CONTRACTION_MAX_BYTES:
        choices["contraction_max_bytes"] = contraction_max_bytes
    return choices


@contextmanager
def _propagator_scope(cache, budget=None, contract=None):
    wrapped = wrap_propagator_cache(cache, budget, contract)
    try:
        yield wrapped
    finally:
        if wrapped is not cache:
            wrapped.close()


def _cache_supports_batch_c(cache: "PropagatorCache") -> bool:
    """Whether ``cache`` can evaluate C propagators in batch.

    True when the cache either has a pre-computed spline table
    (``_c_splines is not None`` on :class:`PropagatorCache`) or is a
    custom cache with a native batch implementation that sets
    ``_c_splines`` to a truthy sentinel (e.g. the analytical cache
    used in ``examples/demo1`` and ``tests/test_deductive_numerics``).
    """
    return getattr(cache, "_c_splines", None) is not None


def _cache_has_spatial_table(cache: "PropagatorCache") -> bool:
    """Whether ``cache`` has been equipped with any spatial
    (x-aware) table: full or lazy, any homogeneity kind.

    Used by the integrators to decide whether to route each C
    propagator through the spatial-aware ``C_at_batch`` path or the
    legacy ``C_diagonal_batch`` path (which ignores x).  False when
    the cache was built with only the legacy ``precompute_C_table``
    or when it is a custom cache that doesn't implement the new
    spatial attributes.  In both cases the legacy path is
    bit-identical to pre-Phase-5 behaviour.
    """
    if getattr(cache, "_closed_form_only", False):
        # Closed-form-only mode: no spline at all, but the
        # ``C_at_batch`` override IS spatial-aware (it routes the
        # per-sample positions straight into the user's c_fn).
        return True
    return _built_spatial_table(cache)


def _time_only_table(cache: "PropagatorCache") -> bool:
    """Whether ``cache`` reads C from a table that has no position in it."""
    return getattr(cache, "_c_splines", None) is not None and not (
        _cache_has_spatial_table(cache)
    )


def _require_time_table_holds(cache: "PropagatorCache", pairs: list[tuple]) -> None:
    """Raise ``ValueError`` when a time-only C table would stand for a C it
    does not hold.

    Such a table holds C at one position, ``direction`` of
    :meth:`PropagatorCache.precompute_C_table`, at both ends.  It stands for
    the C at another pair of positions when κ² and σ² read the same there
    (:func:`_noise_reads_alike`).  A kernel that cannot be read at either pair
    is not judged.  A pair that passes is remembered on the cache, because
    :meth:`DiagramIntegrand.evaluate` asks at every call.
    """
    at_table = getattr(cache, "_c_table_direction", 0.0)
    seen = getattr(cache, "_time_table_reads", None)
    if seen is None or len(seen) >= _C_KINK_MEMO_SIZE:
        seen = cache._time_table_reads = set()
    for x_l, x_r in pairs:
        try:
            key = tuple(
                np.asarray(x, dtype=float).tobytes() for x in (at_table, x_l, x_r)
            ) + (cache._c_table_range,)
            if key in seen:
                continue
            alike = _noise_reads_alike(
                cache.model, (x_l, x_r), (at_table, at_table), cache._c_table_range
            )
        except Exception:  # noqa: BLE001 (a user callable or a stand-in)
            continue
        if not alike:
            raise ValueError(
                f"this cache has a time-only C table, built at position "
                f"{at_table!r}, and the noise reads differently at positions "
                f"{x_l!r} and {x_r!r} on a C propagator.  Build a spatial "
                f"table (precompute_C_table_translation / _rotation / "
                f"_general)."
            )
        seen.add(key)


def _built_spatial_table(cache: "PropagatorCache") -> bool:
    """Whether ``cache`` holds a spatial table, full or lazy, of any
    homogeneity kind.  A closed-form-only cache holds none."""
    names = (
        "_c_translation_splines",
        "_lazy_translation",
        "_c_rotation_splines",
        "_lazy_rotation",
        "_c_general_interpolators",
        "_lazy_general",
    )
    return any(getattr(cache, n, None) is not None for n in names)


_register_accessors(
    __name__,
    batch={
        PropagatorCache.C_diagonal_batch: (),
        PropagatorCache.C_matrix_batch: (),
        PropagatorCache.C_at_batch: (
            PropagatorCache._assemble_C,
            PropagatorCache._lazy_lookup,
            PropagatorCache._closed_form_at_batch_diag,
        ),
        PropagatorCache.R_matrix_batch: (),
    },
    lookups={PropagatorCache.C_value: (), PropagatorCache.C_diagonal: ()},
)


def _trusted(method: Any, registry: dict) -> bool:
    """Whether the bound ``method`` is one of the package's own accessors in
    ``registry`` and every method it delegates to is the package's own on
    the same object.

    A subclass can keep a package accessor and override what it calls:
    ``SpectralPropagatorCache.C_value`` passes its positions to
    ``_c_matrix``, and ``PropagatorCache.C_at_batch`` returns the array of
    ``_assemble_C``, ``_lazy_lookup`` or ``_closed_form_at_batch_diag``.
    Such an accessor is not trusted, so its arguments or its output are
    copied as for any user-written method.
    """
    delegates = registry.get(getattr(method, "__func__", None))
    if delegates is None:
        return False
    return not _overrides(method.__self__, *delegates)


def _overrides(obj: Any, *funcs: Any) -> bool:
    """Whether ``obj`` resolves the name of any of ``funcs``, functions of
    the package's own classes, to something else: a subclass's method or
    an instance attribute."""
    for func in funcs:
        attr = getattr(obj, func.__name__, None)
        if getattr(attr, "__func__", attr) is not func:
            return True
    return False


def _owned_lookup(cache: Any, func: Any, out: Any) -> Any:
    """``out``, the array a package accessor got from ``cache.<func>``, or
    a copy of it when ``cache`` overrides ``func``.

    ``C_value`` and ``C_diagonal`` return fresh arrays or read-only memo
    entries, so a caller may keep them.  A subclass's legacy-table lookup
    (``_C_value_from_table``, ``_C_diagonal_from_table``) may fill and
    return one buffer, which would change every result kept from an
    earlier call.  The package's own lookups allocate and are not copied.
    """
    if _overrides(cache, func):
        return np.array(out, copy=True)
    return out


def _owned_batch(cache: Any, name: str, out: Any) -> Any:
    """``out``, returned by ``cache.<name>``, or a copy of it when that
    method is not one of the package's own.

    The batched integrators keep one batch per C factor and per matrix R
    factor while they ask the cache for the next one.  A user-written cache
    (a subclass overriding the method or a method it returns the output of,
    or a cache that is not a :class:`PropagatorCache`) may fill and return
    one buffer, which would turn every kept factor into the last one.  The
    package's own methods return fresh arrays and are not copied
    (:func:`_trusted`).  The propagator lookup bank is looked through: it
    returns its source's array on a miss and a copy on a hit.
    """
    source = cache._source if type(cache) is _PropagatorLookupCache else cache
    if _trusted(getattr(source, name, None), _package_batch_methods()):
        return out
    return np.array(out, copy=True)


def _c_lookup_positions(cache: Any, name: str, n1: Any, n2: Any) -> tuple[Any, Any]:
    """The two positions to pass to ``cache.<name>``, which is ``C_value``
    or ``C_diagonal``.

    The scalar evaluation passes the caller's position objects, and both
    ends of a C inside one direction group are one object.  A user-written
    method that formed the separation in place (``n1 -= n2``) would change
    the caller's positions and every later lookup.  Such a method, or a
    package method that hands its positions to an overridden one (a
    ``SpectralPropagatorCache`` subclass overriding ``_c_matrix``), receives
    copies of array and list positions (:func:`_own_copy`).  The package's
    own methods receive the objects themselves.  The propagator lookup bank
    forwards these two methods unchanged, so the bound method found here is
    the one that runs.
    """
    if _trusted(getattr(cache, name, None), _package_c_lookups()):
        return n1, n2
    return _own_copy(n1), _own_copy(n2)


def _r_product_times(cache: Any, times: dict) -> dict:
    """The times dict to pass to ``cache.R_product``.

    :meth:`DiagramIntegrand.evaluate` reads ``times`` again for every C
    lookup after the R product, and a direct caller may read its dict
    again after the call.  A user-written ``R_product`` that wrote into the
    dict (``times[k] -= t_min``, ``pop``, ``update``) would change those
    lookups with no error, so it receives a copy.  The package's own reads
    the dict only and receives it itself; the propagator lookup bank
    forwards ``R_product`` unchanged.
    """
    method = getattr(cache, "R_product", None)
    if getattr(method, "__func__", None) is PropagatorCache.R_product:
        return times
    return dict(times)


def _time_table_C_batch(cache: Any, t_l: np.ndarray, t_r: np.ndarray) -> np.ndarray:
    """C from a cache without a spatial table: ``(n, N)`` diagonals from
    ``C_diagonal_batch``, or ``(n, N, N)`` from ``C_matrix_batch`` when the
    model keeps the off-diagonal entries (``diag_C=False``).

    The integrators keep the result while they look up the next C, so the
    output of a user-written batch method is copied (:func:`_owned_batch`).

    Raises:
        ValueError: if the model keeps off-diagonal entries but the cache
            has no ``C_matrix_batch``; ``C_diagonal_batch`` would drop them.
    """
    model = getattr(cache, "model", None)
    if getattr(model, "diag_C", True):
        return _owned_batch(cache, "C_diagonal_batch", cache.C_diagonal_batch(t_l, t_r))
    full = getattr(cache, "C_matrix_batch", None)
    if full is None:
        raise ValueError(
            f"{type(cache).__name__}: the propagator model keeps off-diagonal "
            f"C entries (diag_C=False), but the cache has no C_matrix_batch, "
            f"and C_diagonal_batch returns C_aa only, so C_ab with a != b "
            f"would be dropped.  Give the cache a C_matrix_batch(t1, t2) -> "
            f"(n, N, N), or a spatial table."
        )
    return _owned_batch(cache, "C_matrix_batch", full(t_l, t_r))


def _C_at_fixed_positions(
    cache: Any, t_l: np.ndarray, t_r: np.ndarray, x_l: Any, x_r: Any
) -> np.ndarray:
    """``cache.C_at_batch`` with one fixed position per side.

    ``C_at_batch`` reads a 1-D array whose length equals the batch as one
    scalar position per sample, so a fixed d-vector on a batch of d > 1
    samples would be misread that way.  Such a vector is tiled to
    ``(n, d)`` first, as ``C_at_batch`` tiles a vector of another length.
    ``C_at_batch`` already reads a vector of another length as fixed, and
    with ``n = d = 1`` both readings give the same value.

    Any other array or list position is passed as an owned float copy.  The
    caller's positions are read again by later lookups and diagrams, and
    both ends of a C inside one group are one object, so a cache that wrote
    into its position arguments (``x1 -= x2``) would change them.  Scalars
    pass unchanged.

    The integrators keep the result while they look up the next C, so the
    output of a user-written ``C_at_batch`` is copied (:func:`_owned_batch`).
    """
    n = len(np.atleast_1d(t_l))

    def rows(x: Any) -> Any:
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 1 and n > 1 and len(arr) == n:
            return np.tile(arr, (n, 1))
        if isinstance(x, (np.ndarray, list)):
            return np.array(arr, copy=True)
        return x

    return _owned_batch(
        cache, "C_at_batch", cache.C_at_batch(t_l, t_r, rows(x_l), rows(x_r))
    )


def integrate_moment(
    integrand: DiagramIntegrand,
    lambda_f: float,
    cache: PropagatorCache,
    t_min: float | None = None,
    direction: Any = 0,
    method: str = "qmc",
    n_samples: int = 2**14,
    seed: int | None = None,
    positions: dict[str, float] | None = None,
    integrate_over: Any = None,
    n_gauss: int = 8,
    external_times: dict[str, float] | None = None,
    gl_chunk_size: int | None = DEFAULT_GL_CHUNK_SIZE,
    qmc_coupling_chunk_size: int | None = None,
    propagator_cache_bytes: int | None = None,
    propagator_cache_contract: str | None = None,
    contraction_backend: str = "ordered",
    contraction_max_bytes: int = DEFAULT_CONTRACTION_MAX_BYTES,
    *,
    _estimate_error: bool = True,
    _observe_weights: Callable | None = None,
    _observe_gl_terms: Callable | None = None,
) -> tuple[float, float]:
    """Integrate a diagram's contribution over all time variables.

    Convenience wrapper around
    :meth:`DiagramIntegrand.integrate_moment_qmc`,
    :meth:`DiagramIntegrand.integrate_moment_qmc_vectorized`,
    :meth:`DiagramIntegrand.integrate_moment_gauss_legendre`, and
    :meth:`DiagramIntegrand.integrate_moment_nquad`.

    **Dispatch logic.**  With ``method='qmc'`` (default) the function
    auto-selects the fastest QMC path compatible with the supplied
    cache:

    - If the cache supports batched C evaluation (either
      ``PropagatorCache.precompute_C_table`` has been called, or a
      custom cache implements ``C_diagonal_batch`` natively) →
      :meth:`integrate_moment_qmc_vectorized` (~200× faster than
      the scalar loop on typical workloads), for a scalar or a
      matrix-valued R.  Until the batched integrators learned matrix R,
      a matrix R always took the scalar loop here.
    - Otherwise → :meth:`integrate_moment_qmc` (scalar Python loop).

    Users who explicitly want the scalar loop (e.g. for debugging
    or with a non-batch-capable custom cache) can pass
    ``method='qmc_scalar'``.

    For best performance, call
    :meth:`PropagatorCache.precompute_C_table` before integrating so
    the vectorised path is selected automatically.

    .. note::

       "Batch-capable" is a deliberate handshake on ``_c_splines``, so
       a cache carrying only a **spatial** table (rotation /
       translation / general, built by
       ``precompute_C_table_rotation`` and friends) reports False and
       ``method='qmc'`` routes it to the scalar loop, even though
       :meth:`integrate_moment_qmc_vectorized` accepts such a cache
       perfectly well via ``C_at_batch``.  The two paths agree, so this
       costs speed only, but it costs a lot of it (~125× on the
       two-point order-2 rotation workload in
       ``tests/test_diag_fast_component_labels.py``).  Pass
       ``method='qmc_vectorized'`` explicitly for spatial caches; the
       L1 :meth:`Expansion.evaluate` API already defaults to it.

    Args:
        integrand: A :class:`DiagramIntegrand` built from a
            :class:`~sft_wick.perturbation.DiagramTerm`.
        lambda_f: Upper integration limit for external times.
        cache: A :class:`PropagatorCache` (or compatible custom
            cache).  The batched integrators copy the arrays a custom
            cache's batch methods return, so those may reuse one buffer.
            Where ``qmc_vectorized``, ``gauss_legendre`` and
            :func:`integrate_two_point_qmc` read a time batch again for a
            later factor, they pass it read-only, so a batch method that
            writes into it raises ``ValueError``.  ``C_at_batch``, and a
            custom cache's ``C_value`` and ``C_diagonal``, receive copies of
            array positions.
        t_min: Lower time bound; the default is the model's ``t_min``.
        direction: Direction value for all spatial points.
        positions: ``{point_name: position}``, as in
            :meth:`DiagramIntegrand.integrate_moment_qmc_vectorized`.  A
            cache with a time-only table refuses positions that its κ² tells
            apart on a C propagator.
        method: ``'qmc'`` (default, auto-selects vectorised vs
            scalar), ``'qmc_scalar'`` (force scalar loop),
            ``'qmc_vectorized'`` (force vectorised; raises if cache
            doesn't support batch), ``'gauss_legendre'``
            (tensor-product Gauss-Legendre), ``'nquad'`` (nested adaptive
            quadrature), or ``'exact'`` (analytic integration of static
            couplings with native OU/white covariance and diagonal response).
        n_samples: Number of Sobol samples (QMC only, should be
            a power of 2).
        seed: Random seed for reproducibility (QMC only).
        n_gauss: Gauss-Legendre nodes per dimension
            (``'gauss_legendre'`` only).
        gl_chunk_size: Positive maximum GL nodes per batch (default 4096;
            a grid no larger than one batch is the eager grid); ``None``
            keeps eager GL at any size. Validated but unused by other
            integration methods.
        qmc_coupling_chunk_size: Positive maximum dynamic coupling rows per
            vectorized QMC call; requires sample-separable raw callbacks with
            stable dtype and trailing shape. ``None`` preserves the full batch.
            Validated but unused on scalar QMC, GL and nquad paths.

    Returns:
        ``(estimate, error)`` tuple.


    Execution choices: ``propagator_cache_bytes`` (None/0 disables) requires
    ``propagator_cache_contract="fixed_model"`` when positive. The caller
    promises deterministic fixed propagators for this complete query. Retained
    raw key/output bytes are bounded; process RSS and native tables are not.
    ``contraction_backend="factorized"`` additionally requests original native
    static factor preparation when building diagrams. Public coefficient-array
    access and scalar/unsupported integration can materialize it; known native
    restoration above ``contraction_max_bytes`` raises before allocation.
    Already prepared dense integrands retain their coefficient. See the
    resources guide for exact array semantics and preparation boundaries.

    ``contraction_backend="einsum"`` contracts the prepared static coefficient
    with the propagator batches in pairwise steps. Its result lies within the
    error bound stated in the resources guide, which the ordered fold also
    satisfies, and it falls back to the ordered fold when it cannot keep that
    bound, would raise differently, or is estimated to be slower.
    ``contraction_max_bytes`` bounds planned array workspace, not total memory.
    """
    _execution_options(
        propagator_cache_bytes,
        propagator_cache_contract,
        contraction_backend,
        contraction_max_bytes,
    )
    # Preserve the caller's object lifetime while using a native configured view.
    _original_integrand = integrand
    if _native_execution_integrand(integrand) and (
        integrand._contraction_backend != contraction_backend
        or integrand._contraction_max_bytes != contraction_max_bytes
    ):
        # Custom protocols keep the original object, including its identity.
        # Retain native cached metadata. dataclasses.replace
        # drops non-field attributes, including compatible custom methods.
        configured = object.__new__(type(integrand))
        configured.__dict__.update(integrand.__dict__)
        module = sys.modules.get("sft_wick._factorized_coupling")
        if module is not None:
            module.share_factorized_owner(configured, integrand)
        object.__setattr__(configured, "_contraction_backend", contraction_backend)
        object.__setattr__(configured, "_contraction_max_bytes", contraction_max_bytes)
        integrand = configured
    with _propagator_scope(
        cache, propagator_cache_bytes, propagator_cache_contract
    ) as scoped_cache:
        cache = scoped_cache
        return _integrate_moment_dispatch(
            integrand=integrand,
            lambda_f=lambda_f,
            cache=cache,
            t_min=t_min,
            direction=direction,
            method=method,
            n_samples=n_samples,
            seed=seed,
            positions=positions,
            integrate_over=integrate_over,
            n_gauss=n_gauss,
            external_times=external_times,
            gl_chunk_size=gl_chunk_size,
            qmc_coupling_chunk_size=qmc_coupling_chunk_size,
            **({} if _estimate_error else {"_estimate_error": False}),
            **({} if _observe_weights is None else {"_observe_weights": _observe_weights}),
            **({} if _observe_gl_terms is None else {"_observe_gl_terms": _observe_gl_terms}),
        )


#: The ``method`` values :func:`_integrate_moment_dispatch` accepts; the
#: YAML parser and the workflow schema read them from here.
INTEGRATION_METHODS = ("qmc_vectorized", "qmc", "qmc_scalar", "gauss_legendre", "nquad", "exact")


def _integrate_moment_dispatch(
    integrand: DiagramIntegrand,
    lambda_f: float,
    cache: PropagatorCache,
    t_min: float | None = None,
    direction: Any = 0,
    method: str = "qmc",
    n_samples: int = 2**14,
    seed: int | None = None,
    positions: dict[str, float] | None = None,
    integrate_over: Any = None,
    n_gauss: int = 8,
    external_times: dict[str, float] | None = None,
    gl_chunk_size: int | None = DEFAULT_GL_CHUNK_SIZE,
    qmc_coupling_chunk_size: int | None = None,
    _estimate_error: bool = True,
    _observe_weights: Callable | None = None,
    _observe_gl_terms: Callable | None = None,
) -> tuple[float, float]:
    """Integrate a diagram's contribution over all time variables.

    Convenience wrapper around
    :meth:`DiagramIntegrand.integrate_moment_qmc`,
    :meth:`DiagramIntegrand.integrate_moment_qmc_vectorized`,
    :meth:`DiagramIntegrand.integrate_moment_gauss_legendre`, and
    :meth:`DiagramIntegrand.integrate_moment_nquad`.

    **Dispatch logic.**  With ``method='qmc'`` (default) the function
    auto-selects the fastest QMC path compatible with the supplied
    cache:

    - If the cache supports batched C evaluation (either
      ``PropagatorCache.precompute_C_table`` has been called, or a
      custom cache implements ``C_diagonal_batch`` natively) →
      :meth:`integrate_moment_qmc_vectorized` (~200× faster than
      the scalar loop on typical workloads), for a scalar or a
      matrix-valued R.  Until the batched integrators learned matrix R,
      a matrix R always took the scalar loop here.
    - Otherwise → :meth:`integrate_moment_qmc` (scalar Python loop).

    Users who explicitly want the scalar loop (e.g. for debugging
    or with a non-batch-capable custom cache) can pass
    ``method='qmc_scalar'``.

    For best performance, call
    :meth:`PropagatorCache.precompute_C_table` before integrating so
    the vectorised path is selected automatically.

    .. note::

       "Batch-capable" is a deliberate handshake on ``_c_splines``, so
       a cache carrying only a **spatial** table (rotation /
       translation / general, built by
       ``precompute_C_table_rotation`` and friends) reports False and
       ``method='qmc'`` routes it to the scalar loop, even though
       :meth:`integrate_moment_qmc_vectorized` accepts such a cache
       perfectly well via ``C_at_batch``.  The two paths agree, so this
       costs speed only, but it costs a lot of it (~125× on the
       two-point order-2 rotation workload in
       ``tests/test_diag_fast_component_labels.py``).  Pass
       ``method='qmc_vectorized'`` explicitly for spatial caches; the
       L1 :meth:`Expansion.evaluate` API already defaults to it.

    Args:
        integrand: A :class:`DiagramIntegrand` built from a
            :class:`~sft_wick.perturbation.DiagramTerm`.
        lambda_f: Upper integration limit for external times.
        cache: A :class:`PropagatorCache` (or compatible custom
            cache).  The batched integrators copy the arrays a custom
            cache's batch methods return, so those may reuse one buffer.
            Where ``qmc_vectorized``, ``gauss_legendre`` and
            :func:`integrate_two_point_qmc` read a time batch again for a
            later factor, they pass it read-only, so a batch method that
            writes into it raises ``ValueError``.  ``C_at_batch``, and a
            custom cache's ``C_value`` and ``C_diagonal``, receive copies of
            array positions.
        t_min: Lower time bound; the default is the model's ``t_min``.
        direction: Direction value for all spatial points.
        positions: ``{point_name: position}``, as in
            :meth:`DiagramIntegrand.integrate_moment_qmc_vectorized`.  A
            cache with a time-only table refuses positions that its κ² tells
            apart on a C propagator.
        method: ``'qmc'`` (default, auto-selects vectorised vs
            scalar), ``'qmc_scalar'`` (force scalar loop),
            ``'qmc_vectorized'`` (force vectorised; raises if cache
            doesn't support batch), ``'gauss_legendre'``
            (tensor-product Gauss-Legendre), ``'nquad'`` (nested adaptive
            quadrature), or ``'exact'`` (analytic integration of static
            couplings with native OU/white covariance and diagonal response).
        n_samples: Number of Sobol samples (QMC only, should be
            a power of 2).
        seed: Random seed for reproducibility (QMC only).
        n_gauss: Gauss-Legendre nodes per dimension
            (``'gauss_legendre'`` only).
        gl_chunk_size: Positive maximum GL nodes per batch (default 4096;
            a grid no larger than one batch is the eager grid); ``None``
            keeps eager GL at any size. Validated but unused by other
            integration methods.
        qmc_coupling_chunk_size: Positive maximum dynamic coupling rows per
            vectorized QMC call; requires sample-separable raw callbacks with
            stable dtype and trailing shape. ``None`` preserves the full batch.
            Validated but unused on scalar QMC, GL and nquad paths.

    Returns:
        ``(estimate, error)`` tuple.
    """
    gl_chunk_size = _validate_gl_chunk_size(gl_chunk_size)
    qmc_coupling_chunk_size = _validate_qmc_coupling_chunk_size(qmc_coupling_chunk_size)
    qmc_options = {} if _estimate_error else {"_estimate_error": False}
    if _observe_weights is not None:
        qmc_options["_observe_weights"] = _observe_weights
    vector_qmc_options = qmc_options | (
        {}
        if qmc_coupling_chunk_size is None
        else {"qmc_coupling_chunk_size": qmc_coupling_chunk_size}
    )
    if method == "qmc":
        if _cache_supports_batch_c(cache):
            return integrand.integrate_moment_qmc_vectorized(
                lambda_f,
                cache,
                t_min=t_min,
                direction=direction,
                n_samples=n_samples,
                seed=seed,
                positions=positions,
                integrate_over=integrate_over,
                external_times=external_times,
                **vector_qmc_options,
            )
        return integrand.integrate_moment_qmc(
            lambda_f,
            cache,
            t_min=t_min,
            direction=direction,
            n_samples=n_samples,
            seed=seed,
            positions=positions,
            integrate_over=integrate_over,
            external_times=external_times,
            **qmc_options,
        )
    elif method == "qmc_vectorized":
        return integrand.integrate_moment_qmc_vectorized(
            lambda_f,
            cache,
            t_min=t_min,
            direction=direction,
            n_samples=n_samples,
            seed=seed,
            positions=positions,
            integrate_over=integrate_over,
            external_times=external_times,
            **vector_qmc_options,
        )
    elif method == "qmc_scalar":
        return integrand.integrate_moment_qmc(
            lambda_f,
            cache,
            t_min=t_min,
            direction=direction,
            n_samples=n_samples,
            seed=seed,
            positions=positions,
            integrate_over=integrate_over,
            external_times=external_times,
            **qmc_options,
        )
    elif method == "exact":
        from ._exact import integrate_exact

        return integrate_exact(
            integrand, lambda_f, cache, t_min, direction, positions,
            integrate_over, external_times,
        )
    elif method == "nquad":
        return integrand.integrate_moment_nquad(
            lambda_f,
            cache,
            t_min=t_min,
            direction=direction,
            positions=positions,
            integrate_over=integrate_over,
            external_times=external_times,
        )
    elif method == "gauss_legendre":
        return integrand.integrate_moment_gauss_legendre(
            lambda_f,
            cache,
            t_min=t_min,
            direction=direction,
            n_gauss=n_gauss,
            positions=positions,
            integrate_over=integrate_over,
            external_times=external_times,
            gl_chunk_size=gl_chunk_size,
            **({} if _observe_gl_terms is None else {
                "_observe_gl_terms": _observe_gl_terms,
            }),
        )
    else:
        raise ValueError(
            f"Unknown method {method!r}; use one of {list(INTEGRATION_METHODS)}"
        )


class _ReplicaIntegration(NamedTuple):
    values: tuple[float, ...]
    diagnostics: _TailDiagnostics | None
    heavy_tail: bool


def _eval_single_diagram(
    dt,
    coupling_values,
    fixed_indices,
    lambda_f,
    cache,
    t_min,
    direction,
    method,
    n_samples,
    seed,
    positions,
    integrate_over,
    n_gauss,
    external_times=None,
    _prepared_integrand=None,
    gl_chunk_size=DEFAULT_GL_CHUNK_SIZE,
    qmc_coupling_chunk_size=None,
    contraction_backend="ordered",
    contraction_max_bytes=DEFAULT_CONTRACTION_MAX_BYTES,
    _replica_seeds=None,
    _diagnose_tail=False,
    _gl_error=False,
):
    """Evaluate one diagram term end-to-end (build integrand + integrate).

    Top-level function so it is picklable for multiprocessing.
    """
    ig = (
        _prepared_integrand
        if _prepared_integrand is not None
        else _build_execution_integrand(
            dt,
            coupling_values,
            fixed_indices,
            contraction_backend,
            contraction_max_bytes,
        )
    )
    integration = dict(
        **_execution_options(
            contraction_backend=contraction_backend,
            contraction_max_bytes=contraction_max_bytes,
        ),
        t_min=t_min,
        direction=direction,
        method=method,
        positions=positions,
        integrate_over=integrate_over,
        n_gauss=n_gauss,
        external_times=external_times,
        gl_chunk_size=gl_chunk_size,
        **(
            {}
            if qmc_coupling_chunk_size is None
            else {"qmc_coupling_chunk_size": qmc_coupling_chunk_size}
        ),
    )
    if _replica_seeds is None:
        coarse = integrate_moment(
            ig, lambda_f, cache, n_samples=n_samples, seed=seed, **integration,
        )
        if not _gl_error:
            return coarse
        integration["n_gauss"] = int(n_gauss) + 4
        if _gl_error == "enhanced":
            fine_roundoff = _GLRoundoff()
            middle_roundoff = _GLRoundoff()
            fine, _ = integrate_moment(
                ig, lambda_f, cache, n_samples=n_samples, seed=seed,
                _observe_gl_terms=fine_roundoff.observe, **integration,
            )
            integration["n_gauss"] = int(n_gauss) + 2
            middle, _ = integrate_moment(
                ig, lambda_f, cache, n_samples=n_samples, seed=seed,
                _observe_gl_terms=middle_roundoff.observe, **integration,
            )
            return coarse[0], _GLRefinement(
                fine, middle, fine_roundoff.budget(), middle_roundoff.budget(),
            )
        fine = integrate_moment(
            ig, lambda_f, cache, n_samples=n_samples, seed=seed, **integration,
        )
        return coarse[0], fine[0]
    count = n_samples // len(_replica_seeds)
    moments = []
    if _diagnose_tail:
        def observe(weights):
            moments.append(_weight_moments(weights))

        integration["_observe_weights"] = observe
    estimates = tuple(
        integrate_moment(
            ig, lambda_f, cache, n_samples=count, seed=child,
            _estimate_error=False, **integration,
        )[0]
        for child in _replica_seeds
    )
    diagnostics = _tail_diagnostics(moments, estimates) if _diagnose_tail else None
    return _ReplicaIntegration(
        estimates, diagnostics, diagnostics is not None and _is_heavy_tail(diagnostics),
    )


def integrate_diagrams(
    diagram_terms: list,
    coupling_values: dict,
    lambda_f: float,
    cache: "PropagatorCache",
    t_min: float | None = None,
    direction: Any = 0,
    method: str = "qmc",
    n_samples: int = 2**14,
    seed: int | None = None,
    fixed_indices: dict[str, int] | None = None,
    n_jobs: int = 1,
    positions: dict[str, Any] | None = None,
    integrate_over: Any = None,
    n_gauss: int = 8,
    external_times: dict[str, float] | None = None,
    progress_tick: Callable | None = None,
    _prepared_integrands: tuple | None = None,
    gl_chunk_size: int | None = DEFAULT_GL_CHUNK_SIZE,
    qmc_coupling_chunk_size: int | None = None,
    propagator_cache_bytes: int | None = None,
    propagator_cache_contract: str | None = None,
    contraction_backend: str = "ordered",
    contraction_max_bytes: int = DEFAULT_CONTRACTION_MAX_BYTES,
    *,
    _replica_seeds: tuple[int, ...] | None = None,
    _diagnose_tail: bool = False,
    _gl_error: bool | str = False,
) -> tuple[float, list[tuple[float, float] | _ReplicaIntegration]]:
    """Integrate a batch of diagram terms, optionally in parallel.

    Builds integrands and evaluates all diagrams, returning the total
    and per-diagram results.  When ``n_jobs != 1``, diagrams are
    evaluated in parallel using :mod:`joblib`.

    .. note::
        ``n_jobs`` defaults to ``1`` (sequential), matching the L1
        ``Expansion.evaluate`` / ``Expansion.sweep`` defaults. Pass
        ``-1`` to use all CPU cores. Sequential and parallel paths
        are bit-identical when the QMC seed is fixed.

    Args:
        diagram_terms: List of :class:`~sft_wick.perturbation.DiagramTerm`.
        coupling_values: Coupling tensor arrays (e.g. ``{'F': F_code}``).
        lambda_f: Upper integration limit.
        cache: A :class:`PropagatorCache`.
        t_min: Lower time bound; the default is the model's ``t_min``.
        direction: Direction value for all spatial points.
        method: Integrator selector accepted by :func:`integrate_moment`.
        gl_chunk_size: Positive GL batch bound (default 4096) or ``None``,
            forwarded to :func:`integrate_moment` in serial and joblib workers.
        qmc_coupling_chunk_size: Optional positive dynamic coupling batch bound
            for vectorized QMC; see :func:`integrate_moment` for the callback
            contract. Each worker constructs its own arrays.
        n_samples: Number of Sobol samples (QMC only).
        seed: Random seed (QMC only).
        fixed_indices: Optional pinned index values for
            :meth:`~sft_wick.perturbation.DiagramTerm.build_integrand`.
        n_jobs: Number of parallel jobs.  ``1`` = sequential
            (default, safe under nested-callers), ``-1`` = all CPU
            cores.  A built-in guard falls
            back to sequential for ``len(diagram_terms) <= 2`` to
            avoid joblib's ~1 s startup overhead on trivial batches.
            Requires :mod:`joblib` when ``n_jobs != 1``.
        progress_tick: Optional ``tick(n=1)`` callable invoked after each
            diagram finishes (per batch on the parallel path).  Used by
            :meth:`~sft_wick.workflow.Expansion.sweep` to drive one bar
            across grid points × diagrams; never affects results.

    Returns:
        ``(total, details)`` where *total* is the scalar sum and
        *details* is a list of ``(estimate, error)`` per diagram.

    Raises:
        ValueError: if a term's R-propagator component indices contradict
            ``cache``'s R type: two different indices against a scalar-R
            cache (``compute_moment``'s default flags), an index-free R
            (``iso_R=True``) against a matrix-R cache, or two different
            indices on an R absorbed into an ``already_R_contracted``
            vertex.  The message names the flags that match the cache.
            Also when ``positions`` places two points of one R-connected
            direction group at different coordinates (see
            ``_require_one_position_per_group``).


    Execution choices: ``propagator_cache_bytes`` (None/0 disables) requires
    ``propagator_cache_contract="fixed_model"`` when positive. The caller
    promises deterministic fixed propagators for this complete query. Retained
    raw key/output bytes are bounded; process RSS and native tables are not.
    ``contraction_backend="factorized"`` additionally requests original native
    static factor preparation when building diagrams. Public coefficient-array
    access and scalar/unsupported integration can materialize it; known native
    restoration above ``contraction_max_bytes`` raises before allocation.
    Already prepared dense integrands retain their coefficient. See the
    resources guide for exact array semantics and preparation boundaries.

    ``contraction_backend="einsum"`` contracts the prepared static coefficient
    with the propagator batches in pairwise steps. Its result lies within the
    error bound stated in the resources guide, which the ordered fold also
    satisfies, and it falls back to the ordered fold when it cannot keep that
    bound, would raise differently, or is estimated to be slower.
    ``contraction_max_bytes`` bounds planned array workspace, not total memory.
    """
    _execution_options(
        propagator_cache_bytes,
        propagator_cache_contract,
        contraction_backend,
        contraction_max_bytes,
    )
    with _propagator_scope(
        cache, propagator_cache_bytes, propagator_cache_contract
    ) as scoped_cache:
        cache = scoped_cache
        return _integrate_diagrams_dispatch(
            diagram_terms=diagram_terms,
            coupling_values=coupling_values,
            lambda_f=lambda_f,
            cache=cache,
            t_min=t_min,
            direction=direction,
            method=method,
            n_samples=n_samples,
            seed=seed,
            fixed_indices=fixed_indices,
            n_jobs=n_jobs,
            positions=positions,
            integrate_over=_read_integrate_over_once(integrate_over),
            n_gauss=n_gauss,
            external_times=external_times,
            progress_tick=progress_tick,
            _prepared_integrands=_prepared_integrands,
            gl_chunk_size=gl_chunk_size,
            qmc_coupling_chunk_size=qmc_coupling_chunk_size,
            contraction_backend=contraction_backend,
            contraction_max_bytes=contraction_max_bytes,
            _replica_seeds=_replica_seeds,
            _diagnose_tail=_diagnose_tail,
            _gl_error=_gl_error,
        )


def _integrate_diagrams_dispatch(
    diagram_terms: list,
    coupling_values: dict,
    lambda_f: float,
    cache: "PropagatorCache",
    t_min: float | None = None,
    direction: Any = 0,
    method: str = "qmc",
    n_samples: int = 2**14,
    seed: int | None = None,
    fixed_indices: dict[str, int] | None = None,
    n_jobs: int = 1,
    positions: dict[str, Any] | None = None,
    integrate_over: Any = None,
    n_gauss: int = 8,
    external_times: dict[str, float] | None = None,
    progress_tick: Callable | None = None,
    _prepared_integrands: tuple | None = None,
    gl_chunk_size: int | None = DEFAULT_GL_CHUNK_SIZE,
    qmc_coupling_chunk_size: int | None = None,
    contraction_backend="ordered",
    contraction_max_bytes=DEFAULT_CONTRACTION_MAX_BYTES,
    _replica_seeds=None,
    _diagnose_tail=False,
    _gl_error=False,
) -> tuple[float, list[tuple[float, float] | _ReplicaIntegration]]:
    """Integrate a batch of diagram terms, optionally in parallel.

    Builds integrands and evaluates all diagrams, returning the total
    and per-diagram results.  When ``n_jobs != 1``, diagrams are
    evaluated in parallel using :mod:`joblib`.

    .. note::
        ``n_jobs`` defaults to ``1`` (sequential), matching the L1
        ``Expansion.evaluate`` / ``Expansion.sweep`` defaults. Pass
        ``-1`` to use all CPU cores. Sequential and parallel paths
        are bit-identical when the QMC seed is fixed.

    Args:
        diagram_terms: List of :class:`~sft_wick.perturbation.DiagramTerm`.
        coupling_values: Coupling tensor arrays (e.g. ``{'F': F_code}``).
        lambda_f: Upper integration limit.
        cache: A :class:`PropagatorCache`.
        t_min: Lower time bound; the default is the model's ``t_min``.
        direction: Direction value for all spatial points.
        method: Integrator selector accepted by :func:`integrate_moment`.
        gl_chunk_size: Positive GL batch bound (default 4096) or ``None``,
            forwarded to :func:`integrate_moment` in serial and joblib workers.
        qmc_coupling_chunk_size: Optional positive dynamic coupling batch bound
            for vectorized QMC; see :func:`integrate_moment` for the callback
            contract. Each worker constructs its own arrays.
        n_samples: Number of Sobol samples (QMC only).
        seed: Random seed (QMC only).
        fixed_indices: Optional pinned index values for
            :meth:`~sft_wick.perturbation.DiagramTerm.build_integrand`.
        n_jobs: Number of parallel jobs.  ``1`` = sequential
            (default, safe under nested-callers), ``-1`` = all CPU
            cores.  A built-in guard falls
            back to sequential for ``len(diagram_terms) <= 2`` to
            avoid joblib's ~1 s startup overhead on trivial batches.
            Requires :mod:`joblib` when ``n_jobs != 1``.
        progress_tick: Optional ``tick(n=1)`` callable invoked after each
            diagram finishes (per batch on the parallel path).  Used by
            :meth:`~sft_wick.workflow.Expansion.sweep` to drive one bar
            across grid points × diagrams; never affects results.

    Returns:
        ``(total, details)`` where *total* is the scalar sum and
        *details* is a list of ``(estimate, error)`` per diagram.

    Raises:
        ValueError: if a term's R-propagator component indices contradict
            ``cache``'s R type: two different indices against a scalar-R
            cache (``compute_moment``'s default flags), an index-free R
            (``iso_R=True``) against a matrix-R cache, or two different
            indices on an R absorbed into an ``already_R_contracted``
            vertex.  The message names the flags that match the cache.
            Also when ``positions`` places two points of one R-connected
            direction group at different coordinates (see
            ``_require_one_position_per_group``).
    """
    gl_chunk_size = _validate_gl_chunk_size(gl_chunk_size)
    qmc_coupling_chunk_size = _validate_qmc_coupling_chunk_size(qmc_coupling_chunk_size)
    _execution_options(
        contraction_backend=contraction_backend,
        contraction_max_bytes=contraction_max_bytes,
    )
    if not diagram_terms:
        return (0.0, [])

    # Internal sweep-local binding, never a persistent cache.  Each entry is
    # static or None (the ordinary dynamic-coupling preparation path).
    prepared = (
        _prepared_integrands
        if _prepared_integrands is not None
        else (None,) * len(diagram_terms)
    )
    if len(prepared) != len(diagram_terms):
        raise ValueError("Prepared integrands do not match the diagram batch.")
    for dt, ig in zip(diagram_terms, prepared):
        if ig is not None and (
            ig.diagram_term is not dt or ig.fixed_indices != (fixed_indices or {})
        ):
            raise ValueError(
                "Prepared integrand has different diagram or component indices."
            )

    # Also checked per integrand; checking here first reports a mismatch
    # before any integrand is built or any joblib worker is started.
    iso_R = _cache_r_type(cache)
    if iso_R is not None:
        for dt in diagram_terms:
            problem = _r_index_mismatch(dt, iso_R)
            if problem:
                raise ValueError(problem)
    # Also checked per integrand, inside ``_resolve_group_x``; checking here
    # first reports it before any integrand is built or any joblib worker is
    # started.  Without a spatial table only a callable coupling reads a
    # group's coordinate, and ``_leg_positions`` refuses there.
    if positions and _cache_has_spatial_table(cache):
        for dt, ig in zip(diagram_terms, prepared):
            spatial = ig.spatial if ig is not None else dt.analyze_spatial()
            _require_one_position_per_group(
                spatial,
                _external_positions(spatial, positions),
                where="integrate_diagrams",
            )

    tick = progress_tick or (lambda n=1: None)
    worker_settings = dict(
        coupling_values=coupling_values,
        fixed_indices=fixed_indices,
        lambda_f=lambda_f,
        cache=cache,
        t_min=t_min,
        direction=direction,
        method=method,
        n_samples=n_samples,
        seed=seed,
        positions=positions,
        integrate_over=integrate_over,
        n_gauss=n_gauss,
        external_times=external_times,
        gl_chunk_size=gl_chunk_size,
        qmc_coupling_chunk_size=qmc_coupling_chunk_size,
        contraction_backend=contraction_backend,
        contraction_max_bytes=contraction_max_bytes,
        _replica_seeds=_replica_seeds,
        _diagnose_tail=_diagnose_tail,
        _gl_error=_gl_error,
    )

    if n_jobs == 1 or len(diagram_terms) <= 2:
        # Sequential: no overhead
        details = []
        for dt, ig in zip(diagram_terms, prepared):
            details.append(
                _eval_single_diagram(dt, _prepared_integrand=ig, **worker_settings)
            )
            tick()
    else:
        # Parallel via joblib
        from joblib import Parallel, delayed

        # The kink probe remembers its answer on the cache, and a worker's
        # copy dies with the worker: ask here so every worker inherits it.
        if method in ("gauss_legendre", "nquad") and _c_kink_is_probed(cache):
            for dt, ig in zip(diagram_terms, prepared):
                probed = ig or _build_execution_integrand(
                    dt, coupling_values, fixed_indices,
                    contraction_backend, contraction_max_bytes,
                )
                probed._c_kink_at(
                    cache,
                    _integration_t_min(cache, t_min),
                    probed._split_externals(integrate_over, lambda_f, external_times)[2],
                    positions,
                    direction,
                )

        results = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_eval_single_diagram)(dt, _prepared_integrand=ig, **worker_settings)
            for dt, ig in zip(diagram_terms, prepared)
        )
        details = list(results)
        tick(len(details))

    if _replica_seeds is not None:
        from statistics import mean

        return sum(mean(detail.values) for detail in details), details
    total = sum(v for v, _ in details)
    return (total, details)


# ---------------------------------------------------------------------------
# Two-point correlation function integration
# ---------------------------------------------------------------------------


def _time_table_factor(
    cache: "PropagatorCache", n_l: Any, n_r: Any, t_ref: float
) -> np.ndarray | None:
    """What carries a time-only C table to the positions ``(n_l, n_r)``.

    One per component where the noise reads there as at the table's position
    (:func:`_noise_reads_alike`).  Otherwise the ratio of the diagonals of κ²
    at ``t_ref``, or ``None`` where it has no meaning: for ``C_ab`` with
    ``a != b`` (a dense R mixes the components even when κ² is diagonal), for
    σ², and where a component's κ² is 0 at ``t_ref`` and not at every time of
    the table.  A component with no noise at those times has C = 0 and takes 0.
    """
    model = cache.model
    at_table = getattr(cache, "_c_table_direction", 0.0)
    try:
        alike = _noise_reads_alike(
            model, (n_l, n_r), (at_table, at_table), cache._c_table_range
        )
    except Exception:  # noqa: BLE001 (a user callable or a stand-in)
        alike = _separation(n_l, n_r) < 1e-15
    if alike:
        return np.ones(model.n_components)
    if not getattr(model, "diag_C", True) or getattr(model, "sigma2", None) is not None:
        return None
    # A copy: a κ² may fill and return one buffer.
    diag_table = np.diag(
        np.array(_kappa2_at(model, at_table, t_ref, at_table, t_ref), dtype=float)
    )
    diag_ends = np.diag(_kappa2_at(model, n_l, t_ref, n_r, t_ref))
    zero = diag_table == 0.0
    if np.any(zero):
        lo, hi = cache._c_table_range
        for f in _NOISE_PROBE_TIMES:
            t = lo + f * (hi - lo)
            if np.any(np.diag(_kappa2_at(model, at_table, t, at_table, t))[zero]):
                return None
    return np.divide(diag_ends, diag_table, out=np.zeros_like(diag_ends), where=~zero)


def integrate_two_point_qmc(
    integrands: list["DiagramIntegrand"],
    t_f: float,
    positions: dict[str, float],
    cache: "PropagatorCache",
    t_min: float | None = None,
    n_samples: int = 2**14,
    seed: int | None = None,
    external_times: dict[str, float] | None = None,
) -> tuple[float, float]:
    """Vectorised QMC integration for two-point correlation functions.

    Evaluates the sum of diagram integrands at external time *t_f*
    with spatial points at the positions given by *positions*.  This
    is the standard entry point for computing correlators such as
    ``⟨φ(x, t) φ(y, t)⟩`` where *x* and *y* may differ.

    Unlike :func:`integrate_moment`, which assigns a single direction
    value to all spatial points, this function supports per-point
    spatial positions and applies the appropriate spatial factor to
    each correlation propagator automatically.

    The spatial factor for a *C*-propagator connecting points at
    positions *n₁* and *n₂* is computed as::

        κ²(n₁, t_ref; n₂, t_ref) / κ²(n₀, t_ref; n₀, t_ref)

    where *n₀* is the position the table was built at.  This is exact for
    separable kernels, where the factor does not depend on time.  It is not
    checked otherwise: a κ² whose time shape depends on separation gets a
    number with no warning, 57 percent low at one measured point.  Build a
    spatial table for such a kernel and call :func:`integrate_moment`.

    Requires :meth:`PropagatorCache.precompute_C_table` to have been
    called for the batch *C* evaluation fast path.

    Args:
        integrands: List of :class:`DiagramIntegrand` objects (one per
            non-vanishing Feynman diagram).
        t_f: External (observation) time: the DEFAULT time for every
            external point, and the ceiling for causal upper bounds.
        external_times: ``{point_name: time}`` overriding *t_f* per point,
            so ``C(x, t; y, t')`` and ``R(t, t')`` are reachable here too.
            ``None`` pins every external at *t_f*, bit-identically to
            before.  Same validation as
            :meth:`DiagramIntegrand.integrate_moment_qmc_vectorized`.
        positions: ``{point_name: position}`` mapping each spatial
            point name (e.g. ``"x"``, ``"y"``) to a scalar spatial
            coordinate.  Points not in the dict default to 0.
        cache: A :class:`PropagatorCache` with pre-computed *C* table.
        t_min: Lower time bound; the default is the model's ``t_min``.
        n_samples: Number of Sobol samples (should be a power of 2).
        seed: Random seed for the Sobol sequence.

    Returns:
        ``(estimate, std_error)`` for the summed two-point function.

    Raises:
        ValueError: if *positions* places two points of one R-connected
            direction group at different coordinates.  ``⟨φ(x) φ(y)⟩``
            never does (with one ψ leg per vertex no R chain joins two
            φ externals), but an observable with a response leg or a
            local vertex with two ψ legs does; see
            :func:`_require_one_position_per_group`.
    """
    from .ext.qmc import integrate_two_point_qmc as integrate
    return integrate(integrands, t_f, positions, cache, t_min, n_samples, seed, external_times)

# These controls and hooks were writable at the original evaluation module.

_forward_writes(sys.modules[__name__], {
    "_require_one_position_per_group": (_integrand,),
    "_REALITY_TOL": (_reality,),
    "_REALITY_FLOOR": (_reality,),
    "_isotropic_C": (_reality, _contraction, _integrand),
    "_sum_gl_block_totals": (_gl,),
    "_gl_tensor_blocks": (_gl,),
})

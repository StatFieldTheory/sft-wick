"""Compatibility imports for the canonical implementation in _core.causal_times."""

from __future__ import annotations

from typing import Callable

from ._core.shifted_times import ShiftedBounds
from ._core.causal_times import (
    _TimeBound as _TimeBound,
    _batch_time_reader as _batch_time_reader,
    _causal_bounds as _causal_bounds,
    _causal_lower_bound_sources as _causal_lower_bound_sources,
    _causal_reachability as _causal_reachability,
    _causal_times as _causal_times,
    _read_only_times as _read_only_times,
    _refuse_a_time_loop as _refuse_a_time_loop,
    _resolve_external_times as _resolve_external_times,
    _swept_external_order as _swept_external_order,
)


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

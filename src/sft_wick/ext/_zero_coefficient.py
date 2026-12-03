"""Proof that the static coefficient of a diagram is exactly zero."""

from __future__ import annotations

from collections import Counter
import math
from typing import Any

import numpy as np

from .. import _dense_contraction as _dense
from .._factorized_coupling import factorized_state

#: Planned operations of one proof, about a second of boolean contraction.
_MAX_WORK = 2**31


def coefficient_vanishes(integrand: Any) -> bool:
    """Whether the static coefficient of ``integrand`` is proved to be 0.

    A factorized integrand holds a zero placeholder until it builds its
    coefficient.  The factors are examined instead, and the coefficient is
    not built.  ``snapshot.nonzero == 0`` alone is no proof, because the
    count can be a lower bound.  ``False`` means nonzero or not proved.

    An integrand that carries the coefficient of another names it with
    ``_coefficient_source()``, and that one is examined; ``None`` there
    means not proved.  An integrand whose coupling array may stand in for
    factors it keeps itself decides with ``_coefficient_vanishes()``;
    ``None`` there leaves the coupling array to the rules below.
    """
    source = getattr(type(integrand), "_coefficient_source", None)
    if source is not None:
        inner = source(integrand)
        return inner is not None and coefficient_vanishes(inner)
    own = getattr(type(integrand), "_coefficient_vanishes", None)
    verdict = None if own is None else own(integrand)
    if verdict is not None:
        return verdict
    array, snapshot = factorized_state(integrand)
    if integrand.dynamic_coupling is not None or array is None:
        return False
    if snapshot is None:
        return not np.any(array)
    available = integrand._contraction_max_bytes - snapshot.nbytes
    return not snapshot.nonzero and all(
        _product_vanishes(monomial, snapshot.arrays, available) for monomial in snapshot.monomials
    )


def _product_vanishes(monomial: Any, arrays: tuple, available: int) -> bool:
    """Whether some factor of ``monomial`` is 0 at every assignment of the labels.

    NumPy contracts boolean arrays with OR and AND, so nothing cancels,
    underflows or overflows.  A label that only one factor carries is reduced
    first; the rest is contracted pairwise.  The 0/1 arrays must fit in
    ``available`` bytes and the contraction in ``_MAX_WORK`` operations,
    otherwise the product is not proved to vanish.
    """
    # ``phase`` folds the scalars together, so it can underflow to 0.
    if any(largest == 0.0 for largest, _ in monomial.scales):
        return True
    factors = []
    for slot, _, slices, labels in monomial.factors:
        # A repeated label selects a diagonal, which is a view.
        kept = tuple(dict.fromkeys(labels))
        array = np.einsum(arrays[slot][slices], labels, kept)
        if not np.any(array):
            return True
        factors.append((array, kept))
    carried = Counter(label for _, kept in factors for label in kept)
    dims = {label: dim for array, kept in factors for label, dim in zip(kept, array.shape)}
    # A one-element sample axis gives the planner its required output label.
    labels = ((0,), *(tuple(k for k in kept if carried[k] > 1) for _, kept in factors))
    shapes = ((1,), *(tuple(dims[k] for k in shared) for shared in labels[1:]))
    plan = _dense.plan_contraction(shapes, labels)
    if plan is None or plan[1] > _MAX_WORK or plan[2] + sum(map(math.prod, shapes)) > available:
        return False
    patterns = [np.ones(1, dtype=bool)]
    for array, kept in factors:
        patterns.append(np.any(array, axis=tuple(i for i, k in enumerate(kept) if carried[k] == 1)))
    return not _dense.execute(zip(patterns, labels), plan[0])[0]

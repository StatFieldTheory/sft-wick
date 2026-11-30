"""Ordered evaluation of symbolic coupling factors and static integrand construction."""

from __future__ import annotations

import numpy as np

from .expressions import (
    Expr,
    ImaginaryUnit,
    KroneckerDelta,
    Product,
    Rational,
    Sum,
    Symbol,
)
from .indices import pinned_component


def build_static_integrand(term, coupling_values, fixed_indices=None, *, spatial=None,
                           integrand_type=None, **options):
    """Bind an already expanded diagram to its static component tensors."""
    if spatial is None:
        spatial = term.analyze_spatial()
    if integrand_type is None:
        from .integrand import DiagramIntegrand
        integrand_type = DiagramIntegrand
    pins = {} if fixed_indices is None else dict(fixed_indices)
    return integrand_type(
        diagram_term=term,
        spatial=spatial,
        coupling_array=term.evaluate_coupling(coupling_values, pins),
        fixed_indices=pins,
        **options,
    )


def _eval_symbolic(
    expr: Expr,
    symbol_values: dict,
    index_map: dict[str, int],
) -> float:
    """Recursively evaluate a symbolic expression with concrete values.

    Args:
        expr: The symbolic expression.
        symbol_values: ``{name: numpy_array}`` mapping coupling names
            to numeric arrays.
        index_map: ``{index_name: int_value}`` mapping component index
            names to concrete integer values.

    Returns:
        The numeric value as a float or complex.
    """
    if isinstance(expr, Rational):
        return expr.numerator / expr.denominator
    if isinstance(expr, Symbol):
        arr = symbol_values[expr.name]
        if expr.indices:

            idx = tuple(_resolve_index(i, index_map) for i in expr.indices)
            val = arr[idx]
        else:
            val = arr
        val = np.asarray(val)
        if val.ndim != 0:
            if val.size == 1:
                # Tolerate a size-1 array in any shape, e.g. (1,1,1,1).
                val = val.reshape(())
            else:
                raise ValueError(
                    f"coupling '{expr.name}' carries "
                    f"{len(expr.indices)} component index/indices in this "
                    f"diagram, so indexing its value left an array of shape "
                    f"{np.shape(val)} rather than a scalar.  For a scalar "
                    f"field (n_components=1) the vertex indices are stripped "
                    f"entirely, so the coupling must be a 0-d value (e.g. "
                    f"np.array(1j)), not a rank-{np.ndim(arr)} array."
                )
        return complex(val) if np.iscomplexobj(arr) else float(val)
    if isinstance(expr, Product):
        result: complex | float = 1.0
        for f in expr.factors:
            result *= _eval_symbolic(f, symbol_values, index_map)
        return result
    if isinstance(expr, Sum):
        return sum(_eval_symbolic(t, symbol_values, index_map) for t in expr.terms)
    if isinstance(expr, KroneckerDelta):
        # Resolve each index against ``index_map``, else as a literal
        # component read as a Symbol index or a propagator leg reads it
        # ('1' is component 0).  The delta is 1 iff the two indices
        # resolve to the same component, else 0.
        first = _delta_component(expr.index1, index_map)
        return 1.0 if first == _delta_component(expr.index2, index_map) else 0.0
    if isinstance(expr, ImaginaryUnit):
        return 1j
    raise TypeError(f"Cannot numerically evaluate {type(expr).__name__}")


def _resolve_index(i: str, index_map: dict) -> int:
    """The component of a coupling index: its ``index_map`` pin, else its
    literal reading ('1' is component 0)."""
    component = pinned_component(i, index_map)
    if component is None:
        raise KeyError(
            f"Index '{i}' not found in index_map and is not a literal integer. "
            "Pass it via the fixed_indices argument of evaluate_coupling()."
        )
    return component


def _delta_component(i: str, index_map: dict) -> int:
    """The component a ``KroneckerDelta`` index denotes, as an ``int``
    (:func:`~sft_wick.indices.pinned_component`)."""
    component = pinned_component(i, index_map)
    if component is None:
        raise KeyError(
            f"KroneckerDelta index {i!r} not found in index_map "
            f"and is not a literal integer. Pass it via the "
            f"fixed_indices argument of evaluate_coupling()."
        )
    return int(component)

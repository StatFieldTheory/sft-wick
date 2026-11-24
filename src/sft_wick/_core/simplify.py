"""Expression simplification for Wick contraction results.

Pipeline:
1. Flatten nested Sum/Product
2. Absorb rational prefactors in products
3. Eliminate zeros
4. Canonical ordering of propagators
5. Term collection (combine like terms)
6. Diagram-based collection (group by Feynman diagram isomorphism)
"""

from __future__ import annotations

import math as math
from collections import Counter as Counter, defaultdict
from collections.abc import Collection as Collection, Iterable as Iterable, Mapping
from fractions import Fraction
from itertools import permutations as permutations, product as product
from typing import NamedTuple as NamedTuple

from .expressions import (
    ZERO,
    ONE,
    DiracDelta as DiracDelta,
    TimeDelta as TimeDelta,
    Expr,
    IntegralOver,
    KroneckerDelta as KroneckerDelta,
    Product,
    Propagator,
    Rational,
    Sum,
    SumOverIndex,
    Symbol,
    canonical_edge,
)
from .indices import fresh_names as fresh_names

# Retain the existing deep-import names for graph and index operations.
from .diagram_matching import (
    _complete_permutation as _complete_permutation,
    _same_time_edges as _same_time_edges,
    _canonical_diagram_form as _canonical_diagram_form,
    _try_add_index_perm as _try_add_index_perm,
    _edge_key as _edge_key,
    _maps_edges_onto as _maps_edges_onto,
    _rename_dummies as _rename_dummies,
    _index_profile as _index_profile,
    _components as _components,
    _match_propagators_after_spatial as _match_propagators_after_spatial,
)
from .index_substitution import (
    diagonal_index_sub as diagonal_index_sub,
    strip_isotropic as strip_isotropic,
    _DiagTerm as _DiagTerm,
    _MAX_DIAGONAL_TERMS as _MAX_DIAGONAL_TERMS,
    _has_structure as _has_structure,
    _refuse_rebinding as _refuse_rebinding,
    _multiply_terms as _multiply_terms,
    _additive_terms as _additive_terms,
    _binder as _binder,
    _diag_term as _diag_term,
    _rebuild_terms as _rebuild_terms,
    _canonical_expr_indices as _canonical_expr_indices,
    expr_labels as expr_labels,
    _apply_index_sub as _apply_index_sub,
)


def simplify(expr: Expr) -> Expr:
    """Main simplification entry point."""
    expr = _flatten(expr)
    expr = _absorb_rationals(expr)
    expr = _eliminate_zeros(expr)
    expr = _collect_terms(expr)
    return expr


def _flatten(expr: Expr) -> Expr:
    """Recursively flatten nested Sum and Product."""
    if isinstance(expr, Sum):
        flat_terms: list[Expr] = []
        for t in expr.terms:
            t = _flatten(t)
            if isinstance(t, Sum):
                flat_terms.extend(t.terms)
            else:
                flat_terms.append(t)
        return Sum(tuple(flat_terms))

    if isinstance(expr, Product):
        flat_factors: list[Expr] = []
        for f in expr.factors:
            f = _flatten(f)
            if isinstance(f, Product):
                flat_factors.extend(f.factors)
            else:
                flat_factors.append(f)
        return Product(tuple(flat_factors))

    if isinstance(expr, IntegralOver):
        return IntegralOver(expr.variable, _flatten(expr.body))

    if isinstance(expr, SumOverIndex):
        return SumOverIndex(expr.index_name, expr.dimension, _flatten(expr.body))

    return expr


def _absorb_rationals(expr: Expr) -> Expr:
    """In a Product, multiply all Rational factors into a single prefactor."""
    if isinstance(expr, Product):
        coeff = Fraction(1)
        other_factors: list[Expr] = []
        for f in expr.factors:
            f = _absorb_rationals(f)
            if isinstance(f, Rational):
                coeff *= f.to_fraction()
            else:
                other_factors.append(f)

        if coeff == 0:
            return ZERO
        if not other_factors:
            return Rational(coeff.numerator, coeff.denominator)
        if coeff == 1:
            if len(other_factors) == 1:
                return other_factors[0]
            return Product(tuple(other_factors))
        return Product(
            (Rational(coeff.numerator, coeff.denominator), *other_factors)
        )

    if isinstance(expr, Sum):
        return Sum(tuple(_absorb_rationals(t) for t in expr.terms))

    if isinstance(expr, IntegralOver):
        return IntegralOver(expr.variable, _absorb_rationals(expr.body))

    if isinstance(expr, SumOverIndex):
        return SumOverIndex(
            expr.index_name, expr.dimension, _absorb_rationals(expr.body)
        )

    return expr


def _eliminate_zeros(expr: Expr) -> Expr:
    """Remove zero terms from sums; collapse products containing zero."""
    if isinstance(expr, Sum):
        terms = [_eliminate_zeros(t) for t in expr.terms]
        terms = [t for t in terms if not _is_zero(t)]
        if not terms:
            return ZERO
        if len(terms) == 1:
            return terms[0]
        return Sum(tuple(terms))

    if isinstance(expr, Product):
        factors = [_eliminate_zeros(f) for f in expr.factors]
        if any(_is_zero(f) for f in factors):
            return ZERO
        factors = [f for f in factors if not _is_one(f)]
        if not factors:
            return ONE
        if len(factors) == 1:
            return factors[0]
        return Product(tuple(factors))

    if isinstance(expr, IntegralOver):
        body = _eliminate_zeros(expr.body)
        if _is_zero(body):
            return ZERO
        return IntegralOver(expr.variable, body)

    if isinstance(expr, SumOverIndex):
        body = _eliminate_zeros(expr.body)
        if _is_zero(body):
            return ZERO
        return SumOverIndex(expr.index_name, expr.dimension, body)

    return expr


def _is_zero(expr: Expr) -> bool:
    return isinstance(expr, Rational) and expr.is_zero


def _is_one(expr: Expr) -> bool:
    return isinstance(expr, Rational) and expr.is_one


def _propagator_key(p: Propagator) -> tuple:
    """Canonical sort key for a propagator."""
    return (p.kind, p.spatial_left, p.spatial_right, p.index_left or "", p.index_right or "")


def _term_signature(expr: Expr) -> tuple | None:
    """Extract the non-coefficient part of a term for grouping.

    A term is either:
      - A single Propagator
      - A Product of (optional Rational) * Propagators * Symbols * IntegralOvers * SumOverIndices
    Returns a hashable signature, or None if it can't be grouped.

    An IntegralOver or SumOverIndex enters whole, body included:
    ``h sum_k G_ijk`` and ``h sum_k G_jik`` are different terms.
    """
    if isinstance(expr, Propagator):
        return (("prop", _propagator_key(expr)),)

    if isinstance(expr, Product):
        parts: list[tuple] = []
        for f in expr.factors:
            if isinstance(f, Rational):
                continue  # skip coefficient
            if isinstance(f, Propagator):
                parts.append(("prop", _propagator_key(f)))
            elif isinstance(f, Symbol):
                parts.append(("sym", f.name, f.indices, f.spatial_args))
            elif isinstance(f, (IntegralOver, SumOverIndex)):
                parts.append(("bound", f))
            else:
                return None  # can't group
        return tuple(sorted(parts, key=lambda part: (part[0], str(part[1:]))))

    return None


def _get_coefficient(expr: Expr) -> Fraction:
    """Extract the rational coefficient from a term."""
    if isinstance(expr, Rational):
        return expr.to_fraction()
    if isinstance(expr, Product):
        coeff = Fraction(1)
        for f in expr.factors:
            if isinstance(f, Rational):
                coeff *= f.to_fraction()
        return coeff
    return Fraction(1)


def _set_coefficient(expr: Expr, coeff: Fraction) -> Expr:
    """Replace the rational coefficient of a term."""
    if isinstance(expr, Rational):
        return Rational(coeff.numerator, coeff.denominator)

    if isinstance(expr, Product):
        non_rational = [f for f in expr.factors if not isinstance(f, Rational)]
        if coeff == 1:
            if len(non_rational) == 1:
                return non_rational[0]
            return Product(tuple(non_rational))
        return Product(
            (Rational(coeff.numerator, coeff.denominator), *non_rational)
        )

    # expr has implicit coefficient 1
    if coeff == 1:
        return expr
    return Product((Rational(coeff.numerator, coeff.denominator), expr))


def _collect_terms(expr: Expr) -> Expr:
    """Combine terms with identical propagator structures."""
    if not isinstance(expr, Sum):
        return expr

    groups: defaultdict[tuple | None, list[Expr]] = defaultdict(list)
    ungroupable: list[Expr] = []

    for term in expr.terms:
        sig = _term_signature(term)
        if sig is not None:
            groups[sig].append(term)
        else:
            ungroupable.append(term)

    collected: list[Expr] = []
    for sig, terms in groups.items():
        total_coeff = sum((_get_coefficient(t) for t in terms), Fraction(0))
        if total_coeff != 0:
            representative = terms[0]
            collected.append(_set_coefficient(representative, total_coeff))

    collected.extend(ungroupable)

    if not collected:
        return ZERO
    if len(collected) == 1:
        return collected[0]
    return Sum(tuple(collected))


# ---------------------------------------------------------------------------
# Diagram-based collection
# ---------------------------------------------------------------------------


def collect_by_diagram(expr: Expr) -> Expr:
    """Collect terms whose Feynman diagrams are isomorphic.

    Groups terms that represent the same Feynman diagram under
    relabeling of dummy integration variables and summation indices.
    Factors out canonical propagators and sums coupling coefficients
    with appropriately permuted indices.

    This correctly handles:

    - **Spatial variable relabeling**: integration variables can be
      freely permuted (e.g. ``y_0 ↔ y_1`` at second order).
    - **C propagator symmetry**: ``C(x, y) = C(y, x)``.
    - **Coupling permutation**: index permutations are applied to the
      outer coupling symbols, producing a sum of permuted couplings.

    Only bound labels are dummies: an index summed by an enclosing
    :class:`~sft_wick.expressions.SumOverIndex`, and only onto an index
    summed over the same range, and a point integrated by an enclosing
    :class:`~sft_wick.expressions.IntegralOver`.  A free index is fixed.
    A renaming reaches every factor of the term, including factors outside
    the inner sum that carry a dummy, such as a Kronecker delta.

    Example::

        sum_{i0 i1 i2} F_{i0 i1 i2} × [R_{a i2}(x,y) C_{i0 i1}(y,y)
                                       + R_{a i1}(x,y) C_{i0 i2}(y,y)]

    becomes::

        sum_{i0 i1 i2} (F_{i0 i1 i2} + F_{i0 i2 i1}) × R_{a i2}(x,y) C_{i0 i1}(y,y)
    """
    return _collect_inner(expr, frozenset(), {})


def _collect_inner(
    expr: Expr,
    integration_vars: frozenset[str],
    summation_indices: Mapping[str, int],
) -> Expr:
    """Recursive worker for :func:`collect_by_diagram`.

    Accumulates integration variables and summed indices with their
    ranges as it descends through wrapper nodes, then processes the inner
    Product/Sum structure.
    """
    if isinstance(expr, IntegralOver):
        new_ivars = integration_vars | {expr.variable}
        body = _collect_inner(expr.body, new_ivars, summation_indices)
        return IntegralOver(expr.variable, body)

    if isinstance(expr, SumOverIndex):
        new_sindices = {**summation_indices, expr.index_name: expr.dimension}
        body = _collect_inner(expr.body, integration_vars, new_sindices)
        return SumOverIndex(expr.index_name, expr.dimension, body)

    if isinstance(expr, Sum):
        return Sum(tuple(
            _collect_inner(t, integration_vars, summation_indices)
            for t in expr.terms
        ))

    if not isinstance(expr, Product):
        return expr

    # --- Product: look for an inner Sum to collect ---
    sum_idx = None
    for i, f in enumerate(expr.factors):
        if isinstance(f, Sum):
            sum_idx = i
            break
    if sum_idx is None:
        return expr

    the_sum = expr.factors[sum_idx]
    outer_factors = list(expr.factors[:sum_idx]) + list(expr.factors[sum_idx + 1:])

    # Couplings, and any other outer factor that carries a dummy, are renamed
    # with each term; the rest stay outside as a common factor.
    dummies = integration_vars | summation_indices.keys()
    outer_symbols: list[Expr] = []
    outer_other: list[Expr] = []
    for f in outer_factors:
        if isinstance(f, Symbol) or expr_labels(f) & dummies:
            outer_symbols.append(f)
        else:
            outer_other.append(f)

    # Internal indices: the summed indices those factors carry
    internal_indices: set[str] = set()
    for f in outer_symbols:
        internal_indices.update(expr_labels(f) & summation_indices.keys())
    dimensions = {name: summation_indices[name] for name in internal_indices}

    # Nothing to rename, and no coupling index under which equal terms merge
    if not internal_indices and not integration_vars and not any(
        isinstance(f, Symbol) and f.indices for f in outer_symbols
    ):
        return expr

    # --- Group Sum terms by canonical diagram form ---
    # Pre-group by exact spatial signature to avoid redundant canonical
    # form computations.  Terms with identical spatial signatures share
    # the same canonical form, so _canonical_diagram_form is called once
    # per spatial group instead of once per term.
    groups: dict[
        tuple[tuple[str, str, str], ...],
        list[tuple[list[Propagator], list[Expr], dict[str, str]]],
    ] = {}
    ungroupable: list[Expr] = []

    spatial_sig_groups: dict[
        tuple[tuple[str, str, str], ...],
        list[tuple[list[Propagator], list[Expr]]],
    ] = {}

    for term in the_sum.terms:
        if isinstance(term, Product):
            props = [f for f in term.factors if isinstance(f, Propagator)]
            non_props = [f for f in term.factors if not isinstance(f, Propagator)]
        elif isinstance(term, Propagator):
            props = [term]
            non_props = []
        else:
            props = []

        if not props:
            # No diagram to match: the term keeps the outer factors
            parts = [*outer_symbols, term]
            ungroupable.append(Product(tuple(parts)) if len(parts) > 1 else term)
            continue

        sig = tuple(sorted(
            canonical_edge(p.kind, p.spatial_left, p.spatial_right)
            for p in props
        ))
        spatial_sig_groups.setdefault(sig, []).append((props, non_props))

    for sig, entries in spatial_sig_groups.items():
        # Compute canonical form once for the group representative
        ref_props = entries[0][0]
        canonical_form, mapping = _canonical_diagram_form(ref_props, integration_vars)
        for props, non_props in entries:
            groups.setdefault(canonical_form, []).append((props, non_props, mapping))

    # --- Merge each group ---
    new_sum_terms: list[Expr] = []

    for canonical_form, group in groups.items():
        if len(group) == 1:
            # Single term: reconstruct with coupling symbols included
            props, non_props, _ = group[0]
            parts: list[Expr] = list(outer_symbols) + non_props + props
            if len(parts) == 1:
                new_sum_terms.append(parts[0])
            else:
                new_sum_terms.append(Product(tuple(parts)))
            continue

        # Multiple terms with same canonical diagram form
        ref_props, ref_non_props, ref_mapping = group[0]
        ref_inv = {v: k for k, v in ref_mapping.items()}

        coupling_terms: list[Expr] = []

        for props, non_props, mapping in group:
            # Spatial permutation: other -> canonical -> ref
            spatial_perm: dict[str, str] = {}
            for orig, canon in mapping.items():
                target = ref_inv.get(canon, canon)
                if orig != target:
                    spatial_perm[orig] = target

            # Component index permutation via propagator matching, completed
            # to renamings of the dummy indices and the dummy points that map
            # the term onto the reference propagators.
            comp_perm = _match_propagators_after_spatial(
                ref_props, props, spatial_perm, internal_indices, dimensions,
            )
            index_perm = (
                None if comp_perm is None
                else _complete_permutation(comp_perm, dimensions)
            )
            point_perm = _complete_permutation(spatial_perm)
            if (
                index_perm is None
                or point_perm is None
                or not _maps_edges_onto(ref_props, props, index_perm, point_perm)
            ):
                # Cannot merge: add as separate term with coupling
                parts = list(outer_symbols) + non_props + props
                ungroupable.append(
                    Product(tuple(parts)) if len(parts) > 1 else parts[0]
                )
                continue

            # Apply to the renamed outer factors + inner non-props
            permuted_factors = [
                _rename_dummies(f, index_perm, point_perm)
                for f in (*outer_symbols, *non_props)
            ]

            if not permuted_factors:
                coupling_terms.append(ONE)
            elif len(permuted_factors) == 1:
                coupling_terms.append(permuted_factors[0])
            else:
                coupling_terms.append(Product(tuple(permuted_factors)))

        if not coupling_terms:
            continue

        # Build coupling sum
        if len(coupling_terms) == 1:
            coupling_expr: Expr = coupling_terms[0]
        else:
            # Fast path: sum bare Rationals directly
            if all(isinstance(t, Rational) for t in coupling_terms):
                total = sum(t.to_fraction() for t in coupling_terms)
                coupling_expr = Rational(total.numerator, total.denominator)
            else:
                coupling_expr = simplify(Sum(tuple(coupling_terms)))

        collected_term = Product((coupling_expr,) + tuple(ref_props))
        new_sum_terms.append(collected_term)

    new_sum_terms.extend(ungroupable)

    if not new_sum_terms:
        return ZERO  # an empty inner sum

    if len(new_sum_terms) == 1:
        new_inner = new_sum_terms[0]
    else:
        new_inner = Sum(tuple(new_sum_terms))

    if outer_other:
        return Product(tuple(outer_other) + (new_inner,))
    return new_inner


# Keep old name as alias for backward compatibility
collect_by_topology = collect_by_diagram


# ---------------------------------------------------------------------------
# Diagonal propagator simplification
# ---------------------------------------------------------------------------


def diagonal_propagators(
    expr: Expr,
    *,
    diag_R: bool = False,
    diag_C: bool = False,
    iso_R: bool = False,
    iso_C: bool = False,
) -> Expr:
    r"""Enforce diagonal and/or isotropic propagator constraints.

    When ``diag_R=True``, response propagators are diagonal:
    :math:`R_{ij}(x,y) = \delta_{ij}\,R(x,y)`.  This substitutes the
    constraint :math:`i = j` into couplings and propagators, eliminating
    one summation index per constrained propagator.

    When ``diag_C=True``, the same is done for correlation propagators.

    When ``iso_R=True`` (implies ``diag_R=True``), all diagonal R entries
    are further assumed equal: :math:`R_{ii}(x,y) = R(x,y)`.  The
    remaining component index is dropped from R propagators entirely.

    When ``iso_C=True`` (implies ``diag_C=True``), the same for C.

    Args:
        expr: Expression to simplify.
        diag_R: Enforce diagonal response propagators.
        diag_C: Enforce diagonal correlation propagators.
        iso_R: Enforce isotropic (index-free) response propagators.
        iso_C: Enforce isotropic (index-free) correlation propagators.

    Returns:
        Simplified expression with the requested constraints applied.  A
        product of sums comes back expanded into additive terms.

    Raises:
        ValueError: if a summed index or integrated point is bound twice in
            one product, a sum rebinds a name inside it, or a product would
            expand past ``2**20`` terms.
    """
    diag_R = diag_R or iso_R
    diag_C = diag_C or iso_C
    if not diag_R and not diag_C:
        return expr
    reduced = [
        _diag_term(term, diag_R, diag_C, iso_R, iso_C)
        for term in _additive_terms(expr)
    ]
    return _canonical_expr_indices(simplify(_rebuild_terms(reduced)))

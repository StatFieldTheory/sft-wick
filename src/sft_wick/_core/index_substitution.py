"""Diagonal component constraints and bound index substitution."""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable
from itertools import product
from typing import NamedTuple

from .expressions import (
    _is_node,
    DiracDelta,
    Expr,
    IntegralOver,
    KroneckerDelta,
    ONE,
    Product,
    Propagator,
    Sum,
    SumOverIndex,
    Symbol,
    TimeDelta,
    ZERO,
)
from .indices import fresh_names

#: Maximum number of terms materialized for a diagonal product.
_MAX_DIAGONAL_TERMS = 2**20


def diagonal_index_sub(
    propagators: Iterable[Propagator],
    summed: Collection[str],
    diag_R: bool,
    diag_C: bool,
) -> tuple[dict[str, str], list[KroneckerDelta]]:
    r"""Index substitution implied by the diagonal propagators of one term.

    Args:
        propagators: The propagators of a single additive term.
        summed: The indices that term sums over.
        diag_R: Enforce diagonal response propagators.
        diag_C: Enforce diagonal correlation propagators.

    Returns:
        ``(sub, deltas)``.  ``sub`` maps each merged index to the survivor
        of its class, an external index when the class has one, since
        :math:`\sum_i \delta_{ia} f(i) = f(a)`.  A summed key of ``sub`` is
        eliminated from this term only.  ``deltas`` holds one
        :class:`KroneckerDelta` for each merged pair of external indices,
        which no sum absorbs.
    """
    constraints = [
        (p.index_left, p.index_right)
        for p in propagators
        if p.index_left is not None
        and p.index_right is not None
        and p.index_left != p.index_right
        and ((p.kind == "R" and diag_R) or (p.kind == "C" and diag_C))
    ]

    # Union-find for index equivalences (prefer external index as root)
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while x in parent:
            x = parent[x]
        return x

    for left, right in constraints:
        rl, rr = find(left), find(right)
        if rl == rr:
            continue
        if rl in summed and rr not in summed:
            parent[rl] = rr
        else:
            parent[rr] = rl

    sub = {
        idx: find(idx)
        for idx in sorted({k for pair in constraints for k in pair})
        if find(idx) != idx
    }
    pairs = {
        tuple(sorted((idx, root)))
        for idx, root in sub.items()
        if idx not in summed and root not in summed
    }
    return sub, [KroneckerDelta(a, b) for a, b in sorted(pairs)]


def strip_isotropic(p: Propagator, iso_R: bool, iso_C: bool) -> Propagator:
    """Drop the equal component indices of ``p`` under an isotropy flag."""
    if (
        p.index_left is not None
        and p.index_left == p.index_right
        and ((p.kind == "R" and iso_R) or (p.kind == "C" and iso_C))
    ):
        return Propagator(p.kind, None, None, p.spatial_left, p.spatial_right)
    return p


class _DiagTerm(NamedTuple):
    """One additive term: its own sums and integrals over a flat product.

    A delta constraint belongs to a single term, so the sums have to be
    held per term: in sum_i (G_i C_ai + H_ii C_bb) the first
    term loses i and the second keeps it.
    """

    sums: tuple[tuple[str, int], ...]
    integrals: tuple[str, ...]
    factors: tuple[Expr, ...]

    def bound(self) -> set[str]:
        return {name for name, _ in self.sums} | set(self.integrals)

    def labels(self) -> set[str]:
        out = self.bound()
        for f in self.factors:
            out |= expr_labels(f)
        return out


def _has_structure(expr: Expr) -> bool:
    """True when ``expr`` holds a propagator, a sum or an integral."""
    if isinstance(expr, (Propagator, SumOverIndex, IntegralOver)):
        return True
    if _is_node(expr, Sum):
        return any(_has_structure(t) for t in expr.terms)
    if _is_node(expr, Product):
        return any(_has_structure(f) for f in expr.factors)
    return False


def _refuse_rebinding(names: set[str]) -> None:
    """Pulling a sum or integral outwards must not capture another label."""
    if names:
        raise ValueError(
            "diagonal_propagators needs each summed index and integrated "
            f"point to be bound once in a product; got {sorted(names)}"
        )


def _multiply_terms(left: _DiagTerm, right: _DiagTerm) -> _DiagTerm:
    """Product of two terms, with their sums and integrals pulled out."""
    conflicts = left.bound() & right.labels() if left.sums or left.integrals else set()
    if right.sums or right.integrals:
        conflicts.update(right.bound() & left.labels())
    _refuse_rebinding(conflicts)
    return _DiagTerm(
        left.sums + right.sums,
        left.integrals + right.integrals,
        left.factors + right.factors,
    )


def _additive_terms(expr: Expr) -> list[_DiagTerm]:
    """Expand ``expr`` into additive terms.

    A factor with no propagator, sum or integral (a coupling sum, say) stays
    whole.
    """
    if isinstance(expr, (SumOverIndex, IntegralOver)):
        outer = _binder(expr)
        terms = _additive_terms(expr.body)
        for term in terms:
            _refuse_rebinding(term.bound() & outer.bound())
        return [
            _DiagTerm(
                outer.sums + t.sums, outer.integrals + t.integrals, t.factors
            )
            for t in terms
        ]
    if isinstance(expr, Sum) and _has_structure(expr):
        return [term for t in expr.terms for term in _additive_terms(t)]
    if isinstance(expr, Product) and _has_structure(expr):
        parts = [_additive_terms(f) for f in expr.factors]
        size = math.prod(len(part) for part in parts)
        if size > _MAX_DIAGONAL_TERMS:
            raise ValueError(
                f"diagonal_propagators would expand a product into {size} "
                f"terms, above the limit of {_MAX_DIAGONAL_TERMS}."
            )
        terms = [_DiagTerm((), (), ())]
        for part in parts:
            terms = [
                _multiply_terms(left, right) for left, right in product(terms, part)
            ]
        return terms
    return [_DiagTerm((), (), (expr,))]


def _binder(expr: SumOverIndex | IntegralOver) -> _DiagTerm:
    """The empty term carrying the sum or integral that ``expr`` opens."""
    if isinstance(expr, SumOverIndex):
        return _DiagTerm(((expr.index_name, expr.dimension),), (), ())
    return _DiagTerm((), (expr.variable,), ())


def _diag_term(
    term: _DiagTerm, diag_R: bool, diag_C: bool, iso_R: bool, iso_C: bool
) -> _DiagTerm:
    """Apply the constraints of one term, removing only the sums it eliminates."""
    summed = {name for name, _ in term.sums}
    propagators = [f for f in term.factors if isinstance(f, Propagator)]
    sub, deltas = diagonal_index_sub(propagators, summed, diag_R, diag_C)
    factors = [_apply_index_sub(f, sub) for f in term.factors]
    factors = [
        strip_isotropic(f, iso_R, iso_C) if isinstance(f, Propagator) else f
        for f in factors
    ]
    return _DiagTerm(
        tuple(s for s in term.sums if s[0] not in sub),
        term.integrals,
        (*factors, *deltas),
    )


def _rebuild_terms(terms: list[_DiagTerm]) -> Expr:
    """Sum the terms, sharing the sums and integrals of those that agree."""
    groups: dict[tuple, list[Expr]] = {}
    for term in terms:
        body = (
            term.factors[0]
            if len(term.factors) == 1
            else Product(term.factors) if term.factors else ONE
        )
        groups.setdefault((term.sums, term.integrals), []).append(body)

    out: list[Expr] = []
    for (sums, integrals), bodies in groups.items():
        expr = bodies[0] if len(bodies) == 1 else Sum(tuple(bodies))
        for variable in reversed(integrals):
            expr = IntegralOver(variable, expr)
        for name, dimension in reversed(sums):
            expr = SumOverIndex(name, dimension, expr)
        out.append(expr)
    if not out:
        return ZERO
    return out[0] if len(out) == 1 else Sum(tuple(out))


def _canonical_expr_indices(expr: Expr) -> Expr:
    """Rename SumOverIndex variables to i_0, i_1, ... in DFS first-appearance order.

    The new names skip every other label in ``expr`` (an observable index
    or point spelled ``i_0``, say), which would otherwise be captured by
    the renamed sum.
    """
    seen: dict[str, None] = {}
    pending = [expr]
    while pending:
        node = pending.pop()
        if _is_node(node, SumOverIndex):
            seen[node.index_name] = None
            pending.append(node.body)
        elif _is_node(node, IntegralOver):
            pending.append(node.body)
        elif _is_node(node, Product):
            pending.extend(reversed(node.factors))
        elif _is_node(node, Sum):
            pending.extend(reversed(node.terms))
    if not seen:
        return expr
    targets = fresh_names("i", len(seen), expr_labels(expr) - seen.keys())
    rename = {old: new for old, new in zip(seen, targets) if old != new}
    if not rename:
        return expr
    return _apply_index_sub(expr, rename)


def expr_labels(expr: Expr) -> set[str]:
    """Every component-index name and spatial label in ``expr``, bound or
    free: propagator and symbol indices and points, Kronecker and Dirac
    delta arguments, summed indices and integrated points."""
    out: set[str] = set()

    def _walk(e: Expr) -> None:
        if _is_node(e, Propagator):
            out.update(
                n
                for n in (e.index_left, e.index_right, e.spatial_left, e.spatial_right)
                if n is not None
            )
        elif _is_node(e, Symbol):
            out.update(e.indices)
            out.update(e.spatial_args)
        elif _is_node(e, KroneckerDelta):
            out.update((e.index1, e.index2))
        elif isinstance(e, TimeDelta):
            out.update((e.point, e.anchor))
        elif _is_node(e, DiracDelta):
            out.update((e.arg1, e.arg2))
        elif _is_node(e, SumOverIndex):
            out.add(e.index_name)
            _walk(e.body)
        elif _is_node(e, IntegralOver):
            out.add(e.variable)
            _walk(e.body)
        elif _is_node(e, Product):
            for child in e.factors:
                _walk(child)
        elif _is_node(e, Sum):
            for child in e.terms:
                _walk(child)

    _walk(expr)
    return out


def _apply_index_sub(expr: Expr, sub: dict[str, str]) -> Expr:
    """Rename labels in an expression, the one relabeller of the package.

    A symbol's indices and points, a propagator's indices, delta indices
    and summed indices are renamed.  A propagator's points and an integrated
    point are not: the callers that move points do that themselves.
    """
    if not sub:
        return expr
    # A common substitution spans an entire sum of routings. Its monomials
    # repeatedly reference equal symbols; reuse their immutable renamed leaves.
    return _substitute(expr, sub, {} if type(expr) in (Sum, SumOverIndex, IntegralOver) else None)


def _substitute(expr: Expr, sub: dict[str, str],
                symbols: dict[tuple[str, tuple[str, ...], tuple[str, ...], bool], Symbol] | None) -> Expr:
    if _is_node(expr, Symbol):
        key = None
        if (symbols is not None and type(expr) is Symbol and type(expr.name) is str
                and type(expr.indices) is tuple and type(expr.spatial_args) is tuple
                and type(expr.local) is bool
                and all(type(s) is str for s in (*expr.indices, *expr.spatial_args))):
            # Non-native labels can compare equal but render differently.
            key = (expr.name, expr.indices, expr.spatial_args, expr.local)
            if key in symbols:
                return symbols[key]
        new_indices = tuple(sub.get(i, i) for i in expr.indices)
        new_spatial = tuple(sub.get(s, s) for s in expr.spatial_args)
        result = (expr if new_indices == expr.indices and new_spatial == expr.spatial_args
                  else Symbol(expr.name, new_indices, new_spatial, expr.local))
        if key is not None and symbols is not None:
            symbols[key] = result
        return result
    if _is_node(expr, Product):
        return Product(tuple(_substitute(f, sub, symbols) for f in expr.factors))
    if _is_node(expr, Sum):
        return Sum(tuple(_substitute(t, sub, symbols) for t in expr.terms))
    if _is_node(expr, Propagator):
        il = sub.get(expr.index_left, expr.index_left) if expr.index_left else expr.index_left
        ir = sub.get(expr.index_right, expr.index_right) if expr.index_right else expr.index_right
        if il == expr.index_left and ir == expr.index_right:
            return expr
        return Propagator(expr.kind, il, ir, expr.spatial_left, expr.spatial_right)
    if _is_node(expr, KroneckerDelta):
        i1 = sub.get(expr.index1, expr.index1)
        i2 = sub.get(expr.index2, expr.index2)
        if i1 == expr.index1 and i2 == expr.index2:
            return expr
        return KroneckerDelta(i1, i2)
    if _is_node(expr, SumOverIndex):
        new_name = sub.get(expr.index_name, expr.index_name)
        new_body = _substitute(expr.body, sub, symbols)
        if new_name == expr.index_name and new_body is expr.body:
            return expr
        return SumOverIndex(new_name, expr.dimension, new_body)
    if _is_node(expr, IntegralOver):
        new_body = _substitute(expr.body, sub, symbols)
        if new_body is expr.body:
            return expr
        return IntegralOver(expr.variable, new_body)
    return expr

"""Contractions and diagram records for each vertex sequence."""

from __future__ import annotations

from dataclasses import replace
from math import factorial
from typing import Iterable, Iterator, NamedTuple

from . import wick as _wick
from ._connected import (
    ConnectedIncidence,
    SELF_ENERGY_TARGETS,
    connected_sequence_possible,
)
from .action import Action
from .diagrams import DiagramTerm, _is_zero, _symbols_in
from .expressions import (
    ZERO,
    Expr,
    IntegralOver,
    Product,
    Propagator,
    Rational,
    Sum,
    SumOverIndex,
    apply_response_phase,
    count_r,
)
from .fields import FieldOperator
from .indices import (
    IndexContext,
    observable_labels,
)
from .propagators import contract_pair
from .simplify import (
    _apply_index_sub,
    simplify,
)
from .vertices import VertexInstance, all_operators, equal_time_aliases
from .wick import (
    Pairing,
    wick_contract,
    wick_contract_spatial,
)


def _collect_r_absorbed_pairs(
    props: tuple[Propagator, ...],
    absorbed_legs: Iterable[str],
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
    """Identify R-propagators that end on a leg of an
    ``already_R_contracted`` non-local vertex.

    Such a vertex has only ψ legs (:class:`~sft_wick.vertices.Vertex` refuses
    the rest), and ``R(spatial_left, spatial_right) =
    ⟨φ(spatial_left) ψ(spatial_right)⟩``, so the leg is ``spatial_right``.
    The leg's ψ-side gets aliased onto the partner's φ-side (so time and
    direction integration collapses), and the propagator is recorded as
    ``(partner, leg)``, its own ``(spatial_left, spatial_right)``, in the
    returned ``r_absorbed_pairs`` tuple.  The integrand evaluator skips the
    R-factor at evaluation time for any propagator in that set.

    Returns:
        ``(r_absorbed_pairs, leg_to_partner_aliases)``.  The first
        feeds ``DiagramTerm.r_absorbed_pairs``; the second is a list of
        ``(leg, partner)`` alias pairs to merge into the diagram's
        ``equal_time_aliases`` so the leg's time variable is dropped
        from integration.
    """
    if not absorbed_legs:
        return (), ()
    pairs = [
        (p.spatial_left, p.spatial_right)
        for p in props
        if p.kind == "R" and p.spatial_right in absorbed_legs
    ]
    return tuple(sorted(pairs)), tuple(sorted((leg, phi) for phi, leg in pairs))


def _pin_absorbed_leg_indices(dt: DiagramTerm) -> DiagramTerm:
    """Give each absorbed R's leg the component index of its partner.

    An ``already_R_contracted`` callable returns the cumulant already
    contracted with R, in the components of the partner points::

        K^R_{c_1..c_m}(p_1..p_m) = Σ_i ∫dz K_{i_1..i_m}(z) Π_k R_{c_k i_k}(p_k, z_k)

    The evaluators skip the absorbed ``R_{c_k i_k}``; what stands in for it
    is ``δ_{c_k i_k}``.  So the leg's summation index ``i_k`` is renamed to
    the partner's ``c_k`` in the coupling and the propagators, and dropped
    from the summation indices.  Only the absorbed R propagators are
    touched: the others keep both indices whatever ``diag_R`` says, which
    is what a matrix-valued R needs.  Before this, only ``diag_R=True`` or
    ``iso_R=True`` applied the delta, and they apply it to every R.

    A leg index that is not one of the term's summation indices is left
    alone, and the R-cache guard (``evaluate._r_index_mismatch``) refuses
    the term.
    """
    absorbed = set(dt.r_absorbed_pairs)
    if not absorbed:
        return dt
    summed = {name for name, _ in dt.summation_indices}
    sub: dict[str, str] = {}
    for p in dt.propagators:
        if p.kind != "R":
            continue
        if (p.spatial_left, p.spatial_right) not in absorbed:
            continue
        partner_idx, leg_idx = p.index_left, p.index_right
        if (
            partner_idx is None
            or leg_idx is None
            or partner_idx == leg_idx
            or leg_idx not in summed
        ):
            continue
        sub[leg_idx] = partner_idx
    if not sub:
        return dt
    return replace(
        dt,
        propagators=tuple(_apply_index_sub(p, sub) for p in dt.propagators),
        coupling_sum=simplify(_apply_index_sub(dt.coupling_sum, sub)),
        summation_indices=tuple(
            (name, dim) for name, dim in dt.summation_indices if name not in sub
        ),
    )


def _split_by_instance_structure(
    props: tuple[Propagator, ...],
    coupling: Expr,
    vertex_instances,
) -> list[tuple]:
    """Split a collected coupling sum by the leg structure of its terms.

    :func:`_collect_grouped_wick` merges pairings related by a relabelling of
    the integration points.  Each leg of a non-local vertex is a point of its
    own, so the merge also moves leg labels between the copies of a vertex:
    one diagram's coupling sum holds ``K(y_0, y_1, y_3) K(y_2, y_4, y_5)``
    next to ``K(y_0, y_1, y_2) K(y_3, y_4, y_5)``.  Which legs belong to one
    copy decides the measure when the vertex is ``equal_time`` (its legs
    share one time) or ``already_R_contracted`` (its legs take their
    partners' times and drop their R factors).  Both used to be read off the
    vertex instances, which is right only for the terms that leave every leg
    on its own instance; up to 0.5.0 the other terms were integrated with
    the wrong measure.

    Each term here gets the aliases and absorbed pairs of its own legs, and
    the terms are grouped by them.  An equal-time class is represented by
    its leg created first, as in :meth:`VertexInstance.instantiate`, so a
    term that keeps the instance legs reproduces the instance aliases.

    A copy is told by its position in the term, not by its coupling name,
    since a flagged vertex and a plain one may share a name.

    Returns:
        The coupling sum, aliases, absorbed pairs, lag relations, and ordered
        grouped templates of each distinct measure, in first-seen order.

    Raises:
        RuntimeError: a term does not list one symbol per vertex instance,
            so its leg structure is undefined.
    """
    leg_rank = {var: k for k, var in enumerate(
        var for vi in vertex_instances for var in vi.spatial_variables
    )}
    terms = coupling.terms if isinstance(coupling, Sum) else (coupling,)
    groups = {}
    for term in terms:
        symbols = _symbols_in(term)
        if len(symbols) != len(vertex_instances):
            raise RuntimeError(
                f"internal: a coupling-sum term lists {len(symbols)} symbols "
                f"where the diagram has {len(vertex_instances)} vertex instances, so "
                f"its leg structure is undefined: {term!r}"
            )
        structure = _instance_structure(props, symbols, vertex_instances, leg_rank)
        groups.setdefault(structure, []).append(term)

    return [(_expression_sum(group_terms), *structure)
            for structure, group_terms in groups.items()]


def _instance_structure(props, symbols, instances, leg_rank=None):
    aliases, shifts, templates, absorbed = [], [], [], set()
    for symbol, instance in zip(symbols, instances, strict=True):
        vertex = instance.vertex
        points = symbol.spatial_args
        if vertex.leg_groups:
            same, lags = vertex.time_relations(points)
            aliases.extend(same)
            shifts.extend(lags)
            roles = tuple(f.field_type.value for f in vertex.fields)
            templates.append((vertex.coupling, points, roles, vertex.leg_groups, vertex.group_mode))
        elif vertex.equal_time:
            if leg_rank is not None:
                points = sorted(points, key=leg_rank.__getitem__)
            aliases.extend(equal_time_aliases(points))
        elif vertex.already_R_contracted:
            absorbed.update(points)
    pairs, extra_aliases = _collect_r_absorbed_pairs(props, absorbed)
    return tuple(sorted({*aliases, *extra_aliases})), pairs, tuple(sorted(shifts)), tuple(templates)


def _tally_order_zero(tally, observable, target) -> None:
    """The R classes of the observable, when order 0 contracts it."""
    if _order_zero_contracts(observable, target):
        tally.add_r_classes(0, *_r_class_census(observable))


class _VertexSequence(NamedTuple):
    """One term of the multinomial expansion of ``S_int^n``, instantiated."""

    instances: list[VertexInstance]
    #: What a pairing indexes (:func:`~sft_wick.vertices.all_operators`).
    operators: list[FieldOperator]
    incidence: ConnectedIncidence | None
    #: ``(-1)^n / n!`` times the multinomial coefficient.
    prefactor: Rational
    #: The integrated points.
    points: frozenset[str]
    #: ``points`` in the order of ``DiagramTerm.integration_vars``.
    integration_vars: tuple[str, ...]
    summation_indices: tuple[tuple[str, int], ...]
    #: Whether a vertex is ``equal_time`` or ``already_R_contracted``.
    has_leg_structure: bool
    #: Position in the ``(vertex_seq, multinomial)`` list of the order.
    index: int

    grouped_time_aliases: dict[str, str]

    def allows_r_edges(self, edges):
        aliases = self.grouped_time_aliases
        return not _wick.r_vanishes(
            (aliases.get(a, a), aliases.get(b, b)) for a, b in edges
        )

    def spatial_topologies(self):
        topologies = wick_contract_spatial(self.operators)
        if self.grouped_time_aliases:
            topologies = {sig: record for sig, record in topologies.items()
                          if self.allows_r_edges((a, b) for kind, a, b in sig if kind == "R")}
        if self.incidence is not None:
            return self.incidence.prune_topologies(topologies)
        return topologies

    def keeps_pairing(self, pairing):
        operators = self.operators
        if self.incidence is not None and not self.incidence.accepts(pairing):
            return False
        return self.allows_r_edges(
            (operators[i].spatial_arg, operators[j].spatial_arg)
            for i, j in pairing if operators[j].is_response
        )


def _vertex_sequences(
    observable: list[FieldOperator],
    action: Action,
    n: int,
    target: str,
    combinations=None, *, kernel_incidence=None,
) -> Iterator[_VertexSequence]:
    """The vertex sequences of order ``n >= 1`` that ``target`` can keep.

    Nothing at order 0: its observable has no vertices (:func:`_order_zero`).
    ``combinations`` is the ``(vertex_seq, multinomial)`` list of the order,
    by default ``action.all_vertex_combinations(n)``; ``index`` counts its
    entries, the skipped ones included.
    """
    if n == 0:
        return
    reserved_labels = observable_labels(observable)
    if combinations is None:
        combinations = action.all_vertex_combinations(n)
    yield from _indexed_vertex_sequences(observable, n, target, reserved_labels, enumerate(combinations), kernel_incidence)


def _indexed_vertex_sequences(observable, n, target, reserved_labels, indexed_combinations, kernel_incidence=None):
    for index, (vertex_seq, multinomial) in indexed_combinations:
        if target != "moment" and not connected_sequence_possible(
            len(observable), vertex_seq
        ):
            continue
        # Internal names skip the observable's labels: the Wick engines key
        # operators by label, so a vertex point named like an external one
        # would be merged with it.
        idx_ctx = IndexContext(reserved_labels)
        instances = [
            VertexInstance.instantiate(v, idx_ctx, copy_id=k)
            for k, v in enumerate(vertex_seq)
        ]
        points = frozenset(var for vi in instances for var in vi.spatial_variables)
        if target in SELF_ENERGY_TARGETS:
            if kernel_incidence is None:
                raise ValueError(f"{target} requires the two-point incidence classifier")
            incidence = kernel_incidence(observable, instances, target)
        else:
            incidence = ConnectedIncidence.from_instances(observable, instances) if target == "connected" else None
        yield _VertexSequence(
            instances=instances,
            operators=all_operators(observable, instances),
            incidence=incidence,
            prefactor=Rational((-1) ** n * multinomial, factorial(n)),
            points=points,
            integration_vars=tuple(sorted(points)),
            summation_indices=tuple(
                (op.component_index, op.field.n_components)
                for vi in instances
                for op in vi.field_operators
                if op.component_index is not None
            ),
            has_leg_structure=any(
                v.equal_time or v.already_R_contracted or v.leg_groups for v in vertex_seq
            ),
            index=index,
            grouped_time_aliases={a: b for vi in instances if vi.vertex.leg_groups
                                  for a, b in vi.equal_time_aliases},
        )


def _r_class_census(operators) -> tuple[int, int]:
    """The R classes :func:`sft_wick.wick.r_classes` yields for
    ``operators``, and how many of them are distinct multisets of edges.

    The function is looked up on the module, as the engines do, so the
    count sees what the engines enumerate.
    """
    phi_labels = [op.spatial_arg for op in operators if op.is_physical]
    psi_labels = [op.spatial_arg for op in operators if op.is_response]
    # Sort by ranks so mixed label types need only be hashable.
    label_rank = {label: i for i, label in enumerate(phi_labels + psi_labels)}

    def edge_rank(edge: _wick.REdge) -> tuple[int, int]:
        phi_label, psi_label = edge
        return label_rank[phi_label], label_rank[psi_label]

    yielded = 0
    distinct = set()
    for edges in _wick.r_classes(phi_labels, psi_labels):
        yielded += 1
        distinct.add(tuple(sorted(edges, key=edge_rank)))
    return yielded, len(distinct)


def _order_zero_contracts(observable, target: str) -> bool:
    """Whether :func:`_order_zero` contracts the observable."""
    if target in SELF_ENERGY_TARGETS:
        return False
    return target == "moment" or connected_sequence_possible(len(observable), ())


_EMPTY_OBSERVABLE_REFUSAL = (
    "certify=True needs at least one observable operator: the engines give "
    "the contraction of no operator the value 0, where the number of "
    "pairings is 1, so the order-0 count cannot agree."
)


def _refuse_empty_observable(observable) -> None:
    if not observable:
        raise ValueError(_EMPTY_OBSERVABLE_REFUSAL)


def _pure_coupling(instances: list[VertexInstance]) -> Expr:
    """The product of the coupling symbols, without the prefactor."""
    symbols = tuple(vi.coupling_symbol for vi in instances)
    return Product(symbols) if len(symbols) > 1 else symbols[0]


def _diagram_terms(
    seq: _VertexSequence,
    props: tuple[Propagator, ...],
    coupling: Expr,
    n_external_response: int,
    response_phase: bool = True,
    *,
    aligned_instances: bool = False,
    term_type=DiagramTerm,
    pin_absorbed=_pin_absorbed_leg_indices,
) -> list[DiagramTerm]:
    """The terms of one diagram of ``seq``, one per leg structure of
    ``coupling`` (:func:`_split_by_instance_structure`)."""
    n_response = count_r(props)
    if seq.has_leg_structure and aligned_instances:
        symbols = (vi.coupling_symbol for vi in seq.instances)
        structures = ((coupling, *_instance_structure(props, symbols, seq.instances)),)
    elif seq.has_leg_structure:
        structures = _split_by_instance_structure(props, coupling, seq.instances)
    else:
        structures = ((coupling, (), (), (), ()),)
    return [
        pin_absorbed(
            term_type(
                propagators=props,
                coupling_sum=sub_coupling,
                rational_prefactor=seq.prefactor,
                integration_vars=seq.integration_vars,
                summation_indices=seq.summation_indices,
                n_response=n_response,
                equal_time_aliases=aliases,
                r_absorbed_pairs=absorbed,
                time_lags=shifts,
                group_templates=templates,
                n_external_response=n_external_response,
                response_phase=response_phase,
            )
        )
        for sub_coupling, aliases, absorbed, shifts, templates in structures
    ]


def _expression_sum(terms: Iterable[Expr]) -> Expr:
    items = tuple(term for term in terms if not _is_zero(term))
    if not items:
        return ZERO
    return items[0] if len(items) == 1 else Sum(items)


def _diagram_expression(term: DiagramTerm) -> Expr:
    expr = Product((term.rational_prefactor, term.coupling_sum, *term._time_deltas(),
                    *term.propagators))
    if term.response_phase:
        expr = apply_response_phase(expr)
    for point in reversed(term.integration_vars):
        expr = IntegralOver(point, expr)
    for index, dimension in reversed(term.summation_indices):
        expr = SumOverIndex(index, dimension, expr)
    return expr


def _wick_contract_target(operators, incidence):
    """Contract ``operators``, keeping the pairings the target keeps.

    The connected path filters complete incidence pairings before evaluating
    their propagator products.
    """
    return wick_contract(
        operators, keep=None if incidence is None else incidence.accepts
    )


def _order_zero(
    observable: list[FieldOperator],
    target: str,
    n_external_response: int,
    response_phase: bool = True,
    *, term_type=DiagramTerm,
) -> tuple[Expr, list[Pairing], list[DiagramTerm]]:
    """``<O>_{S_0}``: its expression, its pairings and their diagrams."""
    if not _order_zero_contracts(observable, target):
        return ZERO, [], []
    incidence = (
        ConnectedIncidence.from_instances(observable, [])
        if target == "connected"
        else None
    )
    expr, pairings = _wick_contract_target(observable, incidence)
    terms = [
        _order_zero_term(
            [contract_pair(observable[i], observable[j]) for i, j in p],
            n_external_response,
            response_phase, term_type=term_type,
        )
        for p in pairings
    ]
    return expr, pairings, terms


def _order_zero_term(
    props: list[Propagator],
    n_external_response: int,
    response_phase: bool = True,
    *, term_type=DiagramTerm,
) -> DiagramTerm:
    """The diagram of one pairing of the observable, at order 0."""
    return term_type(
        propagators=tuple(props),
        coupling_sum=Rational(1),
        rational_prefactor=Rational(1),
        integration_vars=(),
        summation_indices=(),
        n_response=count_r(props),
        n_external_response=n_external_response,
        response_phase=response_phase,
    )

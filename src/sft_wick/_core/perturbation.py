"""Order-by-order symbolic Wick expansion."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

from .diagrams import DiagramInfo, DiagramTerm, PerturbativeResult, _is_zero
from .expressions import (
    ZERO,
    Expr,
    IntegralOver,
    Product,
    Propagator,
    Rational,
    Sum,
    SumOverIndex,
    TimeDelta,
    apply_response_phase,
)
from .routing import (
    _collect_grouped_wick,
    _enumerate_component_routings,
    _extract_diagram_records,
)
from .sequences import (
    _diagram_terms,
    _expression_sum,
    _order_zero,
    _pure_coupling,
    _r_class_census,
    _tally_order_zero,
    _vertex_sequences,
    _wick_contract_target,
)
from .simplify import (
    collect_by_diagram,
    diagonal_propagators,
    simplify,
)
from .wick import (
    Pairing,
    SpatialSignature,
    wick_contract,
)


class RecordTypes(NamedTuple):
    """Constructors for the result, its diagram records and its terms."""

    result: type = PerturbativeResult
    info: type = DiagramInfo
    term: type = DiagramTerm
    diagram_terms: Callable = _diagram_terms


def expand_orders(
    observable, action, order, *, response_phase=True, collect_topology=True,
    diag_R=False, diag_C=False, iso_R=False, iso_C=False, target="moment",
    records=RecordTypes(), run=None, class_tap=None,
    route_components=_enumerate_component_routings, collect_diagrams=collect_by_diagram,
    vertex_sequences=_vertex_sequences,
):
    """Expand a validated observable by Wick enumeration and group its terms."""
    # E_psi: response legs carried by the observable itself.  Fixes the
    # phase needed to rotate a diagram value onto the real axis.
    n_external = sum(1 for op in observable if op.field.is_response)
    diag_R = diag_R or iso_R
    diag_C = diag_C or iso_C

    order_terms: dict[int, Expr] = {}
    diagrams_by_order: dict[int, list[DiagramInfo]] = {}
    dt_by_order: dict[int, list[DiagramTerm]] = {}

    for n in range(order + 1):
        order_exprs: list[Expr] = []
        order_diagrams: list[DiagramInfo] = []
        order_dterms: list[DiagramTerm] = []
        tally = None if run is None else run.begin_order(n)
        # (index, term start, term end, info start, info end, prefactor, instances)
        spans: list[tuple] = []

        if n == 0:
            # Zeroth order: just <O>_{S_0}
            wick_result, pairings, order_dterms = _order_zero(
                observable, target, n_external, response_phase, term_type=records.term
            )
            order_exprs.append(wick_result)
            order_diagrams.extend(
                records.info(observable, [], p, Rational(1), 0) for p in pairings
            )
            if tally is not None:
                _tally_order_zero(tally, observable, target)
                spans.append((0, 0, len(order_dterms), 0, len(order_diagrams),
                              Rational(1), ()))

        for seq in vertex_sequences(
            observable, action, n, target,
            combinations=None if tally is None else tally.combinations,
        ):
            classes = None
            if tally is not None:
                tally.add_r_classes(seq.index, *_r_class_census(seq.operators))
                span_start = (len(order_dterms), len(order_diagrams))
                if collect_topology:
                    classes = class_tap(tally, seq, observable)
            if collect_topology:
                # --- Hybrid: spatial topology + component routing ---
                spatial_results = seq.spatial_topologies()
                if not spatial_results:
                    continue

                groups: dict[
                    SpatialSignature,
                    list[tuple[list[Propagator], Pairing]],
                ] = {}
                pairings: list[Pairing] = []
                for sig, (ref_props, rep_pairing) in spatial_results.items():
                    routings = route_components(
                        ref_props,
                        rep_pairing,
                        seq.operators,
                        seq.points,
                    )
                    if seq.incidence is not None:
                        routings = seq.incidence.select_routings(routings)
                    if not routings:
                        continue
                    if classes is not None:
                        classes.add(ref_props)
                    groups[sig] = routings
                    pairings.extend(p for _, p in routings)

                internal_indices = {name for name, _ in seq.summation_indices}
                dimensions = dict(seq.summation_indices)

                # The legs of an equal_time vertex share one time; two
                # contractions that group them differently are
                # different diagrams (see _canonical_diagram_form).
                same_time_groups = tuple(
                    tuple(vi.spatial_variables)
                    for vi in seq.instances
                    if vi.vertex.equal_time
                )
                inner = _collect_grouped_wick(
                    groups,
                    _pure_coupling(seq.instances),
                    internal_indices,
                    seq.points,
                    same_time_groups=same_time_groups,
                    dimensions=dimensions,
                )
                if _is_zero(inner):
                    continue
                term = Product((seq.prefactor, inner))

                # Extract DiagramTerm records from inner.  A record whose
                # coupling sum routes the legs of equal_time /
                # already_R_contracted copies differently from term to
                # term becomes one DiagramTerm per leg structure, each
                # with its own measure (_split_by_instance_structure).
                sequence_terms = [
                    dt for props, coupling in _extract_diagram_records(inner)
                    for dt in records.diagram_terms(seq, props, coupling, n_external, response_phase)
                ]
                order_dterms.extend(sequence_terms)
                if any(vi.vertex.leg_groups for vi in seq.instances):
                    # Each relocated coupling monomial carries its own clock measure.
                    term = _expression_sum(
                        Product((dt.rational_prefactor, dt.coupling_sum, *dt._time_deltas(),
                                 *dt.propagators)) for dt in sequence_terms
                    )
            else:
                # --- Operator-level Wick contraction ---
                if seq.grouped_time_aliases:
                    wick_result, pairings = wick_contract(seq.operators, keep=seq.keeps_pairing)
                else:
                    wick_result, pairings = _wick_contract_target(seq.operators, seq.incidence)
                if _is_zero(wick_result):
                    continue
                coupling_syms = [vi.coupling_symbol for vi in seq.instances]
                deltas = []
                for vi in seq.instances:
                    if vi.vertex.leg_groups:
                        deltas.extend(TimeDelta(a, b) for a, b in vi.equal_time_aliases)
                        deltas.extend(TimeDelta(*shift) for shift in vi.time_lags)
                term = Product((seq.prefactor, *coupling_syms, *deltas, wick_result))

            # Wrap with integrals over internal spatial variables
            for vi in seq.instances:
                for var in vi.spatial_variables:
                    term = IntegralOver(var, term)

            # Wrap with summations over internal component indices
            for comp_idx, dimension in seq.summation_indices:
                term = SumOverIndex(comp_idx, dimension, term)

            order_exprs.append(term)

            order_diagrams.extend(
                records.info(observable, seq.instances, p, seq.prefactor, n)
                for p in pairings
            )
            if tally is not None:
                spans.append((seq.index, span_start[0], len(order_dterms),
                              span_start[1], len(order_diagrams), seq.prefactor,
                              seq.instances))

        if order_exprs:
            raw = order_exprs[0] if len(order_exprs) == 1 else Sum(tuple(order_exprs))
            simplified = simplify(raw)
            if not collect_topology:
                # Operator-level path: group by diagram after simplification
                simplified = collect_diagrams(simplified)
            # (Hybrid path: _collect_grouped_wick already produced coupling sums)
            if diag_R or diag_C:
                simplified = diagonal_propagators(
                    simplified,
                    diag_R=diag_R,
                    diag_C=diag_C,
                    iso_R=iso_R,
                    iso_C=iso_C,
                )
            order_terms[n] = (
                apply_response_phase(simplified) if response_phase else simplified
            )
        else:
            order_terms[n] = ZERO

        if diag_R or diag_C:
            order_dterms = [
                dt.apply_diagonal(
                    diag_R=diag_R, diag_C=diag_C, iso_R=iso_R, iso_C=iso_C
                )
                for dt in order_dterms
            ]

        if tally is not None:
            # apply_diagonal keeps the order and the number of the terms.
            for index, a, b, c, d, prefactor, _instances in spans:
                tally.add_terms(index, map(order_dterms.__getitem__, range(a, b)),
                                prefactor)
                tally.add_diagram_infos(index, d - c)
            run.end_order(tally, order_dterms, (
                (i, a, b, instances) for i, a, b, _, _, _, instances in spans
            ))

        diagrams_by_order[n] = order_diagrams
        # No entry for an order whose diagrams were not built: an empty list
        # would read as an order that vanishes.
        if collect_topology or n == 0 or _is_zero(order_terms[n]):
            dt_by_order[n] = order_dterms

    certificate = None
    if run is not None:
        certificate, error = run.outcome()
        if error is not None:
            # The traceback keeps this frame: drop the output first.
            order_terms = diagrams_by_order = dt_by_order = None
            order_exprs = order_diagrams = order_dterms = spans = tally = None
            pairings = spatial_results = groups = routings = classes = None
            sig = ref_props = rep_pairing = sequence_terms = None
            wick_result = raw = simplified = term = inner = None
            raise error

    # Total: the order terms already carry the response phase.
    all_terms = [
        order_terms[n] for n in range(order + 1) if not _is_zero(order_terms[n])
    ]
    if not all_terms:
        total = ZERO
    elif len(all_terms) == 1:
        total = all_terms[0]
    else:
        total = simplify(Sum(tuple(all_terms)))

    return records.result(
        order_terms,
        total,
        diagrams_by_order,
        dt_by_order,
        target=target,
        certificate=certificate,
    )

"""Weighted native diagram generation and full expansion collection."""

from dataclasses import replace

from ..expressions import Product, Rational


def _weighted_sequence_terms(seq, observable, method, n_external, response_phase,
                             tally=None, *, matches=None):
    """Yield each typed orbit's weighted native term and representative pairing."""
    from .._canonical import SequenceLayout, _type_identity, make_keyer
    from .._multiplicity import weighted_topologies
    from ..perturbation import _diagram_terms, _r_class_census, _symmetrized_symbol

    layout = SequenceLayout.from_sequence(seq, observable)
    keyer = make_keyer(layout, method)
    vertex_types = tuple(
        (tuple(instance.spatial_variables), (
            *_type_identity(instance.vertex)[:5], instance.vertex.leg_symmetry,
        ))
        for instance in seq.instances
    )
    coupling = None
    if tally is not None:
        tally.add_r_classes(seq.index, *_r_class_census(seq.operators))
    for props, pairing, routes, copies in weighted_topologies(
        seq.operators, layout, keyer, seq.incidence,
    ):
        if seq.grouped_time_aliases and not seq.allows_r_edges(
            (p.spatial_left, p.spatial_right) for p in props if p.kind == "R"
        ):
            continue
        if matches is not None and not next(matches):
            continue
        if coupling is None:
            coupling = Product(tuple(_symmetrized_symbol(vi) for vi in seq.instances))
        coefficient = Rational(seq.prefactor.numerator * routes * copies, seq.prefactor.denominator)
        term, = _diagram_terms(seq, tuple(props), coupling, n_external,
                               response_phase, aligned_instances=True)
        weighted = replace(term, rational_prefactor=coefficient, vertex_types=vertex_types)
        if tally is not None:
            tally.add_topology(seq.index, layout, keyer.key(props), props, count=copies)
        yield weighted, pairing


def collect_weighted_terms(
    observable, action, order, target, method, certify, flags,
    response_phase=True, *, keep_diagrams=False,
):
    """Construct one weighted term per typed orbit without component routing."""
    from ..perturbation import (
        DiagramInfo, _order_zero, _refuse_empty_observable, _tally_order_zero, _vertex_sequences,
    )

    run = None
    if certify:
        _refuse_empty_observable(observable)
        from .._certificate import CertificateRun

        run = CertificateRun("multiplicity", observable, action, target,
                             canonical=method.label, value_flags=flags)
    diag_R, diag_C, iso_R, iso_C = flags
    n_external = sum(op.field.is_response for op in observable)
    result = {}
    diagrams = {}
    for n in range(order + 1):
        tally = None if run is None else run.begin_order(n)
        terms = []
        infos = []
        spans = []
        if n == 0:
            _, pairings, terms = _order_zero(observable, target, n_external, response_phase)
            if keep_diagrams:
                infos.extend(DiagramInfo(observable, [], p, Rational(1), 0) for p in pairings)
            if tally is not None:
                _tally_order_zero(tally, observable, target)
                spans.append((0, 0, len(terms), Rational(1), ()))
        for seq in _vertex_sequences(
            observable, action, n, target,
            combinations=None if tally is None else tally.combinations,
        ):
            start = len(terms)
            for term, pairing in _weighted_sequence_terms(
                seq, observable, method, n_external, response_phase, tally,
            ):
                terms.append(term)
                if keep_diagrams:
                    infos.append(DiagramInfo(observable, seq.instances, pairing,
                                             term.rational_prefactor, n))
            if tally is not None:
                spans.append((seq.index, start, len(terms), seq.prefactor, seq.instances))
        if any(flags):
            terms = [dt.apply_diagonal(diag_R=diag_R, diag_C=diag_C, iso_R=iso_R, iso_C=iso_C)
                     for dt in terms]
        if tally is not None:
            for index, a, b, prefactor, _ in spans:
                tally.add_terms(index, map(terms.__getitem__, range(a, b)), prefactor)
            run.end_order(tally, terms, ((i, a, b, vi) for i, a, b, _, vi in spans))
        result[n] = terms
        if keep_diagrams:
            diagrams[n] = infos
    if run is None:
        return result, diagrams, None
    certificate, error = run.outcome()
    if error is not None:
        result = diagrams = terms = infos = None
        raise error
    return result, diagrams, certificate

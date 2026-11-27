"""Weighted native diagram generation and full expansion collection."""

from dataclasses import replace
from math import comb
from sys import maxsize

import numpy as np

from .._core.action import Action, _weighted_combination
from ..expressions import Product, Rational


_NUMPY_INTEGERS = tuple(np.dtype(code).type for code in np.typecodes["AllInteger"])


class _ConnectedPrefixes:
    """Track connected components of occurrence owners along one Wick path."""

    def __init__(self, incidence, operators, labels):
        by_label = {op.spatial_arg: owner for op, owner in zip(operators, incidence.owners)}
        # The caller verified that all slots at each label have the same owner.
        # Several distinct labels of a nonlocal vertex also have the same owner.
        self.owners = [by_label[label] for label in labels]
        self.parents = [-1] * incidence.n_nodes  # roots store negative component sizes
        self.open_slots = [0] * incidence.n_nodes
        for owner in incidence.owners:
            self.open_slots[owner] += 1
        # A connected graph on V vertices can spend at most E - (V - 1)
        # edges within already connected components, including loops.
        self.cycles_left = len(operators) // 2 - (incidence.n_nodes - 1)

    def root(self, point):
        owner = self.owners[point]
        while self.parents[owner] >= 0:
            owner = self.parents[owner]
        return owner

    def filter(self, choices, edges):
        """Wrap R or C choices. Undo each edge before visiting its sibling."""
        parents, slots = self.parents, self.open_slots

        def viable(depth):
            for _ in choices(depth):
                a, b = edges[-1]
                left, right = self.root(a), self.root(b)
                joined = left != right
                if joined:
                    if parents[left] > parents[right]:
                        left, right = right, left
                    old_size = parents[right]
                    parents[left] += old_size
                    parents[right] = left
                    slots[left] += slots[right]
                else:
                    if self.cycles_left <= 0:
                        continue
                    self.cycles_left -= 1
                slots[left] -= 2
                # A proper component with no open slot can never be joined.
                if slots[left] or -parents[left] == len(parents):
                    yield
                slots[left] += 2
                if joined:
                    parents[right] = old_size
                    parents[left] -= old_size
                    slots[left] -= slots[right]
                else:
                    self.cycles_left += 1
        return viable


def _pairable_combinations(action, n, balance):
    """Positive-order multinomial choices with their original ordinals.

    Each R consumes one slot of each kind. The remaining physical slots
    must be nonnegative and even to form C pairs. In a suffix of vertex
    types, any type may be repeated, so its largest slot surplus gives the
    maximum attainable balance. To change its parity optimally, replace
    one copy by the best type of the opposite parity.
    """
    deltas = [v.n_physical - v.n_response for v in action.vertices]
    if not deltas:
        return
    maxima = [None, None]
    bounds = []
    for delta in reversed(deltas):
        parity = delta % 2
        if maxima[parity] is None or delta > maxima[parity]:
            maxima[parity] = delta
        other = maxima[1 - parity]
        maximum = maxima[parity]
        bounds.append((maximum, None) if other is None else
                      (max(maximum, other), abs(maximum - other)))
    bounds.reverse()

    def possible(balance, left, first):
        maximum, parity_cost = bounds[first]
        best = balance + left * maximum
        if best % 2 and left and parity_cost is not None:
            best -= parity_cost
        return best >= 0 and best % 2 == 0

    if not possible(balance, n, 0):
        return
    if bounds[0][1] is None and balance + n * min(deltas) >= 0:
        # Every completion has the right parity and enough supply.
        yield from enumerate(Action._standard_combinations(action, n))
        return

    # Walk the nondecreasing type indices in combinations-with-replacement
    # order. A rejected prefix skips a whole multiset simplex in that order.
    k = len(deltas)
    indices = [0] * n
    balances = [balance] * n
    depth = choice = ordinal = 0
    while depth >= 0:
        if choice == k:
            depth -= 1
            if depth >= 0:
                choice = indices[depth] + 1
            continue
        indices[depth] = choice
        surplus = balances[depth] + deltas[choice]
        left = n - depth - 1
        if not possible(surplus, left, choice):
            ordinal += comb(k - choice + left - 1, left)
        elif left:
            depth += 1
            balances[depth] = surplus
            continue
        else:
            yield ordinal, _weighted_combination(action.vertices, indices)
            ordinal += 1
        choice += 1


def _plain_slot_model(observable, vertices):
    """Recognize plain declarations without validating or coercing unused user data."""
    from .._core.fields import Field, FieldOperator, FieldType
    from .._core.vertices import Vertex

    def plain_field(field):
        if type(field) is not Field or type(field.name) is not str or type(field.field_type) is not FieldType:
            return False
        size = field.n_components
        if type(size) is int:
            return 0 <= size <= maxsize
        return any(type(size) is kind for kind in _NUMPY_INTEGERS) and 0 <= int(size) <= maxsize

    return (all(type(op) is FieldOperator and type(op.spatial_arg) is str
                and (op.component_index is None or type(op.component_index) is str)
                and type(op.uid) is int and plain_field(op.field) for op in observable)
            and type(vertices) is list
            and all(type(v) is Vertex and type(v.coupling) is str and type(v.local) is bool
                    and type(v.leg_symmetry) is str and type(v.group_mode) is str
                    and all(plain_field(f) for f in v.fields) for v in vertices))


def _weighted_sequences(observable, action, n, target):
    from .._core.sequences import _indexed_vertex_sequences, observable_labels
    from ..perturbation import _vertex_sequences
    from .._connected import kernel_incidence_for

    # An override (including a delegated method or descriptor) must keep the
    # original order of label validation, method lookup and iteration.
    if (n <= 1 or type(target) is not str or type(action) is not Action
            or Action.__getattribute__ is not object.__getattribute__
            or "all_vertex_combinations" in vars(action)
            or vars(Action).get("all_vertex_combinations") is not Action._standard_combinations
            or not _plain_slot_model(observable, action.vertices)):
        return _vertex_sequences(observable, action, n, target)
    reserved_labels = observable_labels(observable)
    balance = sum(1 if op.is_physical else -1 for op in observable)
    combinations = _pairable_combinations(action, n, balance)
    return _indexed_vertex_sequences(observable, n, target, reserved_labels, combinations,
                                     kernel_incidence_for(target))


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
        seq.operators, layout, keyer, seq.incidence, prefix_filter=_ConnectedPrefixes,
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
        for seq in _vertex_sequences(observable, action, n, target,
                                     combinations=None if tally is None else tally.combinations):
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

"""Single-order diagram iterators for centered multiplicity expansions."""

from __future__ import annotations

from itertools import islice
from typing import Any, Generator, Iterable

from .._canonical import resolve_canonical_method
from ..perturbation import (
    DiagramTerm, _order_zero_contracts, _order_zero_term,
    contract_pair, validate_routing,
)
from ..workflow.expansion import _is_integer
from ..workflow.specs import _flag
from .multiplicity import _weighted_sequence_terms, _weighted_sequences


def iter_diagrams(
    self,
    observable: Iterable,
    *,
    order: int,
    indices: Iterable[int] | None = None,
    response_phase: bool = True,
    collect_topology: bool = True,
    iso_R: bool | None = None,
    diag_R: bool = True,
    diag_C: bool = True,
    iso_C: bool = False,
    cache_path: Any = None,
    progress: Any = None,
    target: str = "moment",
    certify: bool = False,
    routing: str = "multiplicity",
) -> Generator[DiagramTerm, None, None]:
    where = "System.iter_diagrams"
    if not _is_integer(order):
        raise TypeError(f"{where}: order must be an integer.")
    order = int(order)
    if order < 0:
        raise ValueError(f"{where}: order must be nonnegative.")
    selected = _diagram_indices(indices)
    certify = _flag(certify, "certify", where)
    validate_routing(routing)
    if certify or cache_path is not None or routing == "enumerate" or self._has_initial_mean:
        expansion = self.expand(
            observable, order, response_phase=response_phase,
            collect_topology=collect_topology, iso_R=iso_R, diag_R=diag_R,
            diag_C=diag_C, iso_C=iso_C, cache_path=cache_path, progress=progress,
            target=target, certify=certify, routing=routing,
        )
        terms = expansion.dts_by_order[order]
        if selected is None:
            return (term for term in terms)
        return (terms[i] for i in selected if i < len(terms))

    phase = _flag(response_phase, "response_phase", where)
    collect = _flag(collect_topology, "collect_topology", where)
    flags = self._expansion_diagonals(diag_R, diag_C, iso_R, iso_C, where)
    operators, _, flags = self._prepare_expansion(
        observable, order, target, collect, flags
    )
    return _iter_multiplicity_terms(
        operators, self.build_action(), order, target, flags, phase, indices=selected
    )


def iter_batches(
    self, observable: Iterable, *, order: int, batch_size: int = 256, **options: Any
) -> Generator[tuple[DiagramTerm, ...], None, None]:
    if not _is_integer(batch_size):
        raise TypeError("System.iter_batches: batch_size must be an integer.")
    if batch_size < 1:
        raise ValueError("System.iter_batches: batch_size must be positive.")
    terms = self.iter_diagrams(observable, order=order, **options)
    return _diagram_batches(terms, int(batch_size))


def _diagram_indices(indices):
    if indices is None:
        return None
    if isinstance(indices, (str, bytes, bytearray, memoryview)):
        raise TypeError(
            f"Unsupported indices type {type(indices).__name__}. Pass a list of nonnegative integers."
        )
    selected = set()
    for i in indices:
        if not _is_integer(i):
            raise TypeError("diagram indices must be integers.")
        if i < 0:
            raise ValueError("diagram indices must be nonnegative.")
        selected.add(int(i))
    return tuple(sorted(selected))


def _diagram_batches(terms, size):
    batch = []
    try:
        for term in terms:
            batch.append(term)
            if len(batch) == size:
                yield tuple(batch)
                batch.clear()
        if batch:
            yield tuple(batch)
    finally:
        terms.close()


def _iter_free_terms(observable, target, n_external, response_phase, matches=None):
    """Free contractions in the operator order used by contracted_pairings."""
    from ._free_pairings import free_pairings

    if _order_zero_contracts(observable, target):
        for pairing in free_pairings(observable):
            if matches is not None and not next(matches):
                continue
            props = [contract_pair(observable[i], observable[j]) for i, j in pairing]
            yield _order_zero_term(props, n_external, response_phase)


def _ordinal_matches(indices):
    """One decision per surviving topology, through the last requested ordinal."""
    previous = -1
    for index in indices:
        for _ in range(previous + 1, index):
            yield False
        yield True
        previous = index


def _iter_multiplicity_terms(observable, action, order, target, flags, response_phase=True,
                             *, indices=None):
    """Yield one order's reduced terms at the selected ascending, unique ordinals."""
    if indices is not None and not indices:
        return
    matches = None if indices is None else _ordinal_matches(indices)
    n_external = sum(op.is_response for op in observable)
    if order == 0:
        terms = _iter_free_terms(observable, target, n_external, response_phase, matches)
    else:
        method = resolve_canonical_method("auto", stacklevel=3)
        terms = (
            term
            for seq in _weighted_sequences(observable, action, order, target)
            for term, _ in _weighted_sequence_terms(seq, observable, method, n_external,
                                                    response_phase, matches=matches)
        )
    if indices is not None:
        # Stop before asking the topology generator for a row beyond the final hit.
        terms = islice(terms, len(indices))
    if any(flags):
        diag_R, diag_C, iso_R, iso_C = flags
        for term in terms:
            yield term.apply_diagonal(diag_R=diag_R, diag_C=diag_C, iso_R=iso_R, iso_C=iso_C)
    else:
        yield from terms

"""Diagram integrands whose external legs carry time weights."""

from __future__ import annotations

from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass
from functools import partial
from math import ulp
from typing import Any

import numpy as np

from .._adaptive_gl import _AutoGL, _GLCheck, resolve_gl_order
from .._core.kink_geometry import _constant_bounds
from .._core.reality import _real_or_raise
from .._eval_guards import _qmc_couplings_in_chunks
from ..evaluate import (
    DEFAULT_CONTRACTION_MAX_BYTES,
    DiagramIntegrand,
    _build_execution_integrand,
)


#: Counts the Gauss-Legendre leaves of weighted integrands in one list
#: entry while :func:`count_gl_leaves` runs.
_LEAVES: ContextVar = ContextVar("weighted_gl_leaves", default=None)


def count_gl_leaves(evaluate) -> int:
    """The Gauss-Legendre leaves of weighted integrands that ``evaluate()``
    integrates in this thread; a leaf integrated twice counts twice."""
    count = [0]
    token = _LEAVES.set(count)
    try:
        evaluate()
    finally:
        _LEAVES.reset(token)
    return count[0]


def _leg_weight(leg: str, weight: Any, times: np.ndarray) -> Any:
    """The weight of ``leg`` at ``times``: a float, or checked values per time.

    The weight function may write into ``times``, so each call gets a new array.
    """
    if not callable(weight.weight):
        return weight.weight
    where = f"functionals[{leg!r}]: the weight function"
    values = weight.weight(times)
    if isinstance(values, np.ma.MaskedArray):
        raise TypeError(f"{where} must not return a masked array.")
    try:
        values = np.asarray(values)
    except ValueError as error:
        raise ValueError(f"{where} must return one number per time.") from error
    if values.shape != times.shape:
        raise ValueError(f"{where} returned shape {values.shape} for times of shape {times.shape}.")
    if values.dtype.kind not in "iuf":
        raise TypeError(f"{where} must return real numbers, not dtype {values.dtype}.")
    values = values.astype(np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{where} returned a value that is not finite.")
    return values


def _middle_first(times: tuple) -> list:
    """``times`` with the middle one first, then the middles of each half."""
    order, halves = [], [times]
    while halves:
        half = halves.pop(0)
        if half:
            middle = len(half) // 2
            order.append(half[middle])
            halves += [half[:middle], half[middle + 1:]]
    return order


def _product(values: Any, factors: list) -> Any:
    """``values`` times every factor, with no overflow or underflow on the way.

    The exponents are added apart from the mantissas, so only a result
    outside the floating-point range leaves it.  Inside the range each step
    rounds as a plain product does.
    """
    mantissa, exponent = np.frexp(values)
    for factor in factors:
        scale, power = np.frexp(factor)
        mantissa, shift = np.frexp(mantissa * scale)
        exponent = exponent + power + shift
    with np.errstate(over="ignore", under="ignore"):
        return np.ldexp(mantissa, exponent)


def _read_out_part(values, factors, weights, child):
    """One child's ``values`` times the coefficient and the weight of every leg."""
    part = _product(values, [f for name, c in factors for f in (c, weights.get(name, 1.0))])
    if np.all(np.isfinite(values)) and not np.all(np.isfinite(part)):
        raise ValueError(
            f"The read-out of components {child.fixed_indices} with coefficients "
            f"{dict(factors)}, times the time weights, is not finite."
        )
    return part


def _plain_arrays(children) -> None:
    """Turn the memmaps of ``children`` back into plain arrays.

    joblib sends a large array to a worker as a memmap.  The einsum backend
    and the plan of a callable coupling accept plain arrays only.
    """
    for child in children:
        if type(child) is DiagramIntegrand:
            array = vars(child).get("coupling_array")
            if isinstance(array, np.memmap):
                object.__setattr__(child, "coupling_array", np.asarray(array))
        static = getattr(child.dynamic_coupling, "static_values", {})
        static.update({
            name: np.asarray(value) for name, value in static.items()
            if isinstance(value, np.memmap)
        })


def _chunked_couplings(promise, n_samples, chunk, label_t, label_x):
    return _qmc_couplings_in_chunks(promise, label_t, label_x, n_samples, chunk)


def _weigh(values: Any, factors: list) -> Any:
    """``values`` times every factor, those of size 1 or more first.

    The size then only falls after the first small factor, so no later
    factor amplifies an underflow of these products.  A sample that
    underflowed before is not recovered, as with a large coupling on the
    unweighted path.  An overflow gives a value that is not finite, which
    the integrators refuse.
    """
    for small in (False, True):
        for factor in factors:
            values = values * np.where((np.abs(factor) < 1.0) == small, factor, 1.0)
    return values


class _TupleReality:
    """Keeps the phase statistics of one component tuple apart from the others'.

    A large real value of one tuple would otherwise hide the imaginary part
    of another in chunked Gauss-Legendre.
    """

    def __init__(self, reality: Any, index: int) -> None:
        self.reality, self.index = reality, index

    def project(self, values, e_psi, where, key):
        return self.reality.project(values, e_psi, where, (self.index, key))


@dataclass(frozen=True)
class WeightedIntegrand(DiagramIntegrand):
    """The read-out of ``children`` times the weight of every weighted leg.

    Each child holds one component tuple and contracts it with its own
    backend.  Without a read-out there is one child and no ``factors``.  With
    one, each child's samples are multiplied by its coefficients and summed,
    and the phase of each child is checked on its own.  The weights multiply
    the samples and never the Jacobian: the batched integrators drop a sample
    whose Jacobian is not positive, and with it a negative weight.

    Without children the integral is 0: some leg has no time between its
    ends, or some read-out is 0.  The integrators still make their checks,
    and evaluate nothing.
    """

    children: tuple[DiagramIntegrand, ...] = ()
    #: ``(point, coefficient)`` of every leg for each child; () without read-outs.
    factors: tuple[tuple[tuple[str, float], ...], ...] = ()
    #: ``(name, WeightedLeg)`` of every weighted leg, its cuts middle first.
    weights: tuple[tuple[str, Any], ...] = ()
    #: The samples of one Gauss-Legendre leaf before they are weighted.
    unweighted: list | None = None
    #: ``qmc_coupling_chunk_size`` of the current QMC call, read by the children.
    coupling_chunk: int | None = None

    def __setstate__(self, state):
        vars(self).update(state)
        _plain_arrays(self.children)

    def _values_at(self, cache, time_of, jacobians, lookup_C, leg_x, **options):
        # A sample without volume is 0 and can lie outside the window.
        inside = jacobians > 0
        for name, leg in self.weights:
            times = time_of(name)
            inside = inside & (leg.start <= times) & (times <= leg.stop)
        values = np.zeros(len(jacobians))
        if not self.children or not inside.any():
            if self.unweighted is not None:
                self.unweighted.append(values)
            return values
        weighted = np.zeros_like(values)
        if self.factors:
            weighted[inside] = self._read_out(
                cache, time_of, jacobians, lookup_C, leg_x, options, inside
            )
            return weighted
        values = self.children[0]._values_at(
            cache, time_of, jacobians, lookup_C, leg_x, **options
        )
        if self.unweighted is not None:
            self.unweighted.append(values)
        weighted[inside] = _weigh(values[inside], [
            _leg_weight(name, leg.weight, time_of(name)[inside]) for name, leg in self.weights
        ])
        return weighted

    def _read_out(self, cache, time_of, jacobians, lookup_C, leg_x, options, inside):
        """The weighted read-out at the samples ``inside`` every support."""
        weights = {
            name: _leg_weight(name, leg.weight, time_of(name)[inside]) for name, leg in self.weights
        }
        total = 0.0
        for index, (child, factors) in enumerate(zip(self.children, self.factors)):
            own = {**options, "tag": f"{options.get('tag', '')} (components {child.fixed_indices})"}
            if options.get("reality") is not None:
                own["reality"] = _TupleReality(options["reality"], index)
            if options.get("couplings") is not None:
                # The core's chunks contract the first child's couplings only.
                own["couplings"] = None if self.coupling_chunk is None else partial(
                    _chunked_couplings, child.dynamic_coupling, len(jacobians),
                    self.coupling_chunk,
                )
            values = child._values_at(cache, time_of, jacobians, lookup_C, leg_x, **own)
            total = total + _read_out_part(values[inside], factors, weights, child)
        return total

    def integrate_moment_qmc_vectorized(self, *args, qmc_coupling_chunk_size=None, **options):
        leaf = self
        if self.factors:
            leaf = copy(self)
            object.__setattr__(leaf, "coupling_chunk", qmc_coupling_chunk_size)
        return super(WeightedIntegrand, leaf).integrate_moment_qmc_vectorized(
            *args, qmc_coupling_chunk_size=qmc_coupling_chunk_size, **options
        )

    def _inside(self, times) -> bool:
        # SciPy before 1.17 evaluates ``quad`` on an empty interval, which can
        # lie outside the window.
        return all(leg.start <= times[name] <= leg.stop for name, leg in self.weights)

    def dynamic_coupling_array(self, times, leg_positions):
        if not self.children or not self._inside(times):
            return np.zeros(())  # evaluate returns 0 before it reads this
        return tuple(child.dynamic_coupling_array(times, leg_positions) for child in self.children)

    def evaluate(self, times, directions, cache, coupling_array=None):
        """The weighted read-out at ``times``, with the phase the scalar paths remove."""
        if not self.children or not self._inside(times):
            return 0.0
        arrays = (None,) * len(self.children) if coupling_array is None else coupling_array
        weights = {
            name: np.ravel(_leg_weight(name, leg.weight, np.array([times[name]], dtype=float)))[0]
            for name, leg in self.weights
        }
        if not self.factors:
            return _weigh(self.children[0].evaluate(
                times, directions, cache, coupling_array=arrays[0]
            ), list(weights.values()))
        total = 0.0
        for child, factors, array in zip(self.children, self.factors, arrays, strict=True):
            value = _real_or_raise(
                child.evaluate(times, directions, cache, coupling_array=array), self._e_psi,
                where=f" (components {child.fixed_indices})",
            )
            total = total + _read_out_part(value, factors, weights, child)
        return complex(total) * 1j ** -self._e_psi

    def _c_kink_at(self, *args, **kwargs):
        # Without a child there is no C to probe.
        return bool(self.children) and super()._c_kink_at(*args, **kwargs)

    def integrate_moment_gauss_legendre(
        self, lambda_f, cache, t_min=None, direction=0, n_gauss=8, *args, gl_tol=None, **options,
    ):
        """Without a child, the automatic rule makes the checks of a fixed rule.

        Its node budget would refuse a call that evaluates nothing.
        """
        order = resolve_gl_order(n_gauss, "gauss_legendre", gl_tol)
        if not self.children and isinstance(order, _AutoGL):
            super().integrate_moment_gauss_legendre(
                lambda_f, cache, t_min, direction, 4, *args, **options
            )
            return 0.0, _GLCheck(0.0, 0, 0) if order.report_orders else 0.0
        return super().integrate_moment_gauss_legendre(
            lambda_f, cache, t_min, direction, n_gauss, *args, gl_tol=gl_tol, **options
        )

    def _coefficient_source(self):
        """The integrand whose coefficient the automatic rule tests for 0.

        ``ext._zero_coefficient.coefficient_vanishes`` asks for it when every
        node sampled 0, after the child has sampled and possibly built its
        coefficient.  Only a weighted leg without read-outs has one, its only
        child; the automatic rule refuses read-outs.
        """
        return None if self.factors or not self.children else self.children[0]

    def _kink_regions(
        self, c_kink, time_orderings, fixed_times, t_min, t_ceiling, lambda_f, swept,
        extra_orderings, extra_bounds, coupling_pairs,
    ):
        """Also cut each leg at its ``cuts``, and drop the pieces without a value.

        A cut acts as a point fixed at that time which has a kink against
        the leg.  The existing rules then split the domain there and carry
        the cut to the other variables, with or without delays.  They cut
        at the first cut and recurse into both pieces, so
        :func:`weighted_integrands` puts the middle cut first.

        Cuts that differ by rounding only, such as 0.3 and 0.1 + 0.2, would
        leave a piece that the automatic rule and delays refuse to resolve.
        Such a piece is dropped if a cut variable keeps at most 8 rounding
        steps of its own ends, and at most 1e-12 of that variable's range in
        the whole domain within the supports.
        """
        if not self.children:
            return ()
        marks = {(name, t): t for name, leg in self.weights for t in leg.cuts}
        regions = super()._kink_regions(
            c_kink, time_orderings, {**fixed_times, **marks}, t_min, t_ceiling, lambda_f,
            swept, extra_orderings, extra_bounds,
            (*coupling_pairs, *((mark[0], mark) for mark in marks)),
        )
        if regions is None or not marks:
            return regions

        def ranges_of(orderings, cuts, panel):
            if panel:
                panel = panel["_shifted_panel"]
                ranges = dict(zip(panel.names, panel.clock_ranges))
                return ranges, ranges
            upper, lower = _constant_bounds(
                self.spatial, [*self.spatial.time_orderings, *orderings], fixed_times,
                t_min, t_ceiling, cuts, swept=swept, swept_ceiling=lambda_f,
            )
            return {name: (lower[name], upper[name]) for name in upper}, {c[0] for c in cuts}

        pieces = [(region, *ranges_of(*region)) for region in regions]
        pieces = [
            (region, ranges, cut) for region, ranges, cut in pieces
            if all(ranges[name][0] < leg.stop and leg.start < ranges[name][1]
                   for name, leg in self.weights)
        ]
        if pieces and pieces[0][0][2]:
            # Delays make every panel at once: together they are the domain.
            span = {name: (min(r[name][0] for _, r, _ in pieces),
                           max(r[name][1] for _, r, _ in pieces)) for name in pieces[0][1]}
        else:
            span, _ = ranges_of((), [
                (name, side, end) for name, leg in self.weights
                for side, end in (("ge", leg.start), ("le", leg.stop))
            ], None)

        def wide(low, high, name):
            floor, ceiling = span[name]
            return high - low > min(8 * ulp(max(abs(low), abs(high))), 1e-12 * (ceiling - floor))

        return [
            region for region, ranges, cut in pieces
            if all(wide(*ranges[name], name) for name in cut)
        ]

    def _integrate_gl_leaf(
        self, bounds, columns, fixed_times, lambda_f, cache, positions, direction, u_1d, w_1d,
        gl_chunk_size, _reserve_gl_nodes=None, _observe_gl_terms=None,
    ):
        """Add the weights to the rounding budget of the automatic rule.

        Every leaf comes here exactly once.  ``integrate_moment_gauss_legendre``
        does not: it calls itself for the pieces of a split domain, and the
        automatic rule calls it past this class.
        """
        count = _LEAVES.get()
        if count is not None:
            count[0] += 1
        leaf, observe = self, _observe_gl_terms
        if observe is not None:
            leaf, samples = copy(self), []
            object.__setattr__(leaf, "unweighted", samples)

            def observe(weighted, dimensions, values):
                # A dimension counts two operations, and a weight is one.  A
                # product may underflow where the unweighted sample is not 0.
                extra = (len(self.weights) + 1) // 2
                _observe_gl_terms(weighted, dimensions + extra, samples.pop())

        return super(WeightedIntegrand, leaf)._integrate_gl_leaf(
            bounds, columns, fixed_times, lambda_f, cache, positions, direction, u_1d, w_1d,
            gl_chunk_size, _reserve_gl_nodes, observe,
        )


def _child(term, coupling_values, indices, backend, max_bytes) -> DiagramIntegrand:
    """The integrand of one component tuple.

    ``integrate_moment`` sets the contraction backend of the package's own
    integrands only, so it is set on the child here.
    """
    child = _build_execution_integrand(term, coupling_values, indices, backend, max_bytes)
    if type(child) is DiagramIntegrand:
        object.__setattr__(child, "_contraction_backend", backend)
        object.__setattr__(child, "_contraction_max_bytes", max_bytes)
    return child


@dataclass(frozen=True)
class PreparedChildren:
    """The children of a sweep's static diagrams, built once for its grid.

    Only ``Expansion.sweep`` makes it, with ``reuse_integrands``.  Each grid
    point wraps the children for its own end time.  A diagram with a callable
    coupling has None and is built again at every point, as without weights.
    """

    tasks: tuple
    coupling_values: dict
    cross_counts: tuple
    #: The component tuples, as :func:`weighted_integrands` takes them.
    tuples: tuple
    #: Per diagram: one child per tuple, or None.
    children: tuple
    backend: str
    max_bytes: int
    #: ``Expansion.evaluate`` reads it, and wraps the children instead.
    integrands = None

    @classmethod
    def build(cls, tasks, coupling_values, cross_counts, static, tuples, backend, max_bytes):
        children = tuple(
            tuple(_child(term, coupling_values, indices, backend, max_bytes)
                  for indices, _ in tuples) if built else None
            for (*_, term), built in zip(tasks, static, strict=True)
        )
        return cls(tuple(tasks), coupling_values, tuple(cross_counts), tuple(tuples),
                   children, backend, max_bytes)

    def __setstate__(self, state):
        vars(self).update(state)
        for children in self.children:
            _plain_arrays(children or ())


def weighted_integrands(
    terms, coupling_values, fixed_indices, weights, contraction_backend="ordered",
    contraction_max_bytes=DEFAULT_CONTRACTION_MAX_BYTES, readouts=None, prepared=None,
) -> tuple[WeightedIntegrand, ...]:
    """One weighted integrand per diagram, in the order of ``terms``.

    ``readouts`` are the component tuples of :func:`leg_readouts`, or None for
    the single tuple of ``fixed_indices``.  ``prepared`` holds the children of
    some diagrams, built for the same tuples and backend.
    """
    legs = tuple(
        (name, leg._replace(cuts=tuple(_middle_first(leg.cuts)))) for name, leg in weights.items()
    )
    if readouts == () or any(leg.is_zero for leg in weights.values()):
        return tuple(
            WeightedIntegrand(
                term, term.analyze_spatial(), np.zeros(()), fixed_indices, weights=legs,
            )
            for term in terms
        )
    tuples = ((fixed_indices, ()),) if readouts is None else readouts
    if prepared is not None and (prepared.tuples, prepared.backend, prepared.max_bytes) != (
            tuple(tuples), contraction_backend, contraction_max_bytes):
        raise ValueError("The prepared integrands belong to other components or another backend.")
    out = []
    for index, term in enumerate(terms):
        children = (None if prepared is None else prepared.children[index]) or tuple(
            _child(term, coupling_values, indices, contraction_backend, contraction_max_bytes)
            for indices, _ in tuples
        )
        first = children[0]
        out.append(WeightedIntegrand(
            diagram_term=first.diagram_term,
            spatial=first.spatial,
            # The automatic rule tests the child's (_coefficient_source).
            coupling_array=None,
            fixed_indices=fixed_indices,
            dynamic_coupling=first.dynamic_coupling,
            children=children,
            factors=() if readouts is None else tuple(factors for _, factors in tuples),
            weights=legs,
        ))
    return tuple(out)

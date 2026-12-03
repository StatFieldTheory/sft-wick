"""Exact finite-order moment polynomials at fixed propagator and vertex shapes."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import combinations_with_replacement
from math import prod
from numbers import Integral, Real

import numpy as np

from ._core.expressions import IntegralOver, Product, Sum, SumOverIndex, Symbol
from ._derivative_coordinates import check_covariance, fresh_symbol, has_diagonal_response, zero_initial_law


def _real(value, what):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
    ):
        raise ValueError(f"{what} must be a finite real number")
    return float(value)


def _powers(expr):
    """Vertex multiplicities in a product, common to all summands of one diagram."""
    if isinstance(expr, Symbol):
        return Counter({expr.name: 1})
    if isinstance(expr, Product):
        result = Counter()
        for factor in expr.factors:
            result.update(_powers(factor))
        return result
    if isinstance(expr, (IntegralOver, SumOverIndex)):
        return _powers(expr.body)
    if isinstance(expr, Sum) and expr.terms:
        terms = iter(expr.terms)
        common = _powers(next(terms))
        if any(_powers(term) != common for term in terms):
            raise ValueError(
                "diagram contains different vertex multiplicities in one sum"
            )
        return common
    return Counter()


def _freeze(value):
    if isinstance(value, Mapping):
        return tuple((key, _freeze(v)) for key, v in value.items())
    if isinstance(value, np.ndarray):
        return _freeze(value.tolist())
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def _coordinates(system, parameters, *, split_components=True):
    """Resolve absolute tensor coordinates into unit vertices plus fixed remainder."""
    wanted = dict(parameters)
    vertices = {v.name: v for v in (*system.vertices, *system.nonlocal_vertices)}
    residuals = {}
    components = defaultdict(list)
    amplitudes = {}
    refs = []
    taken = set(system.build_coupling_values())
    aliases = system._mean_vertex_aliases()
    for i, (name, target) in enumerate(wanted.items()):
        if isinstance(target, str):
            if target not in taken or target in (aliases or {}):
                raise ValueError(f"unknown vertex {target!r}")
            if target in amplitudes or target in residuals:
                raise ValueError(f"overlapping parameters for vertex {target!r}")
            amplitudes[target] = i
            refs.append(1.0)
            continue
        if (
            not isinstance(target, tuple)
            or len(target) < 2
            or target[0] not in vertices
        ):
            raise ValueError(
                f"{name!r} must name a vertex or a (vertex, *indices) coordinate"
            )
        vertex, idx = target[0], target[1:]
        v = vertices[vertex]
        if callable(v.coupling):
            raise ValueError("absolute component coordinates require a static tensor")
        array = np.asarray(v.coupling)
        if vertex in amplitudes or any(p == idx for p, _, _ in components[vertex]):
            raise ValueError(f"overlapping parameters for tensor {vertex!r}")
        if len(idx) != array.ndim or any(
            isinstance(k, (bool, np.bool_))
            or not isinstance(k, Integral)
            or not 0 <= k < d
            for k, d in zip(idx, array.shape)
        ):
            raise ValueError(
                f"invalid component index {idx!r} for {vertex!r} with shape {array.shape}"
            )
        if vertex not in residuals:
            residuals[vertex] = array.copy()
        residual = residuals[vertex]
        refs.append(_real(array[idx], f"{vertex}{idx}"))
        residual[idx] = 0
        symbol = None
        if split_components:
            symbol = fresh_symbol(f"PolyCoord{i}Z", taken, aliases)
            taken.add(symbol)
            amplitudes[symbol] = i
        components[vertex].append((idx, symbol, i))

    def split(group):
        out = []
        for v in group:
            if v.name not in residuals:
                out.append(v)
                continue
            remainder = residuals[v.name]
            if np.any(remainder):
                out.append(replace(v, coupling=remainder))
            for idx, symbol, _ in components[v.name]:
                unit = np.zeros_like(remainder)
                unit[idx] = 1
                out.append(replace(v, name=symbol, coupling=unit))
        return tuple(out)

    if components and split_components:
        system = replace(
            system,
            vertices=split(system.vertices),
            nonlocal_vertices=split(system.nonlocal_vertices),
        )
    return system, amplitudes, tuple(refs)


def _vertex_powers(expansion, term, vertices, n_params):
    powers = [0] * n_params
    aliases = expansion._vertex_aliases or {}
    for symbol, n in _powers(term.coupling_sum).items():
        key = aliases.get(symbol, symbol)
        if key in vertices:
            powers[vertices[key]] += n
    return tuple(powers)


def _degree_rows(expansion, result, vertices, n_params):
    """Read true multisets from the selected result rows, including repeats."""
    for row in result.per_diagram:
        order = row["order"]
        dt = expansion.dts_by_order[order][row["diagram_idx"]]
        if row["vertex_type"] != expansion._vertex_type_label(dt):
            raise ValueError("result and expansion have different diagrams")
        powers = _vertex_powers(expansion, dt, vertices, n_params)
        n_c = sum(prop.kind == "C" for prop in dt.propagators)
        yield order, tuple(powers), n_c, row["value"]


@dataclass(frozen=True)
class MomentPolynomial:
    """A single observable, including its separate perturbative orders.

    Coordinates keep their declared order in gradients and Hessians. A partial
    mapping overrides the construction point, or a sequence gives all values.
    Shape and geometry changes require a new construction. At nearly coincident
    native diagonal rates, fixed-node construction retains extra precision for
    the retarded exponential and direct, zero-initial OU/white covariance.
    Other covariance sources retain their supplied numerical values. A weak
    difference already rounded away by those sources cannot be recovered.
    Mode selection uses the spacing of distinct rates and observed clocks; it
    does not certify arbitrary cancellation among fitted coordinates.
    """

    parameters: tuple[str, ...]
    reference: tuple[float, ...]
    orders: tuple[int, ...]
    terms: tuple
    provenance: tuple
    _weights: tuple = field(default=(), repr=False)

    @property
    def coefficients(self):
        """Return {order: {tuple_of_exponents: coefficient}}."""
        out = {n: {} for n in self.orders}
        for order, exponents, value in self.terms:
            out[order][exponents] = value
        return out

    @classmethod
    def from_result(cls, expansion, result, *, parameters, provenance=None):
        """Freeze whole-vertex multipliers of an evaluated result.

        Each mapping value is the vertex name being rescaled, relative to the
        coupling used in the evaluation. Supply the expansion used to generate
        the rows. Pass its propagator source, external times and quadrature in
        `provenance` when available, as Result does not retain these.
        Coordinates for individual tensor
        entries or covariance channels need :meth:`from_system`.
        """
        from ._covariance_polynomial import add_coefficient

        parameters = dict(parameters)
        if not all(isinstance(k, str) and k for k in parameters):
            raise ValueError("parameter names must be nonempty strings")
        if not all(isinstance(v, str) for v in parameters.values()):
            raise ValueError("from_result accepts only whole-vertex multipliers")
        _, vertices, reference = _coordinates(expansion.system, parameters)
        sums = defaultdict(float)
        for order, powers, _, value in _degree_rows(
            expansion, result, vertices, len(reference)
        ):
            add_coefficient(sums, (order, powers), value)
        meta = dict(
            observable=expansion.observable_repr,
            target=expansion.target,
            coordinates=parameters,
            positions=result.positions,
            t_final=result.t_final,
            component_pair=result.component_pair,
            n_samples=result.n_samples,
            seed=result.seed,
            evaluation=provenance,
            **({} if result.readout is None else {"readout": result.readout}),
        )
        return cls._make(parameters, reference, result.by_order, sums, meta)

    @classmethod
    def from_system(
        cls,
        system,
        observable,
        orders,
        propagators=None,
        *,
        parameters,
        positions,
        t_final,
        component_pair=None,
        external_times=None,
        n_gauss=12,
        diag_R=None,
        diag_C=False,
        target="moment",
        covariance_channels=None,
        covariance_vectorized=False,
    ):
        """Integrate coefficients on fixed Gauss--Legendre nodes.

        `parameters` maps names to a vertex (multiplier with reference 1)
        or to `(vertex, *ordered_indices)` (absolute bare tensor entry).
        All other tensor entries retain their input values. A multiplier can
        scale a fixed-shape callable, including an already R-contracted kernel.

        Supply either fixed `propagators` or `covariance_channels`. The latter
        maps additional parameter names to `(reference, unit_C)`. Each unit
        covariance has the scalar closed-form signature `(x,t,y,s) -> (N,N)`.
        With `covariance_vectorized=True` the kernels additionally take batched
        arguments and return `(n_samples, N, N)`. This declares the entire
        C linear in the given amplitudes, at fixed R.
        Each C line contributes one linear factor to the polynomial.
        By default matrix-valued responses retain all components unless the
        linear model guarantees a diagonal response.
        """
        if (
            isinstance(n_gauss, (bool, np.bool_))
            or not isinstance(n_gauss, Integral)
            or n_gauss < 1
        ):
            raise ValueError("n_gauss must be a positive fixed integer")
        parameters = dict(parameters)
        channels = {} if covariance_channels is None else dict(covariance_channels)
        if channels and system.initial_state is not None:
            if not zero_initial_law(system.initial_state):
                raise ValueError("covariance_channels require zero initial state")
            system = replace(system, initial_state=None)
        if bool(channels) == (propagators is not None):
            raise ValueError(
                "supply either propagators or nonempty covariance_channels"
            )
        if set(channels) & set(parameters):
            raise ValueError("vertex and covariance coordinate names must be distinct")
        check_covariance(system.n_components, propagators, diag_C=diag_C)
        names = tuple(parameters) + tuple(channels)
        if not all(isinstance(name, str) and name for name in names):
            raise ValueError("parameter names must be nonempty strings")
        # Resolve bare entries on each original Wick topology. A whole-vertex
        # multiplier counts occurrences on that topology, including callables.
        # Initial-mean translation mixes original entries across new vertices.
        local_names = {v.name for v in system.vertices}
        components = [v for v in parameters.values() if not isinstance(v, str)]
        component_sum = (
            system.n_components > 1 and bool(components or system.vertices)
            and not system._has_initial_mean
            and all(isinstance(v, tuple) and len(v) >= 2 and v[0] in local_names
                    for v in components)
        )
        source, vertices, vertex_refs = _coordinates(
            system, parameters, split_components=not component_sum
        )
        if diag_R is None:
            diag_R = has_diagonal_response(system)
        expansion = source.expand(
            observable, orders, target=target, diag_R=diag_R, diag_C=diag_C
        )
        options = dict(
            positions=positions,
            t_final=t_final,
            component_pair=component_pair,
            external_times=external_times,
            method="gauss_legendre",
            n_gauss=n_gauss,
        )
        sums = defaultdict(float)

        def integrate(props, caches=()):
            try:
                return integrate_in_range(props, caches)
            except OverflowError as exc:
                from ._accurate_sum import left_float_range
                if not left_float_range(exc):
                    raise
                # An infinite binary64 sample of a growing mode has no exact value.
                raise ValueError("polynomial coefficient exceeds finite floating-point range") from exc

        def integrate_in_range(props, caches):
            from ._covariance_polynomial import add_coefficient, channel_integrals
            from ._indexed_coupling import bind_original_factors, static_extremes
            from .workflow.expansion import _component_indices, _component_tuple

            if component_sum:
                from ._tensor_polynomial import static_tensor_coefficients

                return static_tensor_coefficients(
                    expansion, props, parameters, options, channel_caches=caches
                )
            contributions = defaultdict(float)
            couplings = source.build_coupling_values()
            extreme = static_extremes(couplings, max(expansion.orders))
            pair = _component_tuple(
                component_pair, expansion.observable_repr, source._observable_components,
                "MomentPolynomial.from_system",
            )
            pins = _component_indices(pair, expansion.observable_repr)
            _, _, tasks = expansion._selection(None, None, "MomentPolynomial.from_system")
            if not tasks:
                expansion.evaluate(props, **options)
            for task in tasks:
                order, _, _, term = task
                powers = _vertex_powers(expansion, term, vertices, len(vertex_refs))
                exact = bool(extreme.intersection(_powers(term.coupling_sum)))
                integrand = bind_original_factors(term, couplings, pins, exact)
                for channel, value in channel_integrals(
                    expansion, task, couplings, integrand, props, options, caches,
                    exact_factors=exact,
                ):
                    add_coefficient(contributions, (order, powers, channel), value)
            return contributions

        if not channels:
            from ._covariance_polynomial import add_coefficient

            for (order, powers, _), value in integrate(propagators).items():
                add_coefficient(sums, (order, powers), value)
            refs = vertex_refs
            c_source = propagators.c_source
        else:
            c_refs = []
            kernels = {}
            for name, (ref, kernel) in channels.items():
                c_refs.append(_real(ref, f"reference for {name!r}"))
                if not callable(kernel):
                    raise TypeError(f"unit C for {name!r} must be callable")
                kernels[name] = kernel
            refs = vertex_refs + tuple(c_refs)
            c_source = ("closed_form:linear_channels", tuple(channels))
            from ._covariance_polynomial import add_coefficient, channel_propagators

            unit_props = channel_propagators(
                source, kernels, max([t_final, *(external_times or {}).values()]),
                covariance_vectorized, diag_C,
            )
            props = unit_props[0]
            caches = tuple(unit.cache for unit in unit_props)
            for (order, powers, alpha), value in integrate(props, caches).items():
                add_coefficient(sums, (order, powers + alpha), value)
        meta = dict(
            observable=expansion.observable_repr,
            target=target,
            coordinates=parameters,
            positions=positions,
            t_min=system.t_min,
            t_final=t_final,
            external_times=external_times,
            component_pair=component_pair,
            method="gauss_legendre",
            n_gauss=n_gauss,
            c_source=c_source,
            diag_C=diag_C,
            diag_R=diag_R,
            covariance_vectorized=covariance_vectorized,
        )
        from ._pointwise_ou import close_response

        cache = (props if channels else propagators).cache
        return cls._make(names, refs, expansion.orders, sums, meta,
                         preserve=bool(close_response(cache, expansion, options)))

    @classmethod
    def _make(cls, parameters, reference, orders, sums, metadata, *, preserve=False):
        def physical(value):
            if isinstance(value, Fraction):
                try:
                    value = float(value)
                except OverflowError as exc:
                    raise ValueError("polynomial coefficient exceeds finite floating-point range") from exc
                if value == 0:
                    raise ValueError("polynomial coefficient is below floating-point range")
            return _real(value, "polynomial coefficient")

        terms = tuple(
            (order, powers, physical(val))
            for (order, powers), val in sorted(sums.items()) if val
        )
        return cls(
            tuple(parameters),
            tuple(reference),
            tuple(sorted(orders)),
            terms,
            _freeze(metadata),
            tuple(Fraction(sums[n, powers]) for n, powers, _ in terms) if preserve else (),
        )

    def _point(self, point):
        if point is None:
            return np.asarray(self.reference)
        if isinstance(point, Mapping):
            if set(point).difference(self.parameters):
                raise ValueError("unknown polynomial coordinate")
            point = [point.get(k, v) for k, v in zip(self.parameters, self.reference)]
        if len(point) != len(self.parameters):
            raise ValueError("point must have one value per polynomial coordinate")
        return np.asarray([_real(v, "coordinate") for v in point])

    def _derive(self, point, order, rank):
        x = self._point(point)
        if order is not None and (
            isinstance(order, bool)
            or not isinstance(order, Integral)
            or order not in self.orders
        ):
            raise ValueError(f"order must be one of {self.orders}")
        # Inputs and stored coefficients are binary floats. Keep both the
        # monomial products and their signed sum exact until final rounding.
        # Reuse powers across monomials, gradient entries and Hessian entries.
        powers_at = [[Fraction(1), Fraction.from_float(float(v))] for v in x]
        out = np.zeros((len(x),) * rank, dtype=object)
        for index, (n, powers, value) in enumerate(self.terms):
            if order is not None and n != order:
                continue
            base = self._weights[index] if self._weights else Fraction.from_float(value)
            active = [i for i, p in enumerate(powers) if p]
            for i in active:
                table = powers_at[i]
                while len(table) <= powers[i]:
                    table.append(table[-1] * table[1])
            for axes in combinations_with_replacement(active, rank):
                degrees = list(powers)
                coefficient = base
                for i in axes:
                    coefficient *= degrees[i]
                    degrees[i] -= 1
                if coefficient:
                    entry = coefficient * prod(powers_at[i][degrees[i]] for i in active if degrees[i])
                    out[axes] += entry
                    if rank == 2 and axes[0] != axes[1]:
                        out[axes[::-1]] = out[axes]
        try:
            out = out.astype(float)
        except OverflowError as exc:
            raise ValueError("polynomial result exceeds floating-point range") from exc
        return out.item() if rank == 0 else out

    def evaluate(self, point=None, *, order=None):
        """Evaluate the moment, summed over orders unless one is selected."""
        return self._derive(point, order, 0)

    __call__ = evaluate

    def grad(self, point=None, *, order=None):
        """Gradient in the declared coordinate order."""
        return self._derive(point, order, 1)

    def hessian(self, point=None, *, order=None):
        """Symmetric Hessian in the declared coordinate order."""
        return self._derive(point, order, 2)

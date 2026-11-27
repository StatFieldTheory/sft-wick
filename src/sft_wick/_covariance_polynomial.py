"""Read covariance-amplitude coefficients directly from the C lines of a Wick diagram."""

from collections import Counter
from dataclasses import dataclass, fields, replace
from fractions import Fraction
from itertools import combinations_with_replacement

import numpy as np

from ._core.causal_times import _batch_time_reader
from ._core.eval_guards import _select_C_batch
from ._core.reality import _isotropic_C
from ._core.spatial import _kept_r_propagators
from ._pointwise_ou import (
    ModeBatch, close_response, covariance_batch, covariance_lookup, keep_binary64_modes,
    native_covariance, native_rates, response_batches,
)
from ._indexed_coupling import (
    CancellingSum, ExtremeCoupling, GuardedContraction, checked_promise, ill_conditioned_static, indexed_weight,
    sample_occurrences,
)
from ._tensor_polynomial import _ComponentMeasure
from .workflow.expansion import _PreparedSweepPoint, count_cross_group_c


def _checked_kernel(name, kernel, dimension, has_kink):
    def checked(x, t, y, s):
        shape = np.shape(t) + (dimension, dimension)
        value = np.asarray(kernel(x, t, y, s))
        if value.shape != shape:
            raise ValueError(f"unit C for {name!r} must return shape {shape}, got {value.shape}")
        if value.dtype.kind not in "iuf" or not np.isfinite(value).all():
            raise ValueError(f"unit C for {name!r} must be finite and real")
        return np.asarray(value, dtype=float)

    # All channels use the same panels, including channels with a smooth kernel.
    checked.has_diagonal_kink = has_kink
    return checked


def channel_propagators(system, kernels, t_max, vectorized, diag_C):
    has_kink = any(getattr(kernel, "has_diagonal_kink", True) for kernel in kernels.values())
    return tuple(
        system.propagators(
            t_max=t_max,
            c_closed_form=_checked_kernel(name, kernel, system.n_components, has_kink),
            c_closed_form_vectorized=vectorized,
            c_closed_form_only=True,
            diag_C=diag_C,
            progress=False,
        )
        for name, kernel in kernels.items()
    )


_as_fraction = np.frompyfunc(Fraction, 1, 1)


def add_coefficient(table, key, value):
    """Accumulate diagram contributions before rounding a published coefficient."""
    if value:
        if key in table:
            table[key] = Fraction(table[key]) + Fraction(value)
        else:
            table[key] = value


class _ExactNodes:
    """Preserve the binary values of GL weights during node reduction."""

    def __init__(self, values):
        self.values = values

    def __mul__(self, weights):
        return self.values * _as_fraction(weights)


class _FixedResponse:
    """Batch of one for caches that only supply scalar-time R accessors."""

    def __init__(self, cache):
        self.cache = cache
        self.model = cache.model

    def R_time_batch(self, left, right):
        pair = {"left": left[0], "right": right[0]}
        return np.array([self.cache.R_product((("left", "right"),), pair)])

    def R_matrix_batch(self, left, right):
        if left[0] <= right[0]:
            n = self.model.n_components
            return np.zeros((1, n, n))
        return np.asarray(self.cache.R_time(left[0], right[0]))[None, ...]


@dataclass(frozen=True)
class _ChannelIntegral(GuardedContraction):
    """A fixed multidegree of a diagram on the same causal quadrature grid."""

    kernels: tuple = ()
    degrees: tuple = ()
    exact_totals: object = None
    raw_factors: object = None
    fixed_covariance: bool = False
    rates: tuple = ()
    cancelled: list | None = None

    def _c_lookup(self, cache, positions, direction, where):
        get_lookup = super()._c_lookup
        lookups = [get_lookup(kernel, positions, direction, where) if degree else None
                   for degree, kernel in zip(self.degrees, self.kernels)]

        if self.rates:
            lookups = [covariance_lookup(self, kernel, positions, direction, where, reader) if reader else None
                       for kernel, reader in zip(self.kernels, lookups)]

        def linear_form(left, right, t, s):
            matrices = [lookup(left, right, t, s) if lookup is not None else None
                        for lookup in lookups]
            return self.degrees, matrices
        return linear_form

    @classmethod
    def _c_product(cls, c_batches, idx_map, n_samples, *, _reduction_memo=None):
        return cls._multiply_lines(c_batches, idx_map, n_samples, exact=False)

    @classmethod
    def _exact_c_entry(cls, matrix, il, ir, pins, nodes):
        if isinstance(matrix, ModeBatch):
            if il is None and ir is None:
                matrix = matrix.matrix(nodes)  # the isotropy check reads the entire covariance
            else:
                a, b = cls._resolve_component(il, pins), cls._resolve_component(ir, pins)
                return matrix.trace(nodes) if a is None or b is None else matrix.entry(a, b, nodes)
        else:
            matrix = matrix[nodes]
        diagonal = (np.diagonal(matrix, axis1=1, axis2=2) if matrix.ndim == 3
                    else matrix)
        if il is None and ir is None:
            # Test isotropy with the native tolerance on a unit-scaled matrix.
            # Its trace (or its floating-point sum before division by N) may
            # lie outside binary64 even though every diagonal entry is finite.
            axes = tuple(range(1, matrix.ndim))
            if matrix.dtype == object:
                magnitude = np.max(np.abs(matrix), axis=axes, keepdims=True)
                normalized = matrix / np.where(magnitude == 0, 1, magnitude)
                _isotropic_C(np.asarray(normalized, dtype=float), batched=True)
            else:
                _, exponent = np.frexp(np.max(np.abs(matrix), axis=axes, keepdims=True))
                with np.errstate(under="ignore"):
                    _isotropic_C(np.ldexp(matrix, -exponent), batched=True)
            return _as_fraction(diagonal).sum(axis=1) / diagonal.shape[1]
        a, b = cls._resolve_component(il, pins), cls._resolve_component(ir, pins)
        if a is None or b is None:
            return _as_fraction(diagonal).sum(axis=1)
        return _as_fraction(_select_C_batch(matrix, a, b))

    @classmethod
    def _multiply_lines(cls, c_batches, pins, count, *, exact, nodes=None):
        if not c_batches:
            return np.ones(count, dtype=int if exact else float)
        degrees = c_batches[0][0][0]
        if len(degrees) == 1 and not exact:
            return super()._c_product(
                [(matrices[0], il, ir) for (_, matrices), il, ir in c_batches],
                pins, count,
            )
        # Each line contributes a linear form. Select its tensor component
        # before multiplying and collect directly by powers.
        partial = {(0,) * len(degrees): np.full(count, 1, dtype=object if exact else float)}
        select = super()._c_product
        for (_, channels), il, ir in c_batches:
            factors = [
                (cls._exact_c_entry(matrix, il, ir, pins, nodes) if exact
                 else select([(matrix, il, ir)], pins, count))
                if matrix is not None else None for matrix in channels
            ]
            following = {}
            for exponents, coefficient in partial.items():
                for i, factor in enumerate(factors):
                    if exponents[i] < degrees[i]:
                        power = (*exponents[:i], exponents[i] + 1, *exponents[i + 1:])
                        term = coefficient * factor
                        if power in following:
                            # Opposite signs in an intermediate coefficient can
                            # expose rounding from earlier products or sums.
                            # Replay these fixed nodes with exact line factors.
                            if not exact and np.any(
                                ((following[power] > 0) & (term < 0))
                                | ((following[power] < 0) & (term > 0))
                            ):
                                raise ExtremeCoupling
                            following[power] += term
                        else:
                            following[power] = term
            partial = following
        return partial[degrees]

    def _values_at(self, cache, time_of, jacobians, lookup_C, leg_x, *, tag, couplings=None, reality=None):
        if self.exact_totals is None:
            return super()._values_at(cache, time_of, jacobians, lookup_C, leg_x,
                                      tag=tag, reality=reality)
        # The same component sum, applied to exact binary numbers only in
        # the exceptional range. Do not round C products before multiplying
        # by the vertex, the response, the integration Jacobian and weight.
        count = len(jacobians)
        response = np.ones(count, dtype=object)
        matrices = []
        if cache.model.iso_R:
            for left, right in _kept_r_propagators(self.spatial):
                response *= _as_fraction(cache.R_time_batch(time_of(left), time_of(right)))
        else:
            matrices = (response_batches(self, time_of, self.rates) if self.rates
                        else self._matrix_r_batches(cache, time_of))
        lines = [(lookup_C(left, right, time_of(left), time_of(right)), il, ir)
                 for left, right, il, ir in self.spatial.c_propagators]
        promise = self.dynamic_coupling
        sampled = (sample_occurrences(promise, self._leg_times(time_of), leg_x)
                   if promise is not None and not isinstance(self, _ComponentMeasure) else {})
        return self._exact_rows(response, matrices, lines, jacobians, sampled)

    def _exact_rows(self, response, matrices, lines, jacobians, sampled):
        """Complete signed component sums before applying each node's weight."""
        count = len(jacobians)
        geometry = isinstance(self, _ComponentMeasure)
        if geometry:
            assignments = ((i, pins) for i, pins in enumerate(self.assignments))
        else:
            indices = self.diagram_term.propagator_indices
            assignments = ((idx, {**self.fixed_indices, **dict(zip((k for k,_ in indices), idx))})
                           for idx in np.ndindex(*(dim for _, dim in indices)))
            promise = self.dynamic_coupling
            term = self.diagram_term if promise is None else promise.diagram_term
            values = self.raw_factors if promise is None else promise.static_values
        rows = np.zeros((len(self.exact_totals), count), dtype=object)
        largest = None if geometry or self.cancelled is None else np.zeros(count, dtype=object)
        measure = (jacobians != 0) & (response != 0)
        if not np.any(measure):
            return _ExactNodes(rows)
        for idx, pins in assignments:
            entries = [(batch, self._r_entry(il, ir, pins)) for batch, il, ir, _ in matrices]
            if any(isinstance(batch, ModeBatch) and ij is not None and ij[0] != ij[1]
                   for batch, ij in entries):
                continue
            weight = 1 if geometry else indexed_weight(term, values, sampled, pins)
            active = measure & (weight != 0)
            # Exclude all structural zeros before materialising a growing mode.
            # For an opaque matrix its supplied binary64 samples are already known.
            raw_r = []
            for batch, entry in entries:
                if isinstance(batch, ModeBatch):
                    active &= batch.possible(entry)
                elif np.any(active):
                    # A sample no assignment uses may be infinite; read only
                    # the nodes that still contribute.
                    values_r = np.zeros(count, dtype=object)
                    values_r[active] = (
                        _as_fraction(np.diagonal(batch, axis1=1, axis2=2)[active]).sum(axis=1)
                        if entry is None else _as_fraction(batch[(slice(None), *entry)][active]))
                    raw_r.append(values_r)
                    active &= values_r != 0
            if not np.any(active):
                continue
            for (_, channels), il, ir in lines:
                if all(c is None or isinstance(c, ModeBatch) for c in channels):
                    entry = self._r_entry(il, ir, pins)
                    possible = np.zeros(count, dtype=bool)
                    for matrix in channels:
                        if matrix is not None:
                            possible |= matrix.possible(entry, isotropic=il is None and ir is None)
                    active &= possible
            nodes = np.flatnonzero(active)
            if not len(nodes):
                continue
            c = self._multiply_lines(lines, pins, len(nodes), exact=True, nodes=nodes)
            nonzero = c != 0
            nodes = nodes[nonzero]
            if not len(nodes):
                continue
            product = c[nonzero] * response[nodes]
            for values_r in raw_r:
                product *= values_r[nodes]
            for batch, entry in entries:
                if isinstance(batch, ModeBatch):
                    product *= batch.trace(nodes) if entry is None else batch.entry(*entry, nodes)
            product = product * (weight[nodes] if np.ndim(weight) else weight)
            rows[idx if geometry else 0, nodes] += product
            if largest is not None:
                largest[nodes] = np.maximum(largest[nodes], np.abs(product))
        weighted = rows * _as_fraction(jacobians)
        if largest is not None:
            # The nodes whose signed component sum lost 8 binary digits of
            # its largest summand, zero sums included. Each is judged alone:
            # the sum over nodes can itself be roundoff.
            self.cancelled.append(np.flatnonzero(np.abs(rows[0]) * 256 < largest))
        return _ExactNodes(weighted)

    def _sum_weighted_nodes(self, weighted):
        if self.exact_totals is None:
            return super()._sum_weighted_nodes(weighted)
        if isinstance(weighted, _ExactNodes):
            weighted = weighted.values
        for i, row in enumerate(weighted):
            self.exact_totals[i] += sum(row)
        return 0.0

    def _evaluate_zero_dimensional(
        self, lambda_f, cache, *, direction=0, positions=None, external_times=None
    ):
        _, fixed, _ = self._split_externals(None, lambda_f, external_times)
        spatial = self.spatial
        time_of = _batch_time_reader(
            np.empty((1, 0)), {}, fixed, lambda_f, spatial.equal_time_aliases, spatial.time_lags
        )
        where = "MomentPolynomial fixed-time covariance"
        leg_x = (None if self.dynamic_coupling is None
                 else self._leg_positions(positions, direction, where=where))
        lookup = self._c_lookup(cache, positions, direction, where)
        if self.fixed_covariance:
            # Native fixed-time C reads positions through C_value. A public
            # fixed cache need not implement the batch accessors in this case.
            directions = self._resolve_group_x(spatial, positions, direction, where=where)
            scalar_cache = cache
            def lookup(left, right, t, s):
                x, y = self._lookup_positions(
                    scalar_cache, "C_value", directions[spatial.direction_map[left]],
                    directions[spatial.direction_map[right]],
                )
                kernel = native_covariance(scalar_cache) if self.rates else None
                matrix = (covariance_batch(self, kernel, x, t, y, s) if kernel else
                          np.array(scalar_cache.C_value(x, t[0], y, s[0]), copy=True)[None, ...])
                return self.degrees, (matrix,)
            accessor = "R_time_batch" if cache.model.iso_R else "R_matrix_batch"
            if not hasattr(cache, accessor):
                cache = _FixedResponse(cache)
        values = self._values_at(cache, time_of, np.ones(1), lookup, leg_x, tag=where)
        return self._sum_weighted_nodes(values)


@dataclass(frozen=True)
class _ChannelMeasure(_ChannelIntegral, _ComponentMeasure):
    """A vector of coefficients for a block of pinned component assignments."""


def channel_integrals(expansion, task, values, integrand, propagators, options, channel_caches, *,
                      exact_factors=False, unrounded=False):
    """Yield each C multidegree and its scalar integral or vector of component measures."""
    rates = close_response(propagators.cache, expansion, options)
    degree = len(integrand.spatial.c_propagators)
    fixed_covariance = not channel_caches
    if fixed_covariance:
        channel_caches = (propagators.cache,)
    n_channels = len(channel_caches)
    cross = count_cross_group_c(task[3])
    geometry = isinstance(integrand, _ComponentMeasure)
    integral_type = _ChannelMeasure if geometry else _ChannelIntegral
    bound = {f.name: getattr(integrand, f.name) for f in fields(integrand)}
    for labels in combinations_with_replacement(range(n_channels), degree):
        counts = Counter(labels)
        alpha = tuple(counts[i] for i in range(n_channels))
        if geometry:
            integrand.measure.fill(0)
        coloured = integral_type(
            **bound, kernels=channel_caches, degrees=alpha, raw_factors=values,
            fixed_covariance=fixed_covariance, rates=rates,
        )
        key = degree if fixed_covariance else alpha
        def evaluate(integral, **extra):
            prepared = _PreparedSweepPoint((task,), values, (integral,), (cross,))
            return expansion.evaluate(propagators, _prepared=prepared, **options, **extra)
        try:
            if (rates or exact_factors or unrounded
                    or (not geometry and ill_conditioned_static(integrand, values))):
                raise ExtremeCoupling
            ordinary = coloured
            if ordinary.dynamic_coupling is not None:
                ordinary = replace(ordinary, dynamic_coupling=checked_promise(
                    ordinary.dynamic_coupling, task[0]
                ))
            with np.errstate(over="raise", under="raise", invalid="raise"):
                result = evaluate(ordinary)
        except (FloatingPointError, ExtremeCoupling) as reason:
            # One bounded quadrature block at a time, including vector geometry.
            totals = [Fraction(0)] * (len(integrand.assignments) if geometry else 1)
            # Exact sums of rounded exponentials keep their roundoff, which a
            # cancelling sum over clustered modes amplifies. Only that case
            # reads the unrounded modes.
            modes, seen = rates, []
            if not modes and (unrounded or isinstance(reason, CancellingSum)):
                modes = native_rates(propagators.cache)
            evaluate(replace(coloured, exact_totals=totals, rates=modes,
                             cancelled=None if modes or geometry else seen), gl_chunk_size=64)
            if any(len(nodes) for nodes in seen) and native_rates(propagators.cache):
                # The exact sum of rounded modes cancelled at a node after all.
                binary64 = list(totals)
                totals[:] = [Fraction(0)] * len(totals)
                try:
                    evaluate(replace(coloured, exact_totals=totals,
                                     rates=native_rates(propagators.cache)), gl_chunk_size=64)
                except ValueError:  # a mode outside the high-precision range
                    keep_binary64_modes()
                    totals[:] = binary64
            yield key, totals if geometry else totals[0]
        else:
            yield key, integrand.measure.copy() if geometry else result.total

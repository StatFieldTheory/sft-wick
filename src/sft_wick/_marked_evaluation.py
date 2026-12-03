"""Range-checked contractions for the marked diagrams of a moment derivative."""

from dataclasses import dataclass, fields, replace
from fractions import Fraction
from functools import cached_property
from math import inf, isfinite, ldexp, prod
from sys import float_info

import numpy as np

from ._causal_times import _causal_times, _nquad_ranges
from ._core.expressions import KroneckerDelta, Rational, Symbol
from ._core.gauss_legendre import GaussLegendreIntegral
from ._core.shifted_times import ShiftedBounds, delayed_times
from ._core.spatial import _kept_r_propagators, _require_one_position_per_group
from ._accurate_sum import left_float_range
from ._covariance_polynomial import _as_fraction, _ChannelIntegral, _FixedResponse
from ._indexed_coupling import (
    GuardedContraction, _indexed_parts, _parts, _products, bind_original_factors, checked_samples, extreme_tensor,
    ill_conditioned_static, indexed_weight, sample_occurrences, static_extremes,
)
from ._pointwise_ou import (
    close_response, covariance_batch, covariance_lookup, keep_binary64_modes, native_covariance,
    native_rates, response_batches,
)
from .evaluate import DiagramIntegrand
from .workflow.expansion import (
    _PreparedSweepPoint, _component_indices, _component_tuple, count_cross_group_c,
)


def _patterns_vanish(term, values, pins):
    """Whether every product of the coupling sum is 0 at every assignment.

    Each tensor is replaced by its 0/1 pattern, so nothing rounds or
    underflows.  Products of patterns, Kronecker deltas and nonnegative
    rationals cannot cancel, so a zero sum shows that each product is 0.
    Any other factor leaves the question open.
    """
    if not all(isinstance(f, (Symbol, KroneckerDelta)) or (isinstance(f, Rational) and f.numerator >= 0)
               for factors in _products(term.coupling_sum) for f in factors):
        return False
    patterns = {name: np.not_equal(value, 0).astype(float)
                for name, value in values.items() if not callable(value)}
    return not np.any(term.evaluate_coupling(patterns, pins))


def _as_base(integrand):
    return {field.name: getattr(integrand, field.name) for field in fields(DiagramIntegrand)}


class _AccurateRule(GaussLegendreIntegral):
    """Retain the signed total of one fixed rule, including during GL refinement."""

    def integrate_moment_gauss_legendre(self, *args, **kwargs):
        if self.rates and self.node_total is None:
            # Each worker returns the complete physical integral, including
            # every causal panel and block, before the public gradient is rounded.
            integral = replace(self, node_total=[Fraction(0)])
            observe = kwargs.get("_observe_gl_terms")
            if observe is not None:
                def observe_nodes(weighted, dimensions, nodes):
                    observe(np.asarray(weighted[0], dtype=float), dimensions,
                            np.asarray(nodes.values[0], dtype=float))
                kwargs["_observe_gl_terms"] = observe_nodes
            super(_AccurateRule, integral).integrate_moment_gauss_legendre(*args, **kwargs)
            return integral.node_total[0], 0.0
        return super().integrate_moment_gauss_legendre(*args, **kwargs)


@dataclass(frozen=True)
class _MarkedIntegral(GuardedContraction, _AccurateRule):
    raw_factors: object = None
    exact_factors: bool = False
    fixed_gl: bool = False
    coupling_chunk: int | None = None
    rates: tuple = ()
    replay_rates: tuple = ()
    node_total: list | None = None
    unit_cube_shift: int = 0

    def _c_lookup(self, cache, positions, direction, where):
        read = super()._c_lookup(cache, positions, direction, where)
        if self.rates:
            return covariance_lookup(self, cache, positions, direction, where, read)
        native = self.replay_rates and covariance_lookup(self, cache, positions, direction, where, None)
        if not native:
            return read

        def binary64(left, right, t, s):
            return read(left, right, t, s)
        binary64.native = native  # read by the exact replay of a cancelling node
        return binary64

    def _assignments(self):
        indices = self.diagram_term.propagator_indices
        for components in np.ndindex(*(dim for _, dim in indices)):
            yield components, {**self.fixed_indices, **dict(zip((name for name, _ in indices), components))}

    def _analytic_coefficients(self):
        """Real physical coefficient for each response/covariance index assignment."""
        for components, pins in self._assignments():
            yield components, indexed_weight(self.diagram_term, self.raw_factors, {}, pins)

    def _coefficient_vanishes(self):
        """Whether the original factors give 0 at every assignment.

        ``ext._zero_coefficient.coefficient_vanishes`` asks for it.  With exact
        factors the coupling array is a zero placeholder or a rounded sum, so
        the factors decide.  Products that vanish everywhere are found from the
        0/1 patterns of the factors.  Otherwise each coefficient is summed
        exactly and the first nonzero one ends the proof, so only a coefficient
        that cancels to 0 needs every exact sum.  ``None`` leaves an ordinary
        coupling array to the default rules.
        """
        if not self.exact_factors:
            return None
        if self.dynamic_coupling is not None:
            return False
        term, values = self.diagram_term, self.raw_factors
        return _patterns_vanish(term, values, self.fixed_indices) or not any(
            any(_indexed_parts(term, values, {}, pins, _parts)) for _, pins in self._assignments())

    @staticmethod
    def _analytic_total(terms):
        from ._accurate_sum import AnalyticDiagram

        return AnalyticDiagram.from_terms(terms)

    @cached_property
    def _exact(self):
        # The full-degree coefficient of one covariance channel contains
        # every C line once, with the original component labels and MSR phase.
        return _ChannelIntegral(**_as_base(self), degrees=(len(self.spatial.c_propagators),),
                                raw_factors=self.raw_factors, exact_totals=[0])

    def _values_at(self, cache, time_of, jacobians, lookup_C, leg_x, *, tag,
                   couplings=None, reality=None):
        if couplings is not None and self.coupling_chunk and len(jacobians) > self.coupling_chunk:
            # Keep the maximum callback batch size requested by vector QMC.
            rows = []
            for start in range(0, len(jacobians), self.coupling_chunk):
                block = slice(start, start + self.coupling_chunk)
                def times(label):
                    return time_of(label)[block]
                rows.append(self._values_at(cache, times, jacobians[block], lookup_C,
                                            leg_x, tag=tag, reality=reality))
            return np.concatenate(rows)
        return self._contract_at(cache, time_of, jacobians, lookup_C, leg_x, tag, reality)

    def _contract_at(self, cache, time_of, jacobians, lookup_C, leg_x, tag, reality,
                     sampled=None):
        # Read each input once. Recovery evaluates the arithmetic on the same
        # numbers, even for callbacks returning borrowed scratch buffers. Only
        # native modes of a cancelling sum are read again, before rounding.
        response_factors = []
        matrices = []
        if cache.model.iso_R:
            for left, right in _kept_r_propagators(self.spatial):
                value = cache.R_time_batch(time_of(left), time_of(right))
                response_factors.append(self._own_batch(cache, "R_time_batch", value))
        else:
            matrices = (response_batches(self, time_of, self.rates) if self.rates
                        else self._matrix_r_batches(cache, time_of))
        covariances = [(lookup_C(left, right, time_of(left), time_of(right)), il, ir)
                       for left, right, il, ir in self.spatial.c_propagators]
        promise = self.dynamic_coupling
        if sampled is None:
            sampled = (sample_occurrences(promise, self._leg_times(time_of), leg_x)
                       if promise is not None else {})
        count = len(jacobians)
        if (jacobians.dtype != object and not self.exact_factors
                and not any(extreme_tensor(a, self._vertex_count) for a in sampled.values())):
            try:
                with np.errstate(under="raise", over="raise", invalid="raise"):
                    response = np.ones(count)
                    for factor in response_factors:
                        response *= factor
                    if promise is None:
                        values = self._static_values(covariances, response, jacobians,
                                                     r_batches=matrices)
                    else:
                        coeff = checked_samples(promise, sampled, count)
                        values = self._dynamic_values(coeff, covariances, response, jacobians,
                                                      where=tag, r_batches=matrices, _reality=reality)
                    return np.where(jacobians > 0, values, 0.0)
            except FloatingPointError:
                pass

        response = np.ones(count, dtype=object)
        for factor in response_factors:
            response *= _as_fraction(factor)
        # With native modes at hand, the exact sum also reports the nodes
        # where their rounding matters, whichever way binary64 was left.
        exact = replace(self._exact, cancelled=[]) if self.replay_rates else self._exact

        def rows(matrices, covariances, at=slice(None)):
            lines = [((exact.degrees, (matrix,)), il, ir) for matrix, il, ir in covariances]
            return exact._exact_rows(response[at], matrices, lines, jacobians[at], sampled)

        def unrounded(at=slice(None)):
            # Exact arithmetic on rounded exponentials keeps their roundoff,
            # which a sum over clustered modes amplifies. Read the modes anew.
            def times(label):
                return time_of(label)[at]
            native = getattr(lookup_C, "native", None)
            try:
                return rows(
                    response_batches(self, times, self.replay_rates),
                    [(native(left, right, times(left), times(right)), il, ir)
                     for left, right, il, ir in self.spatial.c_propagators]
                    if native is not None else
                    [(np.asarray(matrix)[at], il, ir) for matrix, il, ir in covariances], at)
            except ValueError:
                # A growing mode outside the high-precision range. The exact
                # sum of the binary64 samples stands.
                keep_binary64_modes()
                return None

        nodes = rows(matrices, covariances)
        lost = exact.cancelled[0] if exact.cancelled else ()
        if len(lost):
            # Sampled couplings are stored for the whole batch.
            at = slice(None) if sampled else lost
            again = unrounded(at)
            if again is not None:
                nodes.values[0, at] = again.values[0]
        if (self.fixed_gl or self.node_total is not None) and "gauss-legendre" in tag:
            return nodes
        if self.node_total is not None:
            self.node_total[0] += sum(nodes.values[0])
            return np.zeros(count)
        return np.asarray(nodes.values[0], dtype=float)

    @cached_property
    def _vertex_count(self):
        from .moment_polynomial import _powers
        return sum(_powers(self.diagram_term.coupling_sum).values())

    def _sum_weighted_nodes(self, weighted):
        if getattr(weighted, "dtype", None) == np.dtype(object):
            total = sum(weighted.flat)
            if self.node_total is not None:
                self.node_total[0] += total
                return 0.0
            try:
                float(total)
            except OverflowError as exc:
                raise ValueError("marked integral exceeds finite floating-point range") from exc
            return total
        return super()._sum_weighted_nodes(weighted)

    def dynamic_coupling_array(self, times, leg_positions):
        # The scalar integrators pass this snapshot to evaluate immediately.
        if self.spatial.time_lags:
            times = delayed_times(times, self.spatial.time_lags)
        label_t = self._leg_times(lambda label: np.array([times[label]]))
        return sample_occurrences(self.dynamic_coupling, label_t, leg_positions)

    @staticmethod
    def _sample_times(bounds, nodes, columns):
        """Return exact cell volumes when a product of causal widths leaves binary64."""
        try:
            with np.errstate(under="raise", over="raise"):
                return _causal_times(bounds, nodes, columns)
        except FloatingPointError:
            with np.errstate(under="ignore", over="ignore"):
                times, _ = _causal_times(bounds, nodes, columns)
        shifted = isinstance(bounds, ShiftedBounds)
        axes = list(reversed(bounds.names if shifted else [b.var for b in bounds]))
        ranges = _nquad_ranges(bounds, axes)
        order = [columns[var] for var in axes]
        volumes = np.empty(len(nodes), dtype=object)
        for k, row in enumerate(times[:, order]):
            volume = Fraction(1)
            for i, limit in enumerate(ranges):
                lo, hi = limit(*row[i + 1:]) if callable(limit) else limit
                volume *= Fraction(max(0.0, float(hi - lo)))
            if shifted and volume and np.all((nodes[k] > 0) & (nodes[k] < 1)):
                bounds.check_scipy_sample(row)
            volumes[k] = volume
        return times, volumes

    def _unit_cube_integrand(self, bounds, axes, fixed, cache, directions, leg_x):
        """Pull back a scalar time integral, including every causal width."""
        ranges = _nquad_ranges(bounds, axes)
        shifted = isinstance(bounds, ShiftedBounds)

        def sample(*unit):
            coords = list(unit)
            widths = []
            for i in reversed(range(len(axes))):
                limit = ranges[i]
                lo, hi = limit(*coords[i + 1:]) if callable(limit) else limit
                if hi <= lo:
                    return 0.0
                width = float(hi - lo)
                coords[i] = lo + unit[i] * width
                widths.append(width)
            if shifted and all(0 < u < 1 for u in unit):
                bounds.check_scipy_sample(coords)
            measure = 1.0
            for width in widths:
                measure *= width
                if not isfinite(measure) or measure < float_info.min:
                    measure = prod(Fraction(w) for w in widths)
                    break
            if self.unit_cube_shift:
                # A rational measure cannot underflow before it meets the sample.
                measure = Fraction(measure) / 2**self.unit_cube_shift
            times = {**fixed, **dict(zip(axes, coords))}
            factors = self.dynamic_coupling_array(times, leg_x) if self.dynamic_coupling else None
            return self._weighted_value(times, directions, cache, factors, measure)

        return sample

    def integrate_moment_nquad(self, *args, **kwargs):
        """Rescale a unit-cube integrand that leaves the float range around a finite integral."""
        if self.unit_cube_shift:
            return super().integrate_moment_nquad(*args, **kwargs)

        def attempt(integral):
            try:
                with np.errstate(over="ignore", invalid="ignore"):
                    return super(_MarkedIntegral, integral).integrate_moment_nquad(*args, **kwargs)
            except OverflowError as exc:  # an exact sample that no float holds
                if not left_float_range(exc):
                    raise
                return inf, inf

        value, error = attempt(self)
        if isfinite(value):
            return value, error
        # The causal widths multiply every sample, so the integrand can peak
        # above a representable integral. Dividing the measure by a power of
        # two changes no digit of the exact sample.
        shift = 128
        value, error = attempt(replace(self, unit_cube_shift=shift))
        try:
            if not isfinite(value):
                raise OverflowError
            return ldexp(value, shift), ldexp(error, shift) if isfinite(error) else error
        except OverflowError as exc:
            raise ValueError("marked integral exceeds finite floating-point range") from exc

    def evaluate(self, times, directions, cache, coupling_array=None):
        # Scalar evaluators expose the raw MSR phase to their callers.
        return self._weighted_value(times, directions, cache, coupling_array, 1.0) * (1j ** -self._e_psi)

    def _weighted_value(self, times, directions, cache, coupling_array, measure):
        self._require_r_indices_match(cache)
        self._require_labels_resolved()
        spatial = self.spatial
        _require_one_position_per_group(spatial, directions, where="DiagramIntegrand.evaluate")
        self._check_table(cache, directions)
        if spatial.time_lags:
            times = delayed_times(times, spatial.time_lags)
            origin = getattr(cache.model, "t_min", None)
            if origin is not None and any(times[p] < origin for p, _, _ in spatial.time_lags):
                return 0.0
        times = dict(times)
        times.update({p: times[q] for p, q in spatial.equal_time_aliases if q in times})

        def time_of(p):
            return np.array([times[p]])

        def position(p):
            return directions.get(spatial.direction_map[p], directions.get(p))

        def lookup(left, right, t, s):
            x, y = self._lookup_positions(cache, "C_value", position(left), position(right))
            kernel = native_covariance(cache) if self.rates else None
            return (covariance_batch(self, kernel, x, t, y, s) if kernel else
                    np.array(cache.C_value(x, t[0], y, s[0]), copy=True)[None, ...])

        if self.replay_rates and native_covariance(cache):
            def native(left, right, t, s):
                x, y = self._lookup_positions(cache, "C_value", position(left), position(right))
                return covariance_batch(self, native_covariance(cache), x, t, y, s)
            lookup.native = native

        values = self._contract_at(_FixedResponse(cache), time_of, np.array([measure]), lookup,
                                   None, " (marked scalar sample)", None, coupling_array)
        return float(values[0])


def evaluate_marked(expansion, propagators, **options):
    """Use the requested integration rule, with guarded products in each worker."""
    from .moment_polynomial import _powers

    orders, _, tasks = expansion._selection(options.get("orders"), None, "System.sensitivity")
    factors = expansion.system.build_coupling_values()
    extremes = static_extremes(factors, max(orders))
    comp = _component_tuple(options.get("component_pair"), expansion.observable_repr,
                            expansion.system._observable_components, "System.sensitivity")
    pins = _component_indices(comp, expansion.observable_repr)
    guarded = []
    fixed_gl = (options["method"] == "gauss_legendre" and options["n_gauss"] != "auto"
                and not options.get("gl_error"))
    rates = (close_response(propagators.cache, expansion, options)
             if options["method"] != "exact" else ())
    replay = (native_rates(propagators.cache)
              if options["method"] != "exact" and not rates else ())
    for _, _, _, term in tasks:
        need_exact = bool(rates) or options["method"] == "exact" or bool(extremes.intersection(_powers(term.coupling_sum)))
        original = bind_original_factors(term, factors, pins, need_exact)
        need_exact = need_exact or ill_conditioned_static(original, factors)
        guarded.append(_MarkedIntegral(**_as_base(original), raw_factors=factors,
                                       exact_factors=need_exact, fixed_gl=fixed_gl, rates=rates,
                                       replay_rates=replay,
                                       coupling_chunk=options.get("qmc_coupling_chunk_size")))
    prepared = _PreparedSweepPoint(tasks, factors, tuple(guarded),
                                   tuple(count_cross_group_c(t[3]) for t in tasks))
    try:
        return expansion.evaluate(propagators, _prepared=prepared, **options)
    except OverflowError as exc:
        if not left_float_range(exc):
            raise
        # An infinite binary64 sample of a growing mode has no exact value.
        raise ValueError("marked integral exceeds finite floating-point range") from exc

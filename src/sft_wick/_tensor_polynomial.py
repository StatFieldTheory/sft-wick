"""Integrate static tensor-coordinate polynomials on unlabelled Wick topologies."""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import combinations_with_replacement, islice, product

import numpy as np

from ._core.coupling import _eval_symbolic, _resolve_index
from ._core.expressions import Product, Rational, Sum, Symbol
from .evaluate import DiagramIntegrand
from ._indexed_coupling import _mul, _parts, _products, _project
from .workflow.expansion import (
    _component_indices,
    _component_tuple,
)


@dataclass(frozen=True)
class _ComponentMeasure(DiagramIntegrand):
    """Integrate the propagator weight of each assignment on the same GL block."""

    assignments: tuple = ()
    measure: np.ndarray = field(default_factory=lambda: np.empty(0))

    def _values_at(
        self, cache, time_of, jacobians, lookup_C, leg_x, *, tag, reality=None
    ):
        # One bounded row per pinned assignment. All rows use the same node
        # times and the same propagation matrices, including matrix-valued R.
        count = len(jacobians)
        r_product, r_batches = self._r_batches(cache, time_of, count)
        c_batches = [
            (lookup_C(left, right, time_of(left), time_of(right)), i, j)
            for left, right, i, j in self.spatial.c_propagators
        ]
        rows = np.zeros((len(self.assignments), count))
        for i, index_map in enumerate(self.assignments):
            r = self._r_factor(r_product, r_batches, index_map)
            if r is not None:
                c = self._c_product(c_batches, index_map, count)
                rows[i] = np.where(jacobians > 0, r * c * jacobians, 0)
        return rows

    def _sum_weighted_nodes(self, weighted):
        self.measure[:] += np.sum(weighted, axis=1)
        # The vector has consumed this block. The scalar total is unused.
        return 0.0

    def _evaluate_zero_dimensional(
        self, lambda_f, cache, *, direction=0, positions=None, external_times=None
    ):
        # Fixed-time observables also work with scalar-only user caches. Let
        # the ordinary scalar reader handle delays, aliases and position guards.
        term = replace(self.diagram_term, summation_indices=(), n_external_response=0)
        for i, indices in enumerate(self.assignments):
            unit = DiagramIntegrand(term, self.spatial, np.array(1.0), indices)
            self.measure[i] += unit._evaluate_zero_dimensional(
                lambda_f,
                cache,
                direction=direction,
                positions=positions,
                external_times=external_times,
            )
        return 0.0


def _coefficients_at(term, factors, indices, values, axes, unit_values, amplitude_powers):
    """The physical coefficient of each power at fixed propagator components."""
    inner = term.coupling_only_indices
    rational = term.rational_prefactor
    pref = Fraction(rational.numerator, rational.denominator)
    phase = term.response_phase_factor() * term.observable_phase_factor()
    base = _mul((pref, 0), _parts(phase))
    totals = {}
    for components in product(*(range(dim) for _, dim in inner)):
        idx_map = {**indices, **dict(zip((name for name, _ in inner), components))}
        for monomial in factors:
            weight = base
            powers = list(amplitude_powers)
            for factor in monomial:
                if isinstance(factor, Symbol):
                    idx = tuple(_resolve_index(i, idx_map) for i in factor.indices)
                    axis = axes.get((factor.name, idx))
                    if axis is None:
                        raw = values[factor.name][idx]
                    else:
                        powers[axis] += 1
                        raw = unit_values[factor.name][idx]
                    if raw == 0:
                        break
                    part = _parts(raw)
                elif isinstance(factor, Rational):
                    part = Fraction(factor.numerator, factor.denominator), 0
                else:
                    part = _parts(_eval_symbolic(factor, values, idx_map))
                weight = _mul(weight, part)
            else:
                key = tuple(powers)
                real, imag = totals.get(key, (0, 0))
                totals[key] = real + weight[0], imag + weight[1]
    return {powers: _project(*weight) for powers, weight in totals.items()}


def _component_basis(axes, values, unit_values):
    """Exact additive basis of each selected tensor for time-dependent diagrams."""
    basis = defaultdict(list)
    kernels = dict(values)
    remainders = {}
    for (name, idx), axis in axes.items():
        if name not in remainders:
            remainders[name] = values[name].copy()
        remainders[name][idx] = 0
        symbol = f"{name}@component{axis}"
        while symbol in kernels:
            symbol += "_"
        unit = np.zeros_like(values[name])
        unit[idx] = unit_values[name][idx]
        kernels[symbol] = unit
        basis[name].append((symbol, axis))
    for name, remainder in remainders.items():
        if np.any(remainder):
            basis[name].append((name, None))
            kernels[name] = remainder
    return basis, kernels


def _coefficient_products(monomial, basis, remaining, chosen):
    """Distribute just one requested power among the ordered factors."""
    i = len(chosen)
    if i == len(monomial):
        if not any(remaining):
            yield Product(chosen)
        return
    factor = monomial[i]
    if not isinstance(factor, Symbol) or factor.name not in basis:
        yield from _coefficient_products(monomial, basis, remaining, (*chosen, factor))
        return
    for name, axis in basis[factor.name]:
        if axis is not None:
            if remaining[axis] == 0:
                continue
            remaining[axis] -= 1
        yield from _coefficient_products(
            monomial, basis, remaining, (*chosen, replace(factor, name=name))
        )
        if axis is not None:
            remaining[axis] += 1


def _coupling_terms(term, factors, counts, basis, amplitude_powers):
    """Integrate one coefficient at a time on the original callable legs."""
    # Every monomial of a topology has the same vertex counts. Retain one
    # coefficient's symbol occurrences in memory, independent of the number
    # of other output coefficients.
    selections = [
        combinations_with_replacement([axis for _, axis in choices], counts[name])
        for name, choices in basis.items() if counts[name]
    ]
    for groups in product(*selections):
        required = [0] * len(amplitude_powers)
        for group in groups:
            for axis in group:
                if axis is not None:
                    required[axis] += 1
        powers = tuple(a + b for a, b in zip(amplitude_powers, required))
        terms = [product_term for monomial in factors
                 for product_term in _coefficient_products(monomial, basis, required, ())]
        yield powers, replace(term, coupling_sum=Sum(terms))


def static_tensor_coefficients(expansion, propagators, parameters, options, *, channel_caches=()):
    """Keep the Wick topology fixed while extracting bare tensor coefficients.

    Static vertex factors can be pulled outside the time integral for each
    assignment of the propagator indices. If a diagram contains a callable,
    expand only its selected static coupling factors and integrate each
    coefficient with the ordinary time-dependent coupling evaluator.
    """
    from ._covariance_polynomial import add_coefficient, channel_integrals
    from ._indexed_coupling import bind_original_factors, static_extremes
    from ._pointwise_ou import keep_binary64_modes, native_rates
    from .moment_polynomial import _powers

    system = expansion.system
    values = system.build_coupling_values()
    extreme = static_extremes(values, max(expansion.orders))
    axes = {(target[0], target[1:]): n for n, target in enumerate(parameters.values())
            if isinstance(target, tuple)}
    amplitudes = {target: n for n, target in enumerate(parameters.values()) if isinstance(target, str)}
    names = {name for name, _ in axes}
    unit_values = {
        v.name: replace(v, coupling=np.ones_like(v.coupling)).msr_coupling
        for v in system.vertices
        if v.name in names
    }
    dynamic = {name for name, value in values.items() if callable(value)}
    if dynamic or extreme:
        basis, kernels = _component_basis(axes, values, unit_values)
    pair = _component_tuple(
        options["component_pair"],
        expansion.observable_repr,
        system._observable_components,
        "MomentPolynomial.from_system",
    )
    fixed = _component_indices(pair, expansion.observable_repr)
    out = {}
    _, _, tasks = expansion._selection(None, None, "MomentPolynomial.from_system")
    if not tasks:
        expansion.evaluate(propagators, **options)

    def integrals(task, values, integrand, exact=False, unrounded=False):
        yield from channel_integrals(
            expansion, task, values, integrand, propagators, options, channel_caches,
            exact_factors=exact, unrounded=unrounded,
        )

    for task in tasks:
        order, _, _, term = task
        factors = tuple(_products(term.coupling_sum))
        counts = _powers(term.coupling_sum)
        amplitude_powers = [0] * len(parameters)
        for name, axis in amplitudes.items():
            amplitude_powers[axis] = counts[name]
        exact = bool(extreme.intersection(counts))
        if exact or dynamic.intersection(counts):
            for powers, coefficient in _coupling_terms(term, factors, counts, basis, amplitude_powers):
                integrand = bind_original_factors(coefficient, kernels, fixed, exact)
                for channel, integral in integrals((*task[:3], coefficient), kernels, integrand, exact):
                    add_coefficient(out, (order, powers, channel), integral)
            continue
        prop_idx = term.propagator_indices
        labels = tuple(name for name, _ in prop_idx)
        spatial = term.analyze_spatial()

        def measured(unrounded):
            # Signed sum and largest summand of every coefficient of this topology.
            sums, largest = defaultdict(Fraction), defaultdict(Fraction)
            pairs = defaultdict(lambda: defaultdict(int))
            assignments = product(*(range(dim) for _, dim in prop_idx))
            while batch := tuple(islice(assignments, 128)):
                pins = tuple(
                    {**fixed, **dict(zip(labels, assignment))} for assignment in batch
                )
                rows = [(pin, _coefficients_at(term, factors, pin, values, axes, unit_values,
                                               amplitude_powers)) for pin in pins]
                active = [(pin, row) for pin, row in rows if any(row.values())]
                # An empty batch still follows the normal integration admission,
                # including the external-time and propagator checks.
                pins = tuple(pin for pin, _ in active)
                coefficients = tuple(row for _, row in active)
                geometry = _ComponentMeasure(
                    term, spatial, np.array(1.0), fixed, assignments=pins, measure=np.zeros(len(pins)),
                )
                for channel, volumes in integrals(task, values, geometry, unrounded=unrounded):
                    if isinstance(volumes, np.ndarray) and not np.isfinite(volumes).all():
                        raise ValueError("nonfinite integrated propagator weight in tensor polynomial")
                    for volume, row in zip(volumes, coefficients):
                        for powers, physical in row.items():
                            if not physical or not volume:
                                continue
                            key = order, powers, channel
                            contribution = Fraction(physical) * Fraction(volume)
                            sums[key] += contribution
                            largest[key] = max(largest[key], abs(contribution))
                            pairs[key][abs(contribution)] += 1 if contribution > 0 else -1
            # A sum whose summands pair off with opposite signs is zero by symmetry.
            paired = {key for key, counts in pairs.items() if not any(counts.values())}
            return sums, largest, paired

        sums, largest, paired = measured(False)
        # A signed sum over assignments can cancel the rounded measures of clustered
        # native modes, down to an exact zero. Integrate them again before rounding.
        cancelling = [key for key, total in sums.items()
                      if abs(total) < largest[key] / 256 and key not in paired]
        if cancelling and native_rates(propagators.cache):
            try:
                exact = measured(True)[0]
            except ValueError:  # a mode outside the high-precision range
                keep_binary64_modes()
                exact = sums
            sums.update((key, exact[key]) for key in cancelling)
        for key, total in sums.items():
            add_coefficient(out, key, total)
    return out

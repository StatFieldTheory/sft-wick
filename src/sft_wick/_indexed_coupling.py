"""Range-safe physical coupling sums from individual indexed Wick factors."""

from dataclasses import fields
from fractions import Fraction
from functools import wraps
from itertools import product

import numpy as np

from ._core.coupling import _eval_symbolic, _resolve_index
from ._core.expressions import Product, Rational, Sum, Symbol
from ._core.reality import _real_or_raise
from ._coupling_samples import sample_coupling
from .evaluate import DiagramIntegrand, DynamicCouplingPromise


def _products(expr):
    """Distribute the collected coupling sum, preserving its multiplicities."""
    if isinstance(expr, Sum):
        for term in expr.terms:
            yield from _products(term)
    elif isinstance(expr, Product):
        for terms in product(*map(_products, expr.factors)):
            yield tuple(factor for term in terms for factor in term)
    else:
        yield (expr,)


class CancellingSum(FloatingPointError):
    """A signed component sum whose largest summand dwarfs the result."""


class ExtremeCoupling(ArithmeticError):
    """An indexed factor needs exponents beyond the native coupling product."""


def extreme_tensor(value, order):
    # Checking every nonzero entry only selects an arithmetic backend.  The
    # actual arithmetic keeps the units of each selected entry independent.
    limit = max(1, min(256, 800 // max(1, order)))
    a = np.asarray(value)
    for part in ((a.real, a.imag) if np.iscomplexobj(a) else (a,)):
        mag = np.abs(part)
        if np.any(mag > 2.**limit) or np.any((mag > 0) & (mag < 2.**-limit)):
            return True
    return False


def static_extremes(values, order):
    return {name for name, value in values.items()
            if not callable(value) and extreme_tensor(value, order)}


def _has_sum(expr):
    if isinstance(expr, Sum):
        return len(expr.terms) > 1 or any(_has_sum(term) for term in expr.terms)
    return isinstance(expr, Product) and any(_has_sum(factor) for factor in expr.factors)


def _check_inner_sum(term, values, raw, pins, count=None):
    """Bound cancellation before the inner indices disappear into a coefficient.

    Collected Wick monomials have the same vertex multiset and positive
    multiplicities. Replacing each original component by its modulus hence
    gives the sum of magnitudes for each surviving assignment.
    """
    if not any(dim > 1 for _, dim in term.coupling_only_indices) and not _has_sum(term.coupling_sum):
        return
    positive = {name: np.abs(value) for name, value in values.items() if not callable(value)}
    if count is None:
        bound = term.evaluate_coupling(positive, pins)
    else:
        bound = term.evaluate_coupling_batched(positive, n_samples=count, fixed_indices=pins)
    if np.any(np.abs(raw) < np.ldexp(np.abs(bound), -12)):
        raise FloatingPointError("ill-conditioned sum over internal vertex indices")


def checked_samples(promise, sampled, count):
    """Contract the samples once and check the condition of hidden component sums."""
    raw = DynamicCouplingPromise._contract_samples(promise, sampled, count)
    _check_inner_sum(promise.diagram_term, {**promise.static_values, **sampled}, raw,
                     promise.fixed_indices, count)
    return raw


def ill_conditioned_static(integrand, values):
    if integrand.dynamic_coupling is not None:
        return False
    try:
        _check_inner_sum(integrand.diagram_term, values, integrand.coupling_array,
                         integrand.fixed_indices)
    except FloatingPointError:
        return True
    return False


class _CheckedPromise(DynamicCouplingPromise):
    _contract_samples = checked_samples


def checked_promise(promise, order):
    def guard(fn):
        @wraps(fn)
        def guarded(*args):
            result = fn(*args)
            if extreme_tensor(result, order):
                raise ExtremeCoupling
            return result
        # Callable objects may expose this flag as a class attribute.
        guarded.vectorized = getattr(fn, "vectorized", False)
        if hasattr(fn, "has_coincident_time_kinks"):
            guarded.has_coincident_time_kinks = fn.has_coincident_time_kinks
        return guarded

    args = {f.name: getattr(promise, f.name) for f in fields(promise)}
    args["dynamic_values"] = {name: guard(fn) for name, fn in promise.dynamic_values.items()}
    return _CheckedPromise(**args)


def bind_original_factors(term, values, pins, exact):
    """Preserve the expression when its eager static product cannot fit."""
    from .moment_polynomial import _powers
    if exact and not any(callable(values[name]) for name in _powers(term.coupling_sum)):
        return DiagramIntegrand(term, term.analyze_spatial(), np.array(0.), pins)
    return term.build_integrand(values, pins)


_as_fraction = np.frompyfunc(Fraction.from_float, 1, 1)


def _parts(raw):
    array = np.asarray(raw)
    if array.ndim == 0:
        return Fraction.from_float(float(array.real)), Fraction.from_float(float(array.imag))
    return _as_fraction(array.real), _as_fraction(array.imag)


def _mul(z, w):
    a, b = z
    c, d = w
    return a*c - b*d, a*d + b*c


def _project(real, imag):
    if imag:
        scale = max(abs(real), abs(imag))
        _real_or_raise(complex(float(real/scale), float(imag/scale)), 0)
    return real


def _indexed_parts(term, values, sampled, pins, parts, symbol_parts=None):
    """Exact real and imaginary components before the caller's reality policy."""
    rational = term.rational_prefactor
    pref = Fraction(rational.numerator, rational.denominator)
    phase = term.response_phase_factor() * term.observable_phase_factor()
    base = _mul((pref, 0), parts(phase))
    total_re, total_im = 0, 0
    inner = term.coupling_only_indices
    for components in product(*(range(dim) for _, dim in inner)):
        indices = {**pins, **dict(zip((name for name, _ in inner), components))}
        for factors in _products(term.coupling_sum):
            current = base
            for factor in factors:
                if isinstance(factor, Symbol):
                    idx = tuple(_resolve_index(i, indices) for i in factor.indices)
                    if factor.name in sampled:
                        tensor = sampled[factor.name]
                        selected = tensor[(slice(None), *idx)]
                        raw = selected.reshape(len(selected))
                    else:
                        selected = np.asarray(values[factor.name])[idx]
                        raw = np.asarray(selected).item()
                    z = (symbol_parts or parts)(raw)
                elif isinstance(factor, Rational):
                    z = Fraction(factor.numerator, factor.denominator), 0
                else:
                    z = parts(_eval_symbolic(factor, values, indices))
                current = _mul(current, z)
            total_re, total_im = total_re + current[0], total_im + current[1]
    return total_re, total_im


def indexed_weight(term, values, sampled, pins):
    """Apply the physical MSR phase to the full sum before rounding any product."""
    total_re, total_im = _indexed_parts(term, values, sampled, pins, _parts)
    if np.ndim(total_re):
        return np.frompyfunc(_project, 2, 1)(total_re, total_im)
    return _project(total_re, total_im)


def sample_occurrences(promise, label_t, label_x):
    """Use exactly the ordered legs and callback convention of the bound promise."""
    sampled = {}
    for name, fn in promise.dynamic_values.items():
        legs = promise.spatial_args_by_name[name]
        positions = np.stack([np.asarray(label_x[p], dtype=float) for p in legs])
        times = np.stack([np.asarray(label_t[p], dtype=float) for p in legs])
        sampled[name] = sample_coupling(name, fn, positions, times)
    return sampled


class GuardedContraction(DiagramIntegrand):
    """Replay ill-conditioned component contractions with their original factors."""

    def _fold_assignments(self, coefficient, c_batches, r_product, r_batches, memos,
                          jacobians=None):
        # A signed component sum may lose its entire residual without a
        # floating-point exception. When its largest summand dwarfs the
        # result, repeat the contraction with the original exact binary inputs.
        indices = self.diagram_term.propagator_indices
        values = np.zeros(len(r_product))
        largest = np.zeros_like(values)
        r_memo, c_memo = memos
        for components in np.ndindex(*(dim for _, dim in indices)):
            weight = coefficient(components)
            if weight is None:
                continue
            pins = {**self.fixed_indices,
                    **dict(zip((name for name, _ in indices), components))}
            r = self._r_factor(r_product, r_batches, pins, _trace_memo=r_memo)
            if r is None:
                continue
            c = self._c_product(c_batches, pins, len(values), _reduction_memo=c_memo)
            term = weight * r * c
            if jacobians is not None:
                term = term * jacobians
            np.maximum(largest, np.abs(term), out=largest)
            values += term
        if np.any(np.abs(values) < np.ldexp(largest, -12)):
            raise CancellingSum("ill-conditioned component contraction")
        return values

"""Certified arithmetic on the finite-start OU evaluator's causal term tables."""

from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import factorial, inf, isfinite, prod
from numbers import Integral

import numpy as np
from flint import arb, ctx

from ._ball_result import RATIONAL_BASIS, as_ball

from ._core.exp_sum import _pole_paths
from ._core.expressions import ImaginaryUnit, KroneckerDelta, Rational, Symbol
from ._core.indices import literal_component
from ._core.ou import (
    _component_pairs,
    _expand_time_monomials,
    _time_factors,
    require_exact_covariance,
)
from ._core.response import _StaticIsoR, _StaticMatR
from ._core.spatial import _external_positions
from ._indexed_coupling import _indexed_parts, _products
from .evaluate import DiagramIntegrand, PropagatorCache
from .workflow.specs import (
    DiagonalA,
    ExponentialSpatial,
    ExponentialTemporal,
    GaussianSpatial,
    SeparableTranslation,
)


@lru_cache(maxsize=8192)
def _exp_difference(nodes, precision):
    """Confluent divided difference of exp at sorted *exact* rational nodes.

    A nonzero gap can be arbitrarily small. Arb then reports the loss of
    precision in the subtraction. Identical nodes use the exact derivative.
    The precision in the cache key prevents a later high-precision caller
    from inheriting an earlier wide enclosure.
    """
    gap = nodes[-1] - nodes[0]
    if not gap:
        return as_ball(nodes[0]).exp() / factorial(len(nodes) - 1)
    return (
        _exp_difference(nodes[1:], precision) - _exp_difference(nodes[:-1], precision)
    ) / as_ball(gap)


@lru_cache(maxsize=8192)
def _block(width, rates, powers, masks, precision):
    """Integrate a single exponential monomial over the time partial order."""
    # Each path through the ideals appends a Laplace pole. Inversion at the
    # physical panel width gives the exponential divided difference at w*p.
    total = arb(0)
    for poles, multiplicity in _pole_paths(rates, powers, masks, RATIONAL_BASIS):
        total += multiplicity * _exp_difference(
            tuple(p * width for p in poles), precision
        )
    return total * as_ball(width ** (len(rates) + sum(powers)))


@lru_cache(maxsize=512)
def _temporal_exact(bounds, count, strict, r_edges, c_edges, precision):
    total = arb(0)
    for factors in _time_factors(
        bounds, count, strict, r_edges, c_edges, RATIONAL_BASIS
    ):
        # All coordinates are physical here, so no extra horizon scaling is
        # needed for the constant powers produced by coordinate translation.
        for weight, offset, _, blocks in _expand_time_monomials(*factors, sum):
            term = as_ball(weight) * as_ball(offset).exp()
            for block in blocks:
                term *= _block(*block, precision)
            total += term
    return total


def _native_model(cache):
    if type(cache) is not PropagatorCache or any(
        name in vars(cache)
        for name in (
            "C_at_batch",
            "C_value",
            "C_diagonal",
            "R_time",
            "R_matrix_batch",
            "R_time_batch",
            "R_product",
            "_causal_R",
        )
    ):
        raise ValueError("Arb requires a native, unmodified propagator cache")
    model = cache.model
    cov = cache.c_value_fn
    require_exact_covariance(
        cov, cache._closed_form_only, initial_covariance=model.c_initial
    )
    response = model.R_time
    if type(response) is _StaticIsoR:
        rates = (response.gamma,) * len(cov.gamma)
    elif type(response) is _StaticMatR:
        rates = tuple(response.gamma_arr)
    else:
        raise ValueError("Arb requires a built-in static diagonal response")
    if rates != cov.gamma or len(rates) != model.n_components:
        raise ValueError(
            "Arb requires matching response and covariance component rates"
        )
    if model.iso_R and len(set(rates)) != 1:
        raise ValueError("an isotropic Arb response requires identical rates")
    if (
        model.diag_C
        and cov.sigma2 is not None
        and any(
            i != j and value
            for i, row in enumerate(cov.sigma2)
            for j, value in enumerate(row)
        )
    ):
        raise ValueError(
            "a diagonal Arb covariance requires a diagonal white-noise tensor"
        )
    if cov.sigma2 is not None and any(
        value != cov.sigma2[j][i]
        for i, row in enumerate(cov.sigma2)
        for j, value in enumerate(row)
    ):
        raise ValueError("Arb requires an exactly symmetric white-noise covariance")
    if cov.lam and type(cov.spatial) not in (ExponentialSpatial, GaussianSpatial):
        raise ValueError(
            "Arb requires a built-in exponential or Gaussian spatial factor"
        )
    return cov, tuple(map(Fraction, rates))


def _kernel_width(value):
    return inf if value == inf else _rational(value)


def _same_spatial_kernel(supplied, cached):
    return type(supplied) is type(cached) and (
        _kernel_width(supplied.sigma_x) == _kernel_width(cached.sigma_x)
    )


def require_source_parameters(system, cov, rates):
    """A certificate for a System must detect changes made when building its cache."""
    noise = system.noise.kappa2
    if (
        type(system.linear) is not DiagonalA
        or callable(system.linear.gamma)
        or system.explicit_R is not None
        or type(noise) is not SeparableTranslation
        or type(noise.temporal) is not ExponentialTemporal
    ):
        raise ValueError("certified moments require a static diagonal OU system")
    raw_rates = tuple(
        map(_rational, np.asarray(system.linear.gamma, dtype=object).flat)
    )
    if len(raw_rates) == 1:
        raw_rates *= len(rates)
    temporal = noise.temporal

    if (
        raw_rates != rates
        or _rational(temporal.lam) != _rational(cov.lam)
        or _kernel_width(temporal.sigma_t) != _kernel_width(cov.sigma_t)
        or _rational(system.t_min) != _rational(cov.t_min)
        or (cov.lam and not _same_spatial_kernel(noise.spatial, cov.spatial))
    ):
        raise ValueError(
            "propagator parameters must exactly represent the supplied OU model"
        )
    white = system.noise.sigma2
    if (white is None) != (cov.sigma2 is None):
        raise ValueError("white covariance differs between system and cache")
    if white is not None:
        raw = np.asarray(white.amplitude, dtype=object)
        for i, row in enumerate(cov.sigma2):
            for j, lowered in enumerate(row):
                supplied = raw[i, j] if raw.ndim else (raw.item() if i == j else 0)
                if _rational(supplied) != _rational(lowered):
                    raise ValueError(
                        "white covariance must be exactly represented in the cache"
                    )


def _time_domain(integrand, lower, final, integrate_over, external_times):
    for value in (lower, final, *(external_times or {}).values()):
        if not isfinite(value) or _rational(value) != Fraction(float(value)):
            raise ValueError(
                "Arb time coordinates must be representable as finite binary64"
            )
    swept, fixed, ceiling = integrand._split_externals(
        integrate_over, final, external_times
    )
    if integrand.spatial.time_lags:
        raise ValueError("Arb does not support fixed delay vertices")
    origin = Fraction(lower)
    ends = {k: Fraction(v) - origin for k, v in fixed.items()}
    stop = Fraction(ceiling) - origin
    sweep_end = Fraction(final) - origin
    zero = Fraction(0)
    bounds = tuple(
        sorted({zero, stop, *ends.values(), *([sweep_end] if swept else [])})
    )
    free = (*integrand.spatial.time_integration_vars, *swept)
    times = {k: i for i, k in enumerate(free)}
    times.update({k: ~bounds.index(v) for k, v in ends.items()})
    for name, representative in integrand.spatial.equal_time_aliases:
        times[name] = times[representative]
    strict = {(times[a], times[b]) for a, b in integrand.spatial.time_orderings}
    strict.update((~bounds.index(zero), i) for i in range(len(free)))
    strict.update((i, ~bounds.index(stop)) for i in range(len(free)))
    strict.update((times[k], ~bounds.index(sweep_end)) for k in swept)
    return bounds, len(free), tuple(sorted(strict)), times


def _rational(value):
    if isinstance(value, Integral):
        return Fraction(int(value))
    if isinstance(value, (float, np.floating, Fraction)):
        # A Fraction constructed from a NumPy integer can retain that dtype.
        numerator, denominator = value.as_integer_ratio()
        return Fraction(int(numerator), int(denominator))
    raise TypeError(
        "Arb expects integer or real binary input coordinates and tensor entries"
    )


def _rational_position(value):
    # Object dtype preserves integer and floating entries until each is lifted.
    position = np.asarray(value, dtype=object)
    return np.array([_rational(x) for x in position.flat], dtype=object).reshape(
        position.shape
    )


def _scalar_parts(value):
    return _rational(value.real), _rational(value.imag)


def _local_parts(value):
    """Apply the local vertex's -i phase after lifting the original entries."""
    real, imag = _scalar_parts(value)
    return imag, -real


def require_isotropic_covariance(cov, rates):
    white = cov.sigma2
    if len(set(rates)) != 1 or (
        white is not None
        and any(
            white[i][j] != (white[0][0] if i == j else 0)
            for i in range(len(rates))
            for j in range(len(rates))
        )
    ):
        raise ValueError(
            "index-free Arb covariance requires a scalar covariance matrix"
        )


def _check_components(term, pins, n):
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) or not 0 <= v < n
           for v in pins.values()):
        raise ValueError(
            "Arb fixed component indices must be integers in the field range"
        )
    if any(not 1 <= size <= n for _, size in term.summation_indices):
        raise ValueError("Arb summation dimension exceeds the field dimension")
    labels = {
        v for line in term.propagators for v in (line.index_left, line.index_right)
    }
    for monomial in _products(term.coupling_sum):
        for leaf in monomial:
            if isinstance(leaf, Symbol):
                labels.update(leaf.indices)
            elif isinstance(leaf, KroneckerDelta):
                labels.update((leaf.index1, leaf.index2))
            elif not isinstance(leaf, (Rational, ImaginaryUnit)):
                raise TypeError(
                    f"Arb cannot certify coupling factor {type(leaf).__name__}"
                )
    for label in labels - {None} - pins.keys():
        component = literal_component(label)
        if component is not None and not 0 <= component < n:
            raise ValueError("Arb literal component index exceeds the field dimension")


def _spatial_amplitude(covariance, left, right):
    if not covariance.lam:
        return arb(0)
    a, b = np.broadcast_arrays(left, right)
    if a.ndim > 1:
        raise ValueError("Arb positions must be scalars or vectors")
    width = _kernel_width(covariance.spatial.sigma_x)
    if width == inf:
        return as_ball(Fraction(covariance.lam))
    square = sum((x - y) ** 2 for x, y in zip(a.flat, b.flat))
    square_scaled = square / width**2
    if type(covariance.spatial) is ExponentialSpatial:
        exponent = -as_ball(square_scaled).sqrt()
    else:
        exponent = as_ball(-square_scaled / 2)
    return as_ball(Fraction(covariance.lam)) * exponent.exp()


def _covariance_choices(geometry, pins, resolve, model, cov, rates):
    choices = []
    freq = Fraction(0) if cov.sigma_t == inf else 1 / _rational(cov.sigma_t)
    white = cov.sigma2
    for left, right, il, ir, amplitude in geometry:
        if il is None and ir is None:
            entries = ((0, 0),)
        else:
            entries = _component_pairs(resolve(il, pins), resolve(ir, pins), len(rates))
        line = []
        for a, b in entries:
            common = (left, right, rates[a], rates[b], freq)
            # Keep transcendental spatial factors outside the rational term
            # table, including for an edge with both white and colored noise.
            if a == b and cov.lam:
                line.append((amplitude, (*common, Fraction(1), Fraction(0))))
            if white is not None and white[a][b] and (not model.diag_C or a == b):
                line.append((arb(1), (*common, Fraction(0), Fraction(white[a][b]))))
        choices.append(line)
    return choices


def diagram_ball(
    term,
    coupling_values,
    fixed_indices,
    cache,
    *,
    positions,
    t_final,
    t_min,
    external_times=None,
    integrate_over=None,
    n_gauss=None,
    bare_local=False,
):
    """Enclose one finite OU diagram, with each supplied MSR tensor entry fixed.

    The finite binary inputs are lifted before subtraction, reciprocation
    and multiplication. Rates, coupling sums, covariance-basis coefficients
    and causal panel geometry stay rational until transcendental evaluation.
    """
    cov, rates = _native_model(cache)
    if any(
        line.kind == "C" and line.index_left is None and line.index_right is None
        for line in term.propagators
    ):
        require_isotropic_covariance(cov, rates)
    if any(callable(value) for value in coupling_values.values()):
        raise ValueError("Arb requires static coupling tensors")
    coupling_values = {
        name: np.asarray(value, dtype=object) for name, value in coupling_values.items()
    }
    _check_components(term, fixed_indices, len(rates))
    integral = DiagramIntegrand(
        term, term.analyze_spatial(), np.array(0.0), fixed_indices
    )
    # Compare and subtract the same exact coordinates. NumPy mixed scalar
    # equality can otherwise round an integer even inside an object array.
    positions = {
        name: _rational_position(x)
        for name, x in _external_positions(integral.spatial, positions).items()
    }
    default_position = Fraction(0)
    lower = integral._admit(cache, t_min, positions, default_position)
    if lower != cov.t_min:
        raise ValueError("Arb requires matching covariance and integration origins")
    bounds, count, strict, times = _time_domain(
        integral, lower, t_final, integrate_over, external_times
    )
    if any(a == b for a, b in strict):
        return arb(0)

    groups = integral._resolve_group_x(integral.spatial, positions, default_position)
    geometry = [
        (times[left], times[right], il, ir, _spatial_amplitude(cov, xl, xr))
        for (left, right, il, ir), (xl, xr) in zip(
            integral.spatial.c_propagators, integral._c_position_pairs(groups)
        )
    ]
    indices = term.propagator_indices
    scalar_response = cache.model.iso_R or len(rates) == 1
    total = arb(0)
    for components in np.ndindex(*(dim for _, dim in indices)):
        pins = {**fixed_indices, **dict(zip((name for name, _ in indices), components))}
        weight, imag = _indexed_parts(
            term,
            coupling_values,
            {},
            pins,
            _scalar_parts,
            _local_parts if bare_local else _scalar_parts,
        )
        if imag:
            raise ValueError("Arb requires an exactly real physical MSR coefficient")
        if not weight:
            continue
        response = []
        for line in integral._kept_r_propagator_objects():
            a = integral._resolve_component(line.index_left, pins)
            b = integral._resolve_component(line.index_right, pins)
            if not scalar_response and a != b:
                break
            rate = rates[0 if scalar_response else a]
            response.append((times[line.spatial_right], times[line.spatial_left], rate))
        else:
            choices = _covariance_choices(
                geometry, pins, integral._resolve_component, cache.model, cov, rates
            )
            for selected in product(*choices):
                edges = tuple(edge for _, edge in selected)
                args = (bounds, count, strict, tuple(response), edges)
                if n_gauss is None:
                    value = _temporal_exact(*args, ctx.prec)
                else:
                    from ._ball_gl import temporal_gl

                    value = temporal_gl(*args, n_gauss)
                total += (
                    as_ball(weight)
                    * prod(amplitude for amplitude, _ in selected)
                    * value
                )
    return total

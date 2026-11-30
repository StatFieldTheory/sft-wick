"""Execute a fixed WickIR quadrature plan with native JAX propagators."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple, TYPE_CHECKING

import numpy as np

from .._core.causal_times import _causal_times
from .._core.closed_forms import ClosedFormC
from .._core.direct import ClosedFormPropagators
from .._core.gauss_legendre import (
    _gauss_legendre_unit_rule, _gl_tensor_blocks, _sum_gl_block_totals,
)
from .._core.reality import _finite_or_raise, _real_or_raise
from .._core.response import _StaticIsoR, _StaticMatR
from ..evaluate import PropagatorCache
from ..workflow.specs import ExponentialSpatial, GaussianSpatial
from ._ou import colored_covariance, spatial_envelope, white_covariance
from ._program import _require_x64, jax, jnp

if TYPE_CHECKING:
    from ..ext.wickir_gl import WickIRGLPlan

# The finite-start OU expressions include several powered scales and
# divided differences before contraction. Keep their input exponents inside
# a conservative binary64 range. The exposure and product checks below guard
# separately against small decays and products of otherwise normal factors.
_INPUT_SCALE_EXPONENT = 128
# Reserve 64 bits below the response or envelope, and 122 bits around
# checked multiplicative contributions, for subsequent signed reductions.
_MAX_EXPONENTIAL_DEPTH = (1022 - 64) * np.log(2.0)
_TERM_SCALE_EXPONENT = 900
_RANGE_ERROR = "XLA WickIR GL numeric range exceeded; use the NumPy GL evaluator"


class _Parameters(NamedTuple):
    gamma: np.ndarray
    lam: float
    sigma_t: float
    sigma_x: float
    S: np.ndarray
    t_min: float


class _Contraction(NamedTuple):
    r_clocks: np.ndarray
    c_clocks: np.ndarray
    distances: np.ndarray
    routes: np.ndarray
    coefficients: np.ndarray


def _normal_or_zero(value):
    magnitude = np.abs(value)
    return np.all(np.isfinite(magnitude) & ((magnitude == 0) | (magnitude >= np.finfo(float).tiny)))


def _ordinary_scale(value):
    magnitude = np.abs(value)
    low, high = 2.0**(-_INPUT_SCALE_EXPONENT), 2.0**_INPUT_SCALE_EXPONENT
    return np.all((magnitude == 0) | ((magnitude >= low) & (magnitude <= high)))


def _parameters(cache):
    if type(cache) not in (ClosedFormPropagators, PropagatorCache) or not cache._closed_form_only:
        raise ValueError("XLA WickIR GL requires a native direct closed-form propagator cache")
    covariance = cache.c_value_fn
    if type(covariance) is not ClosedFormC or covariance.temporal_kind != "exponential":
        raise ValueError("XLA WickIR GL requires the native exponential temporal covariance")
    spatial_type = type(covariance.spatial)
    if spatial_type not in (GaussianSpatial, ExponentialSpatial):
        raise ValueError("XLA WickIR GL requires a native Gaussian or exponential spatial envelope")
    model = cache.model
    if type(cache) is PropagatorCache and model.c_initial is not None:
        raise ValueError("Use ordered NumPy WickIR GL for propagated initial covariance")
    response = model.R_time
    gamma = np.asarray(covariance.gamma, dtype=float)
    count = model.n_components
    white = np.zeros((count, count)) if covariance.sigma2 is None else np.asarray(covariance.sigma2, dtype=float)
    if model.iso_R and type(response) is _StaticIsoR:
        response_rates = np.full(count, response.gamma)
    elif not model.iso_R and type(response) is _StaticMatR:
        response_rates = response.gamma_arr
    else:
        raise ValueError("XLA WickIR GL requires the native static diagonal response")
    if (
        gamma.shape != (count,) or count <= 0 or np.any(gamma < 0)
        or not np.array_equal(response_rates, gamma) or model.t_min != covariance.t_min
    ):
        raise ValueError("The native response and covariance must have matching rates and initial time")
    if white.shape != (count, count) or (
        model.diag_C and np.any(white != np.diag(np.diag(white)))
    ):
        raise ValueError("The white covariance matrix must match the model component layout")
    parameters = _Parameters(
        gamma, covariance.lam, covariance.sigma_t, covariance.spatial.sigma_x,
        white, covariance.t_min,
    )
    if (
        not all(_normal_or_zero(value) for value in parameters)
        or covariance.sigma_t <= 0 or covariance.spatial.sigma_x <= 0
    ):
        raise ValueError("XLA WickIR GL requires finite normal parameters or exact zero, with positive widths")
    if not all(_ordinary_scale(value) for value in parameters):
        raise ValueError(f"{_RANGE_ERROR} (analytic parameter scale)")
    return parameters, spatial_type is GaussianSpatial


def _is_isotropic(theta):
    white = theta.S
    return np.array_equal(white, white[0, 0] * np.eye(len(theta.gamma))) and (
        (theta.lam == 0 and white[0, 0] == 0) or np.all(theta.gamma == theta.gamma[0])
    )


def _index_pairs(integrand, plan, theta, clocks):
    spatial = integrand.spatial
    is_scalar_r = plan.cache.model.iso_R
    r_edges = integrand._kept_r_propagator_objects()
    c_edges = spatial.c_propagators
    if any(a is None and b is None for _, _, a, b in c_edges) and not _is_isotropic(theta):
        raise ValueError("An index-free C in XLA WickIR GL requires an isotropic covariance")
    positions = integrand._resolve_group_x(spatial, plan.positions, 0.0)
    position = {label: float(positions[name]) for label, name in spatial.direction_map.items()}
    r_keys = [(clocks[p.spatial_left], clocks[p.spatial_right]) for p in r_edges]
    c_keys = [(clocks[a], clocks[b], abs(position[a] - position[b])) for a, b, _, _ in c_edges]
    r_unique = list(dict.fromkeys(r_keys))
    c_unique = list(dict.fromkeys(c_keys))
    if not _normal_or_zero([key[2] for key in c_unique]):
        raise ValueError("XLA WickIR GL requires finite normal separations or exact zero")
    r_slot = {key: i for i, key in enumerate(r_unique)}
    c_slot = {key: i for i, key in enumerate(c_unique)}
    count = len(theta.gamma)
    r_offsets = [r_slot[key] * (count + 1) for key in r_keys]
    c_start = len(r_unique) * (count + 1)
    c_offsets = [c_start + c_slot[key] * (count * count + 2) for key in c_keys]
    resolve = integrand._resolve_component
    labels = integrand.diagram_term.propagator_indices
    names, shape = tuple(zip(*labels)) if labels else ((), ())
    weights = integrand.coupling_array
    rows, coefficients = [], []
    for idx in np.ndindex(*shape):
        raw = weights[idx]
        if raw == 0:
            continue
        coefficient = _real_or_raise(raw, integrand._e_psi, where=" (XLA coupling)")
        assignment = {**integrand.fixed_indices, **dict(zip(names, idx))}
        route = []
        for p, offset in zip(r_edges, r_offsets):
            if is_scalar_r:
                route.append(offset)
                continue
            entry = integrand._r_entry(p.index_left, p.index_right, assignment)
            if entry is not None and entry[0] != entry[1]:
                break
            route.append(offset + (count if entry is None else entry[0]))
        else:
            for (_, _, left, right), offset in zip(c_edges, c_offsets):
                a, b = resolve(left, assignment), resolve(right, assignment)
                if a is None or b is None:
                    selector = count * count + int(left is None and right is None)
                else:
                    if a != b and theta.S[a, b] == 0:
                        break
                    selector = a * count + b
                route.append(offset + selector)
            else:
                rows.append(route)
                coefficients.append(coefficient)
    if not _normal_or_zero(coefficients):
        raise ValueError("XLA WickIR GL requires finite normal coupling coefficients or exact zero")
    if not _ordinary_scale(coefficients):
        raise ValueError(f"{_RANGE_ERROR} (coupling scale)")
    return _Contraction(
        np.asarray(r_unique, dtype=np.int32).reshape(-1, 2),
        np.asarray([key[:2] for key in c_unique], dtype=np.int32).reshape(-1, 2),
        np.asarray([key[2] for key in c_unique]),
        np.asarray(rows, dtype=np.int32).reshape(len(rows), len(r_edges) + len(c_edges)),
        np.asarray(coefficients),
    )


def _checked_product(left, right):
    """Track losses before a later factor can rescale an integral."""
    product = left * right
    return product, (left != 0) & (right != 0) & _outside_term_scale(product)


def _outside_term_scale(value):
    magnitude = jnp.abs(value)
    return ~((magnitude >= 2.0**(-_TERM_SCALE_EXPONENT)) & (magnitude <= 2.0**_TERM_SCALE_EXPONENT))


@partial(jax.jit, static_argnames=("gaussian", "white", "colored"))
def _integrate_block(theta, graph, times, weights, jacobians, *, gaussian, white, colored):
    count = len(theta.gamma)
    r_left, r_right = graph.r_clocks.T
    delay = (times[r_left] - times[r_right])[:, None, :]
    response = jnp.where(delay > 0, jnp.exp(-theta.gamma[:, None] * jnp.maximum(delay, 0)), 0.0)
    response = jnp.concatenate((response, response.sum(axis=1, keepdims=True)), axis=1)

    c_left, c_right = graph.c_clocks.T
    # The same physical clock determines the R difference and the C endpoints.
    # Only the latter are measured from the start of the stochastic process.
    shifted = times - theta.t_min
    left, right = shifted[c_left, None, None, :], shifted[c_right, None, None, :]
    a = jnp.arange(count)
    cov = jnp.zeros((len(c_left), count, count, len(weights)), dtype=times.dtype)
    outside = jnp.zeros(len(weights), dtype=bool)
    if white and len(c_left):
        cov = white_covariance(theta, a[:, None, None], a[:, None], left, right)
        expected = (left > 0) & (right > 0) & (theta.S[None, :, :, None] != 0)
        outside |= jnp.any(expected & _outside_term_scale(cov), axis=(0, 1, 2))
    if colored and len(c_left):
        diag = colored_covariance(theta, a[:, None], left[:, 0], right[:, 0])
        expected = (left[:, 0] > 0) & (right[:, 0] > 0)
        outside |= jnp.any(expected & _outside_term_scale(diag), axis=(0, 1))
        if gaussian:
            envelope = spatial_envelope(theta, graph.distances)
        else:
            envelope = jnp.exp(-graph.distances / theta.sigma_x)
        colored_diag, bad = _checked_product(diag, envelope[:, None, None])
        outside |= jnp.any(bad, axis=(0, 1))
        cov = cov.at[:, a, a, :].add(colored_diag)
    diag_sum = cov[:, a, a, :].sum(axis=1, keepdims=True)
    cov = jnp.concatenate((cov.reshape(len(c_left), count * count, len(weights)), diag_sum, diag_sum / count), axis=1)
    bank = jnp.concatenate((response.reshape(-1, len(weights)), cov.reshape(-1, len(weights))), axis=0)
    products = jnp.ones((len(graph.coefficients), len(weights)), dtype=times.dtype)
    product_outside = jnp.zeros_like(products, dtype=bool)
    if graph.routes.shape[1]:
        def step(i, carry):
            previous, outside = carry
            value, bad = _checked_product(previous, bank[graph.routes[:, i]])
            return value, outside | bad

        products, product_outside = jax.lax.fori_loop(0, graph.routes.shape[1], step, (products, product_outside))
    contributions, bad = _checked_product(products, graph.coefficients[:, None])
    outside |= jnp.any(product_outside | bad, axis=0)
    samples, bad = _checked_product(jnp.sum(contributions, axis=0), jacobians)
    weighted, other_bad = _checked_product(samples, weights)
    active = jacobians > 0
    return jnp.sum(jnp.where(active, weighted, 0.0)), jnp.any(active & (outside | bad | other_bad))


def _check_exposure(graph, theta, gaussian, elapsed, white, colored):
    if len(graph.r_clocks) or len(graph.c_clocks) and (white or colored):
        if 2 * np.max(theta.gamma) * elapsed > _MAX_EXPONENTIAL_DEPTH:
            raise ValueError(f"{_RANGE_ERROR} (response or covariance exposure)")
    if colored and len(graph.c_clocks):
        distance = np.max(graph.distances) / theta.sigma_x
        spatial_depth = (0.5 * distance) * distance if gaussian else distance
        if max(elapsed / theta.sigma_t, spatial_depth) > _MAX_EXPONENTIAL_DEPTH:
            raise ValueError(f"{_RANGE_ERROR} (colored covariance exposure)")


def _diagram_value(plan, diagram, theta, gaussian, nodes, weights, reduce_pieces):
    variables = tuple(diagram.integrand.spatial.time_integration_vars)
    dimension = len(variables)
    clocks = {name: i for i, name in enumerate(variables)}
    fixed_times = list(dict.fromkeys(diagram.fixed_times.values()))
    fixed_columns = {time: i for i, time in enumerate(fixed_times, start=dimension)}
    clocks.update({name: fixed_columns[time] for name, time in diagram.fixed_times.items()})
    fixed_column = np.array(fixed_times)[:, None]
    if not _normal_or_zero(fixed_column):
        raise ValueError("XLA WickIR GL requires finite normal external times or exact zero")
    graph = _index_pairs(diagram.integrand, plan, theta, clocks)
    if len(graph.coefficients) == 0:
        return 0.0
    white, colored = bool(np.any(theta.S)), theta.lam != 0
    _check_exposure(graph, theta, gaussian, plan.t_final - theta.t_min, white, colored)
    chunk_size = plan.gl_chunk_size
    if chunk_size is not None and plan.n_gauss ** dimension <= chunk_size:
        chunk_size = None

    def blocks(leaf):
        if not dimension:
            yield fixed_column, np.ones(1), np.ones(1)
            return
        columns = dict(leaf.columns)
        order = [columns[name] for name in variables]
        for u, w in _gl_tensor_blocks(nodes, weights, dimension, chunk_size):
            mapped, jacobians = _causal_times(leaf.bounds, u, columns)
            if not _normal_or_zero(jacobians) or not _normal_or_zero(mapped):
                raise ValueError("XLA WickIR GL requires finite normal mapped times and Jacobians or exact zero")
            times = np.vstack((mapped[:, order].T, np.broadcast_to(fixed_column, (len(fixed_times), len(w)))))
            yield times, w, jacobians

    def block_value(times, w, jacobians):
        if not _ordinary_scale(times - theta.t_min):
            raise ValueError(f"{_RANGE_ERROR} (elapsed time scale)")
        value, outside = _integrate_block(
            theta, graph, times, w, jacobians, gaussian=gaussian, white=white, colored=colored,
        )
        value, outside = jax.device_get((value, outside))
        if outside:
            raise ValueError(f"{_RANGE_ERROR} (weighted component product)")
        return float(value)

    def subtotal(leaf_index):
        return _sum_gl_block_totals(
            block_value(*block) for block in blocks(diagram.leaves[leaf_index])
        )

    return _finite_or_raise(reduce_pieces(diagram.pieces, subtotal), where=" (XLA GL)")


def evaluate_wickir_gl(plan: WickIRGLPlan) -> np.ndarray:
    """Return one float64 XLA integral for each diagram in a fixed WickIR GL plan.

    The plan supplies the exact physical quadrature nodes and Jacobians.
    Static component, clock and coupling bindings are assembled on the host.
    JAX evaluates the strict Itô response, finite-start colored and white
    covariances, component products and weighted GL blocks. This fixed-value
    path supports native static diagonal drift, exponential temporal noise
    with a Gaussian or exponential spatial envelope, and dense white noise.
    It requires JAX x64 mode. Extreme scales are refused when a factor or
    its contribution cannot be kept away from device underflow or overflow.
    """
    from ..ext.wickir_gl import WickIRGLPlan, _reduce_pieces

    _require_x64()
    if not isinstance(plan, WickIRGLPlan):
        raise TypeError("XLA WickIR GL requires a compiled WickIRGLPlan")
    theta, gaussian = _parameters(plan.cache)
    if not _normal_or_zero(plan.t_final):
        raise ValueError("XLA WickIR GL requires a finite normal final time or exact zero")
    nodes, weights = _gauss_legendre_unit_rule(plan.n_gauss)
    return np.array(
        [_diagram_value(plan, diagram, theta, gaussian, nodes, weights, _reduce_pieces)
         for diagram in plan.diagrams],
        dtype=np.float64,
    )

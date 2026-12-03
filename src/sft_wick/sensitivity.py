"""Directional derivatives of Wick moments by one bare MSR insertion."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import chain
from numbers import Integral

import numpy as np

from .action import Action
from ._accurate_sum import real_sum
from ._derivative_coordinates import (
    check_covariance, fresh_symbol, has_diagonal_response, uses_diagonal_damping,
)
from ._eval_guards import _read_integrate_over_once
from .evaluate import _separation
from .workflow.expansion import Expansion, _order_selection
from .workflow.specs import (
    ConstantImpulse, ExponentialTemporal, LocalVertex, NonLocalVertex,
    SeparableTranslation,
)
from .workflow.system import _parse_observable


@dataclass(frozen=True)
class Insertion:
    """A physical vertex differential in the same units as the bare coupling.

    Without `replaces` this is an insertion in the free action, e.g. a
    derivative of the bare covariance of the forcing. A two-leg vertex with
    `already_R_contracted=True` supplies the derivative of the propagated
    covariance directly. A replacement differentiates an interaction at its
    existing perturbative order and uses that interaction's leg layout.
    """

    vertex: LocalVertex | NonLocalVertex
    replaces: str | None = None


@dataclass(frozen=True)
class SensitivityResult:
    """Derivatives by original order, their sum, and evaluation settings."""

    by_order: dict[int, dict[str, float]]
    gradient: dict[str, float]
    provenance: dict
    quadrature: dict | None = None


@dataclass(frozen=True)
class _ExponentialDerivative:
    kernel: SeparableTranslation
    dimension: int
    parameter: str
    has_coincident_time_kinks = True

    def __call__(self, positions, times):
        temporal = self.kernel.temporal
        lag = abs(times[0] - times[1])
        spatial = self.kernel.spatial(_separation(*positions))
        value = np.exp(-lag / temporal.sigma_t)
        if self.parameter == "sigma_t":
            value *= temporal.lam * (lag / temporal.sigma_t) / temporal.sigma_t
        return (value * spatial) * np.eye(self.dimension)


class _MarkedAction(Action):
    """Keep the linear coefficient in the mark before enumerating Wick pairs."""

    def __init__(self, vertices, markers, orders):
        super().__init__(vertices)
        self.markers = markers
        self.orders = orders

    def all_vertex_combinations(self, order):
        if order in self.orders:
            for vertices, multiplicity in super().all_vertex_combinations(order):
                if sum(v.coupling in self.markers for v in vertices) == 1:
                    yield vertices, multiplicity


def _indices(values, n, rank):
    if len(values) != rank:
        raise ValueError(f"expected {rank} component indices, got {len(values)}")
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral)
           or not 0 <= i < n for i in values):
        raise ValueError(f"component indices must be integers between 0 and {n - 1}")
    return tuple(int(i) for i in values)


def _direction(system, spec, originals):
    if isinstance(spec, Insertion):
        return (spec,)
    if isinstance(spec, (LocalVertex, NonLocalVertex)):
        return (Insertion(spec),)
    if isinstance(spec, (tuple, list)) and spec and all(isinstance(s, Insertion) for s in spec):
        return tuple(spec)
    if not isinstance(spec, tuple) or not spec or not isinstance(spec[0], str):
        raise TypeError("a direction must be a coordinate tuple, an Insertion, or a sequence of insertions")
    key, *coords = spec
    n = system.n_components
    if key == "gamma":
        if not uses_diagonal_damping(system):
            raise ValueError("gamma coordinates require DiagonalA and its response")
        i, = _indices(coords, n, 1)
        unit = np.zeros((n, n))
        unit[i, i] = -1.
        return (Insertion(LocalVertex("derivative", unit)),)
    if key == "S":
        if type(system.noise.sigma2) is not ConstantImpulse:
            raise ValueError("S coordinates require the built-in ConstantImpulse; "
                             "supply an explicit Insertion for a custom impulse")
        i, j = _indices(coords, n, 2)
        unit = np.zeros((n, n))
        unit[i, j] = unit[j, i] = 1.
        return (Insertion(NonLocalVertex("derivative", 2, unit, equal_time=True)),)
    if key in ("lambda", "sigma_t"):
        _indices(coords, n, 0)
        kernel = system.noise.kappa2
        if type(kernel) is not SeparableTranslation or type(kernel.temporal) is not ExponentialTemporal:
            raise ValueError(f"{key} requires the built-in SeparableTranslation with "
                             "ExponentialTemporal; supply an explicit Insertion for a custom kernel")
        coupling = _ExponentialDerivative(kernel, n, key)
        return (Insertion(NonLocalVertex("derivative", 2, coupling)),)
    if key not in originals:
        raise ValueError(f"unknown parameter or interaction {key!r}")
    vertex = originals[key]
    if callable(vertex.coupling):
        raise ValueError(f"callable {key!r} needs an explicit bare derivative Insertion")
    rank = vertex.n_legs if isinstance(vertex, LocalVertex) else vertex.order
    indices = _indices(coords, n, rank)
    unit = np.zeros((n,) * rank)
    unit[indices] = 1.
    return (Insertion(replace(vertex, coupling=unit), replaces=key),)


def _marked_system(system, mark, marker, originals):
    vertex = mark.vertex
    if not isinstance(vertex, (LocalVertex, NonLocalVertex)):
        raise TypeError("Insertion.vertex must be a LocalVertex or NonLocalVertex")
    if mark.replaces is not None:
        original = originals.get(mark.replaces)
        if original is None:
            raise ValueError(f"no local or nonlocal interaction named {mark.replaces!r} to replace")
        if isinstance(original, LocalVertex):
            matches = isinstance(vertex, LocalVertex) and original.n_legs == vertex.n_legs
        else:
            matches = (isinstance(vertex, NonLocalVertex) and vertex.order == original.order
                       and vertex.equal_time == original.equal_time
                       and vertex.already_R_contracted == original.already_R_contracted)
        if not matches:
            raise ValueError("replacement must match the original interaction's leg layout")
    vertex = replace(vertex, name=marker)
    if isinstance(vertex, LocalVertex):
        return replace(system, vertices=(*system.vertices, vertex))
    return replace(system, nonlocal_vertices=(*system.nonlocal_vertices, vertex))


def _marked_observable(observable, system, order):
    ops, description = _parse_observable(observable, system, order)
    points = {op.spatial_arg for op in ops}
    aliases = {}
    if len(points) != len(ops):
        # Enumerate distinguishable legs, then bind them to the same physical
        # point. A swept repeated label must still denote one integration time.
        seen = set()
        distinct = []
        for i, op in enumerate(ops):
            if op.spatial_arg in seen:
                label = f"external_{i}"
                while label in points:
                    label += "_"
                points.add(label)
                aliases[label] = op.spatial_arg
                op = replace(op, spatial_arg=label)
            seen.add(op.spatial_arg)
            distinct.append(op)
        ops = tuple(distinct)
    return ops, description, aliases


def _bind_external_points(term, aliases):
    from ._core.diagram_matching import _rename_dummies

    def point(label):
        return aliases.get(label, label)

    return replace(term,
                   propagators=tuple(_rename_dummies(p, {}, aliases) for p in term.propagators),
                   coupling_sum=_rename_dummies(term.coupling_sum, {}, aliases),
                   equal_time_aliases=tuple((point(p), point(q)) for p, q in term.equal_time_aliases),
                   r_absorbed_pairs=tuple((point(p), point(q)) for p, q in term.r_absorbed_pairs),
                   time_lags=tuple((point(p), point(q), lag) for p, q, lag in term.time_lags))


def _expand_mark(system, marker, observables, requested, slot, target, cache):
    from ._canonical import _type_identity
    from .perturbation import compute_moment

    action = system.build_action()
    aliases = system._mean_vertex_aliases() or {}
    markers = {marker, *(name for name, origin in aliases.items() if origin == marker)}
    orders = tuple(k + slot for k in requested)
    key = (tuple(_type_identity(v) for v in action.vertices), orders)
    if key not in cache:
        ops, obs_repr, repeated = observables
        action = _MarkedAction(action.vertices, markers, orders)
        diagonal = has_diagonal_response(system)
        kwargs = dict(diag_C=False, diag_R=diagonal, iso_R=system.iso_R, target=target)
        if system._has_initial_mean:
            from .workflow._mean_observables import expand_with_mean
            raw = expand_with_mean(ops, action, max(orders), mean_symbol=system._mean_layout()[0], **kwargs)
        else:
            raw = compute_moment(ops, action, max(orders), **kwargs)
        # Order zero of a Wick expansion always has the unperturbed free
        # graph. It contains no mark even when differentiating a coupling.
        terms = {k: (raw.diagram_terms(k) if k else []) for k in orders}
        if repeated:
            terms = {k: [_bind_external_points(term, repeated) for term in rows]
                     for k, rows in terms.items()}
        cache[key] = Expansion(system, terms, orders, obs_repr, raw, target, False, aliases)
    return replace(cache[key], system=system)


def _quadrature_record(result, mark, slot, *, heavy_tail):
    # Diagram indices are local to one marked expansion. Retain its actual
    # seed and replica estimates so correlated errors can be followed per mark.
    diagrams = []
    record = {"replaces": mark.replaces, "diagrams": diagrams}
    if result.qmc_replicas is not None:
        record.update(seed=result.seed, n_samples=result.n_samples,
                      qmc_replicas=result.qmc_replicas, qmc_heavy_tail=heavy_tail)
        rows = result._replica_rows
    else:
        rows = ((row, ()) for row in result.per_diagram)
    for row, replicas in rows:
        item = {**row, "order": row["order"] - slot, "value": float(row["value"]),
                "error": float(row["error"])}
        if replicas:
            item["replica_values"] = replicas
        key = (row["order"], row["diagram_idx"])
        if key in result.qmc_diagnostics:
            item["qmc_diagnostics"] = result.qmc_diagnostics[key]
        diagrams.append(item)
    return record


def sensitivity(system, observable, params, *, orders, propagators, positions, t_final,
                component_pair=None, external_times=None, method="gauss_legendre",
                n_gauss=12, target="moment", **evaluate_options):
    """Evaluate exactly one insertion in each named direction.

    Tuple coordinates are ('gamma', a), ('S', a, b), ('lambda',),
    ('sigma_t',), or (vertex_name, *tensor_indices). The damping coordinate
    adds a constant diagonal drift perturbation at fixed bare noise and
    interactions. For R-convolved cumulants this includes their external
    response legs. Additional physical dependence of a coupling is supplied
    as an explicit replacement. S changes both entries of a symmetric white
    covariance. Lambda and sigma_t apply to translation-invariant noise with
    an exponential temporal covariance. Tensor coordinates change one ordered
    entry. An explicit direction may sum several Insertion objects.

    Orders follow System.expand (an integer denotes that single order).
    Integration options and observable/time conventions follow Expansion.evaluate.
    At nearly coincident native diagonal rates the GL rule computes retarded
    exponentials and direct, zero-initial OU/white covariances in extended
    precision. Other covariance sources are sampled as supplied. Differences
    below their pointwise precision may be unresolved in a signed gradient.
    """
    from ._marked_evaluation import evaluate_marked

    if not isinstance(params, Mapping) or not params or not all(
        isinstance(name, str) and name for name in params
    ):
        raise ValueError("params must map nonempty parameter names to directions")
    if "vertex_types" in evaluate_options:
        raise ValueError("sensitivity selects marked vertices itself")
    if evaluate_options.get("functionals") is not None:
        raise ValueError("sensitivity does not support functionals")
    check_covariance(system.n_components, propagators)
    requested = _order_selection(orders, "System.sensitivity: orders", required=True)
    if requested is None:
        raise TypeError("orders must specify at least one perturbative order")
    observables = _marked_observable(observable, system, max(requested))
    # Every insertion differentiates the same observed random variable.
    integrate_over = _read_integrate_over_once(evaluate_options.pop("integrate_over", None))
    originals = {v.name: v for v in (*system.vertices, *system._all_nonlocal_vertices)}
    all_names = {v.coupling for v in system.build_action().vertices}
    marker = fresh_symbol("Derivative", all_names, system._mean_vertex_aliases())
    by_order = {k: {} for k in requested}
    gradient = {}
    topology_cache = {}
    marked_terms = {}
    diagnostics = {}
    heavy_tail = evaluate_options.get("qmc_heavy_tail", False)
    for name, spec in params.items():
        records = []
        values = {k: [] for k in requested}
        for mark in _direction(system, spec, originals):
            aug = _marked_system(system, mark, marker, originals)
            slot = int(mark.replaces is None)
            expansion = _expand_mark(aug, marker, observables, requested, slot, target, topology_cache)
            result = evaluate_marked(
                expansion, propagators, positions=positions, t_final=t_final, component_pair=component_pair,
                external_times=external_times, integrate_over=integrate_over,
                method=method, n_gauss=n_gauss, **evaluate_options,
            )
            if result.gl_error or result.qmc_replicas is not None:
                diagnostics.setdefault(name, []).append(
                    _quadrature_record(result, mark, slot, heavy_tail=heavy_tail))
            for row in result.per_diagram:
                values[row["order"] - slot].append(row["value"])
            records.append({"replaces": mark.replaces, "diagrams": {
                k: len(expansion.diagrams(k + slot)) for k in requested}})
        marked_terms[name] = records
        for k, terms in values.items():
            by_order[k][name] = real_sum(terms)
        gradient[name] = (by_order[requested[0]][name] if len(requested) == 1 else
                          real_sum(chain.from_iterable(values.values())))
    provenance = dict(orders=requested, target=target, t_min=system.t_min, t_final=t_final,
                      positions=dict(positions), external_times=dict(external_times or {}),
                      component_pair=result.component_pair, method=method, n_gauss=n_gauss,
                      integrate_over=integrate_over, c_source=propagators.c_source,
                      marked_terms=marked_terms)
    if result.qmc_replicas is not None:
        provenance.update(seed=evaluate_options.get("seed", result.seed), n_samples=result.n_samples,
                          qmc_replicas=result.qmc_replicas, qmc_heavy_tail=heavy_tail)
    return SensitivityResult(by_order, gradient, provenance, diagnostics or None)

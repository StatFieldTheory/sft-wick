"""Validate WickIR and freeze geometry and component routing on the host."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from fractions import Fraction
from itertools import product
from math import isfinite
from numbers import Integral
from typing import Any

import jax.numpy as jnp
import numpy as np

from .._core.expressions import Product, Rational, Sum, Symbol
from .._core.gauss_legendre import _gauss_legendre_unit_rule
from .._core.indices import literal_component
from ..ir import SCHEMA, from_ir, to_ir
from ._program import DiagramProgram, _Panel, _require_x64


def _read_record(record):
    term = from_ir(record)
    if record["schema"] != SCHEMA or term.equal_time_aliases or term.r_absorbed_pairs:
        raise ValueError("JAX lowering requires ordinary WickIR v1 measures")
    conventions = record["conventions"]
    observed = conventions["observable_time"]
    if observed["integrate_over"] not in (None, []):
        raise ValueError("JAX lowering requires all external times pinned at t_final")
    evaluation = record["evaluation"]
    if not isinstance(evaluation, dict) or evaluation.get("external_times") not in (None, {}):
        raise ValueError("JAX lowering requires all external times pinned at t_final")
    if conventions["iso_R"] is not False or conventions["iso_C"] is not False:
        raise ValueError("JAX WickIR requires explicit iso_R=False and iso_C=False")
    size = evaluation.get("n_components")
    if type(size) is not int or size < 1:
        raise ValueError("JAX WickIR requires a positive n_components")
    positions = evaluation.get("positions")
    if not isinstance(positions, dict) or any(
        type(value) is not int and (type(value) is not float or not isfinite(value))
        for value in positions.values()
    ):
        raise ValueError("JAX WickIR requires finite scalar positions")
    rebuilt = to_ir(
        term, target=conventions["target"], iso_R=False, iso_C=False,
        t_min=observed["t_min"], positions=positions, n_components=size,
        integrate_over=observed["integrate_over"], external_times=evaluation.get("external_times"),
        t_final=evaluation.get("t_final"),
    )
    if (rebuilt["spatial_structure"] != record["spatial_structure"]
            or rebuilt["evaluation"] != evaluation):
        raise ValueError("inconsistent WickIR spatial structure or evaluation metadata")
    if evaluation["rejection"] is not None:
        raise ValueError(f"WickIR rejected evaluation: {evaluation['rejection']}")
    t_min = float(observed["t_min"])
    if 0.0 < abs(t_min) < np.finfo(float).tiny:
        raise ValueError("JAX WickIR t_min must be normal binary64 or zero")
    return term, rebuilt["spatial_structure"], positions, size, t_min


def _monomials(expr):
    if isinstance(expr, Rational):
        yield Fraction(expr.numerator, expr.denominator), ()
    elif isinstance(expr, Symbol) and expr.local and expr.name == "F":
        yield Fraction(1), (expr,)
    elif isinstance(expr, Sum) and expr.terms:
        for child in expr.terms:
            yield from _monomials(child)
    elif isinstance(expr, Product) and expr.factors:
        for factors in product(*map(_monomials, expr.factors)):
            coefficient = Fraction(1)
            symbols = []
            for weight, terms in factors:
                coefficient *= weight
                symbols.extend(terms)
            yield coefficient, tuple(symbols)
    else:
        raise ValueError("JAX lowering requires a polynomial in the local quadratic coupling F")


def _component(label, bindings, size):
    if label is None:
        if size == 1:
            return 0
        raise ValueError("multi-component WickIR requires explicit propagator indices")
    component = bindings[label] if label in bindings else literal_component(label)
    if component is None or not 0 <= component < size:
        raise ValueError(f"unbound or out-of-range WickIR component {label!r}")
    return component


def _coupling_key(symbol, bindings, size):
    if not symbol.indices and size == 1:
        return (0, 0, 0)
    if len(symbol.indices) != 3:
        raise ValueError("JAX lowering requires a rank-three coupling F")
    return tuple(_component(i, bindings, size) for i in symbol.indices)


def _geometry(internal, rs, cs):
    """Return clock maps onto the unit cube or the earlier-inside-later rule."""
    dimension = len(internal)
    slots = dict(zip(internal, range(dimension), strict=True))
    if dimension < 2:
        return "cube", (slots,)
    chain = [(hi, lo) for hi, lo, *_ in rs if hi in slots]
    if chain:
        (hi, lo), = chain
        return "triangle", ({hi: 0, lo: 1},)
    if any(x != y and x in slots and y in slots for x, y, *_ in cs):
        # Both sides of the C(t1, t2) kink. The reverse side just relabels
        # the clocks in the same Gauss–Legendre triangle.
        return "triangle", (slots, dict(zip(internal, (1, 0), strict=True)))
    return "cube", (slots,)


def _routes(term, spatial, positions, components, size):
    internal = term.integration_vars
    dimension = len(internal)
    external = spatial["external_points"]
    rs = [p for p in term.propagators if p.kind == "R"]
    cs = [p for p in term.propagators if p.kind == "C"]
    physical_legs = Counter(p.spatial_left for p in term.propagators)
    physical_legs.update(p.spatial_right for p in cs)
    if (dimension > 2 or len(set(internal)) != dimension or not external
            or term.n_external_response != 0 or term.n_response != dimension
            or sorted(p.spatial_right for p in rs) != sorted(internal)
            or any(physical_legs[t] != 2 for t in internal)):
        raise ValueError("JAX lowering requires zero to two local F vertices and physical observables")
    if not set(external) <= positions.keys() or spatial["direction_integration_vars"]:
        raise ValueError("JAX lowering requires a pinned position for each direction group")
    coordinates = {}
    for group in spatial["direction_groups"]:
        position = positions[next(point for point in group if point in external)]
        coordinates.update(dict.fromkeys(group, Fraction(position)))
    try:
        distances = [float(abs(coordinates[p.spatial_left] - coordinates[p.spatial_right]))
                     for p in cs]
    except OverflowError as error:
        raise ValueError("WickIR separations must fit in binary64") from error

    monomials = list(_monomials(term.coupling_sum))
    for _, symbols in monomials:
        if sorted(symbol.spatial_args for symbol in symbols) != sorted((t,) for t in internal):
            raise ValueError("each local F vertex must appear once in a WickIR monomial")
    labels = tuple(label for label, _ in term.summation_indices)
    if len(set(labels)) != len(labels) or any(n != size for _, n in term.summation_indices):
        raise ValueError("WickIR summation dimensions must match n_components")

    geometry, maps = _geometry(
        internal, [(p.spatial_left, p.spatial_right) for p in rs],
        [(p.spatial_left, p.spatial_right) for p in cs],
    )
    # An Itô response carries -i, and each bare drift F contributes -i in
    # the MSR action. The perturbation sign is already in the IR prefactor.
    pref = term.rational_prefactor
    phase = (-1)**dimension * Fraction(pref.numerator, pref.denominator)
    for indices in product(range(size), repeat=len(labels)):
        bindings = {**components, **dict(zip(labels, indices, strict=True))}
        responses = [(p, _component(p.index_left, bindings, size),
                      _component(p.index_right, bindings, size)) for p in rs]
        covariances = [(p, _component(p.index_left, bindings, size),
                        _component(p.index_right, bindings, size), d)
                       for p, d in zip(cs, distances, strict=True)]
        couplings = [(weight, tuple(_coupling_key(s, bindings, size) for s in symbols))
                     for weight, symbols in monomials]
        if any(a != b for _, a, b in responses):
            continue
        for clock_map in maps:
            clock = {**dict.fromkeys(external, dimension), **clock_map}
            r_keys = tuple(sorted((clock[p.spatial_left], clock[p.spatial_right], a)
                                  for p, a, _ in responses))
            c_keys = tuple(sorted((clock[p.spatial_left], clock[p.spatial_right], a, b, d)
                                  for p, a, b, d in covariances))
            for weight, f_keys in couplings:
                yield (dimension, geometry, len(cs)), (r_keys, c_keys, tuple(sorted(f_keys))), phase * weight


def _panel(dimension, geometry, terms, n_gauss, colored_times):
    if dimension == 0:
        times, weights = np.ones((1, 1)), np.ones(1)
    else:
        u, w = _gauss_legendre_unit_rule(n_gauss)
        if dimension == 1:
            times, weights = np.stack((u, np.ones_like(u))), w
        else:
            outer, inner = (a.ravel() for a in np.meshgrid(u, u, indexing="ij"))
            weights = np.outer(w, w).ravel()
            if geometry == "triangle":
                weights = weights * outer
                inner = inner * outer
            times = np.stack((outer, inner, np.ones_like(outer)))

    # Evaluate each distinct factor once across all component routes.
    factors = [sorted({factor for route in terms for factor in route[k]}) for k in range(3)]
    r_factors, c_factors, f_factors = factors
    r_keys = np.asarray(r_factors, dtype=np.int32).reshape(-1, 3).T
    c_keys = np.asarray([factor[:4] for factor in c_factors], dtype=np.int32).reshape(-1, 4).T
    colored_rows, colored_routes, distances = [], [], []
    for i, (t1, t2, a, b, distance) in enumerate(c_factors):
        if a == b:
            colored_rows.append(i)
            # Time coordinates on the unit integration domain are known
            # when lowering, even across panels with different quadratures.
            rows = zip(times[t1], times[t2], strict=True)
            keys = ((a, min(left, right), max(left, right)) for left, right in rows)
            colored_routes.append([colored_times.setdefault(key, len(colored_times)) for key in keys])
            distances.append(distance)
    f_keys = np.asarray(f_factors, dtype=np.int32).reshape(-1, 3).T
    r_index = {key: i for i, key in enumerate(r_factors)}
    c_index = {key: i + len(r_factors) for i, key in enumerate(c_factors)}
    f_index = {key: i for i, key in enumerate(f_factors)}
    propagation = {}
    coupling = {}
    term_routes = []
    for rs, cs, fs in terms:
        rc_route = tuple(r_index[r] for r in rs) + tuple(c_index[c] for c in cs)
        f_route = tuple(f_index[f] for f in fs)
        term_routes.append((propagation.setdefault(rc_route, len(propagation)),
                            coupling.setdefault(f_route, len(coupling))))
    coefficients = np.asarray([float(weight) for weight in terms.values()], dtype=np.float64)
    distances = np.asarray(distances, dtype=np.float64)
    tiny = (distances > 0.0) & (distances < np.finfo(float).tiny)
    scaled = None
    if tiny.any():
        # A subnormal may become zero in device arithmetic. Preserve the
        # separation by transporting it in units of the smallest normal.
        normalized = np.ldexp(distances, np.where(tiny, 1022, 0))
        scaled = (jnp.asarray(normalized), jnp.asarray(tiny))
    inputs = (times, weights, r_keys, c_keys,
              np.asarray(colored_rows, dtype=np.int32),
              np.asarray(colored_routes, dtype=np.int32), distances, f_keys,
              np.asarray(list(propagation), dtype=np.int32),
              np.asarray(list(coupling), dtype=np.int32),
              np.asarray(term_routes, dtype=np.int32).T, coefficients)
    return _Panel(dimension, *map(jnp.asarray, inputs), scaled_distances=scaled)


def lower(
    records: Iterable[dict[str, Any]], *, components: Mapping[str, int], n_gauss: int = 12,
) -> DiagramProgram:
    """Freeze an iterable of WickIR v1 records as one differentiable sum.

    Bind external index labels in ``components`` to zero-based components.
    Generate the terms with ``diag_C=False`` for dense-S calculations.
    Export explicit non-isotropic R/C flags, dimension, and scalar positions
    with ``sft_wick.ir.to_ir``. A recorded ``t_final`` is example metadata.
    Evaluation takes the common pinned time as a new scalar argument.
    """
    _require_x64()
    if not isinstance(n_gauss, Integral) or isinstance(n_gauss, bool) or n_gauss < 1:
        raise ValueError("n_gauss must be a positive integer")
    components = dict(components)
    context = None
    by_panel = defaultdict(lambda: defaultdict(Fraction))
    for record in records:
        term, spatial, positions, size, t_min = _read_record(record)
        if context is None:
            context = (t_min, size)
        if context != (t_min, size):
            raise ValueError("WickIR records must share t_min and n_components")
        if any(not isinstance(label, str) or not isinstance(value, Integral)
               or isinstance(value, bool) or not 0 <= value < size
               for label, value in components.items()):
            raise ValueError("components must map index labels to zero-based component integers")
        for group, route, weight in _routes(term, spatial, positions, components, size):
            by_panel[group][route] += weight
    if context is None:
        raise ValueError("lower requires at least one WickIR record")

    panels = []
    colored_times = {}
    for (dimension, geometry, _), routes in by_panel.items():
        nonzero = {route: weight for route, weight in routes.items() if weight}
        if nonzero:
            panels.append(_panel(dimension, geometry, nonzero, n_gauss, colored_times))
    components = np.asarray([a for a, _, _ in colored_times], dtype=np.int32)
    times = np.asarray([(lo, hi) for _, lo, hi in colored_times], dtype=np.float64).reshape(-1, 2).T
    return DiagramProgram(tuple(panels), *context, jnp.asarray(components), jnp.asarray(times))

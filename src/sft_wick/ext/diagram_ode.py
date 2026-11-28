"""Time curves of individual second-order local diagrams with diagonal OU noise."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import permutations, product
from math import frexp, ldexp, prod

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PPoly
from scipy.sparse import csr_matrix

from .._core.response import _StaticIsoR, _StaticMatR
from ..workflow.expansion import _component_indices, _component_tuple
from ..workflow.specs import (
    ConstantImpulse,
    DiagonalA,
    ExponentialTemporal,
    LocalVertex,
    SeparableTranslation,
    _TimeDepIsoR,
    _TimeDepMatR,
    _separation,
)

__all__ = ["solve_diagram_curve"]

_BATCH_SIZE = 64
_MAX_STATES = 16_384
_MAX_EVALUATIONS = 30_000
_RTOL = 3e-11
_ATOL = 5e-13


@dataclass(frozen=True)
class _Line:
    start: str
    end: str
    component: int
    covariance: tuple[int, float, float] | None


@dataclass(frozen=True)
class _Map:
    """Sparse stage transitions, grouped by products of equal-time C entries."""

    groups: tuple
    rows: int

    @classmethod
    def from_edges(cls, rows, columns, edges):
        groups = defaultdict(list)
        for target, source, factors, weight in edges:
            groups[tuple(sorted(factors))].append((target, source, weight))
        maps = []
        for factors, group in groups.items():
            i, j, weight = zip(*group)
            maps.append((factors, csr_matrix((weight, (i, j)), shape=(rows, columns))))
        return cls(tuple(maps), rows)

    def __call__(self, src, covariance):
        out = np.zeros((self.rows, src.shape[1]), dtype=np.result_type(src, float))
        for factors, matrix in self.groups:
            channel = matrix @ src
            for k in factors:
                channel *= covariance[k]
            out += channel
        return out


@dataclass
class _Stages:
    """State layout for all current line configurations before or after a mark."""

    damping: list = field(default_factory=list)
    edges: list = field(default_factory=list)

    def state(self, lines, active, n_components):
        """Return mode -> slot. A mode of one selects the OU auxiliary leg."""
        modes = [
            (0, 1) if lines[i].covariance is not None and lines[i].covariance[1] != 0 else (0,)
            for i in active
        ]
        slots = {}
        for mode in product(*modes):
            counts = [0] * (n_components + 1)
            for i, bit in zip(active, mode):
                counts[-1 if bit else lines[i].component] += 1
            slots[mode] = len(self.damping)
            self.damping.append(counts)
        if len(self.damping) > _MAX_STATES:
            raise ValueError("diagram ODE exceeds its component-state budget")
        for mode, target in slots.items():
            for j, modes_j in enumerate(modes):
                if len(modes_j) == 2 and mode[j] == 0:
                    source = slots[mode[:j] + (1,) + mode[j + 1:]]
                    self.edges.append((target, source, (), 1.0))
        return slots

    def compile(self):
        size = len(self.damping)
        damping = np.asarray(self.damping, dtype=float)
        constant = [(i, j, w) for i, j, factors, w in self.edges if not factors]
        fixed = None
        if constant:
            row, col, weight = zip(*constant)
            fixed = csr_matrix((weight, (row, col)), shape=(size, size))
        variable = [(i, j, factors) for i, j, factors, _ in self.edges if factors]
        if variable:
            target, source, factors = zip(*variable)
            # Each stage is fed once, by its immediate predecessor. Auxiliary
            # legs only contribute the time-independent transitions above.
            if len(set(target)) != len(target):
                raise AssertionError("a diagram ODE stage has multiple covariance insertions")
            target_slots, source_slots = np.asarray(target), np.asarray(source)
            padded = np.full((len(factors), max(map(len, factors))), -1)
            for j, f in enumerate(factors):
                padded[j, :len(f)] = f
            gathers = tuple((col != -1, col[col != -1]) for col in padded.T)

        def rhs(values, rates, covariance):
            result = -np.einsum("ij,jk->ik", damping, rates) * values
            if fixed is not None:
                result += fixed @ values
            if variable:
                insertion = values[source_slots]
                for take, entries in gathers:
                    insertion[take] *= covariance[entries]
                result[target_slots] += insertion
            return result

        return rhs


def _transfer(lines, active, slots, following, new_slots, event, cov_index):
    """Project closing lines, preserve open lines and seed any newly open C."""
    incoming = set(active)
    outgoing = {line: j for j, line in enumerate(following)}
    equal = tuple(
        cov_index(line.covariance, 0)
        for line in lines if line.start == line.end == event
    )
    opening = [(j, lines[i]) for j, i in enumerate(following) if i not in incoming]
    for mode, target in new_slots.items():
        before_mode = tuple(mode[outgoing[i]] if i in outgoing else 0 for i in active)
        factors = equal + tuple(
            cov_index(line.covariance, mode[j]) for j, line in opening if line.covariance is not None
        )
        yield target, slots[before_mode], factors, 1.0


def _assemble_sector(
    events, early, lines, diagram, weight, prefix, suffix, seeds, jump, outputs, cov_index, n,
):
    stages = prefix
    active = ()
    slots = stages.state(lines, active, n)
    seeds.append(slots[()])
    rank = {event: i for i, event in enumerate(events)}
    for event in events:
        after = tuple(i for i, line in enumerate(lines) if rank[line.start] <= rank[event] < rank[line.end])
        if event == events[-1]:
            transfers = _transfer(lines, active, slots, after, {(): diagram}, event, cov_index)
            outputs.extend((i, j, factors, weight) for i, j, factors, _ in transfers)
            return
        if event == early:
            stages = suffix
            edges = jump
        else:
            edges = stages.edges
        new_slots = stages.state(lines, after, n)
        edges.extend(_transfer(lines, active, slots, after, new_slots, event, cov_index))
        active, slots = after, new_slots


def _routes(term, integrand, fixed, spatial, groups, noise_channel):
    """Read the existing ordered MSR coefficient and impose diagonal lines."""
    names = tuple(name for name, _ in term.propagator_indices)
    coefficients = integrand.coupling_array
    for choice, weight in np.ndenumerate(coefficients):
        if weight == 0:
            continue
        if not np.isfinite(weight) or weight.imag != 0:
            raise ValueError("diagram ODE requires finite real order-2 coefficients")
        indices = dict(zip(names, choice)) | fixed

        def component(label):
            return 0 if label is None else indices[label] if label in indices else int(label)

        lines = []
        mantissa, exponent = frexp(float(weight.real))
        for prop in term.propagators:
            left, right = component(prop.index_left), component(prop.index_right)
            if left != right:
                break
            a, b = prop.spatial_left, prop.spatial_right
            if prop.kind == "R":
                lines.append(_Line(b, a, left, None))
            else:
                distance = _separation(groups[spatial.direction_map[a]], groups[spatial.direction_map[b]])
                channel, scale = noise_channel(left, distance)
                if scale == 0:
                    break
                # Factor out each line's units while retaining large and
                # small products as a significand and a binary exponent.
                scale_mantissa, scale_exponent = frexp(scale)
                mantissa *= scale_mantissa
                exponent += scale_exponent
                lines.append(_Line(a, b, left, channel))
        else:
            yield mantissa, exponent, tuple(lines)


def _compile(terms, system, fixed, positions, early, late, noise_channel, isotropic):
    cov_keys = {}
    prefix, suffix = _Stages(), _Stages()
    seeds, jump, outputs = [], [], []
    exponents = np.zeros(len(terms), dtype=int)
    cv = system.build_coupling_values()

    def cov_index(key, mode):
        return cov_keys.setdefault((*key, mode), len(cov_keys))

    for diagram, term in enumerate(terms):
        if prod(size for _, size in term.summation_indices) > _MAX_STATES:
            raise ValueError("diagram ODE exceeds its component-routing budget")
        for prop in term.propagators:
            missing = prop.index_left is None, prop.index_right is None
            if any(missing) and (not all(missing) or not isotropic[prop.kind]):
                raise ValueError(
                    f"diagram ODE expansion dropped component labels from a nonisotropic {prop.kind} line"
                )
        integrand = term.build_integrand(cv, fixed)
        spatial = integrand.spatial
        vertices = spatial.time_integration_vars
        if (len(vertices) != 2 or set(spatial.external_points) != {early, late}
                or spatial.equal_time_aliases or spatial.time_lags or spatial.r_absorbed_pairs
                or term.n_external_response or any(a == b for a, b in spatial.r_propagators)):
            raise ValueError("diagram ODE requires two local vertices and two physical external points")
        groups = integrand._resolve_group_x(spatial, positions, 0, where="diagram ODE")
        routes = tuple(_routes(term, integrand, fixed, spatial, groups, noise_channel))
        common_exponent = max((exponent for _, exponent, _ in routes), default=0)
        exponents[diagram] = common_exponent
        for order in permutations(vertices):
            for k in range(len(order) + 1):
                events = (*order[:k], early, *order[k:], late)
                rank = {event: i for i, event in enumerate(events)}
                if any(rank[a] >= rank[b] for a, b in spatial.time_orderings):
                    continue
                for mantissa, exponent, route in routes:
                    weight = ldexp(mantissa, exponent - common_exponent)
                    if weight == 0:
                        raise ValueError("diagram ODE route weights have incompatible numerical scales")
                    lines = tuple(
                        line if rank[line.start] <= rank[line.end]
                        else _Line(line.end, line.start, line.component, line.covariance)
                        for line in route
                    )
                    _assemble_sector(
                        events, early, lines, diagram, weight, prefix, suffix,
                        seeds, jump, outputs, cov_index, system.n_components,
                    )
    return prefix, suffix, seeds, jump, outputs, list(cov_keys), exponents


def _checked_solve(rhs, domain, initial, *, rtol, atol, **kwargs):
    evaluations = 0

    def bounded_rhs(t, state):
        nonlocal evaluations
        evaluations += 1
        if evaluations > _MAX_EVALUATIONS:
            raise ValueError(
                "diagram ODE exceeded its step budget; shorten the horizon or use quadrature"
            )
        return rhs(t, state)

    sol = solve_ivp(bounded_rhs, domain, initial, method="DOP853", rtol=rtol, atol=atol, **kwargs)
    if not sol.success or not np.all(np.isfinite(sol.y[:, -1])):
        raise ValueError(f"diagram ODE failed: {sol.message}")
    return sol


def _rate_step_bound(splines, lo, hi):
    """Resolve features of the stored cubic rates on the integration interval."""
    if hi <= lo:
        return np.inf
    edges = splines[0].x
    active = (edges[:-1] < hi) & (edges[1:] > lo)
    widths = np.diff(edges)[active]
    if not widths.size:
        raise ValueError("diagram ODE has no native rate spline on the requested interval")
    max_step = np.inf
    for spline in splines:
        for order in range(1, 4):
            coeff = np.abs(spline.derivative(order).c[:, active])
            powers = np.arange(coeff.shape[0] - 1, -1, -1)[:, None]
            envelope = float(np.max(np.sum(coeff * widths**powers, axis=0)))
            if not np.isfinite(envelope):
                raise ValueError("diagram ODE cannot represent rate spline derivatives")
            if envelope > 0:
                max_step = min(max_step, envelope ** (-1.0 / (order + 1)))
        # A narrow excursion can have the same rate on both ends of a
        # long adaptive step. Certify monotonicity from all extrema of
        # the quadratic slope, and force knot resolution otherwise.
        slope = spline.derivative()
        extrema = slope.derivative().roots(extrapolate=False)
        check = np.concatenate(([lo, hi], edges, extrema))
        values = slope(check[(lo <= check) & (check <= hi)])
        if np.min(values) < 0 < np.max(values):
            max_step = min(max_step, float(np.min(widths)))
    return max_step


def _covariance_model(system, horizon, rtol, atol):
    kernel = system.noise.kappa2
    sigma = system.noise.sigma2
    if (type(system.linear) is not DiagonalA or system.explicit_R is not None
            or system.initial_state is not None
            or type(kernel) is not SeparableTranslation
            or type(kernel.temporal) is not ExponentialTemporal
            or (sigma is not None and type(sigma) is not ConstantImpulse)):
        raise ValueError("diagram ODE requires zero initial field, DiagonalA, and separable OU with optional white noise")
    if (system.nonlocal_vertices or system.km_vertices or system.grouped_vertices
            or any(type(v) is not LocalVertex or callable(v.coupling) or v.n_legs != 3
                   for v in system.vertices)):
        raise ValueError("diagram ODE requires static local quadratic drift vertices")
    system._require_gamma_grid(horizon)
    response = system._r_callable()
    n = system.n_components
    rate_spline = None
    max_step = np.inf
    if type(response) is _StaticIsoR:
        constant = np.full(n, response.gamma)
    elif type(response) is _StaticMatR:
        constant = response.gamma_arr
    elif type(response) in (_TimeDepIsoR, _TimeDepMatR):
        primitive = [response.gamma_spline] * n if type(response) is _TimeDepIsoR else response.splines
        splines = [spline.derivative() for spline in primitive]
        coefficients = np.stack([spline.c for spline in splines], axis=-1)
        if not np.all(np.isfinite(coefficients)):
            raise ValueError("diagram ODE requires finite rate splines")
        rate_spline = PPoly(coefficients, splines[0].x, extrapolate=True)
        max_step = _rate_step_bound(splines, system.t_min, horizon)
        constant = None
    else:
        raise ValueError("diagram ODE requires native diagonal response")
    if constant is not None and not np.all(np.isfinite(constant)):
        raise ValueError("diagram ODE requires finite drift rates")
    if (horizon - system.t_min) / max_step > _MAX_EVALUATIONS / 12:
        raise ValueError("diagram ODE cannot resolve the rate spline within its explicit step budget")
    color = float(kernel.temporal.lam != 0)
    beta = color / kernel.temporal.sigma_t
    if beta * (horizon - system.t_min) > _MAX_EVALUATIONS / 12:
        raise ValueError("diagram ODE cannot resolve this OU rate within its explicit step budget")
    if not np.isfinite(kernel.temporal.lam) or kernel.temporal.lam < 0:
        raise ValueError("diagram ODE requires finite nonnegative OU amplitude")
    amplitude_input = 0.0 if sigma is None else sigma.amplitude
    if np.iscomplexobj(amplitude_input):
        raise ValueError("diagram ODE requires real white noise")
    white_amount = np.asarray(amplitude_input, dtype=float)
    white = np.full(n, white_amount.item()) if white_amount.ndim == 0 else white_amount.diagonal()
    if not np.all(np.isfinite(white)) or np.any(white < 0):
        raise ValueError("diagram ODE requires finite nonnegative diagonal white noise")
    if white_amount.ndim == 2 and not np.array_equal(white_amount, np.diag(white)):
        raise ValueError("diagram ODE does not support component-mixing white noise")

    def rates(times):
        times = np.atleast_1d(times)
        gamma = rate_spline(times).T if rate_spline is not None else np.broadcast_to(
            constant[:, None], (n, times.size),
        )
        return np.concatenate((gamma, np.full((1, times.size), beta)), axis=0)

    def base_rhs(t, values):
        p, q, w = values.reshape(3, n)
        gamma = rates(t)[:-1, 0]
        return np.concatenate((2 * (q - gamma * p), color - (gamma + beta) * q, 1 - 2 * gamma * w))

    @lru_cache
    def noise_channel(component, distance):
        spatial = float(kernel.spatial(distance))
        strength = float(kernel.temporal.lam * spatial)
        if not np.isfinite(spatial) or not np.isfinite(strength):
            raise ValueError("diagram ODE requires finite spatial covariance factors")
        if strength == 0 and spatial != 0 and kernel.temporal.lam != 0:
            raise ValueError("diagram ODE cannot represent the colored covariance without rescaling")
        scale = max(abs(strength), float(white[component]))
        channel = None if scale == 0 else (
            component, strength / scale, white[component] / scale,
        )
        return channel, scale

    base = None if horizon == system.t_min else _checked_solve(
        base_rhs, (system.t_min, horizon), np.zeros(3 * n), rtol=rtol, atol=atol, dense_output=True,
        max_step=max_step,
    ).sol

    def covariances(keys):
        if not keys:
            return lambda times: np.empty((0, np.size(times)))
        component, strength, impulse, aux = (np.asarray(column) for column in zip(*keys))
        c = component.astype(int)
        strength = strength[:, None]
        aux = aux[:, None]
        impulse = impulse[:, None]

        def lookup(times):
            p, q, w = (np.zeros((3, n, np.size(times))) if base is None else base(times).reshape(3, n, -1))
            return np.where(aux, strength * q[c], strength * p[c] + impulse * w[c])

        return lookup

    scalar_response = type(response) in (_StaticIsoR, _TimeDepIsoR)
    isotropic = {"R": scalar_response, "C": scalar_response and bool(np.all(white == white[0]))}
    return rates, covariances, noise_channel, isotropic, max_step


def solve_diagram_curve(
    expansion, times, *, positions, component_pair=None, rtol=_RTOL, atol=_ATOL,
):
    """Solve the order-2 diagram curves at fixed pairs of observation times.

    The input time array is of shape (n, 2) and follows the observable's
    component order. Either column can be earlier, and the rows can be in
    any order. The returned array is (n, number of order-2 diagrams) in
    Expansion.diagrams order, including the existing MSR coupling and
    rational weights. Each diagram has two local time integrations.

    The ODE realizes native diagonal linear evolution, zero initial field,
    separable OU noise and optional component-diagonal constant white
    noise. It accepts static local quadratic drift and moment or connected
    expansions of two physical fields.
    """
    system = expansion.system
    observable = expansion.observable_repr
    if (len(observable) != 2 or any(op[0] != system.field.name for op in observable)
            or expansion.target not in ("moment", "connected")
            or 2 not in expansion.orders):
        raise ValueError("diagram ODE requires an order-2 moment or connected two-point expansion")
    if np.iscomplexobj(times):
        raise ValueError("diagram ODE observation times must be real")
    times = np.asarray(times, dtype=float)
    if (times.ndim != 2 or times.shape[1] != 2 or not len(times)
            or not np.all(np.isfinite(times)) or np.any(times < system.t_min)):
        raise ValueError("diagram ODE requires a nonempty (n, 2) array of times at or after t_min")
    if not (np.isfinite(rtol) and np.isfinite(atol) and rtol > 0 and atol > 0):
        raise ValueError("diagram ODE tolerances must be finite and positive")
    component_pair = _component_tuple(component_pair, observable, system.n_components, "diagram ODE")
    fixed = _component_indices(component_pair, observable)
    names = tuple(op[2] for op in observable)
    if len(set(names)) != 2 or set(positions) != set(names):
        raise ValueError("diagram ODE positions must name both distinct external labels")
    terms = expansion.diagrams(2)
    rates, make_covariances, noise_channel, isotropic, max_step = _covariance_model(
        system, float(np.max(times)), rtol, atol,
    )
    out = np.zeros((len(times), len(terms)))
    for i in range(2):
        subset = np.flatnonzero(times[:, i] < times[:, 1 - i] if i else times[:, 0] <= times[:, 1])
        if not subset.size or not terms:
            continue
        prefix, suffix, seeds, jump, outputs, keys, exponents = _compile(
            terms, system, fixed, positions, names[i], names[1 - i], noise_channel, isotropic,
        )
        if not seeds:
            continue
        covariances = make_covariances(keys)
        first, last = times[subset, i], times[subset, 1 - i]
        pref_shape = len(prefix.damping)
        after_shape = len(suffix.damping)
        pref_rhs = prefix.compile()
        suff_rhs = suffix.compile()
        mark = _Map.from_edges(after_shape, pref_shape, jump)
        finish = _Map.from_edges(len(terms), after_shape, outputs)
        z0 = np.zeros(pref_shape)
        z0[seeds] = 1.0
        pre = (
            _checked_solve(
                lambda t, z: pref_rhs(z[:, None], rates(t), covariances(t)).ravel(),
                (system.t_min, max(first)), z0, rtol=rtol, atol=atol, dense_output=True,
                max_step=max_step,
            ).sol if max(first) > system.t_min else None
        )
        # Normalize the independent post-mark intervals to one clock. Each
        # column evolves only at physical times inside its own interval.
        for start in range(0, len(subset), _BATCH_SIZE):
            sl = slice(start, start + _BATCH_SIZE)
            ends = last[sl]
            begins = first[sl]
            widths = ends - begins
            start_state = pre(begins) if pre is not None else np.broadcast_to(
                z0[:, None], (pref_shape, begins.size),
            )
            state = mark(start_state, covariances(begins))
            if np.any(widths):
                def rhs(s, values):
                    now = (1 - s) * begins + s * ends
                    derivative = suff_rhs(values.reshape(state.shape), rates(now), covariances(now))
                    return (derivative * widths).ravel()

                sol = _checked_solve(
                    rhs, (0, 1), state.ravel(), rtol=rtol, atol=atol, t_eval=(1,),
                    max_step=max_step / float(np.max(widths)),
                )
                state = sol.y[:, -1].reshape(state.shape)
            with np.errstate(over="ignore", under="ignore"):
                out[subset[sl]] = np.ldexp(finish(state, covariances(ends)).T, exponents)
    if not np.all(np.isfinite(out)):
        raise ValueError("diagram ODE produced nonfinite coefficients")
    return out

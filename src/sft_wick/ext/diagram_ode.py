"""Time curves of individual second-order local diagrams with diagonal OU noise."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Context, Decimal, DecimalException, localcontext
from fractions import Fraction
from functools import lru_cache
from itertools import permutations, product
from math import frexp, ldexp, prod, sqrt

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline, PPoly
from scipy.sparse import csr_matrix

from .._core.coupling import _resolve_index
from .._eval_guards import _has_complex_values
from .._indexed_coupling import _indexed_parts, _parts
from ..evaluate import DiagramIntegrand
from ..workflow.expansion import _component_indices, _component_tuple
from ..workflow.specs import (
    ConstantImpulse,
    DiagonalA,
    ExponentialTemporal,
    LocalVertex,
    SeparableTranslation,
    _separation,
)

__all__ = ["solve_diagram_curve"]

_BATCH_SIZE = 64
_MAX_STATES = 16_384
_MAX_EVALUATIONS = 30_000
_RTOL = 3e-11
_ATOL = 5e-13
_INITIAL_DENSE_STEP = 1e-4
# Beyond this depth, a seed-scaled absolute tolerance can control the
# step error long before it represents a decayed diagram contribution.
_MAX_UNSCALED_DEPTH = 4.0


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
    block_starts: list[int] = field(default_factory=list)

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

        def rhs(values, rates, covariance, *, decay=None):
            if decay is None:
                decay = np.einsum("ij,jk->ik", damping, rates)
            result = -decay * values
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
            suffix.block_starts.append(len(suffix.damping))
            stages = suffix
            edges = jump
        else:
            edges = stages.edges
        new_slots = stages.state(lines, after, n)
        edges.extend(_transfer(lines, active, slots, after, new_slots, event, cov_index))
        active, slots = after, new_slots


def _vertex_parts(value):
    """Preserve the precision and range of the original tensor scalar."""
    return Fraction(*value.real.as_integer_ratio()), Fraction(*value.imag.as_integer_ratio())


def _binary_weight(term, couplings, indices):
    """Reduce the signed MSR sum and round only its scaled mantissa."""
    try:
        real, imag = _indexed_parts(term, couplings, {}, indices, _parts, symbol_parts=_vertex_parts)
    except (OverflowError, ValueError) as exc:
        raise ValueError("diagram ODE requires finite real order-2 coefficients") from exc
    if imag:
        raise ValueError("diagram ODE requires finite real order-2 coefficients")
    if not real:
        return 0., 0

    numerator, denominator = real.numerator, real.denominator
    shift = abs(numerator).bit_length() - denominator.bit_length()
    if shift >= 0:
        denominator <<= shift
    else:
        numerator <<= -shift
    mantissa, exponent = frexp(numerator / denominator)
    return mantissa, exponent + shift


def _scaled_channel(channel):
    if channel is None:
        return None, 0
    component, colored, white = channel
    exponent = max(e for amplitude, e in (colored, white) if amplitude)
    strength = ldexp(colored[0], colored[1] - exponent)
    white_strength = ldexp(white[0], white[1] - exponent)
    if (colored[0] and not strength) or (white[0] and not white_strength):
        raise ValueError("diagram ODE covariance channels have incompatible numerical scales")
    return (component, strength, white_strength), exponent


def _routes(term, couplings, unit, fixed, spatial, groups, noise_channel):
    """Combine vertex, clock and covariance scales on each feasible route."""
    prop_indices = term.propagator_indices
    names = tuple(name for name, _ in prop_indices)
    for choice in np.ndindex(*(size for _, size in prop_indices)):
        indices = fixed | dict(zip(names, choice))

        def component(label):
            return 0 if label is None else _resolve_index(label, indices)

        route = []
        for prop in term.propagators:
            left, right = component(prop.index_left), component(prop.index_right)
            if left != right:
                break
            route.append((prop, left))
        else:
            mantissa, exponent = _binary_weight(term, couplings, indices)
            if not mantissa:
                continue
            # A zero vertex can eliminate a route before any spatial or
            # numerical covariance factor needs to be evaluated.
            raw_lines = []
            for prop, index in route:
                a, b = prop.spatial_left, prop.spatial_right
                if prop.kind == "R":
                    raw_lines.append((b, a, index, None))
                    continue
                distance = _separation(groups[spatial.direction_map[a]], groups[spatial.direction_map[b]])
                channel = noise_channel(index, distance)
                if channel is None:
                    break
                raw_lines.append((a, b, index, channel))
            else:
                # Each local vertex contributes one time measure.
                exponent += 2 * unit
                lines = []
                for start, end, index, raw_channel in raw_lines:
                    channel, scale_exponent = _scaled_channel(raw_channel)
                    exponent += scale_exponent
                    lines.append(_Line(start, end, index, channel))
                yield mantissa, exponent, tuple(lines)


def _compile(terms, system, couplings, unit, fixed, positions, early, late, noise_channel, isotropic):
    cov_keys = {}
    prefix, suffix = _Stages(), _Stages()
    seeds, jump, outputs = [], [], []
    exponents = np.zeros(len(terms), dtype=int)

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
        spatial = term.analyze_spatial()
        vertices = spatial.time_integration_vars
        if (len(vertices) != 2 or set(spatial.external_points) != {early, late}
                or spatial.equal_time_aliases or spatial.time_lags or spatial.r_absorbed_pairs
                or term.n_external_response or any(a == b for a, b in spatial.r_propagators)):
            raise ValueError("diagram ODE requires two local vertices and two physical external points")
        groups = DiagramIntegrand._resolve_group_x(spatial, positions, 0, where="diagram ODE")
        routes = tuple(_routes(term, couplings, unit, fixed, spatial, groups, noise_channel))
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


def _dense_solve(rhs, query_times, initial, *, rtol, atol, max_step):
    """Seed the dense trajectory on the shortest positive observation scale."""
    horizon = float(np.max(query_times))
    if horizon == 0:
        return None
    first_query = float(np.min(query_times, where=query_times > 0, initial=np.inf))
    # Evaluating very near the left edge of a long first interval can
    # lose the higher-order start-up terms through roundoff.
    # Start at the first positive observation or earlier, then let the
    # solver grow its step adaptively.
    return _checked_solve(
        rhs, (0., horizon), initial, rtol=rtol, atol=atol, dense_output=True,
        first_step=min(first_query, max_step, _INITIAL_DENSE_STEP), max_step=max_step,
    ).sol


def _balanced_suffix(
    suffix, rhs, rates, covariances, seed, block_for_row, begin, end, *, rtol, atol, max_step,
):
    """Evolve a deeply separated row in a sector-specific integrating factor."""
    damping = np.asarray(suffix.damping, dtype=float)
    starts = suffix.block_starts
    width = end - begin
    scale = np.maximum.reduceat(np.abs(seed), starts)
    active = scale > 0.
    initial = seed / np.where(active, scale, 1.)[block_for_row]
    size = seed.size

    def shifted_rhs(s, values):
        now = (1 - s) * begin + s * end
        local_rates = rates(now)[:, 0]
        decay = damping @ local_rates
        # For a causal sector z' = (-D + K) z, the substitution
        # z = exp(-∫m) u leaves the insertion matrix K unchanged and
        # replaces D by D-m. The slowest open-line state sets m.
        # The remaining diagonal rates are nonnegative, so the common
        # tail never becomes a numerically unstable growing solution.
        offset = np.minimum.reduceat(decay, starts)
        tail = rhs(
            values[:size, None], local_rates[:, None], covariances(now),
            decay=(decay - offset[block_for_row])[:, None],
        )
        return np.r_[tail[:, 0], offset] * width

    sol = _checked_solve(
        shifted_rhs, (0., 1.), np.r_[initial, np.zeros(len(starts))],
        rtol=rtol, atol=atol, t_eval=(1.,), max_step=max_step / width,
    )
    return sol.y[:size, -1], scale, sol.y[size:, -1]


def _read_balanced_suffix(
    outputs, state, scale, depth, block_for_row, covariance, exponents, atol,
):
    """Combine the common decay, cut weights and physical scales before rounding."""
    # An individual state's error can exceed the RMS step tolerance.
    # The integrating factor does not resolve residual scale disparities.
    resolution = 8. * sqrt(state.size + scale.size) * atol
    # Large physical prefactors can make tails visible even after a
    # double-precision exp has underflowed. Combine the sector readout
    # outside binary64 and round the diagram only at the end.
    with localcontext(Context(prec=48)):
        sums = [Decimal(0) for _ in exponents]
        lift = [Decimal(2) ** int(power) for power in exponents]
        attenuation = {}

        try:
            for target, source, factors, weight in outputs:
                block = block_for_row[source]
                entries = [float(covariance[k, 0]) for k in factors]
                if scale[block] == 0. or any(value == 0. for value in entries):
                    continue
                if abs(state[source]) <= resolution:
                    raise ValueError(
                        "diagram ODE cannot resolve the scaled suffix; use quadrature"
                    )
                if block not in attenuation:
                    attenuation[block] = (
                        Decimal.from_float(-float(depth[block])).exp()
                        * Decimal.from_float(float(scale[block]))
                    )
                contribution = (
                    attenuation[block] * Decimal.from_float(float(state[source]))
                    * Decimal.from_float(weight) * lift[target]
                )
                for value in entries:
                    contribution *= Decimal.from_float(value)
                sums[target] += contribution
        except DecimalException as exc:
            raise ValueError("diagram ODE cannot represent the scaled suffix") from exc
        return [float(value) for value in sums]


def _rate_bounds(splines, lo, hi):
    """Bound rates and resolve features of the native cubic splines."""
    if hi <= lo:
        return np.inf, 0.
    edges = splines[0].x
    active = (edges[:-1] < hi) & (edges[1:] > lo)
    widths = np.diff(edges)[active]
    if not widths.size:
        raise ValueError("diagram ODE has no native rate spline on the requested interval")
    max_step = np.inf
    max_rate = 0.
    for spline in splines:
        for order in range(4):
            coeff = np.abs(spline.derivative(order).c[:, active])
            powers = np.arange(coeff.shape[0] - 1, -1, -1)[:, None]
            envelope = float(np.max(np.sum(coeff * widths**powers, axis=0)))
            if not np.isfinite(envelope):
                raise ValueError("diagram ODE cannot represent rate spline derivatives")
            if order == 0:
                max_rate = max(max_rate, envelope)
            elif envelope > 0:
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
    return max_step, max_rate


def _scaled_clock(system, times, temporal):
    """Use an elapsed binary clock bounded by the duration and model rates."""
    origin = float(system.t_min)
    horizon = float(np.max(times))
    duration = horizon - origin
    if not np.isfinite(duration):
        raise ValueError("diagram ODE cannot represent the time span; rescale the clock")
    system._require_gamma_grid(horizon)
    linear = system._effective_linear
    if callable(linear.gamma):
        grid, gamma = linear._gamma_grid
    else:
        grid, gamma = None, linear._float_rates()
    if not np.all(np.isfinite(gamma)):
        raise ValueError("diagram ODE requires finite drift rates")
    isotropic = linear.is_iso_R
    n = system.n_components
    if isotropic:
        gamma = gamma[..., :1]
    elif gamma.shape[-1] != n:
        raise ValueError("diagram ODE requires one drift rate per component")

    unit = frexp(duration)[1] - 1 if duration else 0
    # A unit spans at most a few e-folding times. Using the whole
    # horizon on a long curve would shrink the saturated stage states.
    if temporal.lam:
        if duration / float(temporal.sigma_t) > _MAX_EVALUATIONS / 12:
            raise ValueError("diagram ODE cannot resolve this OU rate within its explicit step budget")
        unit = min(unit, frexp(temporal.sigma_t)[1] + 1)
    if max_rate := float(np.max(np.abs(gamma))):
        unit = min(unit, 2 - frexp(max_rate)[1])

    def elapsed(values):
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            result = np.ldexp(values - origin, -unit)
        if not np.all(np.isfinite(result)):
            raise ValueError("diagram ODE cannot represent the time span; rescale the clock")
        return result

    physical_times, inverse = np.unique(np.append(times, origin), return_inverse=True)
    normalized = elapsed(physical_times)
    if np.any(np.diff(normalized) <= 0):
        raise ValueError("diagram ODE cannot resolve distinct observation times; use a nearer time origin")
    normalized = normalized[inverse[:-1]].reshape(times.shape)
    with np.errstate(over="ignore", under="ignore"):
        scaled_gamma = np.ldexp(gamma, unit)
    if np.any((scaled_gamma == 0) & (gamma != 0)):
        raise ValueError("diagram ODE cannot represent the normalized drift rates")
    rate_spline = None
    max_step = np.inf
    rate_bound = float(np.max(np.abs(scaled_gamma)))
    if grid is not None:
        knots = elapsed(grid)
        if np.any(np.diff(knots) <= 0):
            raise ValueError("diagram ODE cannot resolve the native rate spline; use a nearer time origin")
        # Fit the same native cubic through the same samples in elapsed
        # coordinates. This avoids dimensional spline derivatives at tiny units.
        try:
            with np.errstate(over="raise", invalid="raise"):
                rate_spline = CubicSpline(knots, scaled_gamma, axis=0)
        except FloatingPointError as exc:
            raise ValueError("diagram ODE cannot represent the normalized rate spline") from exc
        max_step, rate_bound = _rate_bounds(
            [PPoly.construct_fast(rate_spline.c[:, :, i].copy(), knots)
             for i in range(gamma.shape[1])],
            0., float(np.max(normalized)),
        )
        if float(np.max(normalized)) / max_step > _MAX_EVALUATIONS / 12:
            raise ValueError("diagram ODE cannot resolve the rate spline within its explicit step budget")

    # The normalized OU auxiliary has the same units as its physical leg,
    # so its open-line transfer coefficient remains one in this clock.
    beta = ldexp(1.0, unit) / temporal.sigma_t if temporal.lam else 0.
    if temporal.lam and beta == 0:
        raise ValueError("diagram ODE cannot represent the normalized OU rate")

    def rates(values):
        values = np.atleast_1d(values)
        at_times = rate_spline(values).T if rate_spline is not None else scaled_gamma[:, None]
        all_components = np.broadcast_to(at_times, (n, values.size))
        return np.concatenate((all_components, np.full((1, values.size), beta)), axis=0)

    return normalized, unit, rates, beta, max_step, isotropic, max(rate_bound, beta)


def _covariance_model(system, times, rtol, atol):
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
    if not np.isfinite(kernel.temporal.lam) or kernel.temporal.lam < 0:
        raise ValueError("diagram ODE requires finite nonnegative OU amplitude")
    times, unit, rates, beta, max_step, scalar_response, rate_bound = _scaled_clock(
        system, times, kernel.temporal,
    )
    n = system.n_components
    color = float(kernel.temporal.lam != 0)
    amplitude_input = np.asarray(0.0 if sigma is None else sigma.amplitude)
    if _has_complex_values(amplitude_input):
        raise ValueError("diagram ODE requires real white noise")
    white_amount = np.asarray(amplitude_input, dtype=float)
    white = np.full(n, white_amount.item()) if white_amount.ndim == 0 else white_amount.diagonal()
    if not np.all(np.isfinite(white)) or np.any(white < 0):
        raise ValueError("diagram ODE requires finite nonnegative diagonal white noise")
    if white_amount.ndim == 2 and not np.array_equal(white_amount, np.diag(white)):
        raise ValueError("diagram ODE does not support component-mixing white noise")

    white_source = (white != 0).astype(float)

    def base_rhs(t, values):
        p, q, w = values.reshape(3, n)
        gamma = rates(t)[:-1, 0]
        return np.concatenate((
            2 * (q - gamma * p), color - (gamma + beta) * q, white_source - 2 * gamma * w,
        ))

    # Colored noise carries two factors of the time unit and white noise
    # carries one. Apply them as binary exponents before choosing a scale
    # for each OU/white channel. Neither lambda*T**2 nor T**2 need fit
    # into a float on their own.
    lam, lam_exp = frexp(kernel.temporal.lam)

    @lru_cache
    def noise_channel(component, distance):
        spatial = float(kernel.spatial(distance)) if lam else 0.
        if not np.isfinite(spatial):
            raise ValueError("diagram ODE requires finite spatial covariance factors")
        spatial, spatial_exp = frexp(spatial)
        colored, colored_exp = frexp(lam * spatial)
        colored_exp += lam_exp + spatial_exp + 2 * unit
        impulse, impulse_exp = frexp(float(white[component]))
        impulse_exp += unit
        if colored or impulse:
            return component, (colored, colored_exp), (impulse, impulse_exp)
        return None

    # Close to the origin the two time integrations and two covariances
    # give a fourth-order zero for white noise and up to sixth order for OU.
    # Subnormal stage states cannot be made accurate by restoring their
    # diagram's binary amplitude exponent after integration.
    earliest = float(np.min(times, where=times > 0, initial=np.inf))
    onset_degree = 6 if color else 4
    if (color or np.any(white_source)) and earliest < np.finfo(float).tiny ** (1 / onset_degree):
        raise ValueError(
            "diagram ODE observation times span too many scales; "
            "group observations by elapsed time or use quadrature for widely separated pairs"
        )
    base = _dense_solve(base_rhs, times, np.zeros(3 * n), rtol=rtol, atol=atol, max_step=max_step)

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

    isotropic = {"R": scalar_response, "C": scalar_response and bool(np.all(white == white[0]))}
    return times, unit, rates, covariances, noise_channel, isotropic, max_step, rate_bound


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
    expansions of two physical fields. Solver tolerances apply in elapsed
    time units and to internally scaled states. Widely separated times
    use a decay-adjusted solve per pair. If a normalized sector still
    drops below the solver's resolution, the method raises ValueError.
    """
    system = expansion.system
    observable = expansion.observable_repr
    if (len(observable) != 2 or any(op[0] != system.field.name for op in observable)
            or expansion.target not in ("moment", "connected")
            or 2 not in expansion.orders):
        raise ValueError("diagram ODE requires an order-2 moment or connected two-point expansion")
    times = np.asarray(times)
    if _has_complex_values(times):
        raise ValueError("diagram ODE observation times must be real")
    times = np.asarray(times, dtype=float)
    if (times.ndim != 2 or times.shape[1] != 2 or not len(times)
            or not np.isfinite(system.t_min) or not np.all(np.isfinite(times))
            or np.any(times < system.t_min)):
        raise ValueError("diagram ODE requires a nonempty (n, 2) array of times at or after t_min")
    if (_has_complex_values(np.asarray(rtol)) or _has_complex_values(np.asarray(atol))
            or not (np.isfinite(rtol) and np.isfinite(atol) and rtol > 0 and atol > 0)):
        raise ValueError("diagram ODE tolerances must be real, finite and positive")
    component_pair = _component_tuple(component_pair, observable, system.n_components, "diagram ODE")
    fixed = _component_indices(component_pair, observable)
    names = tuple(op[2] for op in observable)
    if len(set(names)) != 2 or set(positions) != set(names):
        raise ValueError("diagram ODE positions must name both distinct external labels")
    terms = expansion.diagrams(2)
    times, unit, rates, make_covariances, noise_channel, isotropic, max_step, rate_bound = _covariance_model(
        system, times, rtol, atol,
    )
    out = np.zeros((len(times), len(terms)))
    if not terms or not np.any(times):
        return out

    couplings = system.build_coupling_values()
    for i in range(2):
        subset = np.flatnonzero(times[:, i] < times[:, 1 - i] if i else times[:, 0] <= times[:, 1])
        if not subset.size:
            continue
        prefix, suffix, seeds, jump, outputs, keys, exponents = _compile(
            terms, system, couplings, unit, fixed, positions, names[i], names[1 - i], noise_channel, isotropic,
        )
        if not seeds:
            continue
        covariances = make_covariances(keys)
        first, last = times[subset, i], times[subset, 1 - i]
        pref_shape = len(prefix.damping)
        after_shape = len(suffix.damping)
        pref_rhs = prefix.compile()
        suff_rhs = suffix.compile()
        block_sizes = np.diff(np.r_[suffix.block_starts, after_shape])
        block_for_row = np.repeat(np.arange(len(block_sizes)), block_sizes)
        mark = _Map.from_edges(after_shape, pref_shape, jump)
        finish = _Map.from_edges(len(terms), after_shape, outputs)
        z0 = np.zeros(pref_shape)
        z0[seeds] = 1.0
        pre = _dense_solve(
            lambda t, z: pref_rhs(z[:, None], rates(t), covariances(t)).ravel(),
            first, z0, rtol=rtol, atol=atol, max_step=max_step,
        )
        # Isolate exponentially separated observations from the ordinary
        # batch. Their common decay is restored only at the readout.
        decay_bound = rate_bound * max(map(sum, suffix.damping))
        with np.errstate(over="ignore"):
            strong = (last - first) * decay_bound > _MAX_UNSCALED_DEPTH
        for index in np.flatnonzero(strong):
            begin, end = first[index], last[index]
            start_state = pre(begin) if pre is not None else z0
            seed = mark(start_state[:, None], covariances(begin))[:, 0]
            state, scale, depth = _balanced_suffix(
                suffix, suff_rhs, rates, covariances, seed, block_for_row, begin, end,
                rtol=rtol, atol=atol, max_step=max_step,
            )
            out[subset[index]] = _read_balanced_suffix(
                outputs, state, scale, depth, block_for_row, covariances(end), exponents, atol,
            )
        # Normalize the remaining post-mark intervals to one clock. Each
        # column evolves only at elapsed times inside its own interval.
        ordinary = np.flatnonzero(~strong)
        for start in range(0, len(ordinary), _BATCH_SIZE):
            sl = ordinary[start:start + _BATCH_SIZE]
            ends = last[sl]
            begins = first[sl]
            widths = ends - begins
            start_state = pre(begins) if pre is not None else np.broadcast_to(
                z0[:, None], (pref_shape, begins.size),
            )
            state = mark(start_state, covariances(begins))
            if np.any(widths):
                # The suffix is homogeneous and its causal sectors are
                # independent. Set the absolute tolerance on the scale of
                # each sector's marked seed, even for very unequal observations.
                scale = np.maximum.reduceat(np.abs(state), suffix.block_starts, axis=0)[block_for_row]
                scale[scale == 0] = 1.

                def rhs(s, values):
                    now = (1 - s) * begins + s * ends
                    derivative = suff_rhs(values.reshape(state.shape), rates(now), covariances(now))
                    return (derivative * widths).ravel()

                sol = _checked_solve(
                    rhs, (0, 1), (state / scale).ravel(), rtol=rtol, atol=atol, t_eval=(1,),
                    max_step=max_step / float(np.max(widths)),
                )
                state = sol.y[:, -1].reshape(state.shape) * scale
            with np.errstate(over="ignore", under="ignore"):
                out[subset[sl]] = np.ldexp(finish(state, covariances(ends)).T, exponents)
    if not np.all(np.isfinite(out)):
        raise ValueError("diagram ODE produced nonfinite coefficients")
    return out

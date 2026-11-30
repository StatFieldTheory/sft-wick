"""Certified spot evaluations of finite-start OU diagrams and Poisson cumulants."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral

from .._ball_result import Enclosure, working_precision

__all__ = [
    "Enclosure",
    "CertifiedResult",
    "evaluate",
    "evaluate_ir",
    "filtered_poisson_cumulant",
]


@dataclass(frozen=True)
class CertifiedResult:
    """Total accumulated in ball arithmetic and individual diagram rows."""

    total: Enclosure
    per_diagram: tuple[dict, ...]


def _check_rule(backend, n_gauss):
    if backend != "arb":
        raise ValueError("the certified backend is 'arb'")
    if n_gauss is not None and (
        isinstance(n_gauss, bool) or not isinstance(n_gauss, Integral) or n_gauss < 1
    ):
        raise ValueError("n_gauss must be None or a positive integer")


def _check_window(origin, final, times):
    if not all(isfinite(t) and t >= origin for t in (final, *(times or {}).values())):
        raise ValueError("certified times must be finite and at or after t_min")


def evaluate(
    expansion,
    propagators,
    *,
    positions,
    t_final,
    component_pair=None,
    orders=None,
    vertex_types=None,
    external_times=None,
    integrate_over=None,
    backend="arb",
    n_gauss=None,
    precision=192,
    report_bits=44,
):
    """Enclose selected moment or connected diagrams of a static local OU model.

    Inputs are the represented binary parameters of the built-in propagators
    and local vertices. With n_gauss=None the exponential-polynomial term
    table is integrated analytically. An integer selects certified panel GL.
    precision sets working bits. report_bits sets the relative reporting radius
    in bits; None gives the tight outward-rounded binary64 endpoints.
    """
    from ..workflow import expansion as selection
    from ..workflow.specs import ConstantImpulse
    from ..evaluate import _read_integrate_over_once

    _check_rule(backend, n_gauss)
    system, cache = expansion.system, propagators.cache
    if (
        expansion.target not in ("moment", "connected")
        or system.initial_state is not None
        or system.nonlocal_vertices
        or system.grouped_vertices
        or system.km_vertices
        or (
            system.noise.sigma2 is not None
            and type(system.noise.sigma2) is not ConstantImpulse
        )
    ):
        raise ValueError(
            "certified expansion evaluation requires static local OU vertices and additive noise"
        )
    if (
        cache.model.n_components != system.n_components
        or cache.model.t_min != system.t_min
    ):
        raise ValueError(
            "expansion and propagator cache disagree on component count or t_min"
        )
    _check_window(system.t_min, t_final, external_times)
    order_list, _, tasks = expansion._selection(
        orders, vertex_types, "certified.evaluate"
    )
    terms = [task[3] for task in tasks]
    components = selection._component_tuple(
        component_pair,
        expansion.observable_repr,
        system._observable_components,
        "certified.evaluate",
    )
    pins = selection._component_indices(components, expansion.observable_repr)
    integrate_over = _read_integrate_over_once(integrate_over)
    selection._guard_point_names(
        expansion, propagators, terms, positions, "certified.evaluate"
    )
    selection._guard_single_site(expansion, terms, positions)
    selection._guard_table_reach(
        expansion,
        propagators,
        positions,
        t_final,
        external_times,
        selection._reads_R(expansion, order_list),
        "certified.evaluate",
    )
    # A covariance declared diagonal in the symbolic expansion can already
    # have removed assignments, even when the native cache retains them.
    cov = cache.c_value_fn
    white = getattr(cov, "sigma2", None)
    if (
        (expansion.diag_C or cache.model.diag_C)
        and white is not None
        and any(v for i, row in enumerate(white) for j, v in enumerate(row) if i != j)
    ):
        raise ValueError("diagonal covariance conflicts with off-diagonal white noise")

    with working_precision(precision, report_bits):
        from flint import arb
        from .._ball_ou import diagram_ball, _native_model, require_source_parameters

        require_source_parameters(system, *_native_model(cache))
        couplings = {v.name: v.coupling for v in system.vertices}
        total, rows = arb(0), []
        for order, index, label, term in tasks:
            value = diagram_ball(
                term,
                couplings,
                pins,
                cache,
                positions=positions,
                t_final=t_final,
                t_min=system.t_min,
                external_times=external_times,
                integrate_over=integrate_over,
                n_gauss=n_gauss,
                bare_local=True,
            )
            total += value
            bounds = Enclosure.from_ball(value, report_bits)
            rows.append(
                dict(
                    order=order,
                    diagram_idx=index,
                    vertex_type=label,
                    value=float(value.mid()),
                    lo=bounds.lo,
                    hi=bounds.hi,
                    tight_lo=bounds.tight_lo,
                    tight_hi=bounds.tight_hi,
                    certified=True,
                )
            )
        return CertifiedResult(Enclosure.from_ball(total, report_bits), tuple(rows))


def evaluate_ir(
    record,
    propagators,
    coupling_values,
    *,
    fixed_indices=None,
    backend="arb",
    n_gauss=None,
    precision=192,
    report_bits=44,
):
    """Enclose one WickIR term with stored coordinates and MSR-adjusted tensors.

    Export the record with t_final, positions and the evaluation time convention.
    Supply the component pins for the observable by their symbolic names.
    """
    from .._core.expressions import count_r
    from ..ir import from_ir, to_ir

    _check_rule(backend, n_gauss)
    term = from_ir(record)
    n_response = count_r(term.propagators)
    internal = set(term.integration_vars)
    # Absorbed edges still carry phase, and a swept observable stays external.
    n_external_response = sum(
        edge.kind == "R" and edge.spatial_right not in internal
        for edge in term.propagators
    )
    if (term.n_response, term.n_external_response) != (n_response, n_external_response):
        raise ValueError(
            "WickIR response counts disagree with diagram edges: "
            f"expected n_response={n_response} and n_external_response={n_external_response}"
        )

    cfg = record["evaluation"]
    conv = record["conventions"]
    time = conv["observable_time"]
    cache = propagators.cache
    n = cache.model.n_components
    if cfg.get("n_components", n) != n or (conv["iso_R"] and not cache.model.iso_R):
        raise ValueError("WickIR component or response convention conflicts with cache")
    summed = set()
    for label, size in term.summation_indices:
        if size != n:
            raise ValueError(f"WickIR summation index {label!r} has dimension {size}, expected {n}")
        if label in summed:
            raise ValueError(f"duplicate WickIR summation index {label!r}")
        summed.add(label)
    if cfg["t_final"] is None:
        raise ValueError("certified WickIR evaluation requires t_final")
    _check_window(time["t_min"], cfg["t_final"], cfg["external_times"])
    # Rebuild the structural checks from the edges, including dimension-
    # dependent rejections on old records with unspecified component count.
    checked = to_ir(
        term,
        target=conv["target"],
        iso_R=conv["iso_R"],
        iso_C=conv["iso_C"],
        t_min=time["t_min"],
        integrate_over=time["integrate_over"],
        t_final=cfg["t_final"],
        positions=cfg["positions"],
        external_times=cfg["external_times"],
        n_components=n,
    )
    stored_rejection = cfg.get("rejection")
    # Older exporters could round integer coordinates in a mixed vector.
    # Recheck their position diagnostic against the exact coordinates.
    legacy_position_check = (
        isinstance(stored_rejection, dict)
        and stored_rejection.get("code") == "r_group_position_conflict"
    )
    if checked["evaluation"]["rejection"] or (stored_rejection and not legacy_position_check):
        raise ValueError("WickIR diagram is rejected for this evaluation context")
    if checked["spatial_structure"] != record["spatial_structure"]:
        raise ValueError("WickIR spatial structure disagrees with diagram edges")
    with working_precision(precision, report_bits):
        from .._ball_ou import _native_model, diagram_ball, require_isotropic_covariance

        if conv["iso_C"]:
            require_isotropic_covariance(*_native_model(cache))
        value = diagram_ball(
            term,
            coupling_values,
            fixed_indices or {},
            cache,
            positions=cfg["positions"],
            t_final=cfg["t_final"],
            t_min=time["t_min"],
            external_times=cfg["external_times"],
            integrate_over=time["integrate_over"],
            n_gauss=n_gauss,
        )
        return Enclosure.from_ball(value, report_bits)


def filtered_poisson_cumulant(
    positions, times, *, nu, h, sigma_x, sigma_t, gamma, precision=192, report_bits=44
):
    """Connected field cumulant for a one-dimensional exponential shot-noise kernel.

    The stationary Poisson source has rate nu and constant mark h. Its spatial
    and causal temporal pulses decay on scales sigma_x and sigma_t. The
    field starts at zero at time zero and its retarded response decays at gamma.
    """
    with working_precision(precision, report_bits):
        from .._ball_poisson import poisson_ball

        value = poisson_ball(positions, times, nu, h, sigma_x, sigma_t, gamma)
        return Enclosure.from_ball(value, report_bits)

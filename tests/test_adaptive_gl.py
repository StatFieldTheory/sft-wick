"""Convergence of diagram quadrature against a separable analytic covariance."""

from pathlib import Path

import numpy as np
import pytest

from sft_wick.workflow.config import build_system, load_workflow_config, run_workflow


CONFIG = Path(__file__).resolve().parents[1] / "examples" / "quickstart.yaml"


@pytest.mark.parametrize("split", [False, True])
def test_auto_resolves_the_physical_clock_on_each_piece(split):
    import sft_wick as sw

    origin = 2.0**30
    duration = np.spacing(origin)
    for start in (0.0, origin):
        def covariance(_x, t, _y, s):
            u, v = (t-start)/duration, (s-start)/duration
            if split:
                u, v = np.clip(u, 0., 1.), np.clip(v, 0., 1.)
                value = (1 + 4*u*(1-u)/duration) * (1 + 4*v*(1-v)/duration)
                return (value + np.minimum(t-start, s-start))[..., None, None]
            return (1 + 16*u*(1-u)*v*(1-v))[..., None, None]

        covariance.has_diagonal_kink = split
        end = start + (1.0 if split else duration)
        config = load_workflow_config(CONFIG)
        system = sw.System(sw.FieldSpec("phi", 1), sw.DiagonalA([0.]),
                           noise=build_system(config.system).noise, t_min=start)
        exp = system.expand(("phi(x)", "phi(y)"), orders=[0])
        props = system.propagators(end, c_closed_form=covariance,
                                   c_closed_form_vectorized=True, c_closed_form_only=True)
        opts = dict(positions={"x": 0., "y": 0.}, integrate_over="all", method="gauss_legendre",
                    t_final=end, n_gauss="auto")
        if split:
            opts.update(integrate_over={"x"}, external_times={"y": start + duration})
        if start:
            with pytest.raises(ValueError, match="clock"):
                exp.evaluate(props, **opts)
        else:
            result = exp.evaluate(props, **opts)
            exact = 1 + 2/3 + duration - duration**2/2 if split else (13/9)*duration**2
            assert abs(result.total - exact) <= result.error


def _rank_one_covariance(duration, rate, *, initial=False, floor=0.0):
    """A rank-one kernel with a boundary layer of width duration / rate."""
    cfg = load_workflow_config(CONFIG)
    system = build_system(cfg.system)
    expansion = system.expand(cfg.expand.observable, orders=[0])

    def covariance(_x, t, _y, s):
        lag = (t + s) / duration if initial else (1.0 - t / duration) + (1.0 - s / duration)
        return (floor + np.exp(-rate * lag))[..., None, None] * np.eye(system.n_components)

    covariance.has_diagonal_kink = False
    props = system.propagators(t_max=duration, c_closed_form=covariance,
                               c_closed_form_only=True, c_closed_form_vectorized=True)
    return expansion.evaluate(props, positions={"x": 0.0, "y": 0.0}, t_final=duration,
                              method="gauss_legendre", n_gauss="auto", gl_tol=1e-5,
                              integrate_over="all", component_pair=(0, 0))


@pytest.mark.parametrize("duration", [1.0, 7.0])
def test_adaptive_diagram_error_and_time_units(duration):
    result = _rank_one_covariance(duration, rate=100)
    reference = (duration * -np.expm1(-100.0) / 100.0) ** 2
    row, = result.per_diagram
    actual = abs(result.total - reference)
    assert actual <= row["error"] <= 10 * actual
    assert row["error"] <= 1e-5 * abs(row["value"])
    assert row["n_gauss_checked"] > row["n_gauss_used"] > 0
    assert result.error == row["error"]


def test_all_zero_samples_do_not_resolve_a_nonzero_covariance():
    with pytest.raises(ValueError, match="sampled only zeros"):
        _rank_one_covariance(1.0, rate=1e14)


def test_auto_sweep_retains_diagram_orders_and_sums_absolute_errors():
    cfg = load_workflow_config(CONFIG, overrides={
        "sweep.method": "gauss_legendre", "sweep.n_gauss": "auto", "sweep.gl_tol": 1e-4,
        "sweep.positions_grid.y": [0.0], "sweep.t_final_grid": [1.0],
    })
    sweep, totals = run_workflow(cfg, progress=False)
    for group in totals.to_dict("records"):
        rows = [row for row in sweep.rows if all(row[col] == group[col]
                for col in (*sweep.component_keys, "order"))]
        assert group["error"] == pytest.approx(sum(row["error"] for row in rows))
        assert all(row["n_gauss_used"] <= row["n_gauss_checked"] for row in rows)
        assert group["error_kind"] == "gl_auto"


def test_causality_proves_zero_for_reversed_external_times():
    from .test_gl_chunked_integration import T_MIN, _linear_chain

    expansion, props, _, _ = _linear_chain()
    with pytest.warns(UserWarning, match="response leg"):
        result = expansion.evaluate(
            props, positions={"x": 0.0, "y": 0.0}, component_pair=(0, 0),
            t_final=T_MIN + 0.4, external_times={"y": T_MIN + 0.75}, orders=[1],
            method="gauss_legendre", n_gauss="auto",
        )
    assert result.total == result.error == 0.0


@pytest.mark.parametrize("rate", [600.0, 10_000.0])
def test_initial_boundary_layer_with_a_smooth_nonzero_background(rate):
    floor = 36.0 / rate**2
    result = _rank_one_covariance(1.0, rate, initial=True, floor=floor)
    reference = floor + (-np.expm1(-rate) / rate)**2
    assert abs(result.total - reference) <= result.error <= 1e-5 * abs(result.total)


@pytest.mark.parametrize(("pulse", "clocks"), [(True, 2), (False, 2), (True, 4)],
                         ids=["interior-pulse", "oscillatory", "shifted-four-clock-pulse"])
def test_unresolved_smooth_covariance_returns_accurately_or_refuses(pulse, clocks):
    from dataclasses import replace
    from math import erf, pi, sqrt

    cfg = load_workflow_config(CONFIG)
    system = build_system(cfg.system)
    labels = "xyzw"[:clocks]
    fields = [f"phi_{index}({label})" for index, label in zip("abcd", labels)]
    expansion = system.expand(fields, orders=[0])
    expansion = replace(expansion, dts_by_order={0: expansion.diagrams(0)[:1]})
    centers = (.75, .75) if clocks == 2 else (.18, .82, .82, .18)
    positions = dict(zip(labels, centers))
    width, cycles = (.02 if clocks == 2 else .005), 31.5
    # Reflected centers have the same Gaussian area on the unit interval.
    area = width * sqrt(pi/2) * (erf((1-centers[0])/(sqrt(2)*width)) + erf(centers[0]/(sqrt(2)*width)))
    truth = (.1 + area**2)**(clocks//2) if pulse else 1 + np.sinc(cycles)**2

    def covariance(x, t, y, s):
        if pulse:
            value = .1 + np.exp(-.5 * (((t-x)/width)**2 + ((s-y)/width)**2))
        else:
            value = 1 + np.cos(2*pi*cycles*(t-s))
        return value[..., None, None] * np.eye(system.n_components)

    covariance.has_diagonal_kink = False
    props = system.propagators(t_max=1, c_closed_form=covariance, c_closed_form_only=True,
                               c_closed_form_vectorized=True)
    try:
        result = expansion.evaluate(props, positions=positions, t_final=1., integrate_over="all",
                                    component_pair=(0,)*clocks, method="gauss_legendre", n_gauss="auto")
    except ValueError as exc:
        assert "automatic GL" in str(exc) and "budget" in str(exc)
    else:
        assert abs(result.total - truth) <= result.error <= 1e-4 * abs(result.total)


def test_split_auto_rule_credits_nodes_before_evaluating_a_batch(monkeypatch):
    from sft_wick import _adaptive_gl

    cfg = load_workflow_config(CONFIG)
    system = build_system(cfg.system)
    expansion = system.expand(cfg.expand.observable, orders=[0])
    batches = []

    def covariance(_x, t, _y, s):
        batches.append(np.size(t))
        return np.exp(-abs(t-s))[..., None, None] * np.eye(system.n_components)

    covariance.has_diagonal_kink = True
    props = system.propagators(t_max=1, c_closed_form=covariance, c_closed_form_only=True,
                               c_closed_form_vectorized=True)
    batches.clear()
    monkeypatch.setattr(_adaptive_gl, "_MAX_POINTS", 16)
    with pytest.raises(ValueError, match="budget"):
        expansion.evaluate(props, positions={"x": 0., "y": 0.}, t_final=1.,
                           integrate_over="all", component_pair=(0, 0),
                           method="gauss_legendre", n_gauss="auto")
    assert sum(batches) == 16


def test_translated_three_clock_cumulant_needs_full_dimensional_confirmation():
    from math import erf, pi, sqrt

    import sft_wick as sw

    locations, width = (.25, .50, .75), .02

    def cumulant(x, t):
        pulse = np.exp(-.5 * sum(((ti - xi) / width)**2 for xi, ti in zip(x, t)))
        return (.1 + pulse)[..., None, None, None]

    cumulant.has_coincident_time_kinks = False
    system = sw.System(
        field=sw.FieldSpec("phi", 1), linear=sw.DiagonalA([0.]),
        noise=sw.GaussianNoise(kappa2=sw.SeparableTranslation(
            temporal=sw.ExponentialTemporal(lam=.05, sigma_t=.3),
            spatial=sw.ExponentialSpatial(sigma_x=1.))),
        nonlocal_vertices=[sw.NonLocalVertex("K", order=3, coupling=cumulant,
                                             coupling_vectorized=True, already_R_contracted=True)],
    )
    props = system.propagators(t_max=1., c_closed_form="auto", c_closed_form_only=True)
    expansion = system.expand(("phi(x)", "phi(y)", "phi(z)"), orders=[1])
    result = expansion.evaluate(props, positions=dict(zip("xyz", locations)), t_final=1.,
                                integrate_over="all", method="gauss_legendre", n_gauss="auto")
    areas = [width * sqrt(pi/2) * (erf((1-x)/(sqrt(2)*width)) + erf(x/(sqrt(2)*width)))
             for x in locations]
    assert abs(result.total - (.1 + np.prod(areas))) <= result.error <= 1e-4 * abs(result.total)

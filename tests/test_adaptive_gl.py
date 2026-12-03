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


_START, _END = 0.4, 2.0
_NARROW, _EVERYWHERE = (1.3, 1.3003), (0.0, 3.0)


def _banded(coupling, band, rates=None):
    """phi' = -rate phi + F phi phi + noise.  C is nonzero in ``band`` and at the end."""
    import sft_wick as sw

    n = len(coupling)
    rates = 0.5 + 0.1 * np.arange(n) if rates is None else rates
    shape = np.eye(n) + 0.2

    def covariance(_x, t, _y, s):
        on_t, on_s = (((band[0] < u) & (u < band[1])) | (u == _END)
                      for u in (np.asarray(t), np.asarray(s)))
        return (on_t & on_s)[..., None, None] * shape

    covariance.has_diagonal_kink = False
    noise = build_system(load_workflow_config(CONFIG).system).noise
    system = sw.System(sw.FieldSpec("phi", n), sw.DiagonalA(list(rates)), noise,
                       vertices=[sw.LocalVertex("F", coupling)], t_min=_START)
    props = system.propagators(_END, c_closed_form=covariance, c_closed_form_only=True,
                               c_closed_form_vectorized=True, diag_C=False, progress=False)
    return system, props, rates, shape


def _banded_pair(coupling, band):
    """Order-2 <phi_a phi_0>, a the last component: system, propagators, expansion, reference.

    The reference is second-order perturbation theory of the equation of
    motion with SciPy time integrals.  Component 0 must not be driven.
    """
    system, props, rates, shape = _banded(coupling, band)
    expansion = system.expand(("phi_a(x)", "phi_b(y)"), orders=[2], diag_R=True, diag_C=False,
                              progress=False)
    return system, props, expansion, _chain_integral(coupling, coupling, band, rates, shape)


def _chain_integral(outer, inner, band, rates, shape):
    """The reference of ``_banded_pair`` with distinct outer and inner vertices.

    It is linear in each, so the derivative along ``e`` of the order-2 value
    at ``F`` is ``_chain_integral(e, F, ...) + _chain_integral(F, e, ...)``.
    Object arrays of ``Fraction`` make the vertex sums exact, and ``fsum``
    keeps a small term beside two that cancel, on every Python version.
    """
    from math import fsum

    from scipy.integrate import dblquad

    moments = sum(np.einsum(rule, inner, shape, shape[0])
                  for rule in ("imn,mn,k->ik", "imn,mk,n->ik", "imn,nk,m->ik"))
    strengths = np.sum((outer[-1] + outer[-1].T) * moments, axis=1)
    lo, hi = max(band[0], _START), min(band[1], _END)
    return fsum(
        float(strengths[i]) * dblquad(lambda s, t: np.exp(-rates[-1]*(_END-t) - rates[i]*(t-s)),
                                      lo, hi, lo, lambda t: t, epsabs=0.0, epsrel=1e-11)[0]
        for i in np.flatnonzero(strengths)
    )


def _driven_coupling(kind, n):
    coupling, half = np.zeros((n, n, n)), n // 2
    if kind != "zero-tensor":
        # The first half drives the second, so F[a,i,j] F[i,k,l] = 0.
        coupling[half:, :half, :half] = np.random.default_rng(1).uniform(
            0.2, 1.0, (n - half, half, half))
    if kind == "one-link":
        # F[a,1,j] F[1,0,0] is nonzero, and its permutation F[a,j,1] F[1,0,0] is 0.
        coupling[1, 0, 0] = 0.5
        coupling[half:, :, 1] = 0.0
    return coupling


@pytest.fixture
def contracted(monkeypatch):
    """Contract every factorized call; building the dense coefficient fails."""
    import sft_wick._dense_contraction as dense
    import sft_wick._factorized_coupling as factorized

    def build(*_args):
        pytest.fail("the dense coefficient was built")

    monkeypatch.setattr(dense, "backend_is_cheaper", lambda backend, ordered: True)
    monkeypatch.setattr(factorized, "_materialize", build)


@pytest.mark.parametrize("counted", [True, False], ids=["counted", "lower-bound"])
@pytest.mark.parametrize("n", [4, 17])
@pytest.mark.parametrize("kind", ["zero-tensor", "vanishing-product", "one-link"])
def test_only_a_proved_zero_coefficient_excuses_all_zero_samples(
    kind, n, counted, contracted, monkeypatch
):
    from dataclasses import replace

    if not counted:  # A count of 0 nonzero entries can be a lower bound.
        monkeypatch.setattr("sft_wick._factorized_coupling.coefficient_pattern",
                            lambda *_args: (0, None))
    coupling = _driven_coupling(kind, n)

    def evaluate(props, expansion, n_gauss):
        return expansion.evaluate(props, positions={"x": 0.0, "y": 0.0}, t_final=_END,
                                  component_pair=(n - 1, 0), method="gauss_legendre",
                                  n_gauss=n_gauss, contraction_backend="factorized")

    _, props, expansion, value = _banded_pair(coupling, _EVERYWHERE)
    assert evaluate(props, expansion, 16).total == pytest.approx(value, rel=1e-10, abs=0.0)
    _, props, expansion, value = _banded_pair(coupling, _NARROW)
    assert (value > 1e-9) == (value != 0.0) == (kind == "one-link")
    # The zero blocks do not depend on n, so small ordered coefficients decide.
    small, _, terms, _ = _banded_pair(_driven_coupling(kind, 4), _NARROW)
    nonzero = [np.any(term.build_integrand(small.build_coupling_values(), {"a": 3, "b": 0})
                      .coupling_array) for term in terms.diagrams(2)]
    assert any(nonzero) == (kind == "one-link")
    for k, refused in enumerate(nonzero):
        one = replace(expansion, dts_by_order={2: expansion.diagrams(2)[k:k+1]})
        if refused:
            with pytest.raises(ValueError, match="sampled only zeros"):
                evaluate(props, one, "auto")
        else:
            result = evaluate(props, one, "auto")
            assert result.total == result.error == 0.0


#: The smallest magnitude of a coupling entry that is not extreme at order 3 or less.
_SMALLEST_ORDINARY = 2.0**-256


def _smallest_entry_at(coupling, magnitude):
    """``coupling`` rescaled so that its smallest nonzero entry is ``magnitude``."""
    present = np.abs(coupling) > 0
    scaled = coupling * (magnitude / np.min(np.abs(coupling[present])))
    smallest = np.unravel_index(np.argmin(np.where(present, np.abs(coupling), np.inf)),
                                coupling.shape)
    scaled[smallest] = np.copysign(magnitude, coupling[smallest])
    return scaled


def _cancelling_pair(n, tiny):
    """F and a direction e with sum_m F[n-1,m,0] e[m,0,0] = 1/2 + tiny/2 - 1/2."""
    coupling, direction = np.zeros((n, n, n)), np.zeros((n, n, n))
    for m, (f, e) in enumerate(zip((0.0, 0.5, 0.5, -0.5), (0.0, 1.0, tiny, 1.0))):
        coupling[n - 1, m, 0] = coupling[n - 1, 0, m] = f
        direction[m, 0, 0] = e
    return coupling, direction


@pytest.mark.parametrize("path", ["ordinary", "extreme", "close-rates", "cancelling"])
@pytest.mark.parametrize("zero", [False, True], ids=["nonzero", "zero"])
def test_sensitivity_proves_a_zero_coefficient_from_its_original_factors(path, zero):
    # One ulp below the smallest ordinary magnitude, nearly equal rates, or a
    # component sum that rounds to 0 make the marked integral keep its exact
    # factors beside a zero placeholder or a rounded coupling array.
    from fractions import Fraction
    from math import fsum

    import sft_wick as sw

    n = 4
    rates = 0.5 + {"close-rates": 1e-9, "cancelling": 0.0}.get(path, 0.1) * np.arange(n)
    if path == "cancelling":
        coupling, direction = _cancelling_pair(n, 0.0 if zero else 2.0**-60)
        params = {"d": sw.Insertion(sw.LocalVertex("e", direction), replaces="F")}
    else:
        coupling = _driven_coupling("one-link", n)
        if path != "close-rates":
            coupling = _smallest_entry_at(coupling, _SMALLEST_ORDINARY if path == "ordinary"
                                          else np.nextafter(_SMALLEST_ORDINARY, 0.0))
        entry = (2, 0, 0) if zero else (1, 0, 0)
        direction = np.zeros_like(coupling)
        direction[entry] = 1.0
        params = {"d": ("F", *entry)}
    exact = np.vectorize(Fraction.from_float, otypes=[object])

    def derivative(band, n_gauss):
        system, props, _, shape = _banded(coupling, band, rates)
        # The order-2 value is bilinear in the outer and the inner vertex.
        reference = fsum(_chain_integral(exact(outer), exact(inner), band, rates, exact(shape))
                         for outer, inner in ((direction, coupling), (coupling, direction)))
        return reference, lambda: system.sensitivity(
            ("phi_a(x)", "phi_b(y)"), params, orders=[2], propagators=props,
            positions={"x": 0.0, "y": 0.0}, t_final=_END, component_pair=(n - 1, 0),
            method="gauss_legendre", n_gauss=n_gauss,
        ).gradient["d"]

    reference, run = derivative(_EVERYWHERE, 16)
    assert run() == pytest.approx(reference, rel=1e-10, abs=0.0)
    reference, run = derivative(_NARROW, "auto")
    assert (reference != 0) != zero
    if reference:
        with pytest.raises(ValueError, match="sampled only zeros"):
            run()
    else:
        assert run() == 0.0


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


def _rate_graded_demo(origin=0.5, horizon=99.5):
    import sft_wick as sw

    cfg = load_workflow_config(Path(__file__).resolve().parents[1] / "examples/demo1/L2/config.yaml")
    from dataclasses import replace

    system = replace(build_system(cfg.system), linear=sw.DiagonalA([0.8, 1.3]), t_min=origin)
    expansion = system.expand(["phi_a(x)", "phi_b(y)"], [2], progress=False)
    final = origin + horizon
    opts = dict(
        positions={"x": 0.0, "y": 2.5}, t_final=final,
        external_times={"x": final, "y": final - 0.7},
        component_pair=(1, 1), method="gauss_legendre",
    )
    return expansion, system.propagators(t_max=final, progress=False), opts


def test_rate_graded_gl_resolves_a_long_two_time_moment():
    from sft_wick.ext.graded_gl import RateGradedGL

    expansion, props, opts = _rate_graded_demo()
    # Independent polynomial Ito hierarchy with stationary OU embedding.
    exact = 1.4217321401365021e-5
    uniform = expansion.evaluate(props, n_gauss=24, **opts)
    graded = expansion.evaluate(props, n_gauss=RateGradedGL(24), **opts)
    assert abs(uniform.total / exact - 1) > 1e-3
    assert abs(graded.total / exact - 1) <= 1e-10
    with pytest.raises(ValueError, match="requires method"):
        expansion.evaluate(props, n_gauss=RateGradedGL(24), **{**opts, "method": "qmc"})


def test_rate_graded_gl_keeps_fixed_rule_on_short_and_swept_histories():
    import sft_wick as sw
    from sft_wick.ext.graded_gl import RateGradedGL

    expansion, props, opts = _rate_graded_demo(horizon=5)
    fixed = expansion.evaluate(props, n_gauss=13, **opts)
    assert expansion.evaluate(props, n_gauss=RateGradedGL(13), **opts).per_diagram == fixed.per_diagram

    expansion, props, opts = _rate_graded_demo()
    opts["external_times"] = {"x": 100.0, "y": 5.0}
    fixed = expansion.evaluate(props, n_gauss=24, **opts)
    assert expansion.evaluate(props, n_gauss=RateGradedGL(24), **opts).per_diagram == fixed.per_diagram

    system = sw.System(
        sw.FieldSpec("phi", n_components=1), sw.DiagonalA([1.0]),
        sw.GaussianNoise(
            sw.SeparableTranslation(
                sw.ExponentialTemporal(lam=0.0, sigma_t=1.0),
                sw.ExponentialSpatial(sigma_x=1),
            ),
            sw.ConstantImpulse(2.0),
        ),
        initial_state=sw.InitialState(covariance=[[1.0]]),
    )
    expansion = system.expand(["phi(x)", "phi(y)"], [0], progress=False)
    opts = dict(
        positions={"x": 0.0, "y": 0.0}, t_final=100.0,
        method="gauss_legendre", integrate_over="all",
    )
    props = system.propagators(t_max=100, progress=False)
    fixed = expansion.evaluate(props, n_gauss=24, **opts)
    assert abs(fixed.total - 198.0) < 1e-6
    assert expansion.evaluate(props, n_gauss=RateGradedGL(24), **opts).per_diagram == fixed.per_diagram

    from dataclasses import replace

    # The linear insertion in an initial-covariance term cancels its
    # clock-dependent exponential. The entire history carries equal weight.
    system = replace(
        system, linear=sw.DiagonalA([0.8]),
        noise=replace(system.noise, sigma2=None),
        vertices=[sw.LocalVertex("g", [[1.0]])],
    )
    expansion = system.expand(["phi(x)", "phi(y)"], [1], progress=False)
    props = system.propagators(t_max=100, progress=False)
    del opts["integrate_over"]
    fixed = expansion.evaluate(props, n_gauss=24, **opts)
    assert abs(fixed.total / (200 * np.exp(-160)) - 1) < 1e-12
    assert expansion.evaluate(props, n_gauss=RateGradedGL(24), **opts).per_diagram == fixed.per_diagram


def test_rate_graded_gl_refuses_unresolved_absolute_clock():
    from sft_wick.ext.graded_gl import RateGradedGL

    expansion, props, opts = _rate_graded_demo(origin=2.0**42)
    with pytest.raises(ValueError, match="rebase the clocks"):
        expansion.evaluate(props, n_gauss=RateGradedGL(24), **opts)


def test_rate_graded_gl_falls_back_with_an_explicit_response():
    from dataclasses import replace

    import sft_wick as sw
    from sft_wick.ext.graded_gl import RateGradedGL
    from sft_wick.workflow.closed_forms import builtin_closed_form_for

    expansion, _, opts = _rate_graded_demo(horizon=5)
    native = expansion.system
    rates = np.asarray(native.linear.gamma)
    explicit = sw.ExplicitR(lambda t, s: np.diag(np.exp(-rates * (t - s))), iso_R=False)
    system = replace(native, linear=explicit)
    props = system.propagators(
        t_max=opts["t_final"], c_closed_form=builtin_closed_form_for(native),
        c_closed_form_only=True, progress=False,
    )
    expansion = system.expand(["phi_a(x)", "phi_b(y)"], [2], progress=False)
    fixed = expansion.evaluate(props, n_gauss=13, **opts)
    assert expansion.evaluate(props, n_gauss=RateGradedGL(13), **opts).per_diagram == fixed.per_diagram

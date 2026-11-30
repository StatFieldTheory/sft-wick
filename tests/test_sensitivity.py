"""One marked MSR insertion at a fixed original perturbative order."""
from dataclasses import replace

import numpy as np
import pytest

import sft_wick as sw
from sft_wick.sensitivity import Insertion


def _system(rates, white, vertices=()):
    noise = sw.GaussianNoise(
        sw.SeparableTranslation(sw.ExponentialTemporal(0., .7), sw.GaussianSpatial(.8)),
        sw.ConstantImpulse(white),
    )
    return sw.System(sw.FieldSpec("phi", len(rates)), sw.DiagonalA(rates), noise,
                     vertices=vertices, t_min=.25)


def _measurement(system, pair):
    return dict(propagators=system.propagators(t_max=1.5, c_closed_form_only=True,
                                                diag_C=False, progress=False),
                positions={"x": -.2, "y": .4}, t_final=1.5,
                external_times={"x": .9, "y": 1.5}, component_pair=pair, n_gauss=12)


OBS = ("phi_a(x)", "phi_b(y)")


@pytest.mark.parametrize("length", [1e-200, 1., 1e200])
def test_colored_noise_gradient_preserves_distance_in_correlation_lengths(length):
    from scipy.integrate import quad

    kernel = sw.SeparableTranslation(sw.ExponentialTemporal(1., .7), sw.GaussianSpatial(length))
    system = replace(_system([.5], [[0.]]), noise=sw.GaussianNoise(kernel), t_min=0.)
    # Both time orderings contribute at fixed absolute lag, with |x-y| / length = 1.
    def density(lag):
        return 2 * np.exp(-.5 - (.5 + 1/.7)*lag) * -np.expm1(lag-1.)

    expected = [quad(density, 0., 1.)[0], quad(lambda h: density(h)*h/.7**2, 0., 1.)[0]]
    result = system.sensitivity(
        ("phi(x)", "phi(y)"), {"amplitude": ("lambda",), "width": ("sigma_t",)}, orders=0,
        propagators=system.propagators(t_max=1., c_closed_form_only=True),
        positions={"x": np.zeros(2), "y": [length, 0.]}, t_final=1.,
    )
    np.testing.assert_allclose(list(result.gradient.values()), expected, rtol=2e-13, atol=0.)


@pytest.mark.parametrize("decay,kind", [(1., "rqmc"), (1000., "heavy_tail")])
def test_replicated_sensitivity_retains_each_mark_and_scramble(decay, kind):
    system = replace(_system([0.], [[1.]]), t_min=0.)
    props = system.propagators(t_max=1., c_closed_form_only=True)
    force = sw.LocalVertex("force", lambda xs, ts: np.array([np.exp(-decay*ts[0])]), rank=1)
    kw = dict(positions={"x": 0.}, t_final=1., method="qmc_vectorized",
              n_samples=128, seed=123, qmc_replicas=4, qmc_heavy_tail=True)
    obs = ("phi(x)",)
    direct = replace(system, vertices=[force]).expand(obs, 1).evaluate(props, **kw)
    result = system.sensitivity(obs, {"twice": (Insertion(force), Insertion(force))},
                                orders=0, propagators=props, **kw)
    expected, = direct.per_diagram
    assert expected["error_kind"] == kind
    assert result.gradient["twice"] == 2 * expected["value"]
    assert len(result.quadrature["twice"]) == 2
    for record in result.quadrature["twice"]:
        assert (record["seed"], record["n_samples"], record["qmc_replicas"]) == (123, 128, 4)
        row, = record["diagrams"]
        assert (row["order"], row["diagram_idx"], row["error_kind"]) == (0, 0, kind)
        np.testing.assert_equal(row["error"], expected["error"])
        assert row["qmc_diagnostics"] == direct.qmc_diagnostics[(1, 0)]
        assert row["replica_values"] == direct._replica_rows[0][1]


def test_custom_kernel_requires_its_own_differential():
    class UnitAreaExponential(sw.ExponentialTemporal):
        def __call__(self, dt):
            return super().__call__(dt) / (2 * self.sigma_t)

    system = _system([0.], [[1.]])
    temporal = UnitAreaExponential(1.5, .4)
    kernel = replace(system.noise.kappa2, temporal=temporal)
    colored = replace(system, noise=sw.GaussianNoise(kernel), t_min=0.)
    def covariance(x, t, y, s):
        a, b = sorted((t, s))
        sigma = temporal.sigma_t
        integral = a + sigma / 2 * np.expm1(-a / sigma) * (1 + np.exp(-(b - a) / sigma))
        return np.array([[kernel.spatial(abs(x - y)) * temporal.lam * integral]])

    props = colored.propagators(t_max=1., c_closed_form=covariance,
                                c_closed_form_only=True, diag_C=False)
    kw = dict(propagators=props, positions={"x": 0., "y": 0.}, t_final=1., n_gauss=16)
    obs = ("phi(x)", "phi(y)")
    for key in ("lambda", "sigma_t"):
        with pytest.raises(ValueError, match="explicit Insertion"):
            colored.sensitivity(obs, {"d": (key,)}, orders=0, **kw)

    def width(positions, times):
        lag = abs(times[0] - times[1])
        return np.array([[temporal(lag) * (lag / temporal.sigma_t - 1) / temporal.sigma_t]])

    width.has_coincident_time_kinks = True
    mark = Insertion(sw.NonLocalVertex("width", 2, width))
    expected = temporal.lam * (np.exp(-1 / temporal.sigma_t) * (1 + 1 / temporal.sigma_t) - 1)
    assert colored.sensitivity(obs, {"d": mark}, orders=0, **kw).gradient["d"] == pytest.approx(expected)


def test_custom_spatial_temporal_composition_requires_explicit_law():
    from sft_wick.workflow.closed_forms import builtin_closed_form_for

    class ScaledTranslation(sw.SeparableTranslation):
        def build_callable(self, n_components):
            kernel = super().build_callable(n_components)
            return lambda *args: 2 * kernel(*args)

    system = _system([0.], [[1.]])
    original = system.noise.kappa2
    model = replace(system, noise=sw.GaussianNoise(ScaledTranslation(original.temporal, original.spatial)))
    assert builtin_closed_form_for(model) is None
    with pytest.raises(ValueError, match="explicit Insertion"):
        model.sensitivity(("phi(x)", "phi(y)"), {"d": ("lambda",)}, orders=0,
                          **_measurement(system, (0, 0)))


@pytest.mark.parametrize("swept, expected", [(None, .75), ("all", .5)])
def test_same_point_variance_insertion_keeps_one_time_and_two_components(swept, expected):
    system = replace(_system([0., 0.], [[1., .2], [.2, 1.]]), t_min=0.)
    kw = dict(propagators=system.propagators(t_max=1., c_closed_form_only=True, diag_C=False),
              positions={"x": 0.}, t_final=1., component_pair=(0, 1), n_gauss=4,
              integrate_over=swept, external_times=None if swept else {"x": .75})
    for obs in (("phi_a(x)", "phi_b(x)"), tuple(system.build_fields()[0](i, "x") for i in "ab")):
        result = system.sensitivity(obs, {"s": ("S", 0, 1)}, orders=0, **kw)
        assert result.gradient["s"] == pytest.approx(expected)


def test_composite_force_differential_keeps_small_residual():
    system = replace(_system([0.], [[1.]]), t_min=0.)
    marks = tuple(Insertion(sw.LocalVertex("mark", [v])) for v in (2.**54, 1., -2.**54))
    result = system.sensitivity(("phi(x)",), {"force": marks}, orders=0, positions={"x": 0.},
                                propagators=system.propagators(t_max=1., c_closed_form_only=True),
                                t_final=1., n_gauss=2)
    assert result.by_order[0]["force"] == result.gradient["force"] == 1.


@pytest.mark.parametrize("reverse", [False, True])
def test_each_insertion_sees_the_same_integrated_observable(reverse):
    system = replace(_system([0.], [[1.]]), t_min=0.)
    white = Insertion(sw.NonLocalVertex("dQ", 2, np.ones((1, 1)), equal_time=True))
    directions = [("once", ("S", 0, 0)), ("twice", (white, white))]
    if reverse:
        directions.reverse()
    result = system.sensitivity(
        ("phi(x)", "phi(y)"), dict(directions), orders=0,
        propagators=system.propagators(t_max=1., c_closed_form_only=True, diag_C=False),
        positions={"x": 0., "y": 0.}, t_final=1., integrate_over=iter(["x"]), n_gauss=4,
    )
    # d/dQ E[(integral X_t dt) X_1] = integral_0^1 t dt.
    assert result.gradient == pytest.approx({"once": .5, "twice": 1.})
    assert result.provenance["integrate_over"] == ("x",)


def test_damping_and_symmetric_white_covariance_at_distinct_times():
    gx, gy, sxy = .8, 1.2, .24
    system = _system([gx, gy], [[.6, sxy], [sxy, .5]])
    directions = dict(x=("gamma", 0), y=("gamma", 1), white=("S", 0, 1))
    result = system.sensitivity(OBS, directions, orders=0, **_measurement(system, (0, 1)))
    # X is observed first. Only the later Y response feels the extra lag.
    span, lag, rate = .9 - .25, 1.5 - .9, gx + gy
    decay = np.exp(-gy * lag)
    integral = -np.expm1(-rate * span) / rate
    dx = sxy * decay * (span * np.exp(-rate * span) - integral) / rate
    np.testing.assert_allclose(list(result.gradient.values()),
                               [dx, dx - lag * sxy * decay * integral, decay * integral],
                               atol=2e-13, rtol=0)
    assert result.by_order[0] == result.gradient
    assert result.provenance["c_source"].startswith("closed_form:")


def test_cubic_background_multiplicity_and_vanishing_coupling():
    coupling = .17 * np.ones((1, 1))
    system = _system([.65], [[.8]], [sw.LocalVertex("B", coupling)])
    kw = _measurement(system, (0, 0))
    coordinate = {"b": ("B", 0, 0)}
    obs = ("phi(x)", "phi(y)")
    derivative = system.sensitivity(obs, coordinate, orders=3, **kw)
    reference = system.expand(obs, orders=3, diag_C=False).evaluate(
        method="gauss_legendre", **kw)
    assert abs(reference.total) > 1e-5
    np.testing.assert_allclose(derivative.gradient["b"], 3*reference.total/coupling.item(),
                               rtol=2e-13, atol=1e-14)
    zero = replace(system, vertices=[sw.LocalVertex("B", 0.*coupling)])
    at_zero = zero.sensitivity(obs, coordinate, orders=[0, 1, 3], **kw)
    assert at_zero.by_order[0]["b"] == at_zero.by_order[3]["b"] == 0
    assert at_zero.by_order[1]["b"] > 0


def test_precontracted_free_covariance_direction_and_replacement_checks():
    system = _system([.7, .9], [[.5, .2], [.2, .4]])
    kw = _measurement(system, (1, 0))
    def dc(x, t):
        return np.broadcast_to([[.8, -.12], [-.12, .4]], (t.shape[1], 2, 2))
    mark = sw.NonLocalVertex("dC", 2, dc, already_R_contracted=True, coupling_vectorized=True)
    actual = system.sensitivity(OBS, {"C": Insertion(mark)}, orders=0, **kw)
    assert actual.gradient["C"] == pytest.approx(-.12)
    with pytest.raises(ValueError, match="to replace"):
        system.sensitivity(OBS, {"C": Insertion(mark, replaces="missing")}, orders=0, **kw)
    with pytest.raises(ValueError, match="component indices"):
        system.sensitivity(OBS, {"g": ("gamma", True)}, orders=0, **kw)


def test_marked_vertex_with_initial_mean_and_colliding_alias():
    system = replace(_system([1.], [[.5]], [sw.LocalVertex("F", np.ones((1, 1))),
                                            sw.LocalVertex("_mean_0", np.ones(1))]),
                     initial_state=sw.InitialState(mean=[.3]))
    result = system.sensitivity(["phi(x)"], {"f": ("F", 0, 0)}, orders=1,
                                propagators=_measurement(system, (0, 0))["propagators"],
                                positions={"x": 0.}, t_final=1.)
    elapsed = 1. - system.t_min
    assert result.gradient["f"] == pytest.approx(.3 * elapsed * np.exp(-elapsed))


def test_sensitivity_refuses_diagonal_cache_for_custom_covariance():
    system = _system([1., 1.], np.eye(2), [sw.LocalVertex("F", np.eye(2))])
    props = system.propagators(
        t_max=1., c_closed_form=lambda x, t, y, s: min(t, s) * np.array([[.8, .2], [.2, .8]]),
        c_closed_form_only=True, diag_C=True,
    )
    with pytest.raises(ValueError, match="diag_C=False"):
        system.sensitivity(OBS, {"f": ("F", 0, 0)}, orders=1, propagators=props,
                           positions={"x": 0., "y": .1}, t_final=1., component_pair=(0, 1))


@pytest.mark.parametrize("amplitude", [1., 2.])
def test_white_noise_subclass_uses_its_physical_covariance(amplitude):
    class RMSImpulse(sw.ConstantImpulse):
        def build_callable(self, n_components):
            return lambda x, t, y: self.amplitude**2 * np.eye(n_components)

    system = _system([0.], 0.)
    system = replace(system, noise=replace(system.noise, sigma2=RMSImpulse(amplitude)), t_min=0.)
    with pytest.raises(ValueError, match="closed form"):
        system.propagators(t_max=1., c_closed_form_only=True, progress=False)
    props = system.propagators(t_max=1., c_closed_form_only=True, diag_C=False, progress=False,
                               c_closed_form=lambda x, t, y, u: np.array([[amplitude**2 * min(t, u)]]))
    obs = tuple(f"phi({name})" for name in "abcd")
    kw = dict(t_final=1., positions=dict.fromkeys("abcd", 0.), n_gauss=3)
    mark = sw.Insertion(sw.NonLocalVertex("derivative", 2, [[2 * amplitude]], equal_time=True))
    poly = sw.MomentPolynomial.from_system(system, obs, 0, props, parameters={}, **kw)
    assert poly() == pytest.approx(3 * amplitude**4)
    result = system.sensitivity(obs, {"a": mark}, orders=0, propagators=props, **kw)
    assert result.gradient["a"] == pytest.approx(12 * amplitude**3)


def test_replacement_of_initial_third_cumulant_preserves_order():
    gamma = .4
    system = replace(_system([gamma], 0.), t_min=0.,
                     initial_state=sw.InitialState(cumulants=(np.array([[[.45]]]),)))
    obs = tuple(f"phi({label})" for label in "abc")
    props = system.propagators(t_max=1., diag_C=False, progress=False)
    unit = sw.NonLocalVertex("unit", 3, lambda x, t: np.array([[[np.exp(-gamma * sum(t))]]]),
                             already_R_contracted=True)
    result = system.sensitivity(obs, {"k": sw.Insertion(unit, replaces="I3")}, orders=[0, 1],
                                target="connected", propagators=props, positions=dict.fromkeys("abc", 0.),
                                t_final=1., n_gauss=3)
    assert result.by_order[0]["k"] == 0.
    assert result.by_order[1]["k"] == pytest.approx(np.exp(-3 * gamma))


def test_sensitivity_keeps_refinement_diagnostic_at_original_order():
    system = replace(_system([0.], 0.), t_min=0., noise=sw.GaussianNoise(
        sw.SeparableTranslation(sw.ExponentialTemporal(1., .01), sw.GaussianSpatial(1.))))
    props = system.propagators(t_max=1., diag_C=False, progress=False)
    args = dict(orders=0, propagators=props, positions={"x": 0., "y": 0.}, t_final=1.)
    low = system.sensitivity(("phi(x)", "phi(y)"), {"width": ("sigma_t",)}, n_gauss=12, gl_error=True, **args)
    high = system.sensitivity(("phi(x)", "phi(y)"), {"width": ("sigma_t",)}, n_gauss=16, **args)
    row, = low.quadrature["width"][0]["diagrams"]
    assert row["order"] == 0 and row["error_kind"] == "gl_delta"
    assert row["error"] == pytest.approx(abs(high.gradient["width"] - low.gradient["width"]))
    assert high.quadrature is None


@pytest.mark.parametrize("times", [None, {"x": .7, "y": 1.1, "z": 1.5}])
@pytest.mark.parametrize("method", ["gauss_legendre", "exact"])
def test_antisymmetric_direction_of_a_symmetric_vertex_has_zero_derivative(method, times):
    # Two physical index assignments carry equal integrals with opposite
    # weights. Their sum has no leading digit for a relative test to resolve.
    cubic = np.zeros((2, 2, 2))
    cubic[0, 1, 1], cubic[1, 0, 1], cubic[1, 1, 0], cubic[0, 0, 0] = .2, .1, .1, .06
    system = _system([.8, 1.3], [[.5, .1], [.1, .3]], (sw.LocalVertex("F", cubic),))
    odd = np.zeros((2, 2, 2))
    odd[0, 0, 1], odd[0, 1, 0] = 1., -1.
    p = system.propagators(t_max=1.5, c_closed_form_only=True, diag_C=False, progress=False)
    options = dict(positions=dict.fromkeys("xyz", 0.), t_final=1.5, component_pair=(0, 0, 1),
                   method=method, external_times=times)
    if method == "gauss_legendre":
        options["n_gauss"] = 8
    result = system.sensitivity(("phi_a(x)", "phi_b(y)", "phi_c(z)"),
                                {"d": Insertion(sw.LocalVertex("dF", odd), replaces="F")},
                                orders=1, propagators=p, **options)
    assert result.gradient["d"] == 0.

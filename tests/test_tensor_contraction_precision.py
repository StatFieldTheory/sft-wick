"""Analytic residuals from signed contractions of static and time-dependent tensors."""

import numpy as np
import pytest

import sft_wick as sw


def _system(vertices, noise):
    return sw.System(
        sw.FieldSpec("f", len(noise)), sw.DiagonalA(np.zeros(len(noise))),
        sw.GaussianNoise(sw.SeparableTranslation(sw.ExponentialTemporal(0, 1),
                                                  sw.GaussianSpatial(1)),
                         sw.ConstantImpulse(noise)), vertices=vertices,
    )


def _propagators(system):
    return system.propagators(t_max=1., c_closed_form_only=True, diag_C=False, progress=False)


@pytest.mark.parametrize("reverse", [False, True])
def test_callable_covariance_gradient_preserves_signed_component_residual(reverse):
    amplitude = 2.**54
    matrix = np.zeros((3, 3))
    row = [amplitude, 1., -amplitude]
    matrix[0] = row[::-1] if reverse else row
    drift = sw.LocalVertex("B", lambda x, t: matrix * (1 + t[0]), rank=2)
    model = _system((drift,), np.ones((3, 3)))
    # Every component has the same Brownian path. The selected row sums to
    # one, so the 00 covariance coefficient is 2 int_0^1 t(1+t) dt.
    p = sw.MomentPolynomial.from_system(
        model, ("f_i(x)", "f_j(y)"), 1, _propagators(model), parameters={"b": "B"},
        positions={"x": 0., "y": 0.}, t_final=1., component_pair=(0, 0), n_gauss=4,
    )
    assert p.grad()[0] == pytest.approx(5/3, rel=2e-14, abs=0.)


@pytest.mark.parametrize("dynamic", [False, True])
def test_force_then_drift_accumulates_products_before_rounding(dynamic):
    # (2^54*(1+u))*(1-u) - 2^54 = -1 for the supplied binary u. Rounding
    # the two products separately erases the entire physical drift.
    u, amplitude = 2.**-27, 2.**54
    matrix = np.array([[amplitude*(1+u), -amplitude], [0., 0.]])
    tensor = (lambda x, t: matrix) if dynamic else matrix
    drift = sw.LocalVertex("B", tensor, rank=2)
    force = sw.LocalVertex("F", [1-u, 1.])
    model = _system((drift, force), np.eye(2))
    opts = dict(positions={"x": 0.}, t_final=1., component_pair=(0,), n_gauss=4)
    props = _propagators(model)
    p = sw.MomentPolynomial.from_system(
        model, ("f_i(x)",), 2, props, parameters={"b": "B", "f": "F"}, **opts,
    )
    assert p.hessian()[0, 1] == pytest.approx(-.5, rel=2e-14, abs=0.)
    marked = model.sensitivity(("f_i(x)",), {"b": sw.Insertion(drift, replaces="B")},
                               propagators=props, orders=2, **opts)
    assert marked.gradient["b"] == pytest.approx(-.5, rel=2e-14, abs=0.)


@pytest.mark.parametrize("observable,order,pins,expected", [
    (("f_i(x)",), 2, (0,), .5),
    (("f_i(x)", "f_j(y)"), 1, (0, 0), 1.),
])
def test_analytic_time_integrator_retains_unit_residual(observable, order, pins, expected):
    # Correlated Brownian increments share one path. The first drift row
    # adds to one, both inside a BF product and across closed covariance lines.
    amplitude = 2.**54
    drift = sw.LocalVertex("B", [[amplitude, 1., -amplitude], [0.]*3, [0.]*3])
    model = _system((sw.LocalVertex("F", np.ones(3)), drift), np.ones((3, 3)))
    result = model.sensitivity(observable, {"b": sw.Insertion(drift, replaces="B")},
                               orders=order, propagators=_propagators(model), t_final=1.,
                               positions={op[-2]: 0. for op in observable}, component_pair=pins,
                               method="exact")
    assert result.gradient["b"] == expected


@pytest.mark.parametrize("power_q,power_t", [(0, 0), (-700, 300), (700, -300)])
def test_analytic_time_measure_is_combined_with_diffusion_units(power_q, power_t):
    # At zero damping the sixth moment is 15(qT)^3. Its damping
    # derivative is -45 q^3 T^4 even if separate products overflow.
    model = _system((), [[2.**power_q]])
    horizon = 2.**power_t
    props = model.propagators(t_max=horizon, c_closed_form_only=True, diag_C=False, progress=False)
    result = model.sensitivity(tuple(f"f({k})" for k in "abcdef"), {"g": ("gamma", 0)},
                               orders=0, propagators=props, positions=dict.fromkeys("abcdef", 0.),
                               t_final=horizon, method="exact")
    assert result.gradient["g"] == -45 * 2.**(3*power_q + 4*power_t)


@pytest.mark.parametrize("exponent", [0, 52])
def test_close_response_modes_survive_tensor_and_parameter_sums(exponent):
    from decimal import Decimal, localcontext

    rate = 2.0**exponent
    rates = [rate, np.nextafter(rate, np.inf)]
    end = 1 / rate
    scale = 2.**52 * rate**2
    left = sw.LocalVertex("Left", [[-scale, 0.], [0., 0.]])
    right = sw.LocalVertex("Right", [[0., scale], [0., 0.]])
    drift = sw.LocalVertex("B", [[-scale, scale], [0., 0.]])
    force = sw.LocalVertex("F", [1., 1.])
    model = sw.System(sw.FieldSpec("f", 2), sw.DiagonalA(rates),
                      _system((), np.eye(2)).noise, vertices=(drift, force))
    obs = ("f_i(x)",)
    opts = dict(component_pair=(0,), positions={"x": 0.}, t_final=end, n_gauss=4)
    props = _propagators(model)
    # The two force paths share the final retarded edge. Integrate their
    # difference on the actual four-point rule, including its truncation error.
    nodes, weights = np.polynomial.legendre.leggauss(4)
    nodes, weights = (nodes + 1)/2, weights/2
    with localcontext() as ctx:
        ctx.prec = 80
        g, h = map(Decimal, rates)
        reference = Decimal(0)
        for i, node in enumerate(nodes):
            u = end * node
            for j, inner in enumerate(nodes):
                dt = Decimal(u) - Decimal(u * inner)
                reference += (Decimal(weights[i]*weights[j]) * Decimal(end) * Decimal(u)
                              * Decimal(scale) * (-g*(Decimal(end)-Decimal(u))).exp()
                              * ((-h*dt).exp() - (-g*dt).exp()))
    expected = pytest.approx(float(reference), rel=3e-15, abs=0.)
    coordinates = {"left": ("B", 0, 0), "right": ("B", 0, 1), "force": "F"}
    poly = sw.MomentPolynomial.from_system(model, obs, 2, props, parameters=coordinates, **opts)
    assert poly() == expected
    assert poly.grad()[2] == expected
    assert poly.grad({"left": 0., "right": 0.})[2] == 0.
    direction = [sw.Insertion(v, replaces="B") for v in (left, right)]
    result = model.sensitivity(obs, {"b": direction}, propagators=props, orders=2, **opts)
    assert result.gradient["b"] == expected
    # The analytic integral has its own truncation-free value. Both marks
    # must share its precision budget, including an identically zero direction.
    opposite = sw.LocalVertex("Negative", [[scale, 0.], [0., 0.]])
    zero = [direction[0], sw.Insertion(opposite, replaces="B")]
    exact = model.sensitivity(obs, {"both": direction, "zero": zero},
                              propagators=props, orders=2, method="exact", **opts)
    assert exact.gradient["both"] == pytest.approx(-.08030139707139419, rel=2e-15, abs=0.)
    assert exact.gradient["zero"] == 0.
    assert type(exact.by_order[2]["both"]) is float


@pytest.mark.parametrize("colored", [0., .7])
def test_native_close_covariance_modes_in_quadratic_drift(colored):
    from decimal import Decimal, localcontext

    g, h, scale = 1., np.nextafter(1., 2.), 2.**52
    tensor = np.zeros((3,)*3)
    tensor[2, 0, 0], tensor[2, 1, 1] = scale, -scale
    drift = sw.LocalVertex("B", tensor)
    noise = sw.GaussianNoise(sw.SeparableTranslation(sw.ExponentialTemporal(colored, .5),
                                                     sw.GaussianSpatial(1.)), sw.ConstantImpulse(np.eye(3)))
    model = sw.System(sw.FieldSpec("f", 3), sw.DiagonalA([g, h, g]), noise, vertices=(drift,))
    opts = dict(component_pair=(2,), positions={"x": 0.}, t_final=1., n_gauss=4)
    props = _propagators(model)
    nodes, weights = np.polynomial.legendre.leggauss(4)
    with localcontext() as ctx:
        ctx.prec = 80
        def variance(r, t):
            transient = (-2*r*t).exp()
            white = (1-transient)/(2*r)
            convolution = ((-(r+2)*t).exp()-transient)/(r-2)
            return white + 2*Decimal(colored)*(white-convolution)/(r+2)
        expected = sum(Decimal(w) * (t-1).exp() * Decimal(scale)
                       * (variance(Decimal(g), t) - variance(Decimal(h), t))
                       for node, w in zip((nodes+1)/2, weights/2) for t in [Decimal(node)])
    reference = pytest.approx(float(expected), rel=3e-15, abs=0.)
    obs = ("f_i(x)",)
    poly = sw.MomentPolynomial.from_system(model, obs, 1, props, parameters={"b": "B"}, **opts)
    assert poly() == reference
    assert poly.grad()[0] == reference
    result = model.sensitivity(obs, {"b": sw.Insertion(drift, replaces="B")}, orders=1,
                               propagators=props, **opts)
    assert result.gradient["b"] == reference


@pytest.mark.parametrize("time, amplitudes, expected", [
    (4., (2.**1022, 1., -2.**1022), 4.),
    (.25, (2.**-1074,)*4, 2.**-1074),
])
def test_exact_direction_rounds_after_all_its_marked_integrals(time, amplitudes, expected):
    model = _system((), np.eye(1))
    props = model.propagators(t_max=time, c_closed_form_only=True, progress=False)
    marks = [sw.Insertion(sw.LocalVertex("F", [a])) for a in amplitudes]
    result = model.sensitivity(("f(x)",), {"force": marks}, orders=0, propagators=props,
                               t_final=time, positions={"x": 0.}, method="exact")
    assert result.gradient["force"] == expected
    assert result.by_order[0]["force"] == expected

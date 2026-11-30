"""Mode selection and physical clocks for nearly degenerate diagonal responses."""

from math import comb, exp, expm1

import numpy as np
import pytest

import sft_wick as sw


def model(rates, vertices=()):
    noise = sw.GaussianNoise(sw.SeparableTranslation(sw.ExponentialTemporal(0., 1.),
                                                     sw.GaussianSpatial(1.)),
                             sw.ConstantImpulse(np.eye(len(rates))))
    return sw.System(sw.FieldSpec("x", len(rates)), sw.DiagonalA(rates), noise, vertices=vertices)


def propagators(system, end):
    return system.propagators(t_max=end, diag_C=False, c_closed_form_only=True, progress=False)


@pytest.mark.parametrize("spectator", [4.e4, -4.e4, 1.e100])
def test_unobserved_mode_does_not_enter_variance_or_white_direction(spectator):
    system = model([1., np.nextafter(1., 2.), spectator])
    if spectator < 0:
        # The direct builtin covariance is defined for nonnegative rates.
        # Supply C for the observed coordinate while keeping the native matrix R.
        def covariance(x, t, y, s):
            out = np.zeros((3, 3))
            out[0, 0] = -.5*expm1(-2*min(t, s))*exp(-abs(t-s))
            return out
        p = system.propagators(t_max=1., diag_C=False, c_closed_form=covariance,
                               c_closed_form_only=True, progress=False)
    else:
        p = propagators(system, 1.)
    kw = dict(positions={"a": 0., "b": 0.}, t_final=1., component_pair=(0, 0), n_gauss=12)
    obs = ("x_i(a)", "x_j(b)")
    expected = -expm1(-2.)/2
    poly = sw.MomentPolynomial.from_system(system, obs, 0, p, parameters={}, **kw)
    sensitivity = system.sensitivity(obs, {"white": ("S", 0, 0)}, orders=0, propagators=p, **kw)
    assert poly() == pytest.approx(expected, rel=2e-15, abs=0.)
    assert sensitivity.gradient["white"] == pytest.approx(expected, rel=2e-15, abs=0.)
    if spectator > 0:
        kw["component_pair"] = (2, 2)
        fast = sw.MomentPolynomial.from_system(system, obs, 0, p, parameters={}, **kw)
        assert fast() == pytest.approx(.5/spectator, rel=2e-15, abs=0.)


@pytest.mark.parametrize("rate,force", [(1500., exp(600.)), (1., 2.**-600), (1500., 0.)])
def test_coupled_mode_keeps_every_nonzero_weight(rate, force):
    vertex = sw.LocalVertex("F", [0., 0., force])
    system = model([1., np.nextafter(1., 2.), rate], (vertex,))
    p = propagators(system, 1.)
    opts = dict(t_final=1., positions={"a": 0.}, component_pair=(2,), n_gauss=1)
    obs = ("x_i(a)",)
    poly = sw.MomentPolynomial.from_system(system, obs, 1, p, parameters={"f": "F"}, **opts)
    direction = sw.Insertion(vertex, replaces="F")
    derivative = system.sensitivity(obs, {"f": direction}, orders=1, propagators=p, **opts)
    # One actual GL node at t=1/2. The fast response alone underflows.
    expected = exp(-150.) if rate == 1500. and force else force*exp(-.5*min(rate, 1.))
    assert poly() == pytest.approx(expected, rel=2e-15, abs=0.)
    assert derivative.gradient["f"] == pytest.approx(expected, rel=2e-15, abs=0.)


def test_near_mode_dispatch_uses_earlier_observation_with_a_later_spectator():
    gap = 2.**-30
    b = np.zeros((4, 4))
    b[2, :2] = [1/gap, -1/gap]
    drift = sw.LocalVertex("B", b)
    force = sw.LocalVertex("F", [1., 1., 0., 0.])
    system = model([0., gap, .375, 0.], (drift, force))
    obs = ("x_i(a)", "x_j(b)", "x_k(c)")
    nodes, weights = np.polynomial.legendre.leggauss(4)
    rule = tuple(zip((nodes+1)/2, weights/2))
    expected = 32*sum(wa*wb*u*exp(-.375*(1-u))*(-expm1(-gap*(u-u*v)))/gap
                      for u, wa in rule for v, wb in rule)
    for ceiling in (32., np.nextafter(32., np.inf), 65536.):
        opts = dict(t_final=ceiling, positions=dict.fromkeys("abc", 0.), component_pair=(2, 3, 3),
                    external_times={"a": 1., "b": 32., "c": 32.}, n_gauss=4)
        p = propagators(system, ceiling)
        poly = sw.MomentPolynomial.from_system(system, obs, 2, p, parameters={"b": "B"}, **opts)
        marked = system.sensitivity(obs, {"b": sw.Insertion(drift, replaces="B")},
                                    orders=2, propagators=p, **opts)
        assert poly() == pytest.approx(expected, rel=2e-15, abs=0.)
        assert marked.gradient["b"] == pytest.approx(expected, rel=2e-15, abs=0.)


@pytest.mark.parametrize("window", ["force", "covariance"])
def test_growing_mode_reads_only_the_supported_quadrature_nodes(window):
    from decimal import Decimal, localcontext

    growth = 300000.
    end = 1.
    def variance(t):
        return exp(-growth*(end-t)) if t > .998 else 0.

    def force(x, t):
        return np.array([0., 0., variance(t[0])])

    def covariance(x, t, y, s):
        c = np.zeros((3, 3))
        if window == "covariance":
            c[0, 0] = np.sqrt(variance(t)) * np.sqrt(variance(s))
        return c

    if window == "force":
        vertex = sw.LocalVertex("F", force, rank=1)
    else:
        b = np.zeros((3, 3, 3))
        b[2, 0, 0] = 1.
        vertex = sw.LocalVertex("B", b)
    system = model([1., np.nextafter(1., 2.), -growth], (vertex,))
    p = system.propagators(t_max=end, c_closed_form=covariance, c_closed_form_only=True,
                           diag_C=False, progress=False)
    opts = dict(t_final=end, positions={"a": 0.}, component_pair=(2,), n_gauss=32)
    obs = ("x_i(a)",)
    poly = sw.MomentPolynomial.from_system(system, obs, 1, p, parameters={"m": vertex.name}, **opts)
    # Match both the supplied binary64 callback and the actual GL rule.
    nodes, weights = np.polynomial.legendre.leggauss(32)
    active = [(u, w) for u, w in zip((nodes+1)/2, weights/2) if u > .998]
    assert len(active) == 1
    u, w = active[0]
    sampled = variance(u) if window == "force" else covariance(0., u, 0., u)[0, 0]
    with localcontext() as ctx:
        ctx.prec = 80
        reference = float(Decimal(w)*Decimal(sampled)*(Decimal(growth)*(1-Decimal(u))).exp())
    expected = pytest.approx(reference, rel=4e-15, abs=0.)
    assert poly() == expected
    assert poly.grad()[0] == expected
    for chunk in (1, 32):
        marked = system.sensitivity(obs, {"m": sw.Insertion(vertex, replaces=vertex.name)},
                                    orders=1, propagators=p, gl_chunk_size=chunk, **opts)
        assert marked.gradient["m"] == expected


def test_small_nonzero_weight_does_not_hide_an_out_of_range_growing_mode():
    vertex = sw.LocalVertex("F", [0., 0., np.nextafter(0., 1.)])
    system = model([1., np.nextafter(1., 2.), -300000.], (vertex,))
    p = system.propagators(t_max=1., c_closed_form=lambda *args: np.zeros((3, 3)),
                           c_closed_form_only=True, diag_C=False, progress=False)
    opts = dict(t_final=1., positions={"a": 0.}, component_pair=(2,), n_gauss=32)
    obs = ("x_i(a)",)
    with pytest.raises(ValueError, match="pointwise OU mode"):
        sw.MomentPolynomial.from_system(system, obs, 1, p, parameters={"f": "F"}, **opts)
    with pytest.raises(ValueError, match="pointwise OU mode"):
        system.sensitivity(obs, {"f": sw.Insertion(vertex, replaces="F")},
                           orders=1, propagators=p, **opts)


def _difference_case(order, spacing, decay):
    """A signed binomial drift reads the order-th difference of order+1 clustered modes."""
    rates = [1 + c*spacing for c in range(order + 1)] + [3.]
    size = order + 2
    signs = [(-1)**c * comb(order, c) for c in range(order + 1)]
    b = np.zeros((size, size))
    b[order + 1, :order + 1] = np.array(signs) * 2.**round(-order*np.log2(spacing*decay))
    drift = sw.LocalVertex("B", b)
    force = sw.LocalVertex("F", [1.]*(order + 1) + [0.])
    return model(rates, (drift, force)), drift, rates, b[order + 1, :order + 1]


def _difference_reference(mp, rates, row, end, n_gauss):
    """The same nested Gauss-Legendre rule, summed from the binary inputs at 160 digits."""
    nodes, weights = np.polynomial.legendre.leggauss(n_gauss)
    rule = tuple(zip((nodes + 1)/2, weights/2))
    total = mp.mpf(0)
    for outer, wa in rule:
        u = end*outer
        for inner, wb in rule:
            lag = mp.mpf(u) - mp.mpf(u*inner)
            inner_sum = sum(mp.mpf(c)*mp.exp(-mp.mpf(g)*lag) for c, g in zip(row, rates))
            total += (mp.mpf(wa*wb)*mp.mpf(end)*mp.mpf(u)
                      * mp.exp(-mp.mpf(rates[-1])*(mp.mpf(end) - mp.mpf(u)))*inner_sum)
    return total


@pytest.mark.parametrize("order", [1, 2, 3, 4])
@pytest.mark.parametrize("ratio", [0.999, 1.001, 2., 100., 1e4])
@pytest.mark.parametrize("decay", [1., 30.])
def test_clustered_modes_keep_a_higher_difference_on_both_sides_of_the_pair_threshold(
        order, ratio, decay):
    mp = pytest.importorskip("mpmath")
    # The pairwise selection reserves 12 digits of a first difference. An
    # order-th difference of modes that far apart cancels order times as many.
    spacing = ratio*np.finfo(float).eps*1e12
    system, drift, rates, row = _difference_case(order, spacing, decay)
    p = propagators(system, decay)
    opts = dict(component_pair=(order + 1,), positions={"a": 0.}, t_final=decay, n_gauss=4)
    obs = ("x_i(a)",)
    with mp.workdps(160):
        expected = _difference_reference(mp, rates, row, decay, 4)
        marked = system.sensitivity(obs, {"b": sw.Insertion(drift, replaces="B")},
                                    orders=2, propagators=p, **opts).gradient["b"]
        poly = sw.MomentPolynomial.from_system(system, obs, 2, p, parameters={"b": "B"}, **opts)()
        assert float(abs(mp.mpf(marked) - expected)/abs(expected)) < 1e-12
        assert float(abs(mp.mpf(poly) - expected)/abs(expected)) < 1e-12


@pytest.mark.parametrize("row_scale, force_scale, decay, n_gauss", [
    (2.**600, 2.**-600, 1., 4), (2.**500, 2.**450, 1., 4), (2.**-400, 2.**-400, 1., 4),
    (1., 1., 300., 16), (1., 1., 800., 16),
])
def test_clustered_modes_cancel_after_the_binary64_product_left_its_range(
        row_scale, force_scale, decay, n_gauss):
    mp = pytest.importorskip("mpmath")
    # Couplings whose product overflows or underflows, and decays below the
    # float range, end the binary64 contraction before its cancellation test.
    system, drift, rates, row = _difference_case(3, 3e-4, 1.)
    drift = sw.LocalVertex("B", np.asarray(drift.coupling)*row_scale)
    system = model(rates, (drift, sw.LocalVertex("F", [force_scale]*4 + [0.])))
    opts = dict(component_pair=(4,), positions={"a": 0.}, t_final=decay, n_gauss=n_gauss)
    p = propagators(system, decay)
    with mp.workdps(400):
        expected = force_scale*_difference_reference(mp, rates, row*row_scale, decay, n_gauss)
        marked = system.sensitivity(("x_i(a)",), {"b": sw.Insertion(drift, replaces="B")},
                                    orders=2, propagators=p, **opts).gradient["b"]
        poly = sw.MomentPolynomial.from_system(system, ("x_i(a)",), 2, p, parameters={"b": "B"},
                                               **opts)()
        assert float(abs(mp.mpf(marked) - expected)/abs(expected)) < 1e-12
        assert float(abs(mp.mpf(poly) - expected)/abs(expected)) < 1e-12


@pytest.mark.parametrize("method", ["gauss_legendre", "exact"])
@pytest.mark.parametrize("age", [1e-9, 1e-80, 1e-90, 1e-100, 1e-150, 1e-300])
def test_covariance_modes_resolve_an_observation_just_after_the_start(age, method):
    # C_00(a, 1) = exp(-g (1-a)) (1 - exp(-2 g a)) / (2 g). For these ages its
    # g derivative is -a exp(-g) to the last digit, while the two exponentials
    # of the covariance differ only in digit 1/a of an exponent near -1.
    system = model([1., 2.])
    p = propagators(system, 1.)
    result = system.sensitivity(("x_i(a)", "x_j(b)"), {"g": ("gamma", 0)}, orders=0, propagators=p,
                                positions={"a": 0., "b": 0.}, t_final=1.,
                                external_times={"a": age, "b": 1.}, component_pair=(0, 0),
                                method=method)
    assert result.gradient["g"] == pytest.approx(-age*exp(-1.), rel=1e-14, abs=0.)


@pytest.mark.parametrize("method", ["gauss_legendre", "nquad", "qmc_scalar"])
@pytest.mark.parametrize("order, ratio", [(2, 1.001), (3, 30.), (3, 1000.)])
def test_clustered_modes_read_through_covariance_lines(order, ratio, method):
    mp = pytest.importorskip("mpmath")
    # The clustered components share one white noise and feed an unforced
    # one, so its variance is int_0^T K(v)^2 dv with
    # K(v) = sum_a B_a (exp(-g_a v) - exp(-G v))/(G - g_a), and quadratic in B.
    spacing = ratio*np.finfo(float).eps*1e12
    rates = [1 + c*spacing for c in range(order + 1)] + [3.]
    size = order + 2
    white = np.zeros((size, size))
    white[:order + 1, :order + 1] = 1.
    row = np.array([(-1)**c*comb(order, c) for c in range(order + 1)])*2.**round(-order*np.log2(spacing))
    b = np.zeros((size, size))
    b[order + 1, :order + 1] = row
    drift = sw.LocalVertex("B", b)
    noise = sw.GaussianNoise(sw.SeparableTranslation(sw.ExponentialTemporal(0., 1.),
                                                     sw.GaussianSpatial(1.)),
                             sw.ConstantImpulse(white))
    system = sw.System(sw.FieldSpec("x", size), sw.DiagonalA(rates), noise, vertices=(drift,))
    with mp.workdps(120):
        terms = []
        for weight, rate in zip(row, rates):
            c = mp.mpf(float(weight))/(mp.mpf(3) - mp.mpf(rate))
            terms += [(c, mp.mpf(rate)), (-c, mp.mpf(3))]
        expected = float(2*sum(c*d*(1 - mp.exp(-(r + s)))/(r + s) for c, r in terms for d, s in terms))
    options = dict(n_gauss=24) if method == "gauss_legendre" else {}
    if method == "qmc_scalar":
        options = dict(n_samples=512, seed=3)
    result = system.sensitivity(("x_i(a)", "x_j(b)"), {"b": sw.Insertion(drift, replaces="B")},
                                orders=2, propagators=propagators(system, 1.),
                                positions={"a": 0., "b": 0.}, t_final=1.,
                                component_pair=(order + 1, order + 1), method=method, **options)
    tolerance = {"gauss_legendre": 1e-11, "nquad": 1e-7, "qmc_scalar": 1e-2}[method]
    assert result.gradient["b"] == pytest.approx(expected, rel=tolerance, abs=0.)


@pytest.mark.parametrize("order", [1, 3])
@pytest.mark.parametrize("end", [1., 30.])
def test_every_node_of_a_decayed_covariance_line_cancels_below_roundoff(order, end):
    mp = pytest.importorskip("mpmath")
    # <x_a(T) x_b(T)> at first order in a drift row from clustered sources
    # whose noise is correlated with x_b:
    # int_0^T ds exp(-(g_a + g_b)(T - s)) sum_c B_c S_cb (1 - exp(-(g_c + g_b) s))/(g_c + g_b).
    # With these weights the sum over c is exp(-3 s) times a difference of the
    # cluster, so at late nodes it lies far below the roundoff of one summand
    # and the sum over all nodes of the rounded samples is itself roundoff.
    spacing = 2*np.finfo(float).eps*1e12
    size = order + 3
    rates = [1 + c*spacing for c in range(order + 1)] + [2., 3.]
    white = np.eye(size)
    white[:order + 1, order + 1] = white[order + 1, :order + 1] = .1
    row = [(-1)**c*comb(order, c)*(rates[c] + 2.)/.1*2.**round(-order*np.log2(spacing))
           for c in range(order + 1)]
    b = np.zeros((size, size))
    b[order + 2, :order + 1] = row
    drift = sw.LocalVertex("B", b)
    noise = sw.GaussianNoise(sw.SeparableTranslation(sw.ExponentialTemporal(0., 1.),
                                                     sw.GaussianSpatial(1.)),
                             sw.ConstantImpulse(white))
    system = sw.System(sw.FieldSpec("x", size), sw.DiagonalA(rates), noise, vertices=(drift,))
    opts = dict(component_pair=(order + 2, order + 1), positions={"a": 0., "b": 0.}, t_final=end,
                n_gauss=8, propagators=propagators(system, end))
    obs = ("x_i(a)", "x_j(b)")
    nodes, weights = np.polynomial.legendre.leggauss(8)
    with mp.workdps(120):
        expected = mp.mpf(0)
        for node, weight in zip((nodes + 1)/2, weights/2):
            s = end*node
            inner = sum(mp.mpf(float(w))*mp.mpf(.1)*(1 - mp.exp(-(mp.mpf(g) + 2)*mp.mpf(s)))/(mp.mpf(g) + 2)
                        for w, g in zip(row, rates))
            expected += mp.mpf(weight)*mp.mpf(end)*mp.exp(-5*(mp.mpf(end) - mp.mpf(s)))*inner
        marked = system.sensitivity(obs, {"b": sw.Insertion(drift, replaces="B")}, orders=1,
                                    **opts).gradient["b"]
        poly = sw.MomentPolynomial.from_system(system, obs, 1, opts.pop("propagators"),
                                               parameters={"b": "B"}, **opts)()
        assert float(abs(mp.mpf(marked) - expected)/abs(expected)) < 1e-12
        assert float(abs(mp.mpf(poly) - expected)/abs(expected)) < 1e-12


def test_growth_beyond_the_float_range_is_refused_by_name():
    # x_2 grows as exp(1e4 t) from a forced, damped pair: about 1e4336 at t = 1.
    b = np.zeros((3, 3))
    b[2, :2] = [1., -1.]
    drift = sw.LocalVertex("B", b)
    system = model([1., 1.01, -1e4], (drift, sw.LocalVertex("F", [1., 1., 0.])))
    p = system.propagators(t_max=1., diag_C=False, c_closed_form_only=True, progress=False,
                           c_closed_form=lambda x, t, y, s: np.zeros((3, 3)))
    opts = dict(component_pair=(2,), positions={"a": 0.}, t_final=1., n_gauss=4)
    with pytest.raises(ValueError, match="floating-point range"):
        system.sensitivity(("x_i(a)",), {"b": sw.Insertion(drift, replaces="B")}, orders=2,
                           propagators=p, **opts)
    with pytest.raises(ValueError, match="floating-point range"):
        sw.MomentPolynomial.from_system(system, ("x_i(a)",), 2, p, parameters={"b": "B"}, **opts)


def test_a_growing_mode_with_zero_weight_stays_out_of_the_exact_sum():
    mp = pytest.importorskip("mpmath")
    # x_3 is forced and grows as exp(1000 t), so its binary64 response sample
    # is infinite, but the drift row of x_4 gives it weight zero. The second
    # difference of the three other modes cancels and is summed exactly.
    rates = [1., 1.25, 1.5, -1000., 3.]
    b = np.zeros((5, 5))
    b[4, :4] = [1., -2., 1., 0.]
    drift = sw.LocalVertex("B", b)
    system = model(rates, (drift, sw.LocalVertex("F", [1., 1., 1., 1., 0.])))
    p = system.propagators(t_max=1., diag_C=False, c_closed_form_only=True, progress=False,
                           c_closed_form=lambda x, t, y, s: np.zeros((5, 5)))
    opts = dict(component_pair=(4,), positions={"a": 0.}, t_final=1., n_gauss=4)
    with mp.workdps(60):
        expected = _difference_reference(mp, [1., 1.25, 1.5, 3.], [1., -2., 1.], 1., 4)
        marked = system.sensitivity(("x_i(a)",), {"b": sw.Insertion(drift, replaces="B")},
                                    orders=2, propagators=p, **opts).gradient["b"]
        poly = sw.MomentPolynomial.from_system(system, ("x_i(a)",), 2, p, parameters={"b": "B"},
                                               **opts)()
        assert float(abs(mp.mpf(marked) - expected)/abs(expected)) < 1e-12
        assert float(abs(mp.mpf(poly) - expected)/abs(expected)) < 1e-12


@pytest.mark.parametrize("method, extra", [
    ("gauss_legendre", {"n_gauss": 4}), ("qmc_vectorized", {"n_samples": 64, "seed": 1}),
    ("nquad", {}),
])
def test_an_overflow_raised_by_a_coupling_callable_is_not_renamed(method, extra):
    def force(x, t):
        raise OverflowError("raised by the caller's force")

    b = np.zeros((3, 3))
    b[2, :2] = [1., -1.]
    drift = sw.LocalVertex("B", b)
    system = model([1., 1.5, 3.], (drift, sw.LocalVertex("F", force, rank=1)))
    p = propagators(system, 1.)
    opts = dict(component_pair=(2,), positions={"a": 0.}, t_final=1.)
    with pytest.raises(OverflowError, match="the caller's force"):
        system.sensitivity(("x_i(a)",), {"b": sw.Insertion(drift, replaces="B")}, orders=2,
                           propagators=p, method=method, **extra, **opts)
    if method == "gauss_legendre":
        with pytest.raises(OverflowError, match="the caller's force"):
            sw.MomentPolynomial.from_system(system, ("x_i(a)",), 2, p, parameters={"b": "B"},
                                            **extra, **opts)


def test_a_stiff_mode_outside_the_extended_range_is_reported():
    # The uncoupled growing mode widens the range of decays that must be kept
    # past exp(-250000), where the stiff mode cannot be read again.
    spacing = 30*np.finfo(float).eps*1e12
    rates = [1 + c*spacing for c in range(4)] + [4e5, -4e4, 3.]
    b = np.zeros((7, 7))
    b[6, :6] = np.array([1., -3., 3., -1., 1e-3, 0.])*2.**22
    drift = sw.LocalVertex("B", b)
    system = model(rates, (drift, sw.LocalVertex("F", [1.]*5 + [0., 0.])))
    p = system.propagators(t_max=1., diag_C=False, c_closed_form_only=True, progress=False,
                           c_closed_form=lambda x, t, y, s: np.zeros((7, 7)))
    opts = dict(component_pair=(6,), positions={"a": 0.}, t_final=1., n_gauss=4)
    with pytest.warns(RuntimeWarning, match="kept binary64 mode samples"):
        marked = system.sensitivity(("x_i(a)",), {"b": sw.Insertion(drift, replaces="B")},
                                    orders=2, propagators=p, **opts).gradient["b"]
    assert marked == pytest.approx(0.0202237830, rel=1e-7, abs=0.)


def test_growing_and_stiff_modes_beside_a_cancelling_pair_keep_their_binary64_value():
    # d<x_3(1)>/db for dx_3 = (0.1 x_3 + b (x_0 - x_1 + 1e-3 x_2)) dt with unit forces:
    # sum_a w_a/g_a ((exp(0.1) - 1)/0.1 - (exp(0.1) - exp(-g_a))/(g_a + 0.1)).
    # The rule does not resolve the stiff mode, which carries 2.5e-6 of the value.
    rates = [1., 1.01, 4e5, -.1]
    b = np.zeros((4, 4))
    b[3, :3] = [1., -1., 1e-3]
    drift = sw.LocalVertex("B", b)
    system = model(rates, (drift, sw.LocalVertex("F", [1., 1., 1., 0.])))
    p = system.propagators(t_max=1., diag_C=False, c_closed_form=lambda x, t, y, s: np.zeros((4, 4)),
                           c_closed_form_only=True, progress=False)
    result = system.sensitivity(("x_i(a)",), {"b": sw.Insertion(drift, replaces="B")}, orders=2,
                                propagators=p, component_pair=(3,), positions={"a": 0.},
                                t_final=1., n_gauss=24)
    expected = sum(w*(expm1(.1)/.1 - (exp(.1) - exp(-g))/(g + .1))/g
                   for w, g in zip(b[3, :3], rates))
    assert result.gradient["b"] == pytest.approx(expected, rel=1e-5, abs=0.)


@pytest.mark.parametrize("order, ratio", [(3, 30.), (4, 2.)])
def test_clustered_modes_beside_a_stiff_source_feed_a_growing_mode(order, ratio):
    mp = pytest.importorskip("mpmath")
    # The growing target leaves no rate-free bound on a decayed mode, and the
    # stiff source decays past any fixed exponent range within the window.
    spacing = ratio*np.finfo(float).eps*1e12
    system, drift, rates, row = _difference_case(order, spacing, 1.)
    rates = rates[:-1] + [4e5, -.1]
    row = np.append(row, 1e-3)
    b = np.zeros((order + 3, order + 3))
    b[-1, :-1] = row
    drift = sw.LocalVertex("B", b)
    system = model(rates, (drift, sw.LocalVertex("F", [1.]*(order + 2) + [0.])))
    p = system.propagators(t_max=1., diag_C=False, c_closed_form_only=True, progress=False,
                           c_closed_form=lambda x, t, y, s: np.zeros((order + 3, order + 3)))
    opts = dict(component_pair=(order + 2,), positions={"a": 0.}, t_final=1., n_gauss=4)
    with mp.workdps(200):
        expected = _difference_reference(mp, rates, row, 1., 4)
        marked = system.sensitivity(("x_i(a)",), {"b": sw.Insertion(drift, replaces="B")},
                                    orders=2, propagators=p, **opts).gradient["b"]
        poly = sw.MomentPolynomial.from_system(system, ("x_i(a)",), 2, p, parameters={"b": "B"},
                                               **opts)()
        assert float(abs(mp.mpf(marked) - expected)/abs(expected)) < 1e-12
        assert float(abs(mp.mpf(poly) - expected)/abs(expected)) < 1e-12


def test_underflow_far_from_clustered_rates_stays_on_binary64_modes(monkeypatch):
    # Long after every mode has decayed the fast contraction underflows.
    # That is not a cancellation and needs no unrounded mode.
    from sft_wick import _marked_evaluation as marked

    cubic = np.zeros((2, 2, 2))
    cubic[0, 1, 1], cubic[1, 0, 1], cubic[1, 1, 0], cubic[0, 0, 0] = .2, .1, .1, .06
    vertex = sw.LocalVertex("F", cubic)
    system = model([.8, 1.3], (vertex,))

    def unrounded(*args):
        raise AssertionError("extended-precision response modes were read")
    monkeypatch.setattr(marked, "response_batches", unrounded)
    result = system.sensitivity(("x_i(a)", "x_j(b)", "x_k(c)"),
                                {"f": sw.Insertion(vertex, replaces="F")}, orders=1,
                                propagators=propagators(system, 3000.),
                                positions=dict.fromkeys("abc", 0.), t_final=3000.,
                                component_pair=(0, 1, 1), method="qmc_vectorized",
                                n_samples=256, seed=1)
    assert np.isfinite(result.gradient["f"])

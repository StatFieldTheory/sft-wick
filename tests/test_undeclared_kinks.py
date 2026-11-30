"""Undeclared coincidence planes in the public quadrature entry points."""
import warnings

import numpy as np
import pytest

from tests.test_gl_chunked_integration import K_RAW, T_MIN, _cumulant, _eval3, _square_total


@pytest.mark.parametrize("scale", [0.2, 1.0])
def test_coupling_cusp_in_a_swept_time_against_pinned_partners(scale):
    """The cube is symmetric in its legs; after absorption only x is swept."""
    def coupling(x, t):
        differences = [np.abs(t[i] - t[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
        return K_RAW * sum(differences) / (3 * scale)

    expansion, props = _cumulant(coupling, absorbed=True)
    L, a = 1.2 * scale, 0.47 * scale
    with pytest.warns(UserWarning, match="Undeclared coupling kink.*x = y|Undeclared coupling kink.*y = x"):
        result = _eval3(expansion, props, 3, t_final=T_MIN + L, n_gauss=2,
                        integrate_over={"x"}, external_times={"y": T_MIN + a, "z": T_MIN + L})
    expected = K_RAW[0, 1, 1] * ((a*a + (L-a)**2)/2 + L*L/2 + L*(L-a)) / (3 * scale)
    assert result.total == pytest.approx(expected, rel=3e-14, abs=0.0)


def test_undeclared_white_covariance_reports_the_split_and_recovers_the_area():
    def covariance(x, t, y, s):
        return np.exp(-np.abs(t - s))[:, None, None]

    with pytest.warns(UserWarning, match="Undeclared closed-form C.*t1 = t2"):
        area = _square_total(covariance, n_gauss=8, vectorized=True)
    assert area == pytest.approx(2 * np.exp(-1), rel=5e-15, abs=0.0)


def test_declared_smooth_or_undeclared_polynomial_has_no_warning():
    def polynomial(x, t):
        return K_RAW * (1 + np.sum((np.asarray(t) - T_MIN)**2))

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for declared in (None, False):
            polynomial.has_coincident_time_kinks = declared
            expansion, props = _cumulant(polynomial)
            L = 1.2
            got = _eval3(expansion, props, 7, t_final=T_MIN + L, n_gauss=2)
            assert got.total == pytest.approx(K_RAW[0, 1, 1] * (1 + L*L) * L**3, rel=1e-14, abs=0.0)


def test_unresolved_absolute_clock_requires_a_coupling_declaration():
    import sft_wick as sw
    from tests.test_gl_chunked_integration import ZeroC, _noise
    from tests.test_gl_white_noise_kinks import _entries, _probe

    start = 1e14
    def cusp(x, t):
        distance = sum(abs(t[i] - t[j]) for i, j in ((0, 1), (0, 2), (1, 2)))
        return np.full((1, 1, 1), distance / 3)

    system = sw.System(field=sw.FieldSpec("phi", 1), linear=sw.DiagonalA(gamma=[0.]),
                       nonlocal_vertices=[sw.NonLocalVertex("K", order=3, coupling=cusp,
                                                           already_R_contracted=True)],
                       noise=_noise(), t_min=start)
    props = system.propagators(t_max=start+1, c_closed_form=ZeroC(1), c_closed_form_only=True,
                               progress=False)
    ex = system.expand(("phi(x)", "phi(y)", "phi(z)"), orders=[1])
    opts = dict(positions=dict.fromkeys("xyz", 0.), t_final=start+1, external_times={"y": start+.375, "z": start+1},
                integrate_over={"x"}, method="gauss_legendre", n_gauss=2)
    with pytest.raises(ValueError, match="clock precision.*has_coincident_time_kinks"):
        ex.evaluate(props, **opts)
    cusp.has_coincident_time_kinks = True
    a = 0.375
    area = ((a*a + (1-a)**2)/2 + 0.5 + 1-a) / 3
    assert ex.evaluate(props, **opts).total == pytest.approx(area, rel=3e-15, abs=0.0)

    # A closed-form cache already supports conservative splitting. An
    # unresolved stencil requests the cut even when all samples appear flat.
    assert _probe(_entries(lambda tau: np.ones_like(tau)), 1., offset=start)


def test_swept_median_has_cuts_at_intermediate_ranks():
    import sft_wick as sw
    from tests.test_gl_chunked_integration import ZeroC, _noise

    def median_kernel(x, times):
        return (np.median(times, axis=0)**2).reshape(-1, 1, 1, 1, 1, 1)

    system = sw.System(field=sw.FieldSpec("phi", 1), linear=sw.DiagonalA(gamma=[0.]),
                       nonlocal_vertices=[sw.NonLocalVertex(
                           "K", order=5, coupling=median_kernel, coupling_vectorized=True,
                           already_R_contracted=True)], noise=_noise())
    props = system.propagators(t_max=1., c_closed_form=ZeroC(1), c_closed_form_only=True,
                               progress=False)
    points = "xyzuv"
    ex = system.expand(tuple(f"phi({p})" for p in points), orders=[1])
    with pytest.warns(UserWarning, match="Undeclared coupling kink"):
        got = ex.evaluate(props, positions=dict.fromkeys(points, 0.), t_final=1.,
                          integrate_over="all", method="gauss_legendre", n_gauss=4)
    # Median of five uniform times has the Beta(3,3) law.
    assert got.total == pytest.approx(2 / 7, rel=2e-14, abs=0.0)


@pytest.mark.parametrize("extremum", [np.min, np.max])
def test_companion_partitions_a_swept_pair(extremum):
    """A fixed third time truncates the minimum or maximum of two uniforms."""
    def kernel(x, t):
        return (extremum(t, axis=0) - T_MIN)[..., None, None, None] * K_RAW

    ex, props = _cumulant(kernel, absorbed=True, vectorized=True)
    a = 0.47
    with pytest.warns(UserWarning, match="Undeclared coupling kink") as seen:
        result = _eval3(ex, props, 3, t_final=T_MIN + 1, n_gauss=3,
                        integrate_over={"x", "y"}, external_times={"z": T_MIN + a})
    area = a - a**2 + a**3/3 if extremum is np.min else (2 + a**3)/3
    assert len(seen) == 3
    assert result.total == pytest.approx(K_RAW[0, 1, 1] * area, rel=2e-14, abs=0.0)


def test_wide_constant_probe_uses_bounded_tensor_storage():
    import tracemalloc

    n = 16
    tensor = np.ones((n,) * 3)
    def constant(x, t):
        return tensor

    ex, props = _cumulant(constant, n=n, absorbed=True)
    tracemalloc.start()
    try:
        result = _eval3(ex, props, 1, n_gauss=2, t_final=T_MIN + 1,
                        integrate_over={"x"}, external_times={"y": T_MIN + .5})
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result.total == pytest.approx(1)
    assert peak < 60 * tensor.nbytes


def test_affine_probe_and_covariance_memo_follow_response_bounds():
    import sft_wick as sw
    from sft_wick.evaluate import integrate_moment
    from sft_wick.expressions import Propagator, Rational, Symbol
    from sft_wick.perturbation import DiagramTerm
    from tests.test_gl_chunked_integration import _noise

    # R(x,u) limits d=u-delay to [0,x-delay]. Record only the probe batches.
    sampled = []
    def covariance(x, t, y, s):
        if len(t) > 5:
            sampled.append((t.copy(), s.copy()))
        return np.ones((len(t), 1, 1))

    model = sw.System(sw.FieldSpec("phi", 1), sw.DiagonalA([0.]), _noise())
    props = model.propagators(t_max=1., c_closed_form=covariance, c_closed_form_only=True,
                              c_closed_form_vectorized=True, progress=False)
    term = DiagramTerm(
        (Propagator("R", None, None, "x", "u"), Propagator("C", None, None, "d", "y")),
        Symbol("b", spatial_args=("d", "y")), Rational(1), ("u", "d"), (), 0,
        time_lags=(("d", "u", .1),),
    )
    def cusp(x, t):
        return abs(t[0] - t[1])

    integrand = term.build_integrand({"b": cusp})
    for end, pin, expect_probe in ((.6, .7, False), (1., .2, True), (1., .6, True),
                                   (.8, .6, True), (.8, .6, False)):
        sampled.clear()
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            value, _ = integrate_moment(integrand, 1., props.cache, method="gauss_legendre",
                                        n_gauss=3, external_times={"x": end, "y": pin})
        hi = end - .1
        expected = ((pin**2 + (hi-pin)**2)/2 if pin < hi else pin*hi-hi**2/2)
        assert value == pytest.approx(expected, rel=3e-15, abs=0.0)
        assert any("Undeclared coupling kink" in str(msg.message) for msg in seen) == (pin < hi)
        assert bool(sampled) == expect_probe
        for t, s in sampled:
            assert np.all(s == pin)
            assert np.all((t >= 0) & (t <= hi))


def test_inaccessible_rank_orders_are_pruned_and_large_probes_request_a_declaration():
    from sft_wick._kink_probes import _rank_cells

    # Nine interior comparisons create 512 distinct cells. When all clocks
    # are causally ordered below the anchor there is just one.
    n = 11
    cube = [[0 if i == j or j == 0 else 1 for j in range(n)] for i in range(n)]
    comparisons = [(1, k, 0) for k in range(2, n)]
    with pytest.raises(ValueError, match="256 feasible"):
        list(_rank_cells(cube, comparisons))
    for _, k, _ in comparisons:
        cube[1][k] = 0
    assert len(list(_rank_cells(cube, comparisons))) == 1


@pytest.mark.parametrize("swept, fixed", [("x", "y"), ("y", "x")])
def test_windowed_covariance_at_the_pinned_ordinate(swept, fixed):
    import sft_wick as sw
    from tests.test_gl_chunked_integration import _noise

    a, width = 0.54, 0.105
    def window(t):
        return np.maximum(0, 1 - ((t - a) / width)**2)**4

    def covariance(x, t, y, s):
        return (1 + window(t)*window(s)*np.minimum(t, s))[:, None, None]

    model = sw.System(sw.FieldSpec("phi", 1), sw.DiagonalA([0.]), _noise())
    props = model.propagators(t_max=1., c_closed_form=covariance, c_closed_form_only=True,
                              c_closed_form_vectorized=True, progress=False)
    ex = model.expand(("phi(x)", "phi(y)"), orders=[0])
    def run(pin):
        return ex.evaluate(props, positions={"x": 0., "y": 0.}, method="gauss_legendre", n_gauss=32, t_final=1.,
                           integrate_over={swept}, external_times={fixed: pin}).total

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert run(.2) == pytest.approx(1.)
    with pytest.warns(UserWarning, match="Undeclared closed-form C"):
        measured = run(a)
    covariance.has_diagonal_kink = True
    assert measured == run(a)
    assert measured == pytest.approx(1 + a*width*256/315 - width**2/10, abs=1e-5)


def _four_external_times(legs):
    from sft_wick.expressions import Propagator, Rational, Symbol
    from sft_wick.perturbation import DiagramTerm

    return DiagramTerm(
        (Propagator("C", None, None, "a", "b"), Propagator("C", None, None, "u", "v")),
        Symbol("K", spatial_args=tuple(legs)), Rational(1), (), (), 0,
    )


def test_companion_probes_span_every_ordered_region():
    from itertools import permutations
    from sft_wick._core.shifted_times import ShiftedDomain
    from sft_wick._kink_probes import _crossing_samples

    legs = tuple("abuv")
    spatial = _four_external_times(legs).build_integrand({"K": lambda x, t: 1.}).spatial
    domain = ShiftedDomain(spatial, (), legs, {}, 1., 1., 0.)
    seen = set()
    for times, _ in _crossing_samples(domain, ("a", "b"), legs):
        # The free clock coordinates on a=b are (a,u,v). Probe support in
        # each chamber must have volume in all three directions.
        centres = times[[0, 2, 3], :, 0, 2].T
        for omitted in range(len(centres)):
            remaining = np.delete(centres, omitted, axis=0)
            assert np.linalg.matrix_rank(remaining[1:] - remaining[0]) == 3
        ranks = np.argsort(centres, axis=1)
        assert np.all(ranks == ranks[0])
        seen.add(tuple(ranks[0]))
    assert seen == set(permutations(range(3)))


@pytest.mark.parametrize("labels", ["abuv", "uvba", "bavu"])
def test_one_sided_companion_order_and_spatial_labels(labels):
    import sft_wick as sw
    from sft_wick.evaluate import integrate_moment
    from tests.test_gl_chunked_integration import _noise

    def one(x, t, y, s):
        return np.ones(np.broadcast(t, s).shape + (1, 1))

    one.has_diagonal_kink = False
    model = sw.System(sw.FieldSpec("phi", 1), sw.DiagonalA([0.]), _noise())
    cache = model.propagators(t_max=1., c_closed_form=one, c_closed_form_only=True,
                              c_closed_form_vectorized=True, progress=False).cache
    positions = dict(zip("abuv", [0., .25, .75, 1.]))
    def coupling(x, t):
        a, b, u, v = t
        weight = 2 + x[2] - x[3]
        return weight * abs(a-b) * max(0., u-v)**2 * max(0., (u-a)*(v-a))

    integrand = _four_external_times(labels).build_integrand({"K": coupling})
    with pytest.warns(UserWarning, match="Undeclared coupling kink") as seen:
        value, _ = integrate_moment(integrand, 1., cache, method="gauss_legendre",
                                    positions=positions, integrate_over="all", n_gauss=5)
    assert any(f"{labels[0]} = {labels[1]}" in str(w.message) or
               f"{labels[1]} = {labels[0]}" in str(w.message) for w in seen)
    # Symmetric u,v integration gives 29/9072 before selecting u > v.
    weight = 2 + positions[labels[2]] - positions[labels[3]]
    assert value == pytest.approx(weight * 29/18144, rel=2e-13, abs=0.)


@pytest.mark.parametrize("lo,hi", [(0., .25), (.75, 1.), (.40, .60), (.21, .46), (.54, .79)])
def test_poisson_exposure_detects_early_late_and_interior_rate_windows(lo, hi):
    # The source event time S is a scaled Beta(4,4) on [lo,hi].
    # Its CDF at the minimum of three times is a physical Poisson cumulant.
    def kernel(x, t):
        q = np.clip((np.min(t, axis=0) - T_MIN - lo) / (hi - lo), 0., 1.)
        cdf = q**4 * (35 + q * (-84 + q * (70 - 20*q)))
        return cdf[:, None, None, None]

    def evaluate():
        exp, props = _cumulant(kernel, n=1, absorbed=True, vectorized=True)
        return _eval3(exp, props, 128, n_gauss=64, comps=(0, 0, 0), t_final=T_MIN+1,
                      integrate_over={"x", "y"}, external_times={"z": T_MIN+1}).total

    with pytest.warns(UserWarning, match="Undeclared coupling kink"):
        probed = evaluate()
    kernel.has_coincident_time_kinks = True
    assert probed == evaluate()
    # Two uniform observations both follow S with probability E[(1-S)^2].
    width = hi-lo
    expected = (1-lo)**2 - (1-lo)*width + 5*width**2/18
    assert probed == pytest.approx(expected, rel=3e-5, abs=0.)


def test_probe_covers_time_and_its_reflection_between_pins():
    from sft_wick._core.shifted_times import ShiftedDomain
    from sft_wick._kink_probes import _crossing_samples

    legs = tuple("abuv")
    spatial = _four_external_times(legs).build_integrand({"K": lambda x, t: 1.}).spatial
    def probe(u, v):
        domain = ShiftedDomain(spatial, (), ("a", "b"), {"u": u, "v": v}, 1., 1., 0.)
        groups = []
        for times, _ in _crossing_samples(domain, ("a", "b"), legs):
            groups.append(np.sort(times[0, :, 0, 2]))
        return sorted(groups, key=lambda t: t[0])

    forward = probe(.27, .81)
    reverse = probe(.73, .19)
    assert len(forward) == len(reverse) == 3
    for i, (lo, hi) in enumerate(((0., .27), (.27, .81), (.81, 1.))):
        t = forward[i]
        np.testing.assert_allclose(t, 1-reverse[-i-1][::-1], atol=3e-16, rtol=0.)
        # The longest reachable window with fewer than two probe times
        # is the interval spanned by two consecutive spacings.
        q = np.r_[0., (t-lo)/(hi-lo), 1.]
        assert np.max(q[2:]-q[:-2]) <= .125 + 3e-15

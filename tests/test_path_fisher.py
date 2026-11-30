"""Finite-time information of fully observed polynomial diffusions."""

from dataclasses import replace

import numpy as np
import pytest

import sft_wick as sw


def white_system(gamma, impulse, *, vertices=()):
    return sw.System(
        field=sw.FieldSpec("u", len(gamma)), linear=sw.DiagonalA(gamma),
        noise=sw.GaussianNoise(sw.SeparableTranslation(
            sw.ExponentialTemporal(0.0, 1.0), sw.GaussianSpatial(1.0),
        ), impulse),
        vertices=vertices, t_min=0.5,
    )


def triangular_system():
    # dx=(-x+beta*y*y+delta*x*y)dt+dW_x, dy=-y*dt+dW_y at beta=1, delta=0.
    # The finite Itô generator preserves degree with weights (2,1) on (x,y).
    # Exponentiating it for the integrated score products gives these coefficients.
    spatial = sw.SpatialImpulse(lambda x, y: (1.0 if x == y else 0.3) *
                                np.array([[0.5, 0.2], [0.2, 0.35]]))
    drift = np.zeros((2, 2, 2))
    drift[0, 1, 1] = 1.0
    system = white_system([1.0, 1.0], spatial, vertices=[sw.LocalVertex("F", drift)])
    params = {"gx": ("gamma", 0), "gy": ("gamma", 1),
              "beta": ("F", 0, 1, 1), "delta": ("F", 0, 0, 1)}
    return system, params


@pytest.mark.parametrize("options", [{}, {"n_time": 6, "n_gauss": 6}])
def test_equivalent_isotropic_drift_inputs_give_the_same_component_scores(options):
    system = white_system([.7, .7], sw.ConstantImpulse([[1., .2], [.2, .8]]))
    params = {"gx": ("gamma", 0), "gy": ("gamma", 1)}
    def by_order(rates):
        model = replace(system, linear=sw.DiagonalA(rates))
        return sw.path_fisher(model, params, sites=[0], t_final=1., **options).by_order

    reference = by_order([.7, .7])
    for rates in (.7, np.array(.7), [.7], [.7, .7, .7]):
        np.testing.assert_array_equal(by_order(rates), reference)


@pytest.mark.parametrize("dtype", ["datetime64[ns]", "timedelta64[ns]"])
def test_drift_rate_rejects_calendar_and_duration_arrays(dtype):
    system = white_system([1., 1.], sw.ConstantImpulse(np.eye(2)))
    rates = np.array([1, 1], dtype=dtype)
    model = replace(system, linear=sw.DiagonalA(rates))
    with pytest.raises(ValueError, match="finite real"):
        sw.path_fisher(model, {"g": ("gamma", 0)}, sites=[0], t_final=1.)


def test_three_site_drift_information_by_order():
    system, params = triangular_system()
    result = sw.path_fisher(system, params, sites=[0, 1, 2], t_final=2.5)
    upper = np.triu_indices(4)
    expected = np.array([
        [2.93447353780849, -.670736808641941, 0, 0, 2.93447353780849,
         0, 0, .860944423557434, .491968242032820, .651488019759626],
        [0, 0, -.272614246982994, -.336708264992311, 0, 0, 0.1809286952877433, 0, 0, 0],
        [0.16550444833123365, 0, 0, 0, 0, 0, 0, 0, 0, .102162273485582],
    ])
    for order, coefficients in enumerate(expected):
        np.testing.assert_allclose(result.by_order[order][upper], coefficients,
                                   rtol=0.0, atol=1e-10)
        np.testing.assert_array_equal(result.by_order[order].T, result.by_order[order])
    np.testing.assert_allclose(result.matrix[upper], expected.sum(axis=0), rtol=0.0, atol=1e-10)
    assert tuple(result.parameters) == tuple(params)
    assert np.linalg.eigvalsh(result.matrix)[0] > 0.3


@pytest.mark.parametrize("gamma", [0.0, 0.8, -0.8])
def test_scalar_damping_information(gamma):
    result = sw.path_fisher(white_system([gamma], sw.ConstantImpulse(2.75)),
                            {"damping": ("gamma", 0)}, sites=[5.0], t_final=2.0)
    t = 1.5
    expected = (t**2 / 2 if gamma == 0.0 else
                t / (2*gamma) + np.expm1(-2*gamma*t) / (4*gamma**2))
    np.testing.assert_allclose(result.matrix, [[expected]], rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(result.by_order[1:], 0)


def test_refuses_incomplete_observation_and_singular_driving():
    # All points share one Brownian increment, even though the one-site rate is positive.
    system = white_system([1.0], sw.ConstantImpulse(0.5))
    kwargs = dict(params={"rate": ("gamma", 0)}, sites=[0.0, 1.0], t_final=1.5)
    with pytest.raises(ValueError, match="positive definite|singular"):
        sw.path_fisher(system, **kwargs)
    independent = replace(system, noise=replace(
        system.noise, sigma2=sw.SpatialImpulse(lambda x, y: np.array([[float(x == y)]]))))
    with pytest.raises(ValueError, match="full observation|fully observed"):
        sw.path_fisher(independent, observed=[(0, 0)], **kwargs)


@pytest.mark.parametrize("noise_rate", [1e-200, 1e200])
def test_quadratic_score_in_diffusion_units(noise_rate):
    # Brownian motion: E[X(t)^4] / q = 3*q*t^2. The raw fourth moment
    # underflows or overflows float64 at these units; its Fisher stays finite.
    system = replace(white_system([0.0], sw.ConstantImpulse(noise_rate)), t_min=2.0**52)
    result = sw.path_fisher(system, {"f": ("F", 0, 0, 0)}, sites=[0],
                            t_final=system.t_min + 2.0, max_order=0)
    np.testing.assert_allclose(result.matrix, [[8 * noise_rate]], rtol=1e-13, atol=0.0)


@pytest.mark.parametrize("grid", [{}, {"n_time": 2, "n_gauss": 2}])
@pytest.mark.parametrize("mixed", [False, True])
def test_integer_drift_retains_unit_difference_above_float_precision(grid, mixed):
    # For independent Brownian Y, Z and R, dX=((H+1)Y²-HZ²)dt+dB_x
    # gives E[X(t)R(t)²]=t³/2. Both tensor entries fit exactly in int64.
    drift = np.zeros((4, 4, 4), dtype=np.int64)
    drift[0, 1, 1] = 2**54 + 1
    drift[0, 2, 2] = -(2**54)
    if mixed:
        drift = drift.tolist()
        drift[0][0][0] = 0.0
    model = white_system([0.]*4, sw.ConstantImpulse(np.eye(4)),
                         vertices=[sw.LocalVertex("drive", drift)])
    result = sw.path_fisher(model, {"gx": ("gamma", 0), "f": ("F", 0, 3, 3)},
                            sites=[0], t_final=model.t_min + 1., max_order=1, **grid)
    assert result.by_order[1, 0, 1] == pytest.approx(-1/8, rel=2e-15, abs=0.)


def test_three_site_joint_variances_after_many_relaxation_times():
    # The (2,1)-weighted hierarchy of the triangular diffusion closes exactly.
    # These are the integrated joint scores from the untruncated transient law.
    system, params = triangular_system()
    result = sw.path_fisher(system, params, sites=[0, 1, 2], t_final=256.5)
    target = np.array([
        [579.551989776235, -113.555555555556, -82.909200424383, -105.136948302469],
        [-113.555555555556, 496.805555555556, 0, 57.760262345679],
        [-82.909200424383, 0, 173.277526041667, 99.015729166667],
        [-105.136948302469, 57.760262345679, 99.015729166667, 179.118879222608],
    ])
    np.testing.assert_allclose(result.matrix, target, atol=1e-11, rtol=5e-12)
    np.testing.assert_allclose(np.diag(np.linalg.inv(result.matrix)),
                               np.diag(np.linalg.inv(target)), rtol=5e-12, atol=0)
    assert result.c_source == "ito_generator"
    assert result.n_gauss is None and result.n_time is None


def test_coupled_order_coefficients_match_independent_wick_quadrature():
    # Bidirectional quadratic drift, unequal damping and asymmetric off-site
    # covariance blocks exercise permutations of input legs and both sites.
    q = np.array([[1., .2, .1, .08], [.2, .7, -.1, .12],
                  [.1, -.1, .8, .05], [.08, .12, .05, .9]])
    noise = sw.SpatialImpulse(lambda x, y: q[2*int(x):2*int(x)+2, 2*int(y):2*int(y)+2])
    drift = np.array([[[.11, -.03], [.02, .12]],
                      [[.05, .08], [-.01, -.04]]])
    system = white_system([.6, 1.4], noise, vertices=[sw.LocalVertex("A", drift)])
    params = {"gx": ("gamma", 0), "b": ("F", 1, 1, 0)}
    kwargs = dict(sites=[0, 1], t_final=.85, max_order=2)
    default = sw.path_fisher(system, params, **kwargs)
    wick = sw.path_fisher(system, params, n_gauss=6, n_time=7, **kwargs)
    assert wick.n_gauss == 6 and wick.n_time == 7
    assert wick.c_source != default.c_source
    np.testing.assert_allclose(default.by_order, wick.by_order, rtol=2e-10, atol=2e-14)


@pytest.mark.parametrize("quadrature", [{}, {"n_time": 6}])
@pytest.mark.parametrize(("noise_rate", "duration", "expected"), [
    (1e300, 1e-110, 1e-30), (1e-300, 1e110, 1e30),
])
def test_quadratic_score_is_invariant_to_time_and_field_units(
        noise_rate, duration, expected, quadrature):
    # Brownian motion has I_FF = q*T**3 even when T**3 is unrepresentable.
    system = replace(white_system([0.0], sw.ConstantImpulse(noise_rate)), t_min=0.0)
    result = sw.path_fisher(system, {"f": ("F", 0, 0, 0)}, sites=[0],
                            t_final=duration, max_order=0, **quadrature)
    np.testing.assert_allclose(result.matrix.item(), expected, rtol=2e-14, atol=0)


def test_damping_information_with_a_stiff_transient():
    duration = 1e12
    system = white_system([1.0], sw.ConstantImpulse(.5))
    result = sw.path_fisher(system, {"g": ("gamma", 0)}, sites=[0],
                            t_final=system.t_min + duration)
    np.testing.assert_allclose(result.matrix.item(), duration / 2 - .25, rtol=2e-14)


@pytest.mark.parametrize("quadrature", [{}, {"n_time": 5, "n_gauss": 4}])
def test_unscored_downstream_drift_and_damping_leave_the_marginal_law_fixed(quadrature):
    # X = B_x + int Y^2, Y = B_y. Neither the rate nor the coupling in dZ
    # enters the marginal law. Pairing two Brownian squares gives the ratios.
    drift = np.zeros((3, 3, 3))
    drift[0, 1, 1] = 1.
    drift[2, 1, 1] = 1e180
    system = white_system([0., 0., 1e120], sw.ConstantImpulse(np.eye(3)),
                          vertices=[sw.LocalVertex("F", drift)])
    params = {"gamma": ("gamma", 0), "beta": ("F", 0, 1, 1)}
    result = sw.path_fisher(system, params, sites=[0], t_final=1.5, **quadrature)
    target = np.array([[[.5, 0], [0, 1]], [[0, -7/24], [-7/24, 0]], [[7/60, 0], [0, 0]]])
    np.testing.assert_allclose(result.by_order, target, rtol=4e-14, atol=1e-15)


@pytest.mark.parametrize("quadrature", [{}, {"n_time": 5, "n_gauss": 4}])
@pytest.mark.parametrize(("powers", "expected"), [
    (((0, 0), (-1074, -539)), 17/16),
    (((600, 300), (-474, -239)), 17/16),
    (((-537, -269), (537, 269)), 2.5),
])
def test_independent_sites_add_in_heterogeneous_field_units(quadrature, powers, expected):
    diffusion = [np.diag(np.ldexp([1., 1.], row)) for row in powers]
    noise = sw.SpatialImpulse(lambda x, y: diffusion[int(x)] if x == y else np.zeros((2, 2)))
    system = white_system([0., 0.], noise)
    result = sw.path_fisher(system, {"b": ("F", 0, 1, 1)}, sites=[0, 1],
                            t_final=1.5, max_order=0, **quadrature)
    np.testing.assert_allclose(result.matrix.item(), expected, rtol=3e-14, atol=0.)


@pytest.mark.parametrize("quadrature", [{}, {"n_time": 5, "n_gauss": 4}])
def test_correlated_sites_in_different_units_and_both_site_orders(quadrature):
    # For X_i = B_xi + int Y_i^2, write v_i = Q_yiyi/sqrt(Q_xixi).
    # Pair the two Y_i² factors first, then integrate over their time arguments.
    powers = np.array([[600, 300], [-474, -239]])
    rate = np.ldexp(np.ones((2, 2)), powers)
    std = np.sqrt(rate)
    correlation = np.array([.25, -.5])
    def kernel(x, y):
        i, j = int(x), int(y)
        return np.diag(rate[i] if i == j else std[i]*std[j]*correlation)
    tensor = np.zeros((2, 2, 2))
    tensor[0, 1, 1] = 1.
    system = white_system([0., 0.], sw.SpatialImpulse(kernel),
                          vertices=[sw.LocalVertex("F", tensor)])
    params = {"g": ("gamma", 0), "b": ("F", 0, 1, 1)}
    v = rate[:, 1]/std[:, 0]
    weights = np.outer(v, v)*np.linalg.inv([[1., .25], [.25, 1.]])
    r2 = np.array([[1., .25], [.25, 1.]])
    gb = -np.sum(weights*(1/8 + r2/6))
    expected = np.array([[[1., 0.], [0., np.sum(weights*(1+2*r2)/3)]],
                         [[0., gb], [gb, 0.]], [[np.sum(weights*(1/20+r2/15)), 0], [0, 0]]])
    for sites in ([0, 1], [1, 0]):
        result = sw.path_fisher(system, params, sites=sites, t_final=1.5, **quadrature)
        np.testing.assert_allclose(result.by_order, expected, rtol=4e-14, atol=2e-15)


@pytest.mark.parametrize("quadrature", [{}, {"n_time": 5}])
def test_refuse_unrepresentable_products_of_reachable_couplings(quadrature):
    # Both X² and Y² feed the scored X, and the second powers of the
    # normalized couplings cannot both be retained in normal float64 range.
    drift = np.zeros((2, 2, 2))
    drift[0, 0, 0] = 1e-180
    drift[0, 1, 1] = 1e180
    system = white_system([1., 1.], sw.ConstantImpulse(np.eye(2)),
                          vertices=[sw.LocalVertex("F", drift)])
    with pytest.raises(ValueError, match="reachable drift products"):
        sw.path_fisher(system, {"g": ("gamma", 0)}, sites=[0], t_final=1.5, **quadrature)


@pytest.mark.parametrize(("quadrature", "counts"), [
    ({"n_time": 7}, (12, 7)), ({"n_gauss": 5}, (5, 16)),
])
def test_explicit_grid_provenance_and_zero_odd_orders(quadrature, counts):
    system = white_system([0.], sw.ConstantImpulse(1.))
    result = sw.path_fisher(system, {"F": ("F", 0, 0, 0)}, sites=[0],
                            max_order=3, t_final=1.5, **quadrature)
    assert (result.n_gauss, result.n_time) == counts
    assert result.c_source == "closed_form:user"
    assert result.by_order.shape == (4, 1, 1)
    np.testing.assert_array_equal(result.by_order[1:], 0.)


@pytest.mark.parametrize("quadrature", [{}, {"n_gauss": 4, "n_time": 5}])
def test_vertex_sums_are_normalized_before_rounding_in_physical_units(quadrature):
    # dY includes F*X² with a known small input diffusion. The physically
    # relevant product F*q_x stays finite even for a net F larger than float64.
    q_x = 1e-308
    for amplitudes, expected_product in (([1e308, 1e308, -1e308], 1.),
                                         ([1e308, 1e308, -1e308, -1e308], 0.),
                                         ([1e308, 1e308], 2.)):
        vertices = []
        for i, amplitude in enumerate(amplitudes):
            tensor = np.zeros((2, 2, 2))
            tensor[1, 0, 0] = amplitude
            vertices.append(sw.LocalVertex(f"F{i}", tensor))
        system = white_system([0., 0.], sw.ConstantImpulse(np.diag([q_x, 1.])),
                              vertices=vertices)
        result = sw.path_fisher(system, {"gx": ("gamma", 0), "gy": ("gamma", 1)},
                                sites=[0], t_final=1.5, **quadrature)
        np.testing.assert_allclose(result.by_order[0], .5*np.eye(2), atol=5e-16)
        np.testing.assert_allclose(result.by_order[2], np.diag([0., 7/60*expected_product**2]),
                                   rtol=3e-14, atol=0.)


@pytest.mark.parametrize("rate", [1., 2e7, 3e7, 1e20])
def test_quadratic_drift_score_with_widely_separated_relaxation_times(rate):
    # Independent OU variances. Their product is the instantaneous score
    # variance of the X*Y drift direction at each independent site.
    rate_y = 2.**26
    diffusion = sw.SpatialImpulse(lambda x, y: np.diag([1., rate_y]) * (x == y))
    system = white_system([1., rate], diffusion)
    score = sw.path_fisher(system, {"f": ("F", 0, 0, 1)}, sites=[0, 1, 2],
                           t_final=1.5, max_order=0)
    def decay(x):
        return -np.expm1(-x) / x
    target = 3*rate_y*(1 - decay(2.) - decay(2.*rate) + decay(2.+2.*rate))/(4.*rate)
    assert score.matrix.item() == pytest.approx(target, rel=5e-14, abs=0)


@pytest.mark.parametrize("grid", [{}, {"n_time": 64}, {"n_time": 128}])
def test_growing_free_field_with_finite_fourth_moment(grid):
    # E[Y^2] stays below 18; squaring the covariance in noise units alone overflows.
    d = np.diag([1., 2.**-501])
    result = sw.path_fisher(white_system([1., -178.], sw.ConstantImpulse(d)),
                            {"f": ("F", 0, 1, 1)}, sites=[0], t_final=1.5,
                            max_order=0, **grid)
    # 3 * integral of (q*expm1(356*t)/356)^2 from zero to one.
    tol = {64: 2e-9, 128: 5e-12}.get(grid.get("n_time"), 2e-14)
    assert result.matrix.item() == pytest.approx(1.2804326062791398, rel=tol, abs=0.)


@pytest.mark.parametrize("grid", [{}, {"n_time": 6}])
def test_weak_distinct_covariance_pairs_survive_change_of_field_units(grid):
    q = np.diag([1., 2.**500, 2.**500, 2.**500, 2.**500])
    q[1, 3] = q[3, 1] = q[2, 4] = q[4, 2] = 2.**-65
    params = {"f": ("F", 0, 1, 2), "h": ("F", 0, 3, 4)}
    result = sw.path_fisher(white_system([0.]*5, sw.ConstantImpulse(q)),
                            params, sites=[0], t_final=1.5, max_order=0, **grid)
    np.testing.assert_allclose(np.diag(result.matrix), 2.**1000/3, rtol=2e-14)
    assert result.matrix[0, 1] == pytest.approx(2.**-130/3, rel=2e-14, abs=0.)


def test_stiff_interacting_moment_matches_damped_integral_of_square_variance():
    from scipy.integrate import quad

    # dX=(-X+Y^2)dt+dW_x, dY=-rYdt+sqrt(2r)dW_y. The first-order
    # cross score needs E[X Y²], with sources E[Y^4]+2r E[X].
    r = 2e7
    tensor = np.zeros((2, 2, 2))
    tensor[0, 1, 1] = 1.
    model = white_system([1., r], sw.ConstantImpulse(np.diag([1., 2*r])),
                         vertices=[sw.LocalVertex("drive", tensor)])
    def integrand(t):
        variance = -np.expm1(-2*r*t)
        mean = -np.expm1(-t) - (np.exp(-t)-np.exp(-2*r*t))/(2*r-1)
        return -np.expm1(-(2*r+1)*(1-t)) * (3*variance**2+2*r*mean)/(2*r+1)
    exact = quad(integrand, 0., 1., points=[40/r, 1-40/r], epsabs=1e-14)[0]
    info = sw.path_fisher(model, {"g": ("gamma", 0), "f": ("F", 0, 1, 1)},
                         sites=[0], t_final=1.5, max_order=1)
    assert -info.by_order[1, 0, 1] == pytest.approx(exact, rel=1e-13, abs=0.)


def test_short_damped_record_resolves_cancellation_before_restoring_units():
    # q*T^3 = 1 in the Brownian limit; corrections are order T. Expanding
    # the closed form on this short interval loses hundreds of decimal digits.
    system = replace(white_system([1.], sw.ConstantImpulse(1.e300)), t_min=0.)
    info = sw.path_fisher(system, {"f": ("F", 0, 0, 0)}, sites=[0],
                          t_final=1.e-100, max_order=0)
    assert info.matrix.item() == pytest.approx(1., rel=4e-14, abs=0.)


def test_reported_order_sum_preserves_cancellation_residual():
    base = sw.path_fisher(white_system([1.], sw.ConstantImpulse(1.)), {"g": ("gamma", 0)},
                          sites=[0], t_final=1.5)
    synthetic = replace(base, by_order=np.array([2.**54, 1., -2.**54])[:, None, None])
    assert synthetic.matrix.item() == 1.


@pytest.mark.parametrize("grid", [{}, {"n_time": 2}])
def test_path_information_uses_elapsed_integer_clock_time(grid):
    start = np.int64(2**54)
    # The two independent detectors occupy adjacent integer lattice sites.
    sites = (int(start), int(start) + 1)
    noise = sw.SpatialImpulse(lambda x, y: np.array([[float(x == y)]]))
    model = replace(white_system([0.], noise), t_min=start)
    for length in (3, 5):
        end = start + length
        result = sw.path_fisher(model, {"g": ("gamma", 0)}, sites=sites,
                                t_final=end, max_order=0, **grid)
        assert result.interval == (int(start), int(end))
        assert result.sites == sites
        assert result.matrix.item() == pytest.approx(length**2)


@pytest.mark.parametrize("grid", [{}, {"n_time": 2, "n_gauss": 2}])
@pytest.mark.parametrize("representation", ["array", "mixed", "kernel"])
def test_integer_noise_retains_variance_difference_in_cross_score(grid, representation):
    # The covariance rates of Y and Z differ by one, so E[X R²]=t³/2.
    h = 2**54
    rates = np.diag(np.array([1, h+1, h, 1], dtype=np.int64))
    if representation != "array":
        rates = rates.tolist()
        rates[0][0] = 1.
    noise = sw.SpatialImpulse(lambda x, y: rates) if representation == "kernel" else sw.ConstantImpulse(rates)
    drift = np.zeros((4,)*3)
    drift[0,1,1], drift[0,2,2] = 1., -1.
    model = white_system([0.]*4, noise,
                         vertices=[sw.LocalVertex("f", drift)])
    info = sw.path_fisher(model, {"g": ("gamma", 0), "r": ("F", 0, 3, 3)},
                          sites=[0], t_final=model.t_min + 1., max_order=1, **grid)
    assert info.by_order[1,0,1] == pytest.approx(-1/8, abs=0., rel=1e-14)


def test_large_outer_rule_resolves_the_brownian_damping_score():
    model = white_system([0.], sw.ConstantImpulse(1.))
    info = sw.path_fisher(model, {"g": ("gamma", 0)}, sites=[0],
                          t_final=model.t_min + 3., max_order=0, n_time=2048)
    assert info.matrix.item() == pytest.approx(4.5, abs=0., rel=3e-14)


def test_explicit_deterministic_zero_initial_condition_has_the_same_path_law():
    system = white_system([1.], sw.ConstantImpulse(1.))
    params = {"g": ("gamma", 0)}
    implicit = sw.path_fisher(system, params, sites=[0], t_final=1.5).matrix
    zero = sw.InitialState(mean=[0.], covariance=[[0.]], cumulants=(np.zeros((1, 1, 1)),))
    explicit = sw.path_fisher(replace(system, initial_state=zero), params, sites=[0], t_final=1.5)
    np.testing.assert_array_equal(implicit, explicit.matrix)


def test_interacting_growing_field_converges_on_the_explicit_grid():
    # The unweighted free covariance includes exp(720), yet the physical
    # forcing is finite. Test the one-vertex moment, not just free pairings.
    tensor = np.zeros((2, 2, 2))
    tensor[0, 1, 1] = 1.
    system = white_system([1., -360.], sw.ConstantImpulse(np.diag([1., 2.**-1001])),
                          vertices=[sw.LocalVertex("drive", tensor)])
    params = {"g": ("gamma", 0), "f": ("F", 0, 1, 1)}
    options = dict(sites=[0], t_final=1.5, max_order=1)
    exact = sw.path_fisher(system, params, **options).by_order[1, 0, 1]
    coarse = sw.path_fisher(system, params, n_time=48, n_gauss=48, **options).by_order[1, 0, 1]
    fine = sw.path_fisher(system, params, n_time=128, n_gauss=128, **options).by_order[1, 0, 1]
    assert abs(coarse/exact-1) > 1e-3
    assert fine == pytest.approx(exact, rel=2e-9, abs=0.)


def test_explicit_grid_keeps_a_small_derivative_between_large_damped_drifts():
    # In d E[XYZ]/dt the two drift terms yield (H+1) E[Y²Z²] - H E[X²Z²].
    # At order zero these expectations are the same squared OU variance.
    h = 2.**500
    plus, minus, unit = np.zeros((3, 3, 3, 3))
    plus[0, 1, 2] = h
    minus[1, 0, 2] = -h
    unit[0, 1, 2] = 1.
    vertices = [sw.LocalVertex(name, drift) for name, drift in
                zip(("plus", "minus", "unit"), (plus, minus, unit))]
    system = white_system([1., 1., 1.], sw.ConstantImpulse(np.eye(3)), vertices=vertices)
    params = {"gamma_x": ("gamma", 0), "yz": ("F", 0, 1, 2)}
    result = sw.path_fisher(system, params, sites=[0], t_final=system.t_min + 1.,
                            max_order=1, n_gauss=4, n_time=4)

    nodes, weights = np.polynomial.legendre.leggauss(4)
    times, weights = (1 + nodes) / 2, weights / 2
    expected = 0.
    for t, outer_weight in zip(times, weights):
        u = t*times
        variance = -np.expm1(-2*u) / 2
        expected -= outer_weight*t*np.dot(weights, np.exp(-3*(t-u))*variance**2)
    assert result.by_order[1, 0, 1] == pytest.approx(expected, rel=3.e-14, abs=0.)


@pytest.mark.parametrize("offsets", [(0, 1), (1, 3)])
@pytest.mark.parametrize("grid", [{}, {"n_time": 3}])
def test_spatial_kernel_receives_the_declared_vector_site_coordinates(offsets, grid):
    # For independent Brownian sites on the unit time interval the information
    # for quadratic drift is the sum of the local diffusion rates.
    b = 2**53
    sites = [(b + i, .25) for i in offsets]

    def covariance(left, right):
        if not np.array_equal(left, right):
            return [[0.]]
        return [[4. if int(left[0]) % 2 else 1.]]

    model = white_system([0.], sw.SpatialImpulse(covariance))
    result = sw.path_fisher(model, {"f": ("F", 0, 0, 0)}, sites=sites, t_final=1.5,
                            max_order=0, **grid)
    assert result.sites == tuple(sites)
    assert result.matrix.item() == pytest.approx(sum(4 if i % 2 else 1 for i in offsets))


def test_cross_site_precision_keeps_each_site_with_its_own_component():
    # Component 0 at the first site drives component 1 at the second, and
    # not the reverse, so the diffusion matrix is not symmetric under an
    # exchange of sites at fixed components. For the linear model
    # I_ab = sum_pq P[(p,a),(q,b)] Q[(p,a),(q,b)] int_0^T (1-e^{-(ga+gb)t})/(ga+gb) dt.
    blocks = {(0., 0.): [[.9, .1], [.1, .7]], (1., 1.): [[.8, -.2], [-.2, .6]],
              (0., 1.): [[.05, .4], [-.1, .15]]}
    blocks = {sites: np.array(block) for sites, block in blocks.items()}
    blocks[1., 0.] = blocks[0., 1.].T
    rates = [.75, 1.5]
    system = white_system(rates, sw.SpatialImpulse(lambda x, y: blocks[x, y]))
    duration = 1.25
    info = sw.path_fisher(system, {"a": ("gamma", 0), "b": ("gamma", 1)}, sites=[0., 1.],
                          t_final=system.t_min + duration, max_order=0)
    diffusion = np.block([[blocks[p, q] for q in (0., 1.)] for p in (0., 1.)])
    precision = np.linalg.inv(diffusion)
    expected = np.zeros((2, 2))
    for a, b in np.ndindex(2, 2):
        total = rates[a] + rates[b]
        age = (duration + np.expm1(-total*duration)/total)/total
        expected[a, b] = age*sum(precision[2*p + a, 2*q + b]*diffusion[2*p + a, 2*q + b]
                                 for p in range(2) for q in range(2))
    assert np.linalg.eigvalsh(diffusion).min() > 0
    assert abs(diffusion[1, 2] - diffusion[0, 3]) > .1
    np.testing.assert_allclose(info.matrix, expected, rtol=1e-13, atol=0.)


def test_refuses_a_random_or_displaced_initial_state():
    system = white_system([1.], sw.ConstantImpulse(1.))
    for state in (sw.InitialState(mean=[.5], covariance=[[0.]]),
                  sw.InitialState(mean=[0.], covariance=[[.25]])):
        with pytest.raises(ValueError, match="fixed zero initial state"):
            sw.path_fisher(replace(system, initial_state=state), {"g": ("gamma", 0)},
                           sites=[0], t_final=1.5)

"""Production Dyson kernels, including time and component conventions."""

from dataclasses import replace

import numpy as np
import pytest

import sft_wick as sw
from sft_wick.ext.amputation import amputate
from sft_wick.ext.self_energy import ScalarQuarticFourthOrder, evaluate_self_energy


def _system(dim=1):
    return sw.System(
        field=sw.FieldSpec("x", n_components=dim),
        linear=sw.DiagonalA(gamma=np.arange(1, dim + 1)),
        noise=sw.GaussianNoise(
            kappa2=sw.SeparableTranslation(
                temporal=sw.ExponentialTemporal(lam=0.1, sigma_t=0.2),
                spatial=sw.ExponentialSpatial(sigma_x=1),
            )
        ),
        vertices=[sw.LocalVertex("g", -np.ones((dim,) * 4))],
        t_min=0.5,
    )


@pytest.mark.parametrize("backend", ["ordered", "scalar_grid"])
def test_causal_sunset_and_hartree_on_an_irregular_grid(backend):
    system = _system()
    g = np.array([0.5, 0.63, 1.1, 1.47])
    r = np.tril(np.exp(-np.maximum(g[:, None] - g, 0)))
    c = np.exp(-np.abs(g[:, None] - g)) * (1 + 0.15 * (g[:, None] + g))
    options = dict(response=r, covariance=c, backend=backend)
    for channel in ("R", "C"):
        obs = ["x(left)", ("psi" if channel == "R" else "x") + "(right)"]
        expansion = system.expand(obs, [1, 2], target="skeleton", progress=False)
        with pytest.raises(ValueError, match="one order"):
            expansion.self_energy(g, **options)
        hartree = expansion.self_energy(g, order=1, **options)
        sunset = expansion.self_energy(g, order=2, **options)
        assert hartree.contract == "sft-wick/self-energy-grid/v1"
        assert (hartree.target, hartree.order, hartree.channel) == (
            "skeleton",
            1,
            channel,
        )
        np.testing.assert_array_equal(hartree.grid, g)
        np.testing.assert_allclose(
            hartree.local_rate, 3 * c.diagonal() if channel == "R" else 0
        )
        np.testing.assert_allclose(
            sunset.sigma_R, -18 * r * c**2 if channel == "R" else 0
        )
        np.testing.assert_allclose(sunset.sigma_C, 6 * c**3 if channel == "C" else 0)
        np.testing.assert_array_equal(sunset.local_noise, np.zeros(len(g)))


def test_scalar_quartic_fourth_order_matches_independent_ordered_path_on_one_panel():
    times = np.array([0.5, 1.75])
    r = np.array([[1.0, 0.0], [0.4, 1.0]])
    c = np.array([[0.11, 0.06], [0.06, 0.29]])
    coupling = 0.3
    system = replace(
        _system(), vertices=[sw.LocalVertex("g", -np.full((1,) * 4, coupling))]
    )
    plan = ScalarQuarticFourthOrder(times)
    for ch, item in zip("RC", plan(r, c, coupling=coupling), strict=True):
        obs = ["x(left)", ("psi" if ch == "R" else "x") + "(right)"]
        reference = system.expand(obs, [4], target="skeleton", progress=False)
        expected = reference.self_energy(times, response=r, covariance=c, n_gauss=10)
        assert (item.contract, item.order, item.target, item.channel) == (
            "sft-wick/self-energy-grid/v1",
            4,
            "skeleton",
            ch,
        )
        np.testing.assert_array_equal(item.grid, times)
        for name in ("sigma_R", "sigma_C", "local_rate", "local_noise"):
            np.testing.assert_allclose(
                getattr(item, name), getattr(expected, name), rtol=1e-12, atol=1e-15
            )
        assert np.max(np.abs(getattr(item, "sigma_" + ch))) > 1e-5


def test_scalar_quartic_fourth_order_preserves_coarse_pins_and_channel_support():
    times = np.arange(9) / 8
    r = np.tril(np.exp(-np.abs(times[:, None] - times)))
    c = np.exp(-np.abs(times[:, None] - times)) * np.minimum.outer(times, times)
    coupling = 0.125
    full = ScalarQuarticFourthOrder(times)(r, c, coupling=coupling)
    plan = ScalarQuarticFourthOrder(times - 3, max_panels=4)
    coarse = plan(r, c, coupling=-coupling)
    for ch, item, expected in zip("RC", coarse, full, strict=True):
        a = getattr(item, "sigma_" + ch)
        b = getattr(expected, "sigma_" + ch)
        np.testing.assert_array_equal(item.grid, times - 3)
        np.testing.assert_allclose(a[::2, ::2], b[::2, ::2], rtol=1e-13, atol=1e-15)
        assert np.any(a[1::2, 1::2] != 0)
    np.testing.assert_array_equal(np.triu(coarse[0].sigma_R, 1), 0)
    np.testing.assert_array_equal(coarse[1].sigma_C, coarse[1].sigma_C.T)


def test_scalar_quartic_fourth_order_checks_grid_inputs_and_zero_coupling():
    with pytest.raises(ValueError, match="uniform"):
        ScalarQuarticFourthOrder([0, 0.2, 0.5])
    with pytest.raises(ValueError, match="at least two"):
        ScalarQuarticFourthOrder([0])
    with pytest.raises(ValueError, match="max_panels"):
        ScalarQuarticFourthOrder([0, 1], max_panels=np.bool_(True))
    plan = ScalarQuarticFourthOrder([0, 1])
    with pytest.raises(ValueError, match="causal-side diagonal"):
        plan(np.zeros((2, 2)), np.eye(2), coupling=0)
    with pytest.raises(ValueError, match="symmetric"):
        plan(np.eye(2), np.tri(2), coupling=0)
    with pytest.raises(ValueError, match="finite real scalar"):
        plan(np.eye(2), np.eye(2), coupling=1j)
    for item in plan(np.eye(2), np.eye(2), coupling=0):
        assert not np.any(item.sigma_R) and not np.any(item.sigma_C)


def test_scalar_quartic_fourth_order_balances_field_and_time_units():
    times = np.array([0.0, 1.0])
    r = np.array([[1.0, 0.0], [0.6, 1.0]])
    c = np.array([[0.1, 0.2], [0.2, 0.3]])
    coupling = 0.2
    scale = 1e85
    plan = ScalarQuarticFourthOrder(times)
    original = plan(r, c, coupling=coupling)
    field = plan(r, scale * c, coupling=coupling / scale)
    time = ScalarQuarticFourthOrder(scale * times)(r, c, coupling=coupling / scale)
    np.testing.assert_allclose(field[0].sigma_R, original[0].sigma_R, rtol=1e-13)
    np.testing.assert_allclose(
        field[1].sigma_C / scale, original[1].sigma_C, rtol=1e-13
    )
    for ch, wide, normal in zip("RC", time, original, strict=True):
        np.testing.assert_allclose(
            getattr(wide, "sigma_" + ch) * scale**2,
            getattr(normal, "sigma_" + ch),
            rtol=1e-13,
        )


@pytest.mark.parametrize(
    "times", [(0.0, 1.0, 2.0), (0.1, 0.2, 0.3)], ids=["unit", "rounded"]
)
def test_scalar_quartic_fourth_order_pin_scaling_uses_only_its_history(times):
    r = np.array([[1.0, 0.0, 0.0], [0.6, 1.0, 0.0], [0.3, 0.6, 1.0]])
    c = np.array([[0.1, 0.05, 0.0], [0.05, 0.3, 0.0], [0.0, 0.0, 1e85]])
    g = 1e-50
    short = ScalarQuarticFourthOrder(times[:2])(r[:2, :2], c[:2, :2], coupling=g)
    long = ScalarQuarticFourthOrder(times)(r, c, coupling=g)
    for ch, first, second in zip("RC", short, long, strict=True):
        base = getattr(first, "sigma_" + ch)
        assert base[1, 1] != 0
        np.testing.assert_array_equal(getattr(second, "sigma_" + ch)[:2, :2], base)


@pytest.mark.parametrize("equal_time", [True, False])
def test_matrix_noise_kernel_uses_each_raw_nonlocal_leg_time(equal_time):
    phi, psi = sw.Field("x", "physical", 2), sw.Field("p", "response", 2)
    action = sw.Action([sw.Vertex([psi, psi], "K", local=False, equal_time=equal_time)])
    obs = [phi("i", "left"), phi("j", "right")]
    result = sw.compute_moment(
        obs, action, 1, target="self_energy", routing="multiplicity"
    )
    terms = [
        amputate(t, (("x", "i", "left"), ("x", "j", "right")))
        for t in result.diagram_terms(1)
    ]

    def coupling(positions, times):
        t, s = times
        return np.array([[1 + t, 3 * t - s], [t + s / 7, 2 + t * s]]) / 2

    grid = np.array([0.15, 0.35, 0.87])
    output = evaluate_self_energy(
        terms,
        grid,
        order=1,
        target="self_energy",
        channel="C",
        n_components=2,
        line_diagonals=(False,) * 4,
        coupling_values={"K": coupling},
        response=lambda t, s: np.eye(2),
        covariance=lambda t, s: np.eye(2),
        t_min=grid[0],
    )
    for i, t in enumerate(grid):
        for j, s in enumerate(grid):
            expected = coupling(None, (t, s)) + coupling(None, (s, t)).T
            np.testing.assert_allclose(
                output.sigma_C[i, j], 0 if equal_time else expected
            )
            if i == j:
                np.testing.assert_allclose(
                    output.local_noise[i], expected if equal_time else 0
                )


def test_propagator_validation_preserves_initial_history_and_dense_components():
    system = _system(2)
    expansion = system.expand(
        ["x_i(left)", "psi_j(right)"], [1], target="skeleton", progress=False
    )
    g = np.array([0.5, 0.75])
    with pytest.raises(ValueError, match="t_min"):
        expansion.self_energy(
            g, propagators=replace(system, t_min=0.0).propagators(1.0, progress=False)
        )

    def ident(t, s):
        return np.eye(2)

    with pytest.raises(ValueError, match="diag_C"):
        expansion.self_energy(
            g, response=ident, covariance=lambda t, s: np.ones((2, 2))
        )
    with pytest.raises(ValueError, match="shape"):
        expansion.self_energy(g, response=lambda t, s: 1.0, covariance=ident)
    with pytest.raises(ValueError, match="non-finite"):
        expansion.self_energy(
            g, response=ident, covariance=lambda t, s: complex(0.0, np.nan)
        )


@pytest.mark.parametrize("as_callback", [False, True])
def test_hartree_component_routing_is_independent_of_field_units(as_callback):
    t = np.array([0.5, 0.75, 1.0])
    response = np.tril(np.ones((len(t), len(t))))[..., None, None] * np.eye(2)
    mixed_cubic = np.zeros((2,) * 4)
    for i, j, k in [(0, 0, 1), (0, 1, 0), (1, 0, 0)]:
        mixed_cubic[0, i, j, k] = -1 / 3
    for scale in (1.0, 2.0**-60):
        system = replace(
            _system(2), vertices=[sw.LocalVertex("g", mixed_cubic / scale)]
        )
        options = dict(target="self_energy", iso_R=False, diag_R=False, progress=False)
        for diagonal, isotropic in ((False, False), (True, False), (True, True)):
            expansion = system.expand(
                ["x_i(t)", "psi_j(s)"],
                [1],
                diag_C=diagonal,
                iso_C=isotropic,
                **options,
            )
            for matrix in (
                np.array([[1.0, 0.5], [0.5, 1.0]]),
                np.diag([1.0, 0.5]),
                np.eye(2),
            ):

                def evaluate_c(a, b):
                    return (np.minimum(a, b) - t[0])[..., None, None] * scale * matrix

                covariance = evaluate_c if as_callback else evaluate_c(t[:, None], t)
                if (isotropic and not np.array_equal(matrix, np.eye(2))) or (
                    diagonal and matrix[0, 1] != 0
                ):
                    with pytest.raises(
                        ValueError, match="iso_C" if isotropic else "diag_C"
                    ):
                        expansion.self_energy(
                            t, response=response, covariance=covariance
                        )
                else:
                    result = expansion.self_energy(
                        t, response=response, covariance=covariance
                    )
                    expected = 0.5 * np.array(
                        [[2 * matrix[0, 1], matrix[0, 0]], [0, 0]]
                    )
                    np.testing.assert_allclose(result.local_rate[-1], expected)


@pytest.mark.parametrize("backend", ["ordered", "scalar_grid"])
def test_local_gauss_legendre_weights_use_elapsed_clock_at_large_origins(backend):
    elapsed = np.arange(5) * 0.25
    for origin in (-(2.0**50), 0.0, 2.0**47, 2.0**50):
        grid = elapsed + origin
        expansion = replace(_system(), t_min=origin).expand(
            ["x(t)", "psi(s)"], [2], target="self_energy", progress=False
        )
        result = expansion.self_energy(
            grid, response=np.tri(5), covariance=np.ones((5, 5)), backend=backend
        )
        np.testing.assert_array_equal(result.grid, grid)
        np.testing.assert_allclose(result.local_rate, -18 * elapsed, rtol=2e-15)


def test_ordered_propagator_callbacks_use_resolvable_absolute_times():
    elapsed = np.arange(5) * 0.25

    def expand(origin):
        return replace(_system(), t_min=origin).expand(
            ["x(t)", "psi(s)"], [2], target="self_energy", progress=False
        )

    origin = 1.25
    grid = elapsed + origin
    result = expand(origin).self_energy(
        grid, response=lambda t, s: 1.0, covariance=lambda t, s: t + s
    )
    exact = grid * (grid**2 - origin**2) + (2 / 3) * (grid**3 - origin**3)
    np.testing.assert_allclose(result.local_rate, -18 * exact, rtol=2e-15)

    origin = 2.0**50
    with pytest.raises(ValueError, match="quadrature nodes.*clock precision"):
        expand(origin).self_energy(
            elapsed + origin, response=np.tri(5), covariance=lambda t, s: 1.0
        )


def test_ordered_local_third_order_grid_agrees_with_accelerated_refinement():
    system = _system()
    g = np.array([0.5, 0.7, 1.12, 1.47])
    r = np.tril(np.exp(-np.maximum(g[:, None] - g, 0)))
    c = np.exp(-abs(g[:, None] - g))
    for channel in ("psi", "x"):
        expansion = system.expand(
            ["x(left)", channel + "(right)"],
            [3],
            target="self_energy",
            routing="multiplicity",
            progress=False,
        )
        args = dict(response=r, covariance=c, n_gauss=5)
        expected = expansion.self_energy(g, **args)
        actual = expansion.self_energy(g, backend="scalar_grid", **args)
        for name in ("local_rate", "sigma_R", "sigma_C", "local_noise"):
            np.testing.assert_allclose(
                getattr(actual, name), getattr(expected, name), rtol=2e-13, atol=1e-13
            )


def test_legacy_scalar_backend_integrates_the_nodal_product_with_trapezoids():
    system = _system()
    grid = np.array([0.5, 0.63, 1.1, 1.47])
    r = np.tril(np.exp(-np.maximum(grid[:, None] - grid, 0.0)))
    c = (1 + 0.4 * (grid[:, None] + grid)) * np.exp(-abs(grid[:, None] - grid))
    expansion = system.expand(
        ["x(left)", "psi(right)"],
        [2, 3],
        target="self_energy",
        routing="multiplicity",
        progress=False,
    )
    params = dict(response=r, covariance=c, backend="scalar_trapezoid")
    product = expansion.self_energy(grid, order=2, **params)
    expected = np.zeros_like(grid)
    for i in range(1, len(grid)):
        y = r[i, : i + 1] * c[i, : i + 1] * c.diagonal()[: i + 1]
        expected[i] = -18 * np.sum(np.diff(grid[: i + 1]) * (y[1:] + y[:-1]) / 2)
    np.testing.assert_allclose(product.local_rate, expected, rtol=3e-15)
    with pytest.raises(ValueError, match="orders 1 and 2"):
        expansion.self_energy(grid, order=3, **params)
    with pytest.raises(ValueError, match="requires scalar grid arrays"):
        expansion.self_energy(
            grid,
            order=2,
            response=lambda t, s: 1.0,
            covariance=lambda t, s: 1.0,
            backend="scalar_trapezoid",
        )


def test_callbacks_can_use_separate_scratch_times_and_reuse_output_storage():
    system = _system()
    grid = np.array([0.5, 0.63, 1.1])
    expansion = system.expand(
        ["x(left)", "psi(right)"], [2], target="skeleton", progress=False
    )

    def pure_r(t, s):
        return np.exp(-np.abs(t - s))

    def pure_c(t, s):
        return 1 + np.minimum(t, s)

    buffers = {}

    def destructive(fn):
        def wrapped(t, s):
            out = buffers.setdefault(t.shape, np.empty_like(t))
            out[:] = fn(t, s)
            t.fill(-1)
            s.fill(2)
            return out

        return wrapped

    expected = expansion.self_energy(grid, response=pure_r, covariance=pure_c)
    actual = expansion.self_energy(
        grid, response=destructive(pure_r), covariance=destructive(pure_c)
    )
    np.testing.assert_array_equal(actual.grid, [0.5, 0.63, 1.1])
    np.testing.assert_array_equal(actual.sigma_R, expected.sigma_R)


@pytest.mark.parametrize("lagged_pins", [False, True])
def test_pinned_fixed_delay_noise_has_physical_leg_times_and_finite_history(
    lagged_pins,
):
    system = _system()
    # Reversing each lag link puts the external response leg on the
    # delayed clock and the internal covariance leg on its later root.
    lags = (
        ((0, 2, 0.125), (1, 3, 0.125))
        if lagged_pins
        else ((2, 0, 0.125), (3, 1, 0.125))
    )
    noise = sw.GroupedVertex(
        "noise",
        ("psi", "psi", "phi", "phi"),
        np.ones((1,) * 4),
        (0, 1, 2, 3),
        group_lags=lags,
    )
    expansion = replace(system, vertices=[], grouped_vertices=[noise]).expand(
        ["x(t)", "x(s)"], [1], target="self_energy", progress=False
    )
    grid = np.array([0.5, 0.625, 0.75, 1.0])
    r = np.tril(np.ones((4, 4)))
    c = 1 + np.minimum.outer(grid, grid) - system.t_min
    actual = expansion.self_energy(grid, response=r, covariance=c)
    clock = grid + (0.125 if lagged_pins else -0.125)
    keep = (clock >= system.t_min) & (clock <= grid[-1])
    expected = np.where(
        np.logical_and.outer(keep, keep),
        1 + np.minimum.outer(clock, clock) - system.t_min,
        0.0,
    )
    np.testing.assert_allclose(actual.sigma_C, expected)
    np.testing.assert_array_equal(actual.local_noise, np.zeros_like(grid))


def test_shifted_delta_cannot_be_a_sampled_kernel():
    system = _system()
    lagged = sw.GroupedVertex(
        "lagged", ("psi", "phi"), np.ones((1, 1)), (0, 1), group_lags=((1, 0, 0.125),)
    )
    expansion = replace(system, vertices=[], grouped_vertices=[lagged]).expand(
        ["x(t)", "psi(s)"], [1], target="self_energy", progress=False
    )
    with pytest.raises(ValueError, match="shifted delta"):
        expansion.self_energy(
            [0.5, 1.0], response=lambda t, s: 1.0, covariance=lambda t, s: 1.0
        )


def _tcl_ou(coupling, *, initial_variance=0, initial_mean=0, t_min=1.25):
    tensor = np.zeros((2, 2, 2))
    tensor[0, 0, 1] = tensor[0, 1, 0] = -coupling / 2
    return sw.System(
        sw.FieldSpec("opacity_field", n_components=2),
        sw.DiagonalA([0.05, 1.0]),
        sw.GaussianNoise(
            sw.SeparableTranslation(
                sw.ExponentialTemporal(lam=0, sigma_t=1),
                sw.ExponentialSpatial(sigma_x=1),
            ),
            sw.ConstantImpulse(np.diag([0, 0.2])),
        ),
        vertices=[sw.LocalVertex("op", tensor)],
        initial_state=sw.InitialState(
            mean=[initial_mean, 0],
            covariance=np.diag([initial_variance, 0.1]),
        ),
        t_min=t_min,
    )


def test_tcl_opacity_response_restarts_at_the_impulse():
    from sft_wick.ext.resum import tcl

    system = _tcl_ou(1, initial_mean=1)
    a = system.t_min
    closure = tcl(system, 2, t_max=a + 50)
    delays = np.array([0, 0.5, 1, 2, 10, 25, 50])
    starts = a + np.array([0, 1, 0, 0, 1, 2, 0])
    r = closure.linear.R_time(starts + delays, starts)
    expected = np.exp(-0.05 * delays + 0.1 * (delays + np.expm1(-delays)))
    np.testing.assert_allclose(r[:, 0, 0], expected, atol=1e-9, rtol=1e-10)
    np.testing.assert_allclose(r[:, 1, 1], np.exp(-delays), rtol=1e-12, atol=0)
    np.testing.assert_array_equal(r[0], np.eye(2))
    np.testing.assert_array_equal(closure.response(a, a + 1), np.zeros((2, 2)))
    assert closure.response(a + 2, a)[0, 0] > (
        closure.response(a + 2, a + 1)[0, 0] * closure.response(a + 1, a)[0, 0]
    )
    assert closure.generator(a + 0.5, a)[0, 0] < 0 < closure.generator(a + 1, a)[0, 0]


def test_tcl_opacity_covariance_retains_the_second_order_noise_kernel():
    from sft_wick.ext.resum import tcl

    t, s = 2.0, 1.2

    def half_variance(duration):
        return 0.1 * (duration + np.expm1(-duration))

    seed = 0.4
    cross = half_variance(t) + half_variance(s) - half_variance(t - s)
    errors = []
    for coupling in (0.2, 0.1):
        system = _tcl_ou(coupling, initial_variance=seed)
        a = system.t_min
        closure = tcl(system, 2, t_max=a + t, n_gauss=8)
        actual = closure.covariance(a + t, a + s)
        np.testing.assert_array_equal(closure.covariance(a + s, a + t), actual.T)
        np.testing.assert_array_equal(closure.covariance(a, a), np.diag([seed, 0.1]))
        np.testing.assert_allclose(actual[1, 1], 0.1 * np.exp(s - t), atol=1e-13)
        np.testing.assert_array_equal([actual[0, 1], actual[1, 0]], 0)
        driven_mean_product = np.exp(-0.05 * (t + s) + coupling**2 * (
            half_variance(t) + half_variance(s)
        ))
        expected = seed * driven_mean_product * np.exp(coupling**2 * cross)
        errors.append(abs(actual[0, 0] - expected))
        assert errors[-1] < 0.01 * abs(seed * driven_mean_product - expected)
    assert 15 < errors[0] / errors[1] < 17


def test_tcl_local_rate_with_shared_bare_drift_and_no_memory():
    from sft_wick.ext.resum import tcl

    model = _tcl_ou(0)
    drift = np.array([[0, 0.3], [0, -0.1]])
    system = replace(
        model, linear=sw.DiagonalA([100.0]), vertices=[sw.LocalVertex("linear", drift)],
    )
    a = system.t_min
    closure = tcl(system, 1, t_max=a + 20)
    expected = drift - 100 * np.eye(2)
    np.testing.assert_allclose(closure.generator(a + 20, a), expected)
    np.testing.assert_allclose(closure.generator(np.nextafter(a, np.inf), a), expected)
    np.testing.assert_allclose(
        closure.response(a + 0.1, a),
        np.exp(-10) * np.array([[1, -3 * np.expm1(-0.01)], [0, np.exp(-0.01)]]),
        rtol=1e-11, atol=1e-14,
    )


def test_tcl_initial_covariance_and_reusable_noise_buffers():
    from sft_wick.ext.resum import tcl

    buffer = np.empty((1, 1))

    def colored(x, t, y, s):
        buffer[0, 0] = t * s
        return buffer

    def white(x, t, y):
        buffer[0, 0] = 1 + t
        return buffer

    system = sw.System(
        sw.FieldSpec("x"),
        sw.DiagonalA([0.0]),
        sw.GaussianNoise(sw.GeneralKappa2(colored), sw.CustomImpulse(white)),
        initial_state=sw.InitialState(covariance=[[2.0]]),
        t_min=0,
    )
    closure = tcl(system, 2, t_max=2, n_gauss=5)
    assert closure.covariance(2, 1) == pytest.approx(2 + 1 + 1.5)
    damped = tcl(replace(system, linear=sw.DiagonalA([0.5])), 2, t_max=2, n_gauss=5)
    assert damped.covariance(0.6, 0) == pytest.approx(2 * np.exp(-0.3))

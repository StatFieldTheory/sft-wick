"""Production Dyson kernels, including time and component conventions."""

from dataclasses import replace

import numpy as np
import pytest

import sft_wick as sw
from sft_wick.ext.amputation import amputate
from sft_wick.ext.self_energy import evaluate_self_energy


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

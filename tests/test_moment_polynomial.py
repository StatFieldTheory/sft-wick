from dataclasses import replace

import numpy as np
import pytest

import sft_wick as sw
from sft_wick.moment_polynomial import MomentPolynomial


def system(F, *, gamma=None):
    n = len(F)
    noise = sw.GaussianNoise(
        sw.SeparableTranslation(
            sw.ExponentialTemporal(0.3, 0.4), sw.GaussianSpatial(1.0)
        ),
        sw.ConstantImpulse((np.eye(n) + 0.2).tolist()),
    )
    return sw.System(
        sw.FieldSpec("phi", n),
        sw.DiagonalA(gamma or [1.0] * n),
        noise,
        vertices=[sw.LocalVertex("F", F)],
        t_min=0.5,
    )


def test_absolute_tensor_coordinates_include_zero_and_unselected_entries():
    f = np.arange(8, dtype=float).reshape(2, 2, 2) / 10
    s = system(f)
    p = s.propagators(t_max=1.4, c_closed_form_only=True, diag_C=False)
    obs = ("phi_a(x)", "phi_b(y)")
    kw = dict(
        positions={"x": 0.2, "y": 0.7},
        t_final=1.4,
        external_times={"x": 1.0, "y": 1.4},
        component_pair=(0, 1),
        n_gauss=7,
    )
    poly = MomentPolynomial.from_system(
        s, obs, [0, 2], p, parameters={"aa": ("F", 0, 0, 0), "bb": ("F", 1, 1, 1)}, **kw
    )
    assert poly.reference == (0.0, 0.7)

    def expected(a, b):
        v = f.copy()
        v[0, 0, 0], v[1, 1, 1] = a, b
        test = system(v).expand(obs, [0, 2], diag_C=False)
        return test.evaluate(p, method="gauss_legendre", **kw).total

    for a, b in [(0.0, 0.7), (-1.2, 0.9), (0.3, -0.4)]:
        assert poly([a, b]) == pytest.approx(expected(a, b), abs=2e-12)
    # The polynomial is quadratic. Polarizing independent direct evaluations
    # isolates the exact gradient and mixed Hessian at the origin.
    np.testing.assert_allclose(
        poly.grad([0, 0]),
        [
            (expected(1, 0) - expected(-1, 0)) / 2,
            (expected(0, 1) - expected(0, -1)) / 2,
        ],
        atol=2e-13,
    )
    cross = expected(1, 1) - expected(1, 0) - expected(0, 1) + expected(0, 0)
    assert abs(cross) > 1e-6
    assert poly.hessian()[0, 1] == pytest.approx(cross, abs=2e-13)
    assert poly({"bb": 0}) == pytest.approx(expected(0, 0))
    with pytest.raises(ValueError, match="overlapping"):
        MomentPolynomial.from_system(
            s, obs, [0], p, parameters={"a": "F", "b": ("F", 0, 0, 0)}, **kw
        )


def test_from_result_counts_repeated_vertices_separately():
    s = system(np.array([[[0.4]]]))
    s = replace(s, vertices=(*s.vertices, sw.LocalVertex("G", np.array([[[0.1]]]))))
    obs = ("phi(x)",)
    kw = dict(positions={"x": 0.2}, t_final=1.2, component_pair=(0,), n_gauss=5)
    prop = s.propagators(t_max=1.2, c_closed_form_only=True, diag_C=False)
    exp = s.expand(obs, [1, 3], diag_C=False)
    r = exp.evaluate(prop, method="gauss_legendre", **kw)
    poly = MomentPolynomial.from_result(exp, r, parameters={"f": "F", "g": "G"})
    c = poly.coefficients[3]
    assert set(c) == {(3, 0), (2, 1), (1, 2), (0, 3)}
    assert c[2, 1] / c[3, 0] == pytest.approx(3 * 0.1 / 0.4)
    assert c[1, 2] / c[3, 0] == pytest.approx(3 * (0.1 / 0.4) ** 2)
    # The amplitudes cancel the net quadratic drift at this point.
    assert poly([-1, 4]) == pytest.approx(0.0, abs=1e-14)
    assert poly.grad([0, 0], order=3).tolist() == [0.0, 0.0]


def test_two_covariance_channels_give_gaussian_fourth_moment_and_hessian():
    s = system(np.array([[[0.0]]]))
    obs = tuple(f"phi({point})" for point in "xyzw")

    def c1(x, t, y, u):
        return np.array([[1 + float(x) * float(y)]])

    def c2(x, t, y, u):
        return np.array([[min(t, u) - 0.5]])

    positions = dict(zip("xyzw", [0.2, 0.4, -0.3, 0.7]))
    times = dict(zip("xyzw", [0.8, 0.9, 1.1, 1.2]))

    def fourth(a, b):
        def cov(i, j):
            args = (positions[i], times[i], positions[j], times[j])
            return (a * c1(*args) + b * c2(*args)).item()

        return (
            cov("x", "y") * cov("z", "w")
            + cov("x", "z") * cov("y", "w")
            + cov("x", "w") * cov("y", "z")
        )

    poly = MomentPolynomial.from_system(
        s,
        obs,
        [0],
        parameters={},
        positions=positions,
        component_pair=(0, 0, 0, 0),
        t_final=1.2,
        external_times=times,
        covariance_channels={
            "one": (0.1, lambda *args: c1(*args).tolist()),
            "two": (0.4, c2),
        },
    )
    assert poly() == pytest.approx(fourth(0.1, 0.4))
    assert poly([3.0, 0.0]) == pytest.approx(fourth(3.0, 0.0))
    assert poly.hessian()[0, 1] == pytest.approx(
        fourth(1, 1) - fourth(1, 0) - fourth(0, 1)
    )
    integer_kernel = MomentPolynomial.from_system(
        s, obs, [0], parameters={}, positions=positions, t_final=1.2,
        component_pair=(0, 0, 0, 0), external_times=times,
        covariance_channels={"amp": (1., lambda *args: np.array([[200]], dtype=np.uint8))},
    )
    assert integer_kernel() == pytest.approx(3 * 200**2)


def test_polynomial_refuses_diagonal_reduction_of_independent_matrix_kernels():
    s = system(np.zeros((2, 2, 2)))

    def dense(x, t, y, u):
        return np.array([[1.0, 0.4], [0.4, 1.0]])

    kw = dict(
        positions={"x": 0.0, "y": 0.0},
        component_pair=(0, 1),
        t_final=1.0,
        parameters={},
        covariance_channels={"cross": (1.0, dense)},
    )
    obs = ("phi_a(x)", "phi_b(y)")
    with pytest.raises(ValueError, match="diag_C=False"):
        MomentPolynomial.from_system(s, obs, [0], diag_C=True, **kw)
    assert MomentPolynomial.from_system(s, obs, [0], **kw)() == pytest.approx(0.4)
    # A caller-supplied fixed C may also contain cross terms invisible in
    # the System's own declared covariance, both in the table and the diagram.
    declared = replace(s, noise=replace(s.noise, sigma2=sw.ConstantImpulse(np.eye(2))))
    kw.pop("covariance_channels")
    for cached_diag, expansion_diag in ((True, False), (False, True)):
        props = declared.propagators(
            t_max=1.0, c_closed_form=dense, c_closed_form_only=True, diag_C=cached_diag
        )
        with pytest.raises(ValueError, match="diag_C=False"):
            MomentPolynomial.from_system(
                declared, obs, [0], props, diag_C=expansion_diag, **kw
            )


@pytest.mark.parametrize(
    "vectorized, bad_value",
    [
        (False, 0.4),
        (False, [0.2, 0.7]),
        (True, np.eye(2)),
        (False, np.ones((2, 2)) * np.inf),
    ],
)
def test_covariance_channels_validate_each_kernel(vectorized, bad_value):
    s = system(np.zeros((2, 2, 2)))

    def valid(x, t, y, u):
        return np.broadcast_to(np.eye(2), np.shape(t) + (2, 2))

    with pytest.raises(ValueError, match="unit C for 'bad'"):
        MomentPolynomial.from_system(
            s,
            ("phi_a(x)", "phi_b(y)"),
            [0],
            parameters={},
            t_final=1.0,
            positions={"x": 0.0, "y": 0.4},
            component_pair=(0, 1),
            covariance_channels={
                "valid": (0.5, valid),
                "bad": (0.0, lambda *args: bad_value),
            },
            covariance_vectorized=vectorized,
        )


def test_tensor_basis_labels_cannot_collide_with_user_vertex_multisets():
    base = system(np.ones((1, 1, 1)))
    s = replace(
        base,
        vertices=(
            *base.vertices,
            sw.LocalVertex("P", np.ones((1, 1, 1))),
            sw.LocalVertex("olyCoord0Z", np.ones((1, 1, 1))),
        ),
    )
    props = s.propagators(t_max=1.2, c_closed_form_only=True, diag_C=False)
    obs = ("phi(x)",)
    kw = dict(positions={"x": 0.0}, component_pair=(0,), t_final=1.2, n_gauss=4)
    poly = MomentPolynomial.from_system(
        s, obs, [1], props, parameters={"component": ("F", 0, 0, 0)}, **kw
    )
    direct = s.expand(obs, [1], diag_C=False).evaluate(
        props, method="gauss_legendre", **kw
    )
    assert poly() == pytest.approx(direct.total)


def test_full_ordered_tensor_polynomial_matches_quadratic_polarization():
    # A non-isotropic response keeps the propagator component pins observable.
    s = system(np.zeros((2, 2, 2)), gamma=[0.8, 1.3])
    prop = s.propagators(t_max=1.2, c_closed_form_only=True, diag_C=False)
    obs = ("phi_a(x)", "phi_b(y)")
    indices = list(np.ndindex(2, 2, 2))
    coordinates = {f"entry{i}": ("F", *idx) for i, idx in enumerate(indices)}
    kw = dict(positions={"x": 0.1, "y": 0.9}, component_pair=(1, 0),
              t_final=1.2, external_times={"x": 1.1}, n_gauss=3)
    poly = MomentPolynomial.from_system(s, obs, [2], prop, parameters=coordinates, **kw)
    expansion = s.expand(obs, 2, diag_C=False)

    def value(vector):
        vertex = replace(s.vertices[0], coupling=vector.reshape(2, 2, 2))
        physical = replace(s, vertices=(vertex,))
        return replace(expansion, system=physical).evaluate(
            prop, method="gauss_legendre", **kw
        ).by_order[2]

    units = np.eye(len(indices), dtype=int)
    diagonals = [value(e) for e in units]
    coefficients = poly.coefficients[2]
    for i, ei in enumerate(units):
        for j in range(i + 1):
            ej = units[j]
            expected = diagonals[i] if i == j else value(ei + ej) - diagonals[i] - diagonals[j]
            assert coefficients.get(tuple(ei + ej), 0.0) == pytest.approx(
                expected, abs=2e-13, rel=0
            )


def test_absolute_tensor_coordinates_and_covariance_channels_together():
    s = system(np.arange(8, dtype=float).reshape(2, 2, 2) / 10)
    obs = ("phi_a(x)", "phi_b(y)")
    kw = dict(positions={"x": 0.1, "y": 0.6}, component_pair=(0, 1),
              t_final=1.2, n_gauss=3)
    matrices = np.array([[[1.0, 0.4], [0.4, 0.6]], [[0.7, -0.3], [-0.3, 0.5]]])

    def kernel(matrix):
        return lambda x, t, y, u: matrix * (min(t, u) - s.t_min)

    channels = {"a": (0.6, kernel(matrices[0])), "b": (0.3, kernel(matrices[1]))}
    poly = MomentPolynomial.from_system(
        s, obs, [0, 2], parameters={"f": ("F", 0, 1, 0), "g": ("F", 1, 1, 1)},
        covariance_channels=channels, **kw
    )
    for f, g, a, b in [(-1.5, 1.2, 0.4, 0.8), (0.2, 0.0, 0.9, -0.3)]:
        tensor = s.vertices[0].coupling.copy()
        tensor[0, 1, 0], tensor[1, 1, 1] = f, g
        model = replace(s, vertices=(replace(s.vertices[0], coupling=tensor),))
        props = model.propagators(t_max=kw["t_final"], c_closed_form_only=True,
                                  c_closed_form=kernel(a * matrices[0] + b * matrices[1]),
                                  diag_C=False)
        direct = model.expand(obs, [0, 2], diag_C=False).evaluate(
            props, method="gauss_legendre", **kw
        )
        for order in [0, 2]:
            assert poly([f, g, a, b], order=order) == pytest.approx(
                direct.by_order[order], abs=1e-12, rel=0
            )


def test_static_tensor_zero_dimensional_uses_scalar_cache():
    s = system(np.zeros((2, 2, 2)))
    props = s.propagators(t_max=1.2, c_closed_form_only=True, diag_C=False)

    class ScalarOnly:
        def __getattr__(self, name):
            if name.endswith("_batch"):
                raise AttributeError(name)
            return getattr(props.cache, name)

    scalar = replace(props, cache=ScalarOnly())
    obs = ("phi_a(x)", "phi_b(y)")
    kw = dict(positions={"x": 0.1, "y": 0.8}, component_pair=(0, 1),
              t_final=1.2, n_gauss=3)
    poly = MomentPolynomial.from_system(
        s, obs, [0], scalar, parameters={"f": ("F", 0, 0, 0)}, **kw
    )
    expected = s.expand(obs, [0], diag_C=False).evaluate(
        scalar, method="gauss_legendre", **kw
    ).total
    assert expected > 0
    assert poly([4.2]) == expected


def test_static_tensor_polynomial_refuses_nonfinite_final_coefficient():
    f = np.zeros((2, 2, 2))
    f[1, 1, 1] = 9e306
    s = system(f, gamma=[.9, 1.1])
    s = replace(s, noise=replace(s.noise, sigma2=sw.ConstantImpulse([[50, 4], [4, 40]])))
    props = s.propagators(t_max=1.5, c_closed_form_only=True, diag_C=False)
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="finite"):
        MomentPolynomial.from_system(
            s, ("phi_a(x)", "phi_b(y)", "phi_c(z)"), [1], props,
            parameters={"p": ("F", 0, 0, 0)}, positions={"x": 0., "y": .2, "z": .4},
            t_final=1.5, component_pair=(1, 1, 1), n_gauss=3,
        )


def test_component_integrals_respect_fixed_delay_and_history_origin():
    from sft_wick._tensor_polynomial import _ComponentMeasure
    from sft_wick.expressions import Propagator, Rational
    from sft_wick.perturbation import DiagramTerm

    s = system(np.zeros((2, 2, 2)))
    cache = s.propagators(t_max=1.2, c_closed_form_only=True, diag_C=False).cache
    term = DiagramTerm(
        (Propagator("R", None, None, "x", "u"), Propagator("C", "a", "b", "d", "d")),
        Rational(1), Rational(1), ("d", "u"), (), 0,
        time_lags=(("d", "u", 0.31),),
    )
    pins = {"a": 0, "b": 1}
    unit = term.build_integrand({}, pins)
    for t in [0.7, 1.2]:
        measure = np.zeros(1)
        lanes = _ComponentMeasure(term, term.analyze_spatial(), np.array(1.), pins,
                                  assignments=(pins,), measure=measure)
        kw = dict(t_min=s.t_min, positions={"x": 0.1}, n_gauss=4)
        lanes.integrate_moment_gauss_legendre(t, cache, **kw)
        expected, _ = unit.integrate_moment_gauss_legendre(t, cache, **kw)
        assert (expected > 0) == (t > s.t_min + 0.31)
        assert measure[0] == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize("custom_damping", [False, True])
def test_matrix_response_mixing_after_initial_diagonal_interval(custom_damping):
    def h(t):
        return max(t - 5, 0) ** 3

    def response(t, s):
        return np.array([[1., h(t) - h(s)], [0., 1.]])

    class MixedDamping(sw.DiagonalA):
        @property
        def is_iso_R(self):
            return False

        def build_R_callable(self):
            return response

    linear = MixedDamping([0., 0.]) if custom_damping else sw.ExplicitR(response, iso_R=False)
    s = replace(system(np.zeros((2, 2, 2))), linear=linear,
                vertices=(sw.LocalVertex("B", np.diag([0., 1.])),))
    props = s.propagators(t_max=6., c_closed_form=lambda *args: np.zeros((2, 2)),
                          c_closed_form_only=True, diag_C=False)
    obs = ("phi_a(x)", f"{s.field.response_name}_b(y)")
    measurement = dict(positions={"x": 0., "y": 0.}, t_final=6.,
                       external_times={"x": 6., "y": 5.}, component_pair=(0, 1), n_gauss=6)
    directions = {"b": ("B", 1, 1)}
    poly = MomentPolynomial.from_system(s, obs, [0, 1], props, parameters=directions, **measurement)
    # R01(6,5) = 1. The insertion is the integral of 1-(u-5)^3 on [5,6].
    assert poly(order=0) == pytest.approx(1.)
    assert poly(order=1) == pytest.approx(0.75)
    assert poly.grad() == pytest.approx([0.75])
    derivative = s.sensitivity(obs, directions, orders=1, propagators=props, **measurement)
    assert derivative.gradient["b"] == pytest.approx(.75)
    with pytest.raises(ValueError, match="gamma coordinates"):
        s.sensitivity(obs, {"g": ("gamma", 0)}, orders=0, propagators=props, **measurement)


def test_large_reference_amplitude_of_a_small_covariance_kernel():
    scale = 2.**512
    s = system(np.zeros((1, 1, 1)))
    poly = MomentPolynomial.from_system(
        s, ("phi(x)",) * 4, 0, parameters={}, positions={"x": 0.}, t_final=1.,
        covariance_channels={"q": (scale, lambda *args: np.array([[1/scale]]))},
    )
    assert poly() == 3.
    assert poly.grad()[0] == 6/scale
    assert poly.hessian()[0,0] == (6/scale)/scale


@pytest.mark.parametrize("power", [-600, 600])
def test_disjoint_site_covariance_factors_can_have_opposite_units(power):
    # X and Y have independent variance a, Z has variance b. Isserlis
    # leaves exactly a²b for either ordering of these six external fields.
    system_ = system(np.zeros((1, 1, 1)))
    scale = 2.**power
    def unit_a(x, t, y, s):
        return np.array([[scale * (x == y and x != 2.)]])
    def unit_b(x, t, y, s):
        return np.array([[(1/scale) * (x == y and x == 2.)]])
    for labels in ("xxyyzz", "zzyyxx"):
        p = MomentPolynomial.from_system(
            system_, tuple(f"phi({c})" for c in labels), 0, parameters={},
            positions={"x": 0., "y": 1., "z": 2.}, t_final=1.,
            covariance_channels={"a": (1/scale, unit_a), "b": (scale, unit_b)},
        )
        assert p.coefficients[0] == {(2,1): scale}
        assert p() == 1.


def test_covariance_polynomial_refuses_unrepresentable_nonzero_coefficient():
    with pytest.raises(ValueError, match="below floating-point range"):
        MomentPolynomial.from_system(
            system(np.zeros((1,1,1))), ("phi(x)",)*4, 0, parameters={},
            positions={"x": 0.}, t_final=1.,
            covariance_channels={"q": (2.**540, lambda *args: np.array([[2.**-540]]))},
        )


@pytest.mark.parametrize("unit", [1., 2.**60, 2.**-60])
def test_distinct_covariance_lines_are_invariant_to_channel_units(unit):
    s = system(np.zeros((1, 1, 1)))
    def shared(x, t, y, u):
        return np.array([[min(t, u) - s.t_min]])
    def independent(x, t, y, u):
        return unit * np.array_equal(x, y) * shared(x, t, y, u)

    p = MomentPolynomial.from_system(
        s, ("phi(x)", "phi(x)", "phi(y)", "phi(y)"), 0, parameters={},
        positions={"x": 0., "y": 1.}, t_final=s.t_min + 1,
        covariance_channels={"independent": (1/unit, independent), "shared": (1., shared)},
    )
    # Isserlis: E[X²Y²]=(a+b)²+2b² in physical covariance units.
    scale = np.array([1/unit, 1.])
    assert p() == pytest.approx(6.)
    assert p.coefficients[0][1, 1] / unit == pytest.approx(2.)
    np.testing.assert_allclose(p.grad() * scale, [4., 8.])
    np.testing.assert_allclose(p.hessian() * np.outer(scale, scale), [[2., 2.], [2., 6.]])


@pytest.mark.parametrize("group, vertex", [
    ("km_vertices", sw.KramersMoyalVertex("K", 2, [[.3]])),
    ("grouped_vertices", sw.GroupedVertex("G", ("psi", "psi"), np.array([[.3]]), (0, 0))),
])
def test_whole_vertex_multiplier_on_evaluated_interaction(group, vertex):
    s = replace(system(np.zeros((1, 1, 1))), vertices=(), **{group: (vertex,)})
    props = s.propagators(t_max=1.5, c_closed_form_only=True, diag_C=False)
    obs = ("phi(x)", "phi(y)")
    opts = dict(positions={"x": 0., "y": 0.}, t_final=1.5, n_gauss=5)
    exp = s.expand(obs, [1], diag_C=False)
    result = exp.evaluate(props, method="gauss_legendre", **opts)
    assert result.total > 0
    params = {"strength": vertex.name}
    for p in (MomentPolynomial.from_result(exp, result, parameters=params),
              MomentPolynomial.from_system(s, obs, [1], props, parameters=params, **opts)):
        assert p([-2.]) == pytest.approx(-2 * result.total)
        assert p.grad() == pytest.approx([result.total])


@pytest.mark.parametrize("exponent", [-600, 600])
@pytest.mark.parametrize("reference", [0., 1.])
def test_covariance_units_and_vertex_combined_before_rounding(exponent, reference):
    # dX = b B X dt + sqrt(a q) dW. The first-order fourth moment
    # at t=1 is 6 b B (a q)^2. The intermediate q² is outside binary64.
    q = 2.**exponent
    B = 1/q
    s = replace(system(np.zeros((1, 1, 1))), linear=sw.DiagonalA([0]), t_min=0.,
                vertices=(sw.LocalVertex("B", np.array([[B]])),))
    poly = MomentPolynomial.from_system(
        s, tuple(f"phi({c})" for c in "xyzu"), 1, parameters={"b": "B"},
        positions=dict.fromkeys("xyzu", 0.), t_final=1.,
        n_gauss=4, covariance_channels={"a": (reference, lambda x,t,y,u: np.array([[q*min(t,u)]]))},
    )
    assert poly.coefficients[1][1, 2] / q == pytest.approx(6.)
    assert poly([1., 1.]) / q == pytest.approx(6.)


@pytest.mark.parametrize("exponent", [-600, 600])
def test_tensor_geometry_combines_covariance_and_vertex_units(exponent):
    q = 2.**exponent
    s = replace(system(np.zeros((2, 2, 2))), linear=sw.DiagonalA([0., 0.]), t_min=0.,
                vertices=(sw.LocalVertex("B", np.diag([1/q, 0.])),
                          sw.LocalVertex("G", np.zeros((2, 2)))))
    p = MomentPolynomial.from_system(
        s, tuple(f"phi_{c}({k})" for c,k in zip("abcd", "xyzu")), [1],
        parameters={"b": "B", "g": ("G", 1, 1)}, positions=dict.fromkeys("xyzu", 0.),
        component_pair=(0, 0, 0, 0), t_final=1., n_gauss=4,
        covariance_channels={"a": (0., lambda x,t,y,u: np.diag([q*min(t,u), 0.]))},
    )
    assert set(p.coefficients[1]) == {(1, 0, 2)}
    assert p.coefficients[1][1, 0, 2] / q == pytest.approx(6.)


@pytest.mark.parametrize("exponent", [-600, 600])
def test_single_covariance_channel_spans_extreme_site_variances(exponent):
    # One covariance unit has three nonzero site variances. A global maximum
    # rescaling would erase the third site's contribution in one orientation.
    q = 2.**exponent
    def kernel(x, t, y, u):
        return np.array([[0. if x != y else (1/q if x == 2 else q)]])
    p = MomentPolynomial.from_system(
        system(np.zeros((1,1,1))), tuple(f"phi({c})" for c in "xxyyzz"), 0,
        parameters={}, positions=dict(zip("xyz", range(3))), t_final=1.,
        covariance_channels={"a": (0., kernel)},
    )
    assert p.coefficients[0] == {(3,): q}


@pytest.mark.parametrize("exponent", [-600, 600])
def test_repeated_extreme_vertex_units_reach_final_monomial(exponent):
    q, B = 2.**exponent, -(2.**-exponent)
    s = replace(system(np.zeros((1, 1, 1))), linear=sw.DiagonalA([0]), t_min=0.,
                vertices=(sw.LocalVertex("B", np.array([[B]])),))
    p = MomentPolynomial.from_system(
        s, tuple(f"phi({c})" for c in "xyzu"), 2, parameters={"b": "B"},
        positions=dict.fromkeys("xyzu", 0.), t_final=1., n_gauss=4,
        covariance_channels={"a": (0., lambda x,t,y,u: np.array([[q * min(t,u)]]))},
    )
    # Squaring the variance of dX=b B X dt + sqrt(a q)dW yields
    # the fourth-moment coefficient 7 B²q² at unit time.
    assert p.coefficients[2][2, 2] == pytest.approx(7.)
    assert p([-2., .5]) == pytest.approx(7.)


@pytest.mark.parametrize("sign", [-1, 1])
def test_extreme_tensor_units_separate_absolute_and_fixed_repeated_entries(sign):
    q, B = 2.**(400*sign), -2.**(-600*sign)
    s = replace(system(np.zeros((2, 2, 2))), linear=sw.DiagonalA([0., 0.]), t_min=0.,
                vertices=(sw.LocalVertex("B", np.diag([B, B])),))
    p = MomentPolynomial.from_system(
        s, tuple(f"phi_{c}({k})" for c,k in zip("abcd", "xyzu")), 2,
        parameters={"u": ("B", 0, 0)}, component_pair=(0, 0, 1, 1),
        positions=dict.fromkeys("xyzu", 0.), t_final=1., n_gauss=4,
        covariance_channels={"a": (0., lambda x,t,y,u: np.eye(2)*q*min(t,u))},
    )
    # Independent components give a² q² [2B²/3 + u B + 2u²/3] at order two.
    coeff = p.coefficients[2]
    assert coeff[0,2] / ((q * B)**2) == pytest.approx(2/3)
    assert coeff[1,2] / ((q * B)*q) == pytest.approx(1.)
    assert coeff[2,2] / (q*q) == pytest.approx(2/3)
    assert p([0., 1.]) == pytest.approx(coeff[0,2], abs=0)
    assert p([-B, 1.]) / ((q*B)**2) == pytest.approx(1/3)


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("callable_vertex", [False, True])
@pytest.mark.parametrize("spectator, observed", [(2.**600, 1.), (2.**600, 2.**-600),
                                                 (2.**-600, 2.**600)])
def test_inactive_tensor_entry_preserves_observed_component(spectator, observed, callable_vertex, fixed):
    tensor = np.diag([spectator, observed])
    vertex = (lambda positions, times: tensor) if callable_vertex else tensor
    s = replace(system(np.zeros((2,2,2))), linear=sw.DiagonalA([0.,0.]), t_min=0.,
                vertices=(sw.LocalVertex("B", vertex, rank=2),))
    def covariance(*args):
        return np.diag([0., 1/observed])
    opts = ({"propagators": s.propagators(t_max=1., c_closed_form=covariance,
               c_closed_form_only=True, diag_C=False)} if fixed else
            {"covariance_channels": {"q": (1., covariance)}})
    p = MomentPolynomial.from_system(
        s, ("phi_a(x)", "phi_b(y)"), (1,2), parameters={"b":"B"}, component_pair=(1,1),
        positions={"x":0., "y":0.}, t_final=1., n_gauss=4, **opts,
    )
    # Each order is a Taylor coefficient of q exp(2 b B11), q=1/B11.
    assert p(order=1) == pytest.approx(2.)
    assert p(order=2)/observed == pytest.approx(2.)


@pytest.mark.parametrize("exponent", [-600, 600])
@pytest.mark.parametrize("fixed", [False, True])
def test_callable_at_its_own_vertices_keeps_compensating_powers(exponent, fixed):
    q = 2.**exponent
    def vertex(x, t):
        return np.array([[1/q]])
    def covariance(x,t,y,u):
        return np.array([[q * min(t,u)]])
    s = replace(system(np.zeros((1,1,1))), linear=sw.DiagonalA([0.]), t_min=0.,
                vertices=(sw.LocalVertex("B", vertex, rank=2),))
    opts = ({"propagators": s.propagators(t_max=1., c_closed_form=covariance,
               c_closed_form_only=True, diag_C=False)} if fixed else
            {"covariance_channels": {"q": (1., covariance)}})
    p = MomentPolynomial.from_system(s, tuple(f"phi({c})" for c in "xyzu"), 2,
        parameters={"b":"B"}, positions=dict.fromkeys("xyzu", 0.), t_final=1., n_gauss=4, **opts)
    assert p(order=2) == pytest.approx(7.)


def test_extreme_callable_copies_use_their_own_vertex_times():
    B = 2.**600
    def ramp(positions, times):
        return np.array([[B * (1 + times[0])]])
    s = replace(system(np.zeros((1,1,1))), linear=sw.DiagonalA([0.]), t_min=0.,
                vertices=(sw.LocalVertex("B", ramp, rank=2),))
    p = MomentPolynomial.from_system(s, ("phi(x)", "phi(y)"), [1, 2],
        parameters={"b":"B"}, positions={"x":0., "y":0.}, t_final=1., n_gauss=4,
        covariance_channels={"a":(1., lambda *args: np.array([[1/B]]))})
    # Each copy has its own integral of 1+t. The variance is exp(3 b B) / B.
    assert p(order=1) == pytest.approx(3.)
    assert p(order=2) / B == pytest.approx(4.5)


@pytest.mark.parametrize("power", [-600, 600])
@pytest.mark.parametrize("labels", ["xxyyzz", "zzyyxx"])
def test_fixed_covariance_uses_all_lines_before_rounding(power, labels):
    q = 2.**power
    s = replace(system(np.zeros((1,1,1))), vertices=(), linear=sw.DiagonalA([0.]))
    def independent(x, t, y, u):
        return np.array([[0. if x != y else (1/q if x == 2. else q)]])
    props = s.propagators(t_max=1., c_closed_form=independent, c_closed_form_only=True,
                          diag_C=False)
    obs = tuple(f"phi({k})" for k in labels)
    p = MomentPolynomial.from_system(s, obs, 0, props, parameters={},
                                     positions=dict(zip("xyz", range(3))), t_final=1.)
    # E[X²Y²Z²]=q²/q. This is the only nonzero Wick pairing.
    assert p.coefficients[0] == {(): q}
    assert p() == q


@pytest.mark.parametrize("power", [-600, 600])
def test_fixed_covariance_and_an_absolute_vertex_entry_share_range(power):
    # Three independent initial values in component 0 evolve via dX=bXdt.
    # Their six-point moment is q exp(6 b t), since the initial variances
    # are q, q, 1/q. The second component and its fixed drift are spectators.
    q = 2.**power
    s = replace(system(np.zeros((2,2,2))), linear=sw.DiagonalA([0.,0.]), t_min=0.,
                vertices=(sw.LocalVertex("B", np.diag([0., .2])),))
    def covariance(x, t, y, u):
        return np.diag([0. if x != y else (1/q if x == 2. else q), 0.])
    props = s.propagators(t_max=1., c_closed_form=covariance, c_closed_form_only=True,
                          diag_C=False)
    points = "uvwxyz"
    obs = tuple(f"phi_{i}({point})" for i, point in zip("abcdef", points))
    p = MomentPolynomial.from_system(
        s, obs, (0,1), props, parameters={"b":("B", 0, 0)}, component_pair=(0,)*6,
        positions=dict(zip(points, (0.,0.,1.,1.,2.,2.))), t_final=1., n_gauss=3,
    )
    assert p(order=0) == q
    assert p.grad(order=1)[0]/q == pytest.approx(6.)
    assert p([-.5],order=1)/q == pytest.approx(-3.)


@pytest.mark.parametrize("sign", [-1, 1])
def test_fixed_brownian_fourth_moment_rounds_after_moderate_drift(sign):
    B, q = 2.**(-180*sign), 2.**(560*sign)
    s = replace(system(np.zeros((1,1,1))), linear=sw.DiagonalA([0.]), t_min=0.,
                vertices=(sw.LocalVertex("B", np.array([[B]])),))
    props = s.propagators(t_max=1., c_closed_form=lambda x,t,y,u: np.array([[q*min(t,u)]]),
                          c_closed_form_only=True, diag_C=False)
    p = MomentPolynomial.from_system(s, tuple(f"phi({k})" for k in "xyzu"), [1], props,
        parameters={"b":"B"}, positions=dict.fromkeys("xyzu", 0.), t_final=1., n_gauss=4)
    assert p([1.]) / (2.**(940*sign)) == pytest.approx(6.)


def test_equivalent_forcings_and_coordinate_orders_preserve_the_net_drift():
    # E[X_1] = (A+B+C) sum_k g^k/(k+1)!, for dX=(A+B+C+gX)dt+dW.
    forces = [sw.LocalVertex(n, [v]) for n, v in zip("ABC", (2.**54, 1., -2.**54))]
    s = replace(system(np.zeros((1, 1, 1))), t_min=0., linear=sw.DiagonalA([0.]),
                vertices=(*forces, sw.LocalVertex("G", [[.25]])))
    props = s.propagators(t_max=1., c_closed_form_only=True, diag_C=False)
    options = dict(positions={"x": 0.}, t_final=1., n_gauss=2)
    for order in ("ABC", "BAC", ""):
        parameters = {name: name for name in order}
        parameters["g"] = ("G", 0, 0)
        p = MomentPolynomial.from_system(s, ("phi(x)",), (1, 2, 3), props,
                                         parameters=parameters, **options)
        assert p(order=1) == 1.
        assert p.grad(order=2)[-1] == .5
        assert p.hessian(order=3)[-1, -1] == pytest.approx(1/3, abs=1e-15)

    exp = s.expand(("phi(x)",), 1)
    rows = exp.evaluate(props, method="gauss_legendre", **options)
    fixed = MomentPolynomial.from_result(exp, rows, parameters={})
    assert fixed() == 1.


def test_coordinate_products_retain_the_residual_of_a_dot_product():
    # (u*v - 1) * z^2. The product u*v alone rounds to 1 in binary64.
    eps = 2.**-27
    p = MomentPolynomial(("u", "v", "z"), (1 + eps, 1 - eps, 1.), (0,),
                         ((0, (1, 1, 2), 1.), (0, (0, 0, 2), -1.)), ())
    assert p() == -eps**2
    assert p.grad()[2] == -2*eps**2
    assert p.hessian()[2, 2] == -2*eps**2


def test_channel_covariance_accepts_all_representations_of_zero_initial_law():
    s = replace(system(np.zeros((1, 1, 1))), t_min=0.)
    kw = dict(parameters={}, covariance_channels={"q": (1., lambda x,t,y,u: [[min(t,u)]])},
              positions={"x": 0., "y": 0.}, t_final=1.)
    states = (None, sw.InitialState(), sw.InitialState(mean=[0.]),
              sw.InitialState(mean=[0.], covariance=[[0.]], cumulants=([[[0.]]],)))
    for state in states:
        p = MomentPolynomial.from_system(replace(s, initial_state=state),
                                         ("phi(x)", "phi(y)"), 0, **kw)
        assert p() == p.grad()[0] == 1.
    for state in (sw.InitialState(mean=[1.]), sw.InitialState(covariance=[[1.]]),
                  sw.InitialState(cumulants=([[[1.]]],))):
        with pytest.raises(ValueError, match="zero initial state"):
            MomentPolynomial.from_system(replace(s, initial_state=state),
                                         ("phi(x)", "phi(y)"), 0, **kw)


def test_mixed_covariance_coefficient_preserves_signed_line_assignments():
    # Independent fields have variances q+c_i*r. Their six-point moment is
    # the product of these three linear forms, so the q^2*r coefficient is 1.
    s = replace(system(np.zeros((1, 1, 1))), t_min=0.)
    def unit(x, t, y, u):
        return np.array([[min(t, u) if x == y else 0.]])
    def signed(x, t, y, u):
        return (2.**54, 1., -2.**54)[int(x)] * unit(x, t, y, u)
    p = MomentPolynomial.from_system(
        s, tuple(f"phi({name})" for name in "abcdef"), 0, parameters={},
        covariance_channels={"q": (1., unit), "r": (0., signed)}, t_final=1.,
        positions=dict(zip("abcdef", (0., 0., 1., 1., 2., 2.))))
    assert p.coefficients[0][2, 1] == 1.


def test_contracted_drift_trace_agrees_with_any_coordinate_selection():
    # First-order mean of field zero is tr(F_0) * integral_0^1 t dt.
    tensor = np.zeros((3, 3, 3))
    tensor[0, (0, 1, 2), (0, 1, 2)] = (2.**54, 1., -2.**54)
    s = replace(system(tensor, gamma=[0.]*3), t_min=0.)
    props = s.propagators(t_max=1., c_closed_form=lambda x,t,y,u: np.eye(3)*min(t,u),
                          c_closed_form_only=True, diag_C=False)
    for params in ({}, {"a": "F"}, {"unselected": ("F", 1, 1, 1)}):
        p = MomentPolynomial.from_system(s, ("phi_a(x)",), 1, props, parameters=params,
                                         positions={"x": 0.}, component_pair=(0,),
                                         t_final=1., n_gauss=2)
        assert p() == .5

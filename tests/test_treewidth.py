"""Conditional integration of coincident Wick factors."""
from dataclasses import replace

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from sft_wick import (
    ConstantImpulse, DiagonalA, ExponentialSpatial, ExponentialTemporal,
    FieldSpec, GaussianNoise, LocalVertex, SeparableTranslation, System,
)
from sft_wick.evaluate import PropagatorCache, integrate_moment
from sft_wick.ext.treewidth import (
    _Mesh, _barycentric_weights, _eliminate, _message, integrate_treewidth, plan_treewidth,
)


def test_joint_conditional_quadrature_on_a_causal_triangle():
    """The triangle needs joint cuts: ∫ 1[x<y<z] min(x,z) = 1/24."""
    nodes, weights = leggauss(4)
    unit = (nodes + 1) / 2
    mesh = _Mesh(np.array([0., 1.]), unit, weights / 2, _barycentric_weights(unit), 1 << 20, 1)
    factors = [
        _message(mesh, ("x", "y"), lambda t, _: ((t["x"] < t["y"]).astype(float), ())),
        _message(mesh, ("y", "z"), lambda t, _: ((t["y"] < t["z"]).astype(float), ())),
        _message(mesh, ("x", "z"), lambda t, _: (np.minimum(t["x"], t["z"]), ())),
    ]
    x_eliminated = _eliminate("x", [factors[0], factors[2]], mesh)
    y_eliminated = _eliminate("y", [x_eliminated, factors[1]], mesh)
    got = _eliminate("z", [y_eliminated], mesh).values[()].item()
    assert got == pytest.approx(1 / 24, abs=1e-14)

    # At G=32 a shared unsplit point grid loses all coincident cells.
    nodes, weights = leggauss(32)
    t = (nodes + 1) / 2
    w = weights / 2
    plain = np.einsum("i,j,k,ij,jk,ik", w, w, w, t[:, None] < t, t[:, None] < t,
                      np.minimum(t[:, None], t))
    assert abs(plain - 1 / 24) > 1e-4


def test_treewidth_keeps_resolvable_close_observation_times_separate():
    # The free field is Brownian motion. Iterating its Itô moment hierarchy
    # for quadratic drift gives the two-time second-order polynomial.
    coupling, white, origin = .35, .2, .31
    model = System(
        FieldSpec("phi", 1), DiagonalA(0.),
        GaussianNoise(SeparableTranslation(ExponentialTemporal(0., .3), ExponentialSpatial(1.)),
                      ConstantImpulse(white)),
        vertices=[LocalVertex("F", np.array([[[coupling]]]))], t_min=origin,
    )
    late = 1.41
    terms = [
        term.build_integrand(model.build_coupling_values())
        for term in model.expand(["phi(x)", "phi(y)"], orders=[2]).diagrams(2)
    ]
    cache = model.propagators(t_max=late, progress=False).cache
    positions = {"x": 0., "y": 0.}
    for early in (late, late - 1e-9):
        elapsed, lag = early - origin, late - early
        expected = coupling**2 * white**2 * elapsed * (
            1.75 * elapsed**3 + 3.5 * elapsed**2 * lag
            + 3.25 * elapsed * lag**2 + lag**3
        )
        for times in ({"x": early, "y": late}, {"x": late, "y": early}):
            got = sum(integrate_treewidth(term, late, cache, positions=positions,
                                          external_times=times) for term in terms)
            assert got == pytest.approx(expected, abs=1e-15, rel=0.)

    # A few hundred representable points still leave too few bits in the
    # inverse panel map. Refuse both these cuts and adjacent float clocks.
    for early in (late - 100 * np.spacing(late), np.nextafter(late, origin)):
        with pytest.raises(ValueError, match="time mesh is not resolved"):
            integrate_treewidth(terms[0], late, cache, positions=positions,
                                external_times={"x": early, "y": late})


def test_treewidth_matches_kink_split_gl_on_a_mixed_component_loop(monkeypatch):
    f = np.array([[[.35, -.45], [-.45, .2]], [[.16, .37], [.37, -.54]]])
    system = System(
        FieldSpec("phi", 2), DiagonalA([.8, 1.3]),
        GaussianNoise(SeparableTranslation(ExponentialTemporal(.4, .3), ExponentialSpatial(1.)),
                      ConstantImpulse(.35)), vertices=[LocalVertex("F", f)], t_min=.5,
    )
    # Select an actual loop rather than depending on a sorted position in the stream.
    terms = system.iter_diagrams(("phi_a(x)", "phi_b(y)"), order=4, progress=False)
    for term in terms:
        integrand = term.build_integrand(system.build_coupling_values(), {"a": 0, "b": 1})
        if plan_treewidth(integrand).treewidth == 2:
            break
    else:
        pytest.fail("missing cyclic four-vertex diagram")
    terms.close()
    cache = system.propagators(t_max=1.35, progress=False).cache
    times = {"x": 1.1, "y": 1.35}
    options = dict(positions={"x": 0., "y": .4}, external_times=times)
    expected, _ = integrate_moment(integrand, 1.35, cache, n_gauss=14, method="gauss_legendre", **options)
    got = integrate_treewidth(integrand, 1.35, cache, q=10, return_stats=True, **options)
    assert abs(expected) > 1e-10
    assert got.value == pytest.approx(expected, abs=1e-11)
    assert got.width == 2
    assert 1 <= got.factor_evaluations < 10000

    bare = PropagatorCache(system.build_propagator_model(), table_rtol=None)
    with pytest.raises(ValueError, match="tabulated or closed-form covariance"):
        integrate_treewidth(integrand, 1.35, bare, **options)
    with pytest.raises(MemoryError, match="contraction_max_bytes"):
        integrate_treewidth(integrand, 1.35, cache, contraction_max_bytes=100, **options)


    ordinary = cache.R_matrix_batch

    def writes_times(t1, t2):
        result = ordinary(t1, t2)
        t1[...] = 1.349
        return result

    monkeypatch.setattr(cache, "R_matrix_batch", writes_times)
    with pytest.raises(ValueError, match="read-only"):
        integrate_treewidth(integrand, 1.35, cache, **options)


    monkeypatch.setattr(cache, "R_matrix_batch", lambda t1, t2: ordinary(t1, t2) * (1 + 1j))
    with pytest.raises(ValueError, match="return real values"):
        integrate_treewidth(integrand, 1.35, cache, **options)


    shifted = replace(system, t_min=1e14).propagators(t_max=1e14 + 1, progress=False)
    with pytest.raises(ValueError, match="nearby time origin"):
        integrate_treewidth(integrand, 1e14 + 1, shifted.cache, positions=options["positions"])


def test_zero_dimensional_treewidth_counts_covariance_reads(monkeypatch):
    system = System(
        FieldSpec("phi", 1), DiagonalA(1.0),
        GaussianNoise(SeparableTranslation(ExponentialTemporal(1., .3), ExponentialSpatial(1.))),
    )
    expansion = system.expand(["phi(x)", "phi(y)"], orders=[0], progress=False)
    integrand = expansion.diagrams(0)[0].build_integrand(system.build_coupling_values())
    cache = system.propagators(t_max=1., progress=False).cache
    original = cache.C_value
    calls = []

    def lookup(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(cache, "C_value", lookup)
    result = integrate_treewidth(integrand, 1., cache, return_stats=True)
    assert result.value > 0
    assert result.factor_evaluations == len(calls) == 1
    assert result.width == 0

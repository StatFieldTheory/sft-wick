"""Scale covariance of marked integrals and sampling errors."""

import warnings

import numpy as np
import pytest

import sft_wick as sw
from sft_wick._eval_guards import _qmc_std_error


def _brownian_gradient(power, sites, method):
    q = 2.**power
    rates = (q, q, 1/q)

    def impulse(x, t, y):
        return np.array([[rates[int(x)] if x == y else 0.]])

    def covariance(x, t, y, s):
        return impulse(x, t, y) * min(t, s)

    noise = sw.GaussianNoise(
        sw.SeparableTranslation(sw.ExponentialTemporal(0, 1), sw.GaussianSpatial(1)),
        sw.CustomImpulse(impulse),
    )
    system = sw.System(sw.FieldSpec("f", 1), sw.DiagonalA([0.]), noise)
    props = system.propagators(t_max=1., c_closed_form=covariance, c_closed_form_only=True,
                               diag_C=False, progress=False)
    options = dict(n_samples=8, seed=17) if method.startswith("qmc") else {}
    value = system.sensitivity(tuple(f"f({label})" for label in "abcdef"), {"g": ("gamma", 0)},
                               propagators=props, orders=0, t_final=1., method=method, n_gauss=2,
                               positions=dict(zip("abcdef", sites)), **options)
    return value.gradient["g"] / q


@pytest.mark.parametrize("method", ["gauss_legendre", "qmc_vectorized", "qmc_scalar", "nquad"])
def test_six_point_damping_derivative_commutes_with_field_units(method):
    # At zero damping the analytic derivative of three time-one OU variances
    # is -3*q. Sobol uses the same points under each change of units.
    sites = (0, 0, 1, 1, 2, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        reference = _brownian_gradient(0, sites, method)
        for power in (-600, 600):
            assert _brownian_gradient(power, sites, method) == reference
            assert _brownian_gradient(power, sites[::-1], method) == reference
    if not method.startswith("qmc"):
        assert reference == pytest.approx(-3., rel=1.e-14, abs=0.)


def test_standard_error_commutes_with_binary_sample_units():
    sample = np.linspace(-1., 2., 64)
    standard_error = _qmc_std_error(sample)
    for shift in (-600, 600):
        with np.errstate(over="raise", under="raise"):
            assert _qmc_std_error(np.ldexp(sample, shift)) == np.ldexp(standard_error, shift)


def test_damping_direction_preserves_a_residual_across_components():
    # The components are driven by the same Wiener process. The linear drift
    # perturbation on component zero therefore sees the row sum, exactly one.
    noise = sw.GaussianNoise(
        sw.SeparableTranslation(sw.ExponentialTemporal(0, 1), sw.GaussianSpatial(1.)),
        sw.ConstantImpulse(np.ones((3, 3))),
    )
    system = sw.System(sw.FieldSpec("f", 3), sw.DiagonalA([0.]*3), noise)
    props = system.propagators(t_max=1., c_closed_form_only=True, diag_C=False, progress=False)
    for row in ([2.**54, 1., -2.**54], [1., 2.**54, -2.**54]):
        shear = np.zeros((3, 3))
        shear[0] = row
        result = system.sensitivity(
            ("f_a(x)", "f_b(y)"), {"g": sw.Insertion(sw.LocalVertex("G", shear))},
            orders=0, propagators=props, positions={"x": 0., "y": 0.},
            component_pair=(0, 0), t_final=1., n_gauss=2,
        )
        assert result.gradient["g"] == pytest.approx(1., rel=1.e-14, abs=0.)


def test_scalar_sample_of_a_marked_diagram_is_the_sample_of_its_diagram(monkeypatch):
    # No integrator reads this accessor today. It still has to return the
    # value, phase included, that the unmarked diagram returns at the sample.
    from sft_wick import _marked_evaluation as marked
    from sft_wick.evaluate import DiagramIntegrand

    cubic = np.zeros((2, 2, 2))
    cubic[0, 1, 1], cubic[1, 0, 1], cubic[1, 1, 0], cubic[0, 0, 0] = .2, .1, .1, .06
    vertex = sw.LocalVertex("F", cubic)
    noise = sw.GaussianNoise(sw.SeparableTranslation(sw.ExponentialTemporal(.3, 1.),
                                                     sw.GaussianSpatial(1.)),
                             sw.ConstantImpulse(np.eye(2)))
    system = sw.System(sw.FieldSpec("x", 2), sw.DiagonalA([.8, 1.3]), noise, vertices=(vertex,))
    p = system.propagators(t_max=1., c_closed_form_only=True, diag_C=False, progress=False)
    kept = []
    prepare = marked._PreparedSweepPoint

    def keep(tasks, factors, integrals, cross):
        kept.extend(integrals)
        return prepare(tasks, factors, integrals, cross)
    monkeypatch.setattr(marked, "_PreparedSweepPoint", keep)
    system.sensitivity(("x_i(a)",), {"f": sw.Insertion(vertex, replaces="F")}, orders=1,
                       propagators=p, positions={"a": 0.}, t_final=1., component_pair=(0,),
                       n_gauss=4)
    assert kept
    for integral in kept:
        spatial = integral.spatial
        times = {label: .4 if label in spatial.time_integration_vars else 1.
                 for label in spatial.direction_map}
        directions = dict.fromkeys(spatial.direction_map.values(), 0.)
        plain = DiagramIntegrand(**marked._as_base(integral))
        expected = plain.evaluate(times, directions, p.cache)
        assert expected != 0
        assert integral.evaluate(times, directions, p.cache) == pytest.approx(expected, rel=1e-15, abs=0.)

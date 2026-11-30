"""Physical covariance and Gaussian Fisher checks through their public APIs."""

import numpy as np
import pytest

import sft_wick as sw
from sft_wick.uq.estimators import MomentEstimator, MomentSample
from sft_wick.uq.fisher import fisher


def _brownian(power=0.6):
    system = sw.System(
        field=sw.FieldSpec("phi", 1), linear=sw.DiagonalA(gamma=[0.0]),
        noise=sw.GaussianNoise(
            kappa2=sw.SeparableTranslation(sw.ExponentialTemporal(0.0, 1.0),
                                           sw.GaussianSpatial(1.0)),
            sigma2=sw.ConstantImpulse([[power]]),
        ),
    )
    exp = system.expand(["phi(x)", "phi(y)"], orders=[0], progress=False)
    return exp, system.propagators(t_max=2.0, c_closed_form="auto",
                                   c_closed_form_only=True, progress=False)


def test_brownian_tied_average_covariance_splits_the_time_diagonal():
    expansion, propagators = _brownian()
    end = 1.6
    square = MomentEstimator((0, 0), (0.0, end), (MomentSample((0.0, 0.0)),))
    answer = expansion.covariance(square, square, propagators, n_time=4)
    assert answer.by_order == pytest.approx((0.6**2 * end**2 / 3,), rel=0, abs=2e-15)
    assert answer.total == answer.by_order[0]


def test_estimators_can_average_lagged_and_pinned_products():
    expansion, propagators = _brownian()
    first = MomentEstimator((0, 0), (0.0, 1.0), (MomentSample((0.0, 0.0), 2.0),),
                            lags=(0.0, 0.2), time_weight=lambda t: 2 * t)
    second = MomentEstimator((0, 0), (0.4, 0.4), (MomentSample((0.0, 0.0)),))
    answer = expansion.covariance(first, second, propagators, n_time=4)
    reverse = expansion.covariance(second, first, propagators, n_time=4)

    from scipy.integrate import quad

    expected = quad(lambda t: 8 * t * 0.6**2 * min(t, 0.4) * min(t + 0.2, 0.4),
                    0.0, 1.0, points=[0.2, 0.4])[0]
    assert answer.total == pytest.approx(expected, rel=0, abs=2e-15)
    assert reverse.total == pytest.approx(expected, rel=0, abs=2e-15)


def test_estimator_covariance_keeps_the_dense_response():
    # dX=Y dt, dY=dW gives X(1)=integral_0^1 (1-s) dW(s).
    def response(t, s):
        return np.array([[1.0, t - s], [0.0, 1.0]])

    system = sw.System(
        field=sw.FieldSpec("phi", 2),
        linear=sw.ExplicitR(response, iso_R=False),
        noise=sw.GaussianNoise(
            kappa2=sw.SeparableTranslation(sw.ExponentialTemporal(0.0, 1.0),
                                           sw.GaussianSpatial(1.0)),
            sigma2=sw.ConstantImpulse([[0.0, 0.0], [0.0, 1.0]]),
        ),
    )
    expansion = system.expand(["phi_a(x)", "phi_b(y)"], orders=[0],
                              diag_R=False, diag_C=False, progress=False)
    propagators = system.propagators(t_max=1.0, n_grid_t=4, c_method="gauss_legendre",
                                     diag_C=False, progress=False, table_rtol=None)
    square = MomentEstimator((0, 0), (1.0, 1.0), (MomentSample((0.0, 0.0)),))
    assert expansion.covariance(square, square, propagators).total == pytest.approx(
        2.0 / 9.0, rel=0, abs=2e-15,
    )


def test_fisher_whitens_mean_and_covariance_derivatives():
    jac = np.array([[2.0, -0.5], [0.3, 1.6]])
    sampling = np.array([[4.0, 1.0], [1.0, 2.0]])
    theory = np.array([[0.2, 0.0], [0.0, 0.1]])
    gradient = np.array([[[1.0, 0.3], [0.3, 0.4]], [[0.3, -0.2], [-0.2, 1.0]]])
    result = fisher(jac, sampling, theory_covariance=theory, covariance_jacobian=gradient)
    inverse = np.linalg.inv(sampling + theory)
    expected_mean = jac.T @ inverse @ jac
    expected_cov = np.asarray([[np.trace(inverse @ a @ inverse @ b) / 2 for b in gradient]
                               for a in gradient])
    np.testing.assert_allclose(result.mean, expected_mean, rtol=1e-14)
    np.testing.assert_allclose(result.covariance, expected_cov, rtol=1e-14)
    np.testing.assert_allclose(result.parameter_covariance,
                               np.linalg.inv(expected_mean + expected_cov), rtol=1e-14)
    one_statistic = fisher(jac[:1], sampling[:1, :1])
    assert one_statistic.rank == 1
    assert one_statistic.parameter_covariance is None
    with pytest.raises(ValueError, match="outside the binary64 range"):
        fisher(np.eye(2) * 1e-170, np.eye(2))


def test_fisher_rank_and_parameter_covariance_respect_units():
    changes = np.array([1e-18, 1.0])
    jac = np.array([[1.0, 0.3], [0.4, 1.5]])
    cov_gradient = np.array([[[0.1, 0.2], [0.2, 0.3]], [[0.3, 0.0], [0.0, 0.2]]])
    original = fisher(jac, np.eye(2), covariance_jacobian=cov_gradient)
    rescaled = fisher(jac * changes, np.eye(2),
                      covariance_jacobian=cov_gradient * changes[:, None, None])
    assert rescaled.rank == original.rank == 2
    covariance_units = changes[:, None] * changes[None, :]
    np.testing.assert_allclose(rescaled.total, original.total * covariance_units, rtol=5e-15)
    np.testing.assert_allclose(rescaled.parameter_covariance * covariance_units,
                               original.parameter_covariance, rtol=5e-15)

    dependent = fisher(np.array([[1.0, 1.0], [-1.0, -1.0]]) * changes, np.eye(2))
    assert dependent.rank == 1
    assert dependent.parameter_covariance is None


def test_fisher_can_whiten_an_overflowing_sum_of_covariances():
    result = fisher(
        np.diag([1e154, 1.0]), np.diag([1e308, 1.0]),
        theory_covariance=np.diag([1e308, 0.0]),
        covariance_jacobian=[[[1e308, 0.0], [0.0, 0.0]], np.zeros((2, 2))],
    )
    assert result.rank == 2
    np.testing.assert_allclose(result.total, np.diag([0.625, 1.0]), rtol=2e-15)
    np.testing.assert_allclose(result.parameter_covariance, np.diag([1.6, 1.0]), rtol=2e-15)

    indefinite = [[1.2e308, 1.6e308], [1.6e308, 1.2e308]]
    with pytest.raises(ValueError, match="covariance must be positive semidefinite"):
        fisher(1e154 * np.eye(2), indefinite, theory_covariance=1e308 * np.eye(2))


@pytest.mark.parametrize("power,weight", [(1e200, 1e-200), (1e-200, 1e200)])
@pytest.mark.parametrize("kind", ["spatial", "time"])
def test_weighted_brownian_covariance_invariant_under_field_units(power, weight, kind):
    expansion, propagators = _brownian(power)
    spatial = MomentSample((0.0, 0.0), weight if kind == "spatial" else 1.0)
    time_weight = (lambda _: weight) if kind == "time" else None
    square = MomentEstimator((0, 0), (1.0, 1.0), (spatial,), time_weight=time_weight)
    assert expansion.covariance(square, square, propagators).total == pytest.approx(2.0)


@pytest.mark.parametrize("bad", [
    [[-1.0, 0.0], [0.0, 1e100]],
    [[0.0, 1e-2], [1e-2, 1e100]],
    [[1.0, 2e50], [2e50, 1e100]],
])
def test_fisher_rejects_non_psd_addends_in_their_own_units(bad):
    with pytest.raises(ValueError, match="covariance must be positive semidefinite"):
        fisher(np.eye(2), bad, theory_covariance=np.diag([10.0, 1e100]))


def test_fisher_requires_symmetry_in_each_statistics_pair():
    asymmetric = np.array([[1.0, 5e49], [0.0, 1e100]])
    for units in (np.ones(2), np.array([1.0, 1e-50])):
        covariance = (asymmetric * units[:, None]) * units
        with pytest.raises(ValueError, match="covariance must be symmetric"):
            fisher(np.eye(2), covariance, theory_covariance=np.eye(2))

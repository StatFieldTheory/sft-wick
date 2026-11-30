"""First-principles checks of the truncation posterior and workflow adapter."""

from decimal import Decimal

import numpy as np
import pytest
from scipy.stats import t as student_t

import sft_wick as sw
from sft_wick.uq import TruncationModel, drift_scale, with_error_budget
from sft_wick.uq.truncation import TruncationEstimate


def _white_noise(covariance):
    zero = sw.SeparableTranslation(
        temporal=sw.ExponentialTemporal(lam=0.0, sigma_t=1.0),
        spatial=sw.GaussianSpatial(sigma_x=1.0),
    )
    return sw.GaussianNoise(zero, sw.ConstantImpulse(covariance))


def test_geometric_posterior_from_one_shared_variance_is_exact():
    q = np.array([0.5, 0.5])
    reference = np.array([2.0, 4.0])
    terms = reference[:, None] * q[:, None] ** np.arange(0, 6, 2)
    points = [0.0, 1.0]
    model = TruncationModel.fit(
        terms[:1], q[:1], reference[:1], points[:1],
        order_step=2, prior_df=4.0, nugget=0.25,
    )
    result = model.predict(terms, q, reference, points, target_order=8)
    assert result.target == "order_8_partial_sum"
    # One observed draw of c=1 at each of two orders with observation
    # variance inflated by 1.25. Posterior df=6 and scale²=(4+2/1.25)/6.
    variance = (4.0 + 2.0 / 1.25) / 4.0
    tail = q[0] ** 12 + q[0] ** 16
    expected = variance * tail * np.outer(reference, reference)
    expected[0, 1] *= np.exp(-0.5)
    expected[1, 0] *= np.exp(-0.5)
    np.testing.assert_allclose(result.covariance, expected, rtol=1e-14)
    actual = result.estimates[0]
    assert actual.sd == pytest.approx(np.sqrt(expected[0, 0]))
    assert actual.half_width(0.95) == pytest.approx(
        np.sqrt(expected[0, 0] * 4.0 / 6.0) * student_t.ppf(0.975, 6.0),
    )
    unbounded = model.predict(terms, q, reference, points)
    expected_infinite = expected * (q[0] ** 12 / (1 - q[0] ** 4)) / tail
    np.testing.assert_allclose(unbounded.covariance, expected_infinite, rtol=1e-14)


@pytest.mark.parametrize("target_order", [3, None])
def test_tail_covariance_retains_dimensional_scale(target_order):
    terms = [[1e100, 1e40, 1e-20]]
    q, reference, points = [1e-60], [1e100], [0.0]
    model = TruncationModel.fit(terms, q, reference, points)
    prediction = model.predict(terms, q, reference, points, target_order=target_order)
    # The dimensionless squared weight q**6 underflows. The dimensional
    # term has weight reference*q**3 = 1e-80 and finite variance.
    variance = (3 + 2 / (1 + 1e-8)) / 3 * 1e-160
    assert prediction.covariance[0, 0] == pytest.approx(variance, rel=3e-13, abs=0)
    estimate = prediction.estimates[0]
    assert estimate.sd == pytest.approx(np.sqrt(variance), rel=3e-13, abs=0)
    assert estimate.half_width(0.95) > 0


def test_fit_restores_units_before_normalizing_tiny_powers():
    # q**2 does not exist as a binary64 number. Both reduced observed
    # coefficients are nevertheless exactly one in the analytic model.
    terms = [[1e200, 1e20, 1e-160]]
    fitted = TruncationModel.fit(terms, [1e-180], [1e200], [0.0])
    scale = (3 + 2 / (1 + 1e-8)) / 5
    assert fitted.variance_scales == pytest.approx((scale,), rel=3e-13, abs=0)


def test_mixed_units_covariance_retains_dimensional_kernel():
    q = [0.5, 0.5]
    reference = [1e150, 1e-60]
    terms = [[r, r / 2, r / 4] for r in reference]
    points = [0.0, np.sqrt(1500.0)]
    fitted = TruncationModel.fit([[1, 0.5, 0.25]], q[:1], [1.0], points[:1])
    prediction = fitted.predict(terms, q, reference, points, target_order=3)
    # The isolated squared-exponential correlation underflows. In the
    # dimensional cross covariance it is multiplied by 1e90.
    scale = Decimal(3 + 2 / (1 + 1e-8)) / Decimal(3)
    expected = float(scale * Decimal("1e90") / 64 * Decimal(-750).exp())
    assert prediction.covariance[0, 1] == pytest.approx(expected, rel=3e-13, abs=0)
    assert prediction.covariance[1, 0] == prediction.covariance[0, 1]


def test_mixture_quantile_resolves_narrow_component():
    estimate = TruncationEstimate(5, (1e-80, 1e80), (0.75, 0.25), None)
    width = 1e-80 * student_t.isf((1 - 0.68 / 0.75) / 2, 5)
    assert estimate.half_width(0.68) == pytest.approx(width, rel=3e-13, abs=0)


def test_factorial_least_term_refusal_keeps_other_points_usable():
    terms = [[3, -0.5, 0.4], [2, -0.7, 0.12], [2, 0, 0]]
    model = TruncationModel.fit(
        terms, [0.2, 0.2, 0.0], [3, 2, 2], [0, 1, 2], growth="factorial",
    )
    p = model.predict(terms, [0.2, 0.2, 0.0], [3, 2, 2], [0, 1, 2])
    assert p.target == "first_omitted_term_proxy"
    assert p.estimates[0].breakdown == "factorial_next_term_not_decreasing"
    assert p.estimates[0].half_width(0.95) is None
    assert p.estimates[1].sd > 0
    assert p.estimates[2].sd == 0
    assert np.all(np.isnan(p.covariance[:, 0]))
    assert p.covariance[1, 2] == 0
    assert p.covariance[1, 1] == pytest.approx(p.estimates[1].sd**2)


def test_q_marginalization_uses_likelihood_jacobian_and_mixture_interval():
    terms, q, reference, point = [[1.0, 0.2, 0.04]], [0.2], [1.0], [0.0]
    model = TruncationModel.fit(
        terms, q, reference, point, q_multipliers=(1.0, 2.0), nugget=0.25, prior_df=4.0,
    )
    updated = np.array([4 + (1 + 1) / 1.25, 4 + (0.5**2 + 0.25**2) / 1.25])
    evidence = updated**(-3) / [0.2**3, 0.4**3]
    np.testing.assert_allclose(model.weights, evidence / evidence.sum(), rtol=1e-14)
    estimate = model.predict(terms, q, reference, point, target_order=3).estimates[0]
    width = estimate.half_width(0.68)
    central = 2 * student_t.cdf(width / np.asarray(estimate.scales), 6) - 1
    assert central @ estimate.weights == pytest.approx(0.68, abs=1e-13)


def test_drift_scale_is_invariant_under_time_and_component_unit_changes():
    gamma, sd = np.array([0.8, 1.3]), np.array([0.7, 1.1])
    F = np.arange(-3.0, 5.0).reshape(2, 2, 2)
    units, time_units, T = np.array([2.0, 0.3]), 17.0, 1.4

    def system(rates, coupling):
        return sw.System(sw.FieldSpec("phi", 2), sw.DiagonalA(rates),
                         noise=_white_noise(np.eye(2)), vertices=[sw.LocalVertex("F", coupling)])

    source = system(gamma, F)
    converted_F = F * units[:, None, None] / (time_units * units[None, :, None] * units[None, None, :])
    converted = system(gamma / time_units, converted_F)
    q = drift_scale(source, T, sd**2)
    scalar_rows = [
        sum(abs(F[a, b, c]) * sd[b] * sd[c] for b in range(2) for c in range(2))
        * (1.0 - np.exp(-gamma[a] * T)) / (gamma[a] * sd[a])
        for a in range(2)
    ]
    assert q == pytest.approx(max(scalar_rows), rel=1e-14, abs=0.0)
    assert drift_scale(converted, time_units * T, (sd * units)**2) == pytest.approx(q, rel=1e-14, abs=0.0)


def test_error_budget_attachment_preserves_point_and_sweep_diagnostics():
    system = sw.System(
        sw.FieldSpec("phi", 1), sw.DiagonalA([0.8]),
        vertices=[sw.LocalVertex("F", np.full((1, 1, 1, 1), -0.025))],
        noise=_white_noise([[0.7]]),
    )
    expansion = system.expand(["phi(x)", "phi(y)"], orders=[0, 1, 2])
    props = system.propagators(t_max=1.1, progress=False)
    positions = {"x": 0.0, "y": 0.0}
    first = expansion.evaluate(props, positions=positions, t_final=0.7,
                               component_pair=(0, 0), method="gauss_legendre", gl_error=True)
    sweep = expansion.sweep(
        props, positions_grid={key: [value] for key, value in positions.items()},
        t_final_grid=[0.7, 1.1],
        component_pairs=[(0, 0)], method="gauss_legendre", gl_error=True, progress=False,
    )
    totals = sweep.totals()
    terms = totals["value"].to_numpy().reshape(2, 3)
    q = [0.03, 0.04]
    model = TruncationModel.fit(terms, q, terms[:, 0], [0.7, 1.1])
    assert first.error_budget is None
    assert "trunc_sd" not in totals

    scalar_terms = [first.by_order[k] for k in (0, 1, 2)]
    point = model.predict([scalar_terms], q[:1], [scalar_terms[0]], [0.7])
    result = with_error_budget(first, point, c_table_delta=1e-9)
    assert result.error_budget.numerical == first.error
    assert result.error_budget.c_table_delta == 1e-9
    assert result.to_dict()["error_budget"]["truncation_target"] == point.target

    batch = model.predict(terms, q, terms[:, 0], [0.7, 1.1])
    with_budgets = with_error_budget(sweep, batch)
    annotated = with_budgets.totals()
    assert tuple(b.truncation for b in with_budgets.error_budgets.values()) == batch.estimates
    np.testing.assert_array_equal(annotated["value"], totals["value"])
    assert annotated.loc[annotated["order"] < 2, "trunc_sd"].isna().all()
    np.testing.assert_allclose(annotated.loc[annotated["order"] == 2, "trunc_sd"],
                               [estimate.sd for estimate in batch.estimates])


def test_pade_intervals_use_only_a_fourth_order_prefix_and_preserve_units():
    from scipy.interpolate import pade

    from sft_wick.uq import PadeTruncationModel

    weights = np.array([0.2, 0.3, 0.5])
    nodes = np.array([0.5, 1.2, 2.2])
    orders = np.arange(5)

    def row(scale):
        return (weights[:, None] * (-scale * nodes[:, None])**orders).sum(axis=0)

    calibration = np.array([row(scale) for scale in np.linspace(0.01, 0.19, 39)])
    model = PadeTruncationModel.fit(calibration)
    point = row(0.13)
    prediction = model.predict([point, 2.0 * point, np.array([1.0, 0., 0., 0., 0.])])
    first, rescaled, unresolved = prediction.estimates
    numerator, denominator = pade(point, 2)
    assert first.center == pytest.approx(numerator(1) / denominator(1), rel=1e-14, abs=0.0)
    assert prediction.covariance is None and first.sd is None
    assert unresolved.breakdown == "pade_requires_alternating_decreasing_terms"
    np.testing.assert_allclose(rescaled.interval(0.95), 2.0 * np.array(first.interval(0.95)),
                               rtol=1e-14)
    huge = model.predict([point * np.finfo(float).max]).estimates[0]
    assert huge.breakdown is None
    assert huge.center / np.finfo(float).max == pytest.approx(first.center, abs=0.0, rel=1e-14)
    extreme = model.predict([row(1e-30) * np.finfo(float).max]).estimates[0]
    assert extreme.breakdown == "ill_conditioned_pade"


def test_zero_q_calibration_keeps_prior_and_predicts_exact_linear_limit():
    rows, q, reference, points = [[1.0, 0.0, 0.0]], [0.0], [1.0], [0.0]
    model = TruncationModel.fit(
        rows, q, reference, points, prior_df=5.0, prior_scale=0.5,
        q_multipliers=(0.5, 2.0),
    )
    assert model.degrees_of_freedom == 5.0
    assert model.variance_scales == (0.25, 0.25)
    assert model.weights == (0.5, 0.5)
    prediction = model.predict(rows, q, reference, points)
    assert prediction.estimates[0].sd == 0.0
    assert prediction.covariance[0, 0] == 0.0


@pytest.mark.parametrize("gamma,time,variance,coupling", [
    (1e220, 1e-220, 1e300, 1e70),
    (1e-220, 1e220, 1e-300, 1e-70),
])
def test_drift_scale_rounds_only_after_units_cancel(gamma, time, variance, coupling):
    system = sw.System(
        sw.FieldSpec("phi", 1), sw.DiagonalA([gamma]),
        noise=_white_noise([[1.0]]), vertices=[sw.LocalVertex("F", [[[coupling]]])],
    )
    assert drift_scale(system, time, [variance]) == pytest.approx(-np.expm1(-1.0), rel=1e-15, abs=0.0)


def test_drift_scale_refuses_an_overridden_response():
    system = sw.System(
        sw.FieldSpec("phi", 1), sw.DiagonalA([1.0]), explicit_R=lambda t, s: float(t > s),
        noise=_white_noise([[1.0]]), vertices=[sw.LocalVertex("F", [[[1.0]]])],
    )
    with pytest.raises(ValueError, match="explicit_R"):
        drift_scale(system, 2.0, [1.0])

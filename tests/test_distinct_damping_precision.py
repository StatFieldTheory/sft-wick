"""Analytic constraints on OU response relabelling and interaction contractions."""
from fractions import Fraction

import numpy as np
import pytest

import sft_wick as sw


def system(rates, q, *vertices):
    smooth = sw.SeparableTranslation(sw.ExponentialTemporal(0., 1.), sw.GaussianSpatial(1.))
    return sw.System(sw.FieldSpec("x", len(rates)), sw.DiagonalA(rates),
                     sw.GaussianNoise(smooth, sw.ConstantImpulse(q)),
                     vertices=[sw.LocalVertex(f"v{i}", v) for i, v in enumerate(vertices)])


@pytest.mark.parametrize("grid", [{}, {"n_time": 160}])
def test_growing_ou_permutation_keeps_each_damping_rate(grid):
    rates = [-300., -299.99999973]
    for gammas, a in ((rates, 1), (rates[::-1], 0)):
        model = system(gammas, np.eye(2))
        info = sw.path_fisher(model, {"g": ("gamma", a)}, sites=[0], t_final=1,
                              max_order=0, **grid)
        # Integral of (exp(-2*g*t)-1)/(-2*g) over 0 <= t <= 1.
        assert info.matrix.item() == pytest.approx(1.0480606306364054e255, rel=5e-12, abs=0.)


@pytest.mark.parametrize("grid", [{}, {"n_time": 12, "n_gauss": 12}])
def test_nearly_equal_ou_rates_keep_the_variance_difference(grid):
    # dZ = (-Z + f*(X^2-Y^2))*dt + dW. To first order, E[Z^3] is the
    # Z variance times three times the response to the OU variance difference.
    drift = np.zeros((3, 3, 3))
    drift[2, 0, 0], drift[2, 1, 1] = 2.**36, -2.**36
    model = system([1., 1.+.75e-9, 1.], np.eye(3), drift)
    info = sw.path_fisher(model, {"g": ("gamma", 2), "b": ("F", 2, 2, 2)},
                          sites=[0], t_final=1., max_order=1, **grid)
    assert info.by_order[1, 0, 1] == pytest.approx(-1.9448782618363294, rel=2e-12, abs=0.)


@pytest.mark.parametrize("nodes", [4, 5])
def test_quadratic_of_two_correlated_brownian_fields(nodes):
    # Var(Y+Z) = s*t. E[(integral_0^t (Y+Z)^2 du)^2] = 7*s^2*t^4/12.
    s = 2.**-24
    q = np.diag([s*s/64, 1., 1.])
    q[1, 2] = q[2, 1] = s/2-1
    f = np.zeros((3,)*3)
    f[0, 1, 1], f[0, 1, 2], f[0, 2, 2] = 1., 2., 1.
    info = sw.path_fisher(system([0.]*3, q, f), {"g": ("gamma", 0)},
                          sites=[0], t_final=1., max_order=2, n_gauss=nodes, n_time=nodes)
    np.testing.assert_allclose(info.by_order[:, 0, 0], [.5, 0., 112/15], rtol=5e-14)


def test_common_large_quadratic_drift_retains_one_extra_vertex():
    # The drift of Y-Z is exactly R^2. X is driven by (Y-Z)*R so the
    # common R^2 part of the drifts of Y and Z drops out to every order.
    f, extra = np.zeros((2, 4, 4, 4))
    f[0, 1, 3], f[0, 2, 3] = 1., -1.
    f[1, 3, 3] = f[2, 3, 3] = 2.**54
    extra[1, 3, 3] = 1.
    info = sw.path_fisher(system([0.]*4, np.eye(4), f, extra), {"g": ("gamma", 0)},
                          sites=[0], t_final=2., max_order=4)
    np.testing.assert_allclose(info.by_order[:, 0, 0], [2., 0., 32/15, 0., 1724/315],
                               rtol=5e-14)


@pytest.mark.parametrize("same", [True, False])
def test_short_record_distinguishes_an_exchange_null_from_small_ou_curvature(same):
    # At short times V_0(t)-V_1(t) = t² + O(t³). For Z with zero damping
    # the cross coefficient is -3*f*integral t*(t³/3) dt = -f*T⁵/5.
    duration = 1e-90
    f = np.zeros((3,)*3)
    f[2, 0, 0], f[2, 1, 1] = 1e300, -1e300
    rates = [1. if same else 0., 1., 0.]
    model = system(rates, np.eye(3), f)
    info = sw.path_fisher(model, {"g": ("gamma", 2), "b": ("F", 2, 2, 2)},
                          sites=[0], t_final=duration, max_order=1, n_gauss=3, n_time=3)
    if same:
        assert info.by_order[1, 0, 1] == 0.
    else:
        assert info.by_order[1, 0, 1] == pytest.approx(-2e-151, rel=3e-14, abs=0.)


def test_grid_work_limit_ignores_unreachable_orders():
    drift = np.zeros((2,)*3)
    drift[0, 1, 1] = 1.
    model = system([0., 0.], np.eye(2), drift)
    options = dict(sites=[0], t_final=1., max_order=20, n_time=4, n_gauss=4)
    score = sw.path_fisher(model, {"g": ("gamma", 0)}, **options)
    np.testing.assert_array_equal(score.by_order[3:], 0.)
    # Feeding X² back into X makes every even interaction order reachable.
    drift[0, 0, 0] = 1.
    recursive = system([0., 0.], np.eye(2), drift)
    with pytest.raises(ValueError, match="explicit Wick .*work budget"):
        sw.path_fisher(recursive, {"g": ("gamma", 0)}, **options)


def test_path_arithmetic_is_independent_of_decimal_environment(monkeypatch):
    import decimal

    drift = np.zeros((2,)*3)
    drift[0, 1, 1] = 1.
    model = system([-.01, -.02], np.eye(2), drift)
    args = dict(sites=[0], t_final=1., max_order=2)
    grids = ({}, {"n_gauss": 2, "n_time": 2})
    def coefficients(grid):
        return sw.path_fisher(model, {"g": ("gamma", 0)}, **args, **grid).by_order
    baseline = [coefficients(grid) for grid in grids]
    with decimal.localcontext() as ctx:
        ctx.rounding = decimal.ROUND_CEILING
        ctx.Emax = 1
        ctx.traps[decimal.Inexact] = ctx.traps[decimal.FloatOperation] = True
        monkeypatch.setitem(decimal.DefaultContext.traps, decimal.Inexact, True)
        for grid, expected in zip(grids, baseline):
            np.testing.assert_array_equal(coefficients(grid), expected)
        assert ctx.rounding == decimal.ROUND_CEILING and ctx.Emax == 1


@pytest.mark.parametrize("grid, expected", [
    ({}, -.037735601681821346),
    ({"n_gauss": 5, "n_time": 5}, -.037735536815349636),
    ({"n_gauss": 9, "n_time": 9}, -.037735601681821346),
])
@pytest.mark.parametrize("mixed", [False, True])
def test_integer_damping_difference_survives_time_rescaling(grid, expected, mixed):
    # At u=B*t the two OU rates are 1 and 1+1/B. The cross score is the
    # response integral of their variance difference times -3*B*V_z(u).
    # The five-node reference integrates the same formula at its GL nodes.
    b = 2**53
    rates = [float(b), np.int64(b+1), b] if mixed else np.array([b, b+1, b])
    drift = np.zeros((3, 3, 3))
    drift[2, 0, 0], drift[2, 1, 1] = float(b**4), -float(b**4)
    for order in ((0, 1, 2), (2, 1, 0)):
        model = system([rates[i] for i in order], b*np.eye(3), drift[np.ix_(order, order, order)])
        assert not model.linear.is_iso_R
        idx = order.index(2)
        info = sw.path_fisher(model, {"g": ("gamma", idx), "f": ("F", idx, idx, idx)},
                              sites=[0], t_final=1/b, max_order=1, **grid)
        assert info.by_order[1, 0, 1] == pytest.approx(expected, rel=2e-13, abs=0.)
    assert sw.DiagonalA([b, float(b), np.int64(b)]).is_iso_R


def test_full_integer_duration_enters_growing_ou_exponent():
    # E[X²]/Q = (exp(2*g*t)-1)/(2*g). The clocks T and T+1 round to
    # the same binary64, although the two Fisher elements differ by 260 ulps.
    from decimal import Decimal, localcontext

    b = 2**53
    g = 2.**-45
    model = system([-g], np.eye(1))
    with localcontext() as ctx:
        ctx.prec = 65
        rate = 2*Decimal(g)
        for stop in (b, b+1):
            exponent = rate*stop
            expected = float((exponent.exp()-1-exponent)/rate**2)
            info = sw.path_fisher(model, {"g": ("gamma", 0)}, sites=[0], t_final=stop, max_order=0)
            assert info.matrix.item() == expected


@pytest.mark.parametrize("mixed", [False, True])
def test_pointwise_propagators_refuse_lossy_integer_rates(mixed):
    # Temporal kernels return binary64. A public moment using the rounded
    # model would suppress the difference between two distinct OU semigroups.
    b = 2**53
    rates = [float(b), b + 1] if mixed else np.array([b, b + 1], dtype=np.int64)
    model = system(rates, np.eye(2))
    with pytest.raises(ValueError, match="exactly representable in float64"):
        model.linear.build_R_callable()
    with pytest.raises(ValueError, match="exactly representable in float64"):
        model.propagators(t_max=1./b, diag_C=False, c_closed_form_only=True)
    # Integer-valued rates that do fit in binary64 remain supported.
    control = system([b, b + 2], np.eye(2))
    assert not control.iso_R
    assert control.propagators(t_max=1./b, diag_C=False, c_closed_form_only=True).c_source == "closed_form:builtin"


class _Binary:
    """A real scalar of another numeric library: float() and ==, no as_integer_ratio."""

    def __init__(self, value):
        self.value = Fraction(value)

    def __float__(self):
        return float(self.value)

    def __eq__(self, other):
        return self.value == other

    __hash__ = None


@pytest.mark.parametrize("rates, error", [
    ([_Binary(Fraction(1, 2)), _Binary(Fraction(3, 4))], None),
    ([_Binary(Fraction(1, 3)), 1.], TypeError),
    (["0.5", 1.], TypeError),
    ([.5 + 0j, 1.], TypeError),
    (["abc", 1.], TypeError),
    ([None, 1.], TypeError),
])
def test_foreign_rate_scalars_are_read_by_value_or_refused_by_name(rates, error):
    noise = sw.GaussianNoise(sw.SeparableTranslation(sw.ExponentialTemporal(0., 1.),
                                                     sw.GaussianSpatial(1.)),
                             sw.ConstantImpulse(np.eye(2)))

    def response():
        system = sw.System(sw.FieldSpec("x", 2), sw.DiagonalA(rates), noise)
        cache = system.propagators(t_max=1., c_closed_form_only=True, diag_C=False,
                                   progress=False).cache
        return np.diag(cache.model.R_time(.7, .2))
    if error is None:
        assert response() == pytest.approx(np.exp([-.25, -.375]), rel=1e-15, abs=0.)
    else:
        with pytest.raises(error, match="damping rates"):
            response()

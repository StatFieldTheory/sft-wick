"""Chunked GL acceptance against elementary integrals and independent ODEs.

These references do not enumerate GL nodes or reproduce the causal map.
Changing chunk size may regroup floating-point additions, so comparisons
use explicit error budgets rather than requiring bit equality for GL.
"""

import math
from dataclasses import dataclass, field
from math import factorial

import numpy as np
import pytest
import yaml

import sft_wick as sw
from sft_wick.evaluate import (
    DEFAULT_GL_CHUNK_SIZE,
    integrate_diagrams,
    integrate_moment,
)
from sft_wick.workflow.config import load_workflow_config, run_workflow
from tests import test_matrix_r_batched as mb

T_MIN = 0.2
K_RAW = np.array([[[0.7, -0.3], [-0.3, 0.5]], [[-0.3, 0.5], [0.5, -0.8]]])
OBS3 = ("phi_a(x)", "phi_b(y)", "phi_c(z)")
POS3 = {"x": 0.0, "y": 0.3, "z": -0.4}


@dataclass
class ZeroC:
    n_components: int
    has_diagonal_kink = False

    def __call__(self, x1, t1, x2, t2):
        shape = np.broadcast(np.asarray(t1), np.asarray(t2)).shape
        return np.zeros(shape + (self.n_components, self.n_components))


def _noise():
    return sw.GaussianNoise(
        kappa2=sw.SeparableTranslation(
            temporal=sw.ExponentialTemporal(lam=0.0, sigma_t=0.5),
            spatial=sw.ExponentialSpatial(sigma_x=1.0),
        )
    )


def _cumulant(
    coupling,
    *,
    n=2,
    gamma=None,
    linear=None,
    vectorized=False,
    equal_time=False,
    absorbed=False,
):
    if linear is None:
        linear = sw.DiagonalA(gamma=[0.0] * n if gamma is None else list(gamma))
    system = sw.System(
        field=sw.FieldSpec("phi", n_components=n),
        linear=linear,
        nonlocal_vertices=[
            sw.NonLocalVertex(
                "K",
                order=3,
                coupling=coupling,
                coupling_vectorized=vectorized,
                equal_time=equal_time,
                already_R_contracted=absorbed,
            )
        ],
        noise=_noise(),
        t_min=T_MIN,
    )
    obs = OBS3 if n > 1 else ("phi(x)", "phi(y)", "phi(z)")
    exp = system.expand(obs, orders=[1])
    props = system.propagators(
        t_max=2.0,
        c_closed_form=ZeroC(n),
        c_closed_form_only=True,
        c_closed_form_vectorized=True,
        progress=False,
    )
    return exp, props


def _eval3(
    exp,
    props,
    chunk,
    *,
    t_final=1.4,
    comps=(0, 1, 1),
    n_gauss=8,
    method="gauss_legendre",
    **kw,
):
    return exp.evaluate(
        props,
        positions=POS3,
        t_final=t_final,
        component_pair=comps,
        orders=[1],
        method=method,
        n_gauss=n_gauss,
        gl_chunk_size=chunk,
        **kw,
    )


@pytest.mark.parametrize("chunk", [1, 3, 7, 63, 64, 65, np.int64(11)])
def test_static_rectangle_weights_tail_and_exponentials(chunk):
    rates = np.array([0.7, 1.6])
    exp, props = _cumulant(K_RAW.copy(), gamma=rates)
    times = {"x": 0.8, "y": 1.1, "z": 1.4}
    comps = (1, 0, 1)
    # Exact cumulant of phi=M xi with constant random source xi.
    M = {
        label: -np.expm1(-rates * (time - T_MIN)) / rates
        for label, time in times.items()
    }
    ref = K_RAW[comps] * np.prod([M[label][c] for label, c in zip("xyz", comps)])
    eager = _eval3(exp, props, None, comps=comps, external_times=times)
    chunked = _eval3(exp, props, chunk, comps=comps, external_times=times)
    assert chunked.total == pytest.approx(ref, rel=2e-12, abs=0.0)
    assert chunked.total == pytest.approx(eager.total, rel=2e-14, abs=0.0)
    assert [r["error"] for r in chunked.per_diagram] == [0.0]


@dataclass
class PolynomialKappa:
    calls: list

    def __call__(self, n_array, t_array):
        t = np.asarray(t_array) - T_MIN
        self.calls.append(t.shape[1])
        powers = np.array([1, 2])
        fs = [t[leg, :, None] ** powers[None, :] for leg in range(3)]
        return (
            K_RAW[None]
            * fs[0][:, :, None, None]
            * fs[1][:, None, :, None]
            * fs[2][:, None, None, :]
        )


@pytest.mark.parametrize("chunk", [1, 2, 3, 7, 24, 26, 27, 28])
def test_component_polynomials_integrate_exactly_across_tail_blocks(chunk):
    calls = []
    exp, props = _cumulant(PolynomialKappa(calls), vectorized=True)
    times = {"x": 0.8, "y": 1.1, "z": 1.4}
    comps = (0, 1, 0)
    powers = [1, 2]
    ref = K_RAW[comps] * np.prod(
        [
            (times[label] - T_MIN) ** (powers[c] + 1) / (powers[c] + 1)
            for label, c in zip("xyz", comps)
        ]
    )
    got = _eval3(exp, props, chunk, comps=comps, external_times=times, n_gauss=3)
    assert got.total == pytest.approx(ref, rel=3e-14, abs=0.0)
    assert calls and max(calls) <= chunk
    tail = 27 % chunk
    if tail:
        assert tail in calls


def _linear_chain():
    gamma, b = 0.7, -0.4
    system = sw.System(
        field=sw.FieldSpec("phi", n_components=1),
        linear=sw.DiagonalA(gamma=[gamma]),
        vertices=[sw.LocalVertex("B", coupling=np.array([[b]]))],
        noise=_noise(),
        t_min=T_MIN,
    )
    exp = system.expand(("phi(x)", "psi(y)"), orders=[0, 1, 2, 3])
    props = system.propagators(
        t_max=2.0,
        c_closed_form=ZeroC(1),
        c_closed_form_only=True,
        c_closed_form_vectorized=True,
        progress=False,
    )
    return exp, props, gamma, b


@pytest.mark.parametrize("chunk", [1, 7, 124, 125, 126])
def test_response_chain_simplex_matches_exact_shifted_linear_drift(chunk):
    exp, props, gamma, b = _linear_chain()
    T, source = 1.4, 0.45
    lag = T - source
    got = exp.evaluate(
        props,
        positions={"x": 0.0, "y": 0.0},
        t_final=T,
        external_times={"y": source},
        component_pair=(0, 0),
        orders=[0, 1, 2, 3],
        method="gauss_legendre",
        n_gauss=5,
        gl_chunk_size=chunk,
    )
    # R_alpha=exp[(-gamma+alpha*b)(T-source)]. Taylor coefficients in alpha.
    for order in range(4):
        ref = np.exp(-gamma * lag) * b**order * lag**order / factorial(order)
        assert got.by_order[order] == pytest.approx(ref, rel=2e-12, abs=0.0)
    assert all(row["error"] == 0.0 for row in got.per_diagram)


@dataclass
class PairExponentialKappa:
    calls: list
    beta: float = 1.3
    has_coincident_time_kinks = True

    def __call__(self, n_array, t_array):
        t = np.asarray(t_array)
        self.calls.append(t.shape[1])
        envelope = (
            sum(
                np.exp(-self.beta * np.abs(t[i] - t[j]))
                for i, j in ((0, 1), (0, 2), (1, 2))
            )
            / 3
        )
        return envelope[:, None, None, None] * K_RAW[None]


def test_chunk_bound_is_preserved_through_all_internal_kink_pieces():
    calls = []
    kernel = PairExponentialKappa(calls)
    exp, props = _cumulant(kernel, vectorized=True)
    L, beta, comps = 1.2, kernel.beta, (0, 1, 1)
    # Integral over cube of the symmetric mean of three pair kernels.
    pair_area = 2 * L / beta + 2 * np.expm1(-beta * L) / beta**2
    ref = K_RAW[comps] * L * pair_area
    eager = _eval3(exp, props, None, comps=comps, n_gauss=8)
    calls.clear()
    got = _eval3(exp, props, 7, comps=comps, n_gauss=8)
    assert got.total == pytest.approx(ref, rel=2e-12, abs=0.0)
    assert got.total == pytest.approx(eager.total, rel=2e-14, abs=0.0)
    assert calls and max(calls) <= 7


@pytest.mark.parametrize(
    "method,chunk", [("gauss_legendre", None), ("gauss_legendre", 3), ("nquad", 3)]
)
def test_chunk_bound_is_preserved_through_fixed_external_time_cuts(method, chunk):
    calls = []
    kernel = PairExponentialKappa(calls)
    exp, props = _cumulant(kernel, vectorized=True, absorbed=True)
    L, a, beta, comps = 1.2, 0.45, kernel.beta, (0, 1, 1)
    integral_at_a = (2 - np.exp(-beta * a) - np.exp(-beta * (L - a))) / beta
    integral_at_L = -np.expm1(-beta * L) / beta
    ref = (
        K_RAW[comps] * (integral_at_a + integral_at_L + L * np.exp(-beta * (L - a))) / 3
    )
    got = _eval3(
        exp,
        props,
        chunk,
        comps=comps,
        n_gauss=8,
        method=method,
        integrate_over={"x"},
        external_times={"y": T_MIN + a, "z": T_MIN + L},
    )
    assert got.total == pytest.approx(ref, rel=2e-12, abs=0.0)
    assert calls
    if method == "gauss_legendre" and chunk is not None:
        assert max(calls) <= chunk


@pytest.mark.parametrize("absorbed,dynamic", [(True, False), (True, True)])
def test_zero_dimensional_static_and_dynamic_bypass_grid(absorbed, dynamic):
    coupling = (lambda n, t: K_RAW.copy()) if dynamic else K_RAW.copy()
    exp, props = _cumulant(coupling, absorbed=absorbed)
    got = _eval3(exp, props, 1, n_gauss=8)
    assert got.total == pytest.approx(K_RAW[0, 1, 1], rel=1e-14, abs=0.0)
    assert all(row["error"] == 0.0 for row in got.per_diagram)


def test_zero_width_causal_domain_returns_zero():
    exp, props, _, _ = _linear_chain()
    got = exp.evaluate(
        props,
        positions={"x": 0.0, "y": 0.0},
        t_final=T_MIN,
        external_times={"y": T_MIN},
        component_pair=(0, 0),
        orders=[1, 2, 3],
        method="gauss_legendre",
        n_gauss=4,
        gl_chunk_size=3,
    )
    assert got.total == 0.0
    assert all(row["value"] == 0.0 and row["error"] == 0.0 for row in got.per_diagram)


@dataclass
class RandomSourceC:
    G: np.ndarray
    has_diagonal_kink = False

    def __call__(self, x1, t1, x2, t2):
        x1a, x2a = np.asarray(x1), np.asarray(x2)
        diff = x1a - x2a
        distance_sq = (
            np.sum(diff * diff, axis=-1) if diff.ndim > 1 else np.sum(diff * diff)
        )
        temporal = (np.asarray(t1) - T_MIN) * (np.asarray(t2) - T_MIN)
        prefactor = temporal * np.exp(-distance_sq)
        return prefactor[..., None, None] * self.G


@pytest.mark.parametrize("chunk", [3, 6])
@pytest.mark.parametrize("vectorized", [False, True])
def test_fixed_3d_C_positions_are_not_misread_when_block_or_tail_has_three_samples(
    chunk, vectorized
):
    G = np.array([[0.8, -0.25], [-0.25, 0.5]])
    system = sw.System(
        field=sw.FieldSpec("phi", n_components=2),
        linear=sw.DiagonalA(gamma=[0.0, 0.0]),
        noise=_noise(),
        t_min=T_MIN,
    )
    exp = system.expand(("phi_a(x)", "phi_b(y)"), orders=[0], diag_C=False)
    props = system.propagators(
        t_max=2.0,
        c_closed_form=RandomSourceC(G),
        c_closed_form_only=True,
        c_closed_form_vectorized=vectorized,
        diag_C=False,
        progress=False,
    )
    x = np.array([0.1, -0.2, 0.4])
    y = np.array([0.8, 0.3, -0.1])
    L = 1.2
    # phi_i(t,x)=xi_i(x)*(t-t_min), with covariance G exp(-||x-y||^2).
    # Each integrated external contributes integral_0^L t dt = L^2/2.
    ref = G[0, 1] * np.exp(-np.dot(x - y, x - y)) * L**4 / 4
    got = exp.evaluate(
        props,
        positions={"x": x, "y": y},
        t_final=T_MIN + L,
        component_pair=(0, 1),
        orders=[0],
        integrate_over="all",
        method="gauss_legendre",
        n_gauss=3,
        gl_chunk_size=chunk,
    )
    assert got.total == pytest.approx(ref, rel=2e-14, abs=0.0)


@dataclass
class NearZeroPhaseKappa:
    epsilon: float
    n: int = 1

    def __call__(self, n_array, t_array):
        t = np.asarray(t_array)[0] - T_MIN
        val = t**8 + 1j * self.epsilon
        return val.reshape((len(t),) + (1,) * 3) * np.ones((self.n,) * 3)


@pytest.mark.parametrize("matrix_R", [False, True])
def test_reality_projection_uses_entire_leaf_scale_across_chunks(matrix_R):
    n = 2 if matrix_R else 1
    linear = None
    if matrix_R:

        def matrix(t, s):
            return np.eye(n) if t >= s else np.zeros((n, n))

        linear = sw.ExplicitR(R_time=matrix, iso_R=False)
    exp, props = _cumulant(
        NearZeroPhaseKappa(1e-11, n),
        n=n,
        linear=linear,
        vectorized=True,
        equal_time=True,
    )
    comps = (0, 1, 1) if n == 2 else (0, 0, 0)
    # Integral_0^1 t^8 dt=1/9. Tiny imaginary roundoff is judged against
    # the leaf's largest real coefficient, not its first near-zero node.
    eager = _eval3(exp, props, None, t_final=T_MIN + 1, comps=comps, n_gauss=6)
    got = _eval3(exp, props, 1, t_final=T_MIN + 1, comps=comps, n_gauss=6)
    assert got.total == pytest.approx(1 / 9, rel=3e-14, abs=0.0)
    assert got.total == pytest.approx(eager.total, rel=3e-14, abs=0.0)


def test_reality_projection_still_rejects_a_bad_phase_at_leaf_completion():
    exp, props = _cumulant(
        NearZeroPhaseKappa(1e-3), n=1, vectorized=True, equal_time=True
    )
    for chunk in (None, 1, 5):
        with pytest.raises(ValueError, match="imaginary|Im"):
            _eval3(exp, props, chunk, t_final=T_MIN + 1, comps=(0, 0, 0), n_gauss=6)


@dataclass
class AssignmentPhaseKappa:
    def __call__(self, n_array, t_array):
        n_samples = np.asarray(t_array).shape[1]
        K = np.zeros((2, 2, 2), dtype=complex)
        K[0, 0, 0] = 1e10
        K[1, 1, 1] = 1e-3j
        return np.broadcast_to(K, (n_samples,) + K.shape)


def test_component_assignments_cannot_borrow_each_others_reality_scale():
    def matrix(t, s):
        return np.eye(2) if t >= s else np.zeros((2, 2))

    exp, props = _cumulant(
        AssignmentPhaseKappa(),
        n=2,
        linear=sw.ExplicitR(R_time=matrix, iso_R=False),
        vectorized=True,
        equal_time=True,
    )
    for chunk in (None, 1):
        with pytest.raises(ValueError, match="imaginary|Im"):
            _eval3(exp, props, chunk, comps=(1, 1, 1), n_gauss=4)


@dataclass
class CancellingKappa:
    offset: float
    amplitude: float = 1e4

    def __call__(self, n_array, t_array):
        t = np.asarray(t_array) - T_MIN
        envelope = self.amplitude * (np.sum(t, axis=0) - 1.5) + self.offset
        return envelope[:, None, None, None] * K_RAW[None]


@pytest.mark.parametrize("offset", [0.0, 1e-3])
def test_signed_node_cancellation_has_an_absolute_error_budget(offset):
    exp, props = _cumulant(CancellingKappa(offset), vectorized=True)
    # Over [0,1]^3, integral(sum(t)-1.5)=0; remaining value is K*offset.
    ref = K_RAW[0, 1, 1] * offset
    for chunk in (1, 7, 63, None):
        got = _eval3(exp, props, chunk, t_final=T_MIN + 1, n_gauss=4).total
        # The tolerance follows the integrand scale under cancellation;
        # no relative tolerance can describe the exact-zero case.
        assert got == pytest.approx(ref, rel=0.0, abs=2e-10)


@pytest.mark.parametrize("scale", [1.0, 1e-21, 1e-100])
@pytest.mark.parametrize("dynamic", [False, True])
def test_small_coupling_large_response_remains_finite_in_complete_GL_path(
    scale, dynamic
):
    gain = scale ** (-1 / 3)

    def R(t, s):
        return gain if t >= s else 0.0

    coupling = scale * K_RAW.copy()
    if dynamic:
        fixed = coupling

        def coupling(n, t):
            return fixed.copy()

    exp, props = _cumulant(coupling, linear=sw.ExplicitR(R_time=R, iso_R=True))
    got = _eval3(exp, props, 7, t_final=T_MIN + 1, n_gauss=4)
    ref = K_RAW[0, 1, 1] * scale * gain**3
    assert np.isfinite(got.total)
    assert got.total == pytest.approx(ref, rel=3e-14, abs=0.0)


@dataclass(frozen=True)
class BandC:
    """C(t1, t2) fixed by the band of ``s1 = t1 - T_MIN`` on ``[0, 1]``.

    ``low`` holds for ``s1 < 0.25`` and ``high`` for ``s1 > 0.75``; between
    them C is ``mid``, or a finite function of both times of either sign.
    The first argument's time is the slow axis of the IJ-ordered grid, so
    with four nodes per axis the low band is grid row 0 and the high band
    row 3, and a block of fewer than ten nodes never holds both.
    """

    low: float
    mid: float | None
    high: float
    has_diagonal_kink = False

    def __call__(self, x1, t1, x2, t2):
        s1 = np.asarray(t1, dtype=float) - T_MIN
        s2 = np.asarray(t2, dtype=float) - T_MIN
        if self.mid is None:
            middle = 0.4 - 1.3 * s1 * s2
        else:
            middle = np.full_like(s1, self.mid)
        upper = np.where(s1 > 0.75, self.high, middle)
        return np.where(s1 < 0.25, self.low, upper)[..., None, None]


def _band_total(band, chunk):
    return _square_total(band, n_gauss=4, vectorized=True, gl_chunk_size=chunk)


def _square_total(c_hook, *, n_gauss, vectorized, **chunk):
    """Order 0 with both external times integrated over ``[T_MIN, T_MIN + 1]``
    under the closed form ``c_hook``, on ``n_gauss`` GL nodes per axis;
    ``chunk`` is ``gl_chunk_size`` when given, the default otherwise."""
    # A smooth temporal kernel: no diagonal cusp, so the square of the two
    # external times is one GL piece rather than two triangles.
    system = sw.System(
        field=sw.FieldSpec("phi", n_components=1),
        linear=sw.DiagonalA(gamma=[0.8]),
        noise=sw.GaussianNoise(
            kappa2=sw.SeparableTranslation(
                temporal=sw.GaussianTemporal(lam=0.5, sigma_t=0.4),
                spatial=sw.ExponentialSpatial(sigma_x=1.0),
            )
        ),
        t_min=T_MIN,
    )
    exp = system.expand(("phi(x)", "phi(y)"), orders=[0])
    props = system.propagators(
        t_max=2.0,
        c_closed_form=c_hook,
        c_closed_form_only=True,
        c_closed_form_vectorized=vectorized,
        progress=False,
    )
    return exp.evaluate(
        props,
        positions={"x": 0.1, "y": -0.4},
        t_final=T_MIN + 1,
        orders=[0],
        integrate_over="all",
        method="gauss_legendre",
        n_gauss=n_gauss,
        **chunk,
    ).total


INF, NAN = float("inf"), float("nan")


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize(
    "low,mid,high,expected",
    [
        (INF, None, -0.6, INF),
        (0.5, None, -INF, -INF),
        (INF, None, -INF, NAN),
        (-INF, None, INF, NAN),
        (NAN, None, 0.9, NAN),
        (INF, NAN, -INF, NAN),
        (INF, None, INF, INF),
    ],
    ids=["inf", "-inf", "inf,-inf", "-inf,inf", "nan", "inf,nan,-inf", "inf,inf"],
)
@pytest.mark.parametrize("chunk", [None, 1, 4, 5, 8, 15, 16])
def test_blocked_total_matches_eager_grid_when_block_totals_are_not_finite(
    low, mid, high, expected, chunk
):
    """IEEE addition of the 16 node values gives ``expected``: NaN when
    either NaN or both infinities occur, the one infinity otherwise.  The
    eager and the blocked total reach it alike, and the integrator refuses
    it.  The blocked total used to go through ``math.fsum``, which raises
    for ``inf`` and ``-inf`` in different blocks with no word of the value.
    Sixteen nodes is the eager grid, fifteen the largest blocked bound."""
    with pytest.raises(ValueError, match=f"evaluated to {expected}"):
        _band_total(BandC(low, mid, high), chunk)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_band_hook_puts_the_two_infinities_in_different_blocks(monkeypatch):
    """The parametrised test above exercises the mixed-sign sum only if the
    low and high bands are whole blocks; record the block totals to check."""
    import sft_wick.evaluate as ev

    seen = []
    summed = ev._sum_gl_block_totals

    def record(totals):
        return summed(seen.append(total) or total for total in totals)

    monkeypatch.setattr(ev, "_sum_gl_block_totals", record)
    with pytest.raises(ValueError, match="evaluated to nan"):
        _band_total(BandC(INF, None, -INF), 4)
    assert seen[0] == INF and seen[-1] == -INF
    assert len(seen) == 4 and np.all(np.isfinite(seen[1:-1]))


def test_block_total_sum_is_fsum_when_finite_and_ieee_addition_otherwise():
    from sft_wick.evaluate import _sum_gl_block_totals

    # Finite totals keep the single rounding of math.fsum.
    assert _sum_gl_block_totals(iter([1e16, 1.0, -1e16, 0.5])) == 1.5
    assert _sum_gl_block_totals(iter([])) == 0.0
    # Non-finite totals combine by IEEE addition whatever their order.
    for totals, expected in [
        ([2.0, INF, -3.0], INF),
        ([-INF, 2.0, -INF], -INF),
        ([-INF, 2.0, INF], NAN),
        ([1.0, NAN, 4.0], NAN),
        ([INF, NAN, -INF], NAN),
    ]:
        got = _sum_gl_block_totals(iter(totals))
        assert (np.isnan(got) and np.isnan(expected)) or got == expected
    # Finite totals that overflow fsum give the floating-point sum, and
    # every later block is still evaluated.
    big = 0.75 * float(np.finfo(float).max)
    evaluated = []

    def blocks(values):
        for value in values:
            evaluated.append(value)
            yield value

    assert _sum_gl_block_totals(blocks([big, big, 1.0, 2.0])) == INF
    assert evaluated == [big, big, 1.0, 2.0]
    assert _sum_gl_block_totals(iter([-big, 3.0, -big])) == -INF


RAISE = object()


def _blocks_raising(values):
    """Yield ``values``; ``RAISE`` stands for a block whose evaluation
    raises ``OverflowError``, as ``math.exp(1000.0)`` in a user callable
    does."""
    for value in values:
        if value is RAISE:
            raise OverflowError("math range error")
        yield value


@pytest.mark.parametrize(
    "values",
    [
        [RAISE, 1.0],
        [0.5, RAISE, 2.0],
        [0.5, -1.5, 3.0, RAISE],
        [0.5, INF, RAISE],
        [0.75 * float(np.finfo(float).max)] * 2 + [RAISE],
    ],
    ids=["first", "second", "last", "after-inf", "after-fsum-overflow"],
)
def test_block_total_sum_propagates_an_overflow_raised_by_a_block(values):
    """An ``OverflowError`` raised while a block is evaluated is the
    caller's, whichever block raises.  It used to be taken for fsum's own
    overflow, and the sum of the blocks before it came back as the
    integral (0.0 when the first block raised).  The last cell raises
    after fsum has overflowed on two finite totals and the remaining
    blocks are being drained."""
    from sft_wick.evaluate import _sum_gl_block_totals

    with pytest.raises(OverflowError, match="math range error"):
        _sum_gl_block_totals(_blocks_raising(values))


@dataclass(frozen=True)
class CoshDecayC:
    """Per-sample ``C = cosh(k s) exp(-k)`` with ``s = s1`` (or
    ``1 - s1`` when ``reverse``), written with ``math.cosh``.

    The value is below one everywhere, but ``math.cosh`` raises
    ``OverflowError`` above ``acosh(max float) = 710.476``.  At
    ``k = 711`` and 65 GL nodes per axis that is the node row nearest
    ``s = 1`` only: ``k`` times the outer node is 710.76 and ``k`` times
    the next one 709.74.  ``s1`` is the slow axis of the grid, so the row
    is the last 65 nodes, or the first 65 when ``reverse``.
    """

    k: float
    reverse: bool
    has_diagonal_kink = False

    def __call__(self, x1, t1, x2, t2):
        s = float(t1) - T_MIN
        if self.reverse:
            s = 1.0 - s
        return np.array([[math.cosh(self.k * s) * math.exp(-self.k)]])


OVERFLOW_N_GAUSS = 65


@pytest.mark.parametrize("reverse", [False, True], ids=["last-row", "first-row"])
@pytest.mark.parametrize(
    "chunk",
    [{"gl_chunk_size": None}, {"gl_chunk_size": 1}, {"gl_chunk_size": 4},
     {"gl_chunk_size": 15}, {}],
    ids=["eager", "chunk1", "chunk4", "chunk15", "default"],
)
def test_overflow_raised_by_a_C_hook_propagates_from_every_block(
    chunk, reverse, monkeypatch
):
    """The eager grid raises the hook's ``OverflowError``; every blocked
    grid must too, whether the overflowing row is in the first block or in
    a later one.  With the default bound of 4096 nodes the 4225-node grid
    is two blocks and the last row lies in the second.  The blocked sum
    used to return the total of the blocks finished before the raise, with
    no warning: 0.0 for the first row at every bound, and for the last row
    3.6e-4 at bounds 1, 4 and 15 and 7.9e-5 at the default.  The block
    totals are recorded to check where the raise happened."""
    import sft_wick.evaluate as ev

    assert DEFAULT_GL_CHUNK_SIZE < OVERFLOW_N_GAUSS**2
    nodes, _ = np.polynomial.legendre.leggauss(OVERFLOW_N_GAUSS)
    outer = (nodes[-2:] + 1) / 2
    assert 711.0 * outer[0] < math.acosh(np.finfo(float).max) < 711.0 * outer[1]

    seen = []
    summed = ev._sum_gl_block_totals

    def record(totals):
        return summed(seen.append(total) or total for total in totals)

    monkeypatch.setattr(ev, "_sum_gl_block_totals", record)
    with pytest.raises(OverflowError):
        _square_total(
            CoshDecayC(711.0, reverse),
            n_gauss=OVERFLOW_N_GAUSS,
            vectorized=False,
            **chunk,
        )
    size = chunk.get("gl_chunk_size", DEFAULT_GL_CHUNK_SIZE)
    if size is None or reverse:
        # The eager grid sums no blocks; the first row is in the first block.
        assert seen == []
    else:
        # Every block before the one holding node 65 * 64, the first node
        # of the last row, was summed.
        assert len(seen) == (OVERFLOW_N_GAUSS**2 - OVERFLOW_N_GAUSS) // size
        assert all(np.isfinite(seen))


@pytest.mark.parametrize("n_jobs,evaluate_n_jobs", [(2, 1), (1, 2)])
@pytest.mark.parametrize("reuse", [False, True])
def test_parallel_and_reused_sweeps_with_dense_R_C_match_independent_hierarchy(
    n_jobs, evaluate_n_jobs, reuse
):
    system, props = mb._dense("F")
    exp = system.expand(mb.OBS2, orders=[0, 2], diag_R=False, diag_C=False)
    assert sum(len(exp.diagrams(o)) for o in exp.orders) > 2
    kw = dict(
        positions_grid={"x": [0.0], "y": [0.0, 0.7]},
        t_final_grid=[mb.T_F],
        component_pairs=[(0, 1), (1, 1)],
        orders=[0, 2],
        method="gauss_legendre",
        n_gauss=8,
        progress=False,
    )
    eager = exp.sweep(props, **kw)
    got = exp.sweep(
        props,
        gl_chunk_size=7,
        reuse_integrands=reuse,
        n_jobs=n_jobs,
        evaluate_n_jobs=evaluate_n_jobs,
        **kw,
    )
    assert len(got.rows) == len(eager.rows)
    for actual, expected in zip(got.rows, eager.rows):
        assert {k: v for k, v in actual.items() if k != "value"} == {
            k: v for k, v in expected.items() if k != "value"
        }
        assert actual["value"] == pytest.approx(expected["value"], rel=2e-13, abs=1e-15)
    for row in got.totals().to_dict("records"):
        ref = mb._dense_moment((row["a"], row["b"]), row["order"])
        assert row["value"] == pytest.approx(ref, rel=3e-10, abs=1e-14)


@pytest.mark.parametrize(
    "route", ["direct", "integrate_moment", "integrate_diagrams", "evaluate"]
)
def test_public_L0_and_L1_routes_forward_GL_chunk_size(route):
    exp, props = _cumulant(K_RAW.copy())
    comps = (0, 1, 1)
    fixed = dict(zip("abc", comps))
    terms = exp.diagrams(1)
    if route == "direct":
        vals = [
            dt.build_integrand(
                exp.system.build_coupling_values(), fixed
            ).integrate_moment_gauss_legendre(
                1.4,
                props.cache,
                t_min=T_MIN,
                positions=POS3,
                n_gauss=3,
                gl_chunk_size=7,
            )[
                0
            ]
            for dt in terms
        ]
        value = sum(vals)
    elif route == "integrate_moment":
        vals = [
            integrate_moment(
                dt.build_integrand(exp.system.build_coupling_values(), fixed),
                1.4,
                props.cache,
                t_min=T_MIN,
                positions=POS3,
                method="gauss_legendre",
                n_gauss=3,
                gl_chunk_size=7,
            )[0]
            for dt in terms
        ]
        value = sum(vals)
    elif route == "integrate_diagrams":
        value = integrate_diagrams(
            terms,
            exp.system.build_coupling_values(),
            1.4,
            props.cache,
            t_min=T_MIN,
            fixed_indices=fixed,
            positions=POS3,
            method="gauss_legendre",
            n_gauss=3,
            gl_chunk_size=7,
        )[0]
    else:
        value = _eval3(exp, props, 7, n_gauss=3).total
    assert value == pytest.approx(K_RAW[comps] * 1.2**3, rel=2e-14, abs=0.0)


@pytest.mark.parametrize("bad", [0, -1, True, False, 1.5, "3", [], {}])
def test_gl_chunk_size_requires_a_positive_nonbool_integer(bad):
    exp, props = _cumulant(K_RAW.copy())
    with pytest.raises((ValueError, TypeError), match="gl_chunk_size"):
        _eval3(exp, props, bad, n_gauss=3)


def test_chunk_option_does_not_change_QMC_samples_or_uncertainty():
    exp, props = _cumulant(K_RAW.copy(), gamma=[0.7, 1.6])
    kw = dict(
        positions_grid={k: [v] for k, v in POS3.items()},
        t_final_grid=[1.4],
        component_tuples=[(0, 1, 1)],
        orders=[1],
        method="qmc_vectorized",
        n_samples=128,
        seed=17,
        progress=False,
    )
    eager = exp.sweep(props, **kw)
    got = exp.sweep(props, gl_chunk_size=3, **kw)
    assert got.rows == eager.rows


_YAML_BASE = {
    "system": {
        "field": {"name": "phi", "n_components": 1},
        "linear": {"type": "diagonal", "gamma": [1.0]},
        "vertices": [],
        "nonlocal_vertices": [{"name": "K", "order": 3, "coupling": [[[2.0]]]}],
        "noise": {
            "kappa2": {
                "type": "separable_translation",
                "temporal": {"type": "exponential", "lam": 0.0, "sigma_t": 0.5},
                "spatial": {"type": "exponential", "sigma_x": 1.0},
            }
        },
    },
    "expand": {"observable": ["phi(x)", "phi(y)", "phi(z)"], "orders": [1]},
    "propagators": {"t_max": 2.0, "n_grid_t": 6},
    "sweep": {
        "positions_grid": {"x": [0.0], "y": [0.3], "z": [-0.4]},
        "t_final_grid": [0.8, 1.2],
        "component_tuples": [[0, 0, 0]],
        "orders": [1],
        "method": "gauss_legendre",
        "n_gauss": 8,
    },
    "output": [],
}


def test_yaml_default_null_and_chunked_execution_against_exact_cumulant(tmp_path):
    import copy

    cfg = copy.deepcopy(_YAML_BASE)
    path = tmp_path / "chunked.yaml"
    path.write_text(yaml.safe_dump(cfg))
    default_cfg = load_workflow_config(path)
    assert default_cfg.sweep.gl_chunk_size == DEFAULT_GL_CHUNK_SIZE == 4096
    cfg["sweep"]["gl_chunk_size"] = None
    path.write_text(yaml.safe_dump(cfg))
    null_cfg = load_workflow_config(path)
    assert null_cfg.sweep.gl_chunk_size is None
    eager, _ = run_workflow(null_cfg, progress=False)
    assert run_workflow(default_cfg, progress=False)[0].rows == eager.rows
    cfg["sweep"]["gl_chunk_size"] = 7
    path.write_text(yaml.safe_dump(cfg))
    chunk_cfg = load_workflow_config(path)
    assert chunk_cfg.sweep.gl_chunk_size == 7
    got, totals = run_workflow(chunk_cfg, progress=False)
    assert len(got.rows) == len(eager.rows)
    for row in totals.to_dict("records"):
        ref = 2 * (-np.expm1(-row["t_final"])) ** 3
        assert row["value"] == pytest.approx(ref, rel=2e-12, abs=0.0)


@pytest.mark.parametrize("bad", [True, 3.5, "8", -2, 0])
def test_yaml_chunk_bound_does_not_silently_coerce_invalid_values(tmp_path, bad):
    import copy

    cfg = copy.deepcopy(_YAML_BASE)
    cfg["sweep"]["gl_chunk_size"] = bad
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises((TypeError, ValueError), match="gl_chunk_size"):
        load_workflow_config(path)


@pytest.mark.parametrize("chunk", [None, 7])
def test_cli_dry_run_times_the_configured_GL_batches(
    tmp_path, monkeypatch, capsys, chunk
):
    import copy

    import sft_wick.evaluate as evaluation
    from sft_wick.workflow import Expansion
    from sft_wick.workflow.cli import main

    cfg = copy.deepcopy(_YAML_BASE)
    cfg["sweep"]["gl_chunk_size"] = chunk
    path = tmp_path / "dry-run.yaml"
    path.write_text(yaml.safe_dump(cfg))
    blocks, results = [], []
    original_blocks = evaluation._gl_tensor_blocks
    original_evaluate = Expansion.evaluate

    def observe_blocks(*args, **kwargs):
        for nodes, weights in original_blocks(*args, **kwargs):
            blocks.append(len(nodes))
            yield nodes, weights

    def observe_evaluate(self, *args, **kwargs):
        result = original_evaluate(self, *args, **kwargs)
        results.append(result.total)
        return result

    monkeypatch.setattr(evaluation, "_gl_tensor_blocks", observe_blocks)
    monkeypatch.setattr(Expansion, "evaluate", observe_evaluate)
    assert main(["run", str(path), "--dry-run", "--quiet"]) == 0
    output = capsys.readouterr().out
    assert "cost estimate" in output and "n_gauss=8" in output
    # Both the warm-up and measured diagram evaluation use the same
    # configured bound and retain the exact scalar cumulant reference.
    assert len(results) >= 2
    for value in results:
        assert value == pytest.approx(2 * (-np.expm1(-1.2)) ** 3, rel=2e-12, abs=0.0)
    if chunk is None:
        assert blocks and set(blocks) == {8**3}
        assert "gl_chunk_size=eager" in output
    else:
        assert blocks and max(blocks) == chunk
        assert f"gl_chunk_size={chunk}" in output


@dataclass
class CappedR:
    limit: int
    calls: list
    vectorized = True

    def __call__(self, t, s):
        t, s = np.broadcast_arrays(t, s)
        if t.ndim:
            self.calls.append(t.size)
            if t.size > self.limit:
                raise AssertionError(
                    f"R callback received {t.size} samples, limit={self.limit}"
                )
        return np.where(t > s, 1.0, 0.0)


def test_high_dimensional_tensor_rule_never_passes_a_full_product_to_callback():
    calls = []
    cap = 257
    linear = sw.ExplicitR(R_time=CappedR(cap, calls), iso_R=True, vectorized=True)
    system = sw.System(
        field=sw.FieldSpec("phi", n_components=1),
        linear=linear,
        nonlocal_vertices=[sw.NonLocalVertex("K", order=5, coupling=np.ones((1,) * 5))],
        noise=_noise(),
        t_min=T_MIN,
    )
    labels = "xyzwv"
    exp = system.expand(tuple(f"phi({p})" for p in labels), orders=[1])
    props = system.propagators(
        t_max=2.0,
        c_closed_form=ZeroC(1),
        c_closed_form_only=True,
        c_closed_form_vectorized=True,
        progress=False,
    )
    calls.clear()
    got = exp.evaluate(
        props,
        positions=dict.fromkeys(labels, 0.0),
        t_final=T_MIN + 1.0,
        component_pair=(0,) * 5,
        orders=[1],
        method="gauss_legendre",
        n_gauss=10,
        gl_chunk_size=cap,
    )
    assert got.total == pytest.approx(1.0, rel=3e-13, abs=0.0)
    assert calls and max(calls) <= cap
    assert len(calls) > 100


@dataclass(eq=False)
class RecordingConstantKappa:
    """Vectorised constant coupling that records quadrature batches."""

    has_coincident_time_kinks = False

    tensor: np.ndarray
    sizes: list = field(default_factory=list)

    def __call__(self, n_array, t_array):
        n_samples = np.asarray(t_array).shape[1]
        self.sizes.append(n_samples)
        return np.broadcast_to(self.tensor, (n_samples,) + self.tensor.shape).copy()


@pytest.mark.parametrize("n_gauss", [15, 16, 17])
def test_default_bound_is_the_eager_grid_up_to_one_block_and_blocks_beyond(n_gauss):
    """Three time variables put the default bound between 16**3 = 4096 and
    17**3 = 4913 nodes.  Up to one block the default must be the eager
    grid, the same batches and the same bits; beyond it every batch is at
    most one block, all nodes are still visited and the value moves by
    reduction-order rounding only."""
    kappa = RecordingConstantKappa(K_RAW.copy())
    exp, props = _cumulant(kappa, gamma=[0.7, 1.6], vectorized=True)
    eager = _eval3(exp, props, None, n_gauss=n_gauss).total
    eager_sizes, kappa.sizes[:] = list(kappa.sizes), []
    got = exp.evaluate(
        props,
        positions=POS3,
        t_final=1.4,
        component_pair=(0, 1, 1),
        orders=[1],
        method="gauss_legendre",
        n_gauss=n_gauss,
    ).total
    n_nodes = n_gauss**3
    assert set(eager_sizes) == {n_nodes}
    if n_nodes <= DEFAULT_GL_CHUNK_SIZE:
        assert kappa.sizes == eager_sizes
        assert got == eager
    else:
        assert max(kappa.sizes) == DEFAULT_GL_CHUNK_SIZE
        assert sum(kappa.sizes) == sum(eager_sizes)
        assert len(kappa.sizes) > len(eager_sizes)
        assert got == pytest.approx(eager, rel=1e-14, abs=0.0)


def test_explicit_bound_covering_the_grid_is_the_eager_grid():
    """A bound of at least ``n_gauss**d`` takes the eager path rather than
    the block generator, so it cannot change a single bit."""
    kappa = RecordingConstantKappa(K_RAW.copy())
    exp, props = _cumulant(kappa, gamma=[0.7, 1.6], vectorized=True)
    eager = _eval3(exp, props, None, n_gauss=5).total
    for bound in (125, 126, 10**9):
        assert _eval3(exp, props, bound, n_gauss=5).total == eager


def _gl_entry_points():
    import sft_wick.evaluate as ev
    from sft_wick.workflow.expansion import Expansion

    return {
        "integrate_moment": ev.integrate_moment,
        "_integrate_moment_dispatch": ev._integrate_moment_dispatch,
        "integrate_diagrams": ev.integrate_diagrams,
        "_integrate_diagrams_dispatch": ev._integrate_diagrams_dispatch,
        "_eval_single_diagram": ev._eval_single_diagram,
        "integrate_moment_gauss_legendre": (
            ev.DiagramIntegrand.integrate_moment_gauss_legendre
        ),
        "Expansion.evaluate": Expansion.evaluate,
        "Expansion.sweep": Expansion.sweep,
    }


def test_every_GL_entry_point_and_the_sweep_config_share_the_default_bound():
    import inspect

    from sft_wick.workflow.config import SweepConfig

    defaults = {
        name: inspect.signature(fn).parameters["gl_chunk_size"].default
        for name, fn in _gl_entry_points().items()
    }
    defaults["SweepConfig"] = SweepConfig.__dataclass_fields__["gl_chunk_size"].default
    assert defaults == dict.fromkeys(defaults, DEFAULT_GL_CHUNK_SIZE)


@pytest.mark.parametrize(
    ("n_gauss", "bound", "expected"),
    [
        (16, DEFAULT_GL_CHUNK_SIZE, None),
        (17, DEFAULT_GL_CHUNK_SIZE, DEFAULT_GL_CHUNK_SIZE),
        (5, 125, None),
        (5, 124, 124),
    ],
)
def test_block_generator_gets_the_eager_grid_when_one_block_covers_it(
    monkeypatch, n_gauss, bound, expected
):
    """Three time variables: ``n_gauss**3 <= bound`` must reach the block
    generator as the eager grid (``chunk_size=None``)."""
    import sft_wick.evaluate as ev

    seen = []
    real = ev._gl_tensor_blocks

    def spy(nodes, weights, n_dimensions, chunk_size):
        seen.append((n_dimensions, chunk_size))
        return real(nodes, weights, n_dimensions, chunk_size)

    monkeypatch.setattr(ev, "_gl_tensor_blocks", spy)
    exp, props = _cumulant(K_RAW.copy(), gamma=[0.7, 1.6])
    _eval3(exp, props, bound, n_gauss=n_gauss)
    assert seen and set(seen) == {(3, expected)}


def test_override_can_select_the_eager_grid_on_a_file_without_the_key(tmp_path):
    import copy

    path = tmp_path / "plain.yaml"
    path.write_text(yaml.safe_dump(copy.deepcopy(_YAML_BASE)))
    cfg = load_workflow_config(path, overrides={"sweep.gl_chunk_size": None})
    assert cfg.sweep.gl_chunk_size is None
    cfg = load_workflow_config(path, overrides={"sweep.gl_chunk_size": 512})
    assert cfg.sweep.gl_chunk_size == 512
    with pytest.raises(KeyError, match="gl_chunk_sise"):
        load_workflow_config(path, overrides={"sweep.gl_chunk_sise": None})
    with pytest.raises(KeyError):
        load_workflow_config(path, overrides={"propagators.gl_chunk_size": None})

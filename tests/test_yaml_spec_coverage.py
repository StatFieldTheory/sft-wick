r"""What the YAML layer can express, against the L1 specs it lowers to.

Four L1 specs had no YAML spelling: a :class:`CustomKernel` on any of the
three kernel axes (demo 3's spatial envelope had to be declared through the
general ``callable_module`` hatch, with a closed-form C alongside), a
matrix-valued :class:`ExplicitR` (refused with "set iso_R: true"), and a
matrix :class:`ConstantImpulse` (accepted, never checked, and undocumented).
Each is exercised here twice: once as YAML and once as the equivalent L1
``System``, which must give the same numbers to the last bit, and once
against a reference that shares no code with the package:

* a two-exponential temporal kernel: the defining double integral of C by
  Gauss-Legendre on the two triangles the kernel's cusp cuts the square
  into (numpy; pinned against scipy's adaptive rule);
* demo 3's spatial envelope: the Campbell closed form ``K_R`` of
  ``examples/demo3/shot_noise.py``, which is exact at ``F = 0``;
* a dense (non-normal) drift: ``C(T, T) = ∫ e^{A(T-s)} S e^{A'(T-s)} ds``
  by ``scipy.integrate.quad``, and the 3-point function
  ``K_ijk M_ai M_bj M_ck`` with ``M = A^{-1}(e^{A Δ} - I)``;
* a matrix white-noise amplitude: the same quadrature for the κ² part plus
  ``S_ab (1 - e^{-(γ_a+γ_b)Δ}) / (γ_a + γ_b)`` for the white part.

The rest of the file is input validation: every refusal below used to be a
silently ignored key, a silently wrong tensor, or an obscure failure much
later.
"""
from __future__ import annotations

import importlib.util
import itertools
import os
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.integrate import dblquad, quad
from scipy.linalg import expm

import sft_wick as sw
from sft_wick.workflow import specs as sp
from sft_wick.workflow.closed_forms import builtin_closed_form_for
from sft_wick.workflow.config import (ConfigError, build_system,
                                      check_before_run, load_workflow_config,
                                      run_workflow)

os.environ.setdefault("SFT_WICK_QUIET_CACHE", "1")

ROOT = Path(__file__).resolve().parents[1]
DEMO3 = ROOT / "examples" / "demo3"
sys.path.insert(0, str(DEMO3))
import shot_noise as sn  # noqa: E402

T_MIN = 0.3
T_FINAL = 1.5
GAMMAS = [0.9, 1.4]            # component-dependent rates
S_MATRIX = [[0.30, 0.12], [0.12, 0.20]]
A_DENSE = [[-1.0, 0.4], [-0.3, -1.6]]   # non-normal: A A' != A' A


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / name
    path.write_text(textwrap.dedent(body))
    return path


def _load(path: Path, attr: str):
    """Import a written module and take one attribute, so an L1 reference
    run uses the very object the YAML run loads."""
    spec = importlib.util.spec_from_file_location(f"_ref_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, attr)


def _run(tmp_path: Path, cfg: dict, name: str = "c.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(cfg))
    _sweep, totals = run_workflow(load_workflow_config(path), progress=False)
    return totals


def _value(totals, comp, **coords) -> float:
    mask = np.ones(len(totals), dtype=bool)
    for col, c in zip("abcd", comp):
        mask &= (totals[col] == c).to_numpy()
    for col, v in coords.items():
        mask &= np.isclose(totals[col].to_numpy(dtype=float), v, atol=1e-12)
    assert mask.sum() == 1, (comp, coords)
    return float(totals.loc[mask, "value"].iloc[0])


def _ou_double_integral(kernel, g_a, g_b, t0=T_MIN, T=T_FINAL,
                        n=80) -> float:
    """``∫∫_{t0}^{T} e^{-g_a (T-s1)} κ_t(s1-s2) e^{-g_b (T-s2)} ds1 ds2``.

    Gauss-Legendre on each of the two triangles that the kernel's cusp at
    ``s1 = s2`` cuts the square into, in numpy.  The package reaches a C
    built from a custom kernel through scipy's adaptive rule with the same
    split, so an adaptive reference here would agree with it bit for bit
    and say nothing; this one is a different rule.
    ``test_YC1_reference_quadrature_is_converged`` pins it against the
    adaptive one.
    """
    x, w = np.polynomial.legendre.leggauss(n)
    s1 = 0.5 * (T - t0) * (x + 1.0) + t0
    w1 = 0.5 * (T - t0) * w
    total = 0.0
    for a, wa in zip(s1, w1):
        for lo, hi in ((t0, a), (a, T)):
            if hi <= lo:
                continue
            s2 = 0.5 * (hi - lo) * (x + 1.0) + lo
            w2 = 0.5 * (hi - lo) * w
            k = np.array([float(kernel(a - v)) for v in s2])
            total += wa * np.exp(-g_a * (T - a)) * float(
                np.sum(w2 * k * np.exp(-g_b * (T - s2))))
    return total


def test_YC1_reference_quadrature_is_converged():
    """The numpy Gauss-Legendre reference above against scipy's adaptive
    rule on the same integral."""
    kernel = sw.ExponentialTemporal(lam=0.25, sigma_t=0.45)

    def f(s2, s1):
        return (np.exp(-GAMMAS[0] * (T_FINAL - s1)) * float(kernel(s1 - s2))
                * np.exp(-GAMMAS[1] * (T_FINAL - s2)))

    adaptive = (dblquad(f, T_MIN, T_FINAL, lambda s1: T_MIN, lambda s1: s1,
                        epsabs=1e-14, epsrel=1e-13)[0]
                + dblquad(f, T_MIN, T_FINAL, lambda s1: s1,
                          lambda s1: T_FINAL, epsabs=1e-14,
                          epsrel=1e-13)[0])
    assert _ou_double_integral(kernel, GAMMAS[0], GAMMAS[1]) == pytest.approx(
        adaptive, rel=1e-11, abs=0.0)


def _base_config(**overrides) -> dict:
    """A small generic 2-point config: distinct rates, t_min != 0, the two
    points apart."""
    cfg = {
        "system": {
            "field": {"name": "phi", "n_components": 2},
            "linear": {"type": "diagonal", "gamma": list(GAMMAS)},
            "t_min": T_MIN,
            "noise": {"kappa2": {
                "type": "separable_translation",
                "temporal": {"type": "exponential", "lam": 0.25,
                             "sigma_t": 0.45},
                "spatial": {"type": "gaussian", "sigma_x": 0.8}}},
        },
        "expand": {"observable": ["phi_a(x)", "phi_b(y)"], "orders": [0]},
        "propagators": {"t_max": T_FINAL, "n_grid_t": 8, "table_rtol": None},
        "sweep": {"positions_grid": {"x": [0.0], "y": [0.45]},
                  "t_final_grid": [T_FINAL],
                  "component_tuples": [[0, 0], [0, 1], [1, 1]],
                  "method": "gauss_legendre", "n_gauss": 4},
    }
    for dotted, value in overrides.items():
        node = cfg
        *path, leaf = dotted.split("__")
        for key in path:
            node = node[key]
        node[leaf] = value
    return cfg


# ---------------------------------------------------------------------------
# YC1 -- a custom temporal kernel
# ---------------------------------------------------------------------------

_TEMPORAL_MODULE = '''
    from dataclasses import dataclass

    import numpy as np


    @dataclass(frozen=True)
    class TwoExponentials:
        """kappa_t(dt) = l1 e^{-|dt|/tau1} + l2 e^{-|dt|/tau2}.

        Not a member of the package's exponential family, so this kernel
        has no YAML spelling other than 'custom'.  A frozen dataclass keeps
        the repr stable, which the caches key on.
        """

        lam1: float
        tau1: float
        lam2: float
        tau2: float

        def __call__(self, dt):
            d = abs(float(dt))
            return (self.lam1 * np.exp(-d / self.tau1)
                    + self.lam2 * np.exp(-d / self.tau2))


    temporal = TwoExponentials(0.35, 0.4, 0.15, 1.3)
'''


def _custom_temporal_config(module: Path) -> dict:
    return _base_config(system__noise__kappa2__temporal={
        "type": "custom", "module": str(module), "attr": "temporal"})


def test_YC1_custom_temporal_kernel_matches_L1_and_quadrature(tmp_path):
    module = _write(tmp_path, "yc_temporal.py", _TEMPORAL_MODULE)
    kernel = _load(module, "temporal")
    totals = _run(tmp_path, _custom_temporal_config(module))

    # Same physics through L1, with the very same kernel object.
    system = sw.System(
        field=sw.FieldSpec("phi", n_components=2),
        linear=sw.DiagonalA(gamma=list(GAMMAS)), t_min=T_MIN,
        noise=sw.GaussianNoise(kappa2=sw.SeparableTranslation(
            temporal=sp.CustomKernel(fn=kernel),
            spatial=sw.GaussianSpatial(sigma_x=0.8))))
    exp = system.expand(("phi_a(x)", "phi_b(y)"), orders=[0])
    props = system.propagators(t_max=T_FINAL, n_grid_t=8, table_rtol=None, progress=False)
    l1 = exp.sweep(props, positions_grid={"x": [0.0], "y": [0.45]},
                   t_final_grid=[T_FINAL],
                   component_tuples=[[0, 0], [0, 1], [1, 1]],
                   method="gauss_legendre", n_gauss=4).totals()
    np.testing.assert_array_equal(totals["value"].to_numpy(),
                                  l1["value"].to_numpy())

    # C_ab(T, T) = delta_ab kappa_x(r) * the double integral of the kernel.
    kappa_x = float(np.exp(-0.45 ** 2 / (2 * 0.8 ** 2)))
    for a in (0, 1):
        ref = kappa_x * _ou_double_integral(kernel, GAMMAS[a], GAMMAS[a])
        assert abs(ref) > 1e-3, "a comparison against ~0 would be vacuous"
        assert _value(totals, (a, a)) == pytest.approx(ref, rel=1e-6,
                                                       abs=0.0)
    assert _value(totals, (0, 1)) == 0.0


def test_YC1_custom_kernel_is_not_the_exponential_family(tmp_path):
    """The check above would pass for any kernel if the two agreed: the
    package's own exponential kernel gives a different C."""
    module = _write(tmp_path, "yc_temporal.py", _TEMPORAL_MODULE)
    kernel = _load(module, "temporal")
    custom = _ou_double_integral(kernel, GAMMAS[0], GAMMAS[0])
    single = _ou_double_integral(sw.ExponentialTemporal(lam=0.5, sigma_t=0.4),
                                 GAMMAS[0], GAMMAS[0])
    assert abs(custom - single) / abs(custom) > 1e-2


# ---------------------------------------------------------------------------
# YC2 -- a custom spatial kernel: demo 3's envelope, level A from YAML
# ---------------------------------------------------------------------------

_ENVELOPE_MODULE = f'''
    import sys

    sys.path.insert(0, {str(DEMO3)!r})

    from shot_noise import PARAMS, Kappa2Spatial, RContractedCoupling

    spatial = Kappa2Spatial(params=PARAMS)
    k3 = RContractedCoupling(m=3, params=PARAMS)
'''

_DEMO3_POS = {"x": 0.0, "y": 0.7, "z": -0.4}
_DEMO3_T = 2.5


def _demo3_config(module: Path, triples) -> dict:
    p = sn.PARAMS
    return {
        "system": {
            "field": {"name": "phi", "n_components": p.n_components},
            "linear": {"type": "diagonal", "gamma": [p.gamma] * 2},
            "nonlocal_vertices": [{
                "name": "K3", "order": 3, "coupling_module": str(module),
                "coupling_attr": "k3", "coupling_vectorized": True,
                "already_R_contracted": True}],
            "noise": {"kappa2": {
                "type": "separable_translation",
                "temporal": {"type": "exponential",
                             "lam": float(sn.kappa2_lam(p)),
                             "sigma_t": p.sigma_t},
                "spatial": {"type": "custom", "module": str(module),
                            "attr": "spatial"}}},
        },
        "expand": {"observable": ["phi_a(x)", "phi_b(y)", "phi_c(z)"],
                   "orders": [1]},
        "propagators": {"t_max": 4.0, "n_grid_t": 20,
                        "c_closed_form": "auto",
                        "c_closed_form_only": True},
        "sweep": {"positions_grid": {k: [v] for k, v in _DEMO3_POS.items()},
                  "t_final_grid": [_DEMO3_T],
                  "component_tuples": [list(t) for t in triples],
                  "method": "gauss_legendre", "n_gauss": 8},
    }


def test_YC2_custom_spatial_kernel_runs_demo3_level_a_from_yaml(tmp_path):
    """Demo 3's envelope is ``σ_x (1 + r/σ_x) e^{-r/σ_x}``, neither
    exponential nor Gaussian; its configs had to declare κ² through the
    general callable hatch and supply C in closed form.  As a
    ``SeparableTranslation`` with a custom spatial kernel the built-in
    closed form applies, so no quadrature runs."""
    module = _write(tmp_path, "yc_envelope.py", _ENVELOPE_MODULE)
    triples = [(0, 0, 0), (1, 1, 1), (0, 1, 1)]
    cfg = _demo3_config(module, triples)
    system = build_system(load_workflow_config(
        _write(tmp_path, "probe.yaml", yaml.safe_dump(cfg))).system)
    assert builtin_closed_form_for(system) is not None

    totals = _run(tmp_path, cfg)
    xs = np.array([_DEMO3_POS[k] for k in "xyz"])
    ref = float(sn.K_R(xs, np.full(3, _DEMO3_T), sn.PARAMS)[0])
    assert abs(ref) > 1e-3, "a comparison against ~0 would be vacuous"
    for comp in [(0, 0, 0), (1, 1, 1)]:
        got = _value(totals, comp)
        assert got == pytest.approx(ref, rel=1e-12, abs=0.0), comp
    # The cumulant is delta_{abc}, so a mixed triple vanishes identically.
    assert _value(totals, (0, 1, 1)) == 0.0

    # The same system through L1.
    import system as demo3_system  # noqa: PLC0415 -- examples/demo3
    l1_system = demo3_system.make_system(sn.PARAMS, cumulants=(3,))
    exp = l1_system.expand(("phi_a(x)", "phi_b(y)", "phi_c(z)"), orders=[1])
    props = l1_system.propagators(t_max=4.0, n_grid_t=20,
                                  c_closed_form="auto",
                                  c_closed_form_only=True, progress=False)
    l1 = exp.sweep(props, positions_grid={k: [v] for k, v in
                                          _DEMO3_POS.items()},
                   t_final_grid=[_DEMO3_T],
                   component_tuples=[list(t) for t in triples],
                   method="gauss_legendre", n_gauss=8).totals()
    np.testing.assert_array_equal(totals["value"].to_numpy(),
                                  l1["value"].to_numpy())


# ---------------------------------------------------------------------------
# YC3 -- a custom angular kernel
# ---------------------------------------------------------------------------

_ANGULAR_MODULE = '''
    from dataclasses import dataclass


    @dataclass(frozen=True)
    class LegendreSum:
        """C_0 + C_1 P_1 + C_2 P_2, written out."""

        c0: float
        c1: float
        c2: float

        def __call__(self, cos_theta):
            x = float(cos_theta)
            return self.c0 + self.c1 * x + self.c2 * 0.5 * (3.0 * x * x - 1.0)


    angular = LegendreSum(1.0, 0.4, 0.25)
'''

_DIRECTIONS = {"x": [[1.0, 0.0]], "y": [[0.6, 0.8]]}


def _rotation_config(angular: dict) -> dict:
    cfg = _base_config()
    cfg["system"]["noise"]["kappa2"] = {
        "type": "separable_rotation",
        "temporal": {"type": "exponential", "lam": 0.25, "sigma_t": 0.45},
        "angular": angular}
    cfg["sweep"]["positions_grid"] = _DIRECTIONS
    cfg["sweep"]["component_tuples"] = [[0, 0], [1, 1]]
    return cfg


def test_YC3_custom_angular_kernel_matches_legendre_and_L1(tmp_path):
    module = _write(tmp_path, "yc_angular.py", _ANGULAR_MODULE)
    kernel = _load(module, "angular")
    custom = _run(tmp_path, _rotation_config(
        {"type": "custom", "module": str(module), "attr": "angular"}))
    legendre = _run(tmp_path, _rotation_config(
        {"type": "legendre", "coeffs": [1.0, 0.4, 0.25]}), name="leg.yaml")
    np.testing.assert_allclose(custom["value"].to_numpy(),
                               legendre["value"].to_numpy(), rtol=1e-6)

    system = sw.System(
        field=sw.FieldSpec("phi", n_components=2),
        linear=sw.DiagonalA(gamma=list(GAMMAS)), t_min=T_MIN,
        noise=sw.GaussianNoise(kappa2=sw.SeparableRotation(
            temporal=sw.ExponentialTemporal(lam=0.25, sigma_t=0.45),
            angular=sp.CustomKernel(fn=kernel))))
    exp = system.expand(("phi_a(x)", "phi_b(y)"), orders=[0])
    props = system.propagators(t_max=T_FINAL, n_grid_t=8, table_rtol=None, progress=False)
    l1 = exp.sweep(props, positions_grid=_DIRECTIONS,
                   t_final_grid=[T_FINAL], component_tuples=[[0, 0], [1, 1]],
                   method="gauss_legendre", n_gauss=4).totals()
    np.testing.assert_array_equal(custom["value"].to_numpy(),
                                  l1["value"].to_numpy())


# ---------------------------------------------------------------------------
# YC4 -- a matrix-valued explicit R
# ---------------------------------------------------------------------------

_DENSE_R_MODULE = f'''
    from dataclasses import dataclass

    import numpy as np
    from scipy.linalg import expm, solve_continuous_lyapunov

    A = np.array({A_DENSE!r})
    S = np.array({S_MATRIX!r})
    T_MIN = {T_MIN!r}
    X = solve_continuous_lyapunov(A, -S)


    @dataclass(frozen=True)
    class DenseR:
        """R(t1, t2) = Theta(t1 - t2) exp(A (t1 - t2)), a dense matrix."""

        def __call__(self, t1, t2):
            if t1 < t2:
                return np.zeros(A.shape)
            return expm(A * (float(t1) - float(t2)))


    @dataclass(frozen=True)
    class LyapunovC:
        """C of the white noise S: C(t, t) = X - e^{{A d}} X e^{{A' d}} with
        A X + X A' = -S and d = t - T_MIN, continued to t1 != t2 by
        C(t1, t2) = e^{{A (t1-m)}} C(m, m) e^{{A' (t2-m)}}, m = min(t1, t2)."""

        def __call__(self, n1, t1, n2, t2):
            t1, t2 = float(t1), float(t2)
            m = max(min(t1, t2), T_MIN)
            d = m - T_MIN
            Cm = X - expm(A * d) @ X @ expm(A.T * d)
            return expm(A * (t1 - m)) @ Cm @ expm(A.T * (t2 - m))


    R_time = DenseR()
    C_fn = LyapunovC()
'''

_SCALAR_R_MODULE = '''
    import numpy as np


    def R_time(t1, t2):
        return 0.0 if t1 < t2 else float(np.exp(-(t1 - t2)))
'''


def _dense_config(module: Path) -> dict:
    cfg = _base_config()
    cfg["system"]["linear"] = {"type": "explicit", "iso_R": False,
                               "R_time_module": str(module)}
    cfg["system"]["noise"] = {
        "kappa2": {"type": "separable_translation",
                   "temporal": {"type": "exponential", "lam": 0.0,
                                "sigma_t": 1.0},
                   "spatial": {"type": "exponential", "sigma_x": 1.0}},
        "sigma2": {"type": "constant", "amplitude": S_MATRIX}}
    cfg["expand"]["diag_R"] = False
    cfg["propagators"] = {"t_max": T_FINAL, "n_grid_t": 8,
                          "c_closed_form_module": str(module),
                          "c_closed_form_attr": "C_fn",
                          "c_closed_form_only": True, "diag_C": False}
    cfg["sweep"]["method"] = "nquad"
    cfg["sweep"].pop("n_gauss")
    return cfg


def _white_noise_C(T=T_FINAL, A=None) -> np.ndarray:
    """``∫_{T_MIN}^{T} e^{A(T-s)} S e^{A'(T-s)} ds`` by adaptive quadrature
    (no Lyapunov identity, no package code)."""
    A = np.asarray(A_DENSE if A is None else A, float)
    S = np.asarray(S_MATRIX, float)
    out = np.zeros((2, 2))
    for a, b in itertools.product(range(2), repeat=2):
        out[a, b] = quad(
            lambda s: (expm(A * (T - s)) @ S @ expm(A.T * (T - s)))[a, b],
            T_MIN, T, epsabs=1e-13, epsrel=1e-13)[0]
    return out


def test_YC4_matrix_explicit_R_matches_L1_and_quadrature(tmp_path):
    """A dense drift used to be refused by the YAML layer ("currently
    supports only scalar R_time callables")."""
    module = _write(tmp_path, "yc_dense_r.py", _DENSE_R_MODULE)
    totals = _run(tmp_path, _dense_config(module))
    ref = _white_noise_C()
    for a, b in itertools.product(range(2), repeat=2):
        if (a, b) == (1, 0):
            continue                     # not in the config's tuples
        assert _value(totals, (a, b)) == pytest.approx(ref[a, b], rel=1e-9,
                                                       abs=0.0), (a, b)
    # The off-diagonal entries of A matter: dropping them moves C.
    diagonal_only = _white_noise_C(A=np.diag(np.diag(A_DENSE)))
    assert np.max(np.abs(diagonal_only - ref) / np.abs(ref)) > 1e-2, (
        "a diagonal drift would give the same C, so this is not a test of "
        "the matrix R")

    system = sw.System(
        field=sw.FieldSpec("phi", n_components=2),
        linear=sw.ExplicitR(R_time=_load(module, "R_time"), iso_R=False),
        t_min=T_MIN,
        noise=sw.GaussianNoise(
            kappa2=sw.SeparableTranslation(
                temporal=sw.ExponentialTemporal(lam=0.0, sigma_t=1.0),
                spatial=sw.ExponentialSpatial(sigma_x=1.0)),
            sigma2=sw.ConstantImpulse(np.asarray(S_MATRIX, float))))
    exp = system.expand(("phi_a(x)", "phi_b(y)"), orders=[0], diag_R=False,
                        diag_C=False)
    props = system.propagators(t_max=T_FINAL, n_grid_t=8,
                               c_closed_form=_load(module, "C_fn"),
                               c_closed_form_only=True, diag_C=False,
                               progress=False)
    l1 = exp.sweep(props, positions_grid={"x": [0.0], "y": [0.45]},
                   t_final_grid=[T_FINAL],
                   component_tuples=[[0, 0], [0, 1], [1, 1]],
                   method="nquad").totals()
    np.testing.assert_array_equal(totals["value"].to_numpy(),
                                  l1["value"].to_numpy())


def test_YC4_matrix_explicit_R_three_point_function(tmp_path):
    """The 3-point function of a static symmetric κ³ under the dense R:
    ``K_ijk M_ai M_bj M_ck`` with ``M = A^{-1}(e^{A d} - I)``."""
    module = _write(tmp_path, "yc_dense_r.py", _DENSE_R_MODULE)
    rng = np.random.default_rng(11)
    K = rng.normal(size=(2, 2, 2))
    K = sum(np.transpose(K, s) for s in itertools.permutations(range(3))) / 6
    triples = [(0, 1, 1), (1, 0, 0), (1, 1, 1)]
    cfg = _dense_config(module)
    cfg["system"]["nonlocal_vertices"] = [
        {"name": "K", "order": 3, "coupling": K.tolist()}]
    cfg["expand"]["observable"] = ["phi_a(x)", "phi_b(y)", "phi_c(z)"]
    cfg["expand"]["orders"] = [1]
    cfg["sweep"]["positions_grid"] = {"x": [0.0], "y": [0.45], "z": [-0.3]}
    cfg["sweep"]["component_tuples"] = [list(t) for t in triples]
    totals = _run(tmp_path, cfg)

    A = np.asarray(A_DENSE, float)
    M = np.linalg.solve(A, expm(A * (T_FINAL - T_MIN)) - np.eye(2))
    ref = np.einsum("ijk,ai,bj,ck->abc", K, M, M, M)
    for comp in triples:
        assert _value(totals, comp) == pytest.approx(ref[comp], rel=1e-9,
                                                     abs=0.0), comp


@pytest.mark.parametrize("module_src,iso_R,match", [
    (_SCALAR_R_MODULE, False, r"has shape \(\), but iso_R: false"),
    (_DENSE_R_MODULE, True, r"has shape \(2, 2\), but iso_R: true"),
])
def test_YC4_explicit_R_is_probed_for_shape(
        tmp_path, module_src, iso_R, match):
    module = _write(tmp_path, "yc_probe_r.py", module_src)
    cfg = _base_config()
    cfg["system"]["linear"] = {"type": "explicit", "iso_R": iso_R,
                               "R_time_module": str(module)}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=match):
        load_workflow_config(path)


# ---------------------------------------------------------------------------
# YC5 -- a matrix white-noise amplitude
# ---------------------------------------------------------------------------

def _sigma2_config(amplitude) -> dict:
    cfg = _base_config()
    cfg["system"]["noise"]["sigma2"] = {"type": "constant",
                                        "amplitude": amplitude}
    cfg["propagators"].update({"c_closed_form": "auto",
                               "c_closed_form_only": True, "diag_C": False})
    return cfg


def test_YC5_matrix_constant_impulse_matches_L1_and_the_closed_forms(tmp_path):
    totals = _run(tmp_path, _sigma2_config(S_MATRIX))

    kernel = sw.ExponentialTemporal(lam=0.25, sigma_t=0.45)
    kappa_x = float(np.exp(-0.45 ** 2 / (2 * 0.8 ** 2)))
    S = np.asarray(S_MATRIX, float)
    for a, b in [(0, 0), (0, 1), (1, 1)]:
        white = S[a, b] * (1.0 - np.exp(-(GAMMAS[a] + GAMMAS[b])
                                        * (T_FINAL - T_MIN))) / (
            GAMMAS[a] + GAMMAS[b])
        coloured = (kappa_x * _ou_double_integral(kernel, GAMMAS[a], GAMMAS[b])
                    if a == b else 0.0)
        assert _value(totals, (a, b)) == pytest.approx(white + coloured,
                                                       rel=1e-9, abs=0.0)
    # The off-diagonal entry is carried by sigma2 alone: a diagonal
    # amplitude would leave it 0.
    assert abs(_value(totals, (0, 1))) > 1e-3

    system = sw.System(
        field=sw.FieldSpec("phi", n_components=2),
        linear=sw.DiagonalA(gamma=list(GAMMAS)), t_min=T_MIN,
        noise=sw.GaussianNoise(
            kappa2=sw.SeparableTranslation(
                temporal=kernel, spatial=sw.GaussianSpatial(sigma_x=0.8)),
            sigma2=sw.ConstantImpulse(np.asarray(S_MATRIX, float))))
    exp = system.expand(("phi_a(x)", "phi_b(y)"), orders=[0], diag_C=False)
    props = system.propagators(t_max=T_FINAL, n_grid_t=8,
                               c_closed_form="auto", c_closed_form_only=True,
                               diag_C=False, progress=False)
    l1 = exp.sweep(props, positions_grid={"x": [0.0], "y": [0.45]},
                   t_final_grid=[T_FINAL],
                   component_tuples=[[0, 0], [0, 1], [1, 1]],
                   method="gauss_legendre", n_gauss=4).totals()
    np.testing.assert_array_equal(totals["value"].to_numpy(),
                                  l1["value"].to_numpy())


@pytest.mark.parametrize("amplitude,match", [
    ([0.3, 0.2], r"shape \(2,\)"),
    ([[0.3, 0.1, 0.0], [0.1, 0.2, 0.0], [0.0, 0.0, 0.1]], r"shape \(3, 3\)"),
    ([[0.30, 0.12], [0.05, 0.20]], "symmetric"),
    ([[0.30, float("inf")], [float("inf"), 0.20]], "non-finite"),
    ("0.3x", "must be a number"),
])
def test_YC5_bad_amplitude_is_refused(tmp_path, amplitude, match):
    with pytest.raises(ValueError, match=match):
        _run(tmp_path, _sigma2_config(amplitude))


def test_YC5_constant_sigma2_requires_an_amplitude(tmp_path):
    cfg = _base_config()
    cfg["system"]["noise"]["sigma2"] = {"type": "constant"}
    with pytest.raises(ValueError, match="requires 'amplitude'"):
        _run(tmp_path, cfg)


def test_YC5_scalar_amplitude_still_works(tmp_path):
    """The isotropic spelling is unchanged: amplitude * I_N."""
    totals = _run(tmp_path, _sigma2_config(0.2))
    S = 0.2 * np.eye(2)
    kernel = sw.ExponentialTemporal(lam=0.25, sigma_t=0.45)
    kappa_x = float(np.exp(-0.45 ** 2 / (2 * 0.8 ** 2)))
    for a in (0, 1):
        white = S[a, a] * (1.0 - np.exp(-2 * GAMMAS[a] * (T_FINAL - T_MIN))
                           ) / (2 * GAMMAS[a])
        coloured = kappa_x * _ou_double_integral(kernel, GAMMAS[a], GAMMAS[a])
        assert _value(totals, (a, a)) == pytest.approx(white + coloured,
                                                       rel=1e-9, abs=0.0)
    assert _value(totals, (0, 1)) == 0.0


# ---------------------------------------------------------------------------
# YC6 -- vertex blocks
# ---------------------------------------------------------------------------

_F_TENSOR = [[[0.0, 0.0], [0.0, 0.7]], [[0.0, -0.4], [-0.4, 0.0]]]


def _vertex_config(vertices=None, nonlocal_vertices=None) -> dict:
    cfg = _base_config()
    if vertices is not None:
        cfg["system"]["vertices"] = vertices
    if nonlocal_vertices is not None:
        cfg["system"]["nonlocal_vertices"] = nonlocal_vertices
    return cfg


@pytest.mark.parametrize("vertices,nonlocal_vertices,match", [
    ([{"coupling": _F_TENSOR}], None, "'name'"),
    ([{"name": "F"}], None, "exactly one of"),
    ([{"name": "F", "coupling": _F_TENSOR, "coupling_path": "f.npy"}], None,
     "exactly one of"),
    ([{"name": "F", "coupling": _F_TENSOR, "coupling_attr": "fn"}], None,
     "coupling_attr"),
    ([{"name": "F", "coupling": _F_TENSOR}],
     [{"name": "F", "order": 3, "coupling": np.zeros((2, 2, 2)).tolist()}],
     "used more than once"),
    (None, [{"name": "K", "coupling": np.zeros((2, 2, 2)).tolist()}],
     "'order'"),
    (None, [{"name": "K", "order": 0,
             "coupling": np.zeros((2, 2, 2)).tolist()}],
     r"\.order: must be at least 1; got 0"),
    (None, [{"name": "K", "order": 3,
             "coupling": np.zeros((2, 2)).tolist()}], r"shape \(2, 2\)"),
    ([{"name": "F", "coupling": np.zeros((3, 3, 3)).tolist()}], None,
     r"shape \(3, 3, 3\)"),
    ([{"name": "F", "coupling": _F_TENSOR, "already_R_contracted": True}],
     None, "unknown key"),
    ([{"name": "F", "coupling": _F_TENSOR, "coupling_vectorised": True}],
     None, "unknown key"),
    (None, [{"name": "K", "order": 3, "coupling_vectorized": True,
             "coupling": np.zeros((2, 2, 2)).tolist()}],
     "applies to a callable coupling"),
    (None, [{"name": "K", "order": 3, "already_R_contracted": "maybe",
             "coupling": np.zeros((2, 2, 2)).tolist()}],
     "must be true or false"),
])
def test_YC6_bad_vertex_block_is_refused(tmp_path, vertices,
                                         nonlocal_vertices, match):
    cfg = _vertex_config(vertices, nonlocal_vertices)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=match):
        load_workflow_config(path)


def test_YC6_quoted_false_is_read_as_false(tmp_path):
    """``bool("false")`` is True, so a quoted flag used to switch the
    R-contracted interpretation on and change the value."""
    cfg = _vertex_config(None, [{
        "name": "K", "order": 3, "coupling": np.zeros((2, 2, 2)).tolist(),
        "already_R_contracted": "false", "equal_time": "no"}])
    system = build_system(load_workflow_config(
        _write(tmp_path, "c.yaml", yaml.safe_dump(cfg))).system)
    vertex = system.nonlocal_vertices[0]
    assert vertex.already_R_contracted is False
    assert vertex.equal_time is False


def test_YC6_every_vertex_field_is_reachable_from_yaml(tmp_path):
    """The vertex blocks forward every dataclass field of the spec, so no
    field of LocalVertex / NonLocalVertex is out of reach."""
    import dataclasses

    cfg = _vertex_config(
        [{"name": "F", "coupling": _F_TENSOR}],
        [{"name": "K", "order": 3, "coupling": np.zeros((2, 2, 2)).tolist(),
          "equal_time": True}])
    system = build_system(load_workflow_config(
        _write(tmp_path, "c.yaml", yaml.safe_dump(cfg))).system)
    assert system.nonlocal_vertices[0].equal_time is True
    from sft_wick.workflow.config import _vertex_keys
    for cls in (sp.LocalVertex, sp.NonLocalVertex):
        assert {f.name for f in dataclasses.fields(cls)} <= _vertex_keys(cls)


# ---------------------------------------------------------------------------
# YC7 -- kernel blocks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("temporal,match", [
    ({"type": "exponential", "lam": 0.2, "sigma_x": 1.0}, "unknown key"),
    ({"type": "exponential", "lam": 0.2}, r"requires \['sigma_t'\]"),
    ({"type": "exponential", "lam": 0.2, "sigma_t": 0.0}, "must be positive"),
    ({"type": "exponential", "lam": "x", "sigma_t": 0.4}, "must be a number"),
    ({"type": "ornstein"}, "unsupported time-kernel type"),
    ({"type": "custom", "attr": "temporal"}, "requires 'module"),
])
def test_YC7_bad_kernel_block_is_refused(tmp_path, temporal, match):
    cfg = _base_config(system__noise__kappa2__temporal=temporal)
    with pytest.raises(ValueError, match=match):
        _run(tmp_path, cfg)


def test_YC7_scientific_notation_without_a_dot_is_read_as_a_number(tmp_path):
    """PyYAML reads ``1e-3`` as a string; it used to reach the kernel and
    fail inside the C quadrature."""
    cfg = _base_config()
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg).replace("lam: 0.25", "lam: 1e-3"))
    system = build_system(load_workflow_config(path).system)
    assert float(system.noise.kappa2.temporal.lam) == pytest.approx(1e-3)


def test_YC7_unsupported_type_names_the_custom_escape(tmp_path):
    cfg = _base_config(system__noise__kappa2__spatial={"type": "lorentzian",
                                                       "sigma_x": 1.0})
    with pytest.raises(ValueError, match="custom"):
        _run(tmp_path, cfg)


# ---------------------------------------------------------------------------
# YC8 / YC9 -- overrides into lists, and an unseeded sweep
# ---------------------------------------------------------------------------

def test_YC8_override_reaches_a_list_entry(tmp_path):
    cfg = _base_config()
    cfg["output"] = [{"type": "table", "format": "csv", "path": "out.csv"},
                     {"type": "npz", "path": "out.npz"}]
    cfg["system"]["vertices"] = [{"name": "F", "coupling": _F_TENSOR}]
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    loaded = load_workflow_config(path, overrides={
        "output[0].path": "patched.csv",
        "system.vertices[0].name": "G",
        "system.linear.gamma": 1.25,
    })
    assert loaded.output[0].path == "patched.csv"
    assert loaded.system.vertices[0]["name"] == "G"
    assert loaded.system.linear["gamma"] == [1.25]


@pytest.mark.parametrize("key,match", [
    ("output[2].path", r"^output\[2\]: output has 1 entry"),
    ("output[0].missing", r"^output\[0\]\.missing: unknown key"),
    ("system[0].linear", r"^system\[0\]: system is a mapping, not a list"),
])
def test_YC8_override_of_a_missing_entry_raises(tmp_path, key, match):
    """A list entry the file lacks, a key no block reads and an index into
    a mapping raise a KeyError (a ConfigError since the schema)."""
    cfg = _base_config()
    cfg["output"] = [{"type": "table", "format": "csv", "path": "out.csv"}]
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(KeyError, match=match):
        load_workflow_config(path, overrides={key: "x"})


def test_YC9_seed_null_runs_unseeded(tmp_path):
    cfg = _base_config()
    cfg["sweep"].update({"method": "qmc_vectorized", "n_samples": 64,
                         "seed": None})
    cfg["sweep"].pop("n_gauss")
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    loaded = load_workflow_config(path)
    assert loaded.sweep.seed is None
    _sweep, totals = run_workflow(loaded, progress=False)
    assert np.all(np.isfinite(totals["value"].to_numpy()))


# ---------------------------------------------------------------------------
# YC10 -- the sweep block refuses a key it does not read
# ---------------------------------------------------------------------------

#: A value for every optional sweep key, each different from the
#: SweepConfig default, so a key that is accepted but not read shows up.
_SWEEP_VALUES = {
    "orders": [0],
    "vertex_types": ["F"],
    "integrate_over": "all",
    "method": "qmc_scalar",
    "n_samples": 96,
    "qmc_replicas": 3,
    "qmc_heavy_tail": True,
    "seed": 5,
    "n_jobs": 2,
    "executor": "threads",
    "n_gauss": 6,
    "external_times_grid": {"x": [1.1], "y": [0.9]},
    "reuse_integrands": True,
    "gl_chunk_size": 777,
    "qmc_coupling_chunk_size": 33,
    "propagator_cache_bytes": 1 << 20,
    "propagator_cache_contract": "fixed_model",
    "contraction_backend": "einsum",
    "contraction_max_bytes": 12345,
}


@pytest.mark.parametrize("typo,value", [
    ("integrate_ovr", "all"),
    ("n_gaus", 24),
    ("gl_chunk_sise", None),
    ("contraction_backnd", "einsum"),
    ("external_time_grid", {"x": [1.1], "y": [0.9]}),
    ("seeds", 7),
])
def test_YC10_misspelt_sweep_key_is_refused(tmp_path, typo, value):
    """Every sweep key was read with a default, so ``integrate_ovr: all``
    computed the fixed-time observable in place of the time-integrated
    one, and ``n_gaus: 24`` ran the default 8 nodes, without an error."""
    cfg = _base_config()
    cfg["sweep"][typo] = value
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    match = rf"^sweep\.{typo}: unknown key"
    with pytest.raises(ValueError, match=match):
        load_workflow_config(path)
    # The override path checks that a key exists, which a misspelt key in
    # the file satisfies; the parser refuses it all the same.
    with pytest.raises(ValueError, match=match):
        load_workflow_config(path, overrides={f"sweep.{typo}": value})


def test_YC10_every_sweep_key_is_accepted_and_read(tmp_path):
    """The allowed set is the SweepConfig fields plus the YAML-only name
    ``component_tuples``, and each optional key reaches its field."""
    import dataclasses

    from sft_wick.workflow.config import _SWEEP_KEYS, SweepConfig

    fields = {f.name for f in dataclasses.fields(SweepConfig)}
    assert _SWEEP_KEYS == fields | {"component_tuples"}
    required = {"positions_grid", "t_final_grid", "component_tuples",
                "component_pairs"}
    from sft_wick.workflow import ExternalFunctional, TimeWeight

    fixed_gl = {"method": "gauss_legendre", "n_gauss": 6, "gl_error": True}
    auto_gl = {"method": "gauss_legendre", "n_gauss": "auto", "gl_tol": 1e-5}
    # Its own set: functionals refuses integrate_over and the threads executor.
    functionals = {"functionals": {"x": {"time_weight": {"support": [0.4, 1.2]}}}}
    loaded_functionals = {
        "x": ExternalFunctional(time_weight=TimeWeight(support=(0.4, 1.2)))}
    sets = (_SWEEP_VALUES, fixed_gl, auto_gl, functionals)
    assert set().union(*sets) == _SWEEP_KEYS - required

    path = tmp_path / "c.yaml"
    default = SweepConfig(positions_grid={}, t_final_grid=[],
                          component_pairs=[])
    for values in sets:
        cfg = _base_config()
        cfg["sweep"]["component_pairs"] = cfg["sweep"].pop("component_tuples")
        cfg["sweep"].update(values)
        path.write_text(yaml.safe_dump(cfg))
        loaded = load_workflow_config(path).sweep
        assert loaded.component_tuples == [(0, 0), (0, 1), (1, 1)]
        for key, value in values.items():
            assert getattr(default, key) != value, key
            expected = loaded_functionals if key == "functionals" else value
            assert getattr(loaded, key) == expected, key


# ---------------------------------------------------------------------------
# YC11 -- every other block refuses a key it does not read
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("block,typo,where", [
    pytest.param((), "swep", "", id="swep"),
    pytest.param(("system",), "t_minn", r"system\.", id="t_minn"),
    pytest.param(("system",), "local_vertices", r"system\.",
                 id="local_vertices"),
    pytest.param(("system", "field"), "n_component", r"system\.field\.",
                 id="n_component"),
    pytest.param(("system", "noise"), "sigma_2", r"system\.noise\.",
                 id="sigma_2"),
    pytest.param(("expand",), "ordrs", r"expand\.", id="ordrs"),
    pytest.param(("expand",), "diag_c", r"expand\.", id="diag_c"),
    pytest.param(("expand",), "ito", r"expand\.", id="ito"),
    pytest.param(("propagators",), "n_grid_tt", r"propagators\.",
                 id="n_grid_tt"),
    pytest.param(("propagators",), "c_methd", r"propagators\.", id="c_methd"),
    pytest.param(("output", 0), "fromat", r"output\[0\]\.", id="fromat"),
])
def test_YC11_misspelt_key_is_refused_in_every_block(tmp_path, block, typo,
                                                     where):
    """A misspelt key in these blocks used to load and its default was
    used: ``t_minn`` integrated from 0, ``local_vertices`` dropped every
    vertex, ``diag_c: false`` kept the diagonal simplification, ``sigma_2``
    dropped the white noise."""
    cfg = _base_config()
    cfg["output"] = [{"type": "table", "format": "csv", "path": "o.csv"}]
    node = cfg
    for key in block:
        node = node[key]
    node[typo] = 0.5
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=rf"^{where}{typo}: unknown key"):
        load_workflow_config(path)


def test_YC11_allowed_keys_are_the_config_fields():
    """expand, propagators and output entries map one-for-one onto their
    config dataclasses.  The allowed sets are written out, so a field added
    to a dataclass fails here until the parser reads it and its set holds
    it."""
    import dataclasses

    from sft_wick.workflow import config as cf

    for keys, cls in ((cf._EXPAND_KEYS, cf.ExpandConfig),
                      (cf._PROPAGATORS_KEYS, cf.PropagatorsConfig),
                      (cf._OUTPUT_KEYS, cf.OutputConfig)):
        assert keys == {f.name for f in dataclasses.fields(cls)}, cls


#: Keys the annotated example gives only as a commented line, because each
#: excludes a key the example sets (``dt`` excludes ``n_grid_t``,
#: ``component_pairs`` is the older name of ``component_tuples``, and
#: ``functionals`` with read-outs excludes ``component_tuples``).
_EXAMPLE_ALTERNATES = {
    ("system",): {"cumulants"},
    ("propagators",): {"dt"},
    ("sweep",): {"component_pairs", "functionals"},
}


def test_YC11_the_reference_example_uses_only_accepted_keys(tmp_path):
    """The annotated example in the user guide lists every key the parser
    reads, each with a value the parser accepts: it must load, each key must
    be one its block accepts, and every accepted key must appear.  It used
    to omit ``expand.target`` and the four lookup and contraction keys of
    ``sweep``."""
    import re

    from sft_wick.workflow import config as cf

    lines = (ROOT / "docs" / "user_guide" / "workflow.rst").read_text(
        ).splitlines()
    start = next(i for i, line in enumerate(lines)
                 if line.startswith("Every key the parser recognises"))
    start = next(i for i in range(start, len(lines))
                 if lines[i].startswith(".. code-block:: yaml"))
    body = []
    for line in lines[start + 1:]:
        if line and not line.startswith("   "):
            break
        body.append(line)
    text = textwrap.dedent("\n".join(body))
    doc = yaml.safe_load(text)
    for block, allowed in (((), cf._TOP_LEVEL_KEYS),
                           (("system",), cf._SYSTEM_KEYS),
                           (("system", "field"), cf._FIELD_KEYS),
                           (("system", "noise"), cf._NOISE_KEYS),
                           (("expand",), cf._EXPAND_KEYS),
                           (("propagators",), cf._PROPAGATORS_KEYS),
                           (("sweep",), cf._SWEEP_KEYS)):
        node = doc
        for key in block:
            node = node[key]
        assert set(node) <= set(allowed), block
        alternates = _EXAMPLE_ALTERNATES.get(block, set())
        assert set(allowed) - set(node) == alternates, block
        for key in alternates:
            assert re.search(rf"^\s*# {key}:", text, re.M), (block, key)
    for entry in doc["output"]:
        assert set(entry) <= cf._OUTPUT_KEYS
    assert set().union(*doc["output"]) == cf._OUTPUT_KEYS
    path = tmp_path / "example.yaml"
    path.write_text(text)
    load_workflow_config(path)


def test_YC11_every_shipped_workflow_config_loads():
    """No shipped config uses a key the parser does not read."""
    paths = sorted(p for p in (ROOT / "examples").rglob("*.yaml")
                   if "sweep" in (yaml.safe_load(p.read_text()) or {}))
    paths.append(ROOT / "src" / "sft_wick" / "workflow" / "quickstart.yaml")
    assert len(paths) >= 11
    for path in paths:
        load_workflow_config(path)


# ---------------------------------------------------------------------------
# YC12 -- a position for a point the observable does not name is refused
# ---------------------------------------------------------------------------

def test_YC12_misspelt_point_in_positions_grid_is_refused(tmp_path):
    """``positions_grid: {x: [0], yy: [0.45]}`` used to leave ``y`` at the
    default position 0 and return C at zero separation, with an extra
    ``yy`` column and no error.  On this model that value is 17 % high for
    (a, b) = (0, 0) and (1, 1): the Gaussian spatial factor
    ``exp(0.45² / (2 · 0.8²)) = 1.1714``.  The file is now refused when it
    is loaded."""
    cfg = _base_config()
    cfg["sweep"]["positions_grid"] = {"x": [0.0], "yy": [0.45]}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(
        ValueError,
        match=r"^sweep\.positions_grid\.yy: a position for a point "
        r"expand\.observable does not name; its points are \['x', 'y'\]; "
        r"did you mean 'y'\?",
    ):
        load_workflow_config(path)


def test_YC12_L1_positions_may_name_points_the_observable_does_not_use(tmp_path):
    """One positions dict serves observables over different points, so L1
    accepts names the observable does not use, and a point with no position
    takes the default."""
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(_base_config()))
    system = build_system(load_workflow_config(path).system)
    exp = system.expand(("phi_a(x)", "phi_b(y)"), orders=[0], progress=False)
    props = system.propagators(t_max=T_FINAL, n_grid_t=8, progress=False)
    kw = dict(t_final=T_FINAL, component_pair=(0, 0), method="gauss_legendre",
              n_gauss=4)
    named = exp.evaluate(props, positions={"x": 0.0, "y": 0.45}, **kw).total
    extra = exp.evaluate(props, positions={"x": 0.0, "y": 0.45, "z": 9.0},
                         **kw).total
    assert extra == named
    omitted = exp.evaluate(props, positions={"x": 0.0}, **kw).total
    explicit = exp.evaluate(props, positions={"x": 0.0, "y": 0.0}, **kw).total
    assert omitted == explicit


# ---------------------------------------------------------------------------
# YC13 -- a flag reads the words true and false, not Python truthiness
# ---------------------------------------------------------------------------

_FLAGS = [
    ("expand", "response_phase"),
    ("expand", "collect_topology"), ("expand", "diag_R"),
    ("expand", "diag_C"), ("expand", "iso_C"),
    ("propagators", "c_closed_form_only"),
    ("propagators", "c_closed_form_vectorized"), ("propagators", "diag_C"),
]


@pytest.mark.parametrize("block,key", _FLAGS, ids=[".".join(f) for f in _FLAGS])
def test_YC13_a_flag_reads_the_words_true_and_false(tmp_path, block, key):
    """These flags were read with ``bool()``, so a quoted ``"false"`` (or
    ``"no"``, ``"off"``) switched the flag on without an error, e.g.
    ``expand.iso_C`` or ``propagators.diag_C``."""
    for raw, read in [("false", False), ("no", False), ("off", False),
                      (0, False), (False, False), ("true", True),
                      ("yes", True), (1, True), (True, True)]:
        cfg = _base_config()
        cfg[block][key] = raw
        loaded = load_workflow_config(_write(tmp_path, "c.yaml",
                                             yaml.safe_dump(cfg)))
        assert getattr(getattr(loaded, block), key) is read, (raw, read)
    rejected = ["maybe", 2]
    if key == "c_closed_form_only":
        cfg = _base_config()
        cfg[block][key] = None
        loaded = load_workflow_config(_write(tmp_path, "c.yaml",
                                             yaml.safe_dump(cfg)))
        assert loaded.propagators.c_closed_form_only is None
    else:
        rejected.append(None)
    for raw in rejected:
        cfg = _base_config()
        cfg[block][key] = raw
        with pytest.raises(ValueError, match=f"{block}.{key}: must be true "
                                             f"or false"):
            load_workflow_config(_write(tmp_path, "c.yaml",
                                        yaml.safe_dump(cfg)))


def test_YC13_validate_reads_the_c_the_run_reads_under_iso_C(tmp_path):
    """The check built its model with ``diag_C=True``, which drops the
    off-diagonal C that ``iso_C`` refuses, so ``validate`` passed a C with 30
    percent off the diagonal and ``run`` ended in a traceback."""
    from sft_wick.workflow.cli import main

    for offdiagonal, status in [(0.3, 2), (0.0, 0)]:
        cfg = _base_config(
            system__linear__gamma=[1.0, 1.0],
            expand__iso_C=True,
            propagators__diag_C=False,
            propagators__c_closed_form=None,
        )
        cfg["system"]["noise"]["sigma2"] = {
            "type": "constant",
            "amplitude": [[1.0, offdiagonal], [offdiagonal, 1.0]],
        }
        path = _write(tmp_path, "c.yaml", yaml.safe_dump(cfg))
        assert main(["validate", str(path)]) == status, offdiagonal


def test_YC13_expand_iso_R_is_null_or_a_flag(tmp_path):
    """``expand.iso_R`` was passed on as written, so ``"false"`` reached
    ``System.expand`` as a non-empty string."""
    for raw, read in [(None, None), ("false", False), ("true", True),
                      (False, False)]:
        cfg = _base_config(expand__iso_R=raw)
        loaded = load_workflow_config(_write(tmp_path, "c.yaml",
                                             yaml.safe_dump(cfg)))
        assert loaded.expand.iso_R is read, raw
    with pytest.raises(ValueError, match="expand.iso_R: must be true or false"):
        load_workflow_config(_write(tmp_path, "c.yaml", yaml.safe_dump(
            _base_config(expand__iso_R="maybe"))))


# ---------------------------------------------------------------------------
# YC14 -- a key written twice in one mapping is refused
# ---------------------------------------------------------------------------

_QUICKSTART = ROOT / "examples" / "quickstart.yaml"


@pytest.mark.parametrize("old,new,path,lines", [
    ("  n_samples: 4096\n", "  n_samples: 4096\n  n_samples: 64\n",
     "sweep.n_samples", (48, 49)),
    ("sweep:\n", "sweep: {}\nsweep:\n", "sweep", (44, 45)),
    ("{x: [0.0], y: [0.0, 0.5, 1.5]}", "{x: [0.0], y: [0.5], y: [1.5]}",
     "sweep.positions_grid.y", (45, 45)),
    ("{type: table, format: markdown}",
     "{type: table, format: markdown, format: csv}", "output[0].format",
     (52, 52)),
])
def test_YC14_a_key_written_twice_is_refused(tmp_path, old, new, path, lines):
    """YAML keeps the last of two equal keys, so a second ``n_samples`` (or
    a misspelling that gives a key the block already has, such as ``y`` for
    ``x``) replaced the first without an error."""
    from sft_wick.workflow.config import ConfigError

    text = _QUICKSTART.read_text()
    assert text.count(old) == 1
    path_ = _write(tmp_path, "c.yaml", text.replace(old, new))
    with pytest.raises(ConfigError) as info:
        load_workflow_config(path_)
    err = info.value
    assert (err.code, err.path) == ("duplicate_key", path)
    first, second = lines
    assert f"lines {first} and {second}" in str(err), str(err)
    assert "\n" not in str(err)


def test_YC14_a_merge_key_override_is_not_a_duplicate(tmp_path):
    """``<<: *anchor`` followed by a key the anchor holds overrides it;
    that is YAML's merge, not a key written twice."""
    text = _QUICKSTART.read_text().replace(
        "  - {type: table, format: markdown}\n",
        "  - &table {type: table, format: markdown}\n"
        "  - <<: *table\n    format: csv\n")
    loaded = load_workflow_config(_write(tmp_path, "c.yaml", text))
    assert [o.format for o in loaded.output] == ["markdown", "csv"]


# ---------------------------------------------------------------------------
# YC15 -- a spatial grid key the run would not read is refused
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("homogeneity,keys,refused", [
    (None, {"n_grid_r": 40}, "n_grid_r"),            # n_grid_t misspelt
    (None, {"r_max": 3.0}, "r_max"),
    (None, {"n_grid_x": 60}, "n_grid_x"),             # n_grid_t misspelt
    (None, {"n_grid_cos": 16}, "n_grid_cos"),
    (None, {"r_max": 3.0, "n_grid_r": 40, "x_max": 3.0}, "x_max"),
    ("rotation", {"r_max": 3.0, "n_grid_r": 40}, "r_max"),
    ("general", {"x_max": 2.0}, "x_max"),
    ("general", {"x_max": 2.0, "n_grid_x": 8, "n_grid_r": 4}, "n_grid_r"),
    (None, {"r_max": 3.0, "n_grid_r": 40}, None),
    ("rotation", {"n_grid_cos": 16}, None),
    ("general", {"x_max": 2.0, "n_grid_x": 8}, None),
])
def test_YC15_a_spatial_grid_key_the_run_ignores_is_refused(
        tmp_path, homogeneity, keys, refused):
    """The translation full grid reads r_max and n_grid_r together, the
    rotation grid n_grid_cos, the general grid x_max and n_grid_x
    together; any other combination was ignored.  So ``n_grid_t``
    misspelt as ``n_grid_r`` or ``n_grid_x`` left the default 60 time
    nodes in place, and ``sft-wick validate`` reported the file valid."""
    from sft_wick.workflow.config import ConfigError, check_before_run

    doc = yaml.safe_load(_QUICKSTART.read_text())
    doc["propagators"].update(keys)
    if homogeneity is not None:
        doc["propagators"]["homogeneity"] = homogeneity
    cfg = load_workflow_config(_write(tmp_path, "c.yaml", yaml.safe_dump(doc)))
    if refused is None:
        check_before_run(cfg)
        return
    with pytest.raises(ConfigError) as info:
        check_before_run(cfg)
    assert info.value.path == f"propagators.{refused}"
    assert info.value.code == "invalid_value"


# ---------------------------------------------------------------------------
# YC16 -- an output entry's required keys are checked when the file loads
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("entry,missing", [
    ({"type": "npz"}, "path"),
    ({"type": "plot", "x": "y"}, "path"),
    ({"type": "plot", "path": "p.png"}, "x"),
    ({"type": "plot", "path": "p.png", "y": "value"}, "x"),   # x misspelt y
])
def test_YC16_output_requirements_are_checked_at_load(tmp_path, entry,
                                                      missing):
    """These used to raise only after the whole sweep had run."""
    from sft_wick.workflow.config import ConfigError

    doc = yaml.safe_load(_QUICKSTART.read_text())
    doc["output"] = [entry]
    with pytest.raises(ConfigError) as info:
        load_workflow_config(_write(tmp_path, "c.yaml", yaml.safe_dump(doc)))
    assert info.value.path == f"output[0].{missing}"


# ---------------------------------------------------------------------------
# YC17 -- a misspelling between iso_R / iso_C cannot change a value silently
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("flag", ["iso_R", "iso_C"])
def test_YC17_an_isotropy_flag_whose_condition_fails_is_refused(tmp_path,
                                                                flag):
    """``iso_R`` and ``iso_C`` are one edit apart, so one can be written for
    the other.  Each states a simplification, and on a system without the
    isotropy it states (rates 0.9 and 1.4) the run refuses it; ``diag_R``
    and ``diag_C`` are refused the same way on off-diagonal R or C
    (tests/test_diag_C_offdiagonal.py).  Switching one off keeps the value.
    So such a misspelling stops the run or leaves the number as it was."""
    cfg = _base_config(expand__orders=[2])
    cfg["expand"][flag] = True
    cfg["system"]["vertices"] = [{"name": "F", "coupling": _F_TENSOR}]
    with pytest.raises(ValueError, match="iso_C=True|iso_R=True"):
        _run(tmp_path, cfg)


@pytest.mark.parametrize("flag, orders", [("iso_R", [2]), ("iso_C", [0])])
def test_YC17_the_refusal_is_a_config_error_before_the_run(tmp_path, flag, orders):
    """It reaches ``sft-wick validate``, at the key that states the flag, and
    ``sft-wick run`` gives status 2 rather than a traceback."""
    cfg = _base_config(expand__orders=orders)
    cfg["expand"][flag] = True
    cfg["system"]["vertices"] = [{"name": "F", "coupling": _F_TENSOR}]
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ConfigError) as caught:
        check_before_run(load_workflow_config(path))
    assert caught.value.path == f"expand.{flag}"


def test_YC17_iso_R_at_order_zero_reads_no_R_and_is_not_refused(tmp_path):
    """The other side: an index-free R that no diagram holds is never read."""
    cfg = _base_config(expand__orders=[0])
    cfg["expand"]["iso_R"] = True
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    check_before_run(load_workflow_config(path))


def test_YC17_iso_R_on_absorbed_R_only_is_not_refused(tmp_path):
    """The integrators skip an absorbed R, so no matrix R is read, whatever
    the rates.  The vertex's times are the externals', so no time is
    integrated and the value is the kernel's mean over the legs' orderings."""
    (tmp_path / "kernel.py").write_text(
        "import numpy as np\n\n\n"
        "def K(n_list, t_list):\n"
        "    return np.arange(1.0, 9.0).reshape(2, 2, 2) / 4.0\n")
    cfg = _base_config(expand__orders=[1], sweep__orders=[1])
    cfg["system"]["nonlocal_vertices"] = [{
        "name": "K", "order": 3, "coupling_module": "./kernel.py",
        "coupling_attr": "K", "already_R_contracted": True}]
    cfg["expand"].update(observable=["phi_a(x)", "phi_b(y)", "phi_c(z)"],
                         iso_R=True)
    cfg["sweep"].update(positions_grid={"x": [0.0], "y": [0.0], "z": [0.0]},
                        component_tuples=[[0, 1, 1]])
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    loaded = load_workflow_config(path)
    check_before_run(loaded)
    tensor = np.arange(1.0, 9.0).reshape(2, 2, 2) / 4.0
    expected = np.mean([tensor[p] for p in itertools.permutations((0, 1, 1))])
    _, totals = run_workflow(loaded)
    assert totals["value"].iloc[0] == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("old,new,path", [
    pytest.param("system:\n", "system:\n  <<: {t_min: 0.5, t_min: 0.0}\n",
                 "system.t_min", id="inline-mapping"),
    pytest.param("system:\n", "system:\n  <<: [{t_min: 0.5, t_min: 0.0}]\n",
                 "system.t_min", id="inline-list"),
    pytest.param("system:\n",
                 "system:\n  <<: [{t_min: 0.5}, {t_min: 0.2, t_min: 0.0}]\n",
                 "system.t_min", id="second-source-of-a-list"),
    pytest.param("system:\n",
                 "system:\n  <<: {<<: {t_min: 0.5, t_min: 0.0}}\n",
                 "system.t_min", id="merge-inside-a-merge-source"),
    pytest.param("  - {type: table, format: markdown}\n",
                 "  - <<: &t {type: table, format: markdown, format: csv}\n",
                 "output[0].format", id="anchor-defined-in-the-merge"),
    pytest.param("{x: [0.0], y: [0.0, 0.5, 1.5]}",
                 "{<<: {y: [0.5], y: [0.0]}, x: [0.0]}",
                 "sweep.positions_grid.y", id="point-in-a-merge-source"),
])
def test_YC14_a_key_written_twice_in_a_merge_source_is_refused(
        tmp_path, old, new, path):
    """A mapping written in place as the value of ``<<:`` was not walked,
    so a key written twice in it kept the last value (``t_min = 0.0``, the
    point ``y`` at 0.0) and ``sft-wick validate`` reported the file
    valid."""
    from sft_wick.workflow.config import ConfigError

    text = _QUICKSTART.read_text()
    assert text.count(old) == 1
    with pytest.raises(ConfigError) as info:
        load_workflow_config(_write(tmp_path, "c.yaml",
                                    text.replace(old, new)))
    assert (info.value.code, info.value.path) == ("duplicate_key", path)
    assert "\n" not in str(info.value)


@pytest.mark.parametrize("merge,t_min", [
    ("  <<: {t_min: 0.5}\n  t_min: 0.25\n", 0.25),     # explicit key wins
    ("  <<: [{t_min: 0.5}, {t_min: 0.25}]\n", 0.5),    # earlier source wins
    ("  <<: {<<: {t_min: 0.5}, t_min: 0.25}\n", 0.25), # override in a source
])
def test_YC14_merge_overrides_still_apply(tmp_path, merge, t_min):
    """Overrides that YAML's merge defines stay accepted: a key after the
    merge, the earlier of two sources, a key over a nested merge."""
    text = _QUICKSTART.read_text().replace("system:\n", "system:\n" + merge)
    loaded = load_workflow_config(_write(tmp_path, "c.yaml", text))
    assert loaded.system.t_min == t_min


# ---------------------------------------------------------------------------
# YC18 -- each observable entry is checked before anything runs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("entry", [
    [], {}, 3, 1.5, None, True, ["phi_a(x)"], "phi_a", "phi_a(x", "(x)", "",
], ids=repr)
def test_YC18_an_entry_that_is_no_operator_is_refused_at_load(tmp_path, entry):
    """Entries of another type reached the component check, which indexed
    them: ``[]`` and ``{}`` ended in ``IndexError`` and ``KeyError``, ``3`` in
    ``'int' object is not subscriptable`` without a path.  A string that
    does not parse passed the load and ``sft-wick validate``, and stopped
    the run at the expansion."""
    from sft_wick.workflow.config import ConfigError

    doc = yaml.safe_load(_QUICKSTART.read_text())
    doc["expand"]["observable"][0] = entry
    with pytest.raises(ConfigError) as info:
        load_workflow_config(_write(tmp_path, "c.yaml", yaml.safe_dump(doc)))
    err = info.value
    assert (err.code, err.path) == ("invalid_value", "expand.observable[0]")
    assert "\n" not in str(err)
    assert repr(entry) in str(err)


@pytest.mark.parametrize("observable,fragment", [
    (["wrong_a(x)", "phi_b(y)"], "matches neither"),
    (["phi(x)", "phi_b(y)"], "omits a component index"),
    (["phi_a(x)", "phi_b(x)"], "share the same spatial label"),
])
def test_YC18_an_operator_the_system_refuses_stops_before_the_run(
        tmp_path, observable, fragment):
    """``System.expand`` parses the observable first; these used to pass
    ``sft-wick validate`` and stop the run with a traceback."""
    from sft_wick.workflow.config import ConfigError, check_before_run

    doc = yaml.safe_load(_QUICKSTART.read_text())
    doc["expand"]["observable"] = observable
    doc["sweep"]["positions_grid"] = {
        label: [0.0] for label in {"x", observable[1][-2]}}
    with pytest.raises(ConfigError) as info:
        check_before_run(load_workflow_config(
            _write(tmp_path, "c.yaml", yaml.safe_dump(doc))))
    err = info.value
    assert (err.code, err.path) == ("invalid_value", "expand.observable")
    assert fragment in str(err) and "\n" not in str(err)


@pytest.mark.parametrize("observable,orders,n_components", [
    (["phi_a(x)", "psi_b(y)"], [0, 2], 2),    # the response field is nameable
    (["phi_a(x)", "phi_b(x)"], [0], 2),       # order 0 keeps every routing
    (["phi(x)", "phi(y)"], [0], 1),           # one component needs no index
])
def test_YC18_operators_the_system_accepts_pass(tmp_path, observable, orders,
                                                n_components):
    from sft_wick.workflow.config import check_before_run

    doc = yaml.safe_load(_QUICKSTART.read_text())
    doc["expand"].update(observable=observable, orders=orders)
    doc["system"]["field"]["n_components"] = n_components
    if n_components == 1:
        doc["system"]["linear"]["gamma"] = [1.0]
        doc["system"]["vertices"] = []
        doc["sweep"]["component_pairs"] = [[0, 0]]
    doc["sweep"]["positions_grid"] = {
        label: [0.0] for label in {op[-2] for op in observable}}
    check_before_run(load_workflow_config(
        _write(tmp_path, "c.yaml", yaml.safe_dump(doc))))


def test_YC18_field_operators_are_refused_at_l2(tmp_path):
    """L2 observables are strings.  A :class:`FieldOperator` from a Python
    override loaded and then failed in the component check; ``System.expand``
    takes them at L1."""
    from sft_wick.workflow.config import ConfigError

    path = _write(tmp_path, "c.yaml", _QUICKSTART.read_text())
    phi, _psi = build_system(load_workflow_config(path).system).build_fields()
    with pytest.raises(ConfigError) as info:
        load_workflow_config(path, overrides={
            "expand.observable": [phi("a", "x"), phi("b", "y")]})
    assert info.value.path == "expand.observable[0]"
    assert "FieldOperator" in str(info.value)


def test_YC18_each_entry_is_checked_and_named(tmp_path):
    from sft_wick.workflow.config import ConfigError

    doc = yaml.safe_load(_QUICKSTART.read_text())
    doc["expand"]["observable"][1] = "phi_b"
    with pytest.raises(ConfigError) as info:
        load_workflow_config(_write(tmp_path, "c.yaml", yaml.safe_dump(doc)))
    assert info.value.path == "expand.observable[1]"


def test_YC18_an_empty_observable_is_refused(tmp_path):
    """The moment of the identity is 1 at order 0, and the run printed 0."""
    from sft_wick.workflow.config import ConfigError

    doc = yaml.safe_load(_QUICKSTART.read_text())
    doc["expand"].update(observable=[], orders=[0])
    doc["sweep"].update(positions_grid={}, component_tuples=[[]])
    doc["sweep"].pop("component_pairs")
    with pytest.raises(ConfigError) as info:
        load_workflow_config(_write(tmp_path, "c.yaml", yaml.safe_dump(doc)))
    assert (info.value.code, info.value.path) == (
        "invalid_value", "expand.observable")


@pytest.mark.parametrize("route", ["newline-in-an-entry", "array-of-operators"])
def test_YC18_a_refusal_is_one_line_whatever_the_entry_holds(tmp_path, route):
    from sft_wick.workflow.config import ConfigError, check_before_run

    doc = yaml.safe_load(_QUICKSTART.read_text())
    overrides = None
    if route == "newline-in-an-entry":
        doc["expand"]["observable"] = ["phi(x)\n", "phi_b(y)"]
    else:
        overrides = {"expand.observable": np.array(
            [[["phi_a(x)", "phi_b(y)"]] * 4] * 4)}
    path = _write(tmp_path, "c.yaml", yaml.safe_dump(doc))
    with pytest.raises(ConfigError) as info:
        check_before_run(load_workflow_config(path, overrides=overrides))
    assert "\n" not in str(info.value)


def test_YC18_a_refusal_prints_a_bounded_part_of_the_entry():
    """Aliases can make a short file hold an entry far larger than itself."""
    from sft_wick.workflow.config import ConfigError, _check_observable_entries

    entry = [1]
    for _ in range(20):
        entry = [entry, entry]
    with pytest.raises(ConfigError) as info:
        _check_observable_entries(["phi_a(x)", entry])
    assert info.value.path == "expand.observable[1]"
    assert len(str(info.value)) < 1000


def test_YC18_config_error_text_is_one_line_and_its_fields_are_not_changed():
    import pickle

    from sft_wick.workflow.config import ConfigError

    err = ConfigError("invalid_value", "a.b", "first\nsecond\r\nthird")
    assert str(err) == "a.b: first second third"
    assert err.detail == "first\nsecond\r\nthird"
    assert str(pickle.loads(pickle.dumps(err))) == str(err)


# ---------------------------------------------------------------------------
# YC19 -- a point named like a sweep column stops before the run
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("observable,grids,fragment", [
    (["phi_a(a)", "phi_b(y)"], {"positions_grid": {"a": [0.0], "y": [0.5]}},
     "positions_grid: key(s) ['a']"),
    (["phi_a(x)", "phi_b(order)"],
     {"positions_grid": {"x": [0.0], "order": [0.5]}},
     "positions_grid: key(s) ['order']"),
    (["phi_a(x)", "phi_b(final)"],
     {"positions_grid": {"x": [0.0], "final": [0.5]},
      "external_times_grid": {"x": [0.5], "final": [0.5]}},
     "external_times_grid: would emit column(s) ['t_final']"),
    (["phi_a(x)", "phi_b(t_x)"],
     {"positions_grid": {"x": [0.0], "t_x": [0.5]},
      "external_times_grid": {"x": [0.5], "t_x": [0.5]}},
     "external_times_grid: would emit column(s) ['t_x']"),
    (["phi_a(x)", "phi_b(y)", "phi_a(c)"],
     {"positions_grid": {"x": [0.0], "y": [0.5], "c": [1.0]},
      "component_tuples": [[0, 1, 0]], "component_pairs": None},
     "positions_grid: key(s) ['c']"),
], ids=["component", "per-diagram", "t_final", "another-point",
        "third-component"])
def test_YC19_a_point_named_like_a_column_stops_before_the_run(
        tmp_path, observable, grids, fragment):
    """``Expansion.sweep`` refuses these, after the expansion and the
    propagators; ``sft-wick validate`` used to pass them."""
    from sft_wick.workflow.config import check_before_run

    doc = yaml.safe_load(_QUICKSTART.read_text())
    doc["expand"]["observable"] = observable
    doc["sweep"].update(grids)
    cfg = load_workflow_config(_write(tmp_path, "c.yaml", yaml.safe_dump(doc)))
    with pytest.raises(ValueError) as info:
        check_before_run(cfg)
    assert fragment in str(info.value)


# ---------------------------------------------------------------------------
# YC20 -- the checks before a run leave an expansion drawable
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("coupling,order", [
    (None, 2),
    (np.ones((2, 2, 2, 2)).tolist(), 1),
    (np.ones((2, 2, 2, 2)).tolist(), 2),
], ids=["cubic", "quartic-first-order", "quartic-second-order"])
def test_YC20_each_diagram_draws_after_the_checks(tmp_path, coupling, order):
    """``to_feynman_diagram`` refused a vertex on the uids of the observable.
    The reset in ``System.expand`` put a quartic vertex there at order 1, and
    with it a parse before the expansion, as ``check_before_run`` makes, put
    the observable in the uids of the next order."""
    from sft_wick.workflow.config import check_before_run

    doc = yaml.safe_load(_QUICKSTART.read_text())
    if coupling is not None:
        doc["system"]["vertices"] = [{"name": "G", "coupling": coupling}]
    doc["expand"]["orders"] = [order]
    doc["sweep"]["orders"] = [order]
    cfg = load_workflow_config(_write(tmp_path, "c.yaml", yaml.safe_dump(doc)))
    sw.reset_uid_counter()
    system = check_before_run(cfg)
    check_before_run(cfg, system)
    expansion = system.expand(cfg.expand.observable, orders=[order])
    records = expansion.raw_result.diagrams_by_order[order]
    assert records
    for record in records:
        record.to_feynman_diagram()


# ---------------------------------------------------------------------------
# What L2 refuses, L1 refuses too; dt spans the table
# ---------------------------------------------------------------------------


def _l1_system(*, n=2, gamma=(1.0, 1.3), temporal=None, spatial=None, sigma2=None,
               vertices=(), nonlocal_vertices=()):
    return sw.System(
        field=sp.FieldSpec("phi", n_components=n),
        linear=sp.DiagonalA(gamma=list(gamma)),
        noise=sp.GaussianNoise(
            kappa2=sp.SeparableTranslation(
                temporal=temporal or sp.ExponentialTemporal(lam=0.2, sigma_t=0.4),
                spatial=spatial or sp.GaussianSpatial(sigma_x=0.8),
            ),
            sigma2=sigma2,
        ),
        vertices=vertices,
        nonlocal_vertices=nonlocal_vertices,
    )


@pytest.mark.parametrize("build", [
    lambda: sp.ConstantImpulse([[0.1, 0.05], [0.0, 0.1]]),
    lambda: sp.ConstantImpulse(np.array([0.1, 0.2])),
    lambda: _l1_system(sigma2=sp.ConstantImpulse(np.eye(3))),
    lambda: sp.ExponentialTemporal(lam=0.2, sigma_t=-0.3),
    lambda: sp.GaussianTemporal(lam=0.2, sigma_t=0.0),
    lambda: sp.ExponentialSpatial(sigma_x=-1.0),
    lambda: sp.GaussianSpatial(sigma_x=0.0),
    lambda: _l1_system(gamma=(1.0, 2.0, 3.0)),
    lambda: _l1_system(vertices=(sp.LocalVertex("F", np.ones((3, 3, 3))),)),
    lambda: _l1_system(vertices=(sp.LocalVertex("F", np.ones((2, 3, 3))),)),
    lambda: _l1_system(vertices=(sp.LocalVertex("F", np.array(1.0)),)),
    lambda: _l1_system(nonlocal_vertices=(
        sp.NonLocalVertex("K", 3, np.ones((2, 2))),)),
    lambda: sp.NonLocalVertex("K", 0, np.array(1.0)),
], ids=["asymmetric", "vector amplitude", "amplitude of another N",
        "negative sigma_t", "zero sigma_t", "negative sigma_x", "zero sigma_x",
        "rates of another N", "F past N", "F of mixed axes", "scalar F at N=2",
        "K of another rank", "K of order 0"])
def test_L1_refuses_what_the_parser_refuses(build):
    with pytest.raises(ValueError):
        build()


def test_a_refused_amplitude_is_shown_as_it_was_written():
    with pytest.raises(ValueError, match=r"Got \[\[1\.0, 0\.5\], \[0\.500000001, 1\.0\]\]"):
        sp.ConstantImpulse(np.array([[1.0, 0.5], [0.500000001, 1.0]]))
    with pytest.raises(ValueError, match="amplitude has shape"):
        sp.ConstantImpulse(np.zeros((0, 0)))


def test_L1_keeps_the_spellings_that_gave_the_right_number():
    """Equal rates of any count lower to one scalar R, a 0-d coupling at
    N = 1 is the (1,) one, and an infinite width is a constant kernel."""
    obs = ("phi_a(x)", "phi_b(y)")
    kw = dict(positions={"x": 0.1, "y": 0.9}, t_final=2.0, component_pair=(1, 1),
              method="gauss_legendre", n_gauss=6)

    def value(system, observable=obs, **more):
        props = system.propagators(t_max=3.0, n_grid_t=8, progress=False)
        return system.expand(observable, orders=[0, 2], progress=False).evaluate(
            props, **{**kw, **more}).total

    assert value(_l1_system(gamma=(1.0, 1.0, 1.0))) == pytest.approx(
        value(_l1_system(gamma=(1.0, 1.0))), rel=1e-12, abs=0.0)
    scalar, vector = (
        value(_l1_system(n=1, gamma=(1.0,),
                         vertices=(sp.LocalVertex("F", coupling),)),
              ("phi(x)", "phi(y)"), component_pair=(0, 0))
        for coupling in (np.array(0.7), np.array([0.7]))
    )
    assert scalar == vector
    assert np.isfinite(value(_l1_system(
        temporal=sp.ExponentialTemporal(lam=0.2, sigma_t=np.inf))))


@pytest.mark.parametrize("t_min,t_max,dt,nodes", [
    (0.0, 2.0, 0.1, 20),
    (-10.0, 0.0, 0.1, 100),
    (95.0, 100.0, 0.1, 50),
    (-1000.0, 1.0, 0.1, 10010),
    (1.0, 1.5, 1.0, 2),
])
def test_dt_spans_the_time_table(tmp_path, t_min, t_max, dt, nodes):
    doc = _base_config(system__t_min=t_min, propagators={"t_max": t_max, "dt": dt})
    doc["sweep"]["t_final_grid"] = [t_max]
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(doc))
    assert load_workflow_config(path).propagators.n_grid_t == nodes


def test_dt_gives_a_table_that_reproduces_the_closed_form(tmp_path):
    """Below t = 0 a dt used to give two nodes, 10 % off the closed form."""
    doc = _base_config(system__t_min=-3.0,
                       propagators={"t_max": 0.0, "dt": 0.15, "r_max": 3.0,
                                    "n_grid_r": 4, "c_closed_form": None,
                                    "interp_method": "cubic"})
    doc["sweep"]["t_final_grid"] = [0.0]
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(doc))
    cfg = load_workflow_config(path)
    system = build_system(cfg.system)
    table = system.propagators(
        t_max=0.0, n_grid_t=cfg.propagators.n_grid_t, r_max=3.0, n_grid_r=4,
        interp_method="cubic", c_closed_form=None, table_rtol=None, progress=False).cache
    exact = builtin_closed_form_for(system)
    x1, x2 = np.array([0.0]), np.array([1.0])  # a node of the r grid
    t = np.array([-1.03])
    got = np.ravel(table.C_at_batch(t, t, x1, x2))
    assert got == pytest.approx(np.diag(exact(x1, t, x2, t)[0]), rel=1e-3, abs=0.0)

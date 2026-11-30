"""A factorized retarded response and its native table-cache contract."""

from dataclasses import replace
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import sft_wick as sw


_GRID = (0.2, 0.46, 0.73, 1.2)
_VALUES = (0.29, 0.52, 0.79, 1.13)


def _system(linear):
    return sw.System(
        field=sw.FieldSpec("phi", 1),
        linear=linear,
        noise=sw.GaussianNoise(
            sw.SeparableTranslation(
                sw.ExponentialTemporal(1.0, 1.0), sw.ExponentialSpatial(1.0)
            )
        ),
        t_min=0.05,
    )


def _props(system, path, *, closed_form=None):
    return system.propagators(
        t_max=1.0,
        n_grid_t=4,
        r_max=1.0,
        n_grid_r=3,
        c_closed_form=closed_form,
        c_method="gauss_legendre",
        c_n_gauss=2,
        table_rtol=None,
        cache_path=path,
    )


def _sample_props(props):
    cache = props.cache
    covariance = cache.C_value(0.0, 0.85, 0.1, 0.6)
    return cache.model.R_time(0.85, 0.6).hex(), float(covariance[0, 0]).hex()


def test_tabulated_response_matches_an_analytic_log_cubic_and_its_domain():
    grid = np.array(_GRID)

    def factor(t):
        # A cubic in log time is reproduced by not-a-knot interpolation
        # without deriving the comparison from a second interpolator.
        z = np.log(t)
        return np.exp(0.19 + 0.53 * z - 0.14 * z**2 + 0.07 * z**3)

    values = factor(grid)
    system = _system(sw.TabulatedR(grid, values, method="log_cubic"))
    assert system.iso_R
    response = system.build_propagator_model().R_time
    assert response.vectorized
    upper = grid[-1] * (1.0 + 1e-12)

    def extended_factor(t):
        if t < grid[0]:
            return values[0] * (t / grid[0])
        return factor(min(t, grid[-1]))

    times = np.array([0.13, 0.57, upper])[:, None]
    history = np.array([0.06, 0.13, 0.34, 0.78, 2.0])
    expected = [
        [
            (extended_factor(s) / extended_factor(t)) ** 2 if t > s else 0.0
            for s in history
        ]
        for t in times[:, 0]
    ]
    actual = response(times, history)
    assert actual.shape == (len(times), len(history))
    np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=0.0)
    np.testing.assert_allclose(response(0.57, 0.34), expected[1][2], rtol=3e-14, atol=0.0)
    assert isinstance(response(0.57, 0.34), float)
    assert response(-3.0, -2.0) == response(6.0, 6.0) == 0.0
    assert response(np.empty((0, 1)), history).shape == (0, len(history))
    assert response(upper, 0.34) == response(float(grid[-1]), 0.34)
    with pytest.raises(ValueError):
        response(0.57, 0.0)
    with pytest.raises(ValueError):
        response(np.array([0.57, np.nextafter(upper, np.inf)]), 0.34)

    large = sw.TabulatedR(grid, [1e308] * len(grid)).build_R_callable()
    np.testing.assert_array_equal(large([0.7], [0.4]), [1.0])
    assert large(0.1, 0.05) == 0.25
    np.testing.assert_array_equal(large([0.1], [0.05]), [0.25])
    small_time = float(np.nextafter(0.0, 1.0))
    small = sw.TabulatedR(grid, 0.6 * grid).build_R_callable()
    assert small(2 * small_time, small_time) == 0.25
    np.testing.assert_array_equal(small([2 * small_time], [small_time]), [0.25])

    wide_grid = [2**53, 2**54, 2**55, 2**56]
    wide = sw.TabulatedR(wide_grid, wide_grid).build_R_callable()
    assert wide(2**54 + 1, 2**54) == 0.0
    np.testing.assert_array_equal(wide([2**54 + 1], [2**54]), [0.0])
    with pytest.raises(ValueError, match="times must contain real numbers"):
        response([0.57 + 1j], [0.34])


def test_tabulated_response_identity_follows_frozen_normalized_table_content():
    grid, values = np.array(_GRID), np.array(_VALUES)
    spec = sw.TabulatedR(grid, values)
    response = spec.build_R_callable()
    initial = response(0.85, 0.6)
    digest = spec.digest
    assert re.fullmatch(r"[0-9a-f]{64}", digest)
    assert sw.TabulatedR(list(_GRID), np.array(_VALUES, dtype=">f8")).digest == digest

    values[2] *= 1.2
    changed = sw.TabulatedR(grid, values)
    assert changed.digest != digest
    assert changed.build_R_callable()(0.85, 0.6) != initial
    grid[0] = 0.19
    assert sw.TabulatedR(grid, _VALUES).digest != digest
    assert spec.digest == digest
    assert spec.build_R_callable()(0.85, 0.6) == response(0.85, 0.6) == initial
    for snapshot in (spec.t_grid, spec.values):
        assert not snapshot.flags.writeable
        with pytest.raises(ValueError):
            snapshot.setflags(write=True)

    for bad_grid, bad_values in (
        ([0.2, 0.73, 0.46, 1.2], _VALUES),
        (_GRID, [0.29, 0.52, 0.0, 1.13]),
        (_GRID, [0.29, 0.52, np.inf, 1.13]),
        (_GRID, [0.29, 0.52, 0.79 + 1j, 1.13]),
    ):
        with pytest.raises(ValueError):
            sw.TabulatedR(bad_grid, bad_values)


def test_native_tabulated_response_reuses_disk_tables_only_for_known_models(tmp_path):
    linear = sw.TabulatedR(_GRID, _VALUES)
    system = _system(linear)
    path = tmp_path / "native"
    original = _sample_props(_props(system, path))
    assert all(float.fromhex(value) > 0.0 for value in original)
    (file,) = tuple(path.glob("*.joblib"))

    # Use a fresh interpreter and observe the real load. A missing cache or
    # silent bypass has to build a C table and hits the tripwire instead.
    script = textwrap.dedent("""
        import json
        import runpy
        import sys
        import joblib
        import sft_wick as sw

        fixtures = runpy.run_path(sys.argv[1])
        loads = []
        original_load = joblib.load

        def record_load(path, *args, **kwargs):
            loads.append(path.name)
            return original_load(path, *args, **kwargs)

        def forbidden_build(*args, **kwargs):
            raise AssertionError("warm native tables must be read without rebuilding")

        joblib.load = record_load
        sw.PropagatorCache.precompute_C_table_translation = forbidden_build
        linear = sw.TabulatedR(list(fixtures["_GRID"]), list(fixtures["_VALUES"]))
        system = fixtures["_system"](linear)
        props = fixtures["_props"](system, sys.argv[2])
        print(json.dumps([linear.digest, loads, fixtures["_sample_props"](props)]))
    """)
    root = Path(sw.__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1")
    child = subprocess.run(
        [sys.executable, "-B", "-c", script, __file__, str(path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert json.loads(child.stdout) == [linear.digest, [file.name], list(original)]
    assert set(path.glob("*.joblib")) == {file}

    changed_values = list(_VALUES)
    changed_values[2] *= 1.2
    changed = replace(system, linear=sw.TabulatedR(_GRID, changed_values))
    changed_sample = _sample_props(_props(changed, path))
    assert all(a != b for a, b in zip(changed_sample, original, strict=True))
    assert len(list(path.glob("*.joblib"))) == 2

    def unversioned_c(_x1, _t1, _x2, _t2):
        return np.eye(1)

    unversioned = tmp_path / "unversioned"
    _props(system, unversioned, closed_form=unversioned_c)
    assert not unversioned.exists()

    class Subclass(sw.TabulatedR):
        pass

    subclass = tmp_path / "subclass"
    unknown = replace(system, linear=Subclass(_GRID, _VALUES))
    assert _sample_props(_props(unknown, subclass)) == original
    assert not subclass.exists()
def test_opted_in_closed_covariance_receives_numpy():
    class Model:
        def covariance(self, n1, t1, n2, t2, *, xp):
            return xp.asarray([[xp.minimum(t1, t2)]])

    Model.covariance.sft_wick_xp = True
    system = _system(sw.DiagonalA([0.0]))
    props = system.propagators(t_max=1.1, c_closed_form=Model().covariance, c_closed_form_only=True,
                               progress=False)
    expansion = system.expand(["phi(x)", "phi(y)"], orders=[0], progress=False)
    result = expansion.evaluate(props, positions={"x": 0.0, "y": 0.0}, t_final=0.7)
    assert result.total == 0.7

"""Diagonal-aware covariance interpolation and its workflow entry point."""

from dataclasses import replace
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pytest

import sft_wick as sw


def _system(n=1):
    return sw.System(
        sw.FieldSpec("phi", n),
        sw.DiagonalA([0.0]),
        sw.GaussianNoise(sw.SeparableTranslation(
            sw.ExponentialTemporal(0.0, 1.0), sw.ExponentialSpatial(1.0),
        )),
    )


def test_tabulated_covariance_preserves_the_wiener_diagonal_and_node_identity():
    grid = np.array([0.0, 0.5, 2.5])
    values = np.minimum.outer(grid, grid)
    table = sw.TabulatedC(grid, values)
    t = np.linspace(0.0, 2.5, 41)
    np.testing.assert_array_equal(table(0, t[:, None], 0, t)[..., 0, 0], np.minimum.outer(t, t))
    np.testing.assert_array_equal(table.diagonal[:, 0, 0], grid)
    digest = table.digest
    values[1, 1] += 1
    assert sw.TabulatedC(grid, values).digest != digest
    np.testing.assert_array_equal(table.diagonal[:, 0, 0], grid)
    assert table.digest == digest
    with pytest.raises(ValueError):
        table.diagonal.setflags(write=True)
    with pytest.raises(ValueError, match="inside its finite grid"):
        table(0, np.nextafter(2.5, np.inf), 0, 1.0)

    ceiling = np.finfo(float).max
    constant = sw.TabulatedC([0.0, 1.0, 2.0], np.full((3, 3), ceiling))
    assert constant(0, 1.831509217410079, 0, 0.459585043665486)[0, 0] == ceiling
    floor = np.nextafter(0.0, 1.0)
    tiny = sw.TabulatedC([0.0, 1.0, 2.0], np.full((3, 3), floor))
    assert tiny(0, 1.5, 0, 0.5)[0, 0] == tiny(0, 0.5, 0, 0.5)[0, 0] == floor
    wide = sw.TabulatedC([-2**54, 0, 1], np.diag([2**54, 0, 0]))
    assert wide(0, -1, 0, -1)[0, 0] == 1.0
    distant = sw.TabulatedC([0.0, 1e200], np.diag([0.0, 1e300]))
    np.testing.assert_allclose(distant(0, 1e-150, 0, 1e-150)[0, 0], 1e-50, rtol=3e-16, atol=0.0)

    diag = np.array([[2.0, floor], [floor, 2.0]])
    lower = np.array([[0.0, 0.5], [0.0, 0.0]])
    tiny_dense = sw.TabulatedC([0.0, 1.0], [[diag, lower.T], [lower, diag]])
    np.testing.assert_array_equal(tiny_dense(0, 0.5, 0, 0.5), diag)


def test_dense_tabulated_covariance_guards_and_reaches_the_observable():
    grid = [0.0, 1.0, 2.0]
    mixing = np.array([[2.0, 1.0], [1.0, 3.0]])
    values = np.minimum.outer(grid, grid)[..., None, None] * mixing
    table = sw.TabulatedC(grid, values)
    system = _system(2)
    with pytest.raises(ValueError, match="off-diagonal components"):
        system.propagators(t_max=2.0, c_closed_form=table)
    with pytest.raises(ValueError, match="complete C"):
        replace(system, initial_state=sw.InitialState(covariance=np.eye(2))).propagators(
            t_max=2.0, c_closed_form=table, diag_C=False,
        )
    with pytest.raises(ValueError, match="direct lookup"):
        system.propagators(t_max=2.0, c_closed_form=table, diag_C=False, c_closed_form_only=False)
    props = system.propagators(t_max=2.0, c_closed_form=table, diag_C=False)
    assert props.c_source == "tabulated"
    a = np.array([0.5, 1.2])
    b = np.array([1.2, 0.5])
    np.testing.assert_array_equal(props.cache.C_at_batch(a, b, 0, 0), np.broadcast_to(mixing * 0.5, (2, 2, 2)))

    def evaluate(diag_c):
        return system.expand(("phi_a(x)", "phi_b(y)"), [0], diag_C=diag_c).evaluate(
            props, positions={"x": 0.0, "y": 0.0}, t_final=2.0, component_pair=(0, 1),
        )

    with pytest.raises(ValueError, match="off-diagonal components"):
        evaluate(True)
    assert evaluate(False).total == 2.0

    factors = np.array([np.eye(2), [[1, 2], [0, 1]], [[1, 0], [3, 1]]])
    blocks = np.einsum("tap,sbp->tsab", factors, factors)
    asymmetric = sw.TabulatedC(grid, blocks)
    expected = factors[2] @ factors[1].T
    assert not np.array_equal(expected, expected.T)
    np.testing.assert_array_equal(asymmetric(0, 2, 0, 1), expected)
    np.testing.assert_array_equal(asymmetric(0, 1, 0, 2), expected.T)


def test_tabulated_covariance_cache_loads_in_a_fresh_process(tmp_path):
    grid = np.array([0.0, 1.0, 2.0])
    values = np.minimum.outer(grid, grid)
    system = _system()
    table = sw.TabulatedC(grid, values)
    system.propagators(t_max=2.0, c_closed_form=table, cache_path=tmp_path)
    (cached,) = tuple(tmp_path.glob("*.joblib"))
    before = cached.read_bytes(), cached.stat().st_mtime_ns
    code = """
import runpy
import sys
import joblib
import numpy as np
import sft_wick as sw
from sft_wick.workflow import cache

fixture = runpy.run_path(sys.argv[1])["_system"]
read = joblib.load
loaded = []

def observe(path):
    loaded.append(path.name)
    return read(path)

def no_compute(path, spec, compute, **kwargs):
    def refuse():
        raise AssertionError("the warm process must read rather than rebuild")
    return original(path, spec, refuse, **kwargs)

original = cache.load_or_compute
cache.load_or_compute = no_compute
joblib.load = observe
grid = [0.0, 1.0, 2.0]
table = sw.TabulatedC(grid, np.minimum.outer(grid, grid))
props = fixture().propagators(t_max=2., c_closed_form=table, cache_path=sys.argv[2])
assert loaded == [sys.argv[3]]
assert props.cache.C_value(0, 0.5, 0, 0.5)[0, 0] == 0.5
"""
    root = Path(sw.__file__).resolve().parents[1]
    child = subprocess.run(
        [sys.executable, "-B", "-c", code, __file__, str(tmp_path), cached.name],
        env=dict(os.environ, PYTHONPATH=str(root)),
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert (cached.read_bytes(), cached.stat().st_mtime_ns) == before
    values[1, 1] += 1
    changed = system.propagators(
        t_max=2.0, c_closed_form=sw.TabulatedC(grid, values), cache_path=tmp_path,
    )
    assert changed.cache.C_value(0, 0.5, 0, 0.5)[0, 0] == 1.0
    assert len(tuple(tmp_path.glob("*.joblib"))) == 2

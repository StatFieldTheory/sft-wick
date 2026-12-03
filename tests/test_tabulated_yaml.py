"""Tabulated workflow input snapshots and validation."""

from pathlib import Path
import os

import numpy as np
import pytest
import yaml

from sft_wick.workflow.config import ConfigError, check_before_run, load_workflow_config, run_workflow
from sft_wick.workflow.resource_compare import _known_files
from sft_wick.workflow.schema import resolved_config


def _config(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    path = config_dir / "workflow.yaml"
    grid = np.array([0.5, 1.0, 1.5, 2.0])
    np.savez(config_dir / "r.npz", t_grid=grid, values=grid)
    np.savez(config_dir / "c.npz", t_grid=grid, values=np.minimum.outer(grid, grid))
    raw = {
        "system": {
            "field": {"name": "phi", "n_components": 1},
            "t_min": 0.5,
            "linear": {"type": "tabulated", "path": "r.npz"},
            "noise": {"kappa2": {
                "type": "separable_translation",
                "temporal": {"type": "exponential", "lam": 0.0, "sigma_t": 1.0},
                "spatial": {"type": "exponential", "sigma_x": 1.0},
            }},
            "vertices": [{"name": "quartic", "coupling": [[[[-1.0]]]]}],
        },
        "expand": {"observable": ["phi(x)", "phi(y)"], "orders": [0, 1]},
        "propagators": {"t_max": 2.0, "c_table": {"path": "c.npz"}},
        "sweep": {
            "method": "gauss_legendre", "n_gauss": 12, "t_final_grid": [2.0],
            "positions_grid": {"x": [0.0], "y": [0.0]},
            "component_tuples": [[0, 0]],
        },
    }
    path.write_text(yaml.safe_dump(raw))
    return path, raw, grid


def test_relative_npz_is_a_snapshot_of_the_tables_used_by_the_workflow(tmp_path, monkeypatch):
    path, raw, grid = _config(tmp_path)
    monkeypatch.chdir(tmp_path)
    cfg = load_workflow_config(path)
    doc = resolved_config(cfg)
    assert doc["system"]["linear"]["path"] == str(path.parent / "r.npz")
    assert doc["propagators"]["c_table"]["path"] == str(path.parent / "c.npz")
    assert _known_files(raw, path.parent) == {path.parent / "r.npz", path.parent / "c.npz"}
    # Same file name and shape, different data. Already-loaded configs
    # still describe the snapshot used by their checks and their run.
    np.savez(path.parent / "c.npz", t_grid=grid, values=2 * np.minimum.outer(grid, grid))
    _, old = run_workflow(cfg, progress=False)
    _, fresh = run_workflow(load_workflow_config(path), progress=False)
    first_order = -6 / 4 * (2**5 - 0.5**5) / 5
    np.testing.assert_allclose(old["value"], [2, first_order], rtol=1e-13, atol=0.)
    np.testing.assert_allclose(fresh["value"], [4, 4 * first_order], rtol=1e-13, atol=0.)


def test_invalid_npz_or_ambiguous_covariance_source_reports_the_yaml_key(tmp_path):
    path, raw, grid = _config(tmp_path)
    file = path.parent / "bad.npz"
    for values in ({"wrong": grid}, {"values": np.array([{}, {}], dtype=object)}):
        np.savez(file, t_grid=grid, **values)
        with pytest.raises(ConfigError) as exc:
            load_workflow_config(path, {"propagators.c_table.path": "bad.npz"})
        assert exc.value.path == "propagators.c_table.path"
    with file.open("wb") as destination:
        np.save(destination, grid)
    with pytest.raises(ConfigError, match="expected an .npz archive"):
        load_workflow_config(path, {"system.linear.path": "bad.npz"})
    raw["propagators"]["c_closed_form_module"] = "also.py"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="choose one covariance source"):
        load_workflow_config(path)


def test_tabulation_horizon_and_destinations_are_checked_before_the_run(tmp_path, monkeypatch):
    path, raw, _ = _config(tmp_path)
    monkeypatch.chdir(path.parent)
    with pytest.raises(ConfigError) as exc:
        cfg = load_workflow_config(path, {"sweep.t_final_grid": [float(np.nextafter(2.0, np.inf))]})
        check_before_run(cfg)
    assert exc.value.path == "sweep.t_final_grid[0]"

    c_path = Path("c.npz")
    before = c_path.read_bytes()
    raw["output"] = [{"type": "npz", "path": "c"}]
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="overwrite an input propagator table"):
        check_before_run(load_workflow_config(path))
    os.link(c_path, "cache.joblib")
    raw.pop("output")
    raw["propagators"]["cache_path"] = "cache.joblib"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="overwrite an input propagator table"):
        check_before_run(load_workflow_config(path))
    assert c_path.read_bytes() == before

    grid = np.array([-1.0, 0.0, 1.0, 2.0])
    np.savez(c_path, t_grid=grid, values=np.minimum.outer(grid + 1, grid + 1))
    raw["system"]["t_min"] = -1.0
    raw["propagators"].pop("cache_path")
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="nonnegative times"):
        check_before_run(load_workflow_config(path))

    raw["system"]["t_min"] = 0.0
    raw["expand"] = {"observable": ["phi(x)", "psi(y)"], "orders": [0]}
    raw["sweep"]["external_times_grid"] = {"x": [1.0], "y": [0.0]}
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError) as exc:
        check_before_run(load_workflow_config(path))
    assert exc.value.path == "sweep.external_times_grid.y"
    cfg = load_workflow_config(path, {"sweep.external_times_grid.x": [0.0]})
    check_before_run(cfg)


def test_a_time_weighted_leg_counts_as_integrated(tmp_path):
    """A leg sweep.functionals weights is integrated from t_min, as one in
    integrate_over is, and TabulatedR reads no time below 0."""
    path, raw, _ = _config(tmp_path)
    grid = np.array([-1.0, 0.0, 1.0, 2.0])
    np.savez(path.parent / "c.npz", t_grid=grid, values=np.minimum.outer(grid + 1, grid + 1))
    raw["system"]["t_min"] = -1.0
    raw["expand"] = {"observable": ["phi(x)", "psi(y)"], "orders": [0]}
    path.write_text(yaml.safe_dump(raw))
    check_before_run(load_workflow_config(path))
    weighted = {"sweep.functionals.x.time_weight.weight": 1.0}
    with pytest.raises(ConfigError, match="nonnegative times"):
        check_before_run(load_workflow_config(path, weighted))

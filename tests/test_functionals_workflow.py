"""``sweep.functionals`` in YAML: the parse, the checks before a run, the
dry run, run records, and the entry points that refuse it."""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import pandas as pd
import pytest
import yaml

from sft_wick.workflow import ExternalFunctional, Readout, TimeWeight
from sft_wick.workflow import config as cf
from sft_wick.workflow.cli import main

WEIGHTS = '''
import numpy as np


def bump(t):
    return np.exp(-(t - 1.0) ** 2) * (1.0 + 0.3 * t)
'''


def _bump():
    space: dict = {}
    exec(WEIGHTS, space)
    return space["bump"]


def _doc() -> dict:
    """Two points and two components, both legs read out, x weighted over
    its own time."""
    return {
        "system": {
            "field": {"name": "phi", "n_components": 2},
            "linear": {"type": "diagonal", "gamma": [0.9, 1.3]},
            "t_min": 0.2,
            "vertices": [{"name": "F", "coupling": [
                [[0.0, 0.0], [0.0, 1.0]], [[0.0, 0.5], [0.5, 0.0]]]}],
            "noise": {"kappa2": {
                "type": "separable_translation",
                "temporal": {"type": "exponential", "lam": 0.05, "sigma_t": 0.3},
                "spatial": {"type": "exponential", "sigma_x": 1.0}}},
        },
        "expand": {"observable": ["phi_a(x)", "phi_b(y)"], "orders": [0, 2]},
        "propagators": {"t_max": 2.0, "n_grid_t": 24},
        "sweep": {
            "positions_grid": {"x": [0.0], "y": [0.5]},
            "t_final_grid": [1.5, 2.0],
            "method": "gauss_legendre",
            "n_gauss": 6,
            "gl_error": True,
            "functionals": {
                "x": {
                    "time_weight": {
                        "weight_module": "weights.py", "weight_attr": "bump",
                        "support": [0.6, 1.9], "breakpoints": [1.1], "t_final": "any",
                    },
                    "readout": [1.0, -0.4],
                },
                "y": {"readout": [0.3, 1.0]},
            },
        },
    }


def _write(tmp_path: Path, doc: dict, name: str = "c.yaml") -> Path:
    (tmp_path / "weights.py").write_text(WEIGHTS)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def test_yaml_functionals_give_the_python_sweep(tmp_path):
    doc = _doc()
    doc["sweep"]["positions_grid"]["y"] = [0.5, 1.0]
    doc["sweep"]["n_jobs"] = 2
    # The weights multiply in the observable's order, which a record keeps.
    doc["sweep"]["functionals"] = dict(reversed(doc["sweep"]["functionals"].items()))
    cfg = cf.load_workflow_config(_write(tmp_path, doc))
    assert list(cfg.sweep.functionals) == ["x", "y"]
    sweep, totals = cf.run_workflow(cfg, progress=False)

    system = cf.build_system(cfg.system)
    expansion = system.expand(**cf.expand_kwargs(cfg))
    props = system.propagators(
        **cf.propagators_kwargs(cfg, cf._load_c_closed_form(cfg.propagators))
    )
    weight = TimeWeight(_bump(), support=(0.6, 1.9), breakpoints=(1.1,), t_final="any")
    functionals = {
        "x": ExternalFunctional(time_weight=weight, readout=Readout((1.0, -0.4))),
        "y": ExternalFunctional(readout=Readout((0.3, 1.0))),
    }
    direct = expansion.sweep(props, **{**cf.sweep_kwargs(cfg), "functionals": functionals})
    pd.testing.assert_frame_equal(
        pd.DataFrame(sweep.rows), pd.DataFrame(direct.rows), check_exact=True
    )
    assert sweep.readout == {"x": (1.0, -0.4), "y": (0.3, 1.0)}
    assert not {"a", "b"} & set(totals.columns)


FUNCTIONALS = ("sweep", "functionals")
WEIGHT_X = (*FUNCTIONALS, "x", "time_weight")


def _set(*path, value):
    def edit(doc):
        node = doc
        for step in path[:-1]:
            node = node[step]
        node[path[-1]] = value
    return edit


def _pop(*path):
    def edit(doc):
        node = doc
        for step in path[:-1]:
            node = node[step]
        del node[path[-1]]
    return edit


def _rename_point(old, new):
    def edit(doc):
        doc["expand"]["observable"] = [s.replace(f"({old})", f"({new})")
                                       for s in doc["expand"]["observable"]]
        for key in ("positions_grid", "functionals"):
            grid = doc["sweep"][key]
            grid[new] = grid.pop(old)
    return edit


REFUSALS = [
    ("breakpoint-text", [_set(*WEIGHT_X, "breakpoints", value=[1.1, "soon"])],
     "invalid_value", "sweep.functionals.x.time_weight.breakpoints[1]"),
    ("time-weight-key", [_set(*WEIGHT_X, "supprt", value=[0.6, 1.9])],
     "unknown_key", "sweep.functionals.x.time_weight.supprt"),
    ("entry-key", [_set(*FUNCTIONALS, "x", "readouts", value=[1.0, 0.0])],
     "unknown_key", "sweep.functionals.x.readouts"),
    ("unknown-point", [_set(*FUNCTIONALS, "z", value={"readout": [1.0, 0.0]})],
     "unknown_point", "sweep.functionals.z"),
    ("empty", [_set(*FUNCTIONALS, value={})], "invalid_value", "sweep.functionals"),
    ("null-time-weight", [_set(*WEIGHT_X, value=None)],
     "invalid_value", "sweep.functionals.x.time_weight"),
    ("weight-and-module", [_set(*WEIGHT_X, "weight", value=2.0)],
     "invalid_value", "sweep.functionals.x.time_weight.weight_module"),
    ("attr-without-module", [_pop(*WEIGHT_X, "weight_module")],
     "invalid_value", "sweep.functionals.x.time_weight.weight_attr"),
    ("support-order", [_set(*WEIGHT_X, "support", value=[1.9, 0.6])],
     "invalid_value", "sweep.functionals.x.time_weight.support"),
    ("readout-text", [_set(*FUNCTIONALS, "y", "readout", value=[0.3, "one"])],
     "invalid_value", "sweep.functionals.y.readout[1]"),
    ("readout-empty", [_set(*FUNCTIONALS, "y", "readout", value=[])],
     "invalid_value", "sweep.functionals.y.readout"),
    ("readout-length", [_set(*FUNCTIONALS, "y", "readout", value=[0.3])],
     "invalid_value", "sweep.functionals.y.readout"),
    # A set has no order, and the order of a read-out picks the components.
    ("readout-set", [_set(*FUNCTIONALS, "y", "readout", value={0.3, 1.0})],
     "invalid_value", "sweep.functionals.y.readout"),
    ("partial-readouts", [_pop(*FUNCTIONALS, "y")], "invalid_value", "sweep.functionals.y"),
    ("shared-letter", [_set("expand", "observable", value=["phi_a(x)", "phi_a(y)"])],
     "invalid_value", "expand.observable"),
    ("shared-point", [_set("expand", "observable", value=["phi_a(x)", "phi_b(x)"]),
                      _set("expand", "orders", value=[0]), _pop("sweep", "positions_grid", "y"),
                      _pop(*FUNCTIONALS, "y")],
     "invalid_value", "expand.observable"),
    ("integrate-over", [_set("sweep", "integrate_over", value=["y"])],
     "invalid_value", "sweep.integrate_over"),
    ("axis-with-readouts", [_set("sweep", "component_tuples", value=[[0, 0]])],
     "invalid_value", "sweep.component_tuples"),
    ("no-axis-without-readouts", [_pop(*FUNCTIONALS, "x", "readout"), _pop(*FUNCTIONALS, "y")],
     "invalid_value", "sweep.component_tuples"),
    ("exact", [_set("sweep", "method", value="exact"), _pop("sweep", "gl_error")],
     "invalid_value", "sweep.method"),
    ("enhanced", [_set("sweep", "gl_error", value="enhanced")], "invalid_value", "sweep.gl_error"),
    ("auto-with-readouts", [_set("sweep", "n_gauss", value="auto"), _pop("sweep", "gl_error")],
     "invalid_value", "sweep.n_gauss"),
    ("threads", [_set("sweep", "executor", value="threads")], "invalid_value", "sweep.executor"),
    ("pinned-weighted-leg", [_set("sweep", "external_times_grid", value={"x": [1.0]})],
     "invalid_value", "sweep.external_times_grid.x"),
    ("one-end-time", [_pop(*WEIGHT_X, "t_final")],
     "invalid_value", "sweep.functionals.x.time_weight.t_final"),
    ("other-end-time", [_set(*WEIGHT_X, "t_final", value=1.5)],
     "invalid_value", "sweep.functionals.x.time_weight.t_final"),
    ("plot-by-component", [_set("output", value=[
        {"type": "plot", "path": "p.png", "x": "t_final", "hue": "a"}])],
     "invalid_value", "output[0].hue"),
    # Read-outs leave no component column, so a point may be called a.
    ("point-named-a", [_rename_point("y", "a")], None, None),
]


@pytest.mark.parametrize(
    "edits,code,where", [pytest.param(*case[1:], id=case[0]) for case in REFUSALS]
)
def test_functionals_refusals_name_their_key(tmp_path, edits, code, where):
    doc = _doc()
    for edit in edits:
        edit(doc)
    path = _write(tmp_path, doc)
    if code is None:
        cf.check_before_run(cf.load_workflow_config(path))
        return
    with pytest.raises(cf.ConfigError) as info:
        cf.check_before_run(cf.load_workflow_config(path))
    assert (info.value.code, info.value.path) == (code, where), str(info.value)


def test_overrides_reach_functionals(tmp_path, capsys):
    jsonschema = pytest.importorskip("jsonschema")
    from sft_wick.workflow.schema import workflow_json_schema

    doc = _doc()
    del doc["sweep"]["functionals"]["x"]["time_weight"]["t_final"]
    path = _write(tmp_path, doc)
    assert main(["validate", str(path)]) == 2
    assert "sweep.functionals.x.time_weight.t_final" in capsys.readouterr().err
    assert main(["validate", str(path), "-o", "sweep.functionals.x.time_weight.t_final=any"]) == 0
    cfg = cf.load_workflow_config(path, {
        "sweep.functionals.x.time_weight.t_final": "any",
        "sweep.functionals.y.time_weight.weight": 0.5,
    })
    assert cfg.sweep.functionals["y"] == ExternalFunctional(
        time_weight=TimeWeight(0.5), readout=Readout((0.3, 1.0)))

    validator = jsonschema.Draft202012Validator(workflow_json_schema())
    assert not list(validator.iter_errors(_doc()))
    doc["sweep"]["functionals"]["x"]["time_weight"]["supprt"] = [0.6, 1.9]
    assert list(validator.iter_errors(doc))


def test_dry_run_counts_read_outs_and_leaves(tmp_path, capsys):
    assert main(["run", str(_write(tmp_path, _doc())), "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "component_tuples=" not in printed
    assert "functionals={'x': {'time_weight':" in printed
    assert "read-outs: 4 component tuples" in printed
    found = re.search(r"leaves at the benchmark point: (\d+) \((\d+) without breakpoints\)",
                      printed)
    assert found, printed
    with_cuts, without = map(int, found.groups())
    assert with_cuts > without > 0


def test_dry_run_warns_as_the_run_does(tmp_path):
    """A weighted response leg is not held at t_final, so the estimate does
    not warn that every value is 0; held there, it does."""
    from sft_wick.workflow.estimate import estimate_cost

    doc = _doc()
    doc["expand"].update(observable=["phi_a(x)", "psi_b(y)"], orders=[0])
    doc["sweep"]["positions_grid"]["y"] = [0.0]  # R joins the two points
    doc["sweep"]["functionals"] = {
        "x": {"readout": [1.0, -0.4]},
        "y": {"time_weight": {"support": [0.6, 1.9]}, "readout": [0.3, 1.0]},
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimate_cost(cf.load_workflow_config(_write(tmp_path, doc)))
    assert not [w for w in caught if "response leg" in str(w.message)]
    del doc["sweep"]["functionals"]["y"]["time_weight"]
    with pytest.warns(UserWarning, match="response leg"):
        estimate_cost(cf.load_workflow_config(_write(tmp_path, doc)))


def _record_doc(tmp_path: Path) -> dict:
    """Points named like the file keys of a record, and the functionals
    written in another order than the observable's."""
    doc = _doc()
    doc["expand"]["observable"] = ["phi_a(module)", "phi_b(path)"]
    doc["sweep"]["positions_grid"] = {"path": [0.5], "module": [0.0]}
    doc["sweep"]["functionals"] = {
        "path": {"readout": [1.0, -0.4]},
        "module": {"time_weight": {"weight": 0.5, "support": [0.6, 1.9], "breakpoints": [1.1]},
                   "readout": [0.3, 1.0]},
    }
    doc["output"] = [{"type": "record", "path": str(tmp_path / "run.json")}]
    return doc


def test_record_with_functionals_replays(tmp_path, capsys):
    assert main(["run", str(_write(tmp_path, _record_doc(tmp_path))), "-q"]) == 0
    destination = tmp_path / "run.json"
    record = json.loads(destination.read_text())
    assert record["configuration"]["resolved"]["sweep"]["functionals"] == {
        "module": {
            "time_weight": {"weight": 0.5, "support": [0.6, 1.9], "breakpoints": [1.1],
                            "t_final": None},
            "readout": [0.3, 1.0],
        },
        "path": {"readout": [1.0, -0.4]},
    }
    assert record["results"]["component_keys"] == []
    destination.write_text(json.dumps(record, sort_keys=True))
    capsys.readouterr()
    assert main(["verify", str(destination), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["exact"]


def test_record_keeps_the_weight_module(tmp_path):
    from sft_wick.workflow.record import verify_run_record

    doc = _doc()
    doc["output"] = [{"type": "record", "path": str(tmp_path / "run.json")}]
    assert main(["run", str(_write(tmp_path, doc)), "-q"]) == 0
    record = json.loads((tmp_path / "run.json").read_text())
    assert sorted(record["configuration"]["source_files"]) == ["weights.py"]
    weight = record["configuration"]["resolved"]["sweep"]["functionals"]["x"]["time_weight"]
    assert (weight["weight"]["source"], weight["weight"]["qualname"]) == ("weights.py", "bump")
    assert verify_run_record(tmp_path / "run.json", trusted_source_root=tmp_path)["exact"]


def test_wickir_digest_follows_the_weighted_legs(tmp_path):
    from sft_wick.workflow.record import _diagram_digest

    def digest(*edits):
        doc = _doc()
        for edit in edits:
            edit(doc)
        cfg = cf.load_workflow_config(_write(tmp_path, doc))
        expansion = cf.build_system(cfg.system).expand(**cf.expand_kwargs(cfg))
        return _diagram_digest(cfg, expansion)

    plain = (_pop(*FUNCTIONALS), _set("sweep", "component_tuples", value=[[0, 1]]))
    assert digest() == digest(*plain, _set("sweep", "integrate_over", value=["x"]))
    assert digest(_pop(*FUNCTIONALS, "x", "time_weight")) == digest(*plain)


def test_mcp_and_serve_with_functionals(tmp_path):
    from sft_wick.mcp._tools import execute
    from sft_wick.workflow.record import prepare_replay_config

    doc = _doc()
    doc["sweep"]["functionals"]["x"]["time_weight"] = {"weight": 0.5, "support": [0.6, 1.9]}
    replay = prepare_replay_config(doc, [])
    replay["output"] = [{"type": "record", "path": "record.json"}]
    cfg = cf._parse_workflow(replay, tmp_path)
    described = execute("describe_system", cfg)["observable"]
    assert described["functionals"]["x"]["time_weight"]["weight"] == 0.5
    assert "sweep.functionals" in execute("simulate", cfg, {"t_final": 1.0})["reason"]
    with pytest.raises(ValueError, match="sweep.functionals"):
        execute("expand", cfg)
    assert execute("estimate_cost", cfg)["cost"]["n_readout_tuples"] == 4

    del replay["sweep"]["functionals"]
    replay["sweep"]["component_tuples"] = [[0, 1]]
    cost = execute("estimate_cost", cf._parse_workflow(replay, tmp_path))["cost"]
    assert not {"n_readout_tuples", "gl_leaves"} & set(cost)

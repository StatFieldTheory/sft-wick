"""The ``sft-wick`` command line: config errors, ``validate``, ``schema``
and ``--print-resolved``.

CL1 -- a config error ends the command with exit status 2 and one line on
       stderr that names the error code, the dotted path and, for a
       misspelt key, the key meant.  The four misspellings below used to
       end in a traceback with status 1 (and, before 0.7.0, to run).
CL2 -- ``validate`` parses the config and builds the System, so it also
       reports what only the build checks; every shipped config passes.
CL3 -- ``schema`` prints the JSON Schema.
CL4 -- ``--print-resolved`` prints every key with the value the run uses.
CL5 -- ``--override`` sets a key the file leaves out; a malformed or
       misspelt override is a config error.
CL6 -- ``SFT_WICK_STRICT=0`` turns an unknown key in the file into a
       one-line warning and ignores the key, as releases before 0.7.0 did;
       overrides stay strict.
CL7 -- the Python API raises :class:`ConfigError`, a ``ValueError``; an
       override error is also a ``KeyError``, as before.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import py_compile
import shutil
import subprocess
import sys
import tarfile
import warnings
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import yaml

from sft_wick.workflow import config as cf
from sft_wick.workflow.cli import main
from sft_wick.workflow.config import (ConfigError, ConfigWarning,
                                      load_workflow_config)
from sft_wick.workflow.schema import workflow_json_schema

ROOT = Path(__file__).resolve().parents[1]
QUICKSTART = ROOT / "examples" / "quickstart.yaml"


def _quickstart() -> dict:
    return yaml.safe_load(QUICKSTART.read_text())


def _write(tmp_path: Path, doc: dict, name: str = "c.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def test_run_record_replays_resolved_quickstart_and_checks_integrity(tmp_path, capsys):
    destination = tmp_path / "run.json"
    doc = _quickstart()
    doc["sweep"]["positions_grid"] = dict(reversed(list(doc["sweep"]["positions_grid"].items())))
    path = _write(tmp_path, doc)
    assert main(["run", str(path), "-q", "-o", "sweep.n_samples=64",
                 "-o", "output[0].type=record", "-o", f"output[0].path={destination}"]) == 0
    record = json.loads(destination.read_text())
    assert record["configuration"]["replay"]["sweep"]["n_samples"] == 64
    assert "c_table" not in record["configuration"]["resolved"]["propagators"]
    assert "executor" not in record["configuration"]["resolved"]["sweep"]
    assert len(record["config_sha256"]) == len(record["wickir_sha256"]) == 64
    assert record["schema"] == "sft-wick/run-record/v2"
    assert len(record["propagator_sha256"]) == len(record["build_sha256"]) == 64
    assert record["hash_spec"] == "sft-wick/canonical-json-sha256/v1"
    assert record["c_source"] == "closed_form:builtin"
    assert len(record["results"]["rows"]) == 84
    assert len(record["results"]["totals_records"]) == 24
    assert set(record["uncertainty_kind"]["rows"]) == {"qmc_legacy_error"}
    assert set(record["uncertainty_kind"]["totals_records"]) == {"not_estimated"}
    assert record["results"]["position_keys"] == ["y", "x"]
    destination.write_text(json.dumps(record, sort_keys=True))
    capsys.readouterr()
    assert main(["verify", str(destination), "--json"]) == 0
    comparison = json.loads(capsys.readouterr().out)
    assert comparison["exact"] and comparison["same_build"] is True
    assert comparison["replayed_build_sha256"] == record["build_sha256"]

    changed_identity = dict(record, propagator_sha256="0" * 64)
    destination.write_text(json.dumps(changed_identity))
    assert main(["verify", str(destination)]) == 2
    assert "propagator identity differs" in capsys.readouterr().err

    changed_build = dict(record, build_sha256="0" * 64)
    destination.write_text(json.dumps(changed_build))
    assert main(["verify", str(destination), "--json"]) == 0
    comparison = json.loads(capsys.readouterr().out)
    assert comparison["exact"] and comparison["same_build"] is False

    from sft_wick.workflow.record import _sha256

    legacy = copy.deepcopy(record)
    for key in ("hash_spec", "propagator_sha256", "build_sha256"):
        legacy.pop(key)
    legacy["schema"] = "sft-wick/run-record/v1"
    legacy["configuration"]["resolved"]["propagators"]["c_table"] = None
    legacy["configuration"]["resolved"]["sweep"]["executor"] = "loky"
    legacy["config_sha256"] = _sha256(legacy["configuration"])
    destination.write_text(json.dumps(legacy))
    assert main(["verify", str(destination), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["same_build"] is None

    legacy["configuration"]["resolved"]["sweep"]["executor"] = "threading"
    legacy["config_sha256"] = _sha256(legacy["configuration"])
    destination.write_text(json.dumps(legacy))
    assert main(["verify", str(destination)]) == 2
    assert "resolved workflow configuration differs" in capsys.readouterr().err

    bad_output = copy.deepcopy(record)
    bad_output["results"]["rows"][0]["value"] += 1.0
    destination.write_text(json.dumps(bad_output))
    assert main(["verify", str(destination)]) == 2
    assert "result mismatch" in capsys.readouterr().err

    bad_metadata = copy.deepcopy(record)
    bad_metadata["results"]["rows"][0]["a"] = False
    destination.write_text(json.dumps(bad_metadata))
    assert main(["verify", str(destination)]) == 2
    assert "ordered metadata differs" in capsys.readouterr().err

    bad_number = copy.deepcopy(record)
    bad_number["results"]["rows"][0]["value"] = 10**400
    destination.write_text(json.dumps(bad_number))
    assert main(["verify", str(destination)]) == 2
    assert "invalid run record results" in capsys.readouterr().err

    for representation in ("replay", "resolved"):
        changed = copy.deepcopy(record)
        changed["configuration"][representation]["system"]["vertices"][0]["coupling"][0][1][1] += 1.0
        destination.write_text(json.dumps(changed))
        assert main(["verify", str(destination)]) == 2
        assert "SHA-256 mismatch" in capsys.readouterr().err


def test_run_record_identity_without_functionals_is_unchanged(tmp_path):
    """The digests of releases before sweep.functionals: a record they wrote
    verifies only while the resolved config and both digests stay equal."""
    destination = tmp_path / "run.json"
    assert main(["run", str(QUICKSTART), "-q", "-o", "sweep.n_samples=64",
                 "-o", "output[0].type=record", "-o", f"output[0].path={destination}"]) == 0
    record = json.loads(destination.read_text())
    assert "functionals" not in record["configuration"]["resolved"]["sweep"]
    assert (record["config_sha256"], record["wickir_sha256"], record["propagator_sha256"]) == (
        "59e1914e7a006a8e802717e84c60812ed389cd825274dbbb38244697deda4e27",
        "fd7e9584dd0d995a9f573ff4444e2acaba551a517727c73a1b4922da857f525b",
        "9582fade6de4f59809bd9a505d25121ccd40ba8cbc9a05c7fd4e206f6972f2ad",
    )


def test_run_record_rejects_unreplayable_inputs_before_execution(tmp_path, monkeypatch, capsys):
    def cannot_load(*args, **kwargs):
        pytest.fail("external input must not be loaded for a record")

    monkeypatch.setattr(cf, "_load_callable_from_module", cannot_load)
    doc = _quickstart()
    doc["system"]["linear"].pop("gamma")
    doc["system"]["linear"]["gamma_module"] = "external.py"
    doc["output"] = [{"type": "record", "path": str(tmp_path / "run.json")}]
    assert main(["run", str(_write(tmp_path, doc)), "-q"]) == 2
    assert "cannot read run record source: external.py" in capsys.readouterr().err
    doc = _quickstart()
    doc["sweep"]["seed"] = None
    doc["output"] = [{"type": "record", "path": str(tmp_path / "run.json")}]
    assert main(["run", str(_write(tmp_path, doc)), "-q"]) == 2
    assert "requires an explicit seed for QMC" in capsys.readouterr().err

    monkeypatch.setenv("SFT_WICK_STRICT", "0")
    doc["sweep"]["seed"] = 42
    doc["system"]["t_mni"] = 1
    assert main(["run", str(_write(tmp_path, doc)), "-q"]) == 2
    assert "system.t_mni: unknown key" in capsys.readouterr().err
    assert not (tmp_path / "run.json").exists()


def test_source_run_record_replays_demo3_from_verified_bytes(tmp_path, monkeypatch, capfd):
    from sft_wick.workflow.record import verify_run_record

    fixture = ROOT / "examples" / "demo3"
    source_names = ("L2/c_closed_form.py", "L2/kappa2_general.py", "shot_noise.py")
    writer, reader = tmp_path / "writer", tmp_path / "reader"
    for root in (writer, reader):
        for source in source_names:
            target = root / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fixture / source, target)
    config = writer / "config_FK.yaml"
    shutil.copyfile(fixture / config.name, config)
    destination = tmp_path / "run.json"

    # Keep timestamp and length identical so a live file loader would use stale bytecode.
    stale = writer / "shot_noise.py"
    original = stale.read_bytes()
    stale.write_bytes(b'raise RuntimeError("stale source")\n'.ljust(len(original)))
    before = stale.stat()
    py_compile.compile(str(stale), doraise=True)
    stale.write_bytes(original)
    os.utime(stale, ns=(before.st_atime_ns, before.st_mtime_ns))
    monkeypatch.setitem(sys.modules, "shot_noise", ModuleType("shot_noise"))

    monkeypatch.chdir(tmp_path)
    overrides = {"expand.cache_path": None, "output[0].type": "record",
                 "output[0].path": destination.name, "output[1].path": "report.csv"}
    with pytest.raises(ValueError, match="via sft-wick run"):
        load_workflow_config(config, overrides)
    command = ["run", str(config), "-q"]
    for key, value in overrides.items():
        command.extend(["-o", f"{key}={json.dumps(value)}"])
    assert main(command) == 0
    assert (tmp_path / "report.csv").is_file()
    saved = json.loads(destination.read_text())
    assert sorted(saved["configuration"]["source_files"]) == list(source_names)
    assert saved["c_source"] == "closed_form:user"
    assert len(saved["results"]["rows"]) == 120
    assert len(saved["results"]["totals_records"]) == 60
    assert main(["verify", str(destination)]) == 2
    assert "supply --trusted-source-root" in capfd.readouterr().err
    assert verify_run_record(destination, trusted_source_root=reader)["exact"]
    (reader / "shot_noise.py").write_text("raise RuntimeError('changed source executed')\n")
    assert main(["verify", str(destination), "--trusted-source-root", str(reader)]) == 2
    assert "source SHA-256 mismatch: shot_noise.py" in capfd.readouterr().err


def test_run_record_accepts_array_overrides(tmp_path):
    doc = _quickstart()
    destination = tmp_path / "run.json"
    doc["output"] = [{"type": "record", "path": str(destination)}]
    cfg = load_workflow_config(_write(tmp_path, doc), {
        "sweep.t_final_grid": np.array([1.0, 2.0]),
        "sweep.n_samples": 64,
    })
    cf.run_workflow(cfg, progress=False)
    record = json.loads(destination.read_text())
    assert record["configuration"]["replay"]["sweep"]["t_final_grid"] == [1.0, 2.0]
    assert main(["verify", str(destination)]) == 0


def test_run_record_tags_nquad_absolute_estimates(tmp_path):
    fixture = ROOT / "tools" / "drift_corpus" / "brownian" / "gl.yaml"
    doc = yaml.safe_load(fixture.read_text())
    destination = tmp_path / "run.json"
    doc["sweep"]["method"] = "nquad"
    doc["output"] = [{"type": "record", "path": str(destination)}]
    assert main(["run", str(_write(tmp_path, doc)), "-q"]) == 0
    record = json.loads(destination.read_text())
    assert len(record["results"]["rows"]) == 2
    assert record["uncertainty_kind"]["rows"] == ["nquad_abs_error"] * 2
    assert record["uncertainty_kind"]["totals_records"] == ["not_estimated"] * 2


def test_record_preserves_axis_named_error_kind(tmp_path):
    doc = _quickstart()
    doc["expand"]["observable"][0] = "phi_a(error_kind)"
    doc["sweep"]["positions_grid"]["error_kind"] = doc["sweep"]["positions_grid"].pop("x")
    doc["sweep"]["n_samples"] = 64
    dest = tmp_path / "record.json"
    doc["output"] = [{"type": "record", "path": str(dest)}]
    assert main(["run", str(_write(tmp_path, doc)), "-q"]) == 0
    saved = json.loads(dest.read_text())
    assert all(row["error_kind"] == 0.0 for row in saved["results"]["rows"])
    assert set(saved["uncertainty_kind"]["rows"]) == {"qmc_legacy_error"}
    assert main(["verify", str(dest)]) == 0


@pytest.fixture
def oracle_pin(tmp_path):
    archive = tmp_path / "oracle.tar.gz"
    with tarfile.open(archive, "w:gz") as dist:
        for name in (
            "validation/__init__.py",
            "validation/modelspec.py",
            "validation/hierarchy.py",
            "examples/reference/ito_moments.py",
            "examples/reference/hormander_moments.py",
        ):
            dist.add(ROOT / name, arcname=f"source/{name}")
    return ["--oracle-sdist", str(archive), "--oracle-sha256", hashlib.sha256(archive.read_bytes()).hexdigest()]


def _reference_record(tmp_path, *, coefficient=False, temporal="exponential", functionals=None):
    doc = {
        "system": {
            "linear": {"type": "diagonal", "gamma": 0.0 if coefficient else 0.4},
            "t_min": 0.25,
            "noise": {
                "kappa2": {
                    "type": "separable_translation",
                    "temporal": {"type": temporal, "lam": 0.0, "sigma_t": 1.0},
                    "spatial": {"type": "exponential", "sigma_x": 1.0},
                },
                "sigma2": {"type": "constant", "amplitude": 0.7},
            },
        },
        "expand": {"observable": ["phi(x)", "phi(y)"], "orders": [0]},
        "propagators": {"t_max": 2.0},
        "sweep": {
            "positions_grid": {"x": [0.0], "y": [0.0]},
            "t_final_grid": [1.55],
            "component_tuples": [[0, 0]],
            "method": "gauss_legendre",
            "n_gauss": 12,
            "gl_error": "enhanced",
        },
        "output": [{"type": "record", "path": str(tmp_path / "record.json")}],
    }
    if coefficient:
        doc["system"]["vertices"] = [{"name": "F", "coupling": [[[0.4]]]}]
        doc["expand"] = {"observable": ["phi(x)"], "orders": [1]}
        doc["sweep"]["positions_grid"].pop("y")
        doc["sweep"]["component_tuples"] = [[0]]
    if functionals is not None:
        doc["sweep"].update(functionals=functionals, gl_error=True)
    assert main(["run", str(_write(tmp_path, doc)), "-q"]) == 0
    return tmp_path / "record.json"


@pytest.mark.parametrize("coefficient", [False, True])
def test_run_record_reference_agrees_with_pinned_hierarchy(tmp_path, capsys, oracle_pin, coefficient):
    record = _reference_record(tmp_path, coefficient=coefficient)
    capsys.readouterr()
    assert main(["reference-check", str(record), *oracle_pin]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "exact_reference_agreed"
    assert report["oracle_sha256"] == oracle_pin[-1]
    row, = report["rows"]
    if coefficient:
        assert row["quantity"] == "perturbative_coefficient"
        assert row["reference"] == pytest.approx(0.4 * 0.7 * 1.3**2 / 2, abs=1e-14)
    else:
        assert row["quantity"] == "finite_linear_moment"
        assert row["reference"] == pytest.approx(-0.7 * math.expm1(-0.8 * 1.3) / 0.8, abs=1e-14)


def test_run_record_reference_refuses_wrong_value_or_pin(tmp_path, capsys, oracle_pin):
    record = _reference_record(tmp_path)
    capsys.readouterr()
    saved = json.loads(record.read_text())
    saved["results"]["totals_records"][0].update(value=2.0, error=1e8)
    record.write_text(json.dumps(saved))
    assert main(["reference-check", str(record), *oracle_pin]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == report["rows"][0]["status"] == "unverified"
    assert report["reason"] == "reference_mismatch"
    assert main(["reference-check", str(record), *oracle_pin[:-1], "0" * 64]) == 2
    assert "oracle sdist SHA-256 mismatch" in capsys.readouterr().err
    saved["results"]["totals_records"][0]["t_final"] += 1.0
    record.write_text(json.dumps(saved))
    assert main(["reference-check", str(record), *oracle_pin]) == 2
    assert "recorded totals do not cover the declared sweep" in capsys.readouterr().err
    saved["results"]["totals_columns"].remove("value")
    saved["results"]["totals_records"][0]["value"] = True
    record.write_text(json.dumps(saved))
    assert main(["reference-check", str(record), *oracle_pin]) == 2
    assert "invalid run record results" in capsys.readouterr().err


def test_run_record_reference_is_unverified_without_supported_oracle(tmp_path, capsys, oracle_pin):
    record = _reference_record(tmp_path, temporal="gaussian")
    capsys.readouterr()
    assert main(["reference-check", str(record)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "unverified"
    assert main(["reference-check", str(record), *oracle_pin]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "unverified"
    assert "requires an exponential temporal kernel" in report["reason"]


def test_run_record_reference_is_unverified_with_functionals(tmp_path, capsys, oracle_pin):
    """The oracle knows fixed-time legs only; a weighted leg must not be
    compared with its unweighted moment."""
    record = _reference_record(tmp_path, functionals={"x": {"time_weight": {}}})
    capsys.readouterr()
    assert main(["reference-check", str(record), *oracle_pin]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "unverified"
    assert "sweep.functionals" in report["reason"]


def _misspelt(where: tuple, old: str, new: str) -> dict:
    doc = _quickstart()
    node = doc
    for step in where:
        node = node[step]
    node[new] = node.pop(old) if old in node else 0.5
    return doc


#: The misspellings that used to run, one per block: (block, key, typo).
WITNESSES = [
    ((("system",), "t_min", "t_mni")),
    ((("sweep",), "n_samples", "n_sampels")),
    ((("propagators",), "n_grid_t", "n_grid_tt")),
    (((), "sweep", "swep")),
    ((("expand",), "diag_C", "diag_c")),
    ((("system", "noise", "kappa2", "temporal"), "sigma_t", "sigma_tt")),
    ((("output", 0), "format", "fromat")),
]


def _dotted(where: tuple, key: str) -> str:
    out = ""
    for step in where + (key,):
        out += f"[{step}]" if isinstance(step, int) else (
            f".{step}" if out else str(step))
    return out


def _one_line(text: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    assert len(lines) == 1, lines
    return lines[0]


# ---------------------------------------------------------------------------
# CL1
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("command", [["validate"], ["run", "--dry-run", "-q"]],
                         ids=["validate", "run"])
@pytest.mark.parametrize("where,key,typo", WITNESSES,
                         ids=[w[2] for w in WITNESSES])
def test_CL1_misspelt_key_exits_2_with_one_line(tmp_path, capsys, command,
                                                where, key, typo):
    path = _write(tmp_path, _misspelt(where, key, typo))
    status = main([command[0], str(path), *command[1:]])
    out = capsys.readouterr()
    assert status == 2
    line = _one_line(out.err)
    assert line.startswith("sft-wick: config error [unknown_key] ")
    assert f"{_dotted(where, typo)}: unknown key" in line
    assert f"'{key}'" in line
    assert "Traceback" not in out.err


def test_CL1_exit_status_reaches_the_shell(tmp_path):
    path = _write(tmp_path, _misspelt(("system",), "t_min", "t_mni"))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), env.get("PYTHONPATH", "")])
    done = subprocess.run(
        [sys.executable, "-m", "sft_wick.workflow.cli", "validate", str(path)],
        capture_output=True, text=True, env=env, cwd=tmp_path)
    assert done.returncode == 2
    assert _one_line(done.stderr) == (
        "sft-wick: config error [unknown_key] system.t_mni: unknown key; "
        "did you mean 't_min'?")


@pytest.mark.parametrize("command", [["validate"],
                                     ["validate", "--print-resolved"],
                                     ["run", "--dry-run", "-q"]],
                         ids=["validate", "print_resolved", "run"])
@pytest.mark.parametrize("head,grid", [
    ("", "positions_grid: {x: &g [0.0, *g], y: [0.5]}"),
    ("&r\n", "positions_grid: {x: [0.0, *r], y: [0.5]}"),
], ids=["list", "document"])
def test_CL1_a_file_whose_aliases_form_a_cycle_exits_2(tmp_path, capsys,
                                                       command, head, grid):
    """``validate`` used to pass these files; ``--print-resolved`` and
    ``run`` ended in a traceback."""
    text = QUICKSTART.read_text()
    old = "positions_grid: {x: [0.0], y: [0.0, 0.5, 1.5]}"
    assert old in text
    path = tmp_path / "c.yaml"
    path.write_text(head + text.replace(old, grid))
    status = main([command[0], str(path), *command[1:]])
    out = capsys.readouterr()
    assert status == 2
    assert _one_line(out.err) == (
        "sft-wick: config error [invalid_value] sweep.positions_grid.x[1]: "
        "an alias here makes a value hold itself")


def test_CL1_a_value_that_expands_is_one_short_line(tmp_path, capsys):
    """``seed`` holds a list of 2**18 pairs from one line of YAML."""
    levels = ", ".join(f"&g{i} [*g{i - 1}, *g{i - 1}]" for i in range(1, 19))
    text = QUICKSTART.read_text()
    assert "seed: 42" in text
    path = tmp_path / "c.yaml"
    path.write_text(text.replace(
        "seed: 42", f"seed: [&g0 [0.0, 1.0], {levels}]"))
    assert main(["validate", str(path)]) == 2
    line = _one_line(capsys.readouterr().err)
    assert line.startswith("sft-wick: config error [invalid_value] sweep.seed")
    assert len(line) < 2000


def test_CL1_a_value_error_is_one_line_too(tmp_path, capsys):
    doc = _quickstart()
    doc["sweep"]["method"] = "gauss_legendr"
    status = main(["validate", str(_write(tmp_path, doc))])
    line = _one_line(capsys.readouterr().err)
    assert status == 2
    assert line.startswith("sft-wick: config error [invalid_value] "
                           "sweep.method: ")
    assert "did you mean 'gauss_legendre'?" in line


def test_CL1_unreadable_files_are_config_errors(tmp_path, capsys):
    assert main(["validate", str(tmp_path / "missing.yaml")]) == 2
    assert "[read_error]" in _one_line(capsys.readouterr().err)
    bad = tmp_path / "bad.yaml"
    bad.write_text("system: [unclosed\n")
    assert main(["validate", str(bad)]) == 2
    assert "[read_error]" in _one_line(capsys.readouterr().err)
    empty = tmp_path / "empty.yaml"
    empty.write_text("")
    assert main(["validate", str(empty)]) == 2
    assert "[invalid_value] config: " in _one_line(capsys.readouterr().err)


# ---------------------------------------------------------------------------
# CL2
# ---------------------------------------------------------------------------

def _shipped_configs() -> list[Path]:
    paths = sorted(p for p in (ROOT / "examples").rglob("*.yaml")
                   if "sweep" in (yaml.safe_load(p.read_text()) or {}))
    paths.append(ROOT / "src" / "sft_wick" / "workflow" / "quickstart.yaml")
    return paths


@pytest.mark.parametrize("path", _shipped_configs(),
                         ids=lambda p: str(p.relative_to(ROOT)))
def test_CL2_every_shipped_config_is_valid(capsys, path):
    assert main(["validate", str(path)]) == 0
    assert _one_line(capsys.readouterr().out) == f"[sft-wick] valid: {path}"


def test_CL2_validate_runs_the_build_checks(tmp_path, capsys):
    """A kernel parameter is checked when the System is built, which
    loading the file alone does not do."""
    doc = _quickstart()
    doc["system"]["noise"]["kappa2"]["temporal"]["sigma_t"] = 0.0
    path = _write(tmp_path, doc)
    load_workflow_config(path)  # loads
    assert main(["validate", str(path)]) == 2
    line = _one_line(capsys.readouterr().err)
    assert line.startswith("sft-wick: config error [invalid_value] ")
    assert "system.noise.kappa2.temporal.sigma_t: must be positive" in line


def test_CL2_an_empty_axis_is_named_under_iso_C(tmp_path, capsys):
    """The isotropy check read the first value of each axis before the axes
    were checked, so this ended in an ``IndexError``."""
    doc = _quickstart()
    doc["expand"]["iso_C"] = True
    point = next(iter(doc["sweep"]["positions_grid"]))
    doc["sweep"]["positions_grid"][point] = []
    assert main(["validate", str(_write(tmp_path, doc))]) == 2
    line = _one_line(capsys.readouterr().err)
    assert f"sweep.positions_grid.{point}: is an empty list" in line


# ---------------------------------------------------------------------------
# CL3
# ---------------------------------------------------------------------------

def test_CL3_schema_command_prints_the_schema(capsys):
    assert main(["schema"]) == 0
    assert json.loads(capsys.readouterr().out) == workflow_json_schema()


# ---------------------------------------------------------------------------
# CL4
# ---------------------------------------------------------------------------

def _resolved(capsys, path: Path, *extra: str) -> dict:
    assert main(["validate", str(path), "--print-resolved", *extra]) == 0
    return yaml.safe_load(capsys.readouterr().out)


def _fields(cls) -> set:
    import dataclasses

    return {f.name for f in dataclasses.fields(cls)}


def test_CL4_print_resolved_fills_every_default(capsys):
    doc = _resolved(capsys, QUICKSTART)
    assert set(doc) == {"system", "expand", "propagators", "sweep", "output"}
    assert set(doc["expand"]) == _fields(cf.ExpandConfig)
    assert set(doc["propagators"]) == _fields(cf.PropagatorsConfig)
    assert set(doc["sweep"]) == (_fields(cf.SweepConfig) - {"component_pairs"}
                                 ) | {"component_tuples"}
    assert all(set(o) == _fields(cf.OutputConfig) for o in doc["output"])
    assert doc["sweep"]["method"] == "qmc_vectorized"
    assert doc["sweep"]["n_samples"] == 4096
    assert doc["sweep"]["component_tuples"] == [[0, 0], [1, 1]]
    assert doc["expand"]["target"] == "moment"
    assert doc["propagators"]["c_method"] == "auto"
    system = doc["system"]
    assert system["field"] == {"name": "phi", "n_components": 2}
    assert system["t_min"] == 0.0
    assert system["noise"]["sigma2"] is None
    assert system["linear"] == {"type": "diagonal", "gamma": [1.0, 1.0],
                                "n_grid_cache": 200, "t_max_cache": 100.0,
                                "t_min_cache": 0.0}
    vertex = system["vertices"][0]
    assert vertex["coupling_vectorized"] is False and vertex["rank"] is None
    assert system["nonlocal_vertices"] == []


def test_CL4_print_resolved_shows_derived_grids_and_overrides(tmp_path,
                                                              capsys):
    doc = _quickstart()
    del doc["propagators"]["n_grid_t"]
    doc["propagators"]["dt"] = 0.1
    path = _write(tmp_path, doc)
    out = _resolved(capsys, path, "--override", "sweep.seed=7")
    assert out["propagators"]["dt"] == 0.1
    assert out["propagators"]["n_grid_t"] == math.ceil(5.0 / 0.1)
    assert out["system"]["linear"]["n_grid_cache"] == math.ceil(100.0 / 0.1)
    assert out["sweep"]["seed"] == 7


@pytest.mark.parametrize("path", _shipped_configs(),
                         ids=lambda p: str(p.relative_to(ROOT)))
def test_CL4_every_shipped_config_resolves(capsys, path):
    doc = _resolved(capsys, path)
    cfg = load_workflow_config(path)
    assert doc["sweep"]["t_final_grid"] == list(cfg.sweep.t_final_grid)
    assert doc["expand"]["orders"] == list(cfg.expand.orders)
    for vertex in doc["system"]["nonlocal_vertices"]:
        coupling = vertex["coupling"]
        assert isinstance(coupling, list) or coupling.startswith("<callable ")


def test_CL4_run_prints_the_resolved_config(tmp_path, capsys, monkeypatch):
    from sft_wick.workflow import estimate

    class _Estimate:
        def summary(self):
            return "[sft-wick] estimate: skipped"

    monkeypatch.setattr(estimate, "estimate_cost", lambda cfg, **kwargs: _Estimate())
    status = main(["run", str(QUICKSTART), "--dry-run", "-q",
                   "--print-resolved"])
    out = capsys.readouterr().out
    assert status == 0
    head, _, rest = out.partition("[sft-wick] resolved config:\n")
    assert rest
    body = rest.split("[sft-wick] system:")[0]
    assert yaml.safe_load(body)["sweep"]["method"] == "qmc_vectorized"


def _leaves(value, path: str = "") -> dict:
    """``{dotted path: value}`` of every value of a nested config."""
    if isinstance(value, dict):
        items = [(f"{path}.{k}" if path else str(k), v)
                 for k, v in value.items()]
    elif isinstance(value, list):
        items = [(f"{path}[{i}]", v) for i, v in enumerate(value)]
    else:
        return {path: value}
    return {k: v for key, item in items for k, v in _leaves(item, key).items()}


def test_CL4_run_prints_only_the_path_an_override_names(tmp_path, capsys,
                                                        monkeypatch):
    """``y`` is an alias of ``x`` in the file.  ``sft-wick run`` with an
    override of one entry of ``y`` prints that entry changed and nothing
    else, and prints what the file with the alias written out and the entry
    edited prints."""
    from sft_wick.workflow import estimate

    class _Estimate:
        def summary(self):
            return "[sft-wick] estimate: skipped"

    monkeypatch.setattr(estimate, "estimate_cost", lambda cfg, **kwargs: _Estimate())

    def printed(text: str, *extra: str) -> dict:
        path = tmp_path / "c.yaml"
        path.write_text(text)
        status = main(["run", str(path), "--dry-run", "-q",
                       "--print-resolved", *extra])
        out = capsys.readouterr().out
        assert status == 0
        body = out.partition("[sft-wick] resolved config:\n")[2]
        return yaml.safe_load(body.split("[sft-wick] system:")[0])

    text = QUICKSTART.read_text()
    grid = "positions_grid: {x: [0.0], y: [0.0, 0.5, 1.5]}"
    assert grid in text
    aliased = text.replace(grid, "positions_grid: {x: &g [0.0, 0.5, 1.5], y: *g}")
    edited = text.replace(
        grid, "positions_grid: {x: [0.0, 0.5, 1.5], y: [0.0, 0.7, 1.5]}")

    before = _leaves(printed(aliased))
    after = printed(aliased, "--override", "sweep.positions_grid.y[1]=0.7")
    changed = {k for k, v in _leaves(after).items() if before[k] != v}
    assert changed == {"sweep.positions_grid.y[1]"}
    assert after == printed(edited)


# ---------------------------------------------------------------------------
# CL5
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("override,field,value", [
    ("system.t_min=0.25", ("system", "t_min"), 0.25),
    ("expand.iso_C=true", ("expand", "iso_C"), True),
    ("propagators.c_method=gauss_legendre", ("propagators", "c_method"),
     "gauss_legendre"),
    ("expand.target=connected", ("expand", "target"), "connected"),
    ("sweep.method=gauss_legendre", ("sweep", "method"), "gauss_legendre"),
])
def test_CL5_override_sets_a_key_the_file_leaves_out(capsys, override, field,
                                                     value):
    """Each override here used to raise ``KeyError: override key ... does
    not exist in config`` (all but ``sweep.method``)."""
    assert main(["validate", str(QUICKSTART), "--override", override]) == 0
    cfg = load_workflow_config(QUICKSTART, overrides={".".join(field): value})
    block = getattr(cfg, field[0])
    assert getattr(block, field[1]) == value


def test_CL5_override_of_dt_matches_editing_the_file(tmp_path):
    doc = _quickstart()
    del doc["propagators"]["n_grid_t"]
    path = _write(tmp_path, doc)
    by_override = load_workflow_config(path, overrides={"propagators.dt": 0.1})
    doc["propagators"]["dt"] = 0.1
    by_edit = load_workflow_config(_write(tmp_path, doc, "edited.yaml"))
    assert by_override.propagators == by_edit.propagators
    assert by_override.system.linear == by_edit.system.linear


@pytest.mark.parametrize("override,code,fragment", [
    ("sweep.seed", "override_syntax", "KEY=VALUE"),
    ("sweep..seed=1", "override_syntax", "sweep..seed"),
    ("sweep.methd=nquad", "unknown_key", "did you mean 'method'?"),
    ("system.t_mni=0.5", "unknown_key", "did you mean 't_min'?"),
    ("output[3].path=x.md", "override_path", "output[3]"),
    ("system[0].linear=1", "override_path", "system[0]"),
    ("sweep.seed.x=1", "override_path", "sweep.seed"),
])
def test_CL5_bad_override_is_a_config_error(capsys, override, code, fragment):
    status = main(["validate", str(QUICKSTART), "--override", override])
    line = _one_line(capsys.readouterr().err)
    assert status == 2
    assert f"[{code}]" in line and fragment in line, line


# ---------------------------------------------------------------------------
# CL6
# ---------------------------------------------------------------------------

def test_CL6_strict_off_warns_and_ignores_the_key(tmp_path, capsys,
                                                  monkeypatch):
    monkeypatch.setenv("SFT_WICK_STRICT", "0")
    path = _write(tmp_path, _misspelt(("system",), "t_min", "t_mni"))
    assert main(["validate", str(path)]) == 0
    out = capsys.readouterr()
    assert _one_line(out.err) == (
        "sft-wick: config warning [unknown_key] system.t_mni: unknown key, "
        "ignored because SFT_WICK_STRICT=0; did you mean 't_min'?")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cfg = load_workflow_config(path)
    assert [w.category for w in caught] == [ConfigWarning]
    clean = load_workflow_config(_write(tmp_path, _quickstart(), "clean.yaml"))
    assert cfg.system.t_min == clean.system.t_min == 0.0
    for block in ("expand", "propagators", "sweep", "output"):
        assert getattr(cfg, block) == getattr(clean, block), block
    assert cfg.system.linear == clean.system.linear


@pytest.mark.parametrize("setting,shown", [
    ("off", "off"), (" No ", "No"), ("FALSE", "FALSE"),
])
def test_CL6_the_warning_names_the_setting_given(tmp_path, capsys, monkeypatch,
                                                 setting, shown):
    """The warning said ``SFT_WICK_STRICT=0`` whatever word turned it off."""
    monkeypatch.setenv("SFT_WICK_STRICT", setting)
    path = _write(tmp_path, _misspelt(("system",), "t_min", "t_mni"))
    assert main(["validate", str(path)]) == 0
    assert _one_line(capsys.readouterr().err).endswith(
        f"ignored because SFT_WICK_STRICT={shown}; did you mean 't_min'?")


def test_CL6_strict_off_does_not_relax_overrides(capsys, monkeypatch):
    monkeypatch.setenv("SFT_WICK_STRICT", "0")
    status = main(["validate", str(QUICKSTART), "--override",
                   "system.t_mni=0.5"])
    assert status == 2
    assert "[unknown_key]" in _one_line(capsys.readouterr().err)


@pytest.mark.parametrize("setting", ["1", "true", "", "yes"])
def test_CL6_any_other_setting_is_strict(tmp_path, capsys, monkeypatch,
                                         setting):
    monkeypatch.setenv("SFT_WICK_STRICT", setting)
    path = _write(tmp_path, _misspelt(("system",), "t_min", "t_mni"))
    assert main(["validate", str(path)]) == 2
    capsys.readouterr()


# ---------------------------------------------------------------------------
# CL7
# ---------------------------------------------------------------------------

def test_CL7_python_api_error_types(tmp_path):
    path = _write(tmp_path, _misspelt(("system",), "t_min", "t_mni"))
    with pytest.raises(ConfigError) as info:
        load_workflow_config(path)
    err = info.value
    assert isinstance(err, ValueError)
    assert (err.code, err.path, err.suggestions) == (
        "unknown_key", "system.t_mni", ("t_min",))
    with pytest.raises(KeyError) as info:
        load_workflow_config(QUICKSTART, overrides={"output[4].path": "x"})
    assert isinstance(info.value, ConfigError)
    assert info.value.code == "override_path"
    assert str(info.value).startswith("output[4]: ")


def test_CL7_ties_list_every_nearest_key(tmp_path):
    """A misspelling as close to two keys as to the one meant names both,
    so the key meant is always among the suggestions."""
    doc = _quickstart()
    doc["propagators"]["n_grid_q"] = doc["propagators"].pop("n_grid_t")
    with pytest.raises(ConfigError) as info:
        load_workflow_config(_write(tmp_path, doc))
    assert set(info.value.suggestions) == {"n_grid_t", "n_grid_r",
                                           "n_grid_x"}
    copy.deepcopy(info.value)  # an error survives copying and pickling


# ---------------------------------------------------------------------------
# CL8 -- what validate and run report before anything is computed
# ---------------------------------------------------------------------------

def _gamma_module(tmp_path: Path) -> Path:
    module = tmp_path / "gm.py"
    module.write_text("def gamma(t):\n    return [1.0, 1.0]\n")
    return module


def _bad_inputs(tmp_path: Path) -> dict:
    """Configs refused only when the System is built or by a check that
    used to come after the expansion, each with a fragment of the line."""
    out = {}
    doc = _quickstart()
    doc["system"]["noise"]["kappa2"]["temporal"]["sigma_t"] = 0.0
    out["kernel_value"] = (doc, "sigma_t: must be positive")
    doc = _quickstart()
    doc["system"]["noise"]["kappa2"]["type"] = "separable_translaton"
    out["kappa2_type"] = (doc, "kappa2.type")
    doc = _quickstart()
    _gamma_module(tmp_path)
    doc["system"]["linear"] = {"type": "diagonal", "gamma_module": "gm.py",
                               "gamma_attr": "nope"}
    out["missing_attribute"] = (doc, "'nope'")
    doc = _quickstart()
    doc["sweep"]["n_samples"] = float("inf")
    out["infinite_integer"] = (doc, "sweep.n_samples")
    doc = _quickstart()
    (tmp_path / "empty.npy").write_bytes(b"")
    doc["system"]["vertices"][0] = {"name": "F", "coupling_path": "empty.npy"}
    out["empty_npy"] = (doc, "empty.npy")
    doc = _quickstart()
    doc["sweep"]["orders"] = [4]
    out["sweep_order"] = (doc, "sweep.orders: order(s) [4] are not in the expansion")
    doc = _quickstart()
    doc["sweep"]["component_pairs"] = [[0, 7]]
    out["component_index"] = (doc, "sweep.component_tuples")
    doc = _quickstart()
    doc["expand"]["n_jobs"] = 2
    doc["sweep"]["n_jobs"] = 2
    out["nested_jobs"] = (doc, "exactly one of")
    doc = _quickstart()
    doc["propagators"]["c_closed_form_module"] = "absent_c.py"
    out["closed_form_module"] = (doc, "absent_c.py")
    doc = _quickstart()
    doc["sweep"]["external_times_grid"] = {"x": [1.0], "z": [1.0]}
    out["external_point"] = (doc, "[unknown_point] sweep.external_times_grid.z")
    doc = _quickstart()
    doc["output"][0]["format"] = "markdwon"
    out["table_format"] = (doc, "did you mean 'markdown'?")
    doc = _quickstart()
    doc["propagators"]["homogeneity"] = "rotatoin"
    out["homogeneity"] = (doc, "did you mean 'rotation'?")
    doc = _quickstart()
    doc["system"]["noise"]["sigma2"] = {"type": ["constant"], "amplitude": 0.1}
    out["unhashable_type"] = (doc, "system.noise.sigma2")
    return out


_BAD_CASES = ("closed_form_module", "component_index", "empty_npy",
              "external_point", "homogeneity", "infinite_integer",
              "kappa2_type", "kernel_value", "missing_attribute",
              "nested_jobs", "sweep_order", "table_format",
              "unhashable_type")


@pytest.mark.parametrize("command", [["validate"], ["run", "--dry-run", "-q"]],
                         ids=["validate", "run"])
@pytest.mark.parametrize("case", _BAD_CASES)
def test_CL8_refused_before_anything_runs(tmp_path, capsys, monkeypatch,
                                          command, case):
    """Each of these used to pass ``validate`` or end ``run`` in a
    traceback (the build errors, a module without the attribute, an
    infinite integer, an empty .npy file, an unhashable type), or to stop
    ``run`` only after the expansion or the whole sweep (the order, the
    component index, the nested jobs, the closed-form module, a point of
    external_times_grid, the table format, the homogeneity)."""
    from sft_wick.workflow import estimate

    def no_estimate(cfg):  # the estimate must not be reached
        raise AssertionError("the config passed the checks")

    monkeypatch.setattr(estimate, "estimate_cost", no_estimate)
    cases = _bad_inputs(tmp_path)
    assert set(cases) == set(_BAD_CASES)
    doc, fragment = cases[case]
    path = _write(tmp_path, doc)
    status = main([command[0], str(path), *command[1:]])
    out = capsys.readouterr()
    assert status == 2, out
    line = _one_line(out.err)
    assert line.startswith("sft-wick: config error [") and fragment in line, line


def test_CL8_print_resolved_shows_the_diag_C_the_run_uses(capsys):
    """``propagators.diag_C: false`` also sets ``expand.diag_C`` false in
    the run; the record used to show it true."""
    doc = _resolved(capsys, QUICKSTART, "--override",
                    "propagators.diag_C=false")
    assert doc["propagators"]["diag_C"] is False
    assert doc["expand"]["diag_C"] is False


def test_CL8_strict_off_leaves_ignored_keys_out_of_the_record(
        tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("SFT_WICK_STRICT", "0")
    doc = _quickstart()
    doc["system"]["linear"]["gamma_"] = 3.0
    doc["system"]["noise"]["kappa2"]["temporal"]["lamm"] = 9.0
    doc["system"]["vertices"][0]["ranc"] = 3
    doc["system"]["vertices"][0]["equal_time"] = "maybe"
    resolved = _resolved(capsys, _write(tmp_path, doc))
    system = resolved["system"]
    assert "gamma_" not in system["linear"]
    assert "lamm" not in system["noise"]["kappa2"]["temporal"]
    assert not {"ranc", "equal_time"} & set(system["vertices"][0])


# ---------------------------------------------------------------------------
# CL9 -- a malformed observable is a config error, in validate and in run
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("command", [["validate"], ["run", "--dry-run", "-q"]],
                         ids=["validate", "run"])
@pytest.mark.parametrize("entry,path,fragment", [
    ([], "expand.observable[0]", "[]"),
    ({}, "expand.observable[0]", "{}"),
    (3, "expand.observable[0]", "3"),
    (None, "expand.observable[0]", "None"),
    ("phi_a", "expand.observable[0]", "'phi_a'"),
    ("phi_a(x", "expand.observable[0]", "'phi_a(x'"),
    ("wrong_a(x)", "expand.observable", "matches neither"),
    ("phi(x)", "expand.observable", "omits a component index"),
], ids=repr)
def test_CL9_malformed_observable_exits_2_with_one_line(tmp_path, capsys,
                                                        monkeypatch, command,
                                                        entry, path, fragment):
    from sft_wick.workflow import estimate

    def no_estimate(cfg):  # the estimate must not be reached
        raise AssertionError("the config passed the checks")

    monkeypatch.setattr(estimate, "estimate_cost", no_estimate)
    doc = _quickstart()
    doc["expand"]["observable"][0] = entry
    status = main([command[0], str(_write(tmp_path, doc)), *command[1:]])
    out = capsys.readouterr()
    assert status == 2, out
    line = _one_line(out.err)
    assert line.startswith(f"sft-wick: config error [invalid_value] {path}: ")
    assert fragment in line, line


@pytest.mark.parametrize("command", [("validate",), ("run", "--dry-run")],
                         ids=lambda c: "-".join(c))
@pytest.mark.parametrize("text,reason", [
    ('observable: [!!bool "x", "phi_b(y)"]', "the file cannot be read: 'x'"),
    ('observable: [!!int "", "phi_b(y)"]', "the file cannot be read: "),
    ('observable: [!!timestamp "x", "phi_b(y)"]', "the file cannot be read: "),
    ('observable: [!!int "x", "phi_b(y)"]', "invalid literal for int()"),
    ('observable: [2001-13-45, "phi_b(y)"]', "month must be in 1..12"),
    ('observable: [!!timestamp {=: x}, "phi_b(y)"]', "the file cannot be read: "),
    ("observable: [1" + ":0" * 180 + '.0, "phi_b(y)"]', "too large"),
    ("observable: " + "[" * 600 + "1" + "]" * 600, "nested too deeply to read"),
], ids=["bool-tag", "int-tag", "timestamp-tag", "int-word", "bad-date",
        "timestamp-mapping", "sexagesimal-overflow", "too-deep"])
def test_CL10_a_value_yaml_cannot_read_exits_2_with_one_line(
        tmp_path, capsys, command, text, reason):
    """PyYAML's constructors raise ``KeyError``, ``IndexError``,
    ``AttributeError``, ``TypeError``, ``ValueError`` or ``OverflowError``
    on such a value, and none of them is a ``yaml.YAMLError``."""
    path = tmp_path / "c.yaml"
    path.write_text(QUICKSTART.read_text().replace(
        'observable: ["phi_a(x)", "phi_b(y)"]', text))
    status = main([command[0], str(path), *command[1:]])
    out = capsys.readouterr()
    assert status == 2, out
    line = _one_line(out.err)
    assert line.startswith("sft-wick: config error [read_error] "), line
    assert reason in line, line


def test_CL10_yaml_depth_counts_open_mappings_and_sequences():
    """Stop before stack exhaustion, counting neither siblings nor quoted brackets."""
    item = '[{k: ' * 209 + '"[[[["' + '}]' * 209
    text = f"{{items: [{item}, {item}]}}"  # 420 open collections at the deepest point
    assert len(cf._load_yaml(text)["items"]) == 2
    with pytest.raises(yaml.YAMLError, match="nested too deeply to read"):
        cf._load_yaml(f"[{text}]")


def test_CL10_a_file_of_another_encoding_exits_2_with_one_line(tmp_path, capsys):
    path = tmp_path / "c.yaml"
    path.write_bytes(QUICKSTART.read_bytes() + b"# caf\xe9\n")
    status = main(["validate", str(path)])
    out = capsys.readouterr()
    assert status == 2, out
    assert "config error [read_error] " in _one_line(out.err)


# ---------------------------------------------------------------------------
# One value per token, one rule per switch, the quickstart copy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key,token", [
    ("sweep.seed", "017"),
    ("sweep.seed", "0x10"),
    ("sweep.seed", "1:30"),
    ("sweep.n_samples", "1e3"),
    ("propagators.c_closed_form", "Off"),
    ("propagators.c_closed_form", "no"),
    ("propagators.c_closed_form", "NONE"),
    ("propagators.t_max", ".inf"),
])
def test_an_override_reads_a_token_as_the_file_does(tmp_path, key, token):
    from sft_wick.workflow.cli import _parse_overrides

    def outcome(path, overrides=None):
        try:
            cfg = load_workflow_config(path, overrides=overrides)
        except ConfigError as exc:
            return exc.detail
        return cfg.sweep.seed, cfg.sweep.n_samples, cfg.propagators

    section, leaf = key.split(".")
    doc = _quickstart()
    doc[section].pop(leaf, None)
    path = _write(tmp_path, doc)
    written = yaml.safe_dump(doc).replace(
        f"{section}:\n", f"{section}:\n  {leaf}: {token}\n", 1)
    file_path = tmp_path / "token.yaml"
    file_path.write_text(written)
    assert outcome(file_path) == outcome(path, _parse_overrides([f"{key}={token}"]))


@pytest.mark.parametrize("word,on", [
    ("false", False), ("OFF", False), (" no ", False), ("0", False),
    ("1", True), ("Yes", True), (" on", True), ("true", True),
    ("xyz", None), ("", None),
])
def test_env_switches_read_one_word_list(monkeypatch, word, on):
    from sft_wick import progress
    from sft_wick.workflow import cache
    from sft_wick.workflow.cli import _progress_setting

    for name in ("SFT_WICK_QUIET_CACHE", "SFT_WICK_PROGRESS", "SFT_WICK_STRICT"):
        monkeypatch.setenv(name, word)
    assert cache._reminder_quiet() is (on is True)
    assert progress.env_flag("SFT_WICK_PROGRESS") is on
    assert _progress_setting(type("Args", (), {"quiet": False})) is (on is not False)
    assert cf._strict_keys() is (on is not False)


def test_progress_none_inherits_and_nested_settings_unwind(monkeypatch):
    from sft_wick import progress

    monkeypatch.setenv("SFT_WICK_PROGRESS", "0")

    def callback(*_):
        pass

    with progress.progress(callback):
        with progress.progress(None):
            assert progress.current_setting() is callback
        with pytest.raises(RuntimeError, match="unwind"), progress.progress(False):
            assert progress.current_setting() is False
            raise RuntimeError("unwind")
        assert progress.current_setting() is callback
    assert progress.current_setting() is False


def test_any_thread_cap_silences_the_blas_tip(monkeypatch, capsys):
    from sft_wick.workflow import cli
    from sft_wick.workflow.resource_compare import _THREAD_ENV

    for name in _THREAD_ENV:
        monkeypatch.delenv(name, raising=False)
    cfg = load_workflow_config(QUICKSTART, overrides={"sweep.n_jobs": 2})
    cli._maybe_warn_blas_oversubscription(cfg)
    assert "tip" in capsys.readouterr().out
    monkeypatch.setenv("VECLIB_MAXIMUM_THREADS", "1")
    cli._maybe_warn_blas_oversubscription(cfg)
    assert capsys.readouterr().out == ""


def test_the_packaged_quickstart_is_the_example():
    packaged = ROOT / "src" / "sft_wick" / "workflow" / "quickstart.yaml"
    assert packaged.read_bytes() == QUICKSTART.read_bytes()


@pytest.mark.parametrize("token", ["[1,2]", "{a: 1}"])
def test_an_override_that_reads_as_a_list_or_mapping_stays_a_string(token):
    from sft_wick.workflow.cli import _coerce_scalar

    assert _coerce_scalar(token) == token


@pytest.mark.parametrize(
    "key, token",
    [("system.vertices", ""), ("system.noise.sigma2", ""), ("sweep.seed", "#x")],
)
def test_an_override_with_no_value_is_refused_not_read_as_null(tmp_path, capsys, key, token):
    """``system.vertices=$UNSET`` in a scan used to delete every vertex and
    exit 0.  ``null`` and ``~`` still state null."""
    path = _write(tmp_path, _quickstart())
    assert main(["validate", str(path), "--override", f"{key}={token}"]) == 2
    assert key in capsys.readouterr().err


@pytest.mark.parametrize(
    "token", ["---", "--- # x", "--- 1", "--- foo", "...", "1e3", "run #3.csv", "017"]
)
def test_an_override_reads_as_the_value_of_a_key_in_a_file(token):
    """A bare value was parsed as a whole document, where ``---`` is a marker
    and reads as null, so ``system.vertices=---`` deleted every vertex."""
    from sft_wick.workflow.cli import _coerce_scalar
    from sft_wick.workflow.config import _load_yaml

    assert _coerce_scalar(token) == _load_yaml(f"k: {token}")["k"]


@pytest.mark.parametrize("token", ["null", "~", "null # stated"])
def test_a_written_null_override_still_reads_as_null(token):
    from sft_wick.workflow.cli import _coerce_scalar

    assert _coerce_scalar(token) is None

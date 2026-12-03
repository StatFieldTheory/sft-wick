"""Capture and replay a declarative workflow run."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from ._record_sources import (
    portable_resolved, snapshot_sources, source_manifest, validate_source_manifest,
)
from .resource_compare import _numeric_result_fields, compare_results, encode_results


_SCHEMA_V1 = "sft-wick/run-record/v1"
_SCHEMA = "sft-wick/run-record/v2"
_HASH_SPEC = "sft-wick/canonical-json-sha256/v1"
_IDENTITY_FIELDS = {"hash_spec", "propagator_sha256", "build_sha256"}
_RTOL = 1e-12
_ATOL = 0.0
_RUNTIME_PACKAGES = ("numpy", "scipy", "pandas", "networkx", "joblib", "pynauty", "pyyaml")
_GRIDS = ("positions_grid", "external_times_grid")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha256(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _unique_object(fields):
    value = dict(fields)
    if len(value) != len(fields):
        raise ValueError("duplicate key in run record")
    return value


def _nonfinite(token):
    raise ValueError(f"invalid JSON number in run record: {token}")


def prepare_replay_config(data, module_names=None):
    """Snapshot declarative input before parsing and exclude all output effects."""
    from .config import refuse_unbounded

    if not isinstance(data, dict):
        raise ValueError("recorded configuration must be a mapping")
    replay = {**data, "output": []}
    refuse_unbounded(replay)
    seen = set()
    items = [(replay, "root")]
    while items:
        item, scope = items.pop()
        key_id = (id(item), scope)
        if not isinstance(item, (dict, list, tuple)) or key_id in seen:
            continue
        seen.add(key_id)
        if isinstance(item, (list, tuple)):
            items.extend((value, None) for value in item)
            continue
        for key, value in item.items():
            if not isinstance(key, str):
                raise ValueError("recorded configuration keys must be strings")
            if scope not in ("grid", "points") and value is not None:
                if key in ("path", "cache_path", "coupling_path"):
                    raise ValueError(f"recorded workflows require inline data and no file cache ({key})")
                if key == "module" or key.endswith("_module"):
                    if module_names is None:
                        raise ValueError("recorded Python inputs require a source manifest")
                    module_names.append(value)
            child_scope = None
            if scope == "root" and key == "sweep":
                child_scope = "sweep"
            elif scope == "sweep" and key in _GRIDS:
                child_scope = "grid"
            elif scope == "sweep" and key == "functionals":
                # Point names, which may read like file keys; below them the
                # checks apply, so a weight_module enters the manifest.
                child_scope = "points"
            items.append((value, child_scope))
    try:
        # Copy the YAML tree without reordering its axes.
        return json.loads(json.dumps(replay, ensure_ascii=False, allow_nan=False, default=_array_input))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"recorded configuration must be finite JSON data: {exc}") from exc


def _array_input(value):
    import numpy as np

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        item = value.item()
        if not isinstance(item, np.generic):
            return item
    raise TypeError(f"unsupported value type: {type(value).__name__}")


def capture_record_input(data, base_dir):
    """Identify declared source files before parsing the trusted YAML."""
    names = []
    replay = prepare_replay_config(data, names)
    for output in data.get("output") or ():
        if isinstance(output, dict) and output.get("type") == "record":
            extras = output.get("source_files", [])
            if not isinstance(extras, list):
                raise ValueError("record source_files must be a list of paths")
            names.extend(extras)
    root = Path(base_dir).resolve()
    return {"replay": replay, "source_files": source_manifest(root, names), "root": root}


def _source_child(code, *arguments, **kwargs):
    package_root = Path(__file__).resolve().parents[2]
    return subprocess.run(
        [sys.executable, "-IB", "-c", f"import sys; sys.path.insert(0, sys.argv[1])\n{code}",
         str(package_root), *(str(arg) for arg in arguments)],
        **kwargs,
    )


def run_source_cli(request, args):
    """Run the normal CLI workflow using the declared bytes in a fresh interpreter."""
    captured = request.captured
    outputs = [dict(output, path=str(Path.cwd() / output["path"]))
               if isinstance(output, dict) and isinstance(output.get("path"), str) and output["path"]
               else output for output in request.data["output"]]
    with TemporaryDirectory(prefix="sft-wick-record-sources-") as directory:
        work = Path(directory)
        source_root = work / "sources"
        snapshot_sources(captured["source_files"], captured["root"], source_root)
        payload = work / "run.json"
        done = work / "completed"
        options = {name: getattr(args, name) for name in
                   ("cmd", "override", "dry_run", "quiet", "print_resolved") if hasattr(args, name)}
        payload.write_text(json.dumps({
            "data": {**request.data, "output": outputs},
            "source_files": captured["source_files"],
            "args": {**options, "config": str(args.config)},
        }, allow_nan=False), encoding="utf-8")
        child = (
            "from sft_wick.workflow.record import _run_source_cli_child\n"
            "raise SystemExit(_run_source_cli_child(*sys.argv[2:]))"
        )
        result = _source_child(child, payload, source_root, done, cwd=source_root)
        if result.returncode == 0 and not done.is_file():
            raise ValueError("source-backed workflow exited before completing the CLI command")
        return result.returncode


def _run_source_cli_child(payload, source_root, done):
    from argparse import Namespace
    from .cli import _cmd_run, _cmd_validate

    request = json.loads(Path(payload).read_text(encoding="utf-8"))
    args = Namespace(**request["args"])
    args._record_source_run = (request["data"], Path(source_root), request["source_files"])
    status = (_cmd_validate if args.cmd == "validate" else _cmd_run)(args)
    Path(done).touch()
    return status


def _resolved(cfg):
    from .schema import resolved_config

    captured = cfg._record_input
    sanitized = replace(cfg, output=[])
    if captured["source_files"]:
        resolved = resolved_config(sanitized, normalize=lambda data: portable_resolved(
            data, captured["root"], captured["source_files"],
        ))
    else:
        resolved = resolved_config(sanitized)
    # These neutral settings were absent when the v2 hashes were introduced.
    return _omit_neutral_defaults(resolved)


def _omit_neutral_defaults(resolved):
    result = dict(resolved)
    for section, key, default in (
        ("propagators", "c_table", None),
        ("sweep", "executor", "loky"),
        ("sweep", "functionals", None),
    ):
        values = result.get(section)
        if isinstance(values, dict) and key in values and values[key] == default:
            result[section] = {name: value for name, value in values.items() if name != key}
    return result


def seal_record_input(cfg):
    """Bind the parsed model once, without re-importing its functions."""
    cfg._record_input["resolved"] = _resolved(cfg)


def _grid_order(replay):
    sweep = replay.get("sweep", {})
    if not isinstance(sweep, dict):
        raise ValueError("invalid run record sweep")
    return {key: list(sweep[key]) for key in _GRIDS if isinstance(sweep.get(key), dict)}


def _restore_grid_order(replay, order):
    actual = _grid_order(replay)
    if not isinstance(order, dict) or set(actual) != set(order):
        raise ValueError("invalid run record grid order")
    for key, labels in order.items():
        if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels) or (
            sorted(labels) != sorted(actual[key])
        ):
            raise ValueError("invalid run record grid order")
        grid = replay["sweep"][key]
        replay["sweep"][key] = {label: grid[label] for label in labels}


def _versions():
    import sft_wick

    from ._version_worker import _version

    packages = {}
    packages["sft-wick"] = _version(sft_wick, Path(sft_wick.__file__).resolve().parent.parent)
    for package in _RUNTIME_PACKAGES:
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    return {"python": platform.python_version(), "packages": packages}


def _build_digest():
    """Identify package files by content, independent of installation location."""
    package = Path(__file__).resolve().parents[1]
    files = {
        path.relative_to(package).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in package.rglob("*")
        if path.is_file() and "__pycache__" not in path.relative_to(package).parts
        and path.suffix not in (".pyc", ".pyo")
    }
    return _sha256(files)


def _propagator_digest(configuration, props):
    """Identify a declarative R/C build and its resolved dispatch."""
    resolved = configuration["resolved"]
    system = resolved["system"]
    settings = {
        key: value for key, value in resolved["propagators"].items()
        if key not in ("cache_path", "n_jobs", "dt")
    }
    physics = {
        key: system[key] for key in ("linear", "noise", "t_min", "initial_state", "embedding")
        if key in system
    }
    # Keep the declared dependencies with source-backed propagation. They can
    # change a callable's behavior without changing its defining file.
    sources = configuration.get("source_files")
    uses_source = sources and _uses_declared_source([physics, settings], sources)
    return _sha256({
        "n_components": system["field"]["n_components"],
        "physics": physics,
        "settings": settings,
        "source_files": sources if uses_source else None,
        "dispatch": [props.homogeneity, props.c_source, props.is_lazy],
    })


def _uses_declared_source(value, sources):
    if isinstance(value, str):
        return value in sources
    if isinstance(value, dict):
        value = value.values()
    elif not isinstance(value, list):
        return False
    return any(_uses_declared_source(member, sources) for member in value)


def _diagram_digest(cfg, expansion):
    from sft_wick.ir import ir_digest, to_ir

    _, _, iso_r, iso_c = expansion._line_diagonals
    arguments = dict(target=cfg.expand.target, iso_R=iso_r, iso_C=iso_c,
                     t_min=cfg.system.t_min, n_components=cfg.system.n_components,
                     integrate_over=cfg.sweep.swept_legs)
    ordered = [
        [order, [ir_digest(to_ir(term, **arguments)) for term in expansion.diagrams(order)]]
        for order in expansion.orders
    ]
    return _sha256(ordered)


def _uncertainty(cfg, sweep, results):
    native_kind = sweep.qmc_replicas is not None or sweep.gl_error
    row_default = {
        "nquad": "nquad_abs_error",
    }.get(cfg.sweep.method, "not_estimated")
    if cfg.sweep.method.startswith("qmc"):
        row_default = "qmc_legacy_error"
    return {
        "rows": [row["error_kind"] if native_kind else row_default for row in results["rows"]],
        "totals_records": [
            row.get("error_kind", "not_estimated") if native_kind else "not_estimated"
            for row in results["totals_records"]
        ],
    }


def _ordered_result_metadata(results):
    rows, totals = _numeric_result_fields(results)

    def metadata(row, numeric):
        # None is the absence of an error estimate, not a numeric value.
        return {key: value for key, value in row.items() if key not in numeric or value is None}

    return {
        **results,
        "rows": [metadata(row, rows) for row in results["rows"]],
        "totals_records": [metadata(row, totals) for row in results["totals_records"]],
    }


def _sort_row_keys(results):
    return {
        **results,
        "rows": [dict(sorted(row.items())) for row in results["rows"]],
        "totals_records": [dict(sorted(row.items())) for row in results["totals_records"]],
    }


def _validate_record_results(results):
    columns = results["totals_columns"]
    if not isinstance(columns, list) or not all(isinstance(name, str) for name in columns):
        raise ValueError("invalid total columns")
    fields = set(columns)
    if "value" not in fields or len(fields) != len(columns):
        raise ValueError("invalid total columns")
    if any(not isinstance(row, dict) or set(row) != fields for row in results["totals_records"]):
        raise ValueError("total rows do not match total columns")
    if not compare_results(results, results)["metadata_equal"]:
        raise ValueError("invalid result rows")
    _canonical(_ordered_result_metadata(results))


@dataclass(frozen=True)
class RunRecord:
    """Versioned workflow inputs, executable provenance and ordered output."""

    configuration: dict
    config_sha256: str
    wickir_sha256: str
    c_source: str
    versions: dict
    results: dict
    uncertainty_kind: dict
    hash_spec: str | None = None
    propagator_sha256: str | None = None
    build_sha256: str | None = None

    def to_dict(self):
        """Return the JSON representation, preserving a legacy record's schema."""
        wire = {
            "schema": _SCHEMA_V1 if self.hash_spec is None else _SCHEMA,
            "configuration": self.configuration,
            "config_sha256": self.config_sha256,
            "wickir_sha256": self.wickir_sha256,
            "c_source": self.c_source,
            "versions": self.versions,
            "results": self.results,
            "uncertainty_kind": self.uncertainty_kind,
        }
        if self.hash_spec is not None:
            wire.update({key: getattr(self, key) for key in sorted(_IDENTITY_FIELDS)})
        return wire

    @classmethod
    def read(cls, path):
        """Read a record and check its configuration digest."""
        try:
            wire = json.loads(
                Path(path).read_text(encoding="utf-8"),
                object_pairs_hook=_unique_object, parse_constant=_nonfinite,
            )
        except RecursionError as exc:
            raise ValueError("run record JSON is nested too deeply") from exc
        schema = wire.pop("schema", None) if isinstance(wire, dict) else None
        if schema not in (_SCHEMA_V1, _SCHEMA):
            raise ValueError("unsupported run record schema")
        fields = set(wire) & _IDENTITY_FIELDS
        if schema == _SCHEMA and (
            fields != _IDENTITY_FIELDS or wire["hash_spec"] != _HASH_SPEC
            or not all(_is_sha256(wire[key]) for key in ("propagator_sha256", "build_sha256"))
        ):
            raise ValueError("invalid run record build or propagator identity")
        if schema == _SCHEMA_V1 and fields:
            raise ValueError("unexpected identity fields in a v1 run record")
        try:
            record = cls(**wire)
        except TypeError as exc:
            raise ValueError("invalid run record fields") from exc
        configuration = record.configuration
        if not isinstance(configuration, dict) or set(configuration) not in (
            {"replay", "resolved", "grid_order"}, {"replay", "resolved", "grid_order", "source_files"},
        ):
            raise ValueError("invalid run record configuration")
        try:
            digest = _sha256(configuration)
        except RecursionError as exc:
            raise ValueError("run record configuration is nested too deeply") from exc
        if digest != record.config_sha256:
            raise ValueError("run record configuration SHA-256 mismatch")
        if "source_files" in configuration:
            validate_source_manifest(configuration["source_files"])
        versions = record.versions
        if (
            not isinstance(versions, dict) or set(versions) != {"python", "packages"}
            or not isinstance(versions["python"], str)
            or not isinstance(versions["packages"], dict)
            or not all(v is None or isinstance(v, str) for v in versions["packages"].values())
        ):
            raise ValueError("invalid run record versions")
        if not isinstance(record.c_source, str) or not _is_sha256(record.wickir_sha256):
            raise ValueError("invalid run record execution identity")
        try:
            _validate_record_results(record.results)
        except (KeyError, OverflowError, TypeError, ValueError) as exc:
            raise ValueError("invalid run record results") from exc
        labels = record.uncertainty_kind
        if not isinstance(labels, dict) or set(labels) != {"rows", "totals_records"}:
            raise ValueError("invalid run record uncertainty kinds")
        for key, kinds in labels.items():
            if not isinstance(kinds, list) or len(kinds) != len(record.results[key]) or not all(
                isinstance(kind, str) for kind in kinds
            ):
                raise ValueError("invalid run record uncertainty kinds")
        return record


def validate_record_config(cfg):
    """Verify that a parsed config still matches its declarative input."""
    if cfg.sweep.method.startswith("qmc") and cfg.sweep.seed is None:
        raise ValueError("a run record requires an explicit seed for QMC")
    expected = cfg._record_input["resolved"]
    actual = _resolved(cfg)
    if _canonical(expected) != _canonical(actual) or _grid_order(expected) != _grid_order(actual):
        raise ValueError("current workflow configuration differs from the recorded replay input")
    _check_sources(cfg._record_input)


def _check_sources(captured):
    declared = captured["source_files"]
    if declared and source_manifest(captured["root"], declared) != declared:
        raise ValueError("record Python sources changed during the workflow")


def make_run_record(cfg, expansion, props, sweep, totals, *, build_digest=None, versions=None):
    """Capture the result from the actual workflow execution."""
    captured = cfg._record_input
    _check_sources(captured)
    replay = captured["replay"]
    configuration = {"replay": replay, "resolved": captured["resolved"], "grid_order": _grid_order(replay)}
    if captured["source_files"]:
        configuration["source_files"] = captured["source_files"]
    results = encode_results(sweep, totals)
    return RunRecord(
        configuration, _sha256(configuration), _diagram_digest(cfg, expansion),
        props.c_source, _versions() if versions is None else versions,
        results, _uncertainty(cfg, sweep, results), _HASH_SPEC,
        _propagator_digest(configuration, props),
        _build_digest() if build_digest is None else build_digest,
    )


def write_run_record(path, cfg, expansion, props, sweep, totals):
    """Write the result from the actual workflow execution."""
    record = make_run_record(cfg, expansion, props, sweep, totals)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with TemporaryDirectory(prefix=".sft-wick-record-", dir=output.parent) as directory:
        staging = Path(directory) / "record.json"
        staging.write_text(payload, encoding="utf-8")
        staging.replace(output)


def _recorded_resolved(record):
    expected = record.configuration["resolved"]
    if record.hash_spec is not None:
        return expected
    # Older builds included these defaults in resolved output. The replayed
    # YAML still goes through normal parsing, and non-default values matter.
    return _omit_neutral_defaults(expected)


def _verify_local(record, source_root=None):
    from .config import _parse_workflow, run_workflow

    declared = record.configuration.get("source_files")
    replay = prepare_replay_config(record.configuration["replay"], [] if declared else None)
    _restore_grid_order(replay, record.configuration["grid_order"])
    with TemporaryDirectory(prefix="sft-wick-verify-") as directory:
        output = Path(directory) / "replay.json"
        replay["output"] = [{"type": "record", "path": str(output), "source_files": list(declared or ())}]
        cfg = _parse_workflow(replay, source_root or output.parent, _source_files=declared)
        resolved = _resolved(cfg)
        if _canonical(resolved) != _canonical(_recorded_resolved(record)):
            raise ValueError("resolved workflow configuration differs during replay")
        run_workflow(cfg, progress=False)
        actual = RunRecord.read(output)
    if actual.wickir_sha256 != record.wickir_sha256:
        raise ValueError("WickIR digest differs during replay")
    if actual.c_source != record.c_source:
        raise ValueError("C propagator source differs during replay")
    if record.propagator_sha256 is not None and actual.propagator_sha256 != record.propagator_sha256:
        raise ValueError("propagator identity differs during replay")
    if actual.uncertainty_kind != record.uncertainty_kind:
        raise ValueError("uncertainty kinds differ during replay")
    if _canonical(_ordered_result_metadata(actual.results)) != _canonical(
        _ordered_result_metadata(record.results)
    ):
        raise ValueError("run record result mismatch: ordered metadata differs")
    comparison = compare_results(
        _sort_row_keys(record.results), _sort_row_keys(actual.results), rtol=_RTOL, atol=_ATOL,
    )
    if not comparison["within_tolerance"]:
        raise ValueError(f"run record result mismatch: {comparison['reason']}")
    comparison.update(
        recorded_build_sha256=record.build_sha256,
        replayed_build_sha256=actual.build_sha256,
        same_build=None if record.build_sha256 is None else record.build_sha256 == actual.build_sha256,
    )
    return comparison


def verify_run_record(path, *, trusted_source_root=None):
    """Replay inline inputs, or explicitly trusted Python inputs in a fresh process."""
    record = RunRecord.read(path)
    declared = record.configuration.get("source_files")
    if not declared:
        return _verify_local(record)
    if trusted_source_root is None:
        raise ValueError("this record has Python sources; supply --trusted-source-root explicitly")
    with TemporaryDirectory(prefix="sft-wick-sources-") as directory:
        work = Path(directory)
        source_root = work / "sources"
        snapshot_sources(declared, Path(trusted_source_root), source_root)
        input_record = work / "record.json"
        input_record.write_text(json.dumps(record.to_dict(), allow_nan=False), encoding="utf-8")
        report = work / "result.json"
        child = (
            "import json\n"
            "from pathlib import Path\n"
            "from sft_wick.workflow.record import RunRecord, _verify_local\n"
            "try:\n"
            "    value = _verify_local(RunRecord.read(sys.argv[2]), Path(sys.argv[3]))\n"
            "    Path(sys.argv[4]).write_text(json.dumps(value), encoding='utf-8')\n"
            "except (ValueError, OSError) as error:\n"
            "    raise SystemExit(str(error)) from None\n"
        )
        result = _source_child(child, input_record, source_root, report,
                               cwd=source_root, capture_output=True, text=True)
        if result.returncode != 0 or not report.is_file():
            lines = result.stderr.strip().splitlines()
            raise ValueError(f"source-backed replay failed: {lines[-1] if lines else result.returncode}")
        return json.loads(report.read_text(encoding="utf-8"))

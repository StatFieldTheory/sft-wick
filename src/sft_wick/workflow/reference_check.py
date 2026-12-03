"""Compare run-record totals to the independent hierarchy in a pinned sdist."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from .record import RunRecord, _is_sha256

_RTOL = 1e-12
_ATOL = 1e-14
_AGREED = "exact_reference_agreed"
_UNVERIFIED = "unverified"
_ORACLE_FILES = (
    "validation/__init__.py",
    "validation/modelspec.py",
    "validation/hierarchy.py",
    "examples/reference/ito_moments.py",
    "examples/reference/hormander_moments.py",
)
_ORACLE_PROGRAM = """
import json
import math
import sys
from pathlib import Path

excluded = ("sft_wick", "validation.lower", "validation.lower_v042",
            "validation.lowering_parts", "validation.worker")


def blocked(name):
    return name in excluded or any(name.startswith(prefix + ".") for prefix in excluded)


class BlockScoredPackage:
    def find_spec(self, fullname, path=None, target=None):
        if blocked(fullname):
            raise ImportError("the scored package is excluded from the oracle process")


if any(map(blocked, sys.modules)):
    raise RuntimeError("the oracle interpreter already loaded the scored package")
sys.meta_path.insert(0, BlockScoredPackage())

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from validation import hierarchy, modelspec

for module, name in ((hierarchy, "validation/hierarchy.py"),
                     (modelspec, "validation/modelspec.py"),
                     (hierarchy.im, "examples/reference/ito_moments.py"),
                     (hierarchy.hm, "examples/reference/hormander_moments.py")):
    if Path(module.__file__).resolve() != root / name:
        raise RuntimeError("oracle import did not originate in the snapshot")

request = json.load(sys.stdin)
model = modelspec.model_from_dict(request["model"])
tags = hierarchy.tags_up_to(model, max(row["order"] for row in request["rows"]))
by_order = {}
for tag in tags:
    by_order.setdefault(sum(tag), []).append(tag)
out = []
for row in request["rows"]:
    obs = modelspec.observable_from_dict(row["observable"])
    matching = by_order.get(row["order"], ())
    out.append(math.fsum(hierarchy.moments(model, obs, matching).values()) if matching else 0.0)
print(json.dumps(out, allow_nan=False))
"""


class _Unsupported(ValueError):
    """The pinned hierarchy has no supported mapping for this record."""


def _snapshot_oracle(archive, expected, root):
    """Hash and extract the same bytes, copying only the oracle's source files."""
    snapshot = root / "source.tar.gz"
    digest = hashlib.sha256()
    with Path(archive).open("rb") as source, snapshot.open("wb") as output:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
            output.write(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("oracle sdist SHA-256 mismatch")

    members = {}
    try:
        with tarfile.open(snapshot, mode="r:gz") as sdist:
            for member in sdist:
                path = PurePosixPath(member.name)
                if path.is_absolute() or len(path.parts) < 2 or ".." in path.parts:
                    continue
                relative = PurePosixPath(*path.parts[1:]).as_posix()
                if relative not in _ORACLE_FILES:
                    continue
                if relative in members or not member.isfile():
                    raise ValueError("invalid oracle source member in sdist")
                members[relative] = (path.parts[0], member)
            if members.keys() != set(_ORACLE_FILES):
                raise _Unsupported("oracle source is missing from the sdist")
            if len({prefix for prefix, _ in members.values()}) != 1:
                raise ValueError("oracle sources do not share one sdist root")
            for relative, (_, member) in members.items():
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with sdist.extractfile(member) as source:
                    target.write_bytes(source.read())
    except (tarfile.TarError, EOFError) as exc:
        raise ValueError("invalid oracle sdist archive") from exc


def _model_from_record(configuration):
    system = configuration["system"]
    props = configuration["propagators"]
    if any(system.get(name) for name in (
        "initial_state", "embedding", "nonlocal_vertices", "grouped_vertices", "km_vertices",
    )):
        raise _Unsupported("the system uses an unsupported initial state, embedding or vertex")
    if props.get("c_closed_form_module") or props.get("c_table") or props.get("homogeneity"):
        raise _Unsupported("the covariance uses an external source")
    linear = system["linear"]
    gamma = linear.get("gamma")
    components = system["field"]["n_components"]
    if linear["type"] != "diagonal" or not isinstance(gamma, (int, float, list)):
        raise _Unsupported("the oracle mapping requires constant diagonal drift")
    rates = gamma if isinstance(gamma, list) else [gamma]
    if not rates or not all(type(rate) in (int, float) for rate in rates):
        raise ValueError("invalid diagonal drift rates in run record")
    if len(set(rates)) == 1:
        rates = [rates[0]] * components
    if len(rates) != components:
        raise ValueError("diagonal drift rates do not match the recorded component count")
    model = {
        "gamma": rates,
        "t_min": system["t_min"],
    }

    local = {"h": ("source", 1), "F": ("quadratic", 3), "G": ("cubic", 4)}
    for vertex in system["vertices"]:
        name = vertex["name"]
        coupling = vertex["coupling"]
        if name not in local or not isinstance(coupling, list):
            raise _Unsupported("the oracle mapping requires declarative h, F or G drift tensors")
        channel, rank = local[name]
        if vertex.get("rank") not in (None, rank):
            raise _Unsupported("the drift tensor has an unsupported rank")
        model[channel] = coupling

    noise = system["noise"]
    white = noise.get("sigma2")
    if white is not None:
        if white.get("type", "constant") != "constant":
            raise _Unsupported("the oracle mapping requires additive constant white noise")
        amplitude = white["amplitude"]
        if isinstance(amplitude, (int, float)):
            amplitude = [
                [amplitude if a == b else 0.0 for b in range(components)]
                for a in range(components)
            ]
        model["white"] = amplitude

    covariance = noise["kappa2"]
    if covariance["type"] not in ("separable_translation", "separable_rotation"):
        raise _Unsupported("the coloured covariance is not a supported separable kernel")
    temporal = covariance["temporal"]
    if temporal["type"] != "exponential":
        raise _Unsupported("the coloured covariance requires an exponential temporal kernel")
    if covariance["type"] == "separable_translation":
        spatial = covariance["spatial"]
        kind = spatial["type"]
        if kind not in ("exponential", "gaussian"):
            raise _Unsupported("the coloured covariance has an unsupported spatial kernel")
        spatial_model = {"kind": kind, "params": [spatial["sigma_x"]]}
    else:
        angular = covariance["angular"]
        if angular["type"] != "legendre":
            raise _Unsupported("the coloured covariance has an unsupported angular kernel")
        spatial_model = {"kind": "legendre", "params": angular["coeffs"]}
    if temporal["lam"] != 0:
        model["ou"] = [
            {"lam": temporal["lam"], "sigma_t": temporal["sigma_t"],
             "spatial": spatial_model, "loading": [int(a == b) for b in range(components)]}
            for a in range(components)
        ]
    return model


def _position(value):
    coordinates = value if isinstance(value, list) else [value]
    if not coordinates or not all(type(coord) in (int, float) for coord in coordinates):
        raise ValueError("invalid position in run record")
    return tuple(coordinates)


def _requests(record, configuration):
    from .expansion import component_columns
    from .system import _OBS_PATTERN

    expand = configuration["expand"]
    sweep = configuration["sweep"]
    if (
        expand["response_phase"] is not True
        or expand.get("ito", True) is not True
        or expand["target"] not in ("moment", "connected")
        or sweep["vertex_types"] is not None
    ):
        raise _Unsupported("the oracle compares complete orders in the physical response convention")
    if expand["iso_R"] not in (None, False) or expand["iso_C"] is not False:
        raise _Unsupported("the oracle mapping does not use explicit isotropic reductions")

    field = configuration["system"]["field"]["name"]
    operators = [_OBS_PATTERN.fullmatch(op) for op in expand["observable"]]
    if any(op is None or op["name"] != field for op in operators):
        raise _Unsupported("the oracle mapping requires physical observable legs")
    labels = [op["spatial"] for op in operators]
    if len(set(labels)) != len(labels):
        raise _Unsupported("the oracle mapping requires distinct observable labels")
    columns = component_columns(len(labels))
    position_grid = sweep["positions_grid"]
    time_grid = sweep["external_times_grid"] or {}
    components = sweep["component_tuples"]
    orders = sweep["orders"] if sweep["orders"] is not None else expand["orders"]
    over = sweep["integrate_over"]
    integrated = labels if over == "all" else over or []
    if (
        set(position_grid) != set(labels)
        or not set(time_grid) <= set(labels)
        or not set(integrated) <= set(labels) - set(time_grid)
        or not set(orders) <= set(expand["orders"])
    ):
        raise ValueError("invalid sweep axes in run record")
    positions = [list(map(_position, position_grid[label])) for label in labels]
    times = list(time_grid.values())
    rows = record.results["totals_records"]
    axes = [*positions, *times, sweep["t_final_grid"], components, orders]
    if math.prod(map(len, axes)) != len(rows):
        raise ValueError("recorded totals do not cover the declared sweep")
    expected = {
        (*point[:-2], tuple(point[-2]), point[-1])
        for point in itertools.product(*axes)
    }
    time_keys = [f"t_{label}" for label in time_grid]
    requests = []
    for row in rows:
        order = row["order"]
        comp = tuple(row[column] for column in columns)
        if type(order) is not int or not all(type(index) is int for index in comp):
            raise ValueError("invalid component or order in recorded totals")
        point = [_position(row[label]) for label in labels]
        time_values = [row[key] for key in time_keys]
        t_final = row["t_final"]
        if not all(type(time) in (int, float) for time in [*time_values, t_final]):
            raise ValueError("invalid time in recorded totals")
        coordinates = (*point, *time_values, t_final, comp, order)
        if coordinates not in expected:
            raise ValueError("recorded totals do not cover the declared sweep")
        expected.remove(coordinates)
        obs = {
            "legs": [[index, label, "phi"] for index, label in zip(comp, labels)],
            "positions": dict(zip(labels, point)),
            "t_final": t_final,
            "times": dict(zip(time_grid, time_values)),
            "integrate_over": integrated,
            "target": expand["target"],
        }
        requests.append({"order": order, "observable": obs})
    keys = [*labels, *time_keys, "t_final", *columns, "order"]
    return requests, keys


def _run_oracle(python, root, model, requests):
    try:
        result = subprocess.run(
            [python, "-IB", "-c", _ORACLE_PROGRAM, str(root)],
            input=json.dumps({"model": model, "rows": requests}, allow_nan=False),
            capture_output=True,
            text=True,
            cwd=root,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode:
        return None
    try:
        values = json.loads(result.stdout)
        if isinstance(values, list) and len(values) == len(requests) and all(
            type(value) in (int, float) and math.isfinite(value) for value in values
        ):
            return values
    except (ValueError, OverflowError):
        pass
    return None


def reference_check(record_path, *, oracle_sdist=None, oracle_sha256=None, oracle_python=None):
    """Check totals at fixed tolerances with a trusted, explicitly pinned sdist.

    The hierarchy only checks the recorded physical observables it supports.
    The caller may provide an interpreter with NumPy and SciPy. The child
    imports oracle code only from the checked snapshot.
    """
    record = RunRecord.read(record_path)
    report = {
        "status": _UNVERIFIED,
        "reason": None,
        "oracle_sha256": None,
        "rtol": _RTOL,
        "atol": _ATOL,
        "rows": [],
    }
    if (oracle_sdist is None) != (oracle_sha256 is None):
        raise ValueError("supply both oracle_sdist and oracle_sha256")
    if oracle_sdist is None:
        return dict(report, reason="no pinned oracle sdist supplied")
    if not _is_sha256(oracle_sha256):
        raise ValueError("oracle_sha256 must be a lowercase SHA-256 hex digest")
    if record.configuration.get("source_files"):
        return dict(report, reason="the workflow uses Python source hooks")
    configuration = record.configuration["resolved"]
    try:
        # Records written before sweep.functionals have no such key.
        if configuration["sweep"].get("functionals") is not None:
            raise _Unsupported("the oracle mapping does not support sweep.functionals")
        model = _model_from_record(configuration)
        requests, coordinate_keys = _requests(record, configuration)
        with TemporaryDirectory(prefix="sft-wick-reference-") as directory:
            root = Path(directory).resolve()
            _snapshot_oracle(oracle_sdist, oracle_sha256, root)
            report["oracle_sha256"] = oracle_sha256
            python = str(Path(oracle_python).absolute()) if oracle_python is not None else sys.executable
            values = _run_oracle(python, root, model, requests)
    except _Unsupported as exc:
        return dict(report, reason=str(exc))
    except FileNotFoundError:
        return dict(report, reason="oracle sdist not found")
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("invalid run-record configuration or result rows") from exc

    if values is None:
        return dict(report, reason="the isolated oracle could not evaluate the model")
    linear = not any(name in model for name in ("source", "quadratic", "cubic"))
    for row, expected in zip(record.results["totals_records"], values):
        actual = row["value"]
        status = _AGREED if math.isclose(actual, expected, rel_tol=_RTOL, abs_tol=_ATOL) else _UNVERIFIED
        report["rows"].append({
            "coordinates": {key: row[key] for key in coordinate_keys},
            "quantity": (
                "finite_linear_moment" if linear and row["order"] == 0 else "perturbative_coefficient"
            ),
            "value": actual,
            "reference": expected,
            "status": status,
        })
    if all(row["status"] == _AGREED for row in report["rows"]):
        return dict(report, status=_AGREED)
    return dict(report, reason="reference_mismatch")

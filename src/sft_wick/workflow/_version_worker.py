"""Standalone worker shared by the baseline and candidate installations.

Run this file directly. The modules that the workflow imports must come
from the requested installation, including releases predating this file.
"""

from __future__ import annotations

import ast
import json
import math
import re
import runpy
import sys
import threading
from importlib.machinery import PathFinder, SourceFileLoader
from numbers import Integral, Real
from pathlib import Path


def _coordinate(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real) and math.isfinite(value):
        return float(value)
    if isinstance(value, (tuple, list)):
        return [_coordinate(part) for part in value]
    raise ValueError(f"invalid result coordinate {value!r}")


def _key(value):
    """Hashable coordinates with numeric equality across releases."""
    if isinstance(value, list):
        return tuple(_key(part) for part in value)
    if isinstance(value, bool):
        return (bool, value)
    return value


def _row_key(coordinates):
    return tuple(sorted((name, _key(value)) for name, value in coordinates.items()))


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite real number")
    return float(value)


def _normalize_rows(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("workflow returned no comparable rows")
    result = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"coordinates", "value", "error"}:
            raise ValueError("result rows require coordinates, value and error")
        coords = row["coordinates"]
        if not isinstance(coords, dict) or not coords or not all(
            isinstance(name, str) and name for name in coords
        ):
            raise ValueError("coordinates must be a nonempty mapping with string keys")
        coords = {name: _coordinate(value) for name, value in coords.items()}
        key = _row_key(coords)
        if key in seen:
            raise ValueError(f"duplicate physical row {coords!r}")
        seen.add(key)
        error = None if row["error"] is None else _number(row["error"], "error")
        if error is not None and error < 0:
            raise ValueError("error must be nonnegative")
        result.append(dict(coordinates=coords, value=_number(row["value"], "value"), error=error))
    return result


def _workflow_rows(sweep, totals):
    """Use the workflow's physical totals, independent of diagram indices.

    Sum the per-diagram reported errors for each total, without assuming
    that the integration errors in different diagrams are independent.
    """
    fractions = totals.to_dict(orient="records")
    if not fractions:
        return []
    if getattr(sweep, "qmc_replicas", None) is not None or getattr(sweep, "gl_error", False):
        measurements = {"value", "error", "error_kind"}
        if getattr(sweep, "gl_error", False) == "enhanced":
            measurements.add("gl_delta")
        names = [name for name in fractions[0] if name not in measurements]
        result = []
        for row in fractions:
            error = row["error"]
            if row["error_kind"] == "heavy_tail":
                if error is not None and not math.isnan(error):
                    raise ValueError("heavy_tail requires an unavailable error")
                error = None
            result.append(dict(
                coordinates={name: _coordinate(row[name]) for name in names},
                value=row["value"],
                error=error,
            ))
        return result
    names = [name for name in fractions[0] if name != "value"]
    errors = {}
    for row in sweep.rows:
        key = _row_key({name: _coordinate(row[name]) for name in names})
        raw_error = row.get("error")
        error = None if raw_error is None else _number(raw_error, "diagram error")
        if error is not None and error < 0:
            raise ValueError("diagram error must be nonnegative")
        errors.setdefault(key, []).append(error)
    result = []
    for row in fractions:
        coordinates = {name: _coordinate(row[name]) for name in names}
        parts = errors.pop(_row_key(coordinates))
        error = None if None in parts else math.fsum(parts)
        result.append(dict(coordinates=coordinates, value=row["value"], error=error))
    if errors:
        raise ValueError("the workflow totals omit sweep rows")
    return result


def _version(package, root):
    declared = getattr(package, "__version__", None)
    if declared is not None:
        return str(declared)
    metadata = sorted(root.glob("sft_wick-*.dist-info/METADATA"))
    if len(metadata) == 1:
        found = re.search(r"^Version:\s*(\S+)", metadata[0].read_text(), re.M)
        return found[1] if found else None
    pyproject = (root.parent if root.name == "src" else root) / "pyproject.toml"
    if not pyproject.is_file():
        return None
    project = re.search(r"^\[project\]\s*$(.*?)(?=^\[|\Z)", pyproject.read_text(), re.M | re.S)
    if project and re.search(r'^name\s*=\s*["\']sft[-_]wick["\']', project[1], re.M):
        version = re.search(r'^version\s*=\s*["\']([^"\']+)["\']', project[1], re.M)
        if version:
            return version[1]
    return None


def _run(request):
    root = Path(request["root"])
    sys.path.insert(0, str(root))
    import sft_wick

    expected = (root / "sft_wick" / "__init__.py").resolve()
    if Path(sft_wick.__file__).resolve() != expected:
        raise ValueError("worker imported sft-wick from a different installation")
    source = {"version": _version(sft_wick, root)}
    if "driver" in request:
        driver = Path(request["driver"])
        sys.path.insert(1, str(driver.parent))
        returned = runpy.run_path(str(driver))["run"]()
        method = request["method"]
    else:
        from sft_wick.workflow.config import _parse_workflow, run_workflow

        raw = request["config"]
        cfg = _parse_workflow(raw, base_dir=Path(request["base_dir"]))
        settings = getattr(cfg, "sweep", None)
        method = getattr(settings, "method", raw["sweep"].get("method"))
        seed = getattr(settings, "seed", raw["sweep"].get("seed", 42))
        if isinstance(method, str) and method.startswith("qmc") and seed is None:
            raise ValueError("QMC comparisons require a fixed sweep.seed")
        sweep, totals = run_workflow(cfg, progress=False)
        returned = _workflow_rows(sweep, totals)
    if not isinstance(method, str) or not method:
        raise ValueError("workflow did not identify its integration method")
    return dict(ok=True, source=source, method=method, rows=_normalize_rows(returned))


def _vary_value(value, route):
    """Add a finite deterministic shift to a scalar or a batch of real outputs."""
    import numpy as np

    scalar = isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
    if not scalar and not (isinstance(value, np.ndarray) and value.dtype.kind in "fiu"):
        raise ValueError(f"route {route} needs a real scalar or array as its numerical output")
    values = np.asarray(value, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"route {route} returned a non-finite value")
    shift = np.maximum(1.0, np.abs(values)) / 8
    with np.errstate(over="ignore"):
        raised = values + shift
        varied = np.where(np.isfinite(raised), raised, values - shift)
    return float(varied) if scalar else varied


def _operation_site(definition, expression):
    """Find the single audited expression and its enclosing Python function."""
    pattern = ast.dump(ast.parse(expression, mode="eval").body)
    matches = []

    def visit(node, owner):
        if isinstance(node, ast.FunctionDef):
            owner = node
        if isinstance(node, ast.expr) and ast.dump(node) == pattern:
            matches.append((node, owner))
            return
        for child in ast.iter_child_nodes(node):
            visit(child, owner)

    visit(definition, definition)
    if len(matches) != 1:
        raise ValueError(f"reviewed operation {expression!r} must occur once in {definition.name}")
    return matches[0]


class _VaryOperation(ast.NodeTransformer):
    def __init__(self, operation, marker):
        self.operation = operation
        self.marker = marker

    def visit(self, node):
        if node is self.operation:
            return ast.copy_location(ast.Call(ast.Name(self.marker, ast.Load()), [node], []), node)
        return super().visit(node)


class _RouteLoader(SourceFileLoader):
    def __init__(self, fullname, path, probe):
        super().__init__(fullname, path)
        self.probe = probe

    def exec_module(self, module):
        probe = self.probe
        source, operation, tree = probe.definitions[probe.change]
        _VaryOperation(operation, probe.marker).visit(tree)
        module.__dict__[probe.marker] = probe.vary
        exec(compile(ast.fix_missing_locations(tree), str(source), "exec", dont_inherit=True),
             module.__dict__)


class _RouteProbe:
    """Observe the same reviewed calculation in main and Python worker threads."""

    def __init__(self, root, request):
        self.definitions = {}
        self.sites = {}
        self.counts = dict.fromkeys(request["operations"], 0)
        self.count_lock = threading.Lock()
        self.change = request.get("change")
        self.marker = f"_release_probe_{id(self):x}"
        for route in self.counts:
            module, name = route.split(":")
            source = Path(root).joinpath(*module.split("."))
            source = source / "__init__.py" if source.is_dir() else source.with_suffix(".py")
            if not source.is_file():
                continue  # The other installation may predate this producer.
            tree = ast.parse(source.read_bytes(), filename=str(source))
            body = tree.body
            for part in name.split("."):
                node = next((n for n in body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                             and n.name == part), None)
                if node is None:
                    break
                body = node.body
            if isinstance(node, ast.FunctionDef):
                operation, owner = _operation_site(node, request["operations"][route])
                line = min([owner.lineno] + [d.lineno for d in owner.decorator_list])
                self.definitions[route] = source, operation, tree
                key = str(source), line, owner.name, module
                self.sites[key] = (route, operation.lineno)

    def trace(self, frame, event, arg):
        if event == "call":
            code = frame.f_code
            site = self.sites.get((code.co_filename, code.co_firstlineno,
                                   code.co_name, frame.f_globals.get("__name__")))
            if site:
                route, line = site

                def observe(frame, event, arg):
                    if event == "line" and frame.f_lineno == line:
                        with self.count_lock:
                            self.counts[route] += 1
                    return observe

                return observe
        return None

    def find_spec(self, fullname, path, target=None):
        if self.change not in self.definitions or fullname != self.change.partition(":")[0]:
            return None
        spec = PathFinder.find_spec(fullname, path)
        source, _, _ = self.definitions[self.change]
        if spec is None or not isinstance(spec.loader, SourceFileLoader) or spec.origin != str(source):
            raise ValueError(f"cannot instrument declared source file {source}")
        spec.loader = _RouteLoader(fullname, spec.origin, self)
        return spec

    def vary(self, result):
        # Diagram integrators return (value, error). Keep the error unmodified.
        if isinstance(result, tuple) and len(result) == 2:
            return _vary_value(result[0], self.change), result[1]
        return _vary_value(result, self.change)


def main():
    destination = Path(sys.argv[2])
    try:
        request = json.loads(Path(sys.argv[1]).read_text())
        probe = _RouteProbe(request["root"], request["route_probe"]) if "route_probe" in request else None
        if probe:
            if probe.change:
                sys.meta_path.insert(0, probe)
            threading.settrace(probe.trace)
            sys.settrace(probe.trace)
        try:
            result = _run(request)
        finally:
            if probe:
                sys.settrace(None)
                threading.settrace(None)
        if probe:
            result["operation_hits"] = probe.counts
    except Exception as exc:
        result = dict(ok=False, failure=f"{type(exc).__name__}: {exc}")
    destination.write_text(json.dumps(result, allow_nan=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

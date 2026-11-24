"""The oracle in ``validation/`` and the reference engines share no code with
sft-wick.

``validation/hierarchy.py`` is compared against the package, so it must not
reach the package's code by any import.  The AST walk checks each file's own
imports, with relative imports resolved: the oracle may import the standard
library, numpy, scipy, yaml, hypothesis, psutil (the fuzzer's memory
limits), the two engines in ``examples/reference`` and its own modules
other than the package side.  The
package side is ``validation/lower.py`` and ``validation/lower_v042.py`` (the
lowering onto a release), the only modules that may import sft_wick, and
``validation/worker.py``, which runs a lowering in its own process; no other
oracle module may import any of them, by a relative or an absolute name.
``validation/lowering_parts.py`` holds what the two lowerings share (the
closed form of C, the noise callables).  It is checked as an oracle file and
imports no sft_wick, but no other oracle module may import it either, so the
oracle's C never comes from the closed form the package is given.  A
subprocess then imports every other oracle module, runs the oracle on a
case of every demo and on a model with every noise block, and checks that
no sft_wick module was loaded on the way, which catches an import made by a
dependency or built at run time.
"""
from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENGINES = ("ito_moments", "hormander_moments")
PACKAGE_SIDE = ("lower.py", "lower_v042.py", "worker.py")
#: Shared by the lowerings; an oracle file, but no oracle module imports it.
LOWERING_PARTS = ("lowering_parts.py",)
ALLOWED = {"numpy", "scipy", "yaml", "hypothesis", "psutil", "validation",
           *ENGINES}


def _oracle_files() -> list:
    files = [f for f in sorted((ROOT / "validation").glob("*.py"))
             if f.name not in PACKAGE_SIDE]
    return files + [ROOT / "examples" / "reference" / f"{name}.py"
                    for name in ENGINES]


def _import_call(node, aliases, *, strict):
    """Identify literal dynamic imports, including the standard aliased spellings."""
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if isinstance(func, ast.Name):
        if func.id not in aliases:
            return None
    elif not (isinstance(func, ast.Attribute) and func.attr in ("import_module", "__import__")):
        return None
    name = node.args[0] if node.args else next(
        (kw.value for kw in node.keywords if kw.arg == "name"), None
    )
    if isinstance(name, ast.Constant) and isinstance(name.value, str):
        return name.value
    return "<computed module name>" if strict else None


def _imports(path: Path, package: str = "validation") -> list:
    """``(line, dotted module)`` of every import in ``path``; a relative
    import is resolved against ``package``."""
    tree = ast.parse(path.read_text(), filename=str(path))
    aliases = {"__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ("importlib", "builtins"):
            aliases.update(a.asname or a.name for a in node.names
                           if a.name in ("import_module", "__import__"))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(node.lineno, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                out.append((node.lineno, node.module))
                out += [(node.lineno, f"{node.module}.{a.name}")
                        for a in node.names if a.name != "*"]
            elif node.level > 1:
                out.append((node.lineno, "<beyond the package>"))
            elif node.module:
                out.append((node.lineno, f"{package}.{node.module}"))
            else:
                out += [(node.lineno, f"{package}.{a.name}")
                        for a in node.names]
        else:
            name = _import_call(node, aliases, strict=package == "validation.wickir_eval")
            if name is not None:
                out.append((node.lineno, name))
    return out


def _forbidden(module: str) -> bool:
    top = module.split(".")[0]
    if top not in ALLOWED and top not in sys.stdlib_module_names:
        return True
    side = {f"validation.{name[:-3]}" for name in PACKAGE_SIDE + LOWERING_PARTS}
    return any(module == m or module.startswith(m + ".") for m in side)


def test_VI1_the_oracle_files_import_only_allowed_modules():
    files = _oracle_files()
    assert {f.name for f in files} >= {"modelspec.py", "hierarchy.py",
                                       "demo_cases.py", "ito_moments.py"}
    bad = [f"{path.relative_to(ROOT)}:{line} imports {module}"
           for path in files for line, module in _imports(path)
           if _forbidden(module)]
    assert not bad, "\n".join(bad)


def test_VI2_the_ast_walk_sees_each_spelling_of_an_import(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text("import sft_wick.evaluate\n"
                     "from sft_wick import System\n"
                     "import importlib\n"
                     "importlib.import_module('sft_wick.workflow')\n"
                     "__import__('sft_wick')\n"
                     "from . import modelspec\n"
                     "from .lower import to_system\n"
                     "from validation.lower_v042 import to_system\n"
                     "from . import lower\n"
                     "from .. import outside\n"
                     "from validation import lower\n"
                     "from validation import lower_v042 as L\n"
                     "from validation import worker, modelspec\n"
                     "from . import stages\n"
                     "from .lowering_parts import c_matrix\n")
    found = [module for _, module in _imports(probe)]
    assert [m for m in found if m.startswith("sft_wick")] == [
        "sft_wick.evaluate", "sft_wick", "sft_wick.System",
        "sft_wick.workflow", "sft_wick"]
    assert sorted(m for m in found if _forbidden(m)) == sorted([
        "sft_wick.evaluate", "sft_wick", "sft_wick.System",
        "sft_wick.workflow", "sft_wick", "validation.lower",
        "validation.lower_v042", "validation.lower_v042.to_system",
        "validation.lower", "<beyond the package>", "validation.lower",
        "validation.lower_v042", "validation.worker",
        "validation.lowering_parts"])
    assert not _forbidden("validation.modelspec")
    assert not _forbidden("validation.lowering_notes")


def test_VI3_running_the_oracle_loads_no_sft_wick_module():
    modules = [f"validation.{f.stem}" for f in _oracle_files()
               if f.parent.name == "validation" and f.stem != "__init__"]
    code = f"""
import importlib, sys
for name in {modules!r}:
    importlib.import_module(name)
from validation import demo_cases as dc
from validation.hierarchy import moments, tags_up_to
from validation.modelspec import *
seen = set()
for case in dc.all_cases():
    if case.group not in seen:
        seen.add(case.group)
        moments(case.model, case.observable, case.tags)
model = ModelSpec(
    gamma=(0.9, 1.2), source=(0.1, 0.2), quadratic=[[[0.1] * 2] * 2] * 2,
    cubic=[[[[0.1] * 2] * 2] * 2] * 2,
    ou=(OUBlock(0.4, 0.6, Kernel("gaussian", (0.8,)), (1.0, 0.5)),),
    multiplicative=Multiplicative([[0.3], [0.2]], [[[0.1, 0.0]], [[0.0, 0.1]]]),
    poisson=Poisson(1.1, (0.5, -0.4), (0.6, 0.9), "exponential", (0.4, 1.5)),
    cumulants=(Cumulant(1, (0.1, 0.2)), Cumulant(3, [[[0.1] * 2] * 2] * 2,
                                                  "white")))
obs = Observable([(0, "x"), (1, "y")], {{"x": 0.0, "y": 0.5}}, 1.0,
                 times={{"x": 0.6}}, target="connected")
moments(model, obs, tags_up_to(model, 1))
print(len(seen), sorted(m for m in sys.modules if m.startswith("sft_wick")))
"""
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "8 []"


@pytest.mark.parametrize("name", ENGINES)
def test_VI4_the_engines_load_no_sft_wick_module(name):
    code = (f"import sys\nsys.path.insert(0, 'examples/reference')\n"
            f"import {name}\n"
            "print(sorted(m for m in sys.modules if m.startswith('sft_wick')))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


# ---------------------------------------------------------------------------
# Structurally independent WickIR second evaluator (validation/wickir_eval/)
# ---------------------------------------------------------------------------

def _wickir_eval_files() -> list[Path]:
    return sorted((ROOT / "validation" / "wickir_eval").rglob("*.py"))


def _wickir_eval_forbidden(module: str) -> bool:
    top = module.split(".")[0]
    if top in sys.stdlib_module_names:
        return False
    if top == "numpy":
        return False
    if module == "validation.wickir_eval" or module.startswith("validation.wickir_eval."):
        return False
    return True


def test_VI5_wickir_eval_imports_only_stdlib_and_numpy():
    files = _wickir_eval_files()
    assert {f.name for f in files} >= {
        "__init__.py",
        "errors.py",
        "schema.py",
        "structure.py",
        "algebra.py",
        "quadrature.py",
        "evaluator.py",
    }
    bad = [
        f"{path.relative_to(ROOT)}:{line} imports {module}"
        for path in files
        for line, module in _imports(path, package="validation.wickir_eval")
        if _wickir_eval_forbidden(module)
    ]
    assert not bad, "\n".join(bad)


def test_VI6_wickir_eval_ast_guard_is_not_vacuous(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import numpy as np\n"
        "from . import schema\n"
        "from .errors import WickIRError\n"
        "import sft_wick\n"
        "from sft_wick.ir import to_ir\n"
        "import scipy.integrate\n"
        "from .. import lower\n"
        "from validation.lowering_parts import c_matrix\n"
        "import importlib\n"
        "importlib.import_module('sft_wick.evaluate')\n"
        "__import__('sft_wick')\n"
        "from importlib import import_module as load\n"
        "load('validation.worker')\n"
        "load(name=runtime_name)\n"
        "from builtins import __import__ as get_module\n"
        "get_module('sympy')\n"
    )
    found = [module for _, module in _imports(probe, package="validation.wickir_eval")]
    assert sorted(m for m in found if _wickir_eval_forbidden(m)) == sorted(
        [
            "sft_wick",
            "sft_wick.ir",
            "sft_wick.ir.to_ir",
            "scipy.integrate",
            "<beyond the package>",
            "validation.lowering_parts",
            "validation.lowering_parts.c_matrix",
            "sft_wick.evaluate",
            "validation.worker",
            "<computed module name>",
            "sympy",
            "sft_wick",
        ]
    )
    assert not _wickir_eval_forbidden("numpy")
    assert not _wickir_eval_forbidden("validation.wickir_eval.schema")
    assert not _wickir_eval_forbidden("validation.wickir_eval.errors")


def test_VI7_running_wickir_eval_loads_no_sft_wick_or_scipy(tmp_path):
    """Run a real calculation with just NumPy and the evaluator on the import path."""
    import numpy
    from .test_wickir_eval_standalone import _zero_order_response_record

    # -I -S disables site-packages, editable-install hooks and inherited PYTHONPATH.
    package = tmp_path / "validation"
    package.mkdir()
    shutil.copyfile(ROOT / "validation" / "__init__.py", package / "__init__.py")
    shutil.copytree(ROOT / "validation" / "wickir_eval", package / "wickir_eval",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "numpy").symlink_to(Path(numpy.__file__).resolve().parent, target_is_directory=True)
    # Wheel layouts with separately bundled BLAS libraries (Linux / Windows).
    libs = Path(numpy.__file__).resolve().parent.parent / "numpy.libs"
    if libs.is_dir():
        (tmp_path / "numpy.libs").symlink_to(libs, target_is_directory=True)

    wire = tmp_path / "response.json"
    if "WICKIR_WHEEL_RECORD" in os.environ:
        shutil.copyfile(os.environ["WICKIR_WHEEL_RECORD"], wire)
    else:
        wire.write_text(json.dumps(_zero_order_response_record()), encoding="utf-8")
    code = """
import importlib, importlib.util, math, pkgutil, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
for name in ("sft_wick", "scipy", "sympy", "validation.worker", "validation.lower",
             "validation.lower_v042", "validation.lowering_parts"):
    assert importlib.util.find_spec(name) is None, name
from validation import wickir_eval
for module in pkgutil.walk_packages(wickir_eval.__path__, wickir_eval.__name__ + "."):
    importlib.import_module(module.name)
import numpy as np
result = wickir_eval.evaluate_diagram(
    Path(sys.argv[2]), r_fn=lambda t, s: np.exp(-0.8 * (t-s)),
    c_fn=lambda *args: 0, couplings={}, n_gauss=16,
)
exact = (math.exp(-0.8) - math.exp(-1.44)) / 0.8
assert abs(result.value - exact) < 1e-14, (result.value, exact)
assert all(name == "validation" or name.startswith("validation.wickir_eval")
           or name.partition(".")[0] not in {"validation", "scipy", "sft_wick", "sympy"}
           for name in sys.modules)
"""
    subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code, str(tmp_path), str(wire)],
                   cwd=tmp_path, check=True)

"""GD1-GD3: a committed markdown file still matches the script that writes it.

Several documentation files under ``examples/`` are written by a script:
``budget.md`` by ``demo2_kappa4/make_figures.py``, ``order1_diagrams.md`` by
``table1/generate_table1.py``, the diagram README by ``demo3/make_figures.py``.
Editing such a file by hand looks like a normal documentation change and
survives review, then the next run of the generator silently writes the old
text back.  That happened during the 0.6.0 prose pass: a rewrite of
``order1_diagrams.md`` landed while ``generate_table1.py`` still held the
previous sentence.

Re-running a generator here is not an option (minutes to an hour, and some
need caches that are not in the repository).  Instead each generator is
parsed, and every literal prose run it writes must appear verbatim in one of
its output files.  A run is the text between two interpolations, so an
f-string contributes its fixed parts and the values it formats are not
checked.  Strings that never reach the output are skipped, and the rule for
skipping them is structural rather than a list of exceptions: docstrings,
strings inside a ``raise``, and strings handed to a plotting call.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# (generator, files it writes).  A generator's runs may appear in any of them.
GENERATORS = [
    pytest.param(
        "examples/paper_assets/demo2_kappa4/make_figures.py",
        ["examples/paper_assets/demo2_kappa4/budget.md",
         "examples/paper_assets/demo2_kappa4/fk_diagrams.md",
         "examples/demo2/INTERPRETATION.md"],
        id="GD1_demo2_budget",
    ),
    pytest.param(
        "examples/paper_assets/table1/generate_table1.py",
        ["examples/paper_assets/table1/table1.md",
         "examples/paper_assets/table1/order1_diagrams.md",
         "examples/paper_assets/table1/tab_scaling.tex"],
        id="GD2_table1",
    ),
    pytest.param(
        "examples/demo3/make_figures.py",
        ["examples/demo3/diagrams/README.md", "examples/demo3/README.md"],
        id="GD3_demo3_diagrams",
    ),
]

MIN_WORDS = 8          # shorter runs are table cells, axis labels, punctuation
PLOT_CALL_PREFIXES = ("set_", "plot", "legend", "suptitle", "title", "text",
                      "annotate", "bar", "axhline", "axvline", "errorbar",
                      "fill_between", "savefig", "label")


def _skipped_nodes(tree: ast.AST) -> set[int]:
    """Ids of string nodes that cannot reach the generated file."""
    skip: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                skip.add(id(body[0].value))          # docstring
        elif isinstance(node, ast.Raise):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    skip.add(id(sub))                # exception message
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", None) or getattr(node.func, "id", "")
            is_plot = isinstance(name, str) and name.startswith(PLOT_CALL_PREFIXES)
            for kw in node.keywords:                 # label=…, title=…
                if kw.arg in ("label", "title", "xlabel", "ylabel"):
                    for sub in ast.walk(kw.value):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            skip.add(id(sub))
            if is_plot:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        skip.add(id(sub))
    return skip


def _prose_runs(tree: ast.AST) -> list[str]:
    """Literal text runs that look like prose, f-string fragments included."""
    skip = _skipped_nodes(tree)
    runs: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in skip:
                runs.append(node.value)
    return runs


def _is_prose(text: str) -> bool:
    if "$" in text or "\\" in text or "|" in text:
        return False                                  # LaTeX, table rows
    return len(text.split()) >= MIN_WORDS


@pytest.mark.parametrize("generator, outputs", GENERATORS)
def test_generated_file_matches_its_generator(generator: str,
                                              outputs: list[str]) -> None:
    gen_path = REPO / generator
    tree = ast.parse(gen_path.read_text(encoding="utf-8"))
    haystack = "\n".join((REPO / p).read_text(encoding="utf-8") for p in outputs)

    checked, drifted = 0, []
    for run in _prose_runs(tree):
        text = run.strip()
        if not _is_prose(text):
            continue
        checked += 1
        if text not in haystack:
            drifted.append(text)

    assert checked >= 3, (
        f"{generator}: only {checked} prose runs found, so this test would "
        f"pass without checking anything"
    )
    assert not drifted, (
        f"{generator} writes text that is not in {outputs}.  Either the "
        f"generated file was hand-edited (re-running the generator would "
        f"revert it) or the generator was changed without regenerating.\n"
        + "\n".join(f"  - {t[:160]!r}" for t in drifted)
    )


def test_demo2_interpretation_quotes_the_current_numerical_budget():
    """Fixed-prose checks cannot detect stale interpolated error estimates.

    Recompute the key error sizes and residual statistics from the saved
    arrays, independently of the figure generator's formatted prose.
    """
    import numpy as np

    text = (REPO / "examples/demo2/INTERPRETATION.md").read_text()
    with np.load(REPO / "examples/paper_assets/demo2_kappa4/budget.npz",
                 allow_pickle=False) as b:
        for channel, tolerance in (("ffk4", 1e-4), ("fffk", 1e-4), ("ffff", 1e-3)):
            for pair in ("00", "01", "11"):
                ref = b[f"ref_{channel}_{pair}"]
                error = np.abs(b[f"{channel}_{pair}"] - ref)
                nonzero = ref != 0
                relative = np.max(error[nonzero] / np.abs(ref[nonzero])) if nonzero.any() else 0
                assert (f"| {channel.upper()} | {pair} | {error.max():.2e} | "
                        f"{relative:.2e} |") in text
                assert np.all(error <= tolerance*np.abs(ref) + 1e-20)
        assert f"{b['ref_fffk_01'][-1, 0]:.9e}" in text
        assert f"{b['ref_fk5_01'][-1, 0]:.6e}" in text

        # r=0 is a node of both theory grids and the simulation grid.
        assert b["r"][0] == b["r_sub"][0] == b["r_sim"][0] == 0.0
        total = sum(b[f"{channel}_01"][:, 0] for channel in
                    ("o0_exact", "ff_exact", "fk", "ffk4", "fffk", "ffff"))
        residual = b["sim_extrap_xi"][1, :, 0] - total
        pull = residual / b["sim_extrap_err"][1, :, 0]
        leading_pull = ((b["sim_extrap_xi"][1, :, 0] - b["fk_01"][:, 0])
                        / b["sim_extrap_err"][1, :, 0])
        assert (f"χ² from {np.sum(leading_pull**2):.1f} to "
                f"{np.sum(pull**2):.1f}") in text
        assert f"{np.mean(pull):+.2f}" in text

        i = int(np.argmin(np.abs(b["t"] - 15.0)))
        value = b["sim_extrap_xi"][1, i, 0]
        error = b["sim_extrap_err"][1, i, 0]
        assert f"{value:.3e} ± {error:.2e}" in text
        assert f"{total[i]:.3e}" in text
        assert f"{residual[i]:+.2e} ({pull[i]:+.1f}σ)" in text


def test_demo2_diagonal_figure_includes_every_listed_channel(monkeypatch):
    """FFFK_00 is nonzero: the plotted total must agree with the budget."""
    import importlib.util
    import numpy as np
    from matplotlib.figure import Figure

    path = REPO / "examples/paper_assets/demo2_kappa4/make_figures.py"
    spec = importlib.util.spec_from_file_location("demo2_budget_figures_test", path)
    figures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figures)
    saved = []
    monkeypatch.setattr(Figure, "savefig", lambda fig, *args, **kwargs: saved.append(fig))
    figures.fig_xi00_vs_time()
    expected = sum(figures.B[f"{channel}_00"][:, 0] for channel in
                   ("o0_exact", "ff_exact", "fk", "ffk4", "fffk", "ffff"))
    simulation = figures.B["sim_extrap_xi"][0, :, 0]
    for axis, want in zip(saved[0].axes, (expected, simulation - expected)):
        assert any(np.shape(line.get_ydata()) == want.shape
                   and np.allclose(line.get_ydata(), want, rtol=1e-13, atol=1e-20)
                   for line in axis.lines), "figure omits a nonzero channel from its total"


def test_release_ledger_uses_the_recorded_inputs_and_values():
    import hashlib
    import json
    import runpy
    from fractions import Fraction

    tool = runpy.run_path(str(REPO / "tools/release_ledger.py"))
    docs = REPO / "docs/verification"
    ledger = json.loads((docs / "release_drift.json").read_text())
    published = (docs / "release_drift.rst").read_text()
    assert tool["render"](ledger) == published
    assert set(ledger["input_sha256"]) == {
        "v061-v070.yaml", "v061-v070-declared.yaml", "v061-v070-references.yaml",
        "brownian/gl.yaml", "brownian/nquad.yaml", "brownian/qmc.yaml",
    }
    for name, digest in ledger["input_sha256"].items():
        path = REPO / "tools/drift_corpus" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name

    # The order-zero Brownian integral is piecewise linear in the swept time.
    # The exact rational reference also checks the rounded value in the input.
    expected = {(case, t) for case in ("brownian-gl", "brownian-qmc", "brownian-nquad")
                for t in (0.65, 1.4)}
    rows = ledger["rows"]
    assert {(row["case"], row["coordinates"]["t_y"]) for row in rows} == expected
    assert len(rows) == len(expected)
    for row in rows:
        ty = Fraction(str(row["coordinates"]["t_y"]))
        window = ty - Fraction("0.2")
        reference = float(window**2 / 2 + (Fraction("1.4") - ty) * window)
        assert row["reference"]["value"] == reference
        for side in ("baseline", "candidate"):
            assert row[f"{side}_abs_error"] == abs(row[side] - reference)
        if row["case"] == "brownian-gl" and ty == Fraction("0.65"):
            assert row["reference_verdict"] == "toward reference"
            assert row["candidate_abs_error"] < row["baseline_abs_error"]
            assert ledger["declarations"][row["declaration"]]["kind"] == "moved"
        else:
            assert row["classification"] == "bitwise"
            assert row["baseline"].hex() == row["candidate"].hex()

    qmc = next(row for row in rows if row["case"] == "brownian-qmc"
               and row["coordinates"]["t_y"] == 0.65)
    qmc["candidate_error_estimate"] = 8.0
    assert tool["render"](ledger) != published


def test_v080_release_ledger_covers_changed_covariances_and_controls():
    import hashlib
    import json
    import runpy

    tool = runpy.run_path(str(REPO / "tools/release_ledger.py"))
    docs = REPO / "docs/verification"
    old_ledger = json.loads((docs / "release_drift.json").read_text())
    release_dir = docs / "v080"
    ledger = json.loads((release_dir / "release_drift.json").read_text())
    assert tool["render"](ledger) == (release_dir / "release_drift.rst").read_text()
    assert ledger["ok"] and ledger["gate"] == "default-change"
    assert (ledger["baseline"]["version"], ledger["candidate"]["version"]) == ("0.7.0", "0.8.0")
    assert ledger["baseline"]["kind"] == ledger["candidate"]["kind"] == "wheel"

    inputs = REPO / "tools/drift_corpus"
    required = {"v070-v080.yaml", "v070-v080-declared.yaml", "v070-v080-references.yaml",
                "v080/reference.py", "v080/demo1-default.yaml", "v080/gaussian-default.yaml",
                "brownian/gl.yaml", "brownian/qmc.yaml", "brownian/nquad.yaml"}
    assert ledger["input_sha256"].keys() == required
    for name, digest in ledger["input_sha256"].items():
        assert hashlib.sha256((inputs / name).read_bytes()).hexdigest() == digest, name

    reference = runpy.run_path(str(inputs / "v080/reference.py"))
    demo0, demo2 = reference["demo1_reference"]()
    changed = {("demo1-default-c", 0): demo0, ("demo1-default-c", 2): demo2,
               ("gaussian-default-c", 0): reference["gaussian_reference"]()}
    controls = {(row["case"], row["coordinates"]["t_y"]): row["reference"]["value"]
                for row in old_ledger["rows"]}
    assert len(ledger["rows"]) == len(changed) + len(controls)
    for row in ledger["rows"]:
        case, coordinates = row["case"], row["coordinates"]
        if case.startswith("brownian-"):
            assert row["reference"]["value"] == controls.pop((case, coordinates["t_y"]))
            assert row["classification"] == "bitwise"
            assert row["baseline"].hex() == row["candidate"].hex()
            assert row["baseline_error_estimate"].hex() == row["candidate_error_estimate"].hex()
        else:
            expected = changed.pop((case, coordinates["order"]))
            assert row["reference"]["value"] == pytest.approx(expected, rel=2e-14, abs=0.0)
            assert row["classification"] == "moved"
            assert row["reference_verdict"] == "toward reference"
            declaration = ledger["declarations"][row["declaration"]]
            assert declaration["case"] == case and declaration["kind"] == "moved"
            for side in ("baseline", "candidate"):
                assert row[f"{side}_abs_error"] == abs(row[side] - row["reference"]["value"])
            assert row["candidate_abs_error"] < row["baseline_abs_error"]
    assert not changed and not controls


def test_v090_release_ledger_preserves_positions_for_custom_white_noise():
    import hashlib
    import json
    import runpy
    from itertools import product

    directory = REPO / "docs/verification/v090"
    ledger = json.loads((directory / "release_drift.json").read_text())
    tool = runpy.run_path(str(REPO / "tools/release_ledger.py"))
    assert tool["render"](ledger) == (directory / "release_drift.rst").read_text()
    assert ledger["ok"] and ledger["gate"] == "default-change"
    assert (ledger["baseline"]["version"], ledger["candidate"]["version"]) == ("0.8.1", "0.9.0")
    inputs = REPO / "tools/drift_corpus"
    assert set(ledger["input_sha256"]) == {
        "v081-v090.yaml", "v081-v090-declared.yaml", "v081-v090-references.yaml",
        "v090/custom.yaml", "v090/general.yaml", "v090/sigma.py",
    }
    for name, digest in ledger["input_sha256"].items():
        assert hashlib.sha256((inputs / name).read_bytes()).hexdigest() == digest, name

    # One shared Brownian driver gives X(x, t) = (1+x) W(t).
    expected = set(product(("custom", "general"), range(3), range(3)))
    for row in ledger["rows"]:
        x, y = row["coordinates"]["x"], row["coordinates"]["y"]
        expected.remove((row["case"], x, y))
        assert row["coordinates"]["t_final"] == 1.0
        reference = (1 + x) * (1 + y)
        assert row["reference"]["value"] == reference
        assert row["candidate"] == pytest.approx(reference, rel=2e-15, abs=0.0)
        if row["case"] == "custom" and x and y:
            assert row["classification"] == "moved"
            assert row["reference_verdict"] == "toward reference"
            assert row["candidate_abs_error"] < row["baseline_abs_error"]
        else:
            assert row["classification"] == "bitwise"
            assert row["baseline"].hex() == row["candidate"].hex()
    assert not expected

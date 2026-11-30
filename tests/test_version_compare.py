"""Exercise the release comparison using planted outcomes in two installs."""

import hashlib
import json
import math
from pathlib import Path
import runpy
from zipfile import ZipFile

import pytest

from sft_wick.workflow.cli import main


def _install(path, values, version):
    pkg = path / "sft_wick"
    workflow = pkg / "workflow"
    workflow.mkdir(parents=True)
    (pkg / "__init__.py").write_text(f"__version__ = {version!r}\n")
    (workflow / "__init__.py").touch()
    (workflow / "config.py").write_text(
        f"""from types import SimpleNamespace

VALUES = {values!r}


def _parse_workflow(raw, base_dir):
    assert raw["output"] == []
    assert raw["expand"]["cache_path"] is None
    assert raw["propagators"]["cache_path"] is None
    return raw


class Totals(list):
    def to_dict(self, orient):
        assert orient == "records"
        return [{{"order": r["order"], "x": r["x"], "value": r["value"]}} for r in self]


def run_workflow(config, progress):
    assert progress is False
    if config["system"].get("refuse") and "refuse" in VALUES:
        raise ValueError("planted workflow refusal")
    rows = [
        dict(order=2, x=x, error=e, value=v)
        for x, (v, e) in VALUES.items() if x != "refuse"
    ]
    return SimpleNamespace(rows=rows), Totals(rows)
"""
    )
    return path


def _review_test_algorithms(monkeypatch, module, *definitions):
    """Install fixture-specific attestations in the release verifier only."""
    from sft_wick.workflow._release_algorithms import REVIEWED_ALGORITHMS, ReviewedCalculation

    for name, algorithm, operation, source in definitions:
        digest = hashlib.sha256(source.encode()).hexdigest()
        site = f"{module}:{name}"
        calculation = ReviewedCalculation(algorithm, operation, {site: (digest,)})
        monkeypatch.setitem(REVIEWED_ALGORITHMS, site, calculation)


# Two reviewed reductions, both of which use the same mathematical primitive.
_SQRT = "def old(): return math.sqrt(abs(-1.0))\n"
_POWER = "def new(): return abs(-1.0) ** 0.5\n"


def _review_pair(monkeypatch, module):
    _review_test_algorithms(monkeypatch, module,
                            ("old", "sqrt", "math.sqrt(abs(-1.0))", _SQRT),
                            ("new", "power", "abs(-1.0) ** 0.5", _POWER))


def _corpus(path, *case_lines):
    corpus = path / "corpus.yaml"
    corpus.write_text("cases:\n" + "\n".join(f"  - {case}" for case in case_lines))
    return corpus


def _config(path, *, method="qmc_vectorized", refuse=False, seed=42):
    path.write_text(
        f"""system: {{refuse: {str(refuse).lower()}}}
expand: {{cache_path: retained.joblib}}
propagators: {{cache_path: retained.joblib}}
sweep: {{method: {method}, seed: {seed if seed is not None else 'null'}}}
output: [{{type: table, path: retained.txt}}]
"""
    )
    return path


def _compare(corpus, baseline, candidate, path, *extra):
    code = main([
        "compare-versions", str(corpus),
        "--baseline", str(baseline),
        "--candidate", str(candidate),
        "--json", str(path),
        *map(str, extra),
    ])
    return code, json.loads(path.read_text()) if path.exists() else None


def _rows(report, case_id="probe"):
    selected = next(case for case in report["cases"] if case["id"] == case_id)
    return {row["coordinates"]["x"]: row for row in selected["rows"]}


def test_version_gate_uses_planted_values_and_requires_qmc_declarations(tmp_path):
    baseline = _install(tmp_path / "old" / "src", {
        0: (1.0, 0.0), 1: (1.0, 0.0), 2: (1.0, 1e-8), 3: (1.0, 1e-8),
    }, "0.5.0")
    candidate_dir = _install(tmp_path / "new", {
        0: (1.0, 0.0), 1: (math.nextafter(1.0, math.inf), 0.0),
        2: (1.0 + 1e-9, 1e-8), 3: (1.001, 1e-8),
    }, "0.6.0")
    candidate = tmp_path / "candidate.whl"
    with ZipFile(candidate, "w") as archive:
        for file in candidate_dir.rglob("*.py"):
            archive.write(file, file.relative_to(candidate_dir))

    _config(tmp_path / "qmc.yaml")
    corpus = _corpus(tmp_path, "{id: probe, config: qmc.yaml}")
    code, report = _compare(corpus, baseline.parent, candidate, tmp_path / "report.json")
    assert code == 1
    assert report["baseline"]["version"] == "0.5.0"
    assert report["candidate"]["version"] == "0.6.0"
    rows = _rows(report)
    assert {x: row["classification"] for x, row in rows.items()} == {
        0: "bitwise", 1: "round-off", 2: "within uncertainty", 3: "moved",
    }
    assert not rows[2]["declared"]
    assert not rows[3]["declared"]

    declared = tmp_path / "declared.yaml"
    declared.write_text(
        """changes:
  - {case: probe, where: {x: 2}, kind: moved, reason: Declared QMC movement}
  - {case: probe, where: {x: 3}, kind: redrawn, reason: Changed sampler}
"""
    )
    code, report = _compare(
        corpus, baseline.parent, candidate, tmp_path / "declared.json",
        "--declared", declared,
    )
    assert code == 0
    assert _rows(report)[2]["classification"] == "within uncertainty"
    assert _rows(report)[2]["declared"]
    assert _rows(report)[3]["classification"] == "redrawn"
    assert len(report["candidate"]["sha256"]) == 64
    assert not (tmp_path / "retained.joblib").exists()
    assert not (tmp_path / "retained.txt").exists()


def test_version_gate_aligns_by_physical_axes_and_reports_absent_rows(tmp_path):
    baseline = _install(tmp_path / "old", {0: (2.0, 0.0), 1: (3.0, 0.0)}, "0.5")
    candidate = _install(tmp_path / "new", {2: (4.0, 0.0), 0: (2.0, 0.0)}, "0.6")
    _config(tmp_path / "gl.yaml", method="gauss_legendre")
    corpus = _corpus(tmp_path, "{id: probe, config: gl.yaml}")
    code, report = _compare(corpus, baseline, candidate, tmp_path / "report.json")
    assert code == 1
    assert {x: row["classification"] for x, row in _rows(report).items()} == {
        0: "bitwise", 1: "row only on one side", 2: "row only on one side",
    }


def test_version_gate_distinguishes_refusal_and_allows_other_cases_to_run(tmp_path):
    baseline = _install(tmp_path / "old", {0: (2.0, 0.0), "refuse": (0.0, 0.0)}, "0.5")
    candidate = _install(tmp_path / "new", {0: (2.0, 0.0)}, "0.6")
    _config(tmp_path / "refuse.yaml", refuse=True)
    for name, extra in (("date", "2026-01-02"), ("infinity", ".inf")):
        config = _config(tmp_path / f"{name}.yaml")
        with config.open("a") as stream:
            stream.write(f"extra: {extra}\n")
    _config(tmp_path / "normal.yaml")
    corpus = _corpus(
        tmp_path,
        "{id: refusal, config: refuse.yaml}",
        "{id: date, config: date.yaml}",
        "{id: infinity, config: infinity.yaml}",
        "{id: normal, config: normal.yaml}",
    )
    code, report = _compare(corpus, baseline, candidate, tmp_path / "report.json")
    assert code == 1
    assert report["cases"][0]["classification"] == "refused on one side"
    assert report["cases"][0]["candidate"]["rows"][0]["value"] == 2.0
    for case in report["cases"][1:3]:
        assert case["classification"] == "refused on both sides"
        assert "could not encode worker request" in case["baseline"]["failure"]
        assert "could not encode worker request" in case["candidate"]["failure"]
    assert _rows(report, "normal")[0]["classification"] == "bitwise"


@pytest.mark.parametrize("scale", [1e-300, 1.0, 1e300])
def test_version_gate_roundoff_boundary_is_relative_at_every_scale(scale):
    from sft_wick.workflow.version_compare import _classify

    far = scale
    while abs(far - scale) / far <= 4.5e-16:
        near = far
        far = math.nextafter(far, math.inf)
    baseline = {"value": scale, "error": None}
    assert _classify(baseline, {"value": near, "error": None}, False) in {"bitwise", "round-off"}
    assert _classify(baseline, {"value": far, "error": None}, False) == "moved"
    assert _classify({"value": 0.0, "error": None}, baseline, False) == "moved"


def test_version_driver_runs_against_selected_package(tmp_path):
    baseline = _install(tmp_path / "old", {}, "0.5")
    candidate = _install(tmp_path / "new", {}, "0.7")
    (tmp_path / "driver.py").write_text(
        """from sft_wick import __version__

def run():
    return [dict(coordinates=dict(x=0, order=2), value=float(__version__), error=None)]
"""
    )
    corpus = _corpus(tmp_path, "{id: probe, driver: driver.py, method: gauss_legendre}")
    code, report = _compare(corpus, baseline, candidate, tmp_path / "report.json")
    assert code == 1
    assert _rows(report)[0]["baseline"]["value"] == 0.5
    assert _rows(report)[0]["candidate"]["value"] == 0.7


def test_version_gate_does_not_overwrite_input(tmp_path):
    baseline = _install(tmp_path / "old", {0: (2.0, 0.0)}, "0.5")
    candidate = _install(tmp_path / "new", {0: (2.0, 0.0)}, "0.6")
    config = _config(tmp_path / "probe.yaml")
    text = config.read_text()
    corpus = _corpus(tmp_path, "{id: probe, config: probe.yaml}")
    assert main([
        "compare-versions", str(corpus),
        "--baseline", str(baseline), "--candidate", str(candidate),
        "--json", str(config), "--force",
    ]) == 1
    assert config.read_text() == text


def test_version_gate_refuses_unseeded_qmc(tmp_path):
    values = {0: (2.0, 0.0)}
    baseline = _install(tmp_path / "old", values, "0.5")
    candidate = _install(tmp_path / "new", values, "0.6")
    _config(tmp_path / "probe.yaml", seed=None)
    corpus = _corpus(tmp_path, "{id: probe, config: probe.yaml}")
    code, report = _compare(corpus, baseline, candidate, tmp_path / "report.json")
    assert code == 1
    assert report["cases"][0]["classification"] == "refused on both sides"
    assert "fixed sweep.seed" in report["cases"][0]["baseline"]["failure"]


def test_version_gate_hashes_the_input_that_was_parsed(tmp_path, monkeypatch):
    from sft_wick.workflow import version_compare

    values = {0: (2.0, 0.0)}
    baseline = _install(tmp_path / "old", values, "0.5")
    candidate = _install(tmp_path / "new", values, "0.6")
    config = _config(tmp_path / "probe.yaml")
    original = config.read_bytes()
    corpus = _corpus(tmp_path, "{id: probe, config: probe.yaml}")
    load_cases = version_compare._load_cases

    def replace_after_load(*args):
        loaded = load_cases(*args)
        config.write_bytes(original + b"\n# Replaced after loading\n")
        return loaded

    monkeypatch.setattr(version_compare, "_load_cases", replace_after_load)
    code, report = _compare(corpus, baseline, candidate, tmp_path / "report.json")
    assert code == 1
    assert report["input_sha256"][str(config.resolve())] == hashlib.sha256(original).hexdigest()
    assert report["input_sha256_after"][str(config.resolve())] != hashlib.sha256(original).hexdigest()


@pytest.mark.heavy
@pytest.mark.parametrize(("case", "file", "before", "after", "old", "new"), [
    ("exponential", "phi", "egd * 2.0 * tl", "egd * (2.0 + 1e-10) * tl",
     2.0 / math.e, 2.0 / math.e + 1e-10),
    ("table", "workflow/config.py", 'interp_method: str = "linear"', 'interp_method: str = "nearest"',
     1.125, 1.0),
], ids=["exponential-coefficient", "table-interpolator-default"])
def test_default_change_gate_rejects_declared_regression_on_real_workflow(
    tmp_path, case, file, before, after, old, new,
):
    """The ordinary gate accepts the very same movement that the direction gate rejects."""
    import shutil
    root = Path(__file__).resolve().parents[1]
    corpus_dir = root / "tools/drift_corpus/defaults"
    candidate = tmp_path / "candidate"
    package = candidate / "sft_wick"
    shutil.copytree(root / "src/sft_wick", package, ignore=shutil.ignore_patterns("__pycache__"))
    if case == "exponential":
        from sft_wick.workflow.closed_forms import _phi_closed

        file = _phi_closed.__module__.removeprefix("sft_wick.").replace(".", "/") + ".py"
    target = package / file
    source = target.read_text()
    assert source.count(before) == 1
    target.write_text(source.replace(before, after))
    declared = tmp_path / "declarations.yaml"
    declared.write_text(f"changes:\n- {{case: {case}, where: {{}}, kind: moved, reason: planted change}}\n")
    args = ("--references", corpus_dir / "references.yaml", "--declared", declared)
    for gate, expected_code in (((), 0), (("--gate", "default-change"), 1)):
        code, report = _compare(corpus_dir / "cases.yaml", root, candidate,
                                tmp_path / f"report-{expected_code}.json", *args, *gate)
        assert code == expected_code, report
        rows = {c["id"]: c["rows"][0] for c in report["cases"]}
        affected = rows.pop(case)
        assert affected["baseline"]["value"] == pytest.approx(old, rel=3e-15, abs=0)
        assert affected["candidate"]["value"] == pytest.approx(new, rel=3e-15, abs=0)
        assert affected["declared"]
        assert affected["classification"] == "moved"
        assert affected["reference_verdict"] == "away from reference"
        control, = rows.values()
        assert control["classification"] == "bitwise"
        assert control["reference_verdict"] == "unchanged"


def test_reference_gate_keeps_qmc_measurement_and_conservatively_handles_bounds(tmp_path):
    baseline = _install(tmp_path / "old", {0: (1.0, .2), 1: (1.0, .2), 2: (1.0, .2)}, "0.5")
    candidate = _install(tmp_path / "new", {0: (1.1, .2), 1: (1.1, .2), 2: (1.1, .2)}, "0.7")
    _config(tmp_path / "qmc.yaml")
    corpus = _corpus(tmp_path, "{id: probe, config: qmc.yaml}")
    declared = tmp_path / "declared.yaml"
    declared.write_text("changes:\n- {case: probe, where: {}, kind: redrawn, reason: sampler}\n")
    refs = tmp_path / "refs.yaml"
    refs.write_text("""references:
- {case: probe, where: {x: 0}, value: 1.2, source: exact}
- {case: probe, where: {x: 1}, value: 1.2, source: exact, baseline_bound: .01, candidate_bound: .01, bound_source: certified}
- {case: probe, where: {x: 2}, value: 1.2, source: exact, baseline_bound: .06, candidate_bound: .06, bound_source: certified}
""")
    code, report = _compare(corpus, baseline, candidate, tmp_path / "report.json", "--gate",
                            "default-change", "--declared", declared, "--references", refs)
    assert code == 1
    rows = _rows(report)
    assert [r["reference_verdict"] for r in rows.values()] == [
        "indeterminate", "toward reference", "indeterminate",
    ]
    assert all(r["measured_classification"] == "within uncertainty" and
               r["classification"] == "redrawn" for r in rows.values())
    assert rows[1]["ok"]


def test_deprecation_compares_distinct_routes_with_calibrated_row_coverage(tmp_path, monkeypatch):
    baseline = _install(tmp_path / "pkg", {}, "0.7")
    retired = "def retired(): return abs(-1.0)\n"
    replacement = "def replacement(): return math.sqrt(1.050625)\n"
    (baseline / "sft_wick/numerics.py").write_text("import math\n" + retired + replacement)
    _review_test_algorithms(monkeypatch, "sft_wick.numerics",
                            ("retired", "abs", "abs(-1.0)", retired),
                            ("replacement", "sqrt", "math.sqrt(1.050625)", replacement))
    for route in ("retired", "replacement"):
        (tmp_path / f"{route}.py").write_text(
            f"from sft_wick.numerics import {route}\n"
            f"def run():\n    return [dict(coordinates=dict(x=0), value={route}(), error=None)]\n")
        (tmp_path / f"{route}.yaml").write_text(
            f"cases:\n- {{id: probe, driver: {route}.py, method: exact, "
            f"route: 'sft_wick.numerics:{route}'}}\n")
    old = tmp_path / "retired.yaml"
    new = tmp_path / "replacement.yaml"
    refs = tmp_path / "ref.yaml"
    declared = tmp_path / "decl.yaml"
    declared.write_text("changes:\n- {case: probe, where: {}, kind: moved, reason: replacement}\n")
    options = ("--candidate-corpus", new, "--gate", "deprecation", "--declared", declared, "--references", refs)

    def run(allowance, name):
        ref = {"case": "probe", "where": {"x": 0}, "value": 1.025, "source": "exact"}
        if allowance is not None:
            ref.update(replacement_atol=allowance, calibration="independent interval of validity")
        refs.write_text(json.dumps({"references": [ref]}))
        return _compare(old, baseline, baseline, tmp_path / f"{name}.json", *options)

    assert run(None, "missing")[0] == 1
    assert run(.02, "outside")[0] == 1
    code, report = run(.03, "inside")
    assert code == 0
    assert report["schema"] == 2
    perturbed = _rows(report)[0]["route_perturbed_values"]
    assert perturbed["baseline"] != 1.0 and perturbed["candidate"] != 1.025
    publish = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/release_ledger.py"))
    portable = publish["snapshot"](report, tmp_path)
    assert portable["rows"][0]["route_perturbed_values"] == perturbed
    assert portable["route_evidence"]["probe"]["candidate"]["control_hits"] == {
        "sft_wick.numerics:retired": 0, "sft_wick.numerics:replacement": 1}
    assert _rows(report)[0]["reference_verdict"] == "toward reference"
    assert report["input_sha256"][str(refs)] == hashlib.sha256(refs.read_bytes()).hexdigest()
    assert str(tmp_path / "replacement.py") in report["input_sha256"]
    assert _compare(old, baseline, baseline, tmp_path / "same.json", "--gate",
                    "deprecation", "--references", refs)[0] == 1
    assert _compare(old, baseline, baseline, tmp_path / "different-inputs.json", "--gate",
                    "default-change", "--references", refs, "--candidate-corpus", new)[0] == 1
    new.write_text(new.read_text().replace("id: probe", "id: unrelated"))
    assert _compare(old, baseline, baseline, tmp_path / "uncovered.json", *options)[0] == 1


@pytest.mark.parametrize("where, repeat, message", [
    ({"x": 9}, False, "matched 0 rows"),
    ({}, False, "matched 2 rows"),
    ({"x": 0}, True, "several references"),
])
def test_reference_selector_must_identify_one_physical_row(tmp_path, where, repeat, message):
    package = _install(tmp_path / "pkg", {0: (1.0, 0), 1: (2.0, 0)}, "0.7")
    _config(tmp_path / "gl.yaml", method="gauss_legendre")
    corpus = _corpus(tmp_path, "{id: probe, config: gl.yaml}")
    ref = dict(case="probe", where=where, value=1.0, source="exact")
    refs = tmp_path / "refs.yaml"
    refs.write_text(json.dumps({"references": [ref] * (2 if repeat else 1)}))
    code, report = _compare(corpus, package, package, tmp_path / "report.json", "--references", refs)
    assert code == 1
    assert any(message in failure for failure in report["failures"])


@pytest.mark.parametrize("old,new,ref,expected", [
    (1.0, -1.0, 0.0, "indeterminate"),
    (1e-310, 2e-310, 0.0, "away from reference"),
    (-1.7e308, -1.6e308, 1.7e308, "toward reference"),
    (1.0 - 4e-16, 1.0 + 4e-16, 1.0, "unchanged"),
])
def test_reference_distance_extremes_and_symmetric_rows(old, new, ref, expected):
    from sft_wick.workflow._version_reference import reference_check

    row = dict(baseline=dict(value=old), candidate=dict(value=new), measured_classification="moved")
    reference_check(row, {"value": ref}, requires_bounds=False, gate=None, roundoff=4.5e-16)
    assert row["reference_verdict"] == expected
    assert row["baseline_abs_error"] > 0
    json.dumps(row, allow_nan=False)

@pytest.mark.parametrize("kind", ["config", "driver", "wheel"])
def test_deprecation_refuses_relocated_identical_code_and_corpus(tmp_path, kind):
    import shutil

    old = _install(tmp_path / "old" / "src", {0: (1.0, 0.0)}, "0.7")
    new = tmp_path / "copy"
    shutil.copytree(old, new)
    if kind == "wheel":
        wheel = tmp_path / "copy.whl"
        with ZipFile(wheel, "w") as archive:
            for file in new.rglob("*.py"):
                archive.write(file, file.relative_to(new))
        new = wheel
    # Installed metadata and corpus comments have no effect on the route.
    (old.parent / "pyproject.toml").write_text("# source distribution\n")
    corpora = []
    for side in ("before", "after"):
        directory = tmp_path / side
        directory.mkdir()
        if kind == "driver":
            (directory / f"{side}.py").write_text(
                "def run():\n    return [dict(coordinates={'x': 0}, value=1.0, error=None)]\n")
            method = "exact" if side == "before" else "gauss_legendre"
            # A provenance file may differ without being read by run().
            (directory / f"{side}.dat").write_text(f"Archived notes for {side}")
            case = f"{{id: probe, driver: {side}.py, method: {method}, inputs: [{side}.dat]}}"
        else:
            (directory / f"{side}.py").write_text("COUPLING = 1\n")
            cfg = _config(directory / f"{side}.yaml", method="gauss_legendre")
            cfg.write_text(cfg.read_text() + f"module: {side}.py\n# {side} package\n")
            case = f"{{id: probe, config: {side}.yaml}}"
        corpora.append(_corpus(directory, case))
    refs = tmp_path / "ref.yaml"
    refs.write_text("""references:
- {case: probe, where: {x: 0}, value: 1.0, source: exact, replacement_atol: 0, calibration: exact}
""")
    code, report = _compare(corpora[0], old, new, tmp_path / "report.json",
                            "--candidate-corpus", corpora[1], "--references", refs, "--gate", "deprecation")
    assert code == 1 and not report["ok"]
    assert report["baseline"]["package_sha256"] == report["candidate"]["package_sha256"]
    assert not _rows(report)[0]["ok"]
    assert "two distinct numerical route declarations" in _rows(report)[0]["replacement_failure"]


def test_deprecation_validates_execution_on_each_physical_row(tmp_path, monkeypatch):
    """Changing the driver, retaining an alias, or discarding its result cannot retire a path."""
    package = _install(tmp_path / "pkg", {}, "0.7")
    _review_pair(monkeypatch, "sft_wick.numerics")
    (package / "sft_wick/numerics.py").write_text(
        "import math\n" + _SQRT + _POWER + "alias = old\ndef wrapper(): return old()\n")
    refs = tmp_path / "refs.yaml"
    refs.write_text(json.dumps({"references": [
        dict(case="check", where={"x": x}, value=1.0, source="exact",
             calibration="exact", replacement_atol=0) for x in range(2)
    ]}))

    def manifest(name, route, expression):
        (tmp_path / f"{name}.py").write_text(
            "from sft_wick.numerics import old, new, alias, wrapper\n"
            "def run():\n"
            f"    return [dict(coordinates={{'x': x}}, value={expression}, error=None) for x in range(2)]\n")
        file = tmp_path / f"{name}.yaml"
        file.write_text(f"cases:\n- {{id: check, driver: {name}.py, method: exact, "
                        f"route: 'sft_wick.numerics:{route}'}}")
        return file

    old = manifest("before", "old", "old()")
    for label, route, expression, accepted in (
        ("discard", "new", "new() if x == 0 else (new(), 1.0)[1]", [True, False]),
        ("alias", "alias", "alias()", [False, False]),
        ("nested", "wrapper", "wrapper()", [False, False]),
        ("valid", "new", "new()", [True, True]),
    ):
        new = manifest(label, route, expression)
        code, report = _compare(old, package, package, tmp_path / f"{label}.json",
                                "--candidate-corpus", new, "--references", refs, "--gate", "deprecation")
        assert code == (0 if all(accepted) else 1)
        assert [row["ok"] for row in report["cases"][0]["rows"]] == accepted


def test_release_algorithm_registry_matches_current_calculations():
    from sft_wick.workflow._release_algorithms import REVIEWED_ALGORITHMS, attested_sites
    from sft_wick.workflow._version_worker import _RouteProbe

    root = Path(__file__).resolve().parents[1] / "src"
    for algorithm in {entry.algorithm for entry in REVIEWED_ALGORITHMS.values()}:
        sites = attested_sites(root, algorithm)
        calculations = [calc for calc in REVIEWED_ALGORITHMS.values() if calc.algorithm == algorithm]
        assert all(sites.keys() & calc.definitions.keys() for calc in calculations)
        operations = {site: REVIEWED_ALGORITHMS[site].operation for site in sites}
        assert _RouteProbe(root, {"operations": operations}).definitions.keys() == sites.keys()


@pytest.mark.heavy
@pytest.mark.parametrize("entry", ["config", "threaded-driver"])
def test_deprecation_proves_two_real_quadrature_routes(tmp_path, entry):
    """The integrator switch must reach both pinned-time Brownian outputs."""
    import shutil
    root = Path(__file__).resolve().parents[1]
    configs = root / "tools/drift_corpus/brownian"
    from sft_wick.evaluate import DiagramIntegrand

    for file, method in (("gl", "gauss_legendre"), ("nquad", "nquad")):
        shutil.copy(configs / f"{file}.yaml", tmp_path)
        producer = getattr(DiagramIntegrand, f"integrate_moment_{method}")
        route = f"{producer.__module__}:{producer.__qualname__}"
        if entry == "threaded-driver":
            (tmp_path / f"{file}.py").write_text(
                "from concurrent.futures import ThreadPoolExecutor\n"
                "from pathlib import Path\n"
                "from sft_wick.workflow.config import load_workflow_config, run_workflow\n"
                "def run():\n"
                "    config = load_workflow_config(Path(__file__).with_suffix('.yaml'))\n"
                "    with ThreadPoolExecutor(max_workers=1) as pool:\n"
                "        _, totals = pool.submit(run_workflow, config, progress=False).result()\n"
                "    return [dict(coordinates={'t_y': r.t_y}, value=r.value, error=None)\n"
                "            for r in totals.itertuples()]\n")
            source = f"driver: {file}.py, inputs: [{file}.yaml], method: {method}"
        else:
            source = f"config: {file}.yaml"
        (tmp_path / f"{file}-cases.yaml").write_text(
            f"cases:\n- {{id: brownian, {source}, route: '{route}'}}")
    references = tmp_path / "refs.yaml"
    references.write_text("""references:
- {case: brownian, where: {t_y: 0.65}, value: 0.43875, source: integrated Brownian covariance,
   replacement_atol: 1.0e-12, calibration: polynomial panel integral}
- {case: brownian, where: {t_y: 1.4}, value: 0.72, source: integrated Brownian covariance,
   replacement_atol: 1.0e-12, calibration: polynomial panel integral}
""")
    old, replacement = (tmp_path / f"{name}-cases.yaml" for name in ("gl", "nquad"))
    options = ("--candidate-corpus", replacement, "--references", references, "--gate", "deprecation")
    code, report = _compare(old, root, root, tmp_path / "real.json", *options)
    assert code == 0, report
    assert len(report["cases"][0]["rows"]) == 2
    if entry == "threaded-driver":
        assert report["cases"][0]["candidate"]["route_evidence"]["algorithm"] == "adaptive-quadrature"
        return
    # Preserve every value and change only the spelling of the GL default.
    # Even declaring the nquad producer cannot turn this into a replacement.
    (tmp_path / "nquad.yaml").write_text(
        (configs / "gl.yaml").read_text().replace("sweep:\n", "sweep:\n  gl_error: false\n"))
    code, report = _compare(old, root, root, tmp_path / "same.json", *options)
    assert code == 1, report
    assert all(not row["ok"] for row in report["cases"][0]["rows"])

    # Both genuine methods take the same direct branch when neither time is integrated.
    for name in ("gl", "nquad"):
        config = (configs / f"{name}.yaml").read_text().replace("integrate_over:\n  - x", "integrate_over: []")
        (tmp_path / f"{name}.yaml").write_text(config)
    references.write_text(references.read_text().replace("0.43875", "0.45").replace("0.72", "1.2"))
    code, report = _compare(old, root, root, tmp_path / "zero-dim.json", *options)
    assert code == 1
    rows = report["cases"][0]["rows"]
    assert len(rows) == 2
    assert all(row["baseline"]["value"] == pytest.approx(expected) and row.get("replacement_failure")
               for row, expected in zip(rows, (0.45, 1.2)))
    assert sum(report["cases"][0]["baseline"]["route_evidence"]["control_hits"].values()) == 0


def test_deprecation_checks_the_normal_dispatch_and_retained_route(tmp_path, monkeypatch):
    """Changing a function's location or wrapping it can select a different path."""
    before = _install(tmp_path / "before", {}, "0.6")
    after = _install(tmp_path / "after", {}, "0.7")
    _review_pair(monkeypatch, "sft_wick.numeric")
    common = "import math\n" + _SQRT + _POWER + """def native_or_generic(f):
    if f.__code__.co_filename == __file__:
        return 1.0
    return f()
"""
    for pkg, alias in ((before, "old"), (after, "new")):
        (pkg / "sft_wick/numeric.py").write_text(common + f"public = {alias}\n")
    refs = tmp_path / "refs.yaml"
    refs.write_text("references:\n- {case: demo, where: {x: 0}, value: 1.0, "
                    "source: exact, replacement_atol: 0, calibration: exact}\n")

    def compare(label, old_call, new_call):
        for side, call in (("old", old_call), ("new", new_call)):
            (tmp_path / f"{side}.py").write_text(
                "from sft_wick import numeric\n"
                f"def run(): return [dict(coordinates={{'x': 0}}, value={call}, error=None)]\n")
            (tmp_path / f"{side}.yaml").write_text(
                f"cases:\n- {{id: demo, driver: {side}.py, method: exact, route: 'sft_wick.numeric:{side}'}}")
        return _compare(tmp_path / "old.yaml", before, after, tmp_path / f"{label}.json",
                        "--candidate-corpus", tmp_path / "new.yaml", "--references", refs,
                        "--gate", "deprecation")

    code, report = compare("native", "numeric.native_or_generic(numeric.old)",
                           "numeric.native_or_generic(numeric.new)")
    assert code == 1
    assert sum(report["cases"][0]["baseline"]["route_evidence"]["control_hits"].values()) == 0

    code, report = compare("relocation", "numeric.public()", "numeric.public()")
    assert code == 1
    cross = report["cases"][0]["retained_route_evidence"]["control_hits"]
    assert cross == {"sft_wick.numeric:old": 0, "sft_wick.numeric:new": 1}

    code, report = compare("actual", "numeric.old()", "numeric.new()")
    assert code == 0, report
    case = report["cases"][0]
    assert case["retained_route_evidence"]["control_hits"]["sft_wick.numeric:old"] == 1
    assert case["rows"][0]["retained_control_value"] == 1.0
    assert case["rows"][0]["route_perturbed_values"]["retained_on_candidate"] != 1.0

def test_deprecation_refuses_two_forwarders_to_a_shared_kernel(tmp_path, monkeypatch):
    package = _install(tmp_path / "pkg", {}, "0.7")
    _review_pair(monkeypatch, "sft_wick.numerics")
    numerics = package / "sft_wick/numerics.py"
    numerics.write_text("import math\ndef area(x): return math.sqrt(x*x)\n"
                        "def old(): return area(1)\ndef new(): return area(1)\n")
    for side in ("old", "new"):
        (tmp_path / f"{side}.py").write_text(
            f"from sft_wick.numerics import {side}\n"
            f"def run(): return [dict(coordinates={{'x': 0}}, value={side}(), error=None)]\n")
        (tmp_path / f"{side}.yaml").write_text(
            f"cases:\n- {{id: demo, driver: {side}.py, method: exact, route: 'sft_wick.numerics:{side}'}}")
    refs = tmp_path / "refs.yaml"
    refs.write_text("references:\n- {case: demo, where: {x: 0}, value: 1, source: exact, "
                    "replacement_atol: 0, calibration: exact}")
    code, report = _compare(tmp_path / "old.yaml", package, package, tmp_path / "wrappers.json",
                            "--candidate-corpus", tmp_path / "new.yaml", "--references", refs,
                            "--gate", "deprecation")
    assert code == 1
    assert "reviewed implementation" in report["cases"][0]["rows"][0]["replacement_failure"]

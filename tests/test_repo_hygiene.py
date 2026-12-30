"""The published tree holds code and its documentation only.

Agent working files (instructions, task state, handoffs, review notes),
development records and local absolute paths are kept out of version
control.  ``.gitignore`` and the sdist excludes stop most of them; these
tests catch what slips past, such as a file added with ``git add -f`` or a
path pasted into a docstring.  Development task IDs are kept out of file
names and commit messages as well.  The tests read ``git ls-files`` and
``git log`` and skip outside a git checkout (an unpacked source
distribution).

``flagged_commit_messages`` and ``flagged_commit_content`` take any
``git log`` revision arguments, so the commits of a push can be checked
before they leave the machine, for example
``flagged_commit_content(ROOT, sha, "--not", "--remotes=origin")``.
"""
from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from graphlib import TopologicalSorter
from importlib import import_module
from importlib.util import resolve_name
from pathlib import Path

import pytest

from tests._import_contract import import_uses

ROOT = Path(__file__).resolve().parents[1]

#: Tracked paths that are never part of the published tree.
FORBIDDEN_PATHS = re.compile(
    r"""(?ix)
    (^|/)(claude|claude\.local|agents?|gemini|codex)\.md$
    | (^|/)\.(agents|agent-state|claude|codex|cursor)/
    | (^|/)\.cursorrules$ | (^|/)\.aider
    | (^|/)handoff | (^|/)session[^/]*\.md$ | (^|/)referee_brief\.md$
    | (^|/)research(?:$|/)
    """
)

#: Local absolute paths: a home directory or a machine temp directory.
LOCAL_PATH = re.compile(
    r"/Users/[A-Za-z0-9._-]+/|/home/[a-z_][a-z0-9_-]*/|/private/(tmp|var)/"
    r"|[A-Za-z]:\\Users\\"
)

#: Development task identifiers: T-003, T003, t003_name, a path segment
#: /T001_x, and any other three-digit task number with the subtask IDs built
#: on it, such as T-104, T104-A01 and T104-B05-name.  A letter, digit or
#: ``+`` before the ID, or a base64 character after it, rules a match out, so
#: encoded notebook images do not match.  ``development_name`` adds the case
#: of an ID followed by ``/``.
TASK_ID = re.compile(r"(?<![A-Za-z0-9+])[Tt]-?\d{3}(?![A-Za-z0-9+/=])")

#: Identifiers of planning notes kept outside the repository, such as
#: RB-XYZ-07 or rb_xyz_07.
NOTE_ID = re.compile(r"(?i)(?<![A-Za-z0-9])rb[-_][a-z]{3}[-_]\d\d(?!\d)")

#: Names of development phases, which say nothing about the code.
PHASE_NAME = re.compile(r"(?i)\btranches?\b")

#: A run of base64 characters long enough to be encoded data, not a path.
BASE64_RUN = re.compile(r"[A-Za-z0-9+/]{40,}=*")

#: Files that name the patterns above in order to exclude them.
CONTENT_ALLOWLIST = {"tests/test_repo_hygiene.py"}

#: Full hashes of published commits whose message and content are accepted
#: as they are, so that a flagged commit already in public history does not
#: fail every later run.
PUBLISHED_COMMIT_ALLOWLIST: frozenset[str] = frozenset(
    {
        # Two lines of tools/benchmark_joint_statistic_reuse.py, removed
        # again by 5cac974; history is kept so 0.7.0 keeps its commits.
        "04c9ec858ecaaa5969ad4abf0c879f41cf78354c",
    }
)


def development_name(text: str) -> bool:
    """True if ``text`` holds a development task ID, note ID or phase name.

    The second form drops base64 runs and reads ``/`` as a space, so an ID
    followed by a slash (a branch ``t104/x``, a path ``notes/T104/x``) is
    caught while encoded images still are not.
    """
    forms = (text, BASE64_RUN.sub(" ", text).replace("/", " "))
    rules = (TASK_ID, NOTE_ID, PHASE_NAME)
    return any(rule.search(form) for form in forms for rule in rules)


def _git(*args: str, cwd: Path = ROOT, env: dict[str, str] | None = None) -> str:
    out = subprocess.run(
        ["git", *args], cwd=cwd, env=env, check=True, capture_output=True
    ).stdout
    return out.decode("utf-8", errors="replace")


def _require_checkout() -> None:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")


def _tracked_files() -> list[str]:
    _require_checkout()
    return [name for name in _git("ls-files", "-z").split("\0") if name]


def _text(name: str) -> str | None:
    path = ROOT / name
    if not path.is_file():
        return None
    data = path.read_bytes()
    if b"\0" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _diff_path(header: str) -> str:
    """The path of a ``diff --git a/<path> b/<path>`` header, whose two names
    agree under ``--no-renames``."""
    names = header[len("diff --git ") :]
    return names[2 : (len(names) - 1) // 2]


def flagged_commit_messages(
    cwd: Path, *revs: str, env: dict[str, str] | None = None
) -> list[str]:
    """Message lines that name development work, as ``<hash>: <line>``, in the
    commits ``git log <revs>`` lists."""
    log = _git("log", "--format=%H%x1f%B%x1e", *revs, cwd=cwd, env=env)
    hits = []
    for record in log.split("\x1e"):
        sha, _, message = record.strip("\n").partition("\x1f")
        if sha in PUBLISHED_COMMIT_ALLOWLIST:
            continue
        lines = message.splitlines()
        hits.extend(f"{sha[:12]}: {line}" for line in lines if development_name(line))
    return hits


def flagged_commit_content(
    cwd: Path, *revs: str, env: dict[str, str] | None = None
) -> list[str]:
    """What the commits ``git log <revs>`` lists add that must not be published.

    An added agent file, or a file whose name holds a task ID, is reported as
    ``<hash> <path>``; an added line that holds a task ID or a local path as
    ``<hash> <path>: <line>``.  A renamed file is read as a deletion and an
    addition, so its full content is checked.  Binary content is not read.
    """
    log = _git(
        "-c", "core.quotePath=false", "log", "--format=%x1e%H", "--patch",
        "--unified=0", "--no-renames", "--diff-filter=d", "--no-ext-diff",
        "--no-textconv", "--no-color", *revs, cwd=cwd, env=env,
    )  # fmt: skip
    hits = []
    for record in log.split("\x1e"):
        sha, _, patch = record.partition("\n")
        if not sha or sha in PUBLISHED_COMMIT_ALLOWLIST:
            continue
        path, in_hunk = "", False
        for line in patch.splitlines():
            if line.startswith("diff --git "):
                path, in_hunk = _diff_path(line), False
                if FORBIDDEN_PATHS.search(path) or development_name(path):
                    hits.append(f"{sha[:12]} {path}")
            elif line.startswith("@@"):
                in_hunk = True
            elif in_hunk and line.startswith("+") and path not in CONTENT_ALLOWLIST:
                text = line[1:]
                if development_name(text) or LOCAL_PATH.search(text):
                    hits.append(f"{sha[:12]} {path}: {text}")
    return hits


def _isolated_git_env() -> dict[str, str]:
    """Environment for a scratch repository: no inherited ``GIT_*`` variables
    (git exports ``GIT_DIR`` to a hook that runs these tests) and no user or
    system configuration."""
    env = {key: val for key, val in os.environ.items() if not key.startswith("GIT_")}
    ident = {"NAME": "test", "EMAIL": "test@example.invalid"}
    for role in ("AUTHOR", "COMMITTER"):
        env.update({f"GIT_{role}_{key}": value for key, value in ident.items()})
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    return env


def test_RH1_no_agent_files_or_development_records_tracked():
    bad = [name for name in _tracked_files() if FORBIDDEN_PATHS.search(name)]
    assert bad == [], f"agent or development files are tracked: {bad}"


def test_RH2_no_local_absolute_paths_in_tracked_text():
    hits = []
    for name in _tracked_files():
        if name in CONTENT_ALLOWLIST:
            continue
        text = _text(name)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if LOCAL_PATH.search(line):
                hits.append(f"{name}:{lineno}")
    assert hits == [], f"local absolute paths in tracked files: {hits}"


def test_RH3_no_development_task_ids_in_tracked_text():
    hits = []
    for name in _tracked_files():
        if name in CONTENT_ALLOWLIST:
            continue
        text = _text(name)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if development_name(line):
                hits.append(f"{name}:{lineno}")
    assert hits == [], f"task IDs, note IDs or phase names in tracked files: {hits}"


@pytest.mark.parametrize(
    "name, forbidden",
    [
        ("CLAUDE.md", True),
        ("docs/AGENTS.md", True),
        (".agents/skills/x/SKILL.md", True),
        (".agent-state/tasks/T-1/task.json", True),
        (Path("docs", "research", "note.rst").as_posix(), True),
        ("HANDOFF.md", True),
        ("README.md", False),
        ("src/sft_wick/evaluate.py", False),
        ("docs/user_guide/resources.rst", False),
        ("tests/test_repo_hygiene.py", False),
    ],
)
def test_RH4_path_rule_is_not_vacuous(name, forbidden):
    assert bool(FORBIDDEN_PATHS.search(name)) is forbidden


@pytest.mark.parametrize(
    "line, local",
    [
        ("see /Users/someone/notes.md", True),
        ("--json /private/tmp/out.json", True),
        ("cache at /home/user/.cache/x", True),
        ("https://github.com/StatFieldTheory/sft-wick", False),
        ("python tools/benchmark_gl_memory.py --json gl-memory.json", False),
    ],
)
def test_RH5_local_path_rule_is_not_vacuous(line, local):
    assert bool(LOCAL_PATH.search(line)) is local


@pytest.mark.parametrize(
    "line, flagged",
    [
        ("see T-003 for the plan", True),
        ("docs/notes/T001_revalidation.md", True),
        ('"t003_joint_statistic_reference", path', True),
        ("requires the final seventh-tranche reference", True),
        ("iVBORw0KGgoAAAANSUhEUgAt012Bc", False),
        ("+t012/", False),
        ("dt003 = 0.5", False),
        ("T0123", False),
        ("a few tenths of a percent", False),
        ("release 0.7.0 and 0.6.1", False),
        ("see T-104 for the plan", True),
        ("feat: schema-first parser (T104-A01)", True),
        ("notes for T104-B05-name", True),
        ("notes/t104_concept.md", True),
        ("see notes/T104/README.md", True),
        ("t104/a01-parser", True),
        ("closes RB-XYZ-07", True),
        ("closes rb_xyz_07", True),
        ("a T1040 grid", False),
        ("yfydHndKJCNDfKvXqBD5CAG4xp49e+T555+XRYsW", False),
        ("88+M+/t999/73D5I88+M+/t999/73D5I88+M+/t999/73D5I", False),
        ("/t104==", False),
        ("/t104+Q", False),
        ("ORB-XYZ-07", False),
    ],
)
def test_RH6_task_id_and_phase_rules_are_not_vacuous(line, flagged):
    assert development_name(line) is flagged


def test_RH7_no_development_task_ids_in_commit_messages():
    # A shallow clone (CI) holds only the fetched commits.
    _require_checkout()
    hits = flagged_commit_messages(ROOT, "HEAD")
    assert hits == [], f"task IDs, note IDs or phase names in commit messages: {hits}"


def test_RH8_commit_rules_are_not_vacuous(tmp_path, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    decoy = tmp_path / "decoy.git"
    monkeypatch.setenv("GIT_DIR", str(decoy))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path))
    repo = tmp_path / "repo"
    repo.mkdir()
    env = _isolated_git_env()

    def git(*args: str) -> str:
        return _git(*args, cwd=repo, env=env)

    def commit(message: str, files: dict[str, str | None]) -> None:
        for name, text in files.items():
            if text is None:
                git("rm", "-q", name)
                continue
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text(text)
            git("add", name)
        git("commit", "-q", "--allow-empty", "-m", message)

    # The flagged commits are reachable only through the second parent of a
    # merge, and what they add is deleted again before the clean tip.
    git("init", "-q")
    commit("feat: start", {"README.md": "clean\n", "guide.txt": "clean\n"})
    trunk = git("symbolic-ref", "--short", "HEAD").strip()
    git("checkout", "-q", "-b", "side")
    added = {
        "notes.md": "see T104-A01\nfrom /Users/someone/x\n",
        ".agent-state/task.json": "{}\n",
        "scripts/t104/probe.py": "x = 1\n",
    }
    commit("feat: notes\n\nPart of T104-A01.", added)
    commit("fix: drop the notes", {"notes.md": None, ".agent-state/task.json": None})
    (repo / "docs").mkdir()
    git("mv", "guide.txt", "docs/AGENTS.md")
    commit("refactor: move the guide", {})
    git("checkout", "-q", trunk)
    git("merge", "-q", "--no-ff", "--no-edit", "-m", "merge: side", "side")
    commit("docs: tip", {"README.md": "still clean\n"})

    def without_hash(hits: list[str]) -> list[str]:
        return sorted(hit.split(" ", 1)[1] for hit in hits)

    messages = flagged_commit_messages(repo, "HEAD", env=env)
    content = flagged_commit_content(repo, "HEAD", env=env)
    assert without_hash(messages) == ["Part of T104-A01."]
    assert without_hash(content) == [
        ".agent-state/task.json",
        "docs/AGENTS.md",
        "notes.md: from /Users/someone/x",
        "notes.md: see T104-A01",
        "scripts/t104/probe.py",
    ]
    assert not decoy.exists()


#: Monotonic line-count ceiling for ``src/sft_wick/evaluate.py``.  Lower this
#: bound whenever another cohesive block is extracted; never raise it.
EVALUATE_MAX_LINES = 6129

#: Private modules extracted out of ``src/sft_wick/evaluate.py`` that must stay
#: acyclic (never import ``sft_wick.evaluate``).
EXTRACTED_EVALUATE_HELPERS: tuple[str, ...] = (
    "src/sft_wick/_c_tables.py",
    "src/sft_wick/_causal_times.py",
    "src/sft_wick/_eval_guards.py",
    "src/sft_wick/_cache_accessors.py",
)


def _evaluate_dependency(module: str, source: str) -> list[str]:
    """Return a local import chain from the proposed helper to evaluate."""
    src = ROOT / "src"
    package = "sft_wick"
    init = (src / package / "__init__.py").read_text(encoding="utf-8")
    # A root re-export depends on its defining module (including TYPE_CHECKING
    # declarations of lazy extension exports). This distinguishes
    # PropagatorCache (evaluate) and SpectralPropagatorCache (spectral ->
    # evaluate) from Field (fields) and from submodule imports.
    exports = {
        name.asname or name.name: resolve_name("." * node.level + node.module, package)
        for stmt in ast.parse(init).body
        for node in (stmt.body if isinstance(stmt, ast.If) else [stmt])
        if isinstance(node, ast.ImportFrom) and node.module
        for name in node.names
    }
    pending = [(source, module.rpartition(".")[0], [module])]
    visited = {module}
    while pending:
        text, anchor, chain = pending.pop()
        for _, target in import_uses(ast.parse(text), anchor, chain[-1]):
            if not target.startswith(package + "."):
                continue
            if target == "sft_wick.*":
                return [*chain, "sft_wick.*", "sft_wick.evaluate"]
            head, _, tail = target[len(package) + 1:].partition(".")
            if head in exports:
                target = exports[head] + ("." + tail if tail else "")
            # For "from mod import attr", attr can itself be a submodule.
            # Importing a nested module also executes its parent package initializers.
            while target.startswith(package + "."):
                path = src.joinpath(*target.split("."))
                is_package = path.is_dir()
                file = path / "__init__.py" if is_package else path.with_suffix(".py")
                if file.is_file():
                    if target == "sft_wick.evaluate":
                        return [*chain, target]
                    if target not in visited:
                        visited.add(target)
                        parent = target if is_package else target.rpartition(".")[0]
                        pending.append((
                            file.read_text(encoding="utf-8"), parent, [*chain, target],
                        ))
                target = target.rpartition(".")[0]
    return []


def test_RH9_no_development_task_ids_in_tracked_paths():
    bad = [name for name in _tracked_files() if development_name(name)]
    assert bad == [], f"tracked paths that name development work: {bad}"


def _check_evaluate_history(repo: Path, ceiling: int, base: str | None) -> None:
    """Compare the candidate with its integration base and recorded ceilings."""
    # A branch creation push has no previous tip. A manual run has no base.
    if base == "0" * 40:
        base = None
    if base:
        # Before the first extraction there was no explicit ceiling. Since
        # then the physical line count and ceiling have been kept equal.
        source = _git("show", f"{base}:src/sft_wick/evaluate.py", cwd=repo)
        limit = len(source.splitlines())
        assert ceiling <= limit, f"evaluate.py ceiling was raised from {limit} to {ceiling}"
    elif shutil.which("git") is None or not (repo / ".git").exists():
        return

    # A merge can reuse a second parent's version and hide a lower ceiling on
    # the first parent under Git's default path-history simplification.
    history = _git("log", "--no-color", "--no-ext-diff", "--no-textconv",
                   "--full-history", "-m", "-p", "-U0", "-G",
                   "^EVALUATE_MAX_LINES = ", "--format=", "--", "tests/test_repo_hygiene.py",
                   cwd=repo)
    recorded = re.findall(r"^[-+]EVALUATE_MAX_LINES = (\d+)$", history, re.MULTILINE)
    if recorded:
        limit = min(map(int, recorded))
        assert ceiling <= limit, f"evaluate.py ceiling was raised from {limit} to {ceiling}"


def test_RH10_evaluate_line_count_does_not_grow():
    path = ROOT / "src" / "sft_wick" / "evaluate.py"
    line_count = len(path.read_text(encoding="utf-8").splitlines())
    assert line_count == EVALUATE_MAX_LINES, (
        f"evaluate.py has {line_count} lines; keep it within {EVALUATE_MAX_LINES} "
        "and lower EVALUATE_MAX_LINES after a reduction"
    )
    _check_evaluate_history(ROOT, EVALUATE_MAX_LINES, os.environ.get("SFT_WICK_EVALUATE_BASE"))


def test_RH10_ceiling_survives_merge_and_shallow_history(tmp_path, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    for name in tuple(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name)
    env = _isolated_git_env()
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        return _git(*args, cwd=repo, env=env).strip()

    def snapshot(lines: int) -> str:
        (repo / "src/sft_wick/evaluate.py").write_text("pass\n" * lines)
        (repo / "tests/test_repo_hygiene.py").write_text(f"EVALUATE_MAX_LINES = {lines}\n")
        git("add", ".")
        git("commit", "-qm", f"Set ceiling to {lines}")
        return git("rev-parse", "HEAD")

    git("init", "-q")
    (repo / "src/sft_wick").mkdir(parents=True)
    (repo / "tests").mkdir()
    common = snapshot(4)
    git("branch", "topic")
    trunk = git("symbolic-ref", "--short", "HEAD")
    lower = snapshot(2)
    git("checkout", "-q", "topic")
    snapshot(3)
    git("checkout", "-q", trunk)
    git("merge", "--no-ff", "-X", "theirs", "-m", "Merge topic", "topic")
    git("config", "color.ui", "always")

    with pytest.raises(AssertionError, match="raised from 2 to 3"):
        _check_evaluate_history(repo, 3, None)
    with pytest.raises(AssertionError, match="raised from 2 to 3"):
        _check_evaluate_history(repo, 3, lower)
    _check_evaluate_history(repo, 2, common)

    shallow = tmp_path / "shallow"
    git("clone", "-q", "--depth=1", repo.as_uri(), str(shallow))
    # A local shallow clone can check its visible tip. CI must also read the
    # supplied target commit; a missing object must never turn into a pass.
    _check_evaluate_history(shallow, 3, None)
    with pytest.raises(subprocess.CalledProcessError):
        _check_evaluate_history(shallow, 3, lower)
    _git("fetch", "-q", "--depth=1", "origin", lower, cwd=shallow, env=env)
    with pytest.raises(AssertionError, match="raised from 2 to 3"):
        _check_evaluate_history(shallow, 3, lower)
    _check_evaluate_history(shallow, 2, lower)


def test_RH11_extracted_evaluate_helpers_do_not_import_evaluate(tmp_path):
    for relpath in EXTRACTED_EVALUATE_HELPERS:
        path = ROOT / relpath
        module = ".".join(path.relative_to(ROOT / "src").with_suffix("").parts)
        chain = _evaluate_dependency(module, path.read_text(encoding="utf-8"))
        assert not chain, " -> ".join(chain)

    module = "sft_wick._c_tables"
    for source in (
        "from .evaluate import PropagatorCache", "from . import evaluate",
        "import sft_wick.evaluate", "from sft_wick import PropagatorCache",
        "from sft_wick import SpectralPropagatorCache",
        "import sft_wick as sw\ndef cache(): return sw.PropagatorCache",
        "import sft_wick.progress\ndef cache(): return sft_wick.PropagatorCache",
        "def lazy():\n    from .spectral import SpectralPropagatorCache",
        "def lazy():\n    from .workflow.cache import hash_spec",
        "from importlib import import_module\nimport_module('sft_wick').PropagatorCache",
        "from importlib import import_module as load\nload('.evaluate', __package__)",
        "import importlib as il\nil.import_module(name='sft_wick.evaluate')",
        "import importlib.util\ndef cache(): return importlib.import_module('sft_wick.evaluate')",
        "__import__('sft_wick.evaluate')",
        "__import__('sft_wick', fromlist=['PropagatorCache'])",
    ):
        assert _evaluate_dependency(module, source), source
    assert not _evaluate_dependency(module, "from sft_wick import Field\nfrom . import progress")

    # Exercise real package initialization without pytest's populated sys.modules.
    subprocess.run(
        [sys.executable, "-B", "-c",
         "from pathlib import Path; import sys, sft_wick; "
         "assert Path(sft_wick.__file__).resolve() == Path(sys.argv[1]).resolve()",
         str(ROOT / "src/sft_wick/__init__.py")],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, check=True,
    )


#: Package-relative names. The root facade may export either layer; all other
#: new modules count towards the core budget until explicitly classified.
EXT_MODULES = frozenset("""
    ext.certified _ball_result _ball_ou _ball_gl _ball_poisson
    inference sensitivity moment_polynomial emulator _derivative_coordinates _tensor_polynomial
    _covariance_polynomial _indexed_coupling _marked_evaluation _path_moments _path_wick _accurate_sum _pointwise_ou
    quadratic _mixed_exact _mixed_contraction _mixed_rounding campbell
    white_cumulant hawkes _hawkes_third network disorder selfconsistency spectral
    jax jax._fixed jax._lower jax._ou jax._program jax._tabulated_response
    jax._wickir_gl jax._wickir_gl_positions
    uq uq.estimators uq.fisher uq.truncation
    diagrams drawing drawing_tikz render_style render_layout render_labels latex
    resum _opt ext.resum ext._scalar_quartic ext.graded_gl ext._zero_coefficient workflow.version_compare
    workflow.record workflow._record_sources workflow._resource_worker workflow.reference_check
    workflow._describe workflow.serve mcp mcp.__main__ mcp._linux_sandbox mcp._modules mcp._tools
    ext ext._scalar_kernel_grid ext.self_energy ext.amputation _quenched ext.kernel_targets ext.kernel_count ext.qmc ext.diagram_iteration ext._free_pairings ext.multiplicity ext._sampling ext.panel_recursion ext.treewidth ext.diagram_ode ext.carma ext._carma_fit ext.wickir_gl ext._weighted_legs
""".split())
LAZY_ADAPTERS = {
    ("workflow.expansion", "Expansion.covariance", "uq.estimators"),
    ("workflow.expansion", "Expansion.evaluate", "ext._weighted_legs"),
    ("workflow.expansion", "Expansion._prepare_weighted_sweep", "ext._weighted_legs"),
    ("workflow.estimate", "_breakpoint_leaves", "ext._weighted_legs"),
    ("workflow.expansion", "Expansion.self_energy", "ext.self_energy"),
    ("workflow.expansion", "Expansion.amputated_terms", "ext.amputation"),
    ("_connected", "kernel_incidence_for", "ext.kernel_targets"),
    ("_certificate", "count_valid_pairings", "ext.kernel_count"),
    ("_value_reference", "reference_value", "ext.kernel_count"),
    ("perturbation", "_multiplicity_expansion", "ext.multiplicity"),
    ("workflow.system", "System.iter_diagrams", "ext.diagram_iteration"),
    ("workflow.system", "System.iter_batches", "ext.diagram_iteration"),
    ("_eval_guards", "_qmc_std_error", "ext._sampling"),
    ("_adaptive_gl", "AutoGaussLegendre.integrate_moment_gauss_legendre", "ext._zero_coefficient"),
    ("workflow.system", "System.sensitivity", "sensitivity"),
    ("workflow.system", "System.describe", "workflow._describe"),
    ("workflow.system", "System.to_latex", "workflow._describe"),
    ("_plotting_api", "ResultDrawing.draw_diagrams", "diagrams"),
    ("_plotting_api", "ResultDrawing.draw_diagrams", "drawing"),
    ("_plotting_api", "DiagramDrawing.to_feynman_diagram", "diagrams"),
    ("_plotting_api", "ExpansionDrawing.plot", "drawing"),
    ("evaluate", "integrate_two_point_qmc", "ext.qmc"),
    ("evaluate", "DiagramIntegrand.integrate_moment_qmc", "ext.qmc"),
    ("evaluate", "DiagramIntegrand.integrate_moment_qmc_vectorized", "ext.qmc"),
    ("evaluate", "_LazyTimeSplineCache._grids_by_quadrature", "ext.panel_recursion"),
    ("evaluate", "PropagatorCache._resolve_build_method", "ext.panel_recursion"),
    ("evaluate", "PropagatorCache._full_table", "ext.panel_recursion"),
    ("workflow.propagators", "Propagators.build", "ext.panel_recursion"),
    ("workflow.config", "_emit_output", "resum"),
    ("workflow.config", "_parse_workflow_data", "workflow.record"),
    ("workflow.config", "check_before_run", "workflow.record"),
    ("workflow.config", "_run_workflow", "workflow.record"),
    ("workflow.cli", "_cmd_verify", "workflow.record"),
    ("workflow.cli", "_cmd_reference_check", "workflow.reference_check"),
    ("workflow.cli", "_cmd_serve", "workflow.serve"),
    ("workflow.cli", "_load", "workflow.record"),
    ("workflow.cli", "_cmd_compare_versions", "workflow.version_compare"),
}
# Only these hosts may load user-supplied files by path.
FILE_IMPORTS = {
    ("workflow.config", "_load_callable_from_module", "file loader importlib.util.spec_from_file_location"),
    ("workflow.config", "_load_callable_from_module", "dynamic module lookup"),
    ("workflow._version_worker", "_run", "file loader runpy.run_path"),
}
# Deliberate budget changes require a per-module delta and a reason in review.
# The two-point targets add core dispatch, input checks, certificate and IR
# support, and a lazy workflow adapter. Graph cuts and amputation live in ext.
# TabulatedR is a native workflow spec with guarded cache admission. It
# adds 184 lines to specs, 25 to propagator identity and 2 to workflow exports.
# TabulatedC adds 229 for the interpolation/spec, 22 for identity, 17 for
# propagators, 9 for expansion validation, and 3 for its workflow exports.
# Tabulated YAML adds 63 for loading, 21 for schema, 88 for preflight, 3 for
# shared build checks, 2 for CLI reporting, and 9 for input provenance.
# Estimator covariance adds a six-line lazy workflow adapter. The optional
# Result budget adds 40 lines for readout and serializable diagnostics.
# Explicit array-namespace callbacks add 25 spec lines.
# Threaded sweeps add per-key table coordination, scoped time-factor reuse,
# progress isolation, and executor plumbing in the workflow.
# Run records and description add 85 CLI, 73 config, 4 schema and 16 system
# lines. Warm dispatch adds 34 lookup, 21 cache and 5 propagator lines.
# The subprocess-only resource worker (117 lines) moves outside the core.
# Warm request-local, byte-bounded covariance time factors add 88 lookup lines.
# Time weights and read-outs of external legs add 299 lines of types and request
# checks, 108 in expansion (evaluate and sweep), 4 workflow exports and 10 in
# result (the kind of an automatic result and the read-outs). The weighted
# integrand lives in ext.
# Their YAML key sweep.functionals adds 247 lines of parsing and checks with a
# path per key in config, 48 in the dry-run estimate (read-out tuples and
# Gauss-Legendre leaves), 34 in schema, 4 in run checks, 3 in the CLI summary
# and 2 in resources.
# Additive driving cumulants add 168 lines in workflow._driving for time
# supports, validation and shared lowering, 17 in _initial_state for the
# conversion, 25 in system for construction and 5 workflow exports.
# YAML parsing adds 63 in config and 20 in schema for exclusive forms and
# overrides. The spatial default for custom white noise adds 6 in specs.
CORE_MAX_LINES = 49785


def _package_sources(root=None):
    if root is None:
        root = ROOT / "src" / "sft_wick"
    modules = {}
    for path in root.rglob("*.py"):
        module = ".".join(path.relative_to(root).with_suffix("").parts).removesuffix(".__init__")
        if module in modules:
            raise ValueError(f"{modules[module]} and {path} share module name {module}")
        modules[module] = path
    return modules


def _facade_exports(tree):
    # Includes TYPE_CHECKING declarations of the root's lazy exports. The
    # drawing import tests exercise their runtime identities in a fresh process.
    return {
        name.asname or name.name: resolve_name("." * node.level + (node.module or ""), "sft_wick")
        + "." + name.name
        for node in tree.body
        for node in (node.body if isinstance(node, ast.If) else [node])
        if isinstance(node, ast.ImportFrom) and node.level
        for name in node.names
    }


def _boundary_edges(module, package, tree, modules, exports, used_exports):
    for scope, target in import_uses(tree, package, "sft_wick." + module):
        if target.startswith("file loader ") or target == "dynamic module lookup":
            yield module, scope, target
            continue
        if not target.startswith("sft_wick."):
            continue
        member = target.split(".")[1]
        if member not in modules:
            if member in ("__file__", "__version__"):
                continue
            if member not in exports:
                yield module, scope, "unresolved facade name " + member
                continue
            used_exports.add(member)
            target = exports[member]
        relative = target.removeprefix("sft_wick.")
        for ext in sorted(EXT_MODULES, key=len, reverse=True):
            if relative == ext or relative.startswith(ext + "."):
                yield module, scope, ext
                break
        if relative.endswith(".*"):
            yield module, scope, "unresolved wildcard " + relative


def test_RH12_core_imports_extensions_only_in_named_adapters():
    paths = _package_sources()
    assert EXT_MODULES <= paths.keys(), EXT_MODULES - paths.keys()
    exports = _facade_exports(ast.parse(paths["__init__"].read_text(encoding="utf-8")))
    edges, used_exports = set(), set()
    for name in paths.keys() - EXT_MODULES - {"__init__"}:
        path = paths[name]
        package = "sft_wick." + name if path.name == "__init__.py" else ("sft_wick." + name).rpartition(".")[0]
        edges.update(_boundary_edges(name, package, ast.parse(path.read_text(encoding="utf-8")),
                                     paths, exports, used_exports))
    facade = import_module("sft_wick")
    for member in used_exports:
        source, _, attr = exports[member].rpartition(".")
        assert getattr(facade, member) is getattr(import_module(source), attr), member
    expected = LAZY_ADAPTERS | FILE_IMPORTS
    assert edges == expected, f"unexpected: {edges - expected}; obsolete: {expected - edges}"


def test_RH12_detects_indirect_dynamic_and_eager_edges():
    modules = {"spectral", "drawing", "workflow"}
    exports = {"DiagramRenderer": "sft_wick.drawing.DiagramRenderer"}
    for source, scope, target in (
        ("from .spectral import SpectralPropagatorCache", "", "spectral"),
        ("class C:\n from . import spectral", "", "spectral"),
        ("from importlib import import_module as load\n"
         "def run(x=load('.spectral', __package__)): pass", "", "spectral"),
        ("import importlib as il\nclass C:\n @il.import_module('sft_wick.spectral').decorate\n"
         " def run(self): pass", "", "spectral"),
        ("def run():\n from sft_wick import DiagramRenderer", "run", "drawing"),
        ("from sft_wick import DiagramRenderer as Renderer", "", "drawing"),
        ("from importlib import resources\nresources.files('sft_wick.drawing')", "", "drawing"),
        ("from importlib.resources import files\nfiles(anchor=name)", "", "unresolved facade name *"),
        ("import sft_wick as sw\ndef run(): return sw.DiagramRenderer", "run", "drawing"),
        ("def run():\n return __import__('sft_wick', fromlist=['spectral'])", "run", "spectral"),
        ("import importlib as il\nil.import_module(name)", "", "unresolved facade name *"),
        ("from sft_wick.workflow import *", "", "unresolved wildcard workflow.*"),
        ("def run(): return __import__('sft_wick.workflow').DiagramRenderer", "run", "drawing"),
        ("def a():\n import importlib as il\n il.import_module('.spectral', __package__)\n"
         "def b():\n import math as il", "a", "spectral"),
        ("def a():\n import sft_wick as sw\n return sw.DiagramRenderer\n"
         "def b():\n import math as sw", "a", "drawing"),
        ("import sys\ndef run(): return sys.modules['sft_wick'].DiagramRenderer", "run", "drawing"),
        ("import sys\ndef run(): return sys.modules.pop('sft_wick.spectral', None)", "run", "spectral"),
        ("import sys\ndef run(): return sys.modules.setdefault('sft_wick.spectral', None)", "run", "spectral"),
        ("import sys\ndef run(): return getattr(sys.modules, 'get')('sft_wick.spectral')", "run", "unresolved facade name *"),
        ("import sft_wick as sw\nrenderer = getattr(sw, key)", "", "unresolved facade name *"),
        ("import importlib as il\nclass C:\n import math as il\n"
         " def run(self): return il.import_module('sft_wick.spectral')", "C.run", "spectral"),
        ("import importlib as il\nloader = getattr(il, 'import_module')", "", "unresolved facade name *"),
    ):
        assert ("workflow", scope, target) in set(
            _boundary_edges("workflow", "sft_wick", ast.parse(source), modules, exports, set())
        ), source


def test_RH12_module_and_package_name_collision_is_visible(tmp_path):
    (tmp_path / "duplicate.py").touch()
    (tmp_path / "duplicate").mkdir()
    (tmp_path / "duplicate/__init__.py").touch()
    with pytest.raises(ValueError, match="share module name duplicate"):
        _package_sources(tmp_path)


def test_RH13_core_stays_within_its_reviewed_line_budget():
    paths = _package_sources()
    lines = sum(len(paths[name].read_text(encoding="utf-8").splitlines())
                for name in paths.keys() - EXT_MODULES - {"__init__"})
    assert lines <= CORE_MAX_LINES, f"core has {lines} physical lines; reviewed budget is {CORE_MAX_LINES}"


def test_RH14_cold_import_loads_no_extensions(tmp_path):
    """Cold ``import sft_wick`` loads zero extension modules while keeping all
    public extension exports lazily importable, star-importable, and reloadable."""
    program = f"""
import importlib, sys
import sft_wick as sw

ext_modules = {sorted(EXT_MODULES)!r}
loaded = sorted(m for m in ext_modules if f"sft_wick.{{m}}" in sys.modules)
assert loaded == [], f"cold import loaded extensions: {{loaded}}"
assert not any(n == "matplotlib" or n.startswith("matplotlib.") for n in sys.modules)
assert "jax" not in sys.modules and "jaxlib" not in sys.modules
assert set(sw.__all__) <= set(dir(sw))
# Historically visible immediately after importing the root package.
modules = ("diagrams", "drawing_tikz", "latex", "quadratic", "render_labels",
           "render_layout", "render_style", "selfconsistency", "spectral", "white_cumulant")
assert set(modules) <= set(dir(sw))

# Reloading before any extension is touched keeps extensions unloaded.
importlib.reload(sw)
loaded_after_reload = sorted(m for m in ext_modules if f"sft_wick.{{m}}" in sys.modules)
assert loaded_after_reload == [], f"reload loaded extensions: {{loaded_after_reload}}"

for name in modules:
    value = getattr(sw, name)
    assert value is importlib.import_module("sft_wick." + name), name

# Every deferred export resolves to the exact attribute on its defining module.
for name, (mod_name, attr) in sw._LAZY_EXPORTS.items():
    if mod_name == ".drawing":
        continue
    val = getattr(sw, name)
    mod = importlib.import_module("sft_wick" + mod_name)
    want = mod if attr is None else getattr(mod, attr)
    assert val is want, name

# Reloading a loaded extension + root facade re-observes the new class identity.
old_cls = sw.SpectralPropagatorCache
importlib.reload(sys.modules["sft_wick.spectral"])
new_cls = sys.modules["sft_wick.spectral"].SpectralPropagatorCache
assert new_cls is not old_cls
importlib.reload(sw)
assert sw.SpectralPropagatorCache is new_cls

# Star import exposes exactly __all__.
scope = {{}}
exec("from sft_wick import *", scope)
assert set(scope) - {{"__builtins__"}} == set(sw.__all__)
assert "jax" not in sys.modules and "jaxlib" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-B", "-c", program],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        check=True,
    )


def _kernel_imports(module, source):
    """Every package dependency of a kernel module must live in the kernel."""
    name = "sft_wick." + module
    package = name if module == "_core" else name.rpartition(".")[0]
    for scope, target in import_uses(ast.parse(source), package, name):
        if target == "sft_wick._core" or target.startswith("sft_wick._core."):
            continue
        if (target == "sft_wick" or target.startswith("sft_wick.")
                or target == "dynamic module lookup" or target.startswith("file loader ")):
            yield scope, target


def test_RH15_trusted_kernel_has_no_outward_imports_and_stays_within_budget():
    paths = _package_sources()
    files = {mod: path for mod, path in paths.items() if mod == "_core" or mod.startswith("_core.")}
    required = {"perturbation", "ir", "integrand", "gauss_legendre", "ou", "closed_forms"}
    assert {"_core." + name for name in required} <= files.keys()
    violations = []
    graph = TopologicalSorter()
    lines = 0
    for module, path in files.items():
        assert not path.is_symlink()
        source = path.read_text(encoding="utf-8")
        lines += len(source.splitlines())
        violations.extend((module, scope, target) for scope, target in _kernel_imports(module, source))
        tree = ast.parse(source)
        for stmt in ast.walk(tree):
            if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Name) and stmt.test.id == "TYPE_CHECKING":
                stmt.body.clear()
        fullname = "sft_wick." + module
        package = fullname if path.name == "__init__.py" else fullname.rpartition(".")[0]
        imports = (target.removeprefix("sft_wick.") for _, target in import_uses(tree, package, fullname))
        dependencies = {target.split(".")[1] for target in imports if target.startswith("_core.")}
        name = module.rpartition(".")[2]
        graph.add(name, *(dependencies - {name}))
    assert not violations, violations
    tuple(graph.static_order())  # Includes imports deferred until a computation runs.
    assert lines <= 12000, f"trusted kernel has {lines} physical Python lines"


def test_RH15_detects_upward_layer_violations():
    for source in (
        "from .. import evaluate",
        "from sft_wick import SpectralDensity",
        "from importlib import resources as res\nres.files('sft_wick.workflow')",
        "from importlib import import_module\nimport_module(name)",
    ):
        assert list(_kernel_imports("_core.wick", source)), source
    assert not list(_kernel_imports("_core.wick", "from .expressions import Expr"))


def test_RH15_isolated_kernel_expands_and_integrates_correlated_noise(tmp_path):
    """Only ship the kernel to this process. Both integrators must recover the Wick moments."""
    package = tmp_path / "sft_wick"
    package.mkdir()
    (package / "__init__.py").touch()
    shutil.copytree(ROOT / "src/sft_wick/_core", package / "_core",
                    ignore=shutil.ignore_patterns("__pycache__"))
    program = """
from math import exp, isclose
from sft_wick._core.action import Action
from sft_wick._core.closed_forms import ClosedFormC
from sft_wick._core.direct import ClosedFormPropagators
from sft_wick._core.fields import Field
from sft_wick._core.ir import from_ir, to_ir
from sft_wick._core.ou import integrate_exact
from sft_wick._core.perturbation import expand_orders

q = ((2., 0.35), (0.35, 1.5))
cache = ClosedFormPropagators(ClosedFormC((0., 0.), 0., 1., lambda r: 1., q))
phi = Field("phi", "physical", n_components=2)
time = 1.25
# Cov(integral B_i, integral B_j) = Q_ij T^3/3 for correlated Brownian motion.
variance_factor = time**3 / 3
for components, expected in (
    ("12", q[0][1] * variance_factor),
    ("1122", (q[0][0]*q[1][1] + 2*q[0][1]**2) * variance_factor**2),
):
    fields = [phi(component, label) for component, label in zip(components, "abcd")]
    terms = expand_orders(fields, Action([]), 0).diagram_terms(0)
    gl, exact = 0., 0.
    for term in terms:
        restored = from_ir(to_ir(term))
        assert restored == term
        diagram = restored.build_integrand({})
        gl += diagram.integrate_moment_gauss_legendre(
            time, cache, n_gauss=3, integrate_over="all")[0]
        exact += integrate_exact(diagram, time, cache, 0., 0, None, "all", None)[0]
    assert isclose(gl, expected, rel_tol=3e-14), (components, gl, expected)
    assert isclose(exact, expected, rel_tol=3e-14), (components, exact, expected)

# A one-component matrix and a scalar represent the same physical response.
phi, psi = Field("s", "physical"), Field("h", "response")
term, = expand_orders([phi("x"), psi("y")], Action([]), 0).diagram_terms(0)
diagram = term.build_integrand({})
covariance = ClosedFormC((0.3,), 0., 1., lambda r: 1.)
pins = {"x": 1., "y": 0.}
for scalar in (False, True):
    cache = ClosedFormPropagators(covariance, iso_R=scalar)
    gl = diagram.integrate_moment_gauss_legendre(1., cache, external_times=pins)[0]
    exact = integrate_exact(diagram, 1., cache, 0., 0, None, None, pins)[0]
    assert isclose(gl, exp(-0.3), rel_tol=3e-14)
    assert isclose(exact, exp(-0.3), rel_tol=3e-14)
"""
    subprocess.run([sys.executable, "-B", "-c", program], cwd=tmp_path,
                   env={**os.environ, "PYTHONPATH": str(tmp_path)}, check=True)

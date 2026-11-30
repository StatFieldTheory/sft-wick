"""Stage operator-approved source hooks and run each request without sockets."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

from sft_wick.workflow._record_sources import snapshot_sources, source_manifest
from sft_wick.workflow.config import _parse_workflow

from ._tools import execute

_SANDBOX = Path("/usr/bin/sandbox-exec")
_PROFILE = "(version 1) (allow default) (deny network*)"
_WORKER = """\
import sys
sys.path.insert(0, sys.argv[1])
if sys.platform == "linux":
    from sft_wick.mcp._linux_sandbox import deny_network
    deny_network()
from sft_wick.mcp._modules import _worker
_worker(sys.argv[2])
"""


def network_sandbox_prefix():
    if sys.platform == "darwin" and _SANDBOX.is_file():
        return [str(_SANDBOX), "-p", _PROFILE]
    if sys.platform == "linux":
        from ._linux_sandbox import load_library

        load_library()
        return []
    raise ValueError("Python module hooks require a supported network sandbox")


def call_isolated(operation, replay, names, root, options):
    prefix = network_sandbox_prefix()
    manifest = source_manifest(root, names)
    with TemporaryDirectory(prefix="wick-mcp-") as directory:
        work = Path(directory)
        sources = work / "sources"
        snapshot_sources(manifest, root, sources)
        payload = {
            "operation": operation, "configuration": replay, "manifest": manifest,
            "options": options,
        }
        (work / "request.json").write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
        package_root = Path(__file__).resolve().parents[2]
        environment = {
            "PATH": os.defpath, "TMPDIR": str(work), "MPLCONFIGDIR": str(work / "mpl"),
            "SFT_WICK_PROGRESS": "0", "SFT_WICK_QUIET_CACHE": "1",
        }
        with subprocess.Popen(
            [*prefix, sys.executable, "-IB", "-c", _WORKER, str(package_root), str(work)],
            cwd=sources, env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, close_fds=True, start_new_session=True,
        ) as child:
            try:
                exit_code = child.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                raise ValueError("module workflow timed out") from None
        result = work / "response.json"
        if exit_code or not result.is_file():
            raise ValueError("the isolated module workflow did not complete")
        response = json.loads(result.read_text(encoding="utf-8"))
        if "error" in response:
            raise ValueError(response["error"])
        return response["result"]


def _worker(directory):
    work = Path(directory)
    data = json.loads((work / "request.json").read_text(encoding="utf-8"))
    try:
        cfg = _parse_workflow(data["configuration"], Path.cwd(), _source_files=data["manifest"])
        if any(section.n_jobs != 1 for section in (cfg.expand, cfg.propagators, cfg.sweep)):
            raise ValueError("module workflows require n_jobs=1")
        response = {"result": execute(data["operation"], cfg, data["options"])}
    except (ValueError, TypeError, KeyError, ArithmeticError, OSError) as error:
        response = {"error": str(error).replace(str(work) + "/", "")[:512]}
    (work / "response.json").write_text(json.dumps(response, allow_nan=False), encoding="utf-8")

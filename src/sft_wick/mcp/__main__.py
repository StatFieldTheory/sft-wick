"""Local stdio entry point for the optional MCP service."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
import sys
from typing import Any

from sft_wick.workflow.config import _apply_override, _parse_workflow, refuse_unbounded
from sft_wick.workflow.record import prepare_replay_config
from sft_wick.workflow.serve import WarmWorkflow

from ._modules import call_isolated, network_sandbox_prefix
from ._tools import check_reference, execute, unverified


def create_server(*, modules_root=None, oracle_sdist=None, oracle_sha256=None):
    """Make a stdio server with an optional operator-selected trust root and oracle."""
    from mcp.server.fastmcp import FastMCP

    if modules_root is not None:
        network_sandbox_prefix()
        modules_root = Path(modules_root).resolve(strict=True)
        if not modules_root.is_dir():
            raise ValueError("the modules root must be a directory")
    if (oracle_sdist is None) != (oracle_sha256 is None):
        raise ValueError("supply both the oracle sdist and its SHA-256")
    server = FastMCP(
        "sft-wick",
        instructions=(
            "Workflow component indices start at 0. Check the equation and observable in "
            "describe_system against the request before reporting a result. A verification "
            "status applies only to the exact model and observable that were checked. "
            "Use unverified if either differs or is uncertain. In a model without coloured "
            "Gaussian noise, set the exponential temporal covariance amplitude lam to exactly "
            "0, with positive sigma_t and a spatial scale. Keep white noise and higher "
            "cumulants in their own fields."
        ),
    )
    workflow = WarmWorkflow()

    def run(operation, configuration, overrides, source_files, **options):
        # Workflow diagnostics must leave the stdio protocol stream untouched.
        with redirect_stdout(sys.stderr):
            return run_workflow(operation, configuration, overrides, source_files, options)

    def run_workflow(operation, configuration, overrides, source_files, options):
        refuse_unbounded(configuration)
        data = deepcopy(configuration)
        for path, value in (overrides or {}).items():
            _apply_override(data, path, value)
        names = []
        replay = prepare_replay_config(data, names)
        if names or source_files:
            if modules_root is None:
                raise ValueError("Python module hooks are disabled")
            if not names:
                raise ValueError("source_files require a Python module hook")
            replay["output"] = [{"type": "record", "path": "record.json", "source_files": source_files or []}]
            return call_isolated(operation, replay, [*names, *(source_files or ())], modules_root, options)
        if operation == "describe_system":
            return unverified(**workflow.describe_system(replay))
        if operation in ("evaluate", "sweep"):
            return unverified(record=workflow.sweep(replay))
        replay["output"] = [{"type": "record", "path": "record.json"}]
        return execute(operation, _parse_workflow(replay, Path.cwd()), options)

    @server.tool()
    def get_schema() -> dict[str, Any]:
        """Return the JSON Schema for a workflow configuration."""
        return workflow.get_schema()

    @server.tool()
    def validate_config(configuration: dict, overrides: dict | None = None,
                        source_files: list[str] | None = None) -> dict[str, Any]:
        """Check the whole workflow and return its resolved inputs."""
        return run("validate_config", configuration, overrides, source_files)

    @server.tool()
    def describe_system(configuration: dict, overrides: dict | None = None,
                        source_files: list[str] | None = None) -> dict[str, Any]:
        """Describe the signed SDE, initial time, observable and MSR conventions."""
        return run("describe_system", configuration, overrides, source_files)

    @server.tool()
    def estimate_cost(configuration: dict, overrides: dict | None = None,
                      source_files: list[str] | None = None) -> dict[str, Any]:
        """Preview workflow time and resources using its native estimator."""
        return run("estimate_cost", configuration, overrides, source_files)

    @server.tool()
    def expand(configuration: dict, overrides: dict | None = None,
               source_files: list[str] | None = None) -> dict[str, Any]:
        """Return diagrams as WickIR, LaTeX and counts by perturbative order."""
        return run("expand", configuration, overrides, source_files)

    @server.tool()
    def sweep(configuration: dict, overrides: dict | None = None,
              source_files: list[str] | None = None) -> dict[str, Any]:
        """Evaluate the requested grid and return a complete RunRecord."""
        return run("sweep", configuration, overrides, source_files)

    server.add_tool(sweep, name="evaluate",
                    description="Evaluate a workflow and return its RunRecord. Use a one-point grid for one result.")

    @server.tool()
    def reference_check(run_record: dict) -> dict[str, Any]:
        """Compare supported aggregate rows against the operator-pinned oracle."""
        return check_reference(run_record, oracle_sdist=oracle_sdist, oracle_sha256=oracle_sha256)

    @server.tool()
    def simulate(configuration: dict, t_final: float, steps: int = 256, paths: int = 4096, seed: int = 0,
                 overrides: dict | None = None, source_files: list[str] | None = None) -> dict[str, Any]:
        """Estimate a scalar linear single-site field second moment by Euler–Maruyama."""
        return run("simulate", configuration, overrides, source_files,
                   t_final=t_final, steps=steps, paths=paths, seed=seed)

    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-modules", type=Path, metavar="DIRECTORY",
                        help="enable sandboxed Python source hooks relative to this trusted root")
    parser.add_argument("--oracle-sdist", type=Path)
    parser.add_argument("--oracle-sha256")
    args = parser.parse_args()
    try:
        server = create_server(modules_root=args.allow_modules, oracle_sdist=args.oracle_sdist,
                               oracle_sha256=args.oracle_sha256)
    except ModuleNotFoundError as error:
        if error.name != "mcp":
            raise
        parser.error("install the optional extra: pip install 'sft-wick[mcp]'")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()

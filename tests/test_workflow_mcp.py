"""Exercise the optional stdio integration with an actual client."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


def _ou():
    return {
        "system": {
            "field": {"name": "phi", "n_components": 1},
            "linear": {"type": "diagonal", "gamma": [0.73]},
            "t_min": 0.4,
            "noise": {
                "kappa2": {
                    "type": "separable_translation",
                    "temporal": {"type": "exponential", "lam": 0.0, "sigma_t": 1.0},
                    "spatial": {"type": "exponential", "sigma_x": 1.0},
                },
                "sigma2": {"type": "constant", "amplitude": 1.2},
            },
        },
        "expand": {"observable": ["phi(x)", "phi(y)"], "orders": [0]},
        "propagators": {"t_max": 1.6, "n_grid_t": 8},
        "sweep": {
            "positions_grid": {"x": [0.0], "y": [0.0]},
            "t_final_grid": [1.6], "component_tuples": [[0, 0]], "method": "gauss_legendre",
        },
    }


def _run_client(tmp_path, calls):
    mcp = pytest.importorskip("mcp")
    import anyio
    from mcp.client.stdio import stdio_client

    package_root = str(Path(__file__).resolve().parents[1] / "src")
    sdk_root = str(Path(mcp.__file__).resolve().parents[1])
    params = mcp.StdioServerParameters(
        command=sys.executable, args=["-B", "-m", "sft_wick.mcp"],
        env={"PYTHONPATH": os.pathsep.join((package_root, sdk_root)), "SFT_WICK_PROGRESS": "0"},
        cwd=tmp_path,
    )

    async def run():
        with anyio.fail_after(60):
            async with stdio_client(params) as (reader, writer):
                async with mcp.ClientSession(reader, writer) as session:
                    await session.initialize()
                    tools = {tool.name for tool in (await session.list_tools()).tools}
                    return tools, [await session.call_tool(name, args) for name, args in calls]

    return anyio.run(run)


def test_stdio_exposes_workflow_and_keeps_numeric_status(tmp_path):
    from sft_wick.workflow.serve import WarmWorkflow

    cfg = _ou()
    request = {"configuration": cfg}
    tools, responses = _run_client(tmp_path, [
        ("get_schema", {}), ("validate_config", request), ("describe_system", request),
        ("estimate_cost", request),
        ("expand", request), ("sweep", request), ("evaluate", request),
        ("reference_check", {"run_record": WarmWorkflow().sweep(cfg)}),
        ("simulate", {**request, "t_final": 1.6, "seed": 61, "paths": 8192}),
    ])
    assert tools == {
        "get_schema", "validate_config", "describe_system", "estimate_cost", "expand",
        "sweep", "evaluate", "reference_check", "simulate",
    }
    for response in responses:
        assert not response.isError, response.content
    schema, validation, description, estimate, expansion, swept, evaluated, reference, simulation = [
        response.structuredContent for response in responses
    ]
    assert schema["title"] == "sft-wick workflow config"
    assert validation["valid"] is True
    assert description["system"]["t_min"] == 0.4
    assert description["observable"]["component_index_origin"] == 0
    assert description["observable"]["t_final_grid"] == [1.6]
    assert description["observable"]["positions_grid"] == {"x": [0.0], "y": [0.0]}
    assert estimate["cost"]["est_total_serial_s"] >= 0
    assert expansion["orders"][0]["wickir"]
    assert expansion["orders"][0]["latex"]
    assert swept == evaluated == {"status": "unverified", "record": WarmWorkflow().sweep(cfg)}
    expected = 1.2 * -math.expm1(-2 * 0.73 * (1.6 - 0.4)) / (2 * 0.73)
    assert swept["record"]["results"]["totals_records"][0]["value"] == pytest.approx(expected, abs=1e-14)
    assert reference["status"] == simulation["status"] == "unverified"
    assert simulation["time_discretization_error"] is None
    assert abs(simulation["value"] - expected) < 4 * simulation["sampling_standard_error"]


def test_stdio_refuses_post_override_module_hook_and_ignores_output(tmp_path):
    marker = tmp_path / "executed"
    module = tmp_path / "hook.py"
    module.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n", encoding="utf-8")
    cfg = _ou()
    path = tmp_path / "unasked.json"
    cfg["output"] = [{"type": "record", "path": str(path)}]
    _, (refused, validated) = _run_client(tmp_path, [
        ("sweep", {"configuration": cfg, "overrides": {"system.linear.gamma_module": module.name}}),
        ("sweep", {"configuration": cfg}),
    ])
    assert refused.isError
    assert "Python module hooks are disabled" in json.dumps(refused.model_dump())
    assert not marker.exists()
    assert not validated.isError
    assert not path.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="requires a Linux kernel")
def test_linux_module_worker_denies_sockets_in_threads_and_children():
    from sft_wick.mcp._linux_sandbox import load_library

    try:
        load_library()
    except ValueError:
        pytest.skip("requires system libseccomp.so.2")

    check = textwrap.dedent("""
        import errno
        import socket

        def check():
            for family in (socket.AF_INET, socket.AF_INET6, socket.AF_UNIX):
                try:
                    with socket.socket(family):
                        raise AssertionError("socket creation unexpectedly succeeded")
                except OSError as error:
                    assert error.errno == errno.EPERM, error

        check()
    """)
    program = textwrap.dedent(f"""
        from concurrent.futures import ThreadPoolExecutor
        import subprocess
        import sys
        from sft_wick.mcp._linux_sandbox import deny_network

        with ThreadPoolExecutor(1) as workers:
            workers.submit(lambda: None).result()
            deny_network()
            exec({check!r})
            workers.submit(check).result()
            subprocess.run([sys.executable, "-B", "-c", {check!r}], check=True)
    """)
    package = Path(__file__).resolve().parents[1] / "src"
    subprocess.run([sys.executable, "-B", "-c", program], check=True, timeout=30,
                   env={**os.environ, "PYTHONPATH": str(package)})

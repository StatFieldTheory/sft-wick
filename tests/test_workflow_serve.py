"""The local workflow server reuses native data without changing the run."""

import copy
import json
import os
from pathlib import Path
import socket
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from sft_wick.workflow.cli import main
from sft_wick.workflow.serve import WarmWorkflow, _Handler, _peer_uid, _retained_size, serve


QUICKSTART = Path(__file__).resolve().parents[1] / "examples" / "quickstart.yaml"


def _configuration():
    data = yaml.safe_load(QUICKSTART.read_text())
    data["sweep"]["n_samples"] = 64
    data.pop("output")
    return data


def _cli_record(tmp_path, configuration):
    record = tmp_path / "run.json"
    path = tmp_path / "run.yaml"
    data = dict(configuration, output=[{"type": "record", "path": str(record)}])
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    assert main(["run", str(path), "-q"]) == 0
    return json.loads(record.read_text())


def test_warm_sweep_matches_cli_after_changing_numeric_couplings(tmp_path):
    workflow = WarmWorkflow()
    configuration = _configuration()
    first = workflow.sweep(configuration)
    assert first == _cli_record(tmp_path, configuration)
    keys = set(workflow._cache.entries)
    assert {operation for operation, _ in keys} == {"expansion", "propagator table"}

    changed = copy.deepcopy(configuration)
    changed["system"]["vertices"][0]["coupling"][0][1][1] = -0.17
    second = workflow.sweep(changed)
    assert second == _cli_record(tmp_path, changed)
    assert second["results"] != first["results"]
    assert second["propagator_sha256"] == first["propagator_sha256"]
    assert set(workflow._cache.entries) == keys

    changed["system"]["linear"]["gamma"] = [1.05, 1.05]
    third = workflow.sweep(changed)
    assert third == _cli_record(tmp_path, changed)
    assert third["propagator_sha256"] != first["propagator_sha256"]
    assert third["results"] != second["results"]
    assert len(workflow._cache.entries) == len(keys) + 1


def test_warm_service_refuses_changed_module_before_import(tmp_path):
    workflow = WarmWorkflow()
    configuration = _configuration()
    marker = tmp_path / "loaded"
    module = tmp_path / "covariance.py"
    configuration["propagators"]["c_closed_form_module"] = str(module)
    for weight in (1.0, 2.0):
        module.write_text(
            f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
            f"def C_fn(*args): return {weight}\n"
        )
        with pytest.raises(ValueError, match="Python module hooks cannot be used"):
            workflow.sweep(configuration)
        assert not marker.exists()
        assert not workflow._cache.entries


@pytest.mark.skipif(not (hasattr(socket, "SO_PEERCRED") or hasattr(socket, "LOCAL_PEERCRED")),
                    reason="requires Unix peer credentials")
def test_warm_rpc_frames_and_reads_owner_credentials():
    workflow = WarmWorkflow()
    server = SimpleNamespace(workflow=workflow)
    configuration = _configuration()
    configuration["sweep"]["seed"] = None
    request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "describe_system",
                          "params": {"configuration": configuration}})
    for frame, expected in ((request, None), ('{"id":1,"id":2}', -32700)):
        client, peer = socket.socketpair()
        with client, peer, client.makefile("rb") as reader:
            assert _peer_uid(peer) == os.geteuid()
            client.sendall(frame.encode() + b"\n")
            _Handler(peer, None, server)
            response = json.loads(reader.readline())
            if expected is None:
                assert response["id"] == 1
                assert response["result"]["system"]["drift"]["diagonal"] == [-1.0, -1.0]
                assert response["result"]["observable"]["integrate_over"] is None
                assert response["result"]["observable"]["component_index_origin"] == 0
                assert response["result"]["observable"]["component_tuples"] == [[0, 0], [1, 1]]
            else:
                assert response["error"]["code"] == expected


def test_warm_socket_requires_owner_only_parent(tmp_path):
    public = tmp_path / "public"
    public.mkdir(mode=0o755)
    public.chmod(0o755)
    with pytest.raises(ValueError, match="owner-only"):
        serve(public / "wick.sock")
    assert not (public / "wick.sock").exists()


def test_warm_retained_budget_counts_arrays_held_in_slots():
    class Payload:
        __slots__ = ("matrix",)

    payload = Payload()
    payload.matrix = np.eye(128)
    assert _retained_size(payload, payload.matrix.nbytes) > payload.matrix.nbytes

"""Owner-only local JSON-RPC workflow service."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
import copy
from dataclasses import replace
import gc
import json
import logging
import os
from pathlib import Path
from pickle import PickleError
import signal
import socket
from socketserver import StreamRequestHandler, UnixStreamServer
import stat
import struct
import sys

from sft_wick._propagator_lookup import _reuse_warm_c_temporal

from .cache import _use_memory_cache, hash_spec
from .config import _apply_override, _parse_workflow, _run_workflow, check_before_run, refuse_unbounded
from .record import _build_digest, _nonfinite, _unique_object, _versions, make_run_record, prepare_replay_config

_MAX_REQUEST_BYTES = 1 << 20
_DEFAULT_CACHE_BYTES = 16 << 20
_MAX_ENTRIES = 32
_LOG = logging.getLogger(__name__)


def _retained_size(value, limit):
    """Count the retained data of native expansion and propagator payloads."""
    from collections.abc import Mapping
    from types import BuiltinFunctionType, FunctionType, MemberDescriptorType, MethodType, ModuleType

    import numpy as np

    seen = set()
    stack = [value]
    size = 0
    while stack and size <= limit:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        size += sys.getsizeof(item)
        if isinstance(item, np.ndarray):
            if item.base is not None:
                stack.append(item.base)
        elif isinstance(item, Mapping):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, (list, tuple, set, frozenset)):
            stack.extend(item)
        elif isinstance(item, FunctionType):
            stack.extend(cell.cell_contents for cell in item.__closure__ or ())
            stack.append(item.__defaults__)
        elif isinstance(item, MethodType):
            stack.append(item.__self__)
        elif not isinstance(item, (type, ModuleType, BuiltinFunctionType)):
            state = getattr(item, "__dict__", None)
            if state is not None:
                stack.append(state)
            for base in type(item).__mro__:
                for member in vars(base).values():
                    if isinstance(member, MemberDescriptorType):
                        try:
                            stack.append(member.__get__(item))
                        except AttributeError:
                            pass
    return size


class _MemoryCache:
    """Bounded LRU over the native payloads also used by the disk cache."""

    def __init__(self, budget):
        if type(budget) is not int or budget < 0:
            raise ValueError("cache_bytes must be a nonnegative integer")
        self.budget = budget
        self.entries = OrderedDict()
        self.retained_bytes = 0

    def __call__(self, operation, spec, compute, refresh):
        if self.budget == 0:
            return compute()
        try:
            key = (operation, hash_spec(spec, length=32, strict=True))
        except (PickleError, TypeError, ValueError):
            return compute()
        if key in self.entries:
            value, size = self.entries.pop(key)
            if not refresh:
                self.entries[key] = (value, size)
                return self._for_request(operation, value)
            self.retained_bytes -= size
        value = compute()
        # Lazy tables retain the first positions in each rounded bin. A
        # different request must populate those bins in its own order.
        if operation == "propagator table" and value.is_lazy:
            return value
        size = _retained_size((key, value), self.budget)
        if size > self.budget:
            return value
        while self.entries and (
            len(self.entries) >= _MAX_ENTRIES or self.retained_bytes + size > self.budget
        ):
            _, (_, removed) = self.entries.popitem(last=False)
            self.retained_bytes -= removed
        self.entries[key] = (value, size)
        self.retained_bytes += size
        return self._for_request(operation, value)

    @staticmethod
    def _for_request(operation, value):
        # An eager table is reusable. Memoized values and mutable quadrature
        # rule state belong to each individual request.
        if operation == "propagator table":
            return replace(value, cache=value.cache._table_candidate())
        return value


def _config(configuration, overrides):
    if not isinstance(configuration, dict) or (overrides is not None and not isinstance(overrides, dict)):
        raise ValueError("configuration and overrides must be objects")
    if overrides:
        refuse_unbounded(configuration)
        configuration = copy.deepcopy(configuration)
        for path, value in overrides.items():
            _apply_override(configuration, path, value)
    try:
        replay = prepare_replay_config(configuration)
    except ValueError as exc:
        if "require a source manifest" in str(exc):
            raise ValueError("Python module hooks cannot be used by the warm service") from exc
        raise
    # This output selects the strict, declarative recording path. The sink
    # supplies the response without emitting any files.
    replay["output"] = [{"type": "record", "path": "record.json"}]
    return _parse_workflow(replay, Path.cwd())


def _describe_workflow(cfg, system):
    from .schema import _functionals_layout, _plain

    functionals = cfg.sweep.functionals
    return {
        "system": system.describe(),
        "latex": system.to_latex(),
        "observable": _plain({
            "operators": list(cfg.expand.observable),
            "target": cfg.expand.target,
            "positions_grid": cfg.sweep.positions_grid,
            "t_final_grid": cfg.sweep.t_final_grid,
            "component_index_origin": 0,
            "component_tuples": cfg.sweep.component_tuples,
            "integrate_over": cfg.sweep.integrate_over,
            "external_times_grid": cfg.sweep.external_times_grid,
            **({} if functionals is None else {"functionals": _functionals_layout(functionals)}),
        }),
    }


class WarmWorkflow:
    """Execute serial workflow requests with bounded native caches."""

    def __init__(self, cache_bytes=_DEFAULT_CACHE_BYTES):
        self._cache = _MemoryCache(cache_bytes)
        self._build = _build_digest()
        self._versions = _versions()

    def sweep(self, configuration, overrides=None):
        """Run a declarative configuration and return the CLI record."""
        from sft_wick.progress import progress

        cfg = _config(configuration, overrides)
        result = []

        def capture(cfg, expansion, props, sweep, totals):
            result.append(make_run_record(
                cfg, expansion, props, sweep, totals,
                build_digest=self._build, versions=copy.deepcopy(self._versions),
            ).to_dict())

        serial = cfg.sweep.executor != "threads" and all(
            stage.n_jobs == 1 for stage in (cfg.expand, cfg.propagators, cfg.sweep)
        )
        temporal_scope = _reuse_warm_c_temporal() if serial else nullcontext()
        with progress(False), _use_memory_cache(self._cache), temporal_scope:
            _run_workflow(cfg, lambda *_args: nullcontext(), record_sink=capture)
        return result[0]

    def describe_system(self, configuration, overrides=None):
        """Return the equation and its LaTeX for a workflow configuration."""
        cfg = _config(configuration, overrides)
        system = check_before_run(replace(cfg, output=[]))
        return _describe_workflow(cfg, system)

    @staticmethod
    def get_schema():
        """Return the YAML workflow JSON Schema."""
        from .schema import workflow_json_schema

        return workflow_json_schema()


def _reply(identifier, payload):
    return {"jsonrpc": "2.0", "id": identifier, **payload}


def _error(identifier, code, message):
    return _reply(identifier, {"error": {"code": code, "message": message}})


def _dispatch(request, workflow):
    if (
        not isinstance(request, dict) or request.get("jsonrpc") != "2.0"
        or not isinstance(request.get("method"), str)
        or type(request.get("id")) not in (str, int, type(None))
    ):
        return _error(None, -32600, "Invalid Request")
    identifier = request.get("id")
    method = request["method"]
    parameters = request.get("params", {})
    methods = {
        "get_schema": workflow.get_schema,
        "describe_system": workflow.describe_system,
        "sweep": workflow.sweep,
    }
    if method not in methods:
        response = _error(identifier, -32601, "Method not found")
    elif not isinstance(parameters, dict):
        response = _error(identifier, -32602, "Expected named parameters")
    else:
        try:
            result = methods[method](**parameters)
            if method == "sweep":
                # Request-local diagram walk closures can form young cycles.
                gc.collect(0)
            response = _reply(identifier, {"result": result})
        except (ValueError, TypeError, KeyError, ArithmeticError, OSError) as exc:
            response = _error(identifier, -32602, str(exc)[:512])
        except Exception:
            _LOG.exception("Workflow request failed")
            response = _error(identifier, -32603, "Internal error")
    return response if "id" in request else None


class _Handler(StreamRequestHandler):
    def handle(self):
        try:
            data = self.rfile.readline(_MAX_REQUEST_BYTES + 1)
            if not data:
                return
            if len(data) > _MAX_REQUEST_BYTES or not data.endswith(b"\n"):
                response = _error(None, -32600, "Expected one bounded newline-terminated request")
            else:
                try:
                    request = json.loads(data, object_pairs_hook=_unique_object, parse_constant=_nonfinite)
                except (ValueError, RecursionError):
                    response = _error(None, -32700, "Parse error")
                else:
                    response = _dispatch(request, self.server.workflow)
            if response is not None:
                self.wfile.write(json.dumps(response, allow_nan=False, ensure_ascii=True).encode("utf-8") + b"\n")
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return


def _peer_uid(connection):
    if hasattr(socket, "SO_PEERCRED"):
        layout = struct.Struct("=iII")
        raw = connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, layout.size)
        return layout.unpack(raw)[1]
    if hasattr(socket, "LOCAL_PEERCRED"):
        raw = connection.getsockopt(0, socket.LOCAL_PEERCRED, 256)
        version, uid = struct.unpack_from("=II", raw)
        if version == 0:
            return uid
    raise OSError("Unix peer credentials are unavailable")


class _Server(UnixStreamServer):
    def verify_request(self, request, _address):
        try:
            allowed = _peer_uid(request) == os.geteuid()
        except (OSError, struct.error):
            return False
        request.settimeout(30.0)
        return allowed


def serve(path, *, cache_bytes=_DEFAULT_CACHE_BYTES):
    """Serve one JSON-RPC request per connection on an owner-only Unix socket."""
    path = Path(path).absolute()
    private_dir = path.parent
    directory = private_dir.lstat()
    if (
        not stat.S_ISDIR(directory.st_mode) or directory.st_uid != os.geteuid()
        or directory.st_mode & 0o077
    ):
        raise ValueError("socket parent must be an owner-only directory")
    if not (hasattr(socket, "SO_PEERCRED") or hasattr(socket, "LOCAL_PEERCRED")):
        raise OSError("Unix peer credentials are unavailable")
    path = private_dir.resolve() / path.name
    workflow = WarmWorkflow(cache_bytes=cache_bytes)
    with _Server(str(path), _Handler, bind_and_activate=False) as server:
        server.workflow = workflow
        server.server_bind()
        bound = path.lstat()
        try:
            path.chmod(0o600)
            server.server_activate()
            server.serve_forever()
        finally:
            try:
                current = path.lstat()
            except FileNotFoundError:
                pass
            else:
                if (bound.st_dev, bound.st_ino) == (current.st_dev, current.st_ino):
                    path.unlink()


def run_server(path, cache_bytes):
    """Run the CLI service and clean up the socket on SIGTERM or Ctrl-C."""
    def stop(_signum, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        serve(path, cache_bytes=cache_bytes)
    except KeyboardInterrupt:
        return 0
    finally:
        signal.signal(signal.SIGTERM, previous)
    return 0

"""Workflow operations shared by the stdio server and its module worker."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from sft_wick.progress import progress
from sft_wick.workflow.config import check_before_run, expand_kwargs, _run_workflow
from sft_wick.workflow.record import make_run_record
from sft_wick.workflow.reference_check import _model_from_record, _Unsupported, reference_check
from sft_wick.workflow.serve import _describe_workflow


def unverified(**result):
    return {"status": "unverified", **result}


def _expansion(cfg, system):
    from sft_wick.ir import to_ir

    if cfg.sweep.functionals is not None:
        raise ValueError("expand exports WickIR without the time weights and read-outs of "
                         "sweep.functionals")
    expansion = system.expand(**expand_kwargs(cfg), progress=False)
    _, _, iso_r, iso_c = expansion._line_diagonals
    context = dict(target=cfg.expand.target, iso_R=iso_r, iso_C=iso_c,
                   t_min=cfg.system.t_min, n_components=cfg.system.n_components,
                   integrate_over=cfg.sweep.integrate_over)
    return {
        "summary": expansion.summary(),
        "orders": [
            {"order": order, "latex": expansion.latex(order),
             "wickir": [to_ir(term, **context) for term in expansion.diagrams(order)]}
            for order in expansion.orders
        ],
    }


def _record(cfg):
    records = []

    def capture(cfg, expansion, props, sweep, totals):
        records.append(make_run_record(cfg, expansion, props, sweep, totals).to_dict())

    _run_workflow(cfg, lambda *_args: nullcontext(), record_sink=capture)
    return records[0]


def _simulate(cfg, *, t_final, steps=256, paths=4096, seed=0):
    """Euler–Maruyama for a scalar, single-site linear additive model."""
    import numpy as np

    if cfg.sweep.functionals is not None:
        raise _Unsupported("simulation does not support sweep.functionals")
    if cfg.sweep.integrate_over or cfg.sweep.external_times_grid:
        raise _Unsupported("simulation supports equal-time observables only")
    model = _model_from_record(cfg._record_input["resolved"])
    if len(model["gamma"]) != 1 or any(key in model for key in ("source", "quadratic", "cubic", "ou")):
        raise _Unsupported("simulation requires scalar linear drift and constant additive white noise")
    if any(type(value) is not int or value < low or value > high
           for value, low, high in ((steps, 1, 4096), (paths, 2, 100000), (seed, 0, 2**64 - 1))):
        raise ValueError("invalid simulation steps, paths or seed")
    if steps * paths > 10_000_000:
        raise ValueError("simulation exceeds 10,000,000 path steps")
    start = model["t_min"]
    if not math.isfinite(t_final) or t_final <= start:
        raise ValueError("t_final must be finite and greater than the system's t_min")
    variance = model["white"][0][0] if "white" in model else 0.0
    if not math.isfinite(variance) or variance < 0.0:
        raise ValueError("the scalar white-noise covariance must be finite and nonnegative")
    dt = (t_final - start) / steps
    gamma = model["gamma"][0]
    if gamma < 0:
        raise _Unsupported("simulation requires nonnegative damping")
    noise_variance = variance * dt
    if dt <= 0 or not math.isfinite(dt) or not math.isfinite(noise_variance):
        raise ValueError("invalid simulation step or noise variance")
    scaled_rate = gamma * dt
    if scaled_rate >= 2.0:
        raise ValueError("this Euler–Maruyama step is unstable; request more steps")
    drift = 1.0 - scaled_rate
    rng = np.random.default_rng(seed)
    samples = np.zeros(paths)
    noise_scale = math.sqrt(noise_variance)
    for _ in range(steps):
        samples *= drift
        samples += noise_scale * rng.standard_normal(paths)
    squared = samples**2
    value = float(squared.mean())
    standard_error = float(squared.std(ddof=1) / math.sqrt(paths))
    if not math.isfinite(value) or not math.isfinite(standard_error):
        raise ValueError("the simulated moment or sampling error is nonfinite")
    return {
        "method": "euler_maruyama",
        "observable": "single-site field second moment",
        "t_min": start, "t_final": t_final, "step": dt, "steps": steps, "paths": paths, "seed": seed,
        "value": value,
        "sampling_standard_error": standard_error,
        "time_discretization_error": None,
    }


def execute(operation, cfg, options=None):
    # Preflight ties together observable labels, time conventions, and the system.
    system = check_before_run(replace(cfg, output=[]))
    with progress(False):
        if operation == "validate_config":
            return unverified(valid=True, resolved=cfg._record_input["resolved"])
        if operation == "describe_system":
            return unverified(**_describe_workflow(cfg, system))
        if operation == "estimate_cost":
            from sft_wick.workflow.estimate import estimate_cost

            cost = estimate_cost(cfg)
            # The fields of sweep.functionals appear only when it sets them.
            fields = {key: value for key, value in asdict(cost).items()
                      if value is not None or key not in ("n_readout_tuples", "gl_leaves")}
            return unverified(cost={**fields, "est_table_s": cost.est_table_s,
                                    "est_sweep_serial_s": cost.est_sweep_serial_s,
                                    "est_total_serial_s": cost.est_total_serial_s})
        if operation == "expand":
            return unverified(**_expansion(cfg, system))
        if operation in ("evaluate", "sweep"):
            return unverified(record=_record(cfg))
        if operation == "simulate":
            try:
                return unverified(**_simulate(cfg, **options))
            except _Unsupported as error:
                return unverified(reason=str(error))
    raise ValueError("unknown workflow tool")


def check_reference(record, *, oracle_sdist, oracle_sha256):
    with TemporaryDirectory(prefix="sft-wick-mcp-record-") as directory:
        path = Path(directory) / "run.json"
        path.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
        return reference_check(path, oracle_sdist=oracle_sdist, oracle_sha256=oracle_sha256)

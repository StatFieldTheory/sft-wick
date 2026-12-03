"""Configuration-only feedback for workflow resource controls.

This report describes eligibility, not observed execution or memory use. It
does not build diagrams, integrands or caches, or invoke user callbacks.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .expansion import nested_jobs, sweep_runs_serially

if TYPE_CHECKING:
    from .config import WorkflowConfig


def runs_scalar_loop(method: str) -> bool:
    """Whether a workflow ``sweep.method`` integrates point by point, without
    the batched propagator and contraction paths.  ``qmc`` is among them: it
    is vectorized only on a cache with a legacy ``_c_splines`` table, which
    ``Propagators.build`` never makes."""
    return method in ("qmc", "qmc_scalar", "nquad")


def grid_points(sweep) -> int:
    """The Cartesian grid points of a :class:`SweepConfig`.  Read-outs
    replace the component axis by one point."""
    comps = sweep.component_tuples
    axes = [*sweep.positions_grid.values(), sweep.t_final_grid, [None] if comps is None else comps]
    axes += (sweep.external_times_grid or {}).values()
    return math.prod(len(axis) for axis in axes)


def resource_controls(cfg: WorkflowConfig) -> list[dict]:
    """Return requested values, scopes, statuses and reasons for resource controls.

    ``conditional`` means runtime structure is needed to determine use.
    ``ignored`` identifies a configuration-known bypass. No status promises
    an observed speedup or a process memory ceiling.
    """
    sw = cfg.sweep
    vertices = (*cfg.system.vertices, *cfg.system.nonlocal_vertices,
                *cfg.system.km_vertices, *cfg.system.grouped_vertices)
    initial = cfg.system.initial_state
    dynamic = bool(initial and (
        initial.cumulants or (initial.mean is not None and any(initial.mean))
    )) or any(
        callable(v["coupling"]) for v in vertices
    )
    n_points = grid_points(sw)
    threaded = sw.executor == "threads" and not sweep_runs_serially(sw.n_jobs, n_points)
    reuse_integrands = sw.reuse_integrands or threaded
    out = []

    def add(name, requested, scope, status, reason):
        out.append(
            dict(
                name=name,
                requested=requested,
                scope=scope,
                status=status,
                reason=reason,
            )
        )

    gl = sw.gl_chunk_size
    status = "disabled" if gl is None else "conditional"
    reason = (
        "whole-grid path requested"
        if gl is None
        else (
            "blocks GL coordinates and evaluated factors; diagrams with no integration "
            "variables bypass it; an integration piece of at most this many nodes "
            "is evaluated as the eager grid"
        )
    )
    if gl is not None and sw.method != "gauss_legendre":
        status, reason = "ignored", "method is not gauss_legendre"
    add("sweep.gl_chunk_size", gl, "GL integration workspace", status, reason)

    qmc = sw.qmc_coupling_chunk_size
    status = "disabled" if qmc is None else "conditional"
    reason = (
        "whole coupling batch requested"
        if qmc is None
        else (
            "requires vectorized QMC and a participating sample-separable dynamic "
            "coupling with stable dtype/shape; zero-dimensional diagrams bypass it; "
            "full coordinates, R/C and contracted output remain allocated"
        )
    )
    if qmc is not None:
        if sw.method != "qmc_vectorized":
            status, reason = (
                "ignored",
                "method does not use vectorized QMC coupling batches",
            )
        elif qmc >= sw.n_samples:
            status, reason = (
                "ignored",
                "cap is at least n_samples; whole coupling batch retained",
            )
        elif not dynamic:
            status, reason = "ignored", "all configured couplings are static"
    add(
        "sweep.qmc_coupling_chunk_size",
        qmc,
        "dynamic coupling construction only",
        status,
        reason,
    )

    add(
        "sweep.reuse_integrands",
        sw.reuse_integrands,
        "static preparation per component tuple within one sweep",
        "conditional" if reuse_integrands else "disabled",
        (
            "retains prepared static tensors; dynamic diagrams use ordinary preparation; "
            "a short sweep may not amortize preparation"
            if reuse_integrands
            else "prepare each grid point independently"
        ),
    )

    cache_bytes = sw.propagator_cache_bytes
    status = "conditional" if cache_bytes else "disabled"
    reason = (
        "fixed-model promise required; exact native batch lookups only; retained "
        "raw key/output bytes capped, Python metadata, transient copies and tables excluded; "
        "serial sweep/evaluate lifetime, empty serialized bank and worker task/batch-local copies"
        if cache_bytes
        else "propagator batch lookup reuse disabled"
    )
    if cache_bytes and sw.propagator_cache_contract != "fixed_model":
        status, reason = (
            "invalid",
            "positive budget requires the fixed_model caller promise",
        )
    elif cache_bytes and sw.executor == "threads":
        status, reason = "invalid", "threads cannot share the propagator lookup cache"
    elif cache_bytes and runs_scalar_loop(sw.method):
        status, reason = (
            "ignored",
            "method does not use cached propagator batch methods",
        )
    add(
        "sweep.propagator_cache_bytes",
        cache_bytes,
        "retained propagator lookup payload per owning query/worker",
        status,
        reason,
    )
    add(
        "sweep.propagator_cache_contract",
        sw.propagator_cache_contract,
        "caller promise throughout each complete query",
        "declared" if sw.propagator_cache_contract == "fixed_model" else "disabled",
        "not a callback purity test; model, tables, parameters and lookup results remain fixed",
    )

    backend = sw.contraction_backend
    status = "conditional" if backend in {"einsum", "factorized"} else "disabled"
    reason = (
        "native static float64 batches; within the documented error bound; "
        "non-finite, overflow or underflow risk, phase-error, budget or cost-rule "
        "cases run the ordered fold; existing coefficient preparation remains"
        if backend in {"einsum", "factorized"}
        else "ordered component assignment fold"
    )
    if backend == "factorized":
        reason = (
            "snapshotted native static monomial factors; within the documented error "
            "bound; sums whose monomials have opposite signs, non-finite, overflow or "
            "underflow risk, budget or cost-rule cases materialize the coefficient and "
            "run the ordered fold; oversized dense fallback fails before allocation"
        )
    if backend == "einsum" and runs_scalar_loop(sw.method):
        status, reason = "ignored", "method does not use the static batch contraction"
    if backend == "factorized" and runs_scalar_loop(sw.method):
        reason = (
            "method materializes the static coefficient instead of batch fusion; "
            "native preparation and materialization budget remain active; "
            "oversized known dense payload raises before allocation"
        )
    add(
        "sweep.contraction_backend",
        backend,
        "static preparation and batch contraction",
        status,
        reason,
    )
    add(
        "sweep.contraction_max_bytes",
        sw.contraction_max_bytes,
        "conservative array-payload admission; factorized also bounds dense restoration",
        (
            "conditional"
            if backend in {"einsum", "factorized"} and status != "ignored"
            else "ignored"
        ),
        (
            "not process RSS or private BLAS allocation; unknown dynamic/custom shapes are not bounded; "
            "factorized public array access or dense fallback can raise above this budget"
            if backend == "factorized"
            else "not process RSS or private BLAS allocation; ordered fallbacks remain available"
        ),
    )

    conflicting = nested_jobs(cfg.expand.n_jobs, sw.n_jobs)
    for name, jobs, scope in (
        (
            "expand",
            cfg.expand.n_jobs,
            "diagrams within each sweep point (not symbolic expansion)",
        ),
        ("propagators", cfg.propagators.n_jobs, "eager C-table cells"),
        ("sweep", sw.n_jobs, f"{n_points} Cartesian grid points"),
    ):
        status = "serial" if jobs == 1 else "conditional"
        reason = (
            "one process requested"
            if jobs == 1
            else (
                "runtime workload determines workers; each worker can retain its own "
                "model, caches and workspaces; more workers do not guarantee less time"
            )
        )
        if conflicting and name in {"expand", "sweep"}:
            status, reason = (
                "invalid",
                "expand.n_jobs and sweep.n_jobs cannot both request parallelism",
            )
        elif name == "sweep" and jobs != 1 and sweep_runs_serially(jobs, n_points):
            status, reason = (
                "ignored",
                "at most two grid points: sweep executes serially",
            )
        elif name == "sweep" and threaded:
            reason = "threads share the native model and prepared tensors, with private workspaces"
        elif name == "propagators" and jobs != 1 and cfg.propagators.c_closed_form_only:
            status, reason = "ignored", "c_closed_form_only skips C-table construction"
        elif name == "propagators" and jobs != 1:
            reason += "; lazy per-separation table builds are pinned to one process"
        add(f"{name}.n_jobs", jobs, scope, status, reason)
    return out

"""Ordered grid sweeps on free-threaded Python."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

from sft_wick.workflow.config import ConfigError, load_workflow_config, run_workflow


DEMO1 = Path(__file__).resolve().parents[1] / "examples/demo1/L2/config.yaml"


def _configuration(executor):
    cfg = load_workflow_config(DEMO1, overrides={"sweep.executor": executor})
    return replace(
        cfg,
        output=[],
        expand=replace(cfg.expand, orders=[2], n_jobs=1),
        sweep=replace(
            cfg.sweep,
            orders=[2],
            n_gauss=8,
            n_jobs=2,
            positions_grid={"x": [0.0], "y": [0.1, 0.5, 1.5]},
            t_final_grid=[1.0],
            component_pairs=[(1, 1)],
        ),
    )


def test_threads_refused_if_gil_enabled(monkeypatch):
    monkeypatch.setattr(sys, "_is_gil_enabled", lambda: True, raising=False)
    with pytest.raises(ConfigError, match=r"sweep\.executor.*with the GIL disabled"):
        run_workflow(_configuration("threads"), progress=False)


@pytest.mark.skipif(
    getattr(sys, "_is_gil_enabled", lambda: True)(),
    reason="requires a free-threaded Python with the GIL disabled",
)
def test_threads_preserve_ordered_grid_rows():
    cfg = _configuration("threads")
    serial, _ = run_workflow(
        replace(cfg, sweep=replace(cfg.sweep, executor="loky", n_jobs=1)), progress=False
    )
    threaded, _ = run_workflow(cfg, progress=False)
    assert serial.rows == threaded.rows


def test_threads_reject_shared_lookup_budget(monkeypatch):
    monkeypatch.setattr(sys, "_is_gil_enabled", lambda: False, raising=False)
    cfg = _configuration("threads")
    cfg = replace(
        cfg,
        sweep=replace(
            cfg.sweep,
            propagator_cache_bytes=1024,
            propagator_cache_contract="fixed_model",
        ),
    )
    with pytest.raises(ValueError, match="cannot share propagator_cache_bytes"):
        run_workflow(cfg, progress=False)


def test_threads_check_the_cache_model_given_to_the_sweep(monkeypatch):
    from sft_wick.evaluate import PropagatorCache
    from sft_wick.workflow.config import build_system, expand_kwargs
    from sft_wick.workflow.propagators import propagators_from_cache

    monkeypatch.setattr(sys, "_is_gil_enabled", lambda: False, raising=False)
    cfg = _configuration("threads")
    system = build_system(cfg.system)
    expansion = system.expand(**expand_kwargs(cfg))
    native = system.build_propagator_model()
    foreign = replace(native, R_time=lambda left, right: native.R_time(left, right))
    propagators = propagators_from_cache(PropagatorCache(foreign))
    with pytest.raises(ValueError, match="requires native translational propagators"):
        expansion.sweep(
            propagators, positions_grid=cfg.sweep.positions_grid,
            t_final_grid=[1.0], component_pairs=[(1, 1)], n_jobs=2, executor="threads",
        )


def test_sweep_temporal_reuse_is_scoped_to_the_sweep():
    from sft_wick._core.closed_forms import _sweep_temporal_values
    from sft_wick.workflow._sweep_temporal import _SweepTimeFactors

    class Model:
        n_components = 1
        calls = 0

        def temporal(self, left, right):
            self.calls += 1
            return (left + right)[:, None]

    model = Model()
    times = (np.array([1.0, 2.0]), np.array([0.0, 0.5]))

    def lookup(_task):
        return _sweep_temporal_values(model, *times)

    bank = _SweepTimeFactors(model)
    assert bank.run(lookup, None) is bank.run(lookup, None)
    assert model.calls == 1
    assert np.array_equal(lookup(None), bank.run(lookup, None))
    assert model.calls == 2
    _SweepTimeFactors(model).run(lookup, None)
    assert model.calls == 3

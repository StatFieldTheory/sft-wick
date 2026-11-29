"""C-table error probes and transactional publication."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import pickle
from threading import Barrier, Event, Lock
from typing import get_type_hints

import joblib
import numpy as np
import pytest

import sft_wick as sw
from sft_wick import evaluate as ev
from sft_wick.evaluate import CTableAccuracyError, PropagatorCache
from sft_wick.progress import progress
from sft_wick.workflow.cache import load_or_compute


def _system():
    return sw.System(
        field=sw.FieldSpec("phi", n_components=1),
        linear=sw.DiagonalA(gamma=[1.0]),
        noise=sw.GaussianNoise(kappa2=sw.SeparableTranslation(
            temporal=sw.ExponentialTemporal(lam=0.1, sigma_t=0.25),
            spatial=sw.ExponentialSpatial(sigma_x=1.0),
        )),
    )


def _exact_c(_x1, t1, _x2, t2):
    time = min(t1, t2)
    return np.array([[time + max(0.0, time - 1.0) ** 2]])


def test_workflow_table_tolerance_defaults_to_one_part_per_million():
    system = _system()
    candidate = system.propagators(4.0, 8, c_closed_form_only=False)
    assert candidate.cache.table_rtol == 1e-6
    assert candidate.cache.table_certificates == {}
    with pytest.raises(CTableAccuracyError, match="table_rtol=1e-06") as exc:
        candidate.cache.C_value(0.0, 1.0, 0.0, 1.0)
    assert exc.value.certificate.time.normalized > 1e-3
    assert exc.value.certificate.space is None
    assert candidate.cache.table_certificates == {}
    assert candidate.cache._lazy_translation._splines_by_key == {}
    intentional = system.propagators(4.0, 8, c_closed_form_only=False, table_rtol=None)
    assert np.isfinite(intentional.cache.C_value(0.0, 1.0, 0.0, 1.0)).all()
    assert intentional.cache.table_certificates == {}


def test_old_coarse_long_horizon_table_is_refused():
    system = _system()
    candidate = system.propagators(100.0, 60, c_closed_form_only=False)
    with pytest.raises(CTableAccuracyError) as exc:
        candidate.cache.C_value(0.0, 100.0, 0.37, 100.0)
    assert exc.value.certificate.estimate > 1e-2


@pytest.mark.parametrize(
    "mode,kwargs,x1,x2",
    [
        ("translation", {"r_max": 1.0, "n_grid_r": 3}, 0.0, 0.5),
        ("rotation", {"n_grid_cos": 3}, np.array([1.0, 0]), np.array([0.0, 1])),
        ("general", {"x_max": 1.0, "n_grid_x": 3}, 0.0, 0.5),
    ],
)
def test_failed_complete_table_rebuild_retains_old_values_and_range(mode, kwargs, x1, x2):
    cache = PropagatorCache(
        _system().build_propagator_model(),
        homogeneity=mode, c_value_fn=_exact_c, table_rtol=1e-6,
    )
    build = getattr(cache, "precompute_C_table_" + mode)
    build(1.0, 6, c_method="gauss_legendre", n_gauss=4, **kwargs)
    value = cache.C_value(x1, 0.75, x2, 0.75)
    certificates = cache.table_certificates
    assert certificates[None].estimate < 1e-12
    rule = cache._table_rules
    with pytest.raises(CTableAccuracyError):
        build(1.5, 6, c_method="gauss_legendre", n_gauss=20, **kwargs)
    assert cache._c_table_range == (0.0, 1.0)
    assert cache._table_rules is rule
    assert cache.table_certificates == certificates
    np.testing.assert_array_equal(cache.C_value(x1, 0.75, x2, 0.75), value)
    with pytest.raises(ValueError, match="table"):
        cache.C_value(x1, 1.375, x2, 1.375)


def test_spatial_probe_finds_off_node_error_in_an_exact_time_table():
    def c(x1, t1, x2, t2):
        return np.array([[min(t1, t2) * np.exp(-float(x1 - x2) ** 2)]])

    cache = PropagatorCache(
        _system().build_propagator_model(), c_value_fn=c, table_rtol=1e-6,
    )
    with pytest.raises(CTableAccuracyError, match="worst space residual") as exc:
        cache.precompute_C_table_translation(1.0, 6, 1.0, 3)
    error = exc.value.certificate
    assert error.time.normalized < 1e-12
    assert error.nodes.normalized < 1e-12
    assert error.space.normalized > 1e-2
    assert cache._c_translation_splines is None


@pytest.mark.parametrize("temporal_interior", [False, True])
def test_general_table_probes_covariance_inside_spatial_cells(temporal_interior):
    def c(x1, t1, x2, t2):
        left, right = x1 * (1 - x1 * x1), x2 * (1 - x2 * x2)
        time = t1 * (1 - t1) * t2 * (1 - t2) if temporal_interior else min(t1, t2)
        return np.array([[left * right * time]])

    n_grid_t = 2 if temporal_interior else 6
    with pytest.raises(CTableAccuracyError) as exc:
        _system().propagators(
            1.0, n_grid_t, homogeneity="general", x_max=1.0, n_grid_x=3,
            c_closed_form=c,
        )
    error = exc.value.certificate
    assert error.time.normalized == error.nodes.normalized == 0.0
    if temporal_interior:
        assert error.space.normalized == 0.0
        assert error.joint.normalized > 0.5
    else:
        assert error.space.normalized > 0.5


def test_lazy_node_probe_catches_inaccurate_quadrature_and_rebuilds_after_refusal():
    cache = PropagatorCache(_system().build_propagator_model(), table_rtol=1e-6)
    cache.precompute_C_table_translation(4.0, 8, c_method="gauss_legendre", n_gauss=2)
    cold = cache._lazy_translation
    original_rules = cache._table_rules.copy()
    for builds in (1, 2):
        with pytest.raises(CTableAccuracyError) as exc:
            cache.C_value(0.0, 1.0, 0.5, 1.0)
        assert exc.value.certificate.nodes.normalized > 1e-2
        assert cold._base_grids is None
        assert cold._splines_by_key == {}
        assert cache.table_certificates == {}
        assert cache._table_rules == original_rules
        assert cold.n_grid_builds == builds


def test_legacy_time_table_rejection_preserves_previous_interpolator(monkeypatch):
    model = _system().build_propagator_model()
    cache = PropagatorCache(model, c_value_fn=_exact_c)
    cache.precompute_C_table(1.0, n_grid=8)
    prior = cache.C_value(0.0, 0.5, 0.0, 0.5)
    old_splines = cache._c_splines

    def refuse(*args):
        raise RuntimeError("diagonal fit was rejected")

    monkeypatch.setattr(ev, "_diag_line_interp", refuse)
    with pytest.raises(RuntimeError, match="diagonal fit was rejected"):
        cache.precompute_C_table(1.5, n_grid=8)
    assert cache._c_splines is old_splines
    assert cache._c_table_range == (0.0, 1.0)
    np.testing.assert_array_equal(cache.C_value(0.0, 0.5, 0.0, 0.5), prior)


def test_legacy_tensor_grid_probe_sees_cusp_off_the_diagonal():
    cache = PropagatorCache(
        _system().build_propagator_model(), c_value_fn=_exact_c, table_rtol=1e-6,
    )
    with pytest.raises(CTableAccuracyError) as exc:
        cache.precompute_C_table(1.0, n_grid=8)
    assert exc.value.certificate.nodes.normalized < 1e-12
    assert exc.value.certificate.time.normalized > 1e-2
    assert cache._c_splines is None


def test_secondary_legacy_table_keeps_published_spatial_bounds_and_certificate():
    def affine_c(_x1, t1, _x2, t2):
        return np.array([[1.0 + t1 + t2]])

    cache = PropagatorCache(
        _system().build_propagator_model(), c_value_fn=affine_c, table_rtol=1e-6,
    )
    cache.precompute_C_table_translation(1.0, 6, 1.0, 3)
    spatial = cache.table_certificates
    cache.precompute_C_table(0.5, n_grid=6)
    assert cache.table_certificates == spatial
    t = np.array([0.75])
    np.testing.assert_allclose(
        cache.C_at_batch(t, t, 0.0, 0.0), [[2.5]], atol=0.0, rtol=1e-14,
    )
    with pytest.raises(ValueError, match="table"):
        cache.C_diagonal_batch(t, t)


def test_lazy_table_persistence_stores_a_cold_recipe(tmp_path):
    path = tmp_path / "props.joblib"
    system = _system()
    props = system.propagators(
        1.0, 8, c_closed_form_only=False, table_rtol=0.1, cache_path=path,
    )
    cold_bytes = path.read_bytes()
    assert props.cache.table_certificates == {}
    assert np.isfinite(props.cache.C_value(0.0, 0.5, 0.5, 0.8)).all()
    assert len(props.cache.table_certificates) == 1
    other = system.propagators(
        1.0, 8, c_closed_form_only=False, table_rtol=0.1, cache_path=path,
    )
    assert other.cache.table_certificates == {}
    assert path.read_bytes() == cold_bytes
    assert other.cache.table_rtol == 0.1


@pytest.mark.parametrize("tolerance", [None, 0.1])
def test_full_grid_ignores_tables_from_before_spatial_unit_correction(tmp_path, monkeypatch, tolerance):
    from sft_wick.workflow import propagators

    system = _system()
    options = dict(r_max=1.0, n_grid_r=3, cache_path=tmp_path, table_rtol=tolerance)
    with monkeypatch.context() as legacy:
        legacy.setattr(propagators, "C_TABLE_CERTIFICATE_VERSION", 2)
        system.propagators(1.0, 8, **options)
    old, = tmp_path.glob("*.joblib")
    system.propagators(1.0, 8, **options)
    assert set(tmp_path.glob("*.joblib")) > {old}


def test_simultaneous_lazy_reads_publish_one_certified_key():
    cache = PropagatorCache(
        _system().build_propagator_model(), c_value_fn=_exact_c, table_rtol=1e-6,
    )
    cache.precompute_C_table_translation(1.0, 6)
    ready = Barrier(2)

    def read():
        ready.wait(timeout=5)
        return cache.C_value(0.0, 0.3, 0.5, 0.7)

    with ThreadPoolExecutor(max_workers=2) as pool:
        readers = [pool.submit(read) for _ in range(2)]
        first, second = (reader.result(timeout=5) for reader in readers)
    np.testing.assert_array_equal(first, second)
    assert len(cache.table_certificates) == 1
    assert cache._lazy_translation.n_grid_builds == 1


def _fixed_lazy_cache(*, table_rtol=None):
    cache = PropagatorCache(
        _system().build_propagator_model(), homogeneity="general", table_rtol=table_rtol,
    )
    cache.precompute_C_table_general(1.0, 6, c_method="gauss_legendre", n_gauss=6)
    assert cache._parallel_lazy_table() is cache._lazy_general
    return cache


@pytest.mark.parametrize("protected", [True, False], ids=["key-lock", "negative-control"])
def test_thousand_cold_lazy_requests(monkeypatch, protected):
    cache = _fixed_lazy_cache()
    time = np.array([0.4])
    workers = 8
    first_wave = Barrier(workers)
    builds_overlap = Barrier(workers)
    first_inside_build = Event()
    all_waiting = Event()
    instrumentation = Lock()
    actual_builds = waiters = 0
    grid = ev._LazyTimeSplineCache._grids_by_quadrature

    def count_grid(self, x1, x2):
        nonlocal actual_builds
        with instrumentation:
            actual_builds += 1
            trial = actual_builds
        if protected:
            first_inside_build.set()
            assert all_waiting.wait(timeout=15)
        elif trial <= workers:
            builds_overlap.wait(timeout=15)
        return grid(self, x1, x2)

    if protected:
        wait = cache._lazy_builds._ready.wait

        def observe_wait(timeout=None):
            nonlocal waiters
            with instrumentation:
                waiters += 1
                if waiters >= workers - 1:
                    all_waiting.set()
            return wait(timeout)

        monkeypatch.setattr(cache._lazy_builds._ready, "wait", observe_wait)
    else:
        class UntrackedBuilds(set):
            def __contains__(self, value):
                return False

            def add(self, value):
                pass

            def remove(self, value):
                pass

        monkeypatch.setattr(cache._lazy_builds, "_pending", UntrackedBuilds())
    monkeypatch.setattr(ev._LazyTimeSplineCache, "_grids_by_quadrature", count_grid)

    def read(index):
        if not protected and index < workers:
            first_wave.wait(timeout=15)
        if protected and index == 1:
            # The scalar reader waits while already holding the parent RLock.
            return cache.C_value(0.2, time[0], 0.5, time[0])
        return cache.C_at_batch(time, time, 0.2, 0.5)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        first = pool.submit(read, 0)
        if protected:
            assert first_inside_build.wait(timeout=15)
        rest = list(pool.map(read, range(1, 1000)))
        expected = first.result()
    np.testing.assert_array_equal(rest, np.broadcast_to(expected, (999, 1, 1)))
    assert actual_builds == cache._lazy_general.n_grid_builds
    assert actual_builds == 1 if protected else actual_builds >= workers
    assert len(cache._lazy_general._splines_by_key) == 1


def test_distinct_cold_native_lazy_keys_can_build_together(monkeypatch):
    cache = _fixed_lazy_cache()
    serial = _fixed_lazy_cache()
    time = np.array([0.4, 0.8])
    pairs = [(0.0, 0.2), (0.0, 0.9)]
    with progress(lambda *_: None):
        assert serial._parallel_lazy_table() is None
        expected = [serial.C_at_batch(time, time, *pair) for pair in pairs]
    overlapping_builds = Barrier(2)
    grid = ev._LazyTimeSplineCache._grids_by_quadrature

    def meet_in_grid(self, x1, x2):
        overlapping_builds.wait(timeout=15)
        return grid(self, x1, x2)

    monkeypatch.setattr(ev._LazyTimeSplineCache, "_grids_by_quadrature", meet_in_grid)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(cache.C_at_batch, time, time, *pair) for pair in pairs]
        np.testing.assert_array_equal([future.result() for future in futures], expected)
    assert cache._lazy_general.n_grid_builds == 2
    assert len(cache._lazy_general._splines_by_key) == 2


def test_serialized_fallback_joins_pending_lazy_key(monkeypatch):
    cache = _fixed_lazy_cache()
    time = np.array([0.4])
    building = Event()
    waiting = Event()
    release = Event()
    grid = ev._LazyTimeSplineCache._grids_by_quadrature
    wait = cache._lazy_builds._ready.wait

    def pause_grid(self, x1, x2):
        building.set()
        assert release.wait(timeout=15)
        return grid(self, x1, x2)

    def observe_wait(timeout=None):
        waiting.set()
        return wait(timeout)

    monkeypatch.setattr(ev._LazyTimeSplineCache, "_grids_by_quadrature", pause_grid)
    monkeypatch.setattr(cache._lazy_builds._ready, "wait", observe_wait)

    def read_with_callback():
        def callback(*_):
            # A foreign callback could reenter the cache with its own key
            # in flight. Fail immediately if called instead of waiting.
            pytest.fail("another reader's build invoked this callback")

        with progress(callback):
            assert cache._parallel_lazy_table() is None
            return cache.C_at_batch(time, time, 0.2, 0.5)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(cache.C_at_batch, time, time, 0.2, 0.5)
        try:
            assert building.wait(timeout=15)
            second = pool.submit(read_with_callback)
            assert waiting.wait(timeout=15)
        finally:
            release.set()
        np.testing.assert_array_equal(first.result(timeout=15), second.result(timeout=15))
    assert cache._lazy_general.n_grid_builds == 1


def test_inflight_lazy_build_cannot_publish_into_replacement(monkeypatch):
    cache = _fixed_lazy_cache()
    original = cache._lazy_general
    time = np.array([0.75])
    building = Event()
    release = Event()
    grid = ev._LazyTimeSplineCache._grids_by_quadrature

    def pause_grid(self, x1, x2):
        building.set()
        assert release.wait(timeout=15)
        return grid(self, x1, x2)

    monkeypatch.setattr(ev._LazyTimeSplineCache, "_grids_by_quadrature", pause_grid)
    with ThreadPoolExecutor(max_workers=2) as pool:
        reader = pool.submit(cache.C_at_batch, time, time, 0.2, 0.5)
        try:
            assert building.wait(timeout=15)
            rebuild = pool.submit(
                cache.precompute_C_table_general, 0.5, 6,
                c_method="gauss_legendre", n_gauss=6,
            )
            rebuild.result(timeout=15)
        finally:
            release.set()
        with pytest.raises(ValueError, match="table"):
            reader.result(timeout=15)
    assert cache._lazy_general is not original
    assert cache._lazy_general.n_grid_builds == 0
    assert cache._lazy_general._splines_by_key == original._splines_by_key == {}


def test_fixed_lazy_build_failure_retries_and_pickles_success(monkeypatch):
    cache = _fixed_lazy_cache(table_rtol=0.2)
    certify = PropagatorCache._certify_table

    def refuse_first(self, *args):
        monkeypatch.setattr(PropagatorCache, "_certify_table", certify)
        raise RuntimeError("interrupted certificate")

    monkeypatch.setattr(PropagatorCache, "_certify_table", refuse_first)
    time = np.array([0.4])
    with pytest.raises(RuntimeError, match="interrupted certificate"):
        cache.C_at_batch(time, time, 0.2, 0.5)
    assert cache.table_certificates == {}
    assert cache._lazy_general._splines_by_key == {}
    assert cache._lazy_general.n_grid_builds == 1
    expected = cache.C_at_batch(time, time, 0.2, 0.5)
    assert len(cache.table_certificates) == 1
    restored = pickle.loads(pickle.dumps(cache))
    np.testing.assert_array_equal(restored.C_at_batch(time, time, 0.2, 0.5), expected)
    assert restored.table_certificates == cache.table_certificates
    assert restored._lazy_general.n_grid_builds == 2
    restored.C_at_batch(time, time, 0.0, 0.9)
    assert restored._lazy_general.n_grid_builds == 3


def test_direct_batch_reads_bypass_table_lock(monkeypatch):
    cache = _system().propagators(1.0).cache
    assert cache._closed_form_only
    monkeypatch.setattr(cache, "_table_lock", None)
    result = cache.C_at_batch(np.array([0.5]), np.array([0.5]), 0.0, 0.0)
    assert (result > 0).all()


def test_reader_uses_one_table_when_rebuild_changes_bounds(monkeypatch):
    cache = PropagatorCache(
        _system().build_propagator_model(), c_value_fn=_exact_c, table_rtol=1e-6,
    )
    cache.precompute_C_table_translation(1.0, 6, 1.0, 3)
    checked = Event()
    release = Event()
    check_times = cache._refuse_times_past_table

    def pause_after_bounds(t1, t2):
        check_times(t1, t2)
        checked.set()
        assert release.wait(timeout=5)

    monkeypatch.setattr(cache, "_refuse_times_past_table", pause_after_bounds)
    t = np.array([0.75])
    with ThreadPoolExecutor(max_workers=2) as pool:
        read = pool.submit(cache.C_at_batch, t, t, 0.0, 0.5)
        try:
            assert checked.wait(timeout=5)
            acquired = cache._table_lock.acquire(blocking=False)
            if acquired:
                cache._table_lock.release()
            assert not acquired
            build = pool.submit(cache.precompute_C_table_translation, 0.5, 6, 1.0, 3)
        finally:
            release.set()
        np.testing.assert_allclose(read.result(timeout=5), [[0.75]], rtol=1e-14, atol=0.0)
        build.result(timeout=5)
    with pytest.raises(ValueError, match="table"):
        cache.C_at_batch(t, t, 0.0, 0.5)


def test_failed_eager_rebuild_preserves_the_last_disk_table(tmp_path):
    path = tmp_path / "props.joblib"
    kwargs = dict(r_max=1.0, n_grid_r=3, cache_path=path)
    system = _system()
    good = system.propagators(1.0, 8, table_rtol=0.1, **kwargs)
    prior_bytes = path.read_bytes()
    assert good.cache.table_certificates[None].estimate < 0.1
    with pytest.raises(CTableAccuracyError):
        system.propagators(1.0, 8, **kwargs)
    assert path.read_bytes() == prior_bytes
    loaded = system.propagators(1.0, 8, table_rtol=0.1, **kwargs)
    assert loaded.cache.table_certificates == good.cache.table_certificates


def test_interrupted_disk_cache_dump_preserves_last_complete_data(tmp_path, monkeypatch):
    path = tmp_path / "cache.joblib"
    assert load_or_compute(path, {"key": 1}, lambda: 2) == 2
    original = path.read_bytes()

    def fail_after_partial_dump(_value, destination):
        destination.write_bytes(b"partial")
        raise OSError("write interrupted")

    monkeypatch.setattr(joblib, "dump", fail_after_partial_dump)
    with pytest.raises(OSError, match="write interrupted"):
        load_or_compute(path, {"key": 1}, lambda: 3, refresh=True)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_warm_lazy_table_observes_rebound_key_precision(monkeypatch):
    def covariance(x1, t1, x2, t2):
        return np.array([[min(t1, t2) / (1.0 + abs(x1 - x2))]])

    cache = PropagatorCache(_system().build_propagator_model(), c_value_fn=covariance)
    cache.precompute_C_table_translation(1.0, n_grid_t=6)
    first = cache.C_value(0.0, 0.5, 1.0, 0.5)
    # At two significant digits both radii map to the already warm key 1.0.
    monkeypatch.setattr(ev, "LAZY_KEY_DIGITS", 2)
    np.testing.assert_array_equal(cache.C_value(0.0, 0.5, 1.04, 0.5), first)
    monkeypatch.setattr(ev, "LAZY_KEY_DIGITS", 3)
    np.testing.assert_allclose(
        cache.C_value(0.0, 0.5, 1.04, 0.5), covariance(0.0, 0.5, 1.04, 0.5),
        rtol=1e-13, atol=0.0,
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_translation_key_uses_first_input_row(reverse):
    def fresh():
        return _system().propagators(1.0, 12, c_closed_form_only=False, table_rtol=None).cache

    # The first two physical separations round to one key. Interleave another
    # key and keep each sample's own times, including both time orders.
    x1 = np.array([2.0, 0.0, 0.0, 2.0])
    x2 = np.array([3.0 + 2e-13, 1.0, 0.5, 3.0 + 2e-13])
    if reverse:
        x1, x2 = x1[[1, 0, 2, 3]], x2[[1, 0, 2, 3]]
    t1, t2 = np.array([0.8, 0.5, 0.3, 0.4]), np.array([0.7, 0.8, 0.2, 0.1])
    ordered = fresh()
    reference = np.concatenate([
        ordered.C_at_batch(t1[i:i+1], t2[i:i+1], x1[i:i+1], x2[i:i+1])
        for i in range(len(t1))
    ])
    assert fresh().C_at_batch(t1, t2, x1, x2).tobytes() == reference.tobytes()


def test_lazy_table_computes_one_key_per_distinct_coordinate_row(monkeypatch):
    cache = _system().propagators(1.0, 12, c_closed_form_only=False, table_rtol=None).cache
    lazy = cache._lazy_translation
    calls = []
    make_key = lazy._make_key

    def record(left, right):
        calls.append((left, right))
        return make_key(left, right)

    monkeypatch.setattr(lazy, "_make_key", record)
    t = np.linspace(0.1, 0.9, 510)
    x1, x2 = np.tile([2.0, 0.0, 1.0], 170), np.tile([3.0, 1.0, 3.0], 170)
    cache.C_at_batch(t, t[::-1], x1, x2)
    assert calls == [(2.0, 3.0), (0.0, 1.0), (1.0, 3.0)]


def test_lazy_knots_batch_native_covariance_but_keep_opaque_callable_pointwise(monkeypatch):
    native = _system().propagators(1.0, 18, c_closed_form_only=False, table_rtol=None).cache
    original_call = type(native.c_value_fn).__call__
    batch_sizes = []

    def record(form, x1, t1, x2, t2):
        batch_sizes.append(np.size(t1))
        return original_call(form, x1, t1, x2, t2)

    monkeypatch.setattr(type(native.c_value_fn), "__call__", record)
    times = np.array([0.16, 0.23, 0.75, 0.99])
    actual = native.C_at_batch(times, times[::-1], 0.0, 0.0)
    assert max(batch_sizes) > 1

    # An opaque closed form can use a scalar algorithm for one sample.
    # Sample the same native covariance one knot at a time as a reference.
    batch_sizes.clear()

    class Pointwise:
        separable_translation = True
        spatial_factor = staticmethod(native.c_value_fn.spatial_factor)

        def __call__(self, x1, t1, x2, t2):
            return native.c_value_fn(x1, t1, x2, t2)

    pointwise = PropagatorCache(native.model, c_value_fn=Pointwise())
    pointwise._closed_form_vectorized = True
    pointwise.precompute_C_table_translation(1.0, n_grid_t=18)
    expected = pointwise.C_at_batch(times, times[::-1], 0.0, 0.0)
    assert max(batch_sizes) == 1
    assert actual.tobytes() == expected.tobytes()


def test_table_helpers_use_the_evaluate_bindings(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(ev, "_separation", lambda x1, x2: 7.0)
    monkeypatch.setattr(ev, "_DiagLineSpline", lambda ts, values: sentinel)
    assert ev._lazy_key_separation(0.0, 1.0) == 7.0
    assert ev._diag_line_interp([0.0, 1.0], [0.0, 1.0]) is sentinel


def test_table_helpers_resolve_the_cache_type():
    assert get_type_hints(ev._C_value_direct_on_copies)["cache"] is PropagatorCache
    assert get_type_hints(ev._LazyTimeSplineCache.__init__)["parent"] is PropagatorCache


def test_full_table_resolves_interpolator_after_sampling(monkeypatch):
    constructed = []

    class RecordingInterp(ev._MinLagInterp):
        def __init__(self, later_first, earlier_first):
            super().__init__(later_first, earlier_first)
            constructed.append(self)

    class Cache(PropagatorCache):
        def _tabulate(self, *args, **kwargs):
            grids = super()._tabulate(*args, **kwargs)
            monkeypatch.setattr(ev, "_MinLagInterp", RecordingInterp)
            return grids

    cache = Cache(_system().build_propagator_model(), c_value_fn=_exact_c)
    cache.precompute_C_table_translation(1.0, n_grid_t=6, r_max=1.0, n_grid_r=2)
    assert len(constructed) == 1
    np.testing.assert_allclose(cache.C_value(0.0, 0.5, 0.0, 0.5), [[0.5]])


@pytest.mark.parametrize("length", [1.0, 1e-160, 1e-200, 1e200, np.float32(2e38)])
@pytest.mark.parametrize("column", [[1.0], [0.6, 0.8]])
@pytest.mark.parametrize("spatial", [sw.ExponentialSpatial, sw.GaussianSpatial])
def test_certified_covariance_is_invariant_under_spatial_units(length, column, spatial):
    system = sw.System(
        field=sw.FieldSpec("phi", 1), linear=sw.DiagonalA(gamma=[1.0]),
        noise=sw.GaussianNoise(
            kappa2=sw.SeparableTranslation(
                temporal=sw.ExponentialTemporal(lam=1.0, sigma_t=0.5),
                spatial=spatial(sigma_x=length),
            ),
            sigma2=sw.ConstantImpulse(amplitude=0.01),
        ),
    )
    cache = system.propagators(1.0, 64, c_closed_form_only=False).cache
    distances = np.array([1.0, 2.0])
    right = (distances * length)[:, None] * np.asarray(column)
    # At equal time t=1, integrate exp(-(2-a-b)-2|a-b|) over the unit square.
    white = -np.expm1(-2.0) / 2
    coloured = (2 / 3) * (white - np.exp(-2.0) + np.exp(-3.0))
    envelope = np.exp(-distances if spatial is sw.ExponentialSpatial else -0.5 * distances**2)
    expected = coloured * envelope + 0.01 * white
    actual = cache.C_at_batch(np.ones(2), np.ones(2), np.zeros(2), right)
    np.testing.assert_allclose(actual[:, 0], expected, rtol=1e-12, atol=0)
    assert len(cache.table_certificates) == 2
    kappa = system.noise.kappa2.build_callable(1)
    np.testing.assert_allclose([kappa(0., 1., x, 1.)[0, 0] for x in right], envelope, rtol=1e-12)


def test_diagonal_table_batch_retains_only_stored_components(monkeypatch):
    from sft_wick import progress

    count, grid = 16, 100
    system = sw.System(
        field=sw.FieldSpec("phi", count), linear=sw.DiagonalA(gamma=[1.0] * count),
        noise=sw.GaussianNoise(kappa2=sw.SeparableTranslation(
            temporal=sw.ExponentialTemporal(lam=1.0, sigma_t=0.5),
            spatial=sw.ExponentialSpatial(sigma_x=1.0),
        )),
    )
    cache = system.propagators(1.0, grid, c_closed_form_only=False, table_rtol=None).cache
    original = progress.progress_map
    chunks = []

    def inspect(fn, batches, desc, **kwargs):
        results = original(fn, batches, desc, **kwargs)
        if desc.startswith("C table"):
            for batch, (_, values) in zip(batches, results):
                assert len(batch) * count**2 * 8 <= 4 << 20
                assert values.nbytes == len(batch) * count * 8
                chunks.append(len(batch))
        return results

    monkeypatch.setattr(progress, "progress_map", inspect)
    cache.C_at_batch(np.array([0.5]), np.array([0.5]), 0.0, 1.0)
    assert len(chunks) > 1


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("left,right", [
    ([1e308], [-1e308]),
    ([[1e308, 1e308]], [[-0.5e308, -0.5e308]]),
])
def test_unrepresentable_separation_refused_before_table_publication(direct, left, right):
    cache = _system().propagators(1.0, 48, c_closed_form_only=direct).cache
    t = np.array([0.81])
    with pytest.raises(ValueError, match="separation.*representable"):
        cache.C_at_batch(t, t, np.array(left), np.array(right))
    assert cache.table_certificates == {}


def test_rounding_largest_finite_distance_keeps_finite_spatial_key(monkeypatch):
    monkeypatch.setattr(ev, "LAZY_KEY_DIGITS", 15)
    largest = np.finfo(float).max
    assert ev._lazy_key_separation(0., largest) == largest


@pytest.mark.parametrize("scale", [1., 1e-200, 1e200])
def test_certified_rotation_keeps_distinct_directions_at_any_length(scale):
    from math import hypot

    angular = sw.SeparableRotation(
        temporal=sw.ExponentialTemporal(lam=1., sigma_t=1.),
        angular=sw.LegendreAngular(coeffs=[1., 0.5]),
    )
    system = sw.System(field=sw.FieldSpec("phi", 1), linear=sw.DiagonalA(gamma=[0.]),
                       noise=sw.GaussianNoise(kappa2=angular))

    def brownian(x, t, y, s):
        a, b = np.atleast_1d(x), np.atleast_1d(y)
        nx, ny = hypot(*a), hypot(*b)
        cosine = np.dot(a / nx, b / ny) if nx and ny else 1.
        return np.array([[(1 + 0.5 * cosine) * min(t, s)]])

    cache = system.propagators(1., 8, c_closed_form=brownian, c_closed_form_only=False).cache
    x = np.array([[1., 0.], [1., 0.]]) * scale
    y = np.array([[1., 0.], [0., 1.]]) * scale
    values = cache.C_at_batch(np.full(2, 0.6), np.full(2, 0.4), x, y)
    np.testing.assert_allclose(values[:, 0], [0.6, 0.4], rtol=1e-12)
    assert len(cache.table_certificates) == 2
    kappa = angular.build_callable(1)
    np.testing.assert_allclose([kappa(a, 1., b, 1.)[0, 0] for a, b in zip(x, y)], [1.5, 1.0])


@pytest.mark.parametrize("vary", [False, True])
def test_general_covariance_uses_finite_endpoints_when_distance_overflows(vary):
    a, b = 1e308, np.nextafter(1e308, np.inf)

    def amplitude(x):
        return 2. if vary and x == b else 1.

    def covariance(x, t, y, s):
        return np.array([[amplitude(x) * amplitude(y) * min(t, s)]])

    cache = _system().propagators(1., 8, homogeneity="general", c_closed_form=covariance,
                                  c_closed_form_only=False).cache
    got = cache.C_at_batch(np.ones(2), np.ones(2), [a, b], [-a, -a])
    np.testing.assert_allclose(got[:, 0], [1., 2. if vary else 1.], rtol=1e-12)

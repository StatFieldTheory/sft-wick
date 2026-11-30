"""Bounded reuse of one closed-form C's time factors during a threaded sweep."""

from concurrent.futures import Future
from threading import Lock

from sft_wick._core.closed_forms import _SWEEP_TIME_FACTORS

_MAX_ARRAY_BYTES = 8 * 1024 * 1024
_MAX_ENTRIES = 512


class _SweepTimeFactors:
    def __init__(self, model):
        self.model = model
        self._entries = {}
        self._bytes = 0
        self._lock = Lock()

    def run(self, task_fn, task):
        token = _SWEEP_TIME_FACTORS.set(self.values_for)
        try:
            return task_fn(task)
        finally:
            _SWEEP_TIME_FACTORS.reset(token)

    def values_for(self, model, t1, t2):
        if self.model is model:
            return self.get(t1, t2)
        return model.temporal(t1, t2)

    def get(self, t1, t2):
        # ClosedFormC passes one-dimensional, broadcast float64 time arrays.
        # The byte strings preserve their order, exact values and signed zeros.
        size = t1.nbytes + t2.nbytes + t1.nbytes * self.model.n_components
        if size == 0 or size > _MAX_ARRAY_BYTES:
            return self.model.temporal(t1, t2)
        key = (t1.tobytes(), t2.tobytes())
        owner = False
        with self._lock:
            entry = self._entries.get(key)
            if (
                entry is None
                and len(self._entries) < _MAX_ENTRIES
                and self._bytes + size <= _MAX_ARRAY_BYTES
            ):
                entry = Future()
                self._entries[key] = entry
                self._bytes += size
                owner = True
        if entry is None:
            return self.model.temporal(t1, t2)
        if not owner:
            return entry.result()

        try:
            values = self.model.temporal(t1, t2)
            values.setflags(write=False)
        except BaseException as exc:
            with self._lock:
                del self._entries[key]
                self._bytes -= size
            entry.set_exception(exc)
            raise
        entry.set_result(values)
        return values

"""Opt-in disk caching for expensive wrapper outputs.

Uses ``joblib.dump/load``, already a transitive dependency of the
package (via :func:`integrate_diagrams`'s parallel worker) and the
same backend as ``sklearn``'s ``Memory``.  Cache files are always
produced and consumed by the same trusted process; the key check below
also rejects files whose content hash does not match the declared
specification hash.

Caching is **always explicit**.  The user supplies
``cache_path`` to an operation that can be cached; the cache key is a
short content hash of the relevant spec objects.  If no
``cache_path`` is supplied, a one-line reminder is printed
(suppressible with the ``SFT_WICK_QUIET_CACHE`` environment variable).

Two reasons for opt-in:

1. **Cache invalidation is subtle for physics workflows**: a user may
   change a field value mid-session and expect results to update.  A
   silent cache would mask such edits.
2. **Cache size can be large**: propagator splines on fine grids can
   reach tens of MB, which would silently bloat a repository or a
   cluster job's output directory.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Callable

from sft_wick.progress import env_flag

#: Bump when the meaning of a cached value changes, so a cache built by an
#: earlier version is never read back.  Bumped when the C tables moved to
#: ``(min(t1, t2), |t1-t2|)`` coordinates: an old propagator-table cache
#: holds splines in the old ``(t1, t2)`` coordinates and would silently
#: return the smeared near-diagonal value this release fixes.
#: Schema 3 also rejects tables with the general E-space swap and tables
#: built from physical kernels evaluated beyond the requested horizon.
#: Schema 4 rejects tables built under ``c_method='auto'`` with ``c_n_gauss``
#: nodes in place of the converged count their label reported.
#: It also rejects expansions whose ``raw_result.total`` held the response
#: phase twice.
_CACHE_SCHEMA = "4"

_REMINDER_SEEN: set[str] = set()
_MEMORY_CACHE = ContextVar("sft_wick_memory_cache", default=None)


@contextmanager
def _use_memory_cache(cache):
    token = _MEMORY_CACHE.set(cache)
    try:
        yield
    finally:
        _MEMORY_CACHE.reset(token)


def _memory_cache_active():
    return _MEMORY_CACHE.get() is not None


def _reminder_quiet() -> bool:
    return env_flag("SFT_WICK_QUIET_CACHE", False)


def hash_spec(obj: Any, length: int = 12, *, strict: bool = False) -> str:
    """Return a short hex hash of ``obj``'s canonical serialisation.

    Falls back on ``repr(obj)`` when the object isn't serialisable by
    joblib unless ``strict=True``. Callers should keep spec objects pickle-friendly.
    """
    try:
        from joblib import hash as _joblib_hash

        return _joblib_hash((_CACHE_SCHEMA, obj))[:length]
    except Exception:
        if strict:
            raise
        return hashlib.sha256(
            (_CACHE_SCHEMA + repr(obj)).encode("utf-8")).hexdigest()[:length]


def load_or_compute(
    cache_path: str | Path | None,
    spec_obj: Any,
    compute_fn: Callable[[], Any],
    *,
    operation_name: str = "operation",
    refresh: bool = False,
) -> Any:
    """Load a cached result matching ``spec_obj``'s hash from
    ``cache_path``; otherwise call ``compute_fn``, save the result to
    ``cache_path``, and return it.

    When ``cache_path`` is None, ``compute_fn`` is always invoked and
    a one-shot reminder is printed pointing to the kwarg.

    Args:
        cache_path: directory or file path.  If it names a directory
            (or a non-existing file with no ``.joblib`` suffix), the
            file is ``<dir>/<operation>_<key>.joblib`` inside that
            directory.  ``None`` disables caching.
        spec_obj: picklable object used to derive the cache key.
        compute_fn: zero-argument callable producing the result.
        operation_name: label used in the reminder and file name.
        refresh: when True, skip the read: call ``compute_fn`` and write
            its result over any entry with the same key.

    Returns:
        The (possibly cached) result.
    """
    if cache_path is None:
        cache = _MEMORY_CACHE.get()
        if cache is not None:
            return cache(operation_name, spec_obj, compute_fn, refresh)
        _maybe_remind(operation_name)
        return compute_fn()

    from joblib import dump as _jdump, load as _jload

    path = Path(cache_path)
    key = hash_spec(spec_obj)

    if path.is_dir() or (not path.exists() and path.suffix == ""):
        path.mkdir(parents=True, exist_ok=True)
        file_path = path / f"{operation_name}_{key}.joblib"
    else:
        file_path = path

    if not refresh and file_path.exists():
        try:
            payload = _jload(file_path)
            if isinstance(payload, dict) and payload.get("key") == key:
                return payload["value"]
        except Exception:
            pass  # corrupt or stale cache: recompute

    value = compute_fn()
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=file_path.parent, prefix=f".{file_path.name}.", suffix=".joblib", delete=False,
    ) as handle:
        candidate = Path(handle.name)
    try:
        _jdump({"key": key, "value": value}, candidate)
        candidate.replace(file_path)
    finally:
        candidate.unlink(missing_ok=True)
    return value


def _maybe_remind(operation_name: str) -> None:
    """Print a one-shot reminder that caching is available."""
    if operation_name in _REMINDER_SEEN or _reminder_quiet():
        return
    _REMINDER_SEEN.add(operation_name)
    print(
        f"[sft-wick] Tip: {operation_name} is cacheable.  Pass "
        f"`cache_path='path/to/cache/dir'` to save results for re-use.  "
        f"Silence with env SFT_WICK_QUIET_CACHE=1.",
        flush=True,
    )

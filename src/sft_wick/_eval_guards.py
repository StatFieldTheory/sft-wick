"""Cache, sweep and solver options for diagram evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np


from ._core.eval_guards import (
    _resolve_integrate_over as _resolve_integrate_over,
    _select_C_batch as _select_C_batch,
    _validate_gl_chunk_size as _validate_gl_chunk_size,
)


def _is_complex_scalar(value: Any) -> bool:
    if not isinstance(value, np.ndarray):
        return np.iscomplexobj(value)
    seen: set[int] = set()
    # Float conversion can unwrap a NumPy object array that holds one
    # value. Inspect that value before the conversion can drop its phase.
    while isinstance(value, np.ndarray):
        array = np.asarray(value)
        if array.dtype.kind != "O" or array.size != 1:
            return np.iscomplexobj(array)
        if id(value) in seen:
            raise ValueError("a physical array cannot contain cyclic scalar boxes")
        seen.add(id(value))
        value = array.item()
    return np.iscomplexobj(value)


def _has_complex_values(array: np.ndarray) -> bool:
    """Detect complex inputs before converting a physical array to float."""
    if array.dtype.kind == "O":
        return any(_is_complex_scalar(item) for item in array.flat)
    return np.iscomplexobj(array)


def _real_response_array(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if _has_complex_values(array):
        raise ValueError("R_time must return real values for a real field.")
    return array


def _read_integrate_over_once(integrate_over: Any) -> Any:
    """``integrate_over`` with an iterable of names read into a tuple.

    Each diagram, grid point and check reads ``integrate_over`` again, so a
    one-shot iterator (a generator, ``iter(...)``, ``map``) is empty for
    every reader after the first, and that reader holds every external at
    its time.  ``None`` and strings pass unchanged.
    """
    if integrate_over is None or isinstance(integrate_over, str):
        return integrate_over
    return tuple(integrate_over)


def _own_copy(value: Any) -> Any:
    """``value``, or a copy of it when it is an array or a list.

    ``ndarray.copy`` keeps the dtype and the ndarray subclass; immutable
    values (Python and NumPy scalars, tuples) are returned as they are.
    """
    if isinstance(value, (np.ndarray, list)):
        return value.copy()
    return value


def _read_only_view(times: Any) -> Any:
    """``times`` when it is already read-only (or not an ndarray), else a
    read-only view of it.

    The package's own batch methods (``C_at_batch``, ``C_diagonal_batch``,
    ``C_matrix_batch``) pass their time arguments on to methods a subclass
    can override: another batch method, ``_lazy_lookup``,
    ``_closed_form_at_batch_diag``, ``_on_diagonal``.  The legacy-table
    lookups behind ``C_value`` and ``C_diagonal`` pass theirs to
    ``_on_diagonal``.  Those arguments may be the caller's own arrays, so
    they get a view whose flag is cleared: a write raises ``ValueError``,
    as on every other path, and the caller's array keeps its own flag.
    Nothing is copied.
    """
    if isinstance(times, np.ndarray) and times.flags.writeable:
        view = times.view()
        view.setflags(write=False)
        return view
    return times


def _positions_per_sample(x: Any, n: int) -> np.ndarray:
    """A position as ``(n,)`` scalars or ``(n, d)`` vectors.

    ``x`` is a scalar, ``(n,)`` (one scalar per sample), ``(d,)`` with
    ``d != n`` (one fixed vector) or ``(n, d)``; see
    :meth:`PropagatorCache.C_at_batch`.
    """
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    if arr.ndim == 1 and arr.shape[0] != n:
        return np.tile(arr[None, :], (n, 1))
    return arr


def _full_grid_limits(cache: Any) -> tuple[float | None, float | None]:
    """``(r_max, x_max)`` of a cache's full spatial grid.

    ``None`` for a limit the cache's lookups do not have: a lazy table builds
    at whatever position it is asked for, cos is in ``[-1, 1]`` by
    construction, and ``c_closed_form_only`` reads no table.
    """
    if getattr(cache, "_closed_form_only", False):
        return None, None
    r_max = x_max = None
    r_range = getattr(cache, "_c_translation_r_range", None)
    if getattr(cache, "_c_translation_splines", None) is not None and r_range:
        r_max = float(r_range[1])
    axes = getattr(cache, "_c_general_axes", None)
    if getattr(cache, "_c_general_interpolators", None) is not None and axes:
        x_max = float(axes[2][-1])
    return r_max, x_max


def _direction_norm(x: Any) -> tuple[np.ndarray, float]:
    v = np.atleast_1d(np.asarray(x, dtype=float))
    with np.errstate(over="ignore", under="ignore"):
        norm = float(np.linalg.norm(v))
    # Rescale before taking dot products if squared lengths approach the
    # float range boundaries. The positive factor cancels from a direction.
    if norm < 2.0**-500 or norm > 2.0**500:
        scale = np.max(np.abs(v), initial=0.)
        if 0 < scale < np.inf:
            v = v / scale
            norm = float(np.linalg.norm(v))
    return v, norm


def _unit_vector(x: Any) -> np.ndarray:
    """``x / |x|`` as a 1-D array; the zero vector stays zero."""
    v, norm = _direction_norm(x)
    return v if norm == 0.0 else v / norm


def _rotation_cos(x1, x2) -> float:
    """Cosine similarity ``x1·x2 / (|x1| |x2|)`` as a scalar.

    Works for scalar x (interpreted as 1-D vector) and array x.
    Returns ``1.0`` when either vector is exactly zero (degenerate;
    avoids a divide-by-zero NaN).
    """
    v1, n1 = _direction_norm(x1)
    v2, n2 = _direction_norm(x2)
    if n1 == 0.0 or n2 == 0.0:
        return 1.0
    return float(np.dot(v1, v2) / (n1 * n2))


def _unique_time_pairs(tl: np.ndarray, tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The distinct rows of the time pairs ``(tl[s], tr[s])``, shape
    ``(m, 2)``, and the index of each pair's row, shape ``(n,)``."""
    pairs = np.stack([tl, tr], axis=1)
    uniq, inverse = np.unique(pairs, axis=0, return_inverse=True)
    return uniq, np.asarray(inverse).reshape(-1)


def _validate_gl_error(value, method, n_gauss):
    """Validate an explicit request for a Gauss-Legendre refinement."""
    enhanced = type(value) is str and value == "enhanced"
    if not enhanced and not isinstance(value, (bool, np.bool_)):
        raise TypeError("gl_error must be a boolean or 'enhanced'.")
    if value and method != "gauss_legendre":
        raise ValueError("gl_error requires gauss_legendre.")
    if value and (
        isinstance(n_gauss, (bool, np.bool_))
        or not isinstance(n_gauss, (int, np.integer)) or n_gauss < 1
    ):
        raise ValueError("gl_error requires a positive integer n_gauss.")
    return "enhanced" if enhanced else bool(value)


def _validate_qmc_coupling_chunk_size(value):
    """Validate the explicit dynamic-coupling batch bound without coercion."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError("qmc_coupling_chunk_size must be a positive integer or None.")
    if value <= 0:
        raise ValueError("qmc_coupling_chunk_size must be a positive integer or None.")
    return int(value)


def _validate_qmc_replicas(value, n_samples, method):
    """The budget includes every replica, each a complete Sobol net."""
    if value is None:
        return None
    if method not in ("qmc", "qmc_scalar", "qmc_vectorized"):
        raise ValueError("qmc_replicas requires a QMC integration method.")
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError("qmc_replicas must be an integer of at least 2 or None.")
    if value < 2:
        raise ValueError("qmc_replicas must be an integer of at least 2 or None.")
    if isinstance(n_samples, (bool, np.bool_)) or not isinstance(n_samples, (int, np.integer)):
        raise TypeError("n_samples must be an integer when qmc_replicas is set.")
    per_replica, remainder = divmod(int(n_samples), int(value))
    if remainder or per_replica < 1 or per_replica & (per_replica - 1):
        raise ValueError("n_samples / qmc_replicas must be a positive power of two.")
    return int(value)


def _qmc_couplings_in_chunks(promise, label_t, label_x, n_samples, chunk_size):
    """Assemble contracted coupling rows without partitioning R/C or reality.

    Explicit opt-in requires every raw symbol callback to be sample-separable
    with stable dtype and trailing shape. Checking the contracted output here
    cannot establish that contract for arbitrary user callbacks.
    """
    couplings = None
    for start in range(0, n_samples, chunk_size):
        stop = min(start + chunk_size, n_samples)
        block = np.asarray(
            promise.evaluate_at_batch(
                label_t={lab: times[start:stop] for lab, times in label_t.items()},
                label_x=label_x,
                n_samples=stop - start,
            )
        )
        if block.ndim == 0 or block.shape[0] != stop - start:
            raise ValueError(
                "qmc_coupling_chunk_size: a coupling batch must have the "
                "requested number of rows as its leading dimension."
            )
        if block.dtype.kind not in "biufc":
            raise TypeError(
                "qmc_coupling_chunk_size: coupling batches must be numeric."
            )
        if couplings is None:
            couplings = np.empty((n_samples,) + block.shape[1:], dtype=block.dtype)
        elif block.shape[1:] != couplings.shape[1:]:
            raise ValueError("qmc_coupling_chunk_size: coupling batch shape changed.")
        elif block.dtype != couplings.dtype:
            raise TypeError("qmc_coupling_chunk_size: coupling batch dtype changed.")
        couplings[start:stop] = block
    return couplings


def _qmc_std_error(values: np.ndarray) -> float:
    """Compatibility alias for the Sobol batch standard error."""
    from .ext._sampling import _qmc_std_error as standard_error

    return standard_error(values)

"""Input normalization and numerical helpers for diagram integration."""

from __future__ import annotations

from typing import Any

import numpy as np


def _resolve_integrate_over(
    integrate_over: Any,
    ext_vars: list[str],
) -> set[str]:
    """Normalise the ``integrate_over`` kwarg into a set of external
    point names to integrate over.

    Accepts:

    - ``None``: the empty set (all externals fixed at ``lambda_f``).
      This is the physics-observable convention
      ``⟨φ(t_f) · φ(t_f)⟩``.
    - ``"all"``: the full set ``ext_vars`` (time-integrated moment).
    - Iterable of names: used as-is, after validating that each
      name appears in ``ext_vars``.

    Raises ``ValueError`` on an unknown external name.
    """
    if integrate_over is None:
        return set()
    if isinstance(integrate_over, str):
        if integrate_over == "all":
            return set(ext_vars)
        raise ValueError(
            f"integrate_over must be None, 'all', or an iterable of "
            f"external-point names; got string {integrate_over!r}."
        )
    requested = set(integrate_over)
    unknown = requested - set(ext_vars)
    if unknown:
        raise ValueError(
            f"integrate_over references external points that don't "
            f"exist in this diagram: {sorted(unknown)}.  Known "
            f"externals: {ext_vars}."
        )
    return requested


def _select_C_batch(
    C_batch: np.ndarray,
    a: int | None,
    b: int | None,
) -> np.ndarray:
    """Select a per-sample C component from either diagonal or full batches."""
    C_arr = np.asarray(C_batch)
    if C_arr.ndim == 3:
        if a is not None and b is not None:
            return C_arr[:, a, b]
        return np.einsum("iaa->i", C_arr)
    if C_arr.ndim != 2:
        raise ValueError(
            f"C batch must have shape (n, N) or (n, N, N); got {C_arr.shape}."
        )
    if a is not None and b is not None:
        if a != b:
            return np.zeros(C_arr.shape[0], dtype=C_arr.dtype)
        return C_arr[:, a]
    return C_arr.sum(axis=1)


def _validate_gl_chunk_size(value):
    """Validate the optional GL batch bound without silently coercing it."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError("gl_chunk_size must be a positive integer or None.")
    if value <= 0:
        raise ValueError("gl_chunk_size must be a positive integer or None.")
    return int(value)

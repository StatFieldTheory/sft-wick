"""Evaluate one callable coupling at fixed leg positions and batched times."""

import numpy as np


def sample_coupling(name, fn, positions, times):
    """Return owned sample tensors with the scalar or vectorised leg contract."""
    count = times.shape[1]
    points = np.repeat(positions[:, None], count, axis=1)
    if getattr(fn, "vectorized", False):
        values = np.array(fn(points, times))
        if values.ndim == 0 or len(values) != count:
            raise ValueError(f"vectorized callable {name!r} returned shape {values.shape}; "
                             f"expected leading axis of length n_samples={count}.")
        return values
    first = np.asarray(fn(points[:, 0], times[:, 0]))
    values = np.empty((count,) + first.shape, dtype=first.dtype)
    values[0] = first
    for i in range(1, count):
        values[i] = np.asarray(fn(points[:, i], times[:, i]))
    return values

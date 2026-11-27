"""Sampling statistics for Sobol integration."""

import numpy as np


def _qmc_std_error(values: np.ndarray) -> float:
    """Standard error of the mean of ``values``, from 8 sub-batches, or one
    per sample below 8.  NaN for a single sample, which has no spread."""
    # Standard errors scale linearly with field units, but np.std squares
    # residuals. Use power-of-two units when that intermediate is unsafe.
    scale = float(np.max(np.abs(values)))
    _, exponent = np.frexp(scale)
    shift = int(exponent) if np.isfinite(scale) and abs(exponent) > 480 else 0
    if shift:
        with np.errstate(under="ignore"):
            values = np.ldexp(values, -shift)
    n_batches = min(8, len(values))
    size = len(values) // n_batches
    means = [np.mean(values[i * size : (i + 1) * size]) for i in range(n_batches)]
    error = np.std(means, ddof=1) / np.sqrt(n_batches)
    return float(np.ldexp(error, shift) if shift else error)

"""Causal, static diagonal response propagators."""

from __future__ import annotations

import numpy as np

from .native_protocol import capture_native_protocol


def _is_scalar_pair(t1, t2) -> bool:
    return np.ndim(t1) == 0 and np.ndim(t2) == 0


class _StaticIsoR:
    """Static (constant-gamma) iso-R: ``R(t1, t2) = exp(-gamma (t1 - t2))``
    for ``t1 >= t2`` else 0.

    Vectorised: two arrays of shape ``(n,)`` give an array of shape
    ``(n,)``, equal element by element to the scalar calls."""

    __slots__ = ("gamma",)
    vectorized = True

    def __init__(self, gamma: float):
        self.gamma = float(gamma)

    def __call__(self, t1, t2):
        if _is_scalar_pair(t1, t2):
            if t1 < t2:
                return 0.0
            return float(np.exp(-self.gamma * (t1 - t2)))
        t1, t2 = np.asarray(t1, dtype=float), np.asarray(t2, dtype=float)
        return np.where(t1 < t2, 0.0, np.exp(-self.gamma * (t1 - t2)))


class _StaticMatR:
    """Static diagonal R: ``R_{aa}(t1, t2) = exp(-gamma_a (t1 - t2))``.

    Vectorised: arrays of shape ``(n,)`` give shape ``(n, N, N)``."""

    __slots__ = ("gamma_arr", "_n")
    vectorized = True

    def __init__(self, gamma_arr: np.ndarray):
        self.gamma_arr = np.asarray(gamma_arr, dtype=float)
        self._n = self.gamma_arr.shape[0]

    def __call__(self, t1, t2):
        if _is_scalar_pair(t1, t2):
            if t1 < t2:
                return np.zeros((self._n, self._n))
            return np.diag(np.exp(-self.gamma_arr * (t1 - t2)))
        t1, t2 = np.asarray(t1, dtype=float), np.asarray(t2, dtype=float)
        diag = np.exp(-self.gamma_arr[None, :] * (t1 - t2)[:, None])
        diag[t1 < t2] = 0.0
        out = np.zeros(t1.shape + (self._n, self._n))
        idx = np.arange(self._n)
        out[:, idx, idx] = diag
        return out


_NATIVE_CALLABLE_PROTOCOL = capture_native_protocol(globals(), ("_StaticIsoR", "_StaticMatR"))

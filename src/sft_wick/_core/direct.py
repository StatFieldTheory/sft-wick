"""Direct static response and closed-form covariance for a prepared diagram."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .closed_forms import ClosedFormC
from .response import _StaticIsoR, _StaticMatR
from .spatial import _retarded


@dataclass(frozen=True)
class _DirectModel:
    R_time: _StaticIsoR | _StaticMatR
    t_min: float
    iso_R: bool
    diag_C: bool
    n_components: int


class ClosedFormPropagators:
    """Evaluate a closed-form covariance and its matching diagonal response.

    Equal decay rates admit a scalar response. A non-diagonal white-noise
    covariance retains its full matrix for component contraction.
    """

    _closed_form_only = True

    def __init__(self, covariance: ClosedFormC, *, iso_R: bool | None = None):
        rates = covariance.gamma
        equal_rates = bool(rates) and all(rate == rates[0] for rate in rates)
        if iso_R is None:
            iso_R = equal_rates
        if not rates or (iso_R and not equal_rates):
            raise ValueError("A scalar response requires equal component rates")
        response = _StaticIsoR(rates[0]) if iso_R else _StaticMatR(np.array(rates))
        white = np.asarray(covariance.sigma2)
        diagonal = covariance.sigma2 is None or np.array_equal(white, np.diag(np.diag(white)))
        self.model = _DirectModel(response, covariance.t_min, iso_R, diagonal, covariance.n_components)
        self.c_value_fn = covariance

    def C_value(self, n1, t1, n2, t2):
        return self.c_value_fn(n1, t1, n2, t2)

    def C_diagonal(self, n1, t1, n2, t2):
        return np.diag(self.C_value(n1, t1, n2, t2))

    def C_at_batch(self, t1, t2, *, x1, x2):
        matrix = self.c_value_fn(x1, t1, x2, t2)
        return matrix.diagonal(axis1=-2, axis2=-1) if self.model.diag_C else matrix

    def R_time(self, later, earlier):
        return self.model.R_time(later, earlier)

    def R_product(self, pairs, times):
        value = 1.0
        for left, right in pairs:
            later, earlier = times[left], times[right]
            if not _retarded(later, earlier):
                return 0.0
            value *= self.R_time(later, earlier)
        return value

    def _retarded_batch(self, later, earlier, shape):
        mask = _retarded(later, earlier)
        values = np.zeros((len(mask), *shape))
        if np.any(mask):
            values[mask] = self.R_time(later[mask], earlier[mask])
        return values

    def R_time_batch(self, later, earlier):
        return self._retarded_batch(later, earlier, ())

    def R_matrix_batch(self, later, earlier):
        n = self.c_value_fn.n_components
        return self._retarded_batch(later, earlier, (n, n))

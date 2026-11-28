"""Opt-in Gauss–Legendre rule for exponentially damped causal histories."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ._core.closed_forms import ClosedFormC
from ._core.response import _StaticIsoR, _StaticMatR

__all__ = ["RateGradedGL"]

# Keep the unwarped history when the distance to the finite-history boundary
# is comparable to the decay length. That boundary carries transient terms.
_MIN_GRADED_SPAN = 12.0
# A long bridge between fixed observations can have cancelling decay factors.
_MAX_PIN_SPAN = 1.0


@dataclass(frozen=True)
class RateGradedGL:
    """Use this as n_gauss with method='gauss_legendre' in the Python workflow.

    The node count is per dimension and per smooth integration piece. In a
    long moment history with static diagonal damping, map each conditional
    gap with rate min(gamma)/2. This is enabled for direct built-in
    exponential and Matérn-3/2 covariances, zero initial covariance, and
    closely spaced fixed physical pins. The same fixed GL node count is
    used outside the supported geometry and for short or undamped histories.
    An eligible damped moment requires a native static diagonal bare response.

    As with fixed GL, the node count controls resolution. Compare refinements
    where error control matters. The graded map does not truncate the past.
    Set a second node count explicitly for a refinement.
    """

    nodes: int

    def __post_init__(self):
        if (
            isinstance(self.nodes, (bool, np.bool_))
            or not isinstance(self.nodes, Integral)
            or self.nodes < 1
        ):
            raise ValueError("RateGradedGL nodes must be a positive integer")
        object.__setattr__(self, "nodes", int(self.nodes))

    def _decay(self, response, span, pin_span):
        if type(response) is _StaticIsoR:
            rates = np.array([response.gamma])
        elif type(response) is _StaticMatR:
            rates = response.gamma_arr
        else:
            raise ValueError("RateGradedGL requires a native static diagonal response")
        if not np.isfinite(rates).all():
            raise ValueError("RateGradedGL requires finite response rates")
        decay = 0.5 * float(np.min(rates))
        if decay * span >= _MIN_GRADED_SPAN and decay * pin_span <= _MAX_PIN_SPAN:
            return decay
        return None

    @staticmethod
    def _supported_covariance(cache):
        line = getattr(cache, "c_value_fn", None)
        return (
            getattr(cache, "_closed_form_only", False)
            and type(line) is ClosedFormC
            and line.temporal_kind in ("exponential", "matern32")
            and getattr(getattr(cache, "model", None), "c_initial", None) is None
        )

    @staticmethod
    def _anchored(spatial, pins):
        """Each integrated vertex must have a response path to a fixed pin."""
        parents = set(pins)
        while True:
            reachable = parents | {
                earlier for earlier, later in spatial.time_orderings if later in parents
            }
            if reachable == parents:
                return set(spatial.time_integration_vars) <= parents
            parents = reachable


def _exponential_gap(lo, hi, width, unit, *, decay):
    # Invert the CDF of exp(-decay * gap) on [0, width].
    mass = -np.expm1(-decay * np.maximum(width, 0.0))
    probability = (1.0 - unit) * mass
    clock = hi + np.log1p(-probability) / decay
    if np.any((width > 0) & ((clock <= lo) | (clock >= hi))):
        raise ValueError("RateGradedGL nodes coincide with physical interval "
                         "endpoints; rebase the clocks or use fixed GL.")
    return clock, (mass / decay) / (1.0 - probability)

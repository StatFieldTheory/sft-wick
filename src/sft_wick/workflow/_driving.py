"""Compile the additive driving field's cumulants by rank and time support.

The grouped fields on System are the execution plan. Keeping just that plan
also makes dataclasses.replace, caches and backends see identical inputs for
the two ways of specifying a model.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np

from . import specs as sp
from ._initial_state import InitialState


def zero_density_parameters():
    """Parameters of an exactly zero separable kernel for both input forms.

    Keep pure boundary and white drives on the analytic path. The two
    positive scales are immaterial because the amplitude vanishes.
    """
    return {"lam": 0.0, "sigma_t": 1.0}, {"sigma_x": 1.0}


@dataclass(frozen=True)
class Continuous:
    """One independent integration time per leg of the driving cumulant."""


@dataclass(frozen=True)
class EqualTime:
    """All legs share one integration time, as for temporal white noise."""


@dataclass(frozen=True)
class FixedTime:
    """All legs carry a unit point mass at ``time``, currently the lower boundary.

    The value at this time includes the full jump. Interior jumps require
    splitting the integration and interpolation domains and are rejected.
    """

    time: float

    def __post_init__(self):
        if (
            isinstance(self.time, bool) or not isinstance(self.time, Real)
            or not np.isfinite(float(self.time))
        ):
            raise ValueError("FixedTime requires a finite real time")


@dataclass(frozen=True)
class Cumulant:
    """One bare cumulant of the additive driving field, before MSR factors.

    For ``FixedTime(t_min)``, supply the spatially constant component tensor
    of rank ``order``, including a vector for the mean. For rank two in the
    bulk use a Kappa2 (Continuous) or additive Sigma2 (EqualTime) spec.
    Higher bulk ranks take a tensor or a NonLocalVertex-style callable.
    Only higher bulk ranks accept a vertex ``name``.
    """

    order: int
    kernel: Any
    support: Continuous | EqualTime | FixedTime = Continuous()
    name: str | None = None
    coupling_vectorized: bool = False

    def __post_init__(self):
        if (
            isinstance(self.order, bool) or not isinstance(self.order, (int, np.integer))
            or self.order < 1
        ):
            raise ValueError("cumulant order must be a positive integer")
        if not isinstance(self.support, (Continuous, EqualTime, FixedTime)):
            raise TypeError("support must be Continuous(), EqualTime() or FixedTime(t_min)")
        if self.kernel is None:
            raise ValueError("a cumulant requires a kernel")
        fixed = isinstance(self.support, FixedTime)
        if self.order == 1 and not fixed:
            raise ValueError("only FixedTime(t_min) supports a first cumulant")
        if self.name is not None and (
            fixed or self.order < 3 or not isinstance(self.name, str) or not self.name
        ):
            raise ValueError("name must be a nonempty string for a higher bulk cumulant")
        if not isinstance(self.coupling_vectorized, bool) or (
            self.coupling_vectorized and (fixed or self.order < 3 or not callable(self.kernel))
        ):
            raise ValueError("coupling_vectorized=True requires a higher bulk callable")
        if fixed or (self.order > 2 and not callable(self.kernel)):
            # Check Python lists before dtype promotion can turn True into 1.
            if isinstance(self.kernel, (list, tuple)) and any(
                isinstance(item, (bool, np.bool_)) for item in np.asarray(self.kernel, dtype=object).flat
            ):
                raise ValueError("a cumulant tensor cannot contain booleans")
            tensor = np.asarray(self.kernel)
            if (
                tensor.dtype.kind not in "iuf" or not np.all(np.isfinite(tensor))
                or tensor.ndim != self.order or not tensor.size or len(set(tensor.shape)) != 1
            ):
                raise ValueError(f"expected a finite real tensor of shape (N,)*{self.order}")
            if tensor.flags.writeable:
                tensor = tensor.copy()
                tensor.flags.writeable = False
            object.__setattr__(self, "kernel", tensor)


def _partition(cumulants, t_min):
    """Resolve support before building kernels. Shared by Python and YAML.

    The two integrated covariances retain their kernel specs (or YAML
    blocks) until their usual builders run. Fixed masses need no quadrature.
    """
    fixed = {}
    covariances = {}
    vertices = []
    for term in cumulants:
        if not isinstance(term, Cumulant):
            raise TypeError("expected a sequence of Cumulant objects")
        support, order = term.support, int(term.order)
        if isinstance(support, FixedTime):
            if support.time != t_min:
                raise ValueError("FixedTime must equal t_min; interior jumps are unsupported")
            if order in fixed:
                raise ValueError(f"duplicate fixed-time cumulant of order {order}")
            fixed[order] = term.kernel
        elif order == 2:
            slot = "sigma2" if isinstance(support, EqualTime) else "kappa2"
            if slot in covariances:
                raise ValueError(f"duplicate {slot} covariance")
            covariances[slot] = term.kernel
        else:
            equal = isinstance(support, EqualTime)
            vertices.append(dict(
                name=term.name or ("Q" if equal else "K") + str(order),
                order=order, coupling=term.kernel, equal_time=equal,
                coupling_vectorized=term.coupling_vectorized,
            ))
    initial = None
    if fixed:
        initial = InitialState(
            mean=fixed.get(1), covariance=fixed.get(2),
            cumulants=tuple(k for m, k in fixed.items() if m >= 3),
        )
    return covariances, initial, vertices


def compile_drive(cumulants, t_min):
    """Build the canonical Gaussian terms, boundary tensors and interactions."""
    noise, initial, vertices = _partition(cumulants, t_min)
    if "kappa2" not in noise:
        temporal, spatial = zero_density_parameters()
        noise["kappa2"] = sp.SeparableTranslation(
            sp.ExponentialTemporal(**temporal), sp.ExponentialSpatial(**spatial)
        )
    if not isinstance(noise["kappa2"], sp.Kappa2):
        raise TypeError("a continuous second cumulant needs a Kappa2 kernel")
    if "sigma2" in noise and (
        not isinstance(noise["sigma2"], sp.Sigma2)
        or isinstance(noise["sigma2"], sp.MultiplicativeImpulse)
    ):
        raise TypeError("an equal-time second cumulant needs an additive Sigma2 kernel")
    return sp.GaussianNoise(**noise), initial, tuple(sp.NonLocalVertex(**v) for v in vertices)

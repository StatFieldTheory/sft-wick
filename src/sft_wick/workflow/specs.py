"""Physical specification objects for the high-level ``System`` API.

Each object is a frozen dataclass that cleanly separates **what** the
user wants to express (linear operator, interaction vertices, noise
covariance) from **how** it is lowered to the raw package primitives
(``PropagatorModel``, ``Field``, ``Vertex``, ``Action``,
``PropagatorCache.precompute_C_table_*``).

Design choices:

- **Discriminated union via subclasses**: e.g. ``LinearOp`` has
  ``DiagonalA``, ``ExplicitR``, ... subclasses.  Each subclass knows
  how to lower itself to a raw callable via ``build_R_callable()``.
- **Escape hatches everywhere**: any object can be bypassed by
  supplying a raw callable (``ExplicitR``, ``GeneralKappa2``, etc.).
- **Everything immutable**: frozen dataclasses, safe to share between
  parallel workers and to hash for caching.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from inspect import getattr_static
from numbers import Real
from sys import float_info
from types import MethodType
from typing import Any, Callable

import numpy as np

from .._contraction_admission import DEFAULT_CONTRACTION_MAX_BYTES
from .._core.response import (
    _StaticIsoR as _StaticIsoR,
    _StaticMatR as _StaticMatR,
    _is_scalar_pair as _is_scalar_pair,
)
from .._util import require_bool
from ..evaluate import _separation, _table_slack
from ..expressions import i_power
from ..vertices import validate_leg_symmetry

from ._messages import shown
from ._tabulated_covariance import TabulatedC as TabulatedC
from ._native_protocol import capture_native_protocol as _capture_native_protocol


# =========================================================================
# Field
# =========================================================================


@dataclass(frozen=True)
class FieldSpec:
    """Specification of the physical field ``φ`` of the theory.

    The response field ``ψ`` is auto-generated under the hood and
    shares ``n_components``; users should never need to reference it
    explicitly.

    Args:
        name: Physical field name (e.g. ``"phi"``).  Used only for
            symbolic rendering and as a convention.  It may not be
            ``"psi"``, the response field's name.
        n_components: Number of field components N.  Use ``1`` for a
            scalar theory.
    """

    name: str = "phi"
    n_components: int = 1

    def __post_init__(self) -> None:
        if self.name == self.response_name:
            raise ValueError(
                f"FieldSpec: the physical field may not be named "
                f"{shown(self.response_name)}, the name of the response field; "
                f"the two fields would share one name, and an observable "
                f"could not say which of them it means."
            )

    @property
    def response_name(self) -> str:
        """The conventional response-field name (``"psi"``)."""
        return "psi"


# =========================================================================
# Module-level callable wrappers
# =========================================================================
#
# Concrete R / kappa^2 / sigma^2 / coupling callables are defined as
# module-level classes (not closures inside ``build_*`` methods) so that
# the resulting objects can be serialised with the standard protocol.
# This is required for:
#
# 1. ``Propagators.cache_path``: ``joblib.dump`` uses the standard
#    serialisation protocol and cannot persist local functions or
#    closures defined inside another function body.
# 2. ``loky`` (joblib's parallel backend) when distributing tasks across
#    worker processes.  cloudpickle is more forgiving, but module-level
#    classes work everywhere.
#
# Each class stores its parameters as instance attributes and implements
# ``__call__`` with the same signature the closure version had.


def _flag(value: Any, name: str, where: str) -> bool:
    """A flag: a bool, or 0 or 1, as a config file writes one.  Anything else
    is refused: ``'false'`` is truthy, and was read as on."""
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        value = bool(value)
    return require_bool(value, name, where)


def _require_width(owner: Any, name: str) -> None:
    """Refuse a kernel width that is not positive: a negative one gives a
    kernel growing with the separation, and zero ends in a division by it."""
    value = getattr(owner, name)
    if not float(value) > 0.0:
        raise ValueError(
            f"{name} must be positive; got {shown(value)} in "
            f"{type(owner).__name__}."
        )




def _owned(value):
    """``value``, copied when it is an array.

    The separable κ² wrappers keep the temporal factor while they call the
    spatial or angular kernel, and two user kernels may fill and return one
    shared buffer.  Floats, which every built-in kernel returns, pass
    unchanged.
    """
    return value.copy() if isinstance(value, np.ndarray) else value






def _rates_agree(rates: np.ndarray, reference: np.ndarray) -> bool:
    """Only identical finite rates define one response for every component."""
    return bool(np.all(np.isfinite(rates)) and np.all(rates == reference))


def _real_rate(rate: Any) -> Any:
    """A static rate with an exact ratio. Other real scalars are read through float."""
    try:
        if hasattr(rate, "as_integer_ratio") or (np.isrealobj(rate) and float(rate) == rate):
            return rate if hasattr(rate, "as_integer_ratio") else float(rate)
    except (TypeError, ValueError):
        pass
    raise TypeError("static damping rates must be real numbers that equal a float64")


def _msr_factor(m: int) -> complex:
    """``-(i^m) / m!``, the factor of a vertex with ``m`` ψ legs.  It is real
    for even ``m``, and an exact quarter turn at every ``m``."""
    return -i_power(m) / math.factorial(m)


def _spline_range(spline) -> tuple[float, float]:
    """The ``(first, last)`` time of a cumulative-rate spline, read from its
    breakpoints, so that a wrapper pickled earlier has them too."""
    return float(spline.x[0]), float(spline.x[-1])


def _refuse_past_spline(spline, t1, t2, causal=True) -> None:
    """Raise if a causal ``R(t1, t2)`` reads outside a cumulative-rate spline.

    A causal pair has ``t2 <= t1``, so only ``t1`` can pass the end and only
    ``t2`` the start.  An acausal pair is 0 whatever the spline says.  A value
    within rounding of an end is read at that end.

    Raises:
        ValueError: naming the first such time.
    """
    lo, hi = _spline_range(spline)
    slack = _table_slack(lo, hi)
    late = (t1 > hi + slack) & causal
    if np.any(late):
        t = float(np.broadcast_to(t1, np.shape(late))[late].flat[0])
        raise ValueError(
            f"R lookup at t={t} is past the cumulative-rate spline, which "
            f"ends at t_max_cache={hi}, and would be extrapolated.  Raise "
            f"t_max_cache (and n_grid_cache with it)."
        )
    early = (t2 < lo - slack) & causal
    if np.any(early):
        t = float(np.broadcast_to(t2, np.shape(early))[early].flat[0])
        raise ValueError(
            f"R lookup at t={t} is below the cumulative-rate spline, which "
            f"starts at t_min_cache={lo}, and would be extrapolated.  Use "
            f"times at or after the system's t_min."
        )


class _TimeDepIsoR:
    """Time-dependent iso-R: ``R(t1, t2) = exp(-(Gamma(t1) - Gamma(t2)))``
    using a ``CubicSpline`` for the cumulative integral Gamma.

    Vectorised: arrays of shape ``(n,)`` give shape ``(n,)``.  A causal read
    outside the spline raises ``ValueError``."""

    __slots__ = ("gamma_spline",)
    vectorized = True

    def __init__(self, gamma_spline):
        self.gamma_spline = gamma_spline

    @property
    def time_range(self) -> tuple[float, float]:
        return _spline_range(self.gamma_spline)

    def __call__(self, t1, t2):
        if _is_scalar_pair(t1, t2):
            if t1 < t2:
                return 0.0
            ends = self.gamma_spline.x
            if not ends[0] <= t2 <= t1 <= ends[-1]:  # the check costs more
                _refuse_past_spline(self.gamma_spline, t1, t2)
            return float(np.exp(-(self.gamma_spline(t1)
                                  - self.gamma_spline(t2))))
        t1, t2 = np.asarray(t1, dtype=float), np.asarray(t2, dtype=float)
        _refuse_past_spline(self.gamma_spline, t1, t2, ~(t1 < t2))
        return np.where(t1 < t2, 0.0,
                        np.exp(-(self.gamma_spline(t1)
                                 - self.gamma_spline(t2))))


class _TimeDepMatR:
    """Time-dependent diagonal R from per-component cumulative-Gamma splines.

    Vectorised: arrays of shape ``(n,)`` give shape ``(n, N, N)``.  A causal
    read outside the splines, which share a grid, raises ``ValueError``."""

    __slots__ = ("splines", "_n")
    vectorized = True

    def __init__(self, splines):
        self.splines = list(splines)
        self._n = len(self.splines)

    @property
    def time_range(self) -> tuple[float, float]:
        return _spline_range(self.splines[0])

    def __call__(self, t1, t2):
        if _is_scalar_pair(t1, t2):
            if t1 < t2:
                return np.zeros((self._n, self._n))
            ends = self.splines[0].x
            if not ends[0] <= t2 <= t1 <= ends[-1]:  # the check costs more
                _refuse_past_spline(self.splines[0], t1, t2)
            diag = np.array([
                np.exp(-(s(t1) - s(t2))) for s in self.splines
            ])
            return np.diag(diag)
        t1, t2 = np.asarray(t1, dtype=float), np.asarray(t2, dtype=float)
        out = np.zeros(t1.shape + (self._n, self._n))
        causal = ~(t1 < t2)
        _refuse_past_spline(self.splines[0], t1, t2, causal)
        for a, s in enumerate(self.splines):
            out[:, a, a] = np.where(causal, np.exp(-(s(t1) - s(t2))), 0.0)
        return out


class _VectorizedR:
    """A user ``R_time`` declared vectorised through
    ``ExplicitR(vectorized=True)``.  Wraps the callable so the flag is not
    set on the user's own object."""

    __slots__ = ("fn", "__weakref__")
    vectorized = True

    def __init__(self, fn: Callable):
        self.fn = fn

    def __call__(self, t1, t2):
        return self.fn(t1, t2)


@dataclass(frozen=True, eq=False)
class _NamespaceCallback:
    fn: Callable
    namespace: Any

    def __call__(self, *args, **kwargs):
        return self.fn(*args, xp=np if self.namespace is None else self.namespace, **kwargs)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "fn"), name)


def _bind_namespace(fn, xp=np):
    """Bind only callbacks with an explicit, plain array-namespace marker."""
    marked = fn.__func__ if type(fn) is MethodType else fn
    if getattr_static(marked, "sft_wick_xp", None) is True:
        return _NamespaceCallback(fn, None if xp is np else xp)
    if xp is not np:
        raise TypeError("callback must declare sft_wick_xp=True to bind an array namespace")
    return fn


class _LogCubicResponse:
    """Scalar retarded response from a positive log-cubic amplitude."""

    __slots__ = ("_first", "_last", "_upper", "_slope", "_scaled_slope", "_spline")
    vectorized = True

    def __init__(self, grid, values):
        from scipy.interpolate import CubicSpline

        self._first = float(grid[0])
        self._last = float(grid[-1])
        self._upper = self._last * (1.0 + 1e-12)
        first_value = float(values[0])
        self._slope = first_value / self._first
        self._scaled_slope = None
        if not float_info.min <= self._slope < math.inf:
            value_fraction, value_exponent = math.frexp(first_value)
            time_fraction, time_exponent = math.frexp(self._first)
            self._scaled_slope = (
                value_fraction / time_fraction, value_exponent - time_exponent,
            )
        self._spline = CubicSpline(np.log(grid), np.log(values))

    def _front_amplitude(self, time):
        if self._scaled_slope is None:
            return self._slope * time
        # An unrepresentable slope can give a representable product.
        slope_fraction, slope_exponent = self._scaled_slope
        time_fraction, time_exponent = np.frexp(time)
        return np.ldexp(slope_fraction * time_fraction, slope_exponent + time_exponent)

    def _amplitude(self, time):
        if np.ndim(time) == 0:
            if not 0.0 < time <= self._upper or not math.isfinite(time):
                raise ValueError(f"TabulatedR time must lie in (0, {self._last:.6g}]")
            if time < self._first:
                value = float(self._front_amplitude(time))
            else:
                value = float(np.exp(self._spline(np.log(min(time, self._last)))))
            if not float_info.min <= value < math.inf:
                raise ValueError("TabulatedR amplitude is outside the normal float64 range")
            return value

        if np.any(~np.isfinite(time) | (time <= 0) | (time > self._upper)):
            raise ValueError(f"TabulatedR time must lie in (0, {self._last:.6g}]")
        front = time < self._first
        values = np.exp(self._spline(np.log(np.clip(time, self._first, self._last))))
        values[front] = self._front_amplitude(time[front])
        if np.any(~np.isfinite(values) | (values < float_info.min)):
            raise ValueError("TabulatedR amplitude is outside the normal float64 range")
        return values

    def _ratios(self, t, s):
        # Two points in the linear continuation share the same slope. If
        # their amplitudes would lose precision, cancel it before rounding.
        front = (s > 0) & (t < self._first)
        cancel_slope = np.zeros(t.shape, dtype=bool)
        cancel_slope[front] = self._front_amplitude(s[front]) < float_info.min
        ratio = np.empty_like(t)
        ratio[cancel_slope] = s[cancel_slope] / t[cancel_slope]
        direct = ~cancel_slope
        ratio[direct] = self._amplitude(s[direct]) / self._amplitude(t[direct])
        return ratio

    def __call__(self, t, s):
        late, early = np.asarray(t), np.asarray(s)
        if late.dtype.kind not in "iuf" or early.dtype.kind not in "iuf":
            raise ValueError("TabulatedR times must contain real numbers")
        if late.ndim == early.ndim == 0:
            t, s = float(late), float(early)
            if not t > s:
                return 0.0
            with np.errstate(over="ignore", under="ignore"):
                if 0.0 < s < t < self._first and self._front_amplitude(s) < float_info.min:
                    ratio = s / t
                else:
                    ratio = self._amplitude(s) / self._amplitude(t)
            try:
                value = ratio ** 2
            except OverflowError as error:
                raise ValueError("TabulatedR response exceeds the float64 range") from error
            if not math.isfinite(value):
                raise ValueError("TabulatedR response exceeds the float64 range")
            return value

        with np.errstate(over="ignore", under="ignore"):
            late, early = np.broadcast_arrays(
                late.astype(float, copy=False), early.astype(float, copy=False),
            )
        result = np.zeros(late.shape)
        causal = late > early
        if np.any(causal):
            with np.errstate(over="ignore", under="ignore"):
                ratio = self._ratios(late[causal], early[causal])
                # The array exponent keeps NumPy on the pow path, matching
                # the scalar rounding instead of optimizing to multiplication.
                values = np.power(ratio, np.full(ratio.shape, 2.0))
            if np.any(~np.isfinite(values)):
                raise ValueError("TabulatedR response exceeds the float64 range")
            result[causal] = values
        return result


class _SeparableTranslationKappa2:
    """``kappa^2(n1, t1, n2, t2) = kappa_t(t1-t2) * kappa_x(||n1-n2||) * I_N``
    for ``SeparableTranslation``.

    Accepts ``n1, n2`` as scalars (d=1) or arbitrary-dimensional
    numpy arrays; the spatial separation is the Euclidean norm of
    the difference. Matches what users intuitively expect when
    passing R^d position vectors (e.g. R^3 large-scale-structure
    coordinates).
    """

    __slots__ = ("temporal", "spatial", "_n")

    def __init__(self, temporal: Callable, spatial: Callable, n_components: int):
        self.temporal = temporal
        self.spatial = spatial
        self._n = int(n_components)

    #: ``κ²(1, 2) = κ_t(t1 − t2) · κ_x(r)``; the L0 lazy cache uses this to
    #: build one temporal table and scale it by ``κ_x(r)`` per separation.
    separable_translation: bool = True
    #: Positions change this kernel by a factor: one rule of C holds at all.
    _time_shape_is_shared: bool = True

    @property
    def symmetric_in_time(self) -> bool:
        """Whether ``κ_t(Δt) = κ_t(−Δt)`` is guaranteed (built-in kernels only)."""
        return bool(getattr(self.temporal, "is_even", False))

    @property
    def has_diagonal_cusp(self):
        """``True`` / ``False`` for the built-in temporal kernels, ``None``
        (unknown, probe numerically) for a custom one."""
        return getattr(self.temporal, "has_diagonal_cusp", None)

    def spatial_factor(self, r: float) -> float:
        return float(self.spatial(float(r)))

    def __call__(self, n1, t1, n2, t2):
        kt = _owned(self.temporal(t1 - t2))
        return kt * self.spatial(_separation(n1, n2)) * np.eye(self._n)


class _SeparableRotationKappa2:
    """``kappa^2(n1, t1, n2, t2) = kappa_t(t1-t2) * kappa_Omega(cos theta) * I_N``
    for ``SeparableRotation``."""

    __slots__ = ("temporal", "angular", "_n")

    #: Positions change this kernel by a factor: one rule of C holds at all.
    _time_shape_is_shared: bool = True

    def __init__(self, temporal: Callable, angular: Callable, n_components: int):
        self.temporal = temporal
        self.angular = angular
        self._n = int(n_components)

    @property
    def symmetric_in_time(self) -> bool:
        return bool(getattr(self.temporal, "is_even", False))

    @property
    def has_diagonal_cusp(self):
        return getattr(self.temporal, "has_diagonal_cusp", None)

    def __call__(self, n1, t1, n2, t2):
        from sft_wick.evaluate import _rotation_cos
        cos_val = _rotation_cos(n1, n2)
        kt = _owned(self.temporal(t1 - t2))
        return kt * self.angular(cos_val) * np.eye(self._n)


class _ConstantImpulseIso:
    """Time- and position-independent isotropic white-noise sigma^2."""

    __slots__ = ("amp", "_n")
    is_symmetric = True

    def __init__(self, amplitude: float, n_components: int):
        self.amp = float(amplitude)
        self._n = int(n_components)

    def __call__(self, n1, t, n2):  # noqa: ARG002
        return self.amp * np.eye(self._n)


class _ConstantImpulseMat:
    """Time- and position-independent matrix-valued white-noise sigma^2,
    symmetric by :class:`ConstantImpulse`."""

    __slots__ = ("mat",)
    is_symmetric = True

    def __init__(self, matrix: np.ndarray):
        self.mat = np.asarray(matrix)

    def __call__(self, n1, t, n2):  # noqa: ARG002
        return self.mat


class _MSRWrappedCoupling:
    """Wraps a user-supplied callable coupling so it returns
    ``factor * np.asarray(bare(*args, **kwargs))``.

    Replaces the ``_wrapped`` closure that
    :attr:`NonLocalVertex.msr_coupling` used to return.  A closure
    cannot be persisted via the standard serialisation protocol; a
    module-level class with explicit attributes can.

    The ``vectorized`` attribute is the channel through which
    :class:`NonLocalVertex(coupling_vectorized=True)` reaches
    :class:`~sft_wick.evaluate.DynamicCouplingPromise.evaluate_at_batch`,
    which dispatches between the per-sample and batched call
    contracts.
    """

    __slots__ = ("factor", "bare", "__wrapped__", "vectorized")

    def __init__(self, factor, bare: Callable, vectorized: bool = False):
        self.factor = factor
        self.bare = bare
        # Mirror the ``__wrapped__`` attribute the closure version
        # set, so any introspection (e.g. ``inspect.unwrap``) keeps
        # working.
        self.__wrapped__ = bare
        self.vectorized = bool(vectorized)

    def __call__(self, *args, **kwargs):
        return self.factor * np.asarray(self.bare(*args, **kwargs))


def _real_vertex_tensor(value: Any, where: str) -> np.ndarray:
    try:
        array = np.asarray(value)
        if array.dtype.kind in "fiu":
            with np.errstate(over="ignore"):
                array = np.asarray(array, dtype=float)
            if np.all(np.isfinite(array)):
                return array
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError(f"{where}: coupling must be a tensor of finite real numbers.")


class _VertexTensorCoupling(_MSRWrappedCoupling):
    """Sample a bare vertex coupling and check its axes before contraction."""

    __slots__ = ("where", "rank", "n_components")

    def __init__(self, spec, n_components: int | None):
        super().__init__(spec.msr_factor, spec.coupling, spec.coupling_vectorized)
        self.where = f"{type(spec).__name__}(name={shown(spec.name)})"
        self.rank = spec.n_legs
        self.n_components = n_components

    def __call__(self, positions, times):
        array = _real_vertex_tensor(self.bare(positions, times), self.where)
        batch = (np.shape(times)[-1],) if self.vectorized else ()
        n = self.n_components
        if n is None and array.ndim == len(batch) + self.rank:
            n = array.shape[-1]
        if not n or array.shape != batch + (n,) * self.rank:
            wanted = (
                f"{batch + (n,) * self.rank}" if n is not None
                else f"{batch} followed by {self.rank} equal component axes"
            )
            raise ValueError(
                f"{self.where}: callable coupling returned shape {array.shape}; "
                f"expected {wanted}."
            )
        return self.factor * array


# =========================================================================
# Linear operator (defines R-propagator)
# =========================================================================


@dataclass(frozen=True)
class LinearOp:
    """Base class.  Do not instantiate; see subclasses."""

    def build_R_callable(self) -> Callable:
        """Return an ``R_time(t1, t2) -> float | (N, N)`` callable
        suitable for ``PropagatorModel.R_time``."""
        raise NotImplementedError

    @property
    def is_iso_R(self) -> bool:
        """True when R is scalar (no component structure)."""
        raise NotImplementedError


@dataclass(frozen=True)
class DiagonalA(LinearOp):
    """Diagonal linear operator ``A_{ab} = −γ_a δ_{ab}``.

    **Static** (constant decay rates):
        Pass a scalar or 0-D array for one common rate, or a length-N sequence.
        Pointwise response and covariance require exactly representable binary64 rates.

        ``R_{aa}(t_1, t_2) = Θ(t_1 - t_2) · exp(-γ_a (t_1 - t_2))``

    **Time-dependent** (callable):
        ``gamma`` is a callable ``γ(t) -> np.ndarray(shape=(N,))``
        returning the per-component instantaneous decay rate.  In
        this case the wrapper interpolates ``γ_a`` on a time grid by a
        cubic spline, takes ``Γ_a(t) = ∫_{t_min_cache}^t γ_a(τ) dτ`` as
        the exact integral of that spline, and evaluates R via::

            R_{aa}(t_1, t_2) = Θ(t_1 - t_2) · exp(-(Γ_a(t_1) − Γ_a(t_2)))

        ``Γ`` is accurate to ``O(h⁴)`` in the node spacing
        ``h = (t_max_cache − t_min_cache) / (n_grid_cache − 1)``: for
        ``γ(t) = 1 + 0.5 sin t`` at the default grid (``h = 0.50``) R is
        4e-4 off, at ``h = 0.12`` 1e-6.  The build costs
        ``n_grid_cache`` calls to ``γ(t)``.  For the
        full-matrix (non-diagonal) time-dependent case, which
        requires a time-ordered matrix exponential, use
        :class:`ExplicitR` with your own R callable.

    Args:
        gamma: Static rate, sequence of rates or callable ``γ(t) -> array(N)``.
        t_max_cache: Upper bound of the Γ-spline grid, **only used
            in the callable case**.  Beyond it the spline would
            extrapolate, so :meth:`System.propagators` refuses a
            ``t_max`` above it and R refuses a causal read past either
            end of the grid; see :ref:`table-limits`.
        n_grid_cache: Number of grid points for the Γ-spline build.
        t_min_cache: Lower bound of the Γ-spline grid (callable case
            only).  :class:`System` extends the grid down to its own
            ``t_min`` when that is lower, so this needs setting only
            when the operator is used on its own.

    Identical component rates lower to one scalar R. Distinct rates give
    a matrix R. For a callable ``gamma``, R is a scalar
    only if every component equals component 0 at every time
    of the spline grid.  Up to 0.4.2
    only ``t = 0`` and ``t = 1`` were compared, and a rate whose
    components agreed there got component 0's rate for every component.
    """

    gamma: Any
    t_max_cache: float = 100.0
    n_grid_cache: int = 200
    t_min_cache: float = 0.0

    def __post_init__(self) -> None:
        if callable(self.gamma) and not self.t_max_cache > self.t_min_cache:
            raise ValueError(
                f"DiagonalA: t_max_cache ({self.t_max_cache}) must exceed "
                f"t_min_cache ({self.t_min_cache})."
            )

    def build_R_callable(self) -> Callable:
        if callable(self.gamma):
            return self._build_time_dependent_R()
        return self._build_static_R()

    def _float_rates(self) -> np.ndarray:
        """Static rates supported by the binary64 pointwise propagator."""
        rates = self._static_rates()
        values = np.asarray(rates, dtype=float)
        for supplied, value in zip(rates, values):
            try:
                ratio = supplied.as_integer_ratio()
            except (ValueError, OverflowError):
                continue  # Non-finite input remains subject to the existing domain checks.
            if not np.isfinite(value) or ratio != value.as_integer_ratio():
                raise ValueError("static damping rates in pointwise R/C must be exactly "
                                 "representable in float64; rescale the model or supply a custom response")
        return values

    def _build_static_R(self) -> Callable:
        gamma_arr = self._float_rates()
        if self.is_iso_R:
            return _StaticIsoR(gamma=float(gamma_arr[0]))
        return _StaticMatR(gamma_arr=gamma_arr)

    @cached_property
    def _gamma_grid(self) -> tuple[np.ndarray, np.ndarray]:
        """``(t_grid, gamma_vals)`` for a callable ``gamma``: the spline
        grid on ``[t_min_cache, t_max_cache]`` and ``gamma`` on it, shape
        ``(n_grid_cache, N)``.  Computed once per instance; the spline and
        :attr:`is_iso_R` both read it."""
        t_grid = np.linspace(self.t_min_cache, self.t_max_cache,
                             self.n_grid_cache)
        # ``np.array`` copies: the list keeps every value until the stack,
        # and a rate may fill and return one buffer.
        gamma_vals = np.array([
            np.atleast_1d(np.array(self.gamma(t), dtype=float))
            for t in t_grid
        ])
        return t_grid, gamma_vals

    def _build_time_dependent_R(self) -> Callable:
        """Pre-compute Γ_a(t) spline, return fast O(1)-per-query R."""
        from scipy.interpolate import CubicSpline

        t_grid, gamma_vals = self._gamma_grid
        # Γ_a(t) = ∫_{t_min_cache}^t γ_a(τ) dτ per component, as the exact
        # integral of the cubic-spline interpolant of γ_a: a piecewise
        # quartic, O(h⁴).  It used to be the cumulative trapezoid rule,
        # O(h²): 2.0e-2 relative error in R at the default spacing 0.50 for
        # a rate varying on a unit time scale.  R reads only differences
        # Γ(t1) − Γ(t2), so the origin of Γ does not matter.
        splines = [
            CubicSpline(t_grid, gamma_vals[:, a], extrapolate=True)
            .antiderivative()
            for a in range(gamma_vals.shape[1])
        ]

        if self._iso_from_grid(gamma_vals):
            return _TimeDepIsoR(gamma_spline=splines[0])
        return _TimeDepMatR(splines=splines)

    @property
    def is_iso_R(self) -> bool:
        if callable(self.gamma):
            return self._iso_from_grid(self._gamma_grid[1])
        return self._iso_from_array(self._static_rates())

    @staticmethod
    def _iso_from_array(rates) -> bool:
        if len(rates) == 1:
            return True
        try:
            return len({r.as_integer_ratio() for r in rates}) == 1
        except (ValueError, OverflowError):
            return False  # NaN and infinity cannot define identical finite rates.

    def _static_rates(self):
        """Read each supplied scalar before NumPy chooses a common numeric dtype."""
        return tuple(_real_rate(np.asarray(r).item()) for r in np.atleast_1d(np.asarray(self.gamma, dtype=object)))

    @staticmethod
    def _iso_from_grid(gamma_vals: np.ndarray) -> bool:
        """True iff every finite component equals component 0 at every grid time."""
        return gamma_vals.shape[1] == 1 or _rates_agree(
            gamma_vals, gamma_vals[:, :1]
        )


@dataclass(frozen=True)
class ExplicitR(LinearOp):
    """Escape hatch: user provides R directly, bypassing A.

    Args:
        R_time: ``(t1, t2) -> float | (N, N)`` callable.  It need not
            vanish for ``t1 < t2``: the integrators apply Θ, as
            :class:`~sft_wick.evaluate.PropagatorModel` states.
        iso_R: True if the callable returns a scalar, False if matrix.
        vectorized: True if ``R_time`` also accepts two arrays of equal
            shape ``(n,)`` and returns shape ``(n,)`` (``iso_R``) or
            ``(n, N, N)``.  The batched integrators then call it once per
            batch of causal time pairs instead of once per distinct pair.
            It must still accept two floats: the C quadrature and the
            scalar integrators call it that way.
    """

    R_time: Callable
    iso_R: bool = True
    vectorized: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "iso_R", _flag(self.iso_R, "iso_R", "ExplicitR")
        )
        if not isinstance(self.vectorized, (bool, np.bool_)):
            raise TypeError(
                f"ExplicitR.vectorized must be a bool; got "
                f"{type(self.vectorized).__name__} {shown(self.vectorized)}."
            )

    def build_R_callable(self, *, xp=np) -> Callable:
        fn = _bind_namespace(self.R_time, xp)
        if self.vectorized:
            return _VectorizedR(fn)
        return fn

    @property
    def is_iso_R(self) -> bool:
        return self.iso_R


@dataclass(frozen=True, init=False)
class TabulatedR(LinearOp):
    """Scalar response :math:`R(t,s)=[D(s)/D(t)]^2` for ``t > s``, else zero.

    ``t_grid`` and ``values`` tabulate a positive amplitude D on at least
    four positive, increasing time nodes. ``method="log_cubic"`` uses a
    not-a-knot cubic spline of ``log(D)`` against ``log(time)``. In front of
    the first node D continues linearly from zero. At the upper boundary,
    queries up to ``t_grid[-1] * (1 + 1e-12)`` use the last node. Other
    causal queries outside this positive time domain raise ``ValueError``.
    The ratio uses normal float64 amplitudes. In the linear continuation,
    if both times are before the first node, the shared slope can cancel
    before rounding. The response must remain finite.

    The specification owns an immutable binary64 snapshot. ``digest``
    identifies that snapshot and the interpolation convention. The lowered
    NumPy callable accepts two real scalar times or broadcastable arrays
    and evaluates them in float64.
    """

    _grid_bytes: bytes = field(repr=False)
    _value_bytes: bytes = field(repr=False)
    method: str

    def __init__(self, t_grid, values, method="log_cubic"):
        if type(method) is not str or method != "log_cubic":
            raise ValueError("TabulatedR method must be 'log_cubic'")
        coordinates, amplitudes = np.asarray(t_grid), np.asarray(values)
        if coordinates.dtype.kind not in "iuf" or amplitudes.dtype.kind not in "iuf":
            raise ValueError("TabulatedR t_grid and values must contain real numbers")
        with np.errstate(over="ignore", under="ignore"):
            grid = np.array(coordinates, dtype="<f8")
            data = np.array(amplitudes, dtype="<f8")
        if (
            grid.ndim != 1
            or grid.size < 4
            or not np.all(np.isfinite(grid) & (grid > 0))
            or not np.all(np.diff(np.log(grid)) > 0)
        ):
            raise ValueError("TabulatedR t_grid needs at least four positive nodes increasing in log time")
        if data.shape != grid.shape or not np.all(np.isfinite(data) & (data > 0)):
            raise ValueError("TabulatedR values must be finite, positive and match t_grid")
        object.__setattr__(self, "_grid_bytes", grid.tobytes())
        object.__setattr__(self, "_value_bytes", data.tobytes())
        object.__setattr__(self, "method", method)

    @property
    def t_grid(self) -> np.ndarray:
        """Read-only view of the stored time nodes."""
        return np.frombuffer(self._grid_bytes, dtype="<f8")

    @property
    def values(self) -> np.ndarray:
        """Read-only view of the stored amplitude values."""
        return np.frombuffer(self._value_bytes, dtype="<f8")

    @staticmethod
    def _content_digest(method: str, grid: bytes, values: bytes) -> str:
        from hashlib import sha256

        digest = sha256(b"sft-wick-tabulated-r-v1\0")
        digest.update(method.encode("ascii") + b"\0")
        digest.update(len(grid).to_bytes(8, "little"))
        digest.update(grid)
        digest.update(values)
        return digest.hexdigest()

    @property
    def digest(self) -> str:
        """SHA-256 identity of the tabulation and its interpolation rule."""
        return self._content_digest(self.method, self._grid_bytes, self._value_bytes)

    def build_R_callable(self) -> Callable:
        return _LogCubicResponse(self.t_grid, self.values)

    @property
    def is_iso_R(self) -> bool:
        return True


# =========================================================================
# Temporal / spatial / angular kernel helpers
# =========================================================================


@dataclass(frozen=True)
class ExponentialTemporal:
    """``κ²_t(Δt) = λ · exp(−|Δt|/σ_t)`` (OU kernel)."""

    lam: float
    sigma_t: float
    #: Even in ``Δt``, which lets the propagator-table builders fill the
    #: ``(t1, t2)`` grid from its upper triangle.
    is_even: bool = True
    #: ``|Δt|`` gives a derivative jump at ``Δt = 0``; the dblquad path
    #: splits the integration rectangle there.
    has_diagonal_cusp: bool = True

    def __post_init__(self) -> None:
        _require_width(self, "sigma_t")
        if not np.isfinite(1.0 / float(self.sigma_t)):
            raise ValueError(
                f"sigma_t must have a finite reciprocal, the rate of the "
                f"closed form of C; got {shown(self.sigma_t)} in "
                f"{type(self).__name__}.  For a kernel this narrow use white "
                f"noise, sigma2."
            )

    def __call__(self, dt: float) -> float:
        return self.lam * float(np.exp(-abs(dt) / self.sigma_t))


@dataclass(frozen=True)
class GaussianTemporal:
    """``κ²_t(Δt) = λ · exp(−Δt² / (2 σ_t²))`` (Gaussian kernel).

    Declares no cusp, so a table built from it is not split on the diagonal.
    At ``σ_t`` well below the node spacing of ``gauss_legendre`` the moment
    converges algebraically: at order 2, ``T = 3``, 6e-3 at ``n_gauss = 8``
    and ``σ_t = 0.05``, 1e-2 at ``σ_t = 0.003``, with no warning.  Raise
    ``n_gauss``, or use ``qmc_vectorized`` (5e-6 at ``σ_t = 0.05``).
    """

    lam: float
    sigma_t: float
    is_even: bool = True
    has_diagonal_cusp: bool = False

    def __post_init__(self) -> None:
        _require_width(self, "sigma_t")

    def __call__(self, dt: float) -> float:
        return self.lam * float(np.exp(-(dt * dt) / (2.0 * self.sigma_t ** 2)))


@dataclass(frozen=True)
class Matern32Temporal:
    """Temporal covariance ``λ (1 + z) exp(−z)``, where ``z = √3 |Δt| / σ_t``."""

    lam: float
    sigma_t: float
    is_even: bool = True
    has_diagonal_cusp: bool = False

    def __post_init__(self) -> None:
        _require_width(self, "sigma_t")
        if not np.isfinite(3.0 ** 0.5 / float(self.sigma_t)):
            raise ValueError("sigma_t must give a finite Matérn decay rate.")

    def __call__(self, dt: float) -> float:
        z = (3.0 ** 0.5 / float(self.sigma_t)) * abs(dt)
        if np.isinf(z):
            return 0.0
        return self.lam * ((1.0 + z) * float(np.exp(-z)))


@dataclass(frozen=True)
class DampedCosineTemporal:
    """Temporal covariance ``λ exp(−|Δt| / σ_t) cos(ω Δt)``."""

    lam: float
    sigma_t: float
    omega: float
    is_even: bool = True
    has_diagonal_cusp: bool = True

    def __post_init__(self) -> None:
        _require_width(self, "sigma_t")
        if not np.isfinite(1.0 / float(self.sigma_t)):
            raise ValueError("sigma_t must give a finite cosine decay rate.")
        if not np.isfinite(float(self.omega)):
            raise ValueError("omega must be a finite angular frequency.")

    def __call__(self, dt: float) -> float:
        return self.lam * float(np.exp(-abs(dt) / self.sigma_t) * np.cos(self.omega * dt))


@dataclass(frozen=True)
class ExponentialSpatial:
    """``κ²_x(|Δx|) = exp(−|Δx|/σ_x)`` (exponential spatial envelope)."""

    sigma_x: float

    def __post_init__(self) -> None:
        _require_width(self, "sigma_x")

    def __call__(self, dr: float) -> float:
        return float(np.exp(-abs(float(dr)) / float(self.sigma_x)))


@dataclass(frozen=True)
class GaussianSpatial:
    """``κ²_x(|Δx|) = exp(−Δx² / (2 σ_x²))``."""

    sigma_x: float

    def __post_init__(self) -> None:
        _require_width(self, "sigma_x")

    def __call__(self, dr: float) -> float:
        # Outside this range a squared length can be subnormal or 2σ² can overflow.
        # Preserve the ordinary-scale rounding wherever both squares are safe.
        dr, width = float(dr), float(self.sigma_x)
        if min(abs(dr), width) < 2.0**-511 or max(abs(dr), width) > 2.0**511:
            ratio = dr / width
            return float(np.exp(-0.5 * ratio * ratio))
        return float(np.exp(-(dr * dr) / (2.0 * width**2)))


@dataclass(frozen=True)
class LegendreAngular:
    """Angular kernel on the sphere: ``κ²_x(cos θ) = Σ_ℓ C_ℓ P_ℓ(cos θ)``.

    Args:
        coeffs: ``[C_0, C_1, …, C_L]``; the ℓ-th entry is the Legendre
            coefficient for order ℓ.
    """

    coeffs: Any  # sequence of floats

    def __call__(self, cos_theta: float) -> float:
        from numpy.polynomial.legendre import legval

        return float(legval(cos_theta, np.asarray(self.coeffs)))


@dataclass(frozen=True)
class CustomKernel:
    """Escape hatch for a user-supplied 1-D kernel callable.

    .. note::

       **Pass a callable OBJECT, not a bare function, if you use the
       expansion cache.**  The expansion cache key is built from
       ``repr()`` of the spec, and ``repr()`` of a plain
       function embeds its memory address, so the key changes every
       process and the cache never hits.  A module-level ``def`` is
       affected exactly as much as a ``lambda``; what fixes it is a
       small frozen dataclass with ``__call__``, whose ``repr`` is its
       field values::

           @dataclass(frozen=True)
           class MyKernel:
               width: float
               def __call__(self, x): return math.exp(-abs(x) / self.width)

           CustomKernel(fn=MyKernel(width=1.0))    # stable key

       This is a performance trap, not a correctness one: an unstable
       ``repr`` can only cause a cache MISS, never a wrong hit.  The
       same applies to :class:`GeneralKappa2`, :class:`CustomImpulse`,
       :class:`ExplicitR` and a callable :attr:`DiagonalA.gamma`.
       **Vertex couplings are unaffected**: they never enter the key,
       because the symbolic enumeration does not depend on coupling
       values.  A frozen dataclass also pickles cleanly for joblib, so
       it is the better choice under ``n_jobs > 1`` regardless.

       The propagator disk cache (``System.propagators(cache_path=...)``)
       is used only for built-in specs since 0.7.0.  A system with a
       ``CustomKernel`` computes its tables on every call and writes no
       cache file, whatever the callable's ``repr``.
    """

    fn: Callable

    def __call__(self, x: float) -> float:
        return float(self.fn(x))


# =========================================================================
# κ² (Gaussian two-point cumulant of the driving field)
# =========================================================================


@dataclass(frozen=True)
class Kappa2:
    """Base class.  Do not instantiate; see subclasses."""

    def build_callable(self, n_components: int) -> Callable:
        """Lower to a ``kappa2(n1, t1, n2, t2) -> (N, N)`` callable."""
        raise NotImplementedError

    @property
    def homogeneity(self) -> str:
        """One of ``'translation' | 'rotation' | 'general'``."""
        raise NotImplementedError


@dataclass(frozen=True)
class SeparableTranslation(Kappa2):
    """Translation-invariant + separable:
    ``κ²(n1, t1, n2, t2) = κ²_t(t1 − t2) · κ²_x(|n1 − n2|) · I_N``.

    Args:
        temporal: callable accepting Δt, returning scalar.
        spatial: callable accepting ``|Δx|``, returning scalar.
    """

    temporal: Callable
    spatial: Callable

    def build_callable(self, n_components: int) -> Callable:
        return _SeparableTranslationKappa2(
            temporal=self.temporal,
            spatial=self.spatial,
            n_components=n_components,
        )

    @property
    def homogeneity(self) -> str:
        return "translation"


@dataclass(frozen=True)
class SeparableRotation(Kappa2):
    """Rotation-invariant + separable:
    ``κ²(n1, t1, n2, t2) = κ²_t(t1 − t2) · κ²_Ω(cos θ) · I_N``
    where ``cos θ = n1·n2/(|n1||n2|)`` and ``n1, n2`` are direction
    vectors (typically on S²).

    Args:
        temporal: callable Δt → scalar.
        angular: callable cos θ ∈ [−1, 1] → scalar.
    """

    temporal: Callable
    angular: Callable

    def build_callable(self, n_components: int) -> Callable:
        return _SeparableRotationKappa2(
            temporal=self.temporal,
            angular=self.angular,
            n_components=n_components,
        )

    @property
    def homogeneity(self) -> str:
        return "rotation"


@dataclass(frozen=True)
class GeneralKappa2(Kappa2):
    """Escape hatch: user-supplied κ² callable without symmetry
    assumptions.  Use this when κ² is not translation- or
    rotation-invariant and you want the full 4-D ``(t1, t2, x1, x2)``
    spline build.

    Args:
        fn: callable ``(n1, t1, n2, t2) -> (N, N)``.
    """

    fn: Callable

    def build_callable(self, n_components: int, *, xp=np) -> Callable:
        return _bind_namespace(self.fn, xp)

    @property
    def homogeneity(self) -> str:
        return "general"


# =========================================================================
# σ² (white-noise impulse in κ²)
# =========================================================================


@dataclass(frozen=True)
class Sigma2:
    """Base class for the white-noise ``δ(t1 − t2)·σ²(n1, t, n2)`` term."""

    def build_callable(self, n_components: int) -> Callable:
        """Lower to a ``sigma2(n1, t, n2) -> (N, N)`` callable."""
        raise NotImplementedError


@dataclass(frozen=True)
class ConstantImpulse(Sigma2):
    """Time- and position-independent white-noise amplitude.

    Args:
        amplitude: scalar (isotropic) or symmetric ``(N, N)`` matrix.  It is
            the covariance of the white noise, and the action term
            ``ψ σ² ψ / 2`` reads only its symmetric part.
    """

    amplitude: Any  # float or array

    def __post_init__(self) -> None:
        amp = np.asarray(self.amplitude)
        if amp.ndim == 0:
            return
        if amp.ndim != 2 or amp.shape[0] != amp.shape[1] or amp.size == 0:
            raise ValueError(
                f"amplitude has shape {amp.shape}; a matrix amplitude must "
                f"be N x N with N >= 1."
            )
        if np.abs(amp - amp.T).max() > 1e-12 * np.abs(amp).max():
            raise ValueError(
                f"amplitude must be symmetric: it is the covariance of the "
                f"white noise, and the action term psi sigma2 psi / 2 reads "
                f"only its symmetric part.  Got {shown(amp.tolist())}."
            )

    def build_callable(self, n_components: int) -> Callable:
        amp = self.amplitude
        if np.ndim(amp) == 0:
            return _ConstantImpulseIso(
                amplitude=float(amp), n_components=n_components,
            )
        return _ConstantImpulseMat(matrix=np.asarray(amp))


@dataclass(frozen=True)
class CustomImpulse(Sigma2):
    """A callable ``fn(n1, t, n2) -> (N, N)`` for ``σ²``.

    A custom covariance can depend on both positions separately. The
    default table keeps both, even if the coloured term is homogeneous.
    Pass ``homogeneity`` to ``System.propagators`` for a known shared symmetry.
    """

    fn: Callable
    homogeneity = "general"

    def build_callable(self, n_components: int, *, xp=np) -> Callable:
        return _bind_namespace(self.fn, xp)


def _nested_tuple(arr: np.ndarray) -> Any:
    """``arr`` as nested tuples of floats: a full, deterministic ``repr``
    (it enters the expansion and propagator cache keys) and a hashable,
    comparable dataclass field."""
    def conv(x):
        return tuple(conv(v) for v in x) if isinstance(x, list) else float(x)
    return conv(np.asarray(arr, dtype=float).tolist())


def _real_array(value: Any, what: str) -> np.ndarray:
    arr = np.asarray(value)
    if np.iscomplexobj(arr):
        raise ValueError(f"MultiplicativeImpulse: {what} must be real.")
    arr = arr.astype(float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"MultiplicativeImpulse: {what} must be finite.")
    return arr


@dataclass(frozen=True, eq=False)
class MultiplicativeVertex:
    """A local vertex that :class:`MultiplicativeImpulse` lowers to.

    Read-only; produced by :meth:`MultiplicativeImpulse.vertices` and
    added to the action by :class:`~sft_wick.workflow.system.System`.

    Attributes:
        name: coupling-symbol name, a key of
            ``System.build_coupling_values()``.
        n_psi: number of ψ legs; the first ``n_psi`` axes of ``coupling``
            are ψ legs, the remaining axes φ legs.
        coupling: the bare tensor (a Taylor coefficient of the noise
            covariance ``D(φ)``, or of the noise-induced drift).
        msr_factor: ``1/2`` (``−i²/2!``) for the two-ψ vertices of
            ``D(φ)``; ``−i`` for the one-ψ vertices of the drift.
        g1_power: the power of ``ε`` in the coupling when ``g1`` scales
            as ``ε g1`` and ``g2`` as ``ε² g2``.
    """

    name: str
    n_psi: int
    coupling: np.ndarray
    msr_factor: complex
    g1_power: int

    @property
    def msr_coupling(self) -> np.ndarray:
        """``msr_factor * coupling``: the value the raw layer receives."""
        return self.msr_factor * np.asarray(self.coupling)


@dataclass(frozen=True)
class MultiplicativeImpulse(Sigma2):
    r"""Gaussian white noise with an affine or quadratic amplitude in φ.

    .. math::

        dφ_a = \dots + g_{ak}(φ)\,dW_k ,\qquad
        g_{ak}(φ) = g^{(0)}_{ak} + g^{(1)}_{akb}\,φ_b
                    + g^{(2)}_{akbc}\,φ_bφ_c ,\qquad
        ⟨dW_k\,dW_l⟩ = δ_{kl}\,dt ,

    The noise covariance ``D(φ) = g(φ) g(φ)ᵀ`` is a polynomial of degree
    up to four:

    * ``D0 = g0 g0ᵀ`` (φ-independent) is the white noise of C, exactly as
      a ``ConstantImpulse(D0)`` would be (:attr:`amplitude`);
    * ``D1_abc = g0_ak g1_bkc + g1_akc g0_bk`` becomes a local vertex with
      two ψ legs and one φ leg (default name ``"G"``);
    * ``D2`` combines ``g1 g1ᵀ``, ``g0 g2ᵀ`` and ``g2 g0ᵀ`` and gives the
      local vertex ``"H"`` with two ψ and two φ legs.
    * With ``g2`` supplied, ``D3`` and ``D4`` can add local vertices
      ``"I"`` and ``"J"`` with two ψ and three or four φ legs.

    The MSR action carries ``½ ψ_a ψ_b D_ab(φ)``, so these vertices take the
    factor ``−i²/2! = ½``, applied by :meth:`System.build_coupling_values`
    like the ``−i`` of a :class:`LocalVertex`.

    The Itô drift correction is ``α Σ_jk g_jk ∂_j g_ik``. By default
    ``interpretation='ito'`` uses ``α=0`` and ``'stratonovich'`` uses
    ``α=1/2``. An explicit numeric ``alpha`` selects the convention.
    Each nonzero coefficient becomes a drift vertex with one ψ leg and
    factor ``−i``. The constant and linear terms are ``"B"`` and ``"L"``.
    Quadratic ``g`` can also contribute quadratic and cubic drift terms
    ``"Q"`` and ``"P"``. All these terms stay perturbative in the action.

    **Orders count vertices.** Each vertex contributes one order. The
    following powers apply in the affine case or under ``g1 → ε g1``
    and ``g2 → ε² g2``:

    ======  ========  =====================  ============  ============
    vertex  legs      bare coupling          MSR factor    power of g1
    ======  ========  =====================  ============  ============
    ``G``   ψ ψ φ     ``D1``                 ``1/2``       1
    ``H``   ψ ψ φ φ   ``D2``                 ``1/2``       2
    ``B``   ψ         ``b`` (Stratonovich)   ``−i``        1
    ``L``   ψ φ       ``L`` (Stratonovich)   ``−i``        2
    ======  ========  =====================  ============  ============

    To collect the terms of a given power of ``g1``, sum the channels of
    :meth:`Expansion.by_vertex_type` whose vertex powers add up to it (at
    ``g1²``: ``H`` at order 1 and ``G`` at order 2, and under
    ``interpretation="stratonovich"`` also ``L`` at order 1 and ``BG`` and
    ``B`` at order 2).  A label is the set of a diagram's vertex names, sorted and
    concatenated, so the order-2 label ``G`` is two ``G`` vertices and
    ``BG`` is one of each.  A vertex whose coupling is identically zero is
    not generated.

    The vertices are local, so the model is one SDE per spatial point:
    :meth:`Expansion.evaluate` refuses external points at different
    positions when a response chain joins them (the value would depend on
    how the noise at different points is correlated, which the local
    vertices do not describe).  External points may carry distinct labels
    and distinct times.  The L0 entry points refuse the same spelling for
    any system, this noise included
    (``evaluate.py::_require_one_position_per_group``).

    Args:
        g0: ``(N, M)`` amplitude at ``φ = 0``; ``M`` is the number of
            independent Wiener processes.  Additive white noise is a
            column of ``g0`` whose ``g1`` and ``g2`` columns are zero (for a covariance
            ``S`` use any factor ``S = s sᵀ``).
        g1: ``(N, M, N)``, ``g1[a, k, b] = ∂g_ak/∂φ_b``.
        interpretation: ``'ito'`` (default) or ``'stratonovich'``, used
            to obtain the convention when ``alpha`` is omitted.
        vertex_names: names of the two-ψ vertices in increasing φ degree
            from one. With ``g2``, two names are extended with ``I``, ``J``
            or supply four names.
        drift_names: names of the one-ψ drift vertices in increasing φ
            degree from zero. With ``g2``, two names are extended with
            ``Q``, ``P`` or supply four names.
        g2: optional ``(N, M, N, N)`` tensor for the quadratic amplitude
            ``Σ_bc g2[a,k,b,c] φ_b φ_c``. Its dense quartic diffusion tensor
            must fit the package tensor budget.
        alpha: optional explicit convention in ``[0, 1]``.
    """

    g0: Any
    g1: Any
    interpretation: str = "ito"
    vertex_names: tuple = ("G", "H")
    drift_names: tuple = ("B", "L")
    g2: Any = None
    alpha: float | None = None

    def __post_init__(self) -> None:
        g0 = _real_array(self.g0, "g0")
        g1 = _real_array(self.g1, "g1")
        if g0.ndim != 2:
            raise ValueError(
                f"MultiplicativeImpulse: g0 must have shape (N, M); got "
                f"{g0.shape}.")
        n, m = g0.shape
        if g1.shape != (n, m, n):
            raise ValueError(
                f"MultiplicativeImpulse: g1 must have shape (N, M, N) = "
                f"{(n, m, n)} to match g0 {g0.shape}; got {g1.shape}.")
        g2 = None if self.g2 is None else _real_array(self.g2, "g2")
        if g2 is not None and g2.shape != (n, m, n, n):
            raise ValueError(
                f"MultiplicativeImpulse: g2 must have shape (N, M, N, N) = "
                f"{(n, m, n, n)} to match g0 {g0.shape}; got {g2.shape}.")
        quartic_bytes = n ** 6 * np.dtype(float).itemsize
        if g2 is not None and quartic_bytes > DEFAULT_CONTRACTION_MAX_BYTES and np.any(g2):
            raise ValueError(
                f"MultiplicativeImpulse: the dense quartic diffusion tensor for "
                f"{n} components alone would require {quartic_bytes} bytes, above "
                f"the {DEFAULT_CONTRACTION_MAX_BYTES}-byte tensor budget."
            )
        if self.interpretation not in ("ito", "stratonovich"):
            raise ValueError(
                f"MultiplicativeImpulse: interpretation must be 'ito' or "
                f"'stratonovich'; got {shown(self.interpretation)}.")
        if self.alpha is not None:
            if (isinstance(self.alpha, (bool, np.bool_))
                    or not isinstance(self.alpha, Real)
                    or not 0.0 <= self.alpha <= 1.0):
                raise ValueError("MultiplicativeImpulse: alpha must be in [0, 1].")
            object.__setattr__(self, "alpha", float(self.alpha))
        object.__setattr__(self, "vertex_names", tuple(self.vertex_names))
        object.__setattr__(self, "drift_names", tuple(self.drift_names))
        vnames, dnames = self._resolved_names()
        name_count = 2 if g2 is None else 4
        names = vnames + dnames
        if (len(vnames) != name_count or len(dnames) != name_count
                or not all(isinstance(s, str) and s for s in names)
                or len(set(names)) != 2 * name_count):
            raise ValueError(
                f"MultiplicativeImpulse: vertex_names and drift_names must be "
                f"{name_count} non-empty strings each, all distinct; got "
                f"{shown(vnames)} and {shown(dnames)}.")
        object.__setattr__(self, "g0", _nested_tuple(g0))
        object.__setattr__(self, "g1", _nested_tuple(g1))
        object.__setattr__(self, "g2", None if g2 is None else _nested_tuple(g2))

    def _resolved_names(self) -> tuple[tuple, tuple]:
        vnames, dnames = self.vertex_names, self.drift_names
        if self.g2 is not None:
            if len(vnames) == 2:
                vnames += ("I", "J")
            if len(dnames) == 2:
                dnames += ("Q", "P")
        return vnames, dnames

    # The noise covariance D(φ) = g(φ) g(φ)ᵀ -----------------------------

    @property
    def g0_array(self) -> np.ndarray:
        return np.array(self.g0, dtype=float)

    @property
    def g1_array(self) -> np.ndarray:
        return np.array(self.g1, dtype=float)

    @property
    def g2_array(self) -> np.ndarray | None:
        return None if self.g2 is None else np.array(self.g2, dtype=float)

    @property
    def effective_alpha(self) -> float:
        """The convention used to convert this noise to Itô form."""
        if self.alpha is not None:
            return self.alpha
        return 0.5 if self.interpretation == "stratonovich" else 0.0

    @property
    def n_components(self) -> int:
        return self.g0_array.shape[0]

    @property
    def amplitude(self) -> np.ndarray:
        """``D0 = g0 g0ᵀ``, the covariance at ``φ = 0``: the white noise
        of C (the ``amplitude`` a ``ConstantImpulse`` would carry)."""
        g0 = self.g0_array
        return g0 @ g0.T

    @property
    def D1(self) -> np.ndarray:
        """``D1_abc = g0_ak g1_bkc + g1_akc g0_bk`` (``D ⊃ D1_abc φ_c``)."""
        g0, g1 = self.g0_array, self.g1_array
        return (np.einsum("ak,bkc->abc", g0, g1)
                + np.einsum("akc,bk->abc", g1, g0))

    @property
    def D2(self) -> np.ndarray:
        """The quadratic coefficient of ``D(φ)``."""
        g1 = self.g1_array
        coefficient = np.einsum("akc,bke->abce", g1, g1)
        g2 = self.g2_array
        if g2 is not None:
            g0 = self.g0_array
            coefficient += np.einsum("ak,bkce->abce", g0, g2)
            coefficient += np.einsum("akce,bk->abce", g2, g0)
        return coefficient

    @property
    def noise_induced_drift(self) -> tuple[np.ndarray, np.ndarray]:
        """Constant and linear coefficients ``(b, L)`` of the Itô drift
        correction. For a quadratic amplitude, the higher coefficients
        are available through :meth:`vertices`."""
        g0, g1 = self.g0_array, self.g1_array
        n = g0.shape[0]
        alpha = self.effective_alpha
        if not alpha:
            return np.zeros(n), np.zeros((n, n))
        linear = np.einsum("ikj,jkc->ic", g1, g1)
        g2 = self.g2_array
        if g2 is not None:
            derivative = g2 + g2.swapaxes(-1, -2)
            linear += np.einsum("ikjc,jk->ic", derivative, g0)
        return alpha * np.einsum("ikj,jk->i", g1, g0), alpha * linear

    def vertices(self) -> tuple[MultiplicativeVertex, ...]:
        """The local vertices this noise lowers to; see the class docstring.
        Vertices with an identically zero coupling are omitted."""
        diffusion: tuple[np.ndarray, ...] = (self.D1, self.D2)
        alpha = self.effective_alpha
        drift: tuple[np.ndarray, ...] = self.noise_induced_drift if alpha else ()
        g2 = self.g2_array
        if g2 is not None and np.any(g2):
            g1 = self.g1_array
            diffusion += (
                np.einsum("akc,bkef->abcef", g1, g2)
                + np.einsum("akce,bkf->abcef", g2, g1),
                np.einsum("akce,bkfg->abcefg", g2, g2),
            )
            if alpha:
                derivative = g2 + g2.swapaxes(-1, -2)
                drift += (
                    alpha * (np.einsum("ikj,jkce->ice", g1, g2)
                             + np.einsum("ikjc,jke->ice", derivative, g1)),
                    alpha * np.einsum("ikjc,jkef->icef", derivative, g2),
                )
        vnames, dnames = self._resolved_names()
        return tuple(
            MultiplicativeVertex(name, n_psi, coefficient, _msr_factor(n_psi), power)
            for n_psi, names, coefficients in ((2, vnames, diffusion), (1, dnames, drift))
            for power, (name, coefficient) in enumerate(zip(names, coefficients), start=1)
            if np.any(coefficient != 0.0)
        )

    def build_callable(self, n_components: int) -> Callable:
        if int(n_components) != self.n_components:
            raise ValueError(
                f"MultiplicativeImpulse has N = {self.n_components} "
                f"components but the field has {n_components}.")
        return _ConstantImpulseMat(matrix=self.amplitude)


# =========================================================================
# GaussianNoise (wraps κ² + optional σ²)
# =========================================================================


@dataclass(frozen=True)
class GaussianNoise:
    """Gaussian driving: ``W_G = ½ ∫ψ ⊗ κ² ⊗ ψ`` with an optional
    white-noise impulse part.

    Args:
        kappa2: the smooth (time-continuous) κ² cumulant.
        sigma2: optional white-noise ``δ(t-t')·σ²`` part; ``None`` by
            default.
    """

    kappa2: Kappa2
    sigma2: Sigma2 | None = None


# =========================================================================
# Interaction vertices
# =========================================================================


def _shape_problem(shape: tuple, want: tuple, n_components: int) -> str | None:
    """Why a coupling of ``shape`` is not of shape ``want``, or ``None``."""
    if shape == want:
        return None
    return (
        f"the coupling has shape {shape}; with n_components = {n_components} "
        f"it must be {want}"
    )


@dataclass(frozen=True)
class LocalVertex:
    """A **local** MSR interaction vertex from the deterministic
    nonlinearity ``F^(n)``: one ψ leg and (n − 1) φ legs at a single
    spacetime point.

    Args:
        name: symbolic coupling name (e.g. ``"F"``).  Must be unique
            per system (used as a dict key in ``coupling_values``);
            :class:`System` raises on a repeated name.
        coupling: the **bare** ``F^(n)``, the coefficient as it
            appears in the deterministic equation of motion
            (``dφ_a/dt = … + F^(n)_{a b_1 … b_{n−1}} φ_{b_1} … φ_{b_{n−1}}
            + …``).  Either a tensor of shape ``(N,)*n`` whose first
            axis is the ψ leg, or a callable for a spacetime-dependent
            ``F^(n)(x, t)`` with the contract of
            :class:`NonLocalVertex` at one point:
            ``fn(n_list, t_list) -> np.ndarray(shape=(N,)*n)``, where
            ``n_list`` and ``t_list`` have length 1 and hold the
            vertex's position and time.  The wrapper multiplies the
            tensor, or the callable's output, by the MSR factor ``-i``
            (so demo1's ``F_MSR = -1j * F_bare`` is automated).
        rank: ``n``, the number of legs (one ψ and ``n − 1`` φ).  Read
            off a tensor coupling (and checked against it when given);
            required for a callable, whose rank cannot be read off.
        coupling_vectorized: only meaningful for a callable coupling.
            ``False`` (default): the per-sample contract above, one call
            per integration point.  ``True``: the batched contract,
            ``fn(n_2d, t_2d)`` with inputs of shape ``(1, n_samples)``
            and an output of shape ``(n_samples,) + (N,)*n``, one call
            per batch of samples on the batched integrators: a whole
            integrand under QMC, a block of at most ``gl_chunk_size``
            nodes under Gauss-Legendre.

    Notes:
        Use :attr:`msr_coupling` to retrieve the MSR-factor-applied
        tensor (or wrapped callable), which is what is forwarded to the
        raw ``compute_moment`` / ``DiagramTerm.evaluate_coupling`` layer.
    """

    name: str
    coupling: Any  # np.ndarray or callable; bare F^(n)
    rank: int | None = None
    coupling_vectorized: bool = False

    def shape_problem(self, n_components: int) -> str | None:
        """Why a tensor coupling does not suit ``n_components``, or ``None``:
        every axis has length ``N``, and a tensor has at least one axis."""
        if callable(self.coupling):
            return None
        shape = np.shape(self.coupling)
        if not shape:
            return (
                "a local coupling F^(n) is a tensor with n >= 1 axes, the "
                "first the psi leg; got a scalar"
            )
        return _shape_problem(shape, (int(n_components),) * len(shape), n_components)

    def __post_init__(self) -> None:
        object.__setattr__(self, "coupling_vectorized", _flag(
            self.coupling_vectorized, "coupling_vectorized",
            f"LocalVertex(name={shown(self.name)})"))
        if callable(self.coupling):
            if self.rank is None:
                raise ValueError(
                    f"LocalVertex(name={shown(self.name)}): a callable coupling "
                    f"needs rank=n, the number of legs (one psi and n - 1 "
                    f"phi); it cannot be read off a callable."
                )
            if isinstance(self.rank, bool) or not isinstance(
                    self.rank, (int, np.integer)) or self.rank < 1:
                raise ValueError(
                    f"LocalVertex(name={shown(self.name)}): rank must be an "
                    f"integer >= 1, got {shown(self.rank)}."
                )
        elif self.rank is not None:
            ndim = np.asarray(self.coupling).ndim
            if self.rank != ndim:
                raise ValueError(
                    f"LocalVertex(name={shown(self.name)}): rank={shown(self.rank)} "
                    f"but the coupling tensor has {ndim} axes."
                )

    @property
    def n_legs(self) -> int:
        """``n``: :attr:`rank` if given, else the coupling tensor's rank."""
        if self.rank is not None:
            return int(self.rank)
        return int(np.asarray(self.coupling).ndim)

    @property
    def msr_coupling(self) -> Any:
        """Bare F multiplied by the MSR factor ``-i``.

        For a callable coupling, a wrapped callable that applies the
        factor to each output and carries :attr:`coupling_vectorized`.
        """
        if callable(self.coupling):
            return _MSRWrappedCoupling(
                factor=_msr_factor(1), bare=self.coupling,
                vectorized=self.coupling_vectorized,
            )
        return _msr_factor(1) * np.asarray(self.coupling)


@dataclass(frozen=True)
class NonLocalVertex:
    """A **non-local** MSR vertex from a higher driving-field cumulant
    ``κ^(m)`` (m ≥ 3): ``m`` ψ legs at ``m`` distinct spacetime points.

    Args:
        name: symbolic coupling name (e.g. ``"K"``).
        order: ``m``, the number of ψ legs (= rank of κ^(m)).
        coupling: the **bare** ``κ^(m)`` tensor: either a numeric
            tensor of shape ``(N,)*m`` (when κ^(m) is
            spacetime-independent) or a callable with signature
            ``fn(n_list, t_list) -> np.ndarray(shape=(N,)*m)`` where
            ``n_list`` / ``t_list`` are length-m sequences of the
            spatial / time coordinates.  The wrapper multiplies by
            the MSR factor ``-(i^m) / m!`` internally (so demo2's
            ``K = (i/6) * κ^(3)`` is automated).
            Axis ``l`` of the returned tensor belongs to the leg at
            ``n_list[l]``, ``t_list[l]``, and the callable needs no
            permutation symmetry.  A diagram sums the vertex over
            every assignment of its legs to the fields they contract
            with; each term calls the callable with its own leg
            order, so every component index is evaluated at the
            point of its own leg.  At order >= 2 the sum also holds
            every copy of the vertex at its own points and routes
            the legs between the copies.  A diagram in which ``k``
            distinct leg tuples occur calls the callable ``k`` times
            per sample, or ``k`` times per batch of samples under
            ``coupling_vectorized=True`` (``k <= m!`` for a single
            copy).  Up to 0.4.2 the callable
            was evaluated at one leg order only; that is correct
            only for a kernel symmetric under a permutation of its
            leg points at fixed component indices (see
            ``CHANGELOG.md``).
            A callable that is kinked wherever two of its time
            arguments coincide (a ``min`` over them, as in a cumulant
            of exponential pulses) should set the attribute
            ``has_coincident_time_kinks = True``.  Gauss-Legendre and
            nquad then split the time domain at every pair of those
            arguments the diagram leaves unordered: the leg times, or
            the partner times under ``already_R_contracted=True``.
            See the user guide, *Declaring kinks*.
        coupling_vectorized: only meaningful when ``coupling`` is a
            callable. ``False`` (default) signals the per-sample
            contract, in which the workflow calls ``fn`` with 1-D
            length-m ``n_list`` / ``t_list`` once per QMC sample. ``True``
            signals the batched contract, in which the workflow calls
            ``fn`` with shape ``(m, n_samples)`` ``n_list`` /
            ``t_list`` once per batch of samples and expects an output
            of shape ``(n_samples,) + (N,)*m``.  A batch is a whole
            integrand under QMC (or a block of ``qmc_coupling_chunk_size``
            rows) and a block of at most ``gl_chunk_size`` nodes under
            Gauss-Legendre, so ``fn`` must treat each sample
            independently of the batch it arrives in. Use the batched form
            when the user callable can amortise its cost across
            samples (numpy ufuncs, special functions, etc.); for
            cheap callables the per-sample form has lower overhead.
        leg_symmetry: Under multiplicity routing, ``'none'`` keeps the
            given leg order, ``'declared'`` asserts symmetry, and
            ``'symmetrize'`` explicitly averages joint permutations of
            coordinates and component axes. Enumeration uses the coupling
            as supplied.

    Notes:
        The MSR factor values:

        =====  =========  =====================
         m      factor     simplified
        =====  =========  =====================
         1      −i         −i (mean drift)
         2      −i²/2!     +½ (Gaussian kernel)
         3      −i³/3!     +i/6 (demo2's K)
         4      −i⁴/4!     −1/24
        =====  =========  =====================

        Use :attr:`msr_coupling` to retrieve the MSR-factor-applied
        tensor or callable, which is what is forwarded to the raw
        coupling-values dict.
    """

    name: str
    order: int
    coupling: Any  # np.ndarray or callable; bare κ^(m)
    coupling_vectorized: bool = False
    equal_time: bool = False
    # When True, the m time legs of this vertex share a SINGLE
    # integration variable (one ∫dt for the whole vertex), while the
    # m spatial legs stay independent. This matches the case where
    # ``coupling`` encodes the equal-shell connected cumulant
    # ``δ(t_1 − t_2) … δ(t_{m−1} − t_m) · κ_eq(n_1, …, n_m; t)`` ---
    # canonical example: the cosmological equal-shell bispectrum
    # ``ζ_eq(γ_12, γ_23, γ_31; λ)`` returned by
    # ``canoes.sachs.compute_kappa3_zeta_table``. Without this flag,
    # sft-wick correctly integrates over m independent times, but
    # such an equal-shell callable contributes a spurious
    # ``(t_max)^(m−1)`` factor of integration measure.

    already_R_contracted: bool = False
    # ``False`` (default): the callable returns the bare ``κ^(m)``
    # evaluated at the m vertex-leg spacetime points; the runtime
    # Wick-contracts each leg with surrounding φ's, producing an
    # R-propagator per leg, and integrates over the leg times.
    #
    # ``True``: the callable returns the **already R-contracted**
    # vertex
    # ``κ^(m)_R(z_1', …, z_m') := ∫ ∏ R(z_i', z_i) · κ^(m)(z_1, …, z_m) dz_1…dz_m``
    # where ``z_i'`` are the leg-partner spacetime points (the φ's
    # the m ψ-legs would otherwise contract with). The runtime then
    # treats each of the m R-propagators on this vertex's legs as
    # already absorbed: the leg time is fused with the partner's
    # time and the R-factor in the integrand is replaced by 1.
    # Cuts integration dimensionality by ``m`` per vertex and
    # bypasses the narrow-kernel cost when ``κ^(m)`` is sharply
    # peaked on the diagonal (the canonical squeezed-κ³ case at
    # ``ℓ_max → ∞``). See
    # ``docs/notes/R_contracted_nonlocal_vertex.md`` for the design
    # rationale and validation strategy.
    leg_symmetry: str = "none"

    def shape_problem(self, n_components: int) -> str | None:
        """Why a tensor coupling does not suit ``n_components``, or ``None``:
        it has shape ``(N,)*order``."""
        if callable(self.coupling):
            return None
        shape, n, order = np.shape(self.coupling), int(n_components), int(self.order)
        if order <= 64:  # the most axes a numpy array can have
            return _shape_problem(shape, (n,) * order, n_components)
        # Past that no tensor fits, and ``(n,) * order`` need not fit in
        # memory or in a message.
        return (
            f"the coupling has shape {shape}; with n_components = {n} it must "
            f"have {order} axes of length {n}"
        )

    def __post_init__(self) -> None:
        where = f"NonLocalVertex(name={shown(self.name)})"
        validate_leg_symmetry(self.leg_symmetry)
        if (
            isinstance(self.order, (bool, np.bool_))
            or not isinstance(self.order, (int, np.integer))
            or self.order < 1
        ):
            raise ValueError(
                f"{where}: order (m, the number of psi legs) must be an "
                f"integer >= 1; got {shown(self.order)}."
            )
        object.__setattr__(self, "coupling_vectorized", _flag(
            self.coupling_vectorized, "coupling_vectorized", where))
        for flag in ("equal_time", "already_R_contracted"):
            object.__setattr__(self, flag, require_bool(
                getattr(self, flag), flag, where))
        if self.already_R_contracted and self.equal_time:
            raise ValueError(
                f"NonLocalVertex(name={shown(self.name)}): "
                f"already_R_contracted=True is mutually exclusive "
                f"with equal_time=True. The R-contracted callable has "
                f"already integrated over its leg coordinates, so an "
                f"equal-shell δ-structure on those legs is vacuous."
            )

    @property
    def msr_factor(self) -> complex:
        """The ``−(i^m) / m!`` prefactor applied to the bare
        ``κ^(m)``."""
        return complex(_msr_factor(self.order))

    @property
    def msr_coupling(self) -> Any:
        """Bare κ^(m) multiplied by :attr:`msr_factor`.

        If ``coupling`` is a callable, returns a wrapped callable
        that applies the factor at evaluation time, preserving the
        original signature.
        """
        factor = self.msr_factor
        bare = self.coupling
        if callable(bare):
            return _MSRWrappedCoupling(
                factor=factor, bare=bare,
                vectorized=self.coupling_vectorized,
            )
        return factor * np.asarray(bare)


# Preserve definitions before the lazy disk-cache identity helper is imported.
_NATIVE_CALLABLE_PROTOCOL = _capture_native_protocol(
    globals(),
    (
        "FieldSpec", "DiagonalA", "TabulatedR", "_LogCubicResponse",
        "GaussianNoise", "SeparableTranslation",
        "SeparableRotation", "ExponentialTemporal", "GaussianTemporal",
        "Matern32Temporal", "DampedCosineTemporal",
        "ExponentialSpatial", "GaussianSpatial", "LegendreAngular", "ConstantImpulse",
        "LinearOp", "Kappa2", "Sigma2", "_StaticIsoR", "_StaticMatR",
        "_SeparableTranslationKappa2", "_SeparableRotationKappa2",
        "_ConstantImpulseIso", "_ConstantImpulseMat",
    ),
)

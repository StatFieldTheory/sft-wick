"""Time weights and component read-outs of the external legs of an observable."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from itertools import product
from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Literal, NamedTuple

import numpy as np

from sft_wick._adaptive_gl import _AutoGL
from sft_wick._core.gauss_legendre import _gauss_legendre_unit_rule
from sft_wick._rate_gl import RateGradedGL

from ._messages import shown


def _finite(value: Any, name: str) -> float:
    # numpy counts booleans and time differences among the numbers.
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {shown(value)}.")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {shown(value)}.")
    return number


def _numbers(values: Any, name: str) -> tuple[float, ...]:
    entries = list(values) if isinstance(values, np.ndarray) and values.ndim else values
    # A set has no order, and a string is a sequence of strings.
    if not isinstance(entries, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple of numbers, got {shown(values)}.")
    return tuple(_finite(value, f"{name}[{i}]") for i, value in enumerate(entries))


@dataclass(frozen=True)
class TimeWeight:
    """A weight ``w(t)`` that integrates one external leg over its own time.

    The leg is integrated over ``support`` within ``[t_min, t_final]``, and
    the weight is not normalised.  Two weighted legs have two independent
    times.  :class:`~sft_wick.uq.MomentEstimator` differs: its weight is evaluated at one window
    time ``t``, with leg ``i`` at ``t + lags[i]``, and the integral over ``t`` is divided by the
    window length, or is the value at ``t`` when the window's endpoints coincide.

    Attributes:
        weight: a finite real number, or a function.  The function receives
            a new one-dimensional ``float64`` array of absolute times inside
            the support, and returns an array of the same shape with finite
            real values and no mask.  It may change sign.  Each value must
            depend on its own time alone: the number and the sizes of the
            calls are not specified.  Split a complex weight into its real
            and imaginary parts.
        support: the interval ``(start, stop)`` outside which the weight is 0
            and is not called.  ``None`` is the whole window.
        breakpoints: times at which the weight jumps or has a kink, stored
            sorted and without repeats.  They affect the accuracy of
            Gauss-Legendre and ``nquad``, not the quantity.  A piece between
            two cuts that differ by rounding only, by at most 8 steps and
            1e-12 of the time's range, is left out.  A wider piece that is
            still too narrow to resolve makes ``n_gauss='auto'`` and delayed
            vertices refuse the call.
        t_final: which end times a weight *function* is written for.  A
            number allows that end time only, compared exactly, and
            ``"any"`` allows every one.  ``None`` allows a call with a
            single end time.  A constant weight ignores it.
    """

    weight: Callable[[np.ndarray], np.ndarray] | float = 1.0
    support: tuple[float, float] | None = field(default=None, kw_only=True)
    breakpoints: tuple[float, ...] = field(default=(), kw_only=True)
    t_final: float | Literal["any"] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not callable(self.weight):
            object.__setattr__(self, "weight", _finite(self.weight, "TimeWeight weight"))
        if self.support is not None:
            support = _numbers(self.support, "TimeWeight support")
            if len(support) != 2 or not support[0] < support[1]:
                raise ValueError(
                    "TimeWeight support must be two increasing times, got "
                    f"{shown(self.support)}."
                )
            object.__setattr__(self, "support", support)
        times = _numbers(self.breakpoints, "TimeWeight breakpoints")
        object.__setattr__(self, "breakpoints", tuple(sorted(set(times))))
        if self.t_final is not None and not (
            isinstance(self.t_final, str) and self.t_final == "any"
        ):
            name = "TimeWeight t_final, if not 'any' or None,"
            object.__setattr__(self, "t_final", _finite(self.t_final, name))


@dataclass(frozen=True)
class Readout:
    """Real coefficients ``c`` that replace one leg's component index.

    The value is ``sum_a c[a] G_a``, with one coefficient per component.
    """

    coefficients: tuple[float, ...]

    def __post_init__(self) -> None:
        values = _numbers(self.coefficients, "Readout coefficients")
        if not values:
            raise ValueError("Readout coefficients must not be empty.")
        object.__setattr__(self, "coefficients", values)


@dataclass(frozen=True, kw_only=True)
class ExternalFunctional:
    """What replaces one external leg: a time weight, a read-out, or both."""

    time_weight: TimeWeight | None = None
    readout: Readout | None = None

    def __post_init__(self) -> None:
        if self.time_weight is None and self.readout is None:
            raise ValueError("ExternalFunctional needs a time_weight, a readout, or both.")
        for name, kind in (("time_weight", TimeWeight), ("readout", Readout)):
            value = getattr(self, name)
            if value is not None and not isinstance(value, kind):
                raise TypeError(
                    f"ExternalFunctional {name} must be a {kind.__name__}, got {shown(value)}."
                )


class WeightedLeg(NamedTuple):
    """A time weight and where it applies.

    ``start`` and ``stop`` bound its support within ``[t_min, t_final]``.
    No time lies between them when the integral is 0 without any evaluation:
    the support misses the window, or the weight is the constant 0.  ``cuts``
    are the times inside the window at which an integrator that splits its
    domain cuts this leg.
    """

    weight: TimeWeight
    start: float
    stop: float
    cuts: tuple[float, ...]

    @classmethod
    def on_window(cls, weight: TimeWeight, t_min: float, t_final: float) -> WeightedLeg:
        low, high = weight.support or (t_min, t_final)
        start, stop = max(low, t_min), min(high, t_final)
        if not start < stop or not callable(weight.weight) and weight.weight == 0.0:
            return cls(weight, math.inf, -math.inf, ())
        times = {start, stop, *(t for t in weight.breakpoints if start < t < stop)}
        return cls(weight, start, stop, tuple(sorted(t for t in times if t_min < t < t_final)))

    @property
    def is_zero(self) -> bool:
        return self.stop < self.start


def leg_weights(
    functionals: Any, points: list, label: str, *, t_min: float, t_final: float,
    integrate_over: Any, external_times: Any, method: str, n_gauss: Any, gl_error: Any,
    prepared: Any,
) -> dict[str, WeightedLeg]:
    """The time weight of each weighted leg, once the whole request is checked.

    ``points`` are the observable's points, one per operator.
    """
    label = f"{label}: functionals"
    if not isinstance(functionals, Mapping):
        raise TypeError(f"{label} must be a mapping of points, got {shown(functionals)}.")
    if not functionals:
        raise ValueError(f"{label} is empty; pass None for an ordinary evaluation.")
    unknown = [name for name in functionals if name not in points]
    if unknown:
        raise ValueError(
            f"{label} names {', '.join(map(shown, unknown))}; the points of the "
            f"observable are {sorted(set(points))}."
        )
    shared = sorted({name for name in points if points.count(name) > 1})
    if shared:
        raise ValueError(f"{label} needs one point per operator; several share {shared}.")
    for name, functional in functionals.items():
        if not isinstance(functional, ExternalFunctional):
            raise TypeError(
                f"{label}[{name!r}] must be an ExternalFunctional, got {shown(functional)}."
            )
    if integrate_over is not None:
        raise ValueError(
            f"{label} chooses the integrated legs, so integrate_over must be None; "
            "TimeWeight() integrates a leg uniformly."
        )
    if prepared is not None:
        raise ValueError(f"{label} cannot be combined with prepared integrands.")
    unsupported = (
        "method='exact'" if method == "exact"
        else "n_gauss=RateGradedGL(...)" if isinstance(n_gauss, RateGradedGL)
        else "gl_error='enhanced'" if gl_error == "enhanced"
        else "n_gauss='auto' with read-outs" if isinstance(n_gauss, _AutoGL) and any(
            functional.readout is not None for functional in functionals.values())
        else None
    )
    if unsupported:
        raise NotImplementedError(f"{label} does not support {unsupported}.")
    if method == "gauss_legendre" and not isinstance(n_gauss, _AutoGL):
        _gauss_legendre_unit_rule(n_gauss)  # an exact zero would not read it
    if not math.isfinite(float(t_final)):
        raise ValueError(f"{label} needs a finite t_final, got {shown(t_final)}.")

    weights = {}
    for name, functional in functionals.items():
        where, weight = f"{label}[{name!r}]", functional.time_weight
        if weight is None:
            continue
        if max(weight.support[0] if weight.support else t_min, t_min) == -math.inf:
            raise ValueError(f"{where} starts at t_min=-inf; give it a finite support.")
        if external_times and name in external_times:
            raise ValueError(f"{where} has a time weight, so external_times cannot fix it.")
        if callable(weight.weight) and weight.t_final not in (None, "any", float(t_final)):
            raise ValueError(
                f"{where}: the weight is declared for t_final={weight.t_final!r}, "
                f"not for {float(t_final)!r}."
            )
        weights[name] = WeightedLeg.on_window(weight, t_min, float(t_final))
    return weights


def leg_readouts(
    functionals: Mapping, points: list, letters: list, n_components: int, component_pair: Any,
    label: str,
) -> tuple[tuple[dict, tuple[tuple[str, float], ...]], ...] | None:
    """The component tuples of the read-outs, with ``(point, coefficient)`` of each leg.

    ``points`` and ``letters`` are those of the observable's operators.  None
    without read-outs.  A tuple with a zero coefficient is left out, so there
    is none when some read-out is 0.  Call it after :func:`leg_weights`.
    """
    label = f"{label}: functionals"
    readouts = {
        name: functional.readout.coefficients for name, functional in functionals.items()
        if functional.readout is not None
    }
    if not readouts:
        return None
    missing = [name for name in points if name not in readouts]
    if missing:
        raise ValueError(
            f"{label} needs a read-out on every operator once one has it; {missing} have "
            "none.  A unit vector selects one component."
        )
    if component_pair is not None:
        raise ValueError(f"{label} sets the components with read-outs; component_pair must "
                         "be None.")
    for name in points:
        if len(readouts[name]) != n_components:
            raise ValueError(f"{label}[{name!r}]: a read-out needs {n_components} "
                             f"coefficients, got {len(readouts[name])}.")
    shared = sorted({letter for letter in letters if letter and letters.count(letter) > 1})
    if shared and n_components > 1:
        raise ValueError(f"{label}: the operators share the component letter {shared}, "
                         "which read-outs cannot sum separately.")
    tuples = []
    for indices in product(range(n_components), repeat=len(points)):
        factors = tuple((name, readouts[name][a]) for name, a in zip(points, indices, strict=True))
        if all(c for _, c in factors):
            tuples.append(({letter: a for letter, a in zip(letters, indices) if letter}, factors))
    return tuple(tuples)


def sweep_functionals(
    functionals: Mapping, points: list, letters: list, n_components: int, *,
    t_final_grid: list, component_pairs: Any, component_tuples: Any, label: str, **options: Any,
) -> tuple[tuple[str, ...], tuple | None, bool]:
    """The weighted legs and read-out tuples of a sweep, checked before the grid.

    ``options`` are those of :func:`leg_weights` except ``t_final``.  The flag
    says whether every grid point is an exact zero.
    """
    zero = True
    for t_final in t_final_grid:
        legs = leg_weights(functionals, points, label, t_final=t_final, prepared=None, **options)
        zero = zero and any(leg.is_zero for leg in legs.values())
    for name, functional in functionals.items():
        weight = functional.time_weight
        if len(t_final_grid) > 1 and weight is not None and callable(weight.weight) and (
                weight.t_final is None):
            raise ValueError(
                f"{label}: functionals[{name!r}]: a weight function is written for one end "
                "time; declare t_final='any' to use it at several (a number allows that one "
                "end time only)."
            )
    readouts = leg_readouts(functionals, points, letters, n_components, None, label)
    if readouts is not None and not (component_pairs is None and component_tuples is None):
        raise ValueError(f"{label}: functionals sets the components with read-outs; "
                         "component_pairs and component_tuples must be None.")
    return tuple(legs), readouts, zero or readouts == ()

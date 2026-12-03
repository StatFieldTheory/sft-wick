"""Exact moments of weighted and read-out external legs.

The reference of ``test_external_functionals.py``.  It imports only
``examples/reference/ito_moments.py``: no diagram, propagator or integrator of
the package is involved.

The process is ``dphi = (-A phi + F phi phi + eta + xi) dt + dW``, with
``phi(t_min) = 0``.  Every leg adds one state ``Z``:

* a weighted leg accumulates ``dZ = w(t) c . phi(t) dt``;
* a leg at a fixed time sets ``Z = c . phi`` at that time;
* a response leg drives ``dphi_b = w(t) c_b dt`` with a source whose first
  power is kept.

A weight is a sum of terms ``k tau^p E^q``, where the clock states
``tau = t - t_min`` and ``E = exp(-RATE t)`` obey ``dtau = dt`` and
``dE = -RATE E dt``.  The weights change only at the ends of their pieces, so
the hierarchy is solved segment by segment.  The moments one segment needs at
its start are the targets of the segment before it.

``expm_multiply`` truncates its series relative to the largest moment, and on a
short window the wanted moment is many orders smaller than the others.  When
the whole span of the legs is shorter than 1, the hierarchy is therefore solved
in variables of order one (:func:`_scales`).  A leg whose weight is much
narrower than that span is still less accurate: about 2e-10 for a width of 1e-6
in a span of 1.5.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import exp, prod, sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "reference"))
import ito_moments as im  # noqa: E402

#: Decay rate of the clock state ``E``.
RATE = 0.8

#: ``(k, p, q)`` stands for ``k tau^p E^q``.
Terms = tuple[tuple[float, int, int], ...]
Node = tuple[im.Monomial, im.Tag]


@dataclass(frozen=True)
class Leg:
    """One external leg.

    ``pieces`` holds ``(start, stop, terms)`` in absolute time; the weight is
    zero elsewhere.  ``time`` fixes a field leg instead.
    """

    readout: tuple[float, ...]
    pieces: tuple[tuple[float, float, Terms], ...] = ()
    time: float | None = None
    response: bool = False

    def __post_init__(self) -> None:
        if bool(self.pieces) == (self.time is not None):
            raise ValueError("a leg has either weight pieces or a fixed time")
        if self.response and self.time is not None:
            raise ValueError("a response leg needs weight pieces")

    def terms(self, start: float, stop: float) -> Terms:
        """The weight on ``[start, stop]``, which no piece end may divide."""
        return tuple(
            term for a, b, terms in self.pieces if a <= start and stop <= b for term in terms
        )


@dataclass(frozen=True, eq=False)
class Model:
    """The process.  With one point, both legs read the same ``phi``.

    ``colored = (lam, sigma_t, cross)``: stationary Ornstein-Uhlenbeck
    ``eta``, independent between components, with correlation ``cross``
    between the two points.  ``white``: covariance rate of ``dW``, common to
    the points.  ``source = (K, rates)``: ``xi_a(t) = xi_a exp(-rates_a tau)``
    common to the points, whose only cumulant is
    ``<xi_a xi_b xi_c> = K_abc``.
    """

    drift: np.ndarray
    quadratic: np.ndarray
    t_min: float
    points: int = 2
    colored: tuple[float, float, float] | None = None
    white: np.ndarray | None = None
    source: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def n(self) -> int:
        return len(self.drift)

    @property
    def size(self) -> int:
        return (2 * self.points + 1) * self.n + 4

    def phi(self, a: int, point: int) -> int:
        return point * self.n + a

    def eta(self, a: int, point: int) -> int:
        return (self.points + point) * self.n + a

    def xi(self, a: int) -> int:
        return 2 * self.points * self.n + a

    def total(self, leg: int) -> int:
        return self.size - 4 + leg

    @property
    def tau(self) -> int:
        return self.size - 2

    @property
    def decay(self) -> int:
        return self.size - 1


#: Tags count the powers of ``F``, of the third cumulant and of the response
#: source.  The third cumulant enters through the initial moments only.
NO_TAG, F_TAG, SOURCE_TAG = (0, 0, 0), (1, 0, 0), (0, 0, 1)


def _scales(model: Model, legs: tuple[Leg, ...], unit: float) -> tuple[np.ndarray, float]:
    """The size of each state, and of one power of ``F``, on a window ``unit`` long."""
    field = unit if model.white is None else sqrt(unit)
    scale = np.ones(model.size)
    scale[: model.points * model.n] = field
    scale[model.tau] = unit
    for index, leg in enumerate(legs):
        scale[model.total(index)] = field if leg.time is not None else unit * field
    return scale, unit * field


def _process(
    model: Model, legs: tuple[Leg, ...], start: float, stop: float, unit: float
) -> im.PolySDE:
    """The process on ``[start, stop]`` in scaled states, with time in units of ``unit``."""
    size, n = model.size, model.n
    scale, per_f = _scales(model, legs, unit)
    sde = im.PolySDE(D=size, n_tags=3)

    def add(target: int, value: float, *factors: int, tag: im.Tag = NO_TAG) -> None:
        if value != 0.0:
            value *= unit * prod(scale[k] for k in factors) / (scale[target] * per_f ** tag[0])
            sde.drift.append((target, float(value), im.unit(size, *factors), tag))

    for p in range(model.points):
        for a in range(n):
            for b in range(n):
                add(model.phi(a, p), -model.drift[a, b], model.phi(b, p))
                for c in range(n):
                    factors = model.phi(b, p), model.phi(c, p)
                    add(model.phi(a, p), model.quadratic[a, b, c], *factors, tag=F_TAG)
            if model.colored is not None:
                add(model.phi(a, p), 1.0, model.eta(a, p))
                add(model.eta(a, p), -1.0 / model.colored[1], model.eta(a, p))
            if model.source is not None:
                add(model.phi(a, p), 1.0, model.xi(a))
    if model.source is not None:
        for a in range(n):
            add(model.xi(a), -model.source[1][a], model.xi(a))
    add(model.tau, 1.0)
    add(model.decay, -RATE, model.decay)

    for index, leg in enumerate(legs):
        point = min(index, model.points - 1)
        for value, p_tau, p_decay in leg.terms(start, stop):
            clock = (model.tau,) * p_tau + (model.decay,) * p_decay
            for a, c in enumerate(leg.readout):
                if leg.response:
                    add(model.phi(a, point), value * c, *clock, tag=SOURCE_TAG)
                else:
                    add(model.total(index), value * c, *clock, model.phi(a, point))
    _add_noise(model, sde, unit / np.outer(scale, scale))
    return sde


def _add_noise(model: Model, sde: im.PolySDE, scaled: np.ndarray) -> None:
    for p in range(model.points):
        for q in range(model.points):
            for a in range(model.n):
                if model.colored is not None:
                    lam, sigma_t, cross = model.colored
                    rate = 2.0 * lam / sigma_t * (1.0 if p == q else cross)
                    pair = model.eta(a, p), model.eta(a, q)
                    rate *= float(scaled[pair])
                    sde.diffusion.append((*pair, rate, (0,) * model.size, NO_TAG))
                for b in range(model.n):
                    if model.white is not None and model.white[a, b] != 0.0:
                        pair = model.phi(a, p), model.phi(b, q)
                        rate = float(model.white[a, b] * scaled[pair])
                        sde.diffusion.append((*pair, rate, (0,) * model.size, NO_TAG))


def _initial(model: Model, node: Node) -> float:
    """``E[X^alpha]`` at ``t_min``: only ``eta``, ``xi`` and ``E`` are non-zero."""
    alpha, tag = node
    first_eta, first_xi = model.eta(0, 0), model.xi(0)
    etas = [k for k in range(first_eta, first_xi) for _ in range(alpha[k])]
    xis = [k for k in range(first_xi, model.total(0)) for _ in range(alpha[k])]
    others = (*alpha[:first_eta], *alpha[model.total(0):model.decay])
    if any(others) or tag != (0, len(xis) // 3, 0):
        return 0.0

    def eta_cumulant(block: tuple[int, ...]) -> float:
        if len(block) != 2 or model.colored is None:
            return 0.0
        (p, a), (q, b) = (divmod(k - first_eta, model.n) for k in block)
        lam, _, cross = model.colored
        return 0.0 if a != b else lam * (1.0 if p == q else cross)

    def xi_cumulant(block: tuple[int, ...]) -> float:
        if len(block) != 3 or model.source is None:
            return 0.0
        return float(model.source[0][tuple(k - first_xi for k in block)])

    return (
        exp(-RATE * model.t_min) ** alpha[model.decay]
        * im.moments_from_cumulants(eta_cumulant, etas)
        * im.moments_from_cumulants(xi_cumulant, xis)
    )


def _fixed(
    model: Model, legs: tuple[Leg, ...], node: Node, time: float
) -> list[tuple[float, Node]]:
    """``node`` just after ``time`` in terms of the moments just before it.

    ``Z`` of a leg at a fixed time has the scale of ``phi``.
    """
    terms = [(1.0, node[0])]
    for index, leg in enumerate(legs):
        total = model.total(index)
        if leg.time != time or node[0][total] == 0:
            continue
        point = min(index, model.points - 1)
        replaced = []
        for value, alpha in terms:
            for a, c in enumerate(leg.readout):
                beta = list(alpha)
                beta[total] -= 1
                beta[model.phi(a, point)] += 1
                replaced.append((value * c, tuple(beta)))
        terms = replaced
    return [(value, (alpha, node[1])) for value, alpha in terms]


def _sources(sde: im.PolySDE, targets: Iterable[Node]) -> set[Node]:
    """Every moment that the hierarchy of ``targets`` involves."""
    found: set[Node] = set()
    queue = list(targets)
    while queue:
        node = queue.pop()
        if node in found:
            continue
        found.add(node)
        for beta, _, tag in sde.generator(node[0]):
            left = tuple(k - t for k, t in zip(node[1], tag))
            if min(left) >= 0:
                queue.append((beta, left))
    return found


def _check(
    model: Model, legs: tuple[Leg, ...], fields: list[int], f: int, k: int
) -> None:
    """Refuse every input that the states above cannot represent."""
    if len(legs) != 2 or not fields:
        raise ValueError("the reference takes two legs, at least one of them a field leg")
    if len(fields) < 2 and model.points != 1:
        raise ValueError("R joins points at one position: a response leg needs points=1")
    if any(len(leg.readout) != model.n for leg in legs):
        raise ValueError(f"every read-out needs {model.n} coefficients")
    if f < 0 or k < 0 or (k and model.source is None):
        raise ValueError("f and k count powers, and k needs a source")


def weighted_moment(model: Model, legs: Mapping[str, Leg], *, f: int = 0, k: int = 0) -> float:
    """The coefficient of ``F^f K^k`` of the product of two legs.

    The legs are taken in the order of ``legs``: the first one reads the
    first point.
    """
    ordered = tuple(legs.values())
    fields = [i for i, leg in enumerate(ordered) if not leg.response]
    _check(model, ordered, fields, f, k)
    edges = sorted(
        {model.t_min}
        | {leg.time for leg in ordered if leg.time is not None}
        | {edge for leg in ordered for a, b, _ in leg.pieces for edge in (a, b)}
    )
    if edges[0] < model.t_min or any(leg.time == model.t_min for leg in ordered):
        raise ValueError("pieces start at t_min or later, and fixed times are later")

    unit = min(1.0, edges[-1] - model.t_min)
    target = (
        im.unit(model.size, *(model.total(i) for i in fields)),
        (f, k, len(ordered) - len(fields)),
    )
    wanted, steps = {target}, []
    for start, stop in zip(edges[-2::-1], edges[:0:-1]):
        change = {node: _fixed(model, ordered, node, stop) for node in wanted}
        targets = {node for terms in change.values() for _, node in terms}
        sde = _process(model, ordered, start, stop, unit)
        steps.append((sde, (stop - start) / unit, sorted(targets), change))
        wanted = _sources(sde, targets)

    values = {node: _initial(model, node) for node in wanted}
    for sde, length, targets, change in reversed(steps):
        solved = im.solve(sde, targets, [length],
                          initial=lambda alpha, tag, known=values: known[(alpha, tag)])
        values = {
            node: sum(c * float(solved[source][0]) for c, source in terms)
            for node, terms in change.items()
        }
    scale, per_f = _scales(model, ordered, unit)
    return values[target] * prod(float(scale[model.total(i)]) for i in fields) * per_f**f

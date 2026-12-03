"""Weights, models and calls shared by the tests of weighted external legs.

The parameters force no symmetry: ``F`` has no index symmetry, the rates and
read-outs differ between components and legs, ``t_min`` is not 0, one weight
changes sign and another jumps.  The dense model covers a non-normal matrix R,
white noise, and an order-0 covariance that is not symmetric in its components,
so it shows a transposed read-out at order 0 as well.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

import sft_wick as sw
import sft_wick._factorized_coupling as factorized
import sft_wick.evaluate as ev
from tests._weighted_reference import RATE, Leg, Model, Terms, weighted_moment
from tests.test_matrix_r_batched import A_DENSE, F_TENSOR, S_WHITE, DenseR, DenseWhiteC
from tests.test_matrix_r_batched import T_MIN as T_DENSE

T_MIN, T_END, T_LATE = 0.5, 2.0, 2.6
GAMMA = np.array([1.0, 1.7])
LAM, SIGMA_T, SIGMA_X, DISTANCE = 0.5, 0.6, 0.9, 0.4
CROSS = math.exp(-DISTANCE / SIGMA_X)
F = np.array([[[0.30, -0.45], [0.20, 0.15]], [[-0.25, 0.40], [0.35, -0.20]]])
K = np.array([[[0.20, -0.10], [-0.10, 0.15]], [[-0.10, 0.15], [0.15, -0.25]]])
K_RATES = np.array([0.3, 0.9])

READOUTS = {"x": (1.0, -0.4), "y": (0.3, 1.0)}
GL12 = {"method": "gauss_legendre", "n_gauss": 12}


@dataclass(frozen=True)
class Weight:
    """One weight, as the package's function and as the reference's pieces."""

    function: Callable[[np.ndarray], np.ndarray] | float
    pieces: tuple[tuple[float, float, Terms], ...]
    support: tuple[float, float] | None = None
    breakpoints: tuple[float, ...] = ()


def smooth(function, terms, start=T_MIN, stop=T_END, **declared):
    return Weight(function, ((start, stop, terms),), **declared)


def quadratic(t):
    return (t - T_MIN) ** 2


def decay(t):
    return np.exp(-RATE * t)


def signed(t):
    return t - 1.2


def step(t):
    return np.where(t < 1.1, 1.0, 2.5)


FLAT_TERMS: Terms = ((1.0, 0, 0),)
#: ``t - 1.2`` in terms of ``tau = t - T_MIN``.
SIGNED_TERMS: Terms = ((1.0, 1, 0), (T_MIN - 1.2, 0, 0))
FLAT = smooth(1.0, FLAT_TERMS)
QUADRATIC = smooth(quadratic, ((1.0, 2, 0),))
DECAY = smooth(decay, ((1.0, 0, 1),))
SIGNED = smooth(signed, SIGNED_TERMS)
STEP = Weight(
    step,
    ((T_MIN, 1.1, FLAT_TERMS), (1.1, T_END, ((2.5, 0, 0),))),
    breakpoints=(1.1,),
)


STEP_ON_SUPPORT = Weight(
    step,
    ((0.7, 1.1, FLAT_TERMS), (1.1, 1.6, ((2.5, 0, 0),))),
    support=(0.7, 1.6),
    breakpoints=(1.1,),
)


@dataclass(frozen=True, eq=False)
class Case:
    """An expansion, its propagators and the reference's model of them."""

    expansion: sw.Expansion
    props: object
    model: Model
    positions: dict[str, float]
    responses: frozenset[str] = frozenset()
    #: The power of the third cumulant; the diagrams are then the FK ones.
    k: int = 0


def noise():
    return sw.GaussianNoise(
        kappa2=sw.SeparableTranslation(
            temporal=sw.ExponentialTemporal(lam=LAM, sigma_t=SIGMA_T),
            spatial=sw.ExponentialSpatial(sigma_x=SIGMA_X),
        )
    )


@lru_cache(maxsize=None)
def colored(orders=(0, 2), t_min=T_MIN, t_max=T_LATE):
    system = sw.System(
        field=sw.FieldSpec("phi", n_components=2),
        linear=sw.DiagonalA(gamma=list(GAMMA)),
        noise=noise(),
        vertices=[sw.LocalVertex("F", F)],
        t_min=t_min,
    )
    return Case(
        system.expand(("phi_a(x)", "phi_b(y)"), orders=list(orders), progress=False),
        system.propagators(t_max=t_max, n_grid_t=8, c_closed_form_only=True, progress=False),
        Model(np.diag(GAMMA), F, t_min, colored=(LAM, SIGMA_T, CROSS)),
        {"x": 0.0, "y": DISTANCE},
    )


@lru_cache(maxsize=None)
def dense(observable=("phi_a(x)", "phi_b(y)")):
    """Non-normal dense drift and correlated white noise; one noise at every point."""
    system = sw.System(
        field=sw.FieldSpec("phi", n_components=2),
        linear=sw.ExplicitR(DenseR(), iso_R=False),
        noise=sw.GaussianNoise(
            kappa2=sw.SeparableTranslation(
                temporal=sw.ExponentialTemporal(lam=0.0, sigma_t=1.0),
                spatial=sw.GaussianSpatial(1.0),
            ),
            sigma2=sw.ConstantImpulse(S_WHITE.tolist()),
        ),
        vertices=[sw.LocalVertex("F", F_TENSOR)],
        t_min=T_DENSE,
    )
    return Case(
        system.expand(observable, orders=[0, 2], diag_R=False, diag_C=False, progress=False),
        system.propagators(
            t_max=T_LATE, c_closed_form=DenseWhiteC(), c_closed_form_only=True,
            c_closed_form_vectorized=True, diag_C=False, progress=False,
        ),
        Model(A_DENSE, F_TENSOR, T_DENSE, points=1, white=S_WHITE),
        {"x": 0.0, "y": 0.0},
        frozenset(leg[-2] for leg in observable if leg.startswith("psi")),
    )


@dataclass(frozen=True)
class ContractedSource:
    """The third cumulant of ``xi_a exp(-K_RATES_a tau)``, contracted with R."""

    has_coincident_time_kinks = False

    def __call__(self, positions, times):
        tau = np.asarray(times, dtype=float) - T_MIN
        rates, gamma = K_RATES.reshape(2, 1, 1), GAMMA.reshape(2, 1, 1)
        g = (np.exp(-rates * tau) - np.exp(-gamma * tau)) / (gamma - rates)
        return np.einsum("abc,as,bs,cs->sabc", K, g[:, 0], g[:, 1], g[:, 2])


@lru_cache(maxsize=None)
def callable_coupling(coupling=ContractedSource(), f=F.tobytes()):
    """A time-dependent third cumulant, given as a callable of the partner times."""
    vertex = np.frombuffer(f).reshape(F.shape)
    system = sw.System(
        field=sw.FieldSpec("phi", n_components=2),
        linear=sw.DiagonalA(gamma=list(GAMMA)),
        noise=noise(),
        vertices=[sw.LocalVertex("F", vertex)],
        nonlocal_vertices=[
            sw.NonLocalVertex("K", order=3, coupling=coupling,
                              coupling_vectorized=True, already_R_contracted=True)
        ],
        t_min=T_MIN,
    )
    return Case(
        system.expand(("phi_a(x)", "phi_b(y)"), orders=[2], progress=False),
        system.propagators(t_max=T_LATE, n_grid_t=8, c_closed_form_only=True, progress=False),
        Model(np.diag(GAMMA), vertex, T_MIN, colored=(LAM, SIGMA_T, CROSS),
              source=(K, K_RATES)),
        {"x": 0.0, "y": DISTANCE},
        k=1,
    )


def evaluate_options(case, weights, order, t_final):
    fixed = {leg: time for leg, time in weights.items() if not isinstance(time, Weight)}
    return {
        "positions": case.positions,
        "t_final": t_final,
        "orders": [order],
        **({"external_times": fixed} if fixed else {}),
        **({"vertex_types": "FK"} if case.k else {}),
    }


def reference(case, weights, *, order, readouts=READOUTS):
    legs = {
        leg: Leg(readouts[leg], weight.pieces, response=leg in case.responses)
        if isinstance(weight, Weight)
        else Leg(readouts[leg], time=weight)
        for leg, weight in weights.items()
    }
    return weighted_moment(case.model, legs, f=order - case.k, k=case.k)


def dense_weight(weight):
    """``weight`` on the dense model's window, which starts at ``T_DENSE``."""
    (_, stop, _), = weight.pieces
    terms = {
        signed: ((1.0, 1, 0), (T_DENSE - 1.2, 0, 0)),
        decay: ((1.0, 0, 1),),
    }[weight.function]
    return replace(weight, pieces=((T_DENSE, stop, terms),))


COLORED = {"x": SIGNED, "y": DECAY}
DENSE = {"x": dense_weight(SIGNED), "y": dense_weight(DECAY)}


def response_leg():
    return dense(("phi_a(x)", "psi_b(y)"))


def record_contractions(monkeypatch):
    """Whether each backend call contracted, or fell back to ``ordered``."""
    calls = []

    def counted(original):
        def call(*args):
            values = original(*args)
            calls.append(values is not None)
            return values

        return call

    for module, name in ((ev, "try_static_contraction"), (factorized, "_contract")):
        monkeypatch.setattr(module, name, counted(getattr(module, name)))
    return calls

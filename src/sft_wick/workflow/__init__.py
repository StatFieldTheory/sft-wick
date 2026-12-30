"""High-level user-facing workflow API.

Example::

    import sft_wick as sw
    import numpy as np

    F = np.zeros((2, 2, 2))
    F[0, 1, 1] = 1.0
    F[1, 0, 1] = F[1, 1, 0] = 0.5

    system = sw.System(
        field=sw.FieldSpec("phi", n_components=2),
        linear=sw.DiagonalA(gamma=[1.0, 1.0]),
        # Pass the BARE F tensor; the wrapper applies the MSR
        # factor (F_MSR = −i · F) automatically.
        vertices=[sw.LocalVertex("F", coupling=F)],
        noise=sw.GaussianNoise(kappa2=sw.SeparableTranslation(
            temporal=sw.ExponentialTemporal(lam=0.05, sigma_t=0.3),
            spatial=sw.ExponentialSpatial(sigma_x=1.0),
        )),
    )

    expansion = system.expand(("phi_a(x)", "phi_b(y)"),
                              orders=[0, 2, 4])
    props     = system.propagators(t_max=15.0, n_grid_t=60)

    sweep = expansion.sweep(
        props,
        positions_grid={"x": [0.0], "y": [0.0, 0.5, 1.0, 2.5]},
        t_final_grid=[1.0, 15.0],
        component_pairs=[(0, 0), (1, 1)],
    )

    print(sweep.totals())
"""

from .config import ConfigError, ConfigWarning
from .expansion import Expansion
from .functionals import ExternalFunctional, Readout, TimeWeight
from .propagators import Propagators, propagators_from_cache
from .r_contracted import build_R_contracted_callable
from .result import Result, SweepResult
from .specs import (
    ConstantImpulse,
    CustomImpulse,
    CustomKernel,
    DampedCosineTemporal,
    DiagonalA,
    ExplicitR,
    ExponentialSpatial,
    ExponentialTemporal,
    FieldSpec,
    GaussianNoise,
    GaussianSpatial,
    GaussianTemporal,
    GeneralKappa2,
    Kappa2,
    LegendreAngular,
    LinearOp,
    LocalVertex,
    Matern32Temporal,
    MultiplicativeImpulse,
    NonLocalVertex,
    SeparableRotation,
    SeparableTranslation,
    Sigma2,
    TabulatedR,
    TabulatedC,
)
from .system import System
from ._initial_state import InitialState
from ._driving import Continuous, Cumulant, EqualTime, FixedTime
from ._grouped import ColouredMultiplicativeNoise, GroupedVertex
from ._kramers_moyal import KramersMoyalVertex
from ._markov_embedding import EmbeddedProcess, ErlangDelay, PronyMemory, embed_system

__all__ = [
    "propagators_from_cache",
    "build_R_contracted_callable",
    "ConfigError",
    "ConfigWarning",
    "ConstantImpulse",
    "CustomImpulse",
    "CustomKernel",
    "DampedCosineTemporal",
    "DiagonalA",
    "Expansion",
    "ExternalFunctional",
    "ExplicitR",
    "ExponentialSpatial",
    "ExponentialTemporal",
    "FieldSpec",
    "GaussianNoise",
    "GaussianSpatial",
    "GaussianTemporal",
    "GeneralKappa2",
    "Kappa2",
    "LegendreAngular",
    "LinearOp",
    "LocalVertex",
    "Matern32Temporal",
    "MultiplicativeImpulse",
    "NonLocalVertex",
    "GroupedVertex",
    "ColouredMultiplicativeNoise",
    "InitialState",
    "Continuous",
    "Cumulant",
    "EqualTime",
    "FixedTime",
    "KramersMoyalVertex",
    "EmbeddedProcess",
    "ErlangDelay",
    "PronyMemory",
    "embed_system",
    "Propagators",
    "Readout",
    "Result",
    "SeparableRotation",
    "SeparableTranslation",
    "Sigma2",
    "TabulatedR",
    "TabulatedC",
    "SweepResult",
    "System",
    "TimeWeight",
]

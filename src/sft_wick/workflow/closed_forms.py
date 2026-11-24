"""Adapt a workflow system to the native closed-form covariance."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

from .._core import closed_forms as _native_closed_forms
from .._module_aliases import forward_writes as _forward_writes
from .._core.closed_forms import (
    ClosedFormC as ClosedFormC,
    _OU_CSE_MIN_NORMAL as _OU_CSE_MIN_NORMAL,
    _OU_CSE_SMALL_ARGUMENT as _OU_CSE_SMALL_ARGUMENT,
    _OU_CSE_TAYLOR as _OU_CSE_TAYLOR,
    _OU_CSE_TINY_RATE as _OU_CSE_TINY_RATE,
    _PHI_SMALL_RATE as _PHI_SMALL_RATE,
    _PSI_TAYLOR as _PSI_TAYLOR,
    _dexp as _dexp,
    _ou_cse_small_square as _ou_cse_small_square,
    _ou_cse_square as _ou_cse_square,
    _ou_cse_underflow as _ou_cse_underflow,
    _ou_exponential_phi_cse as _ou_exponential_phi_cse,
    _ou_integrated_exp as _ou_integrated_exp,
    _phi_at_small_rates as _phi_at_small_rates,
    _phi_closed as _phi_closed,
    _psi as _psi,
    _resolve_positions as _resolve_positions,
    _separation as _separation,
    ou_exponential_phi as ou_exponential_phi,
    ou_white_psi as ou_white_psi,
)
from .._core.stationary_c import (
    damped_cosine_phi as damped_cosine_phi,
    gaussian_phi as gaussian_phi,
    matern32_phi as matern32_phi,
)
from .specs import (
    ConstantImpulse,
    DampedCosineTemporal,
    DiagonalA,
    ExponentialTemporal,
    GaussianTemporal,
    Matern32Temporal,
    MultiplicativeImpulse,
    SeparableTranslation,
)
from ._native_protocol import capture_native_protocol as _capture_native_protocol


def builtin_closed_form_for(system: Any, *, ou_cse: bool = False) -> ClosedFormC | None:
    """Return the built-in closed form for ``system`` if its kernel family
    admits one, else ``None``.

    The conditions are exactly those listed in the module docstring; any
    escape hatch (``explicit_R``, :class:`ExplicitR`, a callable ``gamma``,
    a custom temporal kernel, a :class:`CustomImpulse`) disables
    the closed form and the caller falls back to quadrature.
    """
    if getattr(system, "explicit_R", None) is not None:
        return None
    linear = system.linear
    if not isinstance(linear, DiagonalA) or callable(linear.gamma):
        return None
    gamma = np.atleast_1d(np.asarray(linear.gamma, dtype=float))
    if gamma.ndim != 1 or not np.all(np.isfinite(gamma)) or np.any(gamma < 0):
        return None
    N = int(system.n_components)
    # Mirror the model that ``System.build_propagator_model`` builds: when
    # ``DiagonalA`` judges the rates equal it lowers to a scalar R with
    # ``gamma[0]`` for EVERY component.  The closed form must describe that
    # model, not the raw list.
    if linear.is_iso_R:
        gamma = np.full(N, float(gamma[0]))
    kappa2 = system.noise.kappa2
    if not isinstance(kappa2, SeparableTranslation):
        return None
    temporal = kappa2.temporal
    kinds = (
        (ExponentialTemporal, "exponential"),
        (GaussianTemporal, "gaussian"),
        (Matern32Temporal, "matern32"),
        (DampedCosineTemporal, "damped_cosine"),
    )
    kind = next((name for cls, name in kinds if type(temporal) is cls), None)
    if kind is None or (ou_cse and kind != "exponential"):
        return None
    if not np.isfinite(temporal.lam):
        return None

    if gamma.shape[0] == 1 and N > 1:
        gamma = np.repeat(gamma, N)
    if gamma.shape[0] != N:
        return None

    sigma2 = system.noise.sigma2
    sigma2_tuple: tuple | None
    if sigma2 is None:
        sigma2_tuple = None
    elif isinstance(sigma2, (ConstantImpulse, MultiplicativeImpulse)):
        # A MultiplicativeImpulse enters C through D0 = g0 g0ᵀ only; its
        # φ-dependent part is vertices.
        amp = np.asarray(sigma2.amplitude, dtype=float)
        mat = float(amp) * np.eye(N) if amp.ndim == 0 else amp
        sigma2_tuple = tuple(tuple(float(v) for v in row) for row in mat)
    else:
        return None

    return ClosedFormC(
        gamma=tuple(float(g) for g in gamma),
        lam=float(temporal.lam),
        sigma_t=float(temporal.sigma_t),
        spatial=kappa2.spatial,
        sigma2=sigma2_tuple,
        t_min=float(system.t_min),
        has_diagonal_kink=kind != "gaussian" or sigma2_tuple is not None,
        temporal_kind=kind,
        omega=float(temporal.omega) if kind == "damped_cosine" else 0.0,
        ou_cse=ou_cse,
    )


_NATIVE_CALLABLE_PROTOCOL = _capture_native_protocol(globals(), ("ClosedFormC",))


_forward_writes(sys.modules[__name__], {
    "_phi_at_small_rates": (_native_closed_forms,),
    "_phi_closed": (_native_closed_forms,),
})

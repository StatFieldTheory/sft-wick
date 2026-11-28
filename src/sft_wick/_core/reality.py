"""Real projection of MSR diagram amplitudes and isotropic covariance checks."""

from __future__ import annotations

from math import isfinite
from typing import Any

import numpy as np

#: Relative departure above which two component values are different: the
#: spread of the diagonal or an off-diagonal entry of an index-free C, and
#: the spread of the rates of a :class:`~sft_wick.workflow.DiagonalA`.  It
#: has no absolute floor, so small values are told apart like large ones.
_ISO_C_RTOL = 1e-9


def _has_complex_values(array: np.ndarray) -> bool:
    """Detect complex inputs before converting a physical array to float."""
    return np.iscomplexobj(array) or (
        array.dtype.kind == "O" and any(np.iscomplexobj(item) for item in array.flat)
    )


def _real_response_array(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if _has_complex_values(array):
        raise ValueError("R_time must return real values for a real field.")
    return array


def _departs_relative(values: Any, reference: Any) -> Any:
    """Where ``values`` differ from ``reference`` by more than
    :data:`_ISO_C_RTOL` of ``reference``.  A NaN does not count as a
    departure; callers that must refuse one test it themselves."""
    return np.abs(values - reference) > _ISO_C_RTOL * np.abs(reference)


def _isotropic_C(C: Any, *, batched: bool = False) -> Any:
    """The value ``c`` an index-free C propagator stands for.

    ``compute_moment(..., iso_C=True)`` strips the equal component indices
    from a C propagator and keeps any index sum in the coupling, so the
    factor left for the propagator is ``c`` in ``C_ab = δ_ab c``.  Up to
    0.4.2 every evaluator multiplied by the trace ``N c`` instead, N times
    too large per C propagator.

    Each point is judged against its own diagonal, so the verdict does not
    depend on which samples share a batch.

    Args:
        C: ``(N,)`` diagonal or ``(N, N)`` matrix at one point; with
            ``batched=True``, ``(n, N)`` or ``(n, N, N)``.

    Returns:
        ``c``: a scalar, or ``(n,)`` with ``batched=True``.

    Raises:
        ValueError: if C is not a multiple of the identity, so that no
            single ``c`` exists.
    """
    arr = np.asarray(C)
    if not batched:
        arr = arr[None, ...]
    if arr.ndim == 3:
        diag = np.diagonal(arr, axis1=1, axis2=2)
        off = np.abs(arr - diag[:, :, None] * np.eye(arr.shape[1]))
    elif arr.ndim == 2:
        diag, off = arr, None
    else:
        raise ValueError(
            f"C must have shape (N,) or (N, N) per point; got "
            f"{np.asarray(C).shape} (batched={batched})."
        )
    c = diag.mean(axis=1)
    if np.any(_departs_relative(diag, c[:, None])) or (
        off is not None and np.any(off > _ISO_C_RTOL * np.abs(c)[:, None, None])
    ):
        raise ValueError(
            "an index-free C propagator (compute_moment(..., iso_C=True)) "
            "stands for C_ab = δ_ab c, but this C is not a multiple of the "
            f"identity to {_ISO_C_RTOL:g} relative.  Build the terms with "
            "iso_C=False."
        )
    return c if batched else c[0]

_REALITY_TOL = 1e-9
#: Values below this magnitude are treated as an exact zero (a diagram that
#: cancelled), so a denormal-scale imaginary residue never raises.
_REALITY_FLOOR = 1e-290


def _residue_negligible(worst: float, scale: float) -> bool:
    """Whether an imaginary part of size ``worst`` may be dropped from a value
    whose real part has size ``scale``.  The rule of every reality projection,
    scalar or batched.  A NaN in either is never negligible."""
    return (
        worst == 0.0
        or max(worst, scale) <= _REALITY_FLOOR
        or worst <= _REALITY_TOL * scale
    )


def _finite_or_raise(value: float, where: str) -> float:
    """``value``, refused when it is not finite.

    The batched integrators add their samples without the per-sample
    projection of the scalar loop, so a NaN or an infinity in the samples
    arrives here in their total.
    """
    if isfinite(value):
        return value
    raise ValueError(
        f"Diagram integrand{where} evaluated to {value!r}.  A position, a time "
        f"or a propagator of this integral is not finite."
    )


def _real_or_raise(
    value, e_psi: int = 0, *, scale: float = 0.0, where: str = ""
) -> float:
    """Project a diagram value onto the reals **without guessing a sign**.

    By the MSR reality theorem (see
    :meth:`~sft_wick.perturbation.DiagramTerm.observable_phase_factor`) a
    diagram equals ``i**(-E_psi)`` times a real number, provided each vertex
    coupling carries the ``(+/-i)**n_psi`` factor demanded by
    ``<phi psi> = -i R``.  Rotating by ``i**E_psi`` therefore lands exactly on
    the real axis.

    Anything left over is a mis-specified action, most often a missing MSR
    factor on a multi-psi vertex, for which the required coefficient is
    ``-(i**m)/m!`` (see ``NonLocalVertex.msr_factor``).  That is reported, not
    silently turned into ``abs()`` (which flips the sign of negative
    contributions) or into ``0`` (which reads as "no contribution").

    Args:
        value: raw complex diagram value.
        e_psi: number of external response legs of the observable.
        scale: magnitude of the largest summand contributing to ``value``, so
            the test stays well posed when the diagram cancels to near zero.
        where: short context string included in the error message.
    """
    z = complex(value) * (1j ** int(e_psi))
    re_, im_ = z.real, z.imag
    if _residue_negligible(abs(im_), max(abs(re_), abs(scale))):
        return re_
    raise ValueError(
        f"Diagram integrand{where} evaluated to {value!r}; after the "
        f"i**E_psi rotation (E_psi={e_psi}) it is {z!r}, whose imaginary part "
        f"is not negligible at {_REALITY_TOL:g} relative tolerance. Each "
        f"vertex coupling must carry the (+/-i)**n_psi factor demanded by "
        f"<phi psi> = -i R; for an m-leg all-psi vertex that factor is "
        f"-(i**m)/m! (see NonLocalVertex.msr_factor). Passing a real coupling "
        f"where an imaginary one is required is the usual cause."
    )

def _batch_reality_sizes(re_: np.ndarray, im_: np.ndarray) -> tuple[float, float]:
    """``(scale, worst)``: the largest ``|Re|`` and ``|Im|`` of a batch."""
    scale = float(np.max(np.abs(re_))) if re_.size else 0.0
    worst = float(np.max(np.abs(im_))) if im_.size else 0.0
    return scale, worst


def _batch_reality_error(
    worst: float, scale: float, e_psi: int, where: str
) -> ValueError:
    return ValueError(
        f"Diagram integrand batch{where} has a non-negligible imaginary part "
        f"after the i**E_psi rotation (E_psi={e_psi}): worst |Im| = {worst:.3e} "
        f"against |Re| scale {scale:.3e}.  Check the coupling's phase "
        f"convention: the MSR reality theorem gives i**(-E_psi) x real only "
        f"when each vertex coupling carries (+-i)**n_psi(v)."
    )


def _real_batch_or_raise(values, e_psi: int = 0, *, where: str = "") -> np.ndarray:
    """Array counterpart of :func:`_real_or_raise`.

    The dynamic-coupling batch sites took a bare ``np.real(...)`` after the
    ``i**E_psi`` rotation, so a mis-specified action (a real coupling where
    the MSR convention wants an imaginary one, say) silently lost its
    imaginary part instead of being reported.  That is a hole in the reality
    projection on precisely the feature this branch adds.

    Vectorised so a per-sample batch is checked in one pass: the batch is
    one value of :func:`_residue_negligible`, with its largest ``|Re|`` as
    the scale, the ``scale`` argument of the scalar helper.  Judging element
    by element would reject legitimate near-zero samples inside an otherwise
    healthy batch.
    """
    z = np.asarray(values) * (1j ** int(e_psi))
    re_ = np.real(z)
    im_ = np.imag(z)
    if not np.any(im_):
        return re_
    scale, worst = _batch_reality_sizes(re_, im_)
    if _residue_negligible(worst, scale):
        return re_
    raise _batch_reality_error(worst, scale, e_psi, where)


class _BatchRealityAccumulator:
    """Keep the original whole-leaf dynamic phase check across GL chunks.

    Statistics are over raw contracted couplings, before propagators or
    Jacobians, separately for every surviving component assignment. No node
    arrays or callable results survive the current chunk.
    """

    def __init__(self):
        self._stats: dict[tuple, tuple[float, float, int, str]] = {}

    def project(self, values, e_psi, where, key):
        z = np.asarray(values) * (1j ** int(e_psi))
        re_ = np.real(z)
        im_ = np.imag(z)
        scale, worst = _batch_reality_sizes(re_, im_)
        old_scale, old_worst, _, _ = self._stats.get(key, (0.0, 0.0, 0, ""))
        # np.maximum preserves NaN as a full-batch np.max would.
        self._stats[key] = (
            float(np.maximum(old_scale, scale)),
            float(np.maximum(old_worst, worst)),
            int(e_psi),
            where,
        )
        return re_

    def validate(self):
        for scale, worst, e_psi, where in self._stats.values():
            if not _residue_negligible(worst, scale):
                raise _batch_reality_error(worst, scale, e_psi, where)


_BATCH_REALITY_PROJECT = _BatchRealityAccumulator.project

"""Gaussian Fisher information for moment estimators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular


@dataclass(frozen=True, eq=False)
class FisherResult:
    """Information terms and local parameter covariance, when identifiable."""

    mean: np.ndarray
    covariance: np.ndarray
    total: np.ndarray
    rank: int
    parameter_covariance: np.ndarray | None


def _real_finite(matrix, name):
    values = np.asarray(matrix)
    if values.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numbers")
    values = values.astype(np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite")
    return values


def _symmetric(matrix, name):
    transpose = matrix.swapaxes(-1, -2)
    if np.array_equal(matrix, transpose):
        return matrix
    scale = np.maximum(np.abs(matrix), np.abs(transpose))
    scale = np.where(scale == 0, 1.0, scale)
    if np.any(np.abs(matrix / scale - transpose / scale) > 16.0 * np.finfo(float).eps):
        raise ValueError(f"{name} must be symmetric")
    return np.where(matrix == transpose, matrix, 0.5 * matrix + 0.5 * transpose)


def _snapshot(matrix):
    return np.frombuffer(matrix.tobytes(), dtype=matrix.dtype).reshape(matrix.shape)


def _require_positive_semidefinite(matrix, name):
    diagonal = np.diag(matrix)
    positive = diagonal > 0
    # PSD requires nonnegative variances and a zero row wherever its
    # variance is zero. Apply the eigenvalue tolerance in correlation units.
    if np.any(diagonal < 0) or np.any(matrix[~positive] != 0):
        raise ValueError(f"{name} must be positive semidefinite")
    if not np.any(positive):
        return
    standard = np.sqrt(diagonal[positive])
    larger = np.maximum(standard[:, None], standard)
    smaller = np.minimum(standard[:, None], standard)
    with np.errstate(over="ignore", under="ignore"):
        correlation = (matrix[np.ix_(positive, positive)] / larger) / smaller
    tolerance = np.finfo(float).eps * len(standard)
    if (not np.all(np.isfinite(correlation)) or np.any(np.abs(correlation) > 1 + 2 * tolerance)
            or np.linalg.eigvalsh(correlation)[0] < -tolerance * len(standard)):
        raise ValueError(f"{name} must be positive semidefinite")


def fisher(mean_jacobian, covariance, *, covariance_jacobian=None,
           theory_covariance=None) -> FisherResult:
    r"""Information of a Gaussian likelihood for moment summary statistics.

    Supply the mean derivative as ``(n_statistics, n_parameters)`` and the
    derivative of the total covariance, if it varies, as
    ``(n_parameters, n_statistics, n_statistics)``. A fixed theory covariance
    contributes only to the likelihood covariance. The mean term is
    :math:`J^T C^{-1}J` and the covariance term is
    :math:`\tfrac12 \mathrm{tr}(C^{-1} C_{,i} C^{-1} C_{,j})`.
    Numerical rank is assessed after scaling each parameter's whitened
    derivative to unit maximum magnitude. Returned matrices use the input
    parameter units.
    """
    jac = _real_finite(mean_jacobian, "mean_jacobian")
    if jac.ndim != 2 or not all(jac.shape):
        raise ValueError("mean_jacobian must have shape (n_statistics, n_parameters)")
    n_stats, n_params = jac.shape
    scale = _real_finite(covariance, "covariance")
    if scale.shape != (n_stats, n_stats):
        raise ValueError("covariance shape must match n_statistics")
    scale = _symmetric(scale, "covariance")
    observation_factor = None
    if theory_covariance is not None:
        _require_positive_semidefinite(scale, "covariance")
        theory = _real_finite(theory_covariance, "theory_covariance")
        if theory.shape != scale.shape:
            raise ValueError("theory covariance must have the sampling covariance's shape")
        theory = _symmetric(theory, "theory_covariance")
        _require_positive_semidefinite(theory, "theory_covariance")
        with np.errstate(over="ignore"):
            total_covariance = scale + theory
        if not np.all(np.isfinite(total_covariance)):
            # Rescale observations whose combined variance overflows. For
            # PSD covariances, an overflowing entry touches such a row.
            units = np.where(np.isfinite(np.diag(total_covariance)), 1.0, 0.5)
            observation_factor = units[:, None] * units
            total_covariance = scale * observation_factor + theory * observation_factor
            jac = jac * units[:, None]
        scale = total_covariance
    try:
        chol = np.linalg.cholesky(scale)
    except np.linalg.LinAlgError as error:
        raise ValueError("total covariance must be positive definite") from error

    whitened = solve_triangular(chol, jac, lower=True)
    mean_information = whitened.T @ whitened
    cov_information = np.zeros_like(mean_information)
    design = whitened
    if covariance_jacobian is not None:
        gradient = _real_finite(covariance_jacobian, "covariance_jacobian")
        if gradient.shape != (n_params, n_stats, n_stats):
            raise ValueError("covariance_jacobian must have shape (n_parameters, n_statistics, n_statistics)")
        gradient = _symmetric(gradient, "covariance_jacobian")
        if observation_factor is not None:
            gradient = gradient * observation_factor
        work = []
        for derivative in gradient:
            left = solve_triangular(chol, derivative, lower=True)
            both = solve_triangular(chol, left.T, lower=True)
            work.append(both.ravel())
        matrix = np.stack(work) / np.sqrt(2.0)
        cov_information = matrix @ matrix.T
        design = np.vstack((whitened, matrix.T))
    total = mean_information + cov_information
    if (not np.all(np.isfinite(total))
            or np.any((np.diag(total) == 0.0) & np.any(design != 0.0, axis=0))):
        raise ValueError("information is outside the binary64 range; rescale the parameters")
    column_scale = np.max(np.abs(design), axis=0)
    column_scale[column_scale == 0] = 1.0
    _, singular, vectors = np.linalg.svd(design / column_scale, full_matrices=False)
    tolerance = np.finfo(float).eps * max(design.shape) * singular[0]
    rank = int(np.count_nonzero(singular > tolerance))
    parameter_covariance = None
    if rank == n_params:
        with np.errstate(over="ignore", invalid="ignore"):
            inverse_factor = (vectors.T / singular) / column_scale[:, None]
            parameter_covariance = inverse_factor @ inverse_factor.T
        if not np.all(np.isfinite(parameter_covariance)):
            raise ValueError("parameter covariance is outside the binary64 range; rescale the parameters")
    return FisherResult(
        _snapshot(mean_information), _snapshot(cov_information), _snapshot(total), rank,
        None if parameter_covariance is None else _snapshot(parameter_covariance),
    )

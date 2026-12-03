"""The reference of the weighted external legs (``_weighted_reference.py``).

It is checked against the covariance equations, with the weights as functions
of time, and against the package's unweighted integration paths.  No test here
uses ``functionals``.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from tests._weighted_cases import (
    CROSS,
    DECAY,
    FLAT_TERMS,
    GAMMA,
    GL12,
    LAM,
    QUADRATIC,
    READOUTS,
    SIGMA_T,
    SIGNED,
    SIGNED_TERMS,
    STEP,
    T_END,
    T_LATE,
    T_MIN,
    Weight,
    callable_coupling,
    colored,
    dense,
    evaluate_options,
    reference,
    response_leg,
    signed,
    smooth,
)
from tests._weighted_reference import Leg, weighted_moment


def _covariance_equations(weights):
    """``E[Z_x Z_y]`` at order 0 from ``dP/dt = B P + P B^T + Q``.

    The state holds ``phi``, ``eta`` and ``Z``, and the weights are the
    package's functions of time, not the reference's clock terms.
    """
    n = len(GAMMA)
    phi = {"x": slice(0, n), "y": slice(n, 2 * n)}
    total = {"x": 4 * n, "y": 4 * n + 1}
    size = 4 * n + 2
    correlation = np.kron([[1.0, CROSS], [CROSS, 1.0]], LAM * np.eye(n))
    diffusion, covariance = np.zeros((2, size, size))
    eta = slice(2 * n, 4 * n)
    diffusion[eta, eta] = 2.0 / SIGMA_T * correlation
    covariance[eta, eta] = correlation
    drift = np.zeros((size, size))
    drift[: 2 * n, : 2 * n] = -np.kron(np.eye(2), np.diag(GAMMA))
    drift[: 2 * n, eta] = np.eye(2 * n)
    drift[eta, eta] = -np.eye(2 * n) / SIGMA_T

    def rate(t, flat, start, stop):
        matrix, p = drift.copy(), flat.reshape(size, size)
        inside = min(max(t, np.nextafter(start, stop)), np.nextafter(stop, start))
        for leg, weight in weights.items():
            if isinstance(weight, Weight) and any(a < inside < b for a, b, _ in weight.pieces):
                value = (float(weight.function(np.array([inside]))[0])
                         if callable(weight.function) else weight.function)
                matrix[total[leg], phi[leg]] = value * np.array(READOUTS[leg])
        return (matrix @ p + p @ matrix.T + diffusion).ravel()

    edges = {T_MIN}
    for weight in weights.values():
        edges |= {t for a, b, _ in weight.pieces for t in (a, b)} if isinstance(
            weight, Weight) else {weight}
    for start, stop in zip(sorted(edges), sorted(edges)[1:]):
        covariance = solve_ivp(
            rate, (start, stop), covariance.ravel(), args=(start, stop),
            method="DOP853", rtol=1e-12, atol=1e-16,
        ).y[:, -1].reshape(size, size)
        for leg, weight in weights.items():
            if weight == stop:
                fix = np.eye(size)
                fix[total[leg]] = 0.0
                fix[total[leg], phi[leg]] = READOUTS[leg]
                covariance = fix @ covariance @ fix.T
    return covariance[total["x"], total["y"]]


@pytest.mark.parametrize(
    "weights",
    [
        pytest.param({"x": SIGNED, "y": DECAY}, id="smooth"),
        pytest.param(
            {"x": smooth(signed, SIGNED_TERMS, 0.6, 1.9, support=(0.6, 1.9)), "y": STEP},
            id="support-and-step",
        ),
        pytest.param({"x": QUADRATIC, "y": 1.3}, id="earlier-fixed-time"),
        pytest.param({"x": SIGNED, "y": T_LATE}, id="later-fixed-time"),
    ],
)
def test_reference_solves_the_covariance_equations(weights):
    assert reference(colored(), weights, order=0) == pytest.approx(
        _covariance_equations(weights), rel=1e-11, abs=0
    )


@pytest.mark.parametrize(
    "case,order,fixed,width",
    [
        pytest.param(colored, 2, None, None, id="colored"),
        pytest.param(colored, 2, 1.3, None, id="colored-earlier-fixed-time"),
        pytest.param(colored, 2, T_LATE, None, id="colored-later-fixed-time"),
        pytest.param(colored, 2, None, 1e-3, id="colored-short-window"),
        pytest.param(dense, 0, None, None, id="dense-response-order-0"),
        pytest.param(dense, 2, None, None, id="dense-response"),
        pytest.param(dense, 2, None, 1e-3, id="dense-response-short-window"),
        pytest.param(response_leg, 2, None, None, id="response-leg"),
        pytest.param(response_leg, 2, None, 1e-3, id="response-leg-short-window"),
        pytest.param(callable_coupling, 2, None, None, id="callable-coupling"),
    ],
)
def test_reference_agrees_with_the_unweighted_paths(case, order, fixed, width):
    """A window of 1e-3 also checks the reference's change of scale."""
    case = case()
    t_final = T_END if width is None else case.model.t_min + width
    flat = smooth(1.0, FLAT_TERMS, case.model.t_min, t_final)
    weights = {"x": flat, "y": flat if fixed is None else fixed}
    total = sum(
        cx * cy * case.expansion.evaluate(
            case.props, component_pair=(a, b), **GL12,
            integrate_over="all" if fixed is None else ["x"],
            **evaluate_options(case, weights, order, t_final),
        ).total
        for a, cx in enumerate(READOUTS["x"])
        for b, cy in enumerate(READOUTS["y"])
    )
    assert total == pytest.approx(reference(case, weights, order=order), rel=1e-11, abs=0)


@pytest.mark.parametrize(
    "case,legs,powers",
    [
        pytest.param(colored, [(1.0, 0.0)] * 3, {}, id="three-legs"),
        pytest.param(colored, [(1.0,), (0.0, 1.0)], {}, id="short-read-out"),
        pytest.param(colored, [(1.0, 0.0)] * 2, {"k": 1}, id="third-cumulant-without-source"),
    ],
)
def test_reference_refuses_what_it_cannot_represent(case, legs, powers):
    """Without the check, these return a number instead of an error."""
    with pytest.raises(ValueError):
        weighted_moment(
            case().model, {str(i): Leg(c, time=T_END) for i, c in enumerate(legs)}, **powers
        )


def test_reference_refuses_a_response_leg_with_two_points():
    legs = {"x": Leg((1.0, 0.0), time=T_END),
            "y": Leg((1.0, 0.0), ((T_MIN, T_END, FLAT_TERMS),), response=True)}
    with pytest.raises(ValueError, match="points=1"):
        weighted_moment(colored().model, legs)

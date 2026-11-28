"""Generate instanton_tree.json with independent equal-time Itô moments.

Run ``python examples/reference/instanton_tree.py`` to print the fixture.
Time in the Itô solver is measured from the deterministic start at t=0.5.
The Wick expansion and any saddle calculation can use the physical interval
[0.5, 2.0] and the bare arrays in the fixture directly.

The drift is ``-decay @ x + g * F(x)`` with
``F_i(x) = sum_(j,k) quadratic_drift[i,j,k] * x[j] * x[k]``.
Each jump type has rate ``jump_rate_coefficients[i] / epsilon`` and jump
vector ``epsilon * jump_marks[i]``. The jumps are compensated. The output
gives formal cumulant coefficients around zero noise and zero source.
The sums at ``g=1`` are finite because the leading noise grade has a strict
bound on the number of quadratic drift insertions.
"""

from __future__ import annotations

import json
from itertools import combinations_with_replacement, product
from math import factorial

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.signal import convolve2d

from ito_moments import PolySDE, _set_partitions, solve, unit


def build_fixture():
    """Return the model and independent tagged cumulants as JSON-compatible data."""
    start, stop = 0.5, 2.0
    duration = stop - start
    decay = np.array([[0.8, -0.36], [0.0, 1.12]])
    quadratic = np.zeros((2, 2, 2))
    quadratic[0, 0, 1] = quadratic[0, 1, 0] = -0.175
    quadratic[1, 0, 0], quadratic[1, 1, 1] = -0.22, 0.18
    marks = np.array([[0.8, -0.55], [-0.48, 0.9]])
    rates = np.array([0.7, 0.35])

    def jump_moment(alpha):
        return float(rates @ np.prod(marks**alpha, axis=1))

    # A compensated process with jumps epsilon * mark and rates nu / epsilon
    # gives an order-m term at epsilon**(m-1), including the covariance at m=2.
    sde = PolySDE(
        2, 2, jump_moment=jump_moment, max_jump_order=4,
        jump_tag=lambda order: (0, order - 1),
    )
    sde.add_linear_drift(-decay)
    sde.add_quadratic_drift(quadratic, (1, 0))
    channels = {
        rank: list(combinations_with_replacement(range(2), rank))
        for rank in range(1, 5)
    }
    shape = (4, 4)  # coefficients of g^k * epsilon^p, through k=p=3
    tags = list(product(*(range(n) for n in shape)))
    targets = [
        (unit(2, *indices), tag)
        for group in channels.values() for indices in group for tag in tags
    ]

    def connected_coefficients(raw_moments, indices):
        cumulant = np.zeros(shape)
        for partition in _set_partitions(list(indices)):
            term = np.ones((1, 1))
            for block in partition:
                alpha = unit(2, *block)
                moment = np.array([raw_moments[alpha, tag][-1] for tag in tags])
                term = convolve2d(term, moment.reshape(shape))[:shape[0], :shape[1]]
            n_blocks = len(partition)
            cumulant += (-1)**(n_blocks - 1) * factorial(n_blocks - 1) * term
        return cumulant

    def compute(times):
        moments = solve(sde, targets, times)
        return {
            indices: connected_coefficients(moments, indices)
            for rank in (3, 4) for indices in channels[rank]
        }

    direct = compute([duration])
    subdivided = compute(np.linspace(0, duration, 9))

    def linear_campbell(indices, matrix):
        def integrand(lag):
            propagated = marks @ expm(-matrix * lag).T
            return float(rates @ np.prod(propagated[:, indices], axis=1))

        return quad(integrand, 0, duration, epsabs=1e-13, epsrel=1e-13)[0]

    # At rank q with k quadratic insertions there are q+k noise leaves.
    # Grade q-1 requires k+1 noise blocks, each of size at least two, hence
    # k <= q-2. All higher drift orders are exactly zero in this sector.
    tree = {}
    campbell_error = 0.0
    high_drift = 0.0
    for rank in (3, 4):
        rows = []
        for indices in channels[rank]:
            coefficients = direct[indices][:rank - 1, rank - 1]
            campbell = linear_campbell(indices, decay)
            campbell_error = max(campbell_error, abs(coefficients[0] - campbell))
            high_drift = max(high_drift, abs(direct[indices][rank - 1:, rank - 1]).max())
            rows.append({
                "components": list(indices),
                "by_drift_order": coefficients.tolist(),
                "sum_at_g_1": float(coefficients.sum()),
                "linear_with_transposed_decay": linear_campbell(indices, decay.T),
            })
        tree[str(rank)] = {"epsilon_power": rank - 1, "channels": rows}

    semigroup_error = max(
        abs(direct[indices] - subdivided[indices]).max() for indices in direct
    )
    assert max(semigroup_error, campbell_error, high_drift) < 1e-12

    def noise_tensor(rank):
        entries = [
            jump_moment(unit(2, *indices)) for indices in product(range(2), repeat=rank)
        ]
        return np.array(entries).reshape((2,) * rank).tolist()

    return {
        "interval": [start, stop],
        "initial_state": [0.0, 0.0],
        "decay": decay.tolist(),
        "quadratic_drift": quadratic.tolist(),
        "quadratic_amplitude": 1.0,
        "jump_marks": marks.tolist(),
        "jump_rate_coefficients": rates.tolist(),
        "noise_tensors": {str(rank): noise_tensor(rank) for rank in (2, 3, 4)},
        "tree": tree,
        "loop": {
            "rank": 3, "epsilon_power": 3, "drift_order": 1,
            "channels": [
                {"components": list(indices), "coefficient": float(direct[indices][1, 3])}
                for indices in channels[3]
            ],
        },
        "reference_checks": {
            "semigroup_subdivision_max_abs_difference": float(semigroup_error),
            "linear_campbell_max_abs_difference": float(campbell_error),
            "above_tree_drift_bound_max_abs_coefficient": float(high_drift),
            "tree_drift_truncation_error": 0.0,
        },
    }


if __name__ == "__main__":
    print(json.dumps(build_fixture(), indent=2))

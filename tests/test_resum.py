"""Independent moment and Fokker–Planck checks of the series diagnostics."""

import json
import math
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import diags, eye
from scipy.sparse.linalg import factorized
from scipy.special import exp1

import sft_wick as sw
from sft_wick.resum import SeriesData, borel_pade, domb_sykes, optimal_truncation
from sft_wick.workflow.config import load_workflow_config, run_workflow
from sft_wick.workflow.result import SweepResult

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "reference"))
from ito_moments import PolySDE, solve  # noqa: E402


def _white_ou(gammas, cubic, start):
    n = len(gammas)
    noise = sw.GaussianNoise(
        kappa2=sw.SeparableTranslation(
            temporal=sw.ExponentialTemporal(lam=0.0, sigma_t=1.0),
            spatial=sw.ExponentialSpatial(sigma_x=1.0),
        ),
        sigma2=sw.ConstantImpulse(0.6 * np.eye(n)),
    )
    return sw.System(
        field=sw.FieldSpec("phi", n_components=n),
        linear=sw.DiagonalA(gamma=gammas),
        noise=noise,
        vertices=[sw.LocalVertex("F", cubic)],
        t_min=start,
    )


def _variance_coefficients(system, cubic, gammas, times, components, nodes):
    dim = len(gammas)
    observable = ["phi(x)", "phi(y)"] if dim == 1 else ["phi_a(x)", "phi_b(y)"]
    sample_orders = list(range(4))
    expansion = system.expand(
        observable, orders=sample_orders, target="connected", routing="multiplicity",
    )
    sweep = expansion.sweep(
        system.propagators(max(times), c_closed_form_only=True),
        positions_grid={"x": [0.0], "y": [0.0]},
        t_final_grid=times,
        component_tuples=components,
        method="gauss_legendre",
        n_gauss=nodes,
        gl_error=True,
    )

    reference = PolySDE(D=dim, n_tags=1)
    reference.add_linear_drift(-np.diag(gammas))
    reference.add_constant_diffusion(0.6 * np.eye(dim))
    reference.add_cubic_drift(cubic, (1,))
    components_to_powers = {
        pair: tuple(pair.count(index) for index in range(dim)) for pair in components
    }
    requests = [(powers, (order,)) for powers in components_to_powers.values()
                for order in sample_orders]
    coefficients = solve(reference, requests, [time - system.t_min for time in times])

    series = SeriesData.from_sweep_all(sweep, ray={"F": 1})
    assert len(series) == len(times) * len(components)
    for sample in series:
        key = dict(sample.key)
        index = times.index(key["t_final"])
        powers = components_to_powers[(key["a"], key["b"])]
        expected = [coefficients[powers, (order,)][index] for order in sample_orders]
        np.testing.assert_allclose(sample.coeffs, expected, atol=1e-8, rtol=0.0)
    return series


@pytest.fixture(scope="module")
def _scalar_series():
    gammas = [1.0]
    cubic = np.full((1, 1, 1, 1), -1.0)
    system = _white_ou(gammas, cubic, 0.0)
    samples = _variance_coefficients(system, cubic, gammas, [2.0, 8.0], [(0, 0)], 16)
    return {dict(sample.key)["t_final"]: sample for sample in samples}


def _fp_variance(coupling, *, n, dt):
    """Conservative zero-flux finite volume with a point-mass initial state."""
    x = np.linspace(-4.0, 4.0, n)
    dx = x[1] - x[0]
    faces = (x[:-1] + x[1:]) / 2.0
    velocity = -(faces + coupling * faces**3)
    diffusion = 0.3
    up = diffusion / dx**2 - velocity / (2.0 * dx)
    down = diffusion / dx**2 + velocity / (2.0 * dx)
    diagonal = -np.r_[down, 0.0] - np.r_[0.0, up]
    operator = diags([down, diagonal, up], [-1, 0, 1], format="csc")

    half_step = 0.5 * dt * operator
    unit = eye(n, format="csc")
    advance = factorized(unit - half_step)
    source = unit + half_step
    mass = np.zeros(n)
    mass[n // 2] = 1.0
    # Two backward Euler half-steps damp unresolved initial delta modes.
    mass = advance(advance(mass))
    output = {}
    for step in range(2, round(8.0 / dt) + 1):
        mass = advance(source @ mass)
        if step in (round(2.0 / dt), round(8.0 / dt)):
            assert mass.sum() == pytest.approx(1.0, abs=1e-9)
            output[round(step * dt)] = (x**2) @ mass
    return output


@pytest.mark.parametrize("coupling", [1.0, 1.5])
def test_borel_bands_against_quartic_ou_fokker_planck(_scalar_series, coupling):
    """D/a²=.3 gives physical eps=.3 or .45 for the two retained couplings."""
    coarse = _fp_variance(coupling, n=401, dt=0.004)
    fine = _fp_variance(coupling, n=801, dt=0.002)
    for time, sample in _scalar_series.items():
        reference = fine[time]
        discrete_error = abs(reference - coarse[time])
        assert discrete_error < 1e-4
        result = borel_pade(sample, coupling, bootstrap_samples=16)
        assert result.refused_reason is None
        assert result.band[0] < reference - discrete_error < reference + discrete_error < result.band[1]
        assert (result.band[1] - result.band[0]) / (2.0 * result.value) < 0.03
        plain = np.polynomial.polynomial.polyval(coupling, sample.coeffs[:3])
        assert abs(plain - reference) > reference
        if time == 2.0 and coupling == 1.0:
            far_pole = next(candidate for candidate in result.approximants if candidate.positive_poles)
            assert far_pole.positive_poles == pytest.approx((6.383,), abs=0.002)
            assert far_pole.refused_reason is None
        if time == 2.0 and coupling == 1.5:
            near_pole = next(candidate for candidate in result.approximants if candidate.positive_poles)
            assert near_pole.refused_reason == "positive-axis pole ambiguity exceeds tolerance"


def test_wrong_sign_quartic_coefficient_refuses(_scalar_series):
    c0, c1, c2 = _scalar_series[8.0].coeffs[:3]
    result = borel_pade(SeriesData([c0, c1, -c2]), 1.0)
    assert result.value is None and result.band is None
    pole, = result.approximants
    assert pole.positive_poles == pytest.approx((0.83335,), abs=1e-4)
    assert pole.refused_reason == "positive-axis pole ambiguity exceeds tolerance"


def test_vector_variance_series_against_tagged_ito():
    gammas = [1.0, 0.8]
    cubic = np.zeros((2, 2, 2, 2))
    cubic[0, 0, 0, 0] = cubic[1, 1, 1, 1] = -1.0
    cubic[0, 0, 1, 1] = cubic[1, 0, 0, 1] = 0.10
    cubic[0, 0, 0, 1] = -0.03
    cubic[1, 0, 0, 0] = -0.01
    system = _white_ou(gammas, cubic, 0.5)
    samples = _variance_coefficients(system, cubic, gammas, [2.0], [(0, 0), (0, 1), (1, 1)], 8)
    assert abs(samples[1].coeffs[1]) > 1e-4  # off-diagonal covariance is observable


def test_sweep_ray_distinguishes_repeated_vertices_and_preserves_row_errors():
    def row(order, diagram, channel, value, error):
        return {
            "t_final": 1.0, "order": order, "diagram_idx": diagram,
            "vertex_type": channel, "value": value, "error": error,
        }
    rows = [
        row(0, 0, "", 1.0, 0.0), row(1, 0, "K", -1.0, 0.1),
        row(2, 0, "F", 3.0, 0.2), row(3, 0, "FK", 4.0, 0.3),
        row(3, 1, "FK", 100.0, 0.4), row(4, 0, "F", -2.0, 0.5),
    ]
    sweep = SweepResult(
        rows, (), component_keys=(),
        _vertex_degrees={
            (0, 0): (), (1, 0): (("K", 1),), (2, 0): (("F", 2),),
            (3, 0): (("F", 2), ("K", 1)), (3, 1): (("F", 1), ("K", 2)),
            (4, 0): (("F", 4),),
        },
    )
    restored = pickle.loads(pickle.dumps(sweep))
    assert "error" not in restored.totals() and "error" in restored.to_dataframe()
    assert "vertex_degree" not in restored.to_dataframe()
    with pytest.raises(ValueError, match="requires a declared ray"):
        SeriesData.from_sweep(restored)
    data = SeriesData.from_sweep(restored, ray={"F": 1, "K": 2})
    assert data.coeffs == (1.0, 0.0, 2.0, 0.0, 2.0)
    assert data.errors == pytest.approx((0.0, 0.0, 0.3, 0.0, 0.8))
    legacy = SweepResult(rows, (), component_keys=())
    assert SeriesData.from_sweep(legacy, ray={"F": 1, "K": 1}).coeffs[3] == 104.0
    with pytest.raises(ValueError, match="does not record the multidegree"):
        SeriesData.from_sweep(legacy, ray={"F": 1, "K": 2})
    with pytest.raises(ValueError, match="does not record the multidegree"):
        SeriesData.from_sweep(legacy, ray={"F": 1, "K": 2, "FK": 3})

    duplicate = dict(rows[2], value=10.0)
    with pytest.raises(ValueError, match="duplicate diagram rows"):
        SeriesData.from_sweep(replace(sweep, rows=[*rows, duplicate]), ray={"F": 1, "K": 2})


@pytest.mark.parametrize("routing", ["multiplicity", "enumerate"])
def test_two_vertex_wick_ray_against_tagged_ito(routing):
    system = replace(
        _white_ou([1.0], np.zeros((1, 1, 1, 1)), 0.0),
        vertices=[sw.LocalVertex("F", np.array([[0.2]])),
                  sw.LocalVertex("K", np.array([[-0.15]]))],
    )
    orders = list(range(5))
    expansion = system.expand(
        ["phi(x)", "phi(y)"], orders=orders, target="connected", routing=routing,
    )
    sweep = expansion.sweep(
        system.propagators(1.0, c_closed_form_only=True),
        positions_grid={"x": [0.0], "y": [0.0]},
        t_final_grid=[1.0],
        method="gauss_legendre",
        n_gauss=6,
        gl_error=True,
    )
    series = SeriesData.from_sweep(sweep, ray={"F": 1, "K": 2})
    reference = PolySDE(D=1, n_tags=1)
    reference.add_linear_drift(np.array([[-1.0]]))
    reference.add_constant_diffusion(np.array([[0.6]]))
    reference.add_linear_drift(np.array([[0.2]]), (1,))
    reference.add_linear_drift(np.array([[-0.15]]), (2,))
    requests = [((2,), (order,)) for order in orders]
    exact = solve(reference, requests, [1.0])
    np.testing.assert_allclose(series.coeffs, [exact[key][0] for key in requests],
                               rtol=0.0, atol=1e-12)


def test_domb_sykes_fits_signed_growth_and_locates_least_term():
    coefficients = [(-2)**n * math.factorial(n) for n in range(7)]
    data = SeriesData(coefficients)
    diagnostic = domb_sykes(data)
    assert diagnostic.growth_rate == pytest.approx(2.0)
    assert diagnostic.borel_singularity == pytest.approx(-0.5)
    truncated = optimal_truncation(data, 0.15)
    assert truncated.order == 2
    assert truncated.value == pytest.approx(1.0 - 0.3 + 0.18)
    assert truncated.remainder_estimate == pytest.approx(0.162)
    assert not truncated.at_boundary


def test_borel_refuses_inconsistent_approximants_and_wide_bootstrap(_scalar_series):
    precise = _scalar_series[8.0]
    disagreement = borel_pade(precise, 1.5, relative_tolerance=0.015)
    assert disagreement.value is None
    assert disagreement.refused_reason == "Padé spread or pole ambiguity exceeds tolerance"

    def bootstrap(error):
        return borel_pade(
            SeriesData([1.0, -1.0, 2.0], [error, 0.0, 0.0]), 1.0,
            bootstrap_samples=32, seed=12,
        )
    exact, narrow, wide = (bootstrap(error) for error in (0.0, 1e-3, 0.1))
    assert narrow.value == pytest.approx(exact.value)
    assert narrow.band[0] < exact.band[0] < exact.band[1] < narrow.band[1]
    assert narrow == bootstrap(1e-3)
    assert wide.value is None and wide.refused_reason == "bootstrap band exceeds tolerance"

    unstable = borel_pade(
        SeriesData([1.0, -1.0, 2.0], [0.0, 0.0, 5.0]), 1.0,
        bootstrap_samples=32, seed=12,
    )
    assert unstable.refused_reason == "too many bootstrap replicates refused"


def test_narrow_conjugate_poles_are_resolved_before_ensemble_acceptance():
    # Taylor coefficients times k! of 1 + w / ((s - a)^2 + w^2).
    # The poles are off-axis, but the peak changes the integral by 0.425.
    center, width = 2.0, 1e-6
    data = SeriesData([
        1.00000025, 2.4999999999987495e-7, 3.749999999996874e-7,
        7.499999999990624e-7, 1.874999999996718e-6,
    ])
    z = center + 1j * width
    reference = 1.0 + (np.exp(-z) * exp1(-z)).imag
    resolved = borel_pade(data, 1.0, approximants=[(2, 2)])
    assert resolved.refused_reason is None
    assert resolved.value == pytest.approx(reference, abs=1e-3)
    assert resolved.band[0] < reference < resolved.band[1]
    fit, = resolved.approximants
    assert fit.positive_poles == ()
    position, scale = fit.near_axis_peaks[0]
    assert position == pytest.approx(center, abs=1e-8)
    assert scale == pytest.approx(width, rel=0.01, abs=0.0)

    ensemble = borel_pade(data, 1.0)
    assert ensemble.value is None and ensemble.band is None
    assert ensemble.refused_reason == "Padé spread or pole ambiguity exceeds tolerance"


def test_zero_coupling_refuses_an_unrepresentable_uncertainty_band():
    outcome = borel_pade(SeriesData([1e308], [1e308]), 0)
    assert outcome.value is None and outcome.band is None
    assert outcome.refused_reason == "uncertainty band exceeds float64 range"


def test_yaml_resummed_output_reports_band_and_coordinates(tmp_path):
    config = tmp_path / "series.yaml"
    output = tmp_path / "result.json"
    config.write_text(f"""
system:
  field: {{name: phi, n_components: 1}}
  linear: {{type: diagonal, gamma: [1.0]}}
  vertices:
    - {{name: F, coupling: [[[[-1.0]]]]}}
  noise:
    kappa2:
      type: separable_translation
      temporal: {{type: exponential, lam: 0.0, sigma_t: 1.0}}
      spatial: {{type: exponential, sigma_x: 1.0}}
    sigma2: {{type: constant, amplitude: 0.6}}
expand:
  observable: ["phi(x)", "phi(y)"]
  target: connected
  orders: [0, 1, 2, 3]
propagators: {{t_max: 2.0, c_closed_form_only: true}}
sweep:
  positions_grid: {{x: [0.0], y: [0.0]}}
  t_final_grid: [2.0]
  component_tuples: [[0, 0]]
  method: gauss_legendre
  gl_error: true
output:
  - {{type: resummed, epsilon: 1.0, ray: {{F: 1}}, path: "{output}"}}
""")
    sweep, totals = run_workflow(load_workflow_config(config), progress=False)
    result, = json.loads(output.read_text())
    series = SeriesData.from_sweep(sweep, ray={"F": 1})
    expected = borel_pade(series, 1.0)
    assert result["method"] == "borel_pade"
    assert result["key"] == dict(series.key)
    assert result["ray"] == {"F": 1}
    assert result["value"] == expected.value
    assert tuple(result["band"]) == expected.band
    assert result["refused_reason"] is None
    assert set(totals["order"]) == {0, 1, 2, 3}

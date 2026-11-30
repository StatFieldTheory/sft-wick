"""Cross-implementation, mutation, refusal-parity, and three-way tests for
``validation/wickir_eval`` against ``sft_wick`` GL and ``validation/hierarchy``.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

import sft_wick as sw
from sft_wick import Action, Field, PropagatorCache, PropagatorModel, Vertex, compute_moment, integrate_moment
from sft_wick.ir import to_ir
from validation.hierarchy import moments as hierarchy_moments
from validation.lower import Lowered
from validation.lowering_parts import closed_form_c, package_position
from validation.modelspec import Cumulant, Kernel, Leg, ModelSpec, Observable, OUBlock
from validation.wickir_eval import (
    WickIRError,
    bare_to_msr,
    evaluate_diagram,
    load_record,
)


def _r_provider_diagonal(gamma: tuple[float, ...], *, iso_R: bool):
    g = np.asarray(gamma, dtype=float)
    if iso_R:
        rate = float(g[0])
        return lambda tl, tr: np.exp(-rate * (tl - tr))
    return lambda tl, tr: np.exp(-g[None, :] * (tl - tr)[:, None])


def _c_provider_from_model(model: ModelSpec):
    cf = closed_form_c(model)

    def _c(xl, tl, xr, tr):
        return cf(xl, tl, xr, tr)

    return _c


def _eval_lowered_via_wickir(lowered: Lowered, order: int, *, n_gauss: int = 16):
    """Export every diagram of ``lowered`` at ``order`` to WickIR v1 and
    evaluate independently through ``validation.wickir_eval``."""
    model = lowered.model
    obs = lowered.obs
    system = lowered.system
    couplings = system.build_coupling_values()
    iso_R = bool(lowered.flags.get("iso_R", system.iso_R))
    iso_C = bool(lowered.flags.get("iso_C", False))
    diag_C = bool(lowered.flags.get("diag_C", False))
    r_fn = _r_provider_diagonal(model.gamma, iso_R=iso_R)
    c_fn = _c_provider_from_model(model)

    positions = {lab: package_position(p) for lab, p in obs.positions}
    external_times = dict(obs.times) or None
    over = set(obs.integrate_over) or None

    # Fixed component indices from observable leg labels (a, b, ... for N >= 2).
    if model.n_components == 1:
        fixed_indices = {}
    else:
        letters = "abcdefghijklmnopqrstuvwxyz"
        fixed_indices = {letters[k]: leg.comp for k, leg in enumerate(obs.legs)}

    total = 0.0
    per_diag = []
    for idx, dt in enumerate(lowered.expansion.diagrams(order)):
        rec = to_ir(
            dt,
            target=obs.target,
            iso_R=iso_R,
            iso_C=iso_C,
            t_min=model.t_min,
            integrate_over=over,
            positions=positions,
            external_times=external_times,
            t_final=obs.t_final,
            n_components=model.n_components,
        )
        res = evaluate_diagram(
            rec,
            r_fn=r_fn,
            c_fn=c_fn,
            couplings=couplings,
            fixed_indices=fixed_indices,
            diag_C=diag_C,
            n_gauss=n_gauss,
            n_gauss_refined=n_gauss + 6,
            diagram_id=f"order{order}[{idx}]",
        )
        total += res.value
        per_diag.append(res)
    return total, per_diag


def test_three_way_parity_asymmetric_model_orders_0_and_2():
    """Three-way agreement (wickir_eval == sft-wick GL == exact Ito hierarchy)
    on a general asymmetric 2-component model with dense white+OU noise,
    asymmetric quadratic drift, non-zero t_min, two positions, and unequal times."""
    rng = np.random.default_rng(20261124)
    A = rng.normal(scale=0.35, size=(2, 2))
    S = A @ A.T + 0.1 * np.eye(2)
    F = rng.normal(scale=0.25, size=(2, 2, 2))
    model = ModelSpec(
        gamma=(0.75, 1.35),
        quadratic=F,
        ou=(
            OUBlock(0.55, 0.7, Kernel("gaussian", (0.9,)), (0.8, -0.45)),
            OUBlock(0.35, 1.1, Kernel("exponential", (1.2,)), (0.3, 0.9)),
        ),
        white=S,
        t_min=0.25,
    )
    obs = Observable(
        legs=[Leg(0, "x"), Leg(1, "y")],
        positions={"x": 0.0, "y": 0.65},
        t_final=1.35,
        times={"x": 1.05},
        target="connected",
    )
    lowered = Lowered(model, obs, max_weight=2, flags={"diag_C": False, "iso_C": False}, c_source="oracle")
    pkg = lowered.evaluate("gauss_legendre", n_gauss=20)
    ora = hierarchy_moments(model, obs, tags=[(0,), (2,)])

    for order in (0, 2):
        wickir_val, results = _eval_lowered_via_wickir(lowered, order, n_gauss=16)
        pkg_val = float(pkg.get((order,), (0.0, 0.0))[0])
        ora_val = float(ora[(order,)])
        assert abs(ora_val) > 1e-4
        assert wickir_val == pytest.approx(pkg_val, rel=1e-12, abs=1e-14)
        assert wickir_val == pytest.approx(ora_val, rel=1e-12, abs=1e-14)
        assert pkg_val == pytest.approx(ora_val, rel=1e-12, abs=1e-14)
        assert all(r.refinement_diff < 1e-12 for r in results)


def test_targeted_features_iso_c_equal_time_and_nonlocal_cumulant():
    """Targeted fixtures: isotropic C, equal-time white cumulant (aliases),
    static nonlocal cumulant (m=3), and external response legs."""
    # 1. Isotropic C + white m=3 cumulant (equal-time aliases) + static m=3 cumulant.
    rng = np.random.default_rng(77)
    k3_white = rng.normal(scale=0.3, size=(2, 2, 2))
    k3_static = rng.normal(scale=0.25, size=(2, 2, 2))
    model = ModelSpec(
        gamma=(0.9, 0.9),
        white=0.4 * np.eye(2),
        ou=(
            OUBlock(0.5, 0.8, Kernel("gaussian", (1.0,)), (1.0, 0.0)),
            OUBlock(0.5, 0.8, Kernel("gaussian", (1.0,)), (0.0, 1.0)),
        ),
        cumulants=(
            Cumulant(3, k3_white, "white"),
            Cumulant(3, k3_static, "static"),
        ),
        t_min=0.15,
    )
    obs = Observable(
        legs=[Leg(0, "x"), Leg(1, "y"), Leg(0, "z")],
        positions={"x": 0.0, "y": 0.4, "z": 0.9},
        t_final=1.1,
        target="connected",
    )
    lowered = Lowered(
        model, obs, max_weight=1,
        flags={"iso_R": True, "diag_C": True, "iso_C": True},
        c_source="oracle",
    )
    pkg = lowered.evaluate("gauss_legendre", n_gauss=16)
    ora = hierarchy_moments(model, obs, tags=[(1, 0), (0, 1)])
    wickir_total, _ = _eval_lowered_via_wickir(lowered, 1, n_gauss=14)
    pkg_total = float(pkg[(1, 0)][0] + pkg[(0, 1)][0])
    ora_total = float(ora[(1, 0)] + ora[(0, 1)])
    assert abs(ora_total) > 1e-4
    assert wickir_total == pytest.approx(pkg_total, rel=1e-12, abs=1e-14)
    assert wickir_total == pytest.approx(ora_total, rel=1e-12, abs=1e-14)

    # 2. Absorbed R (already_R_contracted=True) with dynamic callable.
    phi = Field("phi", "physical")
    psi = Field("psi", "response")
    v_abs = Vertex(
        fields=[psi, psi, psi], coupling="KR", local=False, already_R_contracted=True
    )
    res_abs = compute_moment([phi("x"), phi("y"), phi("z")], Action([v_abs]), order=1)
    terms = res_abs.diagram_terms(1)
    assert len(terms) == 1
    dt = terms[0]
    rec = to_ir(
        dt, t_min=0.1, iso_R=True, iso_C=False, t_final=1.2,
        positions={"x": 0.0, "y": 0.3, "z": 0.7}, n_components=1,
    )
    assert rec["diagram"]["r_absorbed_pairs"]

    def kr_bare_scalar(n_list, t_list):
        t0, t1, t2 = t_list
        return np.exp(-0.2 * (t0 + t1 + t2))

    kr_msr_wickir = bare_to_msr(kr_bare_scalar, "nonlocal_cumulant", rank=3)

    # Compare against production L0 integrate_moment with the same absorbed kernel.
    def kr_prod(n_list, t_list):
        return (1j / 6.0) * np.exp(-0.2 * sum(t_list))

    cache = PropagatorCache(
        PropagatorModel(
            R_time=lambda tl, tr: np.exp(-0.9 * (tl - tr)),
            kappa2=lambda *args: np.zeros((1, 1)),
            n_components=1,
            iso_R=True,
            t_min=0.1,
        )
    )
    prod_val, _ = integrate_moment(
        dt.build_integrand({"KR": kr_prod}),
        1.2,
        cache,
        positions={"x": 0.0, "y": 0.3, "z": 0.7},
        method="gauss_legendre",
        n_gauss=12,
    )
    wickir_res = evaluate_diagram(
        rec,
        r_fn=lambda tl, tr: np.exp(-0.9 * (tl - tr)),
        c_fn=lambda xl, tl, xr, tr: np.zeros((len(tl), 1, 1)),
        couplings={"KR": kr_msr_wickir},
        n_gauss=12,
    )
    assert abs(prod_val) > 1e-2
    assert wickir_res.value == pytest.approx(prod_val, rel=1e-13, abs=1e-14)


def test_v1_1_grouped_diagram_from_sft_wick_is_explicitly_rejected():
    """A real wickir/v1.1 delayed diagram produced by sft_wick is refused with
    stable code ``unsupported_v1_1_feature`` (never silently ignoring lags)."""
    phi = Field("phi", "physical")
    psi = Field("psi", "response")
    delayed_v = Vertex(
        fields=[psi, phi],
        coupling="D",
        local=False,
        leg_groups=(0, 1),
        group_lags=((1, 0, 0.25),),
    )
    result = compute_moment([phi("x"), phi("y")], Action([delayed_v]), order=1)
    dt = result.diagram_terms(1)[0]
    wire = to_ir(dt, t_min=0.0, t_final=1.0, iso_R=True, iso_C=False, n_components=1)
    assert wire["schema"] == "wickir/v1.1"
    with pytest.raises(WickIRError) as exc:
        load_record(wire)
    assert exc.value.code == "unsupported_v1_1_feature"


def test_four_pre_registered_mutation_witnesses_exceed_1e_3():
    """Four pre-registered IR mutations all produce numerical deviation > 1e-3
    (plus a separate cycle-forming R endpoint swap refused as invalid_time_ordering)."""
    # Baseline for the prefactor mutation: a first-order local drift.
    phi = Field("phi", "physical")
    psi = Field("psi", "response")
    F_bare = np.array([[[1.5]]])
    F_msr = bare_to_msr(F_bare, "local_drift")
    r_fn = lambda tl, tr: np.exp(-0.6 * (tl - tr))
    c_fn = lambda xl, tl, xr, tr: (
        0.5 * (np.exp(-0.6 * np.abs(tl - tr)) - np.exp(-0.6 * (tl + tr)))
    )[:, None, None]

    res1 = compute_moment(
        [phi("x"), phi("y"), phi("z")],
        Action([Vertex([psi, phi, phi], coupling="F", local=True)]),
        order=1,
        iso_R=True,
        iso_C=False,
    )
    # Pick a diagram where an R edge connects a swept external point to y_0.
    dt = res1.diagram_terms(1)[0]
    r_prop = next(p for p in dt.propagators if p.kind == "R")
    r_ext = r_prop.spatial_left
    base_rec = to_ir(
        dt,
        t_min=0.0,
        iso_R=True,
        iso_C=False,
        integrate_over=[r_ext],
        positions={"x": 0.0, "y": 0.0, "z": 0.0},
        t_final=1.4,
        n_components=1,
    )
    base_val = evaluate_diagram(
        base_rec, r_fn=r_fn, c_fn=c_fn, couplings={"F": F_msr}, n_gauss=14
    ).value
    assert abs(base_val) > 0.05

    # Mutation 1: double rational_prefactor.
    m1 = copy.deepcopy(base_rec)
    m1["diagram"]["rational_prefactor"]["numerator"] *= 2
    val1 = evaluate_diagram(
        m1, r_fn=r_fn, c_fn=c_fn, couplings={"F": F_msr}, n_gauss=14
    ).value
    assert abs(val1 - base_val) > 1e-3

    # Swap an internal R edge. Integrating v over v<u and over v>u gives
    # 1/6 and 1/3 respectively, with the same number of external responses.
    term = sw.DiagramTerm(
        propagators=(sw.Propagator("R", None, None, "x", "u"),
                     sw.Propagator("R", None, None, "u", "v"),
                     sw.Propagator("C", None, None, "v", "y")),
        coupling_sum=sw.Rational(-1), rational_prefactor=sw.Rational(1),
        integration_vars=("u", "v"), summation_indices=(), n_response=2,
    )
    response = to_ir(term, t_min=0.0, t_final=1.0, n_components=1, iso_R=True)
    providers = dict(r_fn=lambda t, s: np.ones_like(t),
                     c_fn=lambda x, t, y, s: t * s, couplings={})
    assert evaluate_diagram(response, **providers).value == pytest.approx(1 / 6)
    m2 = copy.deepcopy(response)
    m2["diagram"]["propagators"][1].update(spatial_left="v", spatial_right="u")
    m2["spatial_structure"] = None
    assert evaluate_diagram(m2, **providers).value == pytest.approx(1 / 3)

    # Mutation 2b: swap endpoints on a 2-edge R chain to create a cycle -> refused.
    chain_rec = {
        "schema": "wickir/v1",
        "conventions": copy.deepcopy(base_rec["conventions"]),
        "diagram": {
            "propagators": [
                {
                    "type": "propagator", "kind": "R",
                    "index_left": None, "index_right": None,
                    "spatial_left": "y_0", "spatial_right": "y_1",
                },
                {
                    "type": "propagator", "kind": "R",
                    "index_left": None, "index_right": None,
                    "spatial_left": "y_0", "spatial_right": "y_1",
                },
            ],
            "coupling_sum": {"type": "rational", "numerator": 1, "denominator": 1},
            "rational_prefactor": {"type": "rational", "numerator": 1, "denominator": 1},
            "integration_vars": ["y_0", "y_1"],
            "summation_indices": [],
            "n_response": 2,
            "equal_time_aliases": [],
            "r_absorbed_pairs": [],
            "n_external_response": 0,
            "vertex_types": [],
        },
        "spatial_structure": None,
        "evaluation": {"positions": None, "external_times": None, "t_final": 1.0, "rejection": None, "n_components": 1},
    }
    chain_rec["conventions"]["observable_time"]["integrate_over"] = None
    # Swapping one of the two parallel R edges forms a 2-cycle y_0 -> y_1 -> y_0.
    chain_rec["diagram"]["propagators"][1]["spatial_left"] = "y_1"
    chain_rec["diagram"]["propagators"][1]["spatial_right"] = "y_0"
    with pytest.raises(WickIRError) as exc:
        evaluate_diagram(
            chain_rec, r_fn=r_fn, c_fn=c_fn, couplings={}, check_exported_structure=False
        )
    assert exc.value.code == "invalid_time_ordering"

    # Mutation 3: delete external KroneckerDelta with a != b.
    phi2 = Field("phi", "physical", n_components=2)
    res_iso = compute_moment(
        [phi2("a", "x"), phi2("b", "y")],
        Action([]),
        order=0,
        iso_R=True,
        iso_C=True,
    )
    dt_iso = res_iso.diagram_terms(0)[0]
    rec_iso = to_ir(
        dt_iso,
        t_min=0.0,
        iso_R=True,
        iso_C=True,
        positions={"x": 0.0, "y": 0.0},
        t_final=1.2,
        n_components=2,
    )
    c_iso = lambda xl, tl, xr, tr: np.broadcast_to(0.85 * np.eye(2), (len(tl), 2, 2))
    val_base_delta = evaluate_diagram(
        rec_iso, r_fn=r_fn, c_fn=c_iso, couplings={}, fixed_indices={"a": 0, "b": 1}
    ).value
    assert val_base_delta == 0.0

    m3 = copy.deepcopy(rec_iso)
    m3["diagram"]["coupling_sum"] = {"type": "rational", "numerator": 1, "denominator": 1}
    val3 = evaluate_diagram(
        m3, r_fn=r_fn, c_fn=c_iso, couplings={}, fixed_indices={"a": 0, "b": 1}
    ).value
    assert abs(val3 - val_base_delta) > 1e-3

    # Mutation 4: drop 1/m! on nonlocal cumulant with m = 3 (-i^m/m! -> -i^m).
    res_k3 = compute_moment(
        [phi("x"), phi("y"), phi("z")],
        Action([Vertex([psi, psi, psi], coupling="K3", local=False)]),
        order=1,
        iso_R=True,
        iso_C=False,
    )
    dt_k3 = res_k3.diagram_terms(1)[0]
    rec_k3 = to_ir(
        dt_k3,
        t_min=0.0,
        iso_R=True,
        iso_C=False,
        positions={"x": 0.0, "y": 0.0, "z": 0.0},
        t_final=1.2,
        n_components=1,
    )
    k3_bare = np.array([[[0.9]]])
    val_k3_base = evaluate_diagram(
        rec_k3,
        r_fn=r_fn,
        c_fn=c_fn,
        couplings={"K3": bare_to_msr(k3_bare, "nonlocal_cumulant", rank=3)},
        n_gauss=12,
    ).value
    assert abs(val_k3_base) > 0.05
    # Mutate only the wire expression so that its 3! cancels the binding's 1/3!.
    mutant = copy.deepcopy(rec_k3)
    mutant["diagram"]["coupling_sum"] = {"type": "product", "factors": [
        {"type": "rational", "numerator": 6, "denominator": 1},
        mutant["diagram"]["coupling_sum"],
    ]}
    val_k3_mut = evaluate_diagram(
        mutant,
        r_fn=r_fn,
        c_fn=c_fn,
        couplings={"K3": bare_to_msr(k3_bare, "nonlocal_cumulant", rank=3)},
        n_gauss=12,
    ).value
    assert abs(val_k3_mut - val_k3_base) > 1e-3


def test_refusal_parity_matches_exported_evaluation_rejections():
    """For every rejection recorded by ``to_ir`` (matching ``main``),
    ``validation.wickir_eval`` independently raises the exact same reason code
    even when ``evaluation.rejection`` is erased."""
    phi = Field("phi", "physical")
    psi = Field("psi", "response")
    dt = compute_moment([phi("x"), psi("y")], Action([]), order=0).diagram_terms(0)[0]
    r_fn = lambda tl, tr: np.exp(-0.5 * (tl - tr))
    c_fn = lambda xl, tl, xr, tr: np.zeros((len(tl), 1, 1))

    cases = [
        {"positions": {"x": [0.0, 1.0], "y": [0.0, 2.0]}, "t_final": 1.0},
        {"integrate_over": ["u"], "t_final": 1.0},
        {"integrate_over": "all", "external_times": {"y": 0.5}, "t_final": 1.0},
        {"external_times": {"u": 0.5}, "t_final": 1.0},
    ]
    for kwargs in cases:
        wire = to_ir(dt, iso_R=True, iso_C=False, n_components=1, **kwargs)
        expected_code = wire["evaluation"]["rejection"]["code"]
        assert expected_code is not None
        # Erase evaluation.rejection to prove wickir_eval decides independently.
        stripped = copy.deepcopy(wire)
        stripped["evaluation"]["rejection"] = None
        with pytest.raises(WickIRError) as exc:
            evaluate_diagram(stripped, r_fn=r_fn, c_fn=c_fn, couplings={})
        assert exc.value.code == expected_code


@pytest.mark.parametrize("node", [
    {"type": "integral_over", "variable": "u", "body": {"type": "rational", "numerator": 1, "denominator": 1}},
    {"type": "dirac_delta", "arg1": "x", "arg2": "x"},
    {"type": "sum_over_index", "index_name": "a", "dimension": 1,
     "body": {"type": "rational", "numerator": 1, "denominator": 1}},
])
def test_formal_coupling_nodes_require_a_numerical_interpretation(node):
    from .test_wickir_eval_standalone import _zero_order_response_record
    from sft_wick.ir import from_ir

    record = _zero_order_response_record()
    record["diagram"]["coupling_sum"] = node
    with pytest.raises(TypeError, match="Cannot numerically evaluate"):
        from_ir(record).evaluate_coupling({})
    with pytest.raises(WickIRError, match="inside coupling_sum"):
        evaluate_diagram(record, r_fn=None, c_fn=None, couplings={})


def test_dynamic_single_component_tensor_keeps_the_provider_rank():
    phi, psi = Field("phi", "physical"), Field("psi", "response")
    action = Action([Vertex([psi], coupling="F", local=True)])
    term, = compute_moment([phi("x")], action, order=1, iso_R=True).diagram_terms(1)
    record = to_ir(term, t_final=1.0, n_components=1, iso_R=True)

    def tensor(positions, times):
        assert positions.shape == times.shape
        return np.exp(-times[0])[..., None]

    for vectorized in (False, True):
        tensor.vectorized = vectorized
        value = evaluate_diagram(
            record, r_fn=lambda t, s: np.ones_like(t), c_fn=None,
            couplings={"F": bare_to_msr(tensor, "local_drift")},
        ).value
        assert value == pytest.approx(1 - np.exp(-1), rel=1e-13, abs=0.0)


def test_fixed_indices_cannot_hide_an_out_of_range_literal():
    from .test_wickir_eval_standalone import _zero_order_response_record

    record = _zero_order_response_record()
    record["diagram"]["coupling_sum"] = {"type": "kronecker_delta", "index1": "3", "index2": "1"}
    with pytest.raises(WickIRError, match="literal '3'"):
        evaluate_diagram(record, n_components=2, r_fn=None, c_fn=None,
                         couplings={}, fixed_indices={"3": 0})

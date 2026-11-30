"""Regression tests for the high-level ``sft_wick.workflow`` API.

These tests lock in the user-facing surface so accidental changes
to the wrapper (System / Expansion / Propagators / Result /
SweepResult) get caught quickly.  They deliberately exercise the
wrapper only through its public surface — no reaching into
`raw_result` / `.cache` attributes — so the tests double as a
live specification of the API.

Coverage:

========  ======================================================
Test ID    Claim
========  ======================================================
WF1        ``System.expand`` + observable string parsing produces
           the same DiagramTerms as raw compute_moment on the
           demo1 setup.
WF2        ``Expansion.summary`` reports correct per-order
           counts and a ``by_vertex_type`` histogram with only
           ``'F'`` for a purely local theory.
WF3        ``Expansion.by_vertex_type`` correctly separates
           ``'F'`` vs ``'FK'`` when a ``NonLocalVertex`` is
           present — 6 F + 2 FK at order 2 in demo2's setup.
WF4        End-to-end: ``system.propagators(c_closed_form=...)``
           + ``expansion.sweep`` reproduces six recorded values of
           the whole path to 1e-5 relative -- a golden-file pin at
           fixed sampler settings, not a physics reference; see the
           test's docstring.
WF5        ``SweepResult.totals()`` returns a pandas DataFrame
           with one row per (positions, t_final, a, b, order)
           and the correct summed values.
========  ======================================================
"""

from __future__ import annotations

import json
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import sft_wick as sw

# --------------------------------------------------------------------- #
# Shared fixture: demo1-style system (OU kernel, separable, N=2)
# --------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def demo1_system():
    F = np.zeros((2, 2, 2))
    F[0, 1, 1] = 1.0
    F[1, 0, 1] = 0.5
    F[1, 1, 0] = 0.5
    return sw.System(
        field=sw.FieldSpec("phi", n_components=2),
        linear=sw.DiagonalA(gamma=[1.0, 1.0]),
        # Bare F — wrapper applies the MSR ``-i`` factor.
        vertices=[sw.LocalVertex("F", coupling=F)],
        noise=sw.GaussianNoise(
            kappa2=sw.SeparableTranslation(
                temporal=sw.ExponentialTemporal(lam=0.05, sigma_t=0.3),
                spatial=sw.ExponentialSpatial(sigma_x=1.0),
            ),
        ),
    )


def test_system_describes_signed_drift_and_bare_coupling(demo1_system):
    system = replace(
        demo1_system,
        linear=sw.DiagonalA([0.7, -0.2]),
        initial_state=sw.InitialState(mean=[0.4, -0.3], covariance=[[1.0, 0], [0, 0.5]]),
        noise=replace(demo1_system.noise, sigma2=sw.ConstantImpulse([[0.5, 0.1], [0.1, 0.8]])),
        t_min=1.5,
    )
    description = system.describe()
    assert json.loads(json.dumps(description, allow_nan=False)) == description
    assert description["fidelity"] == "complete"
    assert description["drift"] == {"type": "diagonal", "diagonal": [-0.7, 0.2]}
    assert description["initial_state"]["mean"] == [0.4, -0.3]
    assert description["noise"]["white_noise"]["covariance"] == [[0.5, 0.1], [0.1, 0.8]]
    drift, = description["local_drift"]
    assert drift["fields"] == ["psi", "phi", "phi"]
    assert drift["coupling"][0][1][1] == 1.0
    assert description["conventions"]["retarded_equal_time_response"] == 0
    latex = system.to_latex()
    assert r"\operatorname{diag}\!\left(-0.7, 0.2\right)" in latex
    assert r"\Sigma &= \begin{pmatrix}0.5 & 0.1\\0.1 & 0.8\end{pmatrix}" in latex
    assert r"\delta_{ab}\left(0.05\,\exp" in latex
    assert r"F_{\mathrm{MSR}} &=-iF" in latex

    rotation = sw.SeparableRotation(
        temporal=sw.ExponentialTemporal(lam=0.05, sigma_t=0.3),
        angular=sw.LegendreAngular(0.7),
    )
    angular = replace(system, noise=replace(system.noise, kappa2=rotation))
    assert r"\left(0.7\right)P_{0}" in angular.to_latex()
    rotation = replace(rotation, angular=sw.LegendreAngular(True))
    angular = replace(system, noise=replace(system.noise, kappa2=rotation))
    assert r"\left(1\right)P_{0}" in angular.to_latex()


def test_system_describes_multiplicative_input_convention(demo1_system):
    white = sw.MultiplicativeImpulse(
        g0=[[1], [2]], g1=[[[0.1, 0.0]], [[0, 0.2]]], interpretation="stratonovich",
    )
    description = replace(demo1_system, noise=replace(demo1_system.noise, sigma2=white)).describe()
    assert description["noise"]["white_noise"]["input_alpha"] == 0.5
    assert description["noise"]["white_noise"]["g0"] == [[1.0], [2.0]]
    assert description["conventions"]["stochastic_calculus"] == "ito"


def test_system_description_never_samples_callbacks(demo1_system):
    class Callback:
        def __call__(self, *args):
            pytest.fail("describing the model must not evaluate callbacks")

        def __repr__(self):
            pytest.fail("describing the model must not stringify callbacks")

    system = replace(
        demo1_system, linear=sw.DiagonalA(Callback()),
        vertices=(sw.LocalVertex("J", Callback(), rank=2),),
    )
    description = system.describe()
    assert description["fidelity"] == "partial"
    assert description["drift"]["decay_rates"]["type"] == "opaque"
    assert description["drift"]["multiplier"] == -1
    assert description["local_drift"][0]["coupling"]["type"] == "opaque"
    assert r"-\operatorname{diag}" in system.to_latex()

    supplied = replace(system, explicit_R=Callback())
    assert supplied.describe()["drift"]["type"] == "supplied_response"
    assert r"R^{\mathrm{supplied}}" in supplied.to_latex()


@pytest.fixture(scope="module")
def demo1_expansion(demo1_system):
    """The orders-[0, 2, 4] expansion of ``demo1_system``.

    WF1, WF2 and WF4 each asked for *this same* expansion — same system,
    same observable, same orders — and ``System.expand`` has no in-memory
    memo (its ``cache_path`` cache is opt-in and off here), so the
    identical 1.7 s ``compute_moment`` ran three times.  ``Expansion`` is
    a frozen dataclass over frozen ``DiagramTerm``s and every consumer
    below is read-only, so one build serves all three.
    """
    return demo1_system.expand(("phi_a(x)", "phi_b(y)"), orders=[0, 2, 4])


def _C_t_closed_form(t1, t2, lam=0.05, sigma_t=0.3, gamma=1.0):
    """Closed-form C_t for OU kernel — see
    ``tests/test_deductive_numerics.py::C_closed_form``."""
    a = 1.0 / sigma_t
    tl, th = (t1, t2) if t1 <= t2 else (t2, t1)
    if tl <= 0:
        return 0.0
    gpa, gma = gamma + a, gamma - a
    E1 = np.expm1(2 * gamma * tl) / (2 * gamma)
    E2 = tl if abs(gma) < 1e-14 else np.expm1(gma * tl) / gma
    E3 = np.expm1(gpa * tl) / gpa
    E4 = np.exp(gma * th)
    I = E1 / gpa - E2 / gpa + E4 * E3 / gma - E1 / gma
    return lam * np.exp(-gamma * (t1 + t2)) * I


def _C_demo1(n1, t1, n2, t2):
    sigma_x = 1.0
    N = 2
    r = abs(float(np.asarray(n1).sum()) - float(np.asarray(n2).sum()))
    return _C_t_closed_form(t1, t2) * np.exp(-r / sigma_x) * np.eye(N)


# =====================================================================
# WF1 — expand consistency
# =====================================================================


def test_WF1_expand_produces_expected_diagram_counts(demo1_expansion):
    """System.expand at orders 0, 2, 4 yields the canonical counts
    (1 + 6 + 64 = 71 diagrams) produced by the raw compute_moment
    path on the same physical spec."""
    exp = demo1_expansion
    assert len(exp.diagrams(0)) == 1, (
        "order-0 should be a single self-loop"
    )
    assert len(exp.diagrams(2)) == 6
    assert len(exp.diagrams(4)) == 64


@pytest.mark.parametrize("observable,order,target,n_terms", [
    (("phi_a(x)", "phi_b(y)", "phi_c(z)", "phi_d(w)"), 0, "moment", 3),
    (("phi_a(x)", "phi_b(y)", "phi_c(z)", "phi_d(w)"), 0, "connected", 0),
    (("phi_a(x)", "phi_b(y)"), 1, "moment", 0),
    (("psi_a(x)", "phi_b(y)", "psi_c(z)", "phi_d(w)", "phi_e(x)", "phi_f(w)"),
     0, "moment", 9),
])
def test_diagram_iteration_respects_gaussian_and_empty_orders(
    demo1_system, observable, order, target, n_terms,
):
    expected = demo1_system.expand(
        observable, orders=order, target=target, routing="multiplicity",
    ).diagrams(order)
    assert len(expected) == n_terms
    assert list(demo1_system.iter_diagrams(
        iter(observable), order=order, target=target,
    )) == expected
    assert list(demo1_system.iter_batches(observable, order=order, target=target)) == (
        [tuple(expected)] if expected else []
    )


def test_batches_preserve_mixed_vertex_order_and_last_partial_batch(demo1_system):
    system = replace(
        demo1_system,
        nonlocal_vertices=[sw.NonLocalVertex("K", order=3, coupling=np.ones((2,) * 3))],
    )
    observable = ("phi_a(x)", "phi_b(y)")
    options = dict(target="connected", diag_R=False, diag_C=False, response_phase=False)
    expected = system.expand(
        observable, orders=2, routing="multiplicity", **options,
    ).diagrams(2)
    assert len(expected) > 3 and len(expected) % 3
    batches = system.iter_batches(iter(observable), order=np.int64(2),
                                  batch_size=np.int64(3), **options)
    assert iter(batches) is batches
    assert list(batches) == [tuple(expected[i:i + 3]) for i in range(0, len(expected), 3)]
    assert list(system.iter_diagrams(observable, order=2, **options)) == expected


@pytest.mark.parametrize("order,n_fields", [(0, 10), (0, 2020), (4, 2)])
def test_closing_after_the_first_diagram_avoids_building_the_tail(
    demo1_system, order, n_fields, monkeypatch,
):
    from sft_wick.perturbation import DiagramTerm

    observable = tuple(f"phi_a(x{i})" for i in range(n_fields))
    original = DiagramTerm.__init__
    constructions = 0

    def counted(self, *args, **kwargs):
        nonlocal constructions
        constructions += 1
        # Allow the replacements used while reducing a single diagram.
        assert constructions < 32, "constructed the tail before yielding the first term"
        original(self, *args, **kwargs)

    monkeypatch.setattr(DiagramTerm, "__init__", counted)
    terms = demo1_system.iter_diagrams(observable, order=order)
    assert constructions == 0
    assert iter(terms) is terms
    assert isinstance(next(terms), DiagramTerm)
    after_first = constructions
    terms.close()
    assert list(terms) == []
    assert constructions == after_first


def test_free_response_partners_leave_capacity_for_later_labels(demo1_system, monkeypatch):
    from sft_wick import wick

    # Once a physical b supplies a response a, the reverse edge is forbidden.
    # All c slots are then needed for b. Trying permutations of the remaining
    # slots cannot rescue a prefix in which a has taken even one of those c's.
    k = 7
    observable = (
        ["phi_a(b)"] * (k - 1) + ["phi_a(c)"] * k + ["phi_a(b)"] + ["phi_a(a)"] * k
        + ["psi_a(a)"] * k + ["psi_a(b)"] * k + ["psi_a(d)"] * k
    )
    original = wick.r_vanishes
    checks = 0

    def counted(edges):
        nonlocal checks
        checks += 1
        assert checks < 2000, "enumerated operator permutations of an infeasible assignment"
        return original(edges)

    monkeypatch.setattr(wick, "r_vanishes", counted)
    first = next(demo1_system.iter_diagrams(observable, order=0))
    assert [(p.spatial_left, p.spatial_right) for p in first.propagators] == (
        [("b", "a")] * k + [("c", "b")] * k + [("a", "d")] * k
    )


@pytest.mark.parametrize("options", [
    {"order": True}, {"order": -1}, {"order": [2]}, {"order": 1, "batch_size": 0},
    {"order": 1, "batch_size": True}, {"order": 1, "batch_size": 2.5},
    {"order": 2, "collect_topology": False}, {"order": 1, "routing": "unknown"},
    {"order": 1, "indices": [-1]}, {"order": 1, "indices": [True]},
    {"order": 1, "indices": bytearray(b"\x00")}, {"order": 1, "indices": memoryview(b"\x00")},
])
def test_diagram_batches_validate_arguments_even_at_empty_orders(demo1_system, options):
    with pytest.raises((TypeError, ValueError)):
        list(demo1_system.iter_batches(("phi_a(x)", "phi_b(y)"), **options))


@pytest.mark.parametrize("method", ["expand", "iter_diagrams", "iter_batches"])
def test_invalid_expansion_request_precedes_rate_sampling(demo1_system, method):
    def rate(t):
        pytest.fail("invalid request sampled the model's decay rates")

    model = replace(demo1_system, linear=sw.DiagonalA(rate))
    call = getattr(model, method)
    order = "orders" if method == "expand" else "order"
    for invalid, error in [
        ({order: True}, TypeError), ({"certify": "no"}, TypeError),
        ({"routing": "other"}, ValueError), ({"iso_C": "no"}, TypeError),
        ({"target": "other"}, ValueError), ({"collect_topology": False}, ValueError),
        ({"cache_path": 123}, TypeError),
    ]:
        with pytest.raises(error):
            call(("phi_a(x)", "phi_b(y)"), **{order: 1, **invalid})


def test_max_noise_power_validation_and_zero_grade_response(demo1_system):
    phi, psi = demo1_system.build_fields()
    observable = (phi("a", "x"), psi("b", "y"))
    opts = {"orders": 0, "target": "connected", "progress": False}
    for invalid in (True, np.bool_(False), 1.0, "1"):
        with pytest.raises(TypeError, match="max_noise_power"):
            demo1_system.expand(observable, max_noise_power=invalid, **opts)
    with pytest.raises(ValueError, match="non-negative"):
        demo1_system.expand(observable, max_noise_power=-1, **opts)
    with pytest.raises(ValueError, match="target='connected'"):
        demo1_system.expand(observable, **{**opts, "target": "moment"}, max_noise_power=0)
    response = demo1_system.expand(observable, max_noise_power=np.int64(0), **opts)
    assert [term.noise_power for term in response.diagrams(0)] == [0]


def test_unpairable_stream_preserves_custom_component_binding(demo1_system):
    class ScopedIndex(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            if type(other) is str and str(self) == other:
                raise ValueError("component label collides with generated name")
            return super().__eq__(other)

    phi, _ = demo1_system.build_fields()
    observable = [phi(ScopedIndex("i_0"), "x")]
    with pytest.raises(ValueError, match="component label collides"):
        list(demo1_system.iter_diagrams(observable, order=2))


def test_free_feasibility_avoids_factorial_label_reordering(demo1_system):
    # Fixed-edge path with distinct non-twin loss labels (exercises bidirectional
    # dominance reduction and subset memoization; both O(m!) and naive O(2^m) stall).
    m = 16
    obs_edges = (
        ["phi_a(s)"]
        + ["phi_a(x1)"] * 2
        + [f"phi_a(x{i})" for i in range(2, m + 1) for _ in range(i)]
        + ["phi_a(s)"] * (m + 18)
        + ["phi_a(t)"] * (m + 16)
        + ["psi_a(z)"]
        + ["psi_a(t)"] * (m + 19)
        + [f"psi_a(x{i})" for i in range(1, m + 1) for _ in range(i + 1)]
    )
    it = demo1_system.iter_diagrams(obs_edges, order=0)
    first = next(it)
    it.close()
    assert len(first.propagators) == len(obs_edges) // 2

    # Mandatory-slot path with loss labels (exercises backward dominance and twin chaining).
    obs_mandatory = (
        ["phi_a(z)"] * (2 * m + 1)
        + ["phi_a(s)"] * (2 * m + 2)
        + ["phi_a(t)"] * (2 * m + 5)
        + [f"phi_a(x{i})" for i in range(1, m + 1)]
        + ["psi_a(t)"] * (2 * m + 2)
        + ["psi_a(z)"] * (2 * m + 2)
        + [f"psi_a(x{i})" for i in range(1, m + 1) for _ in range(2)]
    )
    it = demo1_system.iter_diagrams(obs_mandatory, order=0)
    first_m = next(it)
    it.close()
    assert len(first_m.propagators) == len(obs_mandatory) // 2


def _first_free_response_sources(system, monkeypatch, physical, response, choice_limit):
    from collections import Counter
    from contextlib import closing
    from graphlib import TopologicalSorter

    from sft_wick import wick

    observable = [f"phi_a({label})" for label in physical] + [
        f"psi_a({label})" for label in response
    ]

    # Count every search choice until delivery, including later prefixes.
    walk = wick._walk
    choices = 0

    def counted_walk(depth, steps):
        def counted_steps(level):
            nonlocal choices
            for choice in steps(level):
                choices += 1
                assert choices < choice_limit, "explored too many choices before yielding the first term"
                yield choice

        return walk(depth, counted_steps)

    monkeypatch.setattr(wick, "_walk", counted_walk)
    with closing(system.iter_diagrams(observable, order=0)) as stream:
        term = next(stream)
    assert term.rational_prefactor == sw.Rational(1)
    assert all(prop.kind == "R" for prop in term.propagators)
    sources = [prop.spatial_left for prop in term.propagators]
    targets = [prop.spatial_right for prop in term.propagators]
    assert targets == response
    assert Counter(sources) == Counter(physical)
    causal_order = TopologicalSorter()
    for source, target in zip(sources, targets):
        causal_order.add(target, source)
    causal_order.prepare()  # Raises CycleError on a closed response loop.
    return sources


def test_free_first_term_with_a_gain_behind_a_fixed_response(demo1_system, monkeypatch):
    # Trying g -> h first leaves g needing one more slot than s provides.
    # Only h can increase the stock, and every x costs one slot. A live
    # alternative orders s, h, the x's in reverse, then g and q.
    losses = 16
    stock = 3 * losses + 10
    physical = ["g"] + ["s"] * stock + ["h"] * (losses + 3) + ["g"] * (losses + 1)
    response = ["h"] + ["g"] * (stock + 1)
    for i in range(1, losses + 1):
        slots = losses + i + 4
        physical.extend([f"x{i}"] * slots)
        response.extend([f"x{i}"] * (slots + 1))
    response.extend(["q"] * (losses + 3))
    sources = _first_free_response_sources(demo1_system, monkeypatch, physical, response, 2**losses)
    assert sources[0] == "s"


def test_free_first_term_with_required_predecessor_losses(demo1_system, monkeypatch):
    # In the attempted prefix x -> y -> g -> h, every x spends a slot
    # before g. Then g cannot afford its demand until h releases its gain.
    losses = 12
    stock = losses + 3
    gain = losses + 2
    xs = [f"x{i}" for i in range(losses)]
    ys = [f"y{i}" for i in range(losses)]
    physical = xs + ys + ["g"] + ["s"] * stock + ["h"] * gain + ["g"] * stock + ys
    response = ys + ["g"] * losses + ["h"] + ["g"] * stock + ["q"] * (stock + gain - losses)
    for x, y in zip(xs, ys):
        response.extend([x, y])
    sources = _first_free_response_sources(demo1_system, monkeypatch, physical, response, 2**16)
    assert sources[:2 * losses + 1] == xs + ys + ["s"]


def test_free_first_term_counts_only_gains_that_can_start(demo1_system, monkeypatch):
    # With both edges from every x fixed, its y can only repay that x's loss.
    # Neither g nor h can borrow the other gain to start above the initial stock.
    pairs = 10
    stock = pairs + 3
    gain = pairs + 2
    xs = [f"x{i}" for i in range(pairs)]
    ys = [f"y{i}" for i in range(pairs)]
    zs = [f"z{i}" for i in range(pairs)]
    physical = xs + xs + ys + ["s"] * stock + ["g"] * (4 + gain) + ["h"] * (stock + 1 + gain) + ys
    response = ys + zs + ["g"] * (pairs + 4) + ["h"] * (stock + 1) + ["q"] * (stock + 2 * gain - pairs)
    for x, y in zip(xs, ys):
        response.extend([x, y])
    sources = _first_free_response_sources(demo1_system, monkeypatch, physical, response, 2**16)
    assert sources[:2 * pairs] == xs + xs[:-1] + [ys[0]]


def test_free_partner_selection_preserves_required_response_slots(demo1_system):
    # Selecting c for the first response b requires both remaining responses
    # at c to use separate a slots. The two b slots then form the covariance.
    observable = [f"phi_a({point})" for point in "caabb"] + [
        f"psi_a({point})" for point in "bcc"
    ]
    terms = list(demo1_system.iter_diagrams(observable, order=0))
    expected = demo1_system.expand(observable, orders=0, routing="multiplicity").diagrams(0)
    assert len(terms) == 14
    assert terms == expected
    first = [(p.kind, p.spatial_left, p.spatial_right) for p in terms[0].propagators]
    assert first == [("R", "c", "b"), ("R", "a", "c"), ("R", "a", "c"), ("C", "b", "b")]


@pytest.mark.parametrize("order,n_fields", [(0, 8), (4, 2)])
def test_sparse_diagram_iteration_constructs_only_the_selected_terms(
    demo1_system, order, n_fields, monkeypatch,
):
    from sft_wick.perturbation import DiagramTerm

    obs = tuple(f"phi_a(x{i})" for i in range(n_fields))
    eager = demo1_system.expand(obs, orders=order, routing="multiplicity").diagrams(order)
    last = len(eager) - 1
    indices = [np.int64(last), 1, last + 7, 0, 1]
    expected = [eager[0], eager[1], eager[last]]
    original = DiagramTerm.__init__
    count = 0

    def counted(self, *args, **kwargs):
        nonlocal count
        count += 1
        original(self, *args, **kwargs)

    monkeypatch.setattr(DiagramTerm, "__init__", counted)
    assert list(demo1_system.iter_diagrams(obs, order=order, indices=iter(indices))) == expected
    # A traversal constructing skipped terms would allocate at least len(eager) terms.
    assert 0 < count < len(eager)
    count = 0
    assert list(demo1_system.iter_batches(obs, order=order, indices=indices, batch_size=2)) == [
        tuple(expected[:2]), (expected[-1],),
    ]
    assert 0 < count < len(eager)


@pytest.mark.parametrize("routing,mean", [("enumerate", None), ("multiplicity", [0.4, -0.2])])
def test_diagram_iteration_preserves_routing_and_external_means(demo1_system, routing, mean):
    system = (demo1_system if mean is None else
              replace(demo1_system, initial_state=sw.InitialState(mean=mean)))
    observable = ("phi_a(x)", "phi_b(y)")
    expected = system.expand(observable, orders=2, routing=routing).diagrams(2)
    assert expected
    assert list(system.iter_diagrams(iter(observable), order=2, routing=routing)) == expected


def test_iteration_publishes_only_complete_certified_cache_entries(demo1_system, tmp_path, monkeypatch):
    from sft_wick._value_certificate import ValueFixture

    observable = ("phi_a(x)", "phi_b(y)")
    options = dict(routing="multiplicity", cache_path=tmp_path)
    eager = demo1_system.expand(observable, orders=2, **options)
    assert eager.certificate is None
    first, = next(demo1_system.iter_batches(
        observable, order=2, batch_size=1, certify=True, **options,
    ))
    assert first == eager.diagrams(2)[0]
    cached = demo1_system.expand(observable, orders=2, **options)
    assert cached.diagrams(2) == eager.diagrams(2)
    assert set(cached.raw_result.order_terms) == {0, 1, 2}
    assert cached.certificate is not None
    entry, = tmp_path.glob("*.joblib")
    certified_bytes = entry.read_bytes()
    monkeypatch.setattr(ValueFixture, "emitted", lambda *args: complex(float("nan")))
    with pytest.raises(sw.CertificateError, match="value certificate"):
        next(demo1_system.iter_diagrams(observable, order=2, indices=[], certify=True, **options))
    assert entry.read_bytes() == certified_bytes


def test_expansion_cache_reuses_action_across_parameter_values(
    demo1_system, tmp_path, monkeypatch,
):
    from sft_wick import perturbation

    compute = perturbation.compute_moment
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return compute(*args, **kwargs)

    monkeypatch.setattr(perturbation, "compute_moment", counted)
    obs = ("phi_a(x)", "phi_b(y)")
    options = dict(orders=[0, 2], cache_path=tmp_path, progress=False)
    original = demo1_system.expand(obs, **options)
    modified = replace(
        demo1_system,
        linear=sw.DiagonalA(gamma=[0.7, 0.7]),
        vertices=[sw.LocalVertex("F", coupling=np.ones((2, 2, 2)))],
        t_min=0.3,
    )
    cached = modified.expand(obs, **options)
    assert len(calls) == 1
    assert cached.system is modified
    assert cached.diagrams(2) == original.diagrams(2)

    # A generated vertex is part of the lowered action even when the
    # public LocalVertex list is unchanged.
    with_cumulant = replace(
        modified, initial_state=sw.InitialState(cumulants=(np.ones((2,) * 3),))
    )
    with_cumulant.expand(obs, **options)
    assert len(calls) == 2


def test_expansion_cache_hit_does_not_bypass_parameter_refusals(
    demo1_system, tmp_path,
):
    obs = ("phi_a(x)", "phi_b(y)")
    options = dict(orders=[0, 2], cache_path=tmp_path, progress=False)
    demo1_system.expand(obs, **options)
    mixing = replace(
        demo1_system,
        initial_state=sw.InitialState(covariance=[[1.0, 0.2], [0.2, 1.0]]),
    )
    with pytest.raises(ValueError, match="diag_C=True"):
        mixing.expand(obs, **options)


# =====================================================================
# WF2 — summary() reports sensible structure
# =====================================================================


def test_WF2_summary_purely_local_theory(demo1_expansion):
    summary = demo1_expansion.summary()

    # All 3 orders present
    assert set(summary) == {0, 2, 4}

    # vertex_type histogram should only contain 'F' (and maybe '' for
    # the order-0 term that has no coupling factors).
    for o, info in summary.items():
        labels = set(info["by_vertex_type"])
        assert labels.issubset({"F", ""}), (
            f"order {o}: unexpected vertex types {labels}"
        )

    # Order 4 has at least one diagram with 3 cross-group C's
    assert max(summary[4]["by_n_cross_C"]) >= 3


# =====================================================================
# WF3 — FF / FK classification
# =====================================================================


def test_WF3_FF_FK_classification():
    """Add a non-local cubic vertex (κ^(3)) and check that
    ``Expansion.by_vertex_type`` produces demo2's 6 FF + 2 FK
    split at order 2."""
    N = 2
    F = np.zeros((N, N, N))
    F[0, 1, 1] = 1.0
    F[1, 0, 1] = 0.5
    F[1, 1, 0] = 0.5
    K = np.zeros((N, N, N))
    K[0, 0, 0] = 1.0
    K[1, 1, 1] = 1.0

    system = sw.System(
        field=sw.FieldSpec("phi", n_components=N),
        linear=sw.DiagonalA(gamma=[1.0, 1.0]),
        # Bare tensors — wrapper applies -i (local F) and +i/6 (K, κ^(3)).
        vertices=[sw.LocalVertex("F", coupling=F)],
        nonlocal_vertices=[sw.NonLocalVertex("K", order=3, coupling=K)],
        noise=sw.GaussianNoise(
            kappa2=sw.SeparableTranslation(
                temporal=sw.ExponentialTemporal(lam=0.05, sigma_t=0.3),
                spatial=sw.ExponentialSpatial(sigma_x=1.0),
            ),
        ),
    )
    exp = system.expand(
        ("phi_a(x)", "phi_b(y)"), orders=[2],
    )
    groups = exp.by_vertex_type(order=2)
    assert "F" in groups and len(groups["F"]) == 6
    assert "FK" in groups and len(groups["FK"]) == 2


# =====================================================================
# WF4 — end-to-end sweep matches known reference
# =====================================================================


def test_WF4_end_to_end_matches_validate_phase5(demo1_expansion, demo1_system):
    """Sweep via the wrapper and assert six recorded end-to-end values to
    1e-5 relative.

    A golden-file pin of the whole path -- expansion, propagator cache,
    spatial tables, QMC integration, sweep assembly -- at fixed sampler
    settings, not a physics reference: the configuration's own seed
    scatter is 3 % to 18 % at orders 2 and 4, which is why demo 1's paper
    sweep uses ``gauss_legendre`` instead
    (``examples/demo1/L2/INTEGRATION_ERROR.md``).  The values came from a
    ``validate_phase5.py`` run; that script stopped reporting
    time-integrated moments in 0.4.x and no longer produces them.  The
    L1-versus-raw-API equivalence they used to stand for is checked
    deterministically elsewhere (``test_system_t_min``,
    ``test_nonlocal_leg_order``, ``test_matrix_r_batched``,
    ``test_equal_time_nonlocal`` all drive both routes)."""
    exp = demo1_expansion
    props = demo1_system.propagators(
        t_max=15.0, n_grid_t=60,
        c_closed_form=_C_demo1, table_rtol=None,
    )

    # Re-pinned twice, each time against the current value rather than by
    # loosening the 1e-5 tolerance.
    #
    # 1. When the C-table diagonal kink was fixed (see test_F21_* in
    #    test_msr_numerics_regressions.py): C(t1,t2) has a derivative
    #    discontinuity of exactly -sigma2(t) on t1 == t2, which a
    #    tensor-product spline cannot represent, and on the diagonal the
    #    table did not converge at all (22.3% at n_grid=41, still 21.4% at
    #    321) while staying clean O(h^4) off it.  The four INTERACTING
    #    entries moved; both order-0 entries did not, which is the
    #    consistency check -- order 0 has no tadpole, so it never
    #    evaluates C on the diagonal:
    #
    #      (0,0,0.5,2): 3.212865e-02 -> 3.222453e-02   (rel 2.98e-03)
    #      (0,0,0.5,4): 2.231587e-03 -> 2.236403e-03   (rel 2.16e-03)
    #      (1,1,1.0,2): 9.620743e-03 -> 9.627814e-03   (rel 7.35e-04)
    #      (1,1,1.0,4): 7.882002e-04 -> 7.887824e-04   (rel 7.39e-04)
    #
    # 2. When the Sobol samplers moved to 64-bit points (see
    #    tests/test_qmc_sobol_bits.py).  scipy scrambles the sequence, so a
    #    different `bits` is a different point set and every QMC draw moves
    #    by its own sampling error -- here 5.0e-04 at order 0, 3.3e-02 and
    #    2.8e-02 at r = 0.5, and 1.2e-01 and 1.9e-01 at r = 1.0.  All six
    #    entries moved:
    #
    #      (0,0,0.0,0): 3.996863e-01 -> 3.994859e-01
    #      (0,0,0.5,0): 2.424220e-01 -> 2.423005e-01
    #      (0,0,0.5,2): 3.222453e-02 -> 3.116579e-02
    #      (0,0,0.5,4): 2.236403e-03 -> 2.298346e-03
    #      (1,1,1.0,2): 9.627814e-03 -> 8.460075e-03
    #      (1,1,1.0,4): 7.887824e-04 -> 9.350323e-04
    # 3. When the C band around the diagonal moved to the
    #    (min(t1,t2), |t1-t2|) chart.  The kink fix in (1) repaired only
    #    exactly-equal times; within one grid spacing of the diagonal the
    #    tensor-product table still crossed the kink, where it lost four
    #    orders of magnitude.  Order 0 integrates C over the swept
    #    external times and so reads that band, which is why it moves now
    #    and did not move under (1).  All six re-pinned values moved by
    #    2.5e-04 to 9.6e-04 relative, inside the sampler's own scatter:
    #    the order-0 time integral is 3.99462e-01 (r = 0) and 2.42286e-01
    #    (r = 0.5) by direct quadrature of _C_t_closed_form, against the
    #    new 3.99357e-01 / 2.42222e-01 and the old 3.99486e-01 /
    #    2.42301e-01; every one is within the ~5e-04 seed scatter.
    reference = {
        (0, 0, 0.0, 15.0, 0): 3.993569e-01,
        (0, 0, 0.5, 15.0, 0): 2.422222e-01,
        (0, 0, 0.5, 15.0, 2): 3.115807e-02,
        (0, 0, 0.5, 15.0, 4): 2.296503e-03,
        (1, 1, 1.0, 15.0, 2): 8.454413e-03,
        (1, 1, 1.0, 15.0, 4): 9.341305e-04,
    }

    # The grid is DERIVED from the reference table rather than being a
    # Cartesian box drawn around it.  The box (3 separations x 2 component
    # pairs x 3 orders) evaluated 18 cells; only these 6 are ever read, so
    # 12 QMC integrations at ~2.3 s each were computed and discarded.
    #
    # Splitting the box into one sweep per (component pair, order) block
    # cannot move a retained value: `Expansion.sweep` flattens the grid to
    # independent `evaluate` tasks, each re-seeded with the same `seed`,
    # and `integrate_diagrams` integrates each order's diagrams
    # separately.  Verified rather than assumed -- all six values are
    # bit-identical to the 3x2x3 box's, e.g. (0,0,0.5,4) is
    # 0.002236402700096169 either way.
    blocks: dict[tuple, list] = {}
    for (a, b, r, t_f, ord_) in reference:
        blocks.setdefault((a, b, t_f, ord_), []).append(r)

    frames = []
    for (a, b, t_f, ord_), separations in blocks.items():
        frames.append(exp.sweep(
            props,
            positions_grid={"x": [0.0], "y": sorted(set(separations))},
            t_final_grid=[t_f],
            component_pairs=[(a, b)],
            orders=[ord_],
            # validate_phase5.py reference values are time-integrated
            # (``integrate_moment`` integrates all externals over
            # ``[0, lambda_f]``).  Match that convention here.
            integrate_over="all",
            n_samples=2 ** 13,
            seed=42,
        ).totals())
    # Each block above carries a single component pair, so none of them
    # exercises `sweep`'s Cartesian product over `component_pairs` -- the
    # 3x2x3 box did, and no other test in the suite passes a multi-entry
    # `component_pairs`.  Order 0 restores that axis for ~0.5 s, and can
    # be *asserted* rather than merely run: gamma_0 == gamma_1 and
    # C_{ab} = delta_{ab} C_t(t1,t2) e^{-r}, so the two diagonal pairs are
    # the same number.  Both (1,1) rows are therefore pinned by the (0,0)
    # references already in the table -- a symmetry consequence, not a
    # fresh snapshot of today's output.  (The box computed these two cells
    # too, and asserted nothing about them.)
    pair_axis = exp.sweep(
        props,
        positions_grid={"x": [0.0], "y": [0.0, 0.5]},
        t_final_grid=[15.0],
        component_pairs=[(0, 0), (1, 1)],
        orders=[0],
        integrate_over="all",
        n_samples=2 ** 13,
        seed=42,
    ).totals()
    frames.append(pair_axis)
    for r in (0.0, 0.5):
        vals = {}
        for (a, b) in ((0, 0), (1, 1)):
            m = ((pair_axis["a"] == a) & (pair_axis["b"] == b)
                 & (abs(pair_axis["y"] - r) < 1e-12))
            assert len(pair_axis.loc[m]) == 1, (
                f"component_pairs axis: {len(pair_axis.loc[m])} rows for "
                f"(a={a}, b={b}, r={r})"
            )
            vals[(a, b)] = float(pair_axis.loc[m, "value"].iloc[0])
        assert vals[(1, 1)] == vals[(0, 0)], (
            f"order-0 component symmetry broken at r={r}: "
            f"(0,0)={vals[(0, 0)]!r} vs (1,1)={vals[(1, 1)]!r}"
        )
        # ... and the shared value is the one validate_phase5.py pins.
        ref = reference[(0, 0, r, 15.0, 0)]
        assert abs(vals[(1, 1)] - ref) / abs(ref) < 1e-5

    totals = pd.concat(frames, ignore_index=True)

    bad = []
    for (a, b, r, t_f, ord_), expected in reference.items():
        mask = (
            (totals["a"] == a)
            & (totals["b"] == b)
            & (abs(totals["y"] - r) < 1e-12)
            & (abs(totals["t_final"] - t_f) < 1e-12)
            & (totals["order"] == ord_)
        )
        got = float(totals.loc[mask, "value"].iloc[0])
        rel = abs(got - expected) / abs(expected)
        if rel >= 1e-5:
            bad.append(
                f"  (a={a},b={b},r={r},t_f={t_f},ord={ord_}): "
                f"got {got:.6e} ref {expected:.6e} rel {rel:.2e}"
            )
    assert not bad, "WF4 reference mismatches:\n" + "\n".join(bad)


# =====================================================================
# WF5 — SweepResult.totals() shape and content
# =====================================================================


def test_WF5_sweep_totals_schema(demo1_system):
    """``totals()`` returns a DataFrame with exactly one row per
    (x, y, t_final, a, b, order) group."""
    exp = demo1_system.expand(
        ("phi_a(x)", "phi_b(y)"), orders=[0, 2],
    )
    props = demo1_system.propagators(
        t_max=3.0, n_grid_t=40, c_closed_form=_C_demo1, table_rtol=None,
    )
    sweep = exp.sweep(
        props,
        positions_grid={"x": [0.0], "y": [0.0, 0.5]},
        t_final_grid=[1.0],
        component_pairs=[(0, 0)],
        orders=[0, 2],
        integrate_over="all",  # consistent with WF4's convention
        n_samples=2 ** 10,
        seed=1,
    )
    totals = sweep.totals()
    expected_columns = {"x", "y", "t_final", "a", "b", "order", "value"}
    assert expected_columns.issubset(totals.columns)

    # 2 r-values × 1 t × 1 (a,b) × 2 orders = 4 rows.
    assert len(totals) == 4

    # by_vertex_type_totals groups by vertex_type instead of order.
    vt = sweep.by_vertex_type_totals()
    assert "vertex_type" in vt.columns
    # Purely local: all vtype labels are 'F' (order 2) or '' (order 0).
    assert set(vt["vertex_type"]).issubset({"F", ""})


# =====================================================================
# WF11 — two-time observables through the declarative sweep API
# =====================================================================
#
# Every integrator now takes per-point `external_times`, but until this the
# workflow layer could not reach it: `sweep()` took `t_final_grid` scalars and
# pinned all externals there.  With every external at one time Theta kills the
# R joining them, so *every* observable carrying an external response leg came
# back identically 0 -- which makes R(t,t') and C(t,t'), the DMFT order
# parameters, unreachable from the documented API.
#
# `external_times_grid` mirrors `positions_grid`: one list per external point,
# swept as a further Cartesian axis.  These reuse `demo1_system` at order 0,
# where the coupling is irrelevant, with the closed-form C so no dblquad runs.

_WF11_GAMMA = 1.0


def _wf11_props(demo1_system, t_max=6.0, n_grid_t=30):
    return demo1_system.propagators(
        t_max=t_max, n_grid_t=n_grid_t, c_closed_form=_C_demo1, table_rtol=None,
    )


def test_WF11_sweep_reaches_two_time_response(demo1_system):
    """R(T, t') must come out of `sweep`, not the identically-zero value."""
    exp = demo1_system.expand(("phi_a(x)", "psi_b(y)"), orders=[0])
    props = _wf11_props(demo1_system)

    T = 4.0
    tprimes = [1.0, 2.0, 3.0]
    sweep = exp.sweep(
        props,
        positions_grid={"x": [0.0], "y": [0.0]},
        t_final_grid=[T],
        external_times_grid={"x": [T], "y": tprimes},
        component_pairs=[(0, 0)],
        orders=[0],
        method="nquad",
    )
    tot = sweep.totals()
    assert "t_y" in tot.columns, tot.columns.tolist()

    for tp in tprimes:
        row = tot[(abs(tot["t_y"] - tp) < 1e-12) & (tot["order"] == 0)]
        assert len(row) == 1, f"t'={tp}: {len(row)} rows"
        got = float(row["value"].iloc[0])
        assert got == pytest.approx(np.exp(-_WF11_GAMMA * (T - tp)), rel=1e-9, abs=0.0)
        assert got != 0.0


def test_WF11_equal_times_still_give_zero_for_a_response(demo1_system):
    """Theta is untouched: pinning both externals together stays exactly 0.

    This is the behaviour the feature works around, not one it changes.
    """
    exp = demo1_system.expand(("phi_a(x)", "psi_b(y)"), orders=[0])
    props = _wf11_props(demo1_system)
    # ... and the user is told why, instead of getting a silent table of zeros.
    with pytest.warns(UserWarning, match="response leg"):
        tot = exp.sweep(
            props,
            positions_grid={"x": [0.0], "y": [0.0]},
            t_final_grid=[4.0],
            component_pairs=[(0, 0)],
            orders=[0],
            method="nquad",
        ).totals()
    assert float(tot["value"].iloc[0]) == pytest.approx(0.0, abs=1e-14)


def _wf11_response(demo1_system, entry, integrate_over, T=4.0, external_times=None):
    """R(x, y) at order 0 through ``evaluate`` or ``sweep`` with both points at
    the origin: the value and the response warnings raised on the way."""
    exp = demo1_system.expand(("phi_a(x)", "psi_b(y)"), orders=[0])
    props = _wf11_props(demo1_system)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if entry == "evaluate":
            value = exp.evaluate(
                props, positions={"x": 0.0, "y": 0.0}, t_final=T,
                component_pair=(0, 0), orders=[0],
                integrate_over=integrate_over, external_times=external_times,
                method="nquad",
            ).total
        else:
            value = exp.sweep(
                props, positions_grid={"x": [0.0], "y": [0.0]},
                t_final_grid=[T], component_pairs=[(0, 0)], orders=[0],
                integrate_over=integrate_over, method="nquad",
                external_times_grid=(
                    None if external_times is None
                    else {k: [v] for k, v in external_times.items()}
                ),
            ).totals()["value"].iloc[0]
    warned = [w for w in caught if "response leg" in str(w.message)]
    return complex(value).real, warned


@pytest.mark.parametrize("entry", ["evaluate", "sweep"])
@pytest.mark.parametrize(
    "integrate_over, closed_form",
    [("all", lambda T: T - 1.0 + np.exp(-T)), ({"y"}, lambda T: 1.0 - np.exp(-T))],
    ids=["all", "psi_point"],
)
def test_WF11_a_swept_response_point_is_not_warned_about(
    demo1_system, entry, integrate_over, closed_form,
):
    """With the time of y swept over [0, T] the value is not 0, so the
    equal-time warning must not fire.

    R(t_x, t_y) = exp(-(t_x - t_y)) for t_y < t_x integrates to
    T - 1 + exp(-T) with both points swept and to 1 - exp(-T) with y alone
    (x at T).  The warning used to fire on both.
    """
    value, warned = _wf11_response(demo1_system, entry, integrate_over)
    assert value == pytest.approx(closed_form(4.0), rel=1e-9, abs=0.0)
    assert not warned, [str(w.message) for w in warned]


@pytest.mark.parametrize("entry", ["evaluate", "sweep"])
def test_WF11_a_held_response_point_is_still_warned_about(demo1_system, entry):
    """Sweeping x alone leaves y at T, the latest time, so no point is later
    than y, the value is exactly 0 and the warning stays, once: ``sweep``
    warns for the whole grid, not again from each point's ``evaluate``."""
    value, warned = _wf11_response(demo1_system, entry, {"x"})
    assert value == pytest.approx(0.0, abs=1e-14)
    assert len(warned) == 1, [str(w.message) for w in warned]


@pytest.mark.parametrize("entry", ["evaluate", "sweep"])
@pytest.mark.parametrize(
    "external_times, expected",
    [
        ({"x": 2.0}, 0.0),
        ({"x": 5.0}, np.exp(-1.0)),
        ({"y": 2.0}, np.exp(-2.0)),
    ],
    ids=["phi_pinned_earlier", "phi_pinned_past_t_final", "psi_pinned_earlier"],
)
def test_WF11_the_warning_compares_the_response_point_with_pinned_points(
    demo1_system, entry, external_times, expected,
):
    """With T = 4 and one point pinned, the other sits at T.  Pinning x at 2
    leaves y at 4 with nothing later, so the value is exactly 0 and must warn;
    the warning used to stay quiet there.  Pinning x at 5 or y at 2 puts x
    after y, the value is R = exp(-(t_x - t_y)), and nothing may warn."""
    value, warned = _wf11_response(
        demo1_system, entry, None, external_times=external_times,
    )
    assert value == pytest.approx(expected, rel=1e-9, abs=1e-14)
    assert len(warned) == (1 if expected == 0.0 else 0), [
        str(w.message) for w in warned
    ]


def test_WF11_a_sweep_counts_the_settings_that_are_zero(demo1_system):
    """x pinned at 2.5 is later than y at T = 2, where R = exp(-0.5), and
    earlier than y at T = 3, where the value is 0.  The sweep warns once and
    names one of its two settings."""
    exp = demo1_system.expand(("phi_a(x)", "psi_b(y)"), orders=[0])
    props = _wf11_props(demo1_system)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tot = exp.sweep(
            props, positions_grid={"x": [0.0], "y": [0.0]},
            t_final_grid=[2.0, 3.0], external_times_grid={"x": [2.5]},
            component_pairs=[(0, 0)], orders=[0], method="nquad",
        ).totals()
    warned = [str(w.message) for w in caught if "response leg" in str(w.message)]
    assert len(warned) == 1 and "1 of the 2" in warned[0], warned
    values = {float(t): complex(v).real for t, v in zip(tot["t_final"], tot["value"])}
    assert values[2.0] == pytest.approx(np.exp(-0.5), rel=1e-9, abs=0.0)
    assert values[3.0] == pytest.approx(0.0, abs=1e-14)


@pytest.mark.parametrize("entry", ["evaluate", "sweep", "integrate_diagrams"])
def test_WF11_integrate_over_may_be_a_one_shot_iterator(demo1_system, entry):
    """A generator of point names is read once.  With y swept, R integrates
    to 1 - exp(-T).  The guard read the generator before the integrators, so
    ``evaluate`` returned 0, and every grid point of a sweep after the first,
    and every diagram of ``integrate_diagrams`` after the first, held y at
    t_final.  ``integrate_diagrams`` gets the one diagram twice here."""
    from sft_wick.evaluate import integrate_diagrams
    from sft_wick.workflow.expansion import _component_indices

    exp = demo1_system.expand(("phi_a(x)", "psi_b(y)"), orders=[0])
    props = _wf11_props(demo1_system)
    names = (p for p in ["y"])
    if entry == "evaluate":
        got = {4.0: exp.evaluate(
            props, positions={"x": 0.0, "y": 0.0}, t_final=4.0,
            component_pair=(0, 0), orders=[0], integrate_over=names,
            method="nquad",
        ).total}
        expected = {4.0: 1.0 - np.exp(-4.0)}
    elif entry == "sweep":
        tot = exp.sweep(
            props, positions_grid={"x": [0.0], "y": [0.0]},
            t_final_grid=[3.0, 4.0], component_pairs=[(0, 0)], orders=[0],
            integrate_over=names, method="nquad",
        ).totals()
        got = dict(zip(tot["t_final"], tot["value"]))
        expected = {T: 1.0 - np.exp(-T) for T in (3.0, 4.0)}
    else:
        term = exp.diagrams(0)[0]
        got = {4.0: integrate_diagrams(
            [term, term], coupling_values=demo1_system.build_coupling_values(),
            lambda_f=4.0, cache=props.cache, t_min=0.0, method="nquad",
            fixed_indices=_component_indices((0, 0), exp.observable_repr),
            positions={"x": 0.0, "y": 0.0}, integrate_over=names,
        )[0]}
        expected = {4.0: 2.0 * (1.0 - np.exp(-4.0))}
    assert sorted(got) == sorted(expected)
    for T, value in got.items():
        assert complex(value).real == pytest.approx(expected[T], rel=1e-9, abs=0.0)


def test_WF11_a_dry_run_warns_as_the_run_would(tmp_path):
    """``sft-wick run --dry-run`` benchmarks one setting with the warning
    off, so it warns for the grid itself.  With y held at t_final every value
    is 0, and the dry run used to say nothing."""
    from pathlib import Path

    import yaml

    from sft_wick.workflow.config import load_workflow_config
    from sft_wick.workflow.estimate import estimate_cost

    doc = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "examples" / "quickstart.yaml")
        .read_text()
    )
    doc["expand"] = {"observable": ["phi_a(x)", "psi_b(y)"], "orders": [0]}
    doc["sweep"]["positions_grid"] = {"x": [0.0], "y": [0.0]}
    path = tmp_path / "held.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimate_cost(load_workflow_config(str(path)))
    warned = [str(w.message) for w in caught if "response leg" in str(w.message)]
    assert len(warned) == 1 and "every value" in warned[0], warned


def test_WF11_default_sweep_is_unchanged(demo1_system):
    """Omitting `external_times_grid` must reproduce the old rows exactly.

    Same guarantee as `external_times=None` at L0: the feature adds an axis,
    it does not move anything that already worked.
    """
    exp = demo1_system.expand(("phi_a(x)", "phi_b(y)"), orders=[0])
    props = _wf11_props(demo1_system)
    kw = dict(
        positions_grid={"x": [0.0], "y": [0.0, 0.5]},
        t_final_grid=[2.0],
        component_pairs=[(0, 0)],
        orders=[0],
        method="nquad",
    )
    base = exp.sweep(props, **kw).totals()
    same = exp.sweep(
        props, external_times_grid={"x": [2.0], "y": [2.0]}, **kw,
    ).totals()
    assert np.array_equal(
        np.sort(base["value"].to_numpy()), np.sort(same["value"].to_numpy())
    )
    assert "t_x" not in base.columns and "t_x" in same.columns


def test_WF11_two_time_correlator_matches_the_closed_form(demo1_system):
    """C(t, t') off the equal-time diagonal, against the OU closed form."""
    exp = demo1_system.expand(("phi_a(x)", "phi_b(y)"), orders=[0])
    props = _wf11_props(demo1_system, t_max=6.0, n_grid_t=60)

    tot = exp.sweep(
        props,
        positions_grid={"x": [0.0], "y": [0.0]},
        t_final_grid=[5.0],
        external_times_grid={"x": [4.0], "y": [1.5, 3.0]},
        component_pairs=[(0, 0)],
        orders=[0],
        method="nquad",
    ).totals()
    for tp in (1.5, 3.0):
        got = float(tot[abs(tot["t_y"] - tp) < 1e-12]["value"].iloc[0])
        want = _C_t_closed_form(4.0, tp)
        assert got == pytest.approx(want, rel=2e-3, abs=0.0), (
            f"C(4.0, {tp}) = {got:.8f} vs closed form {want:.8f}"
        )


@pytest.mark.parametrize("method", ["nquad", "qmc_vectorized", "gauss_legendre"])
def test_WF11_two_time_at_interacting_order_agrees_across_backends(
    demo1_system, method,
):
    """The other WF11 tests are all `orders=[0]`, where every diagram has zero
    time-integration variables and each backend short-circuits before its
    sampler runs.  So none of them exercises an integrator through the sweep
    path at all -- exactly the gap that would hide a backend-specific error at
    an interacting order.

    This runs order 2 with unequal external times and requires the three
    backends to agree.  Cross-backend rather than closed-form: the O(g^2)
    two-time response has no convenient closed form, but a defect in one
    backend's causal mapping shows up as a disagreement, and a factor-2 error
    of the kind a nested internal ordering could produce cannot hide.
    """
    exp = demo1_system.expand(("phi_a(x)", "psi_b(y)"), orders=[0, 2])
    props = _wf11_props(demo1_system, t_max=6.0, n_grid_t=40)
    kw = ({"n_samples": 2 ** 14, "seed": 7} if method.startswith("qmc")
          else {"n_gauss": 24} if method == "gauss_legendre" else {})

    def run(m, **extra):
        return exp.sweep(
            props,
            positions_grid={"x": [0.0], "y": [0.0]},
            t_final_grid=[4.0],
            external_times_grid={"x": [4.0], "y": [1.5]},
            component_pairs=[(0, 0)],
            orders=[0, 2],
            method=m,
            **extra,
        ).totals()

    tot = run(method, **kw)
    ref = run("nquad")

    got2 = float(tot[tot["order"] == 2]["value"].iloc[0])
    ref2 = float(ref[ref["order"] == 2]["value"].iloc[0])
    # The order-2 term must actually be there -- a zero would make the
    # comparison vacuous, which is the failure mode of the order-0 tests.
    assert abs(ref2) > 1e-6, f"order-2 reference is ~0 ({ref2:.3e})"
    assert got2 == pytest.approx(ref2, rel=5e-3, abs=0.0), (
        f"{method} order 2 = {got2:.8f} vs nquad {ref2:.8f} "
        f"(ratio {got2 / ref2:.4f})"
    )
    # And order 0 is still the exact retarded propagator.
    got0 = float(tot[tot["order"] == 0]["value"].iloc[0])
    assert got0 == pytest.approx(np.exp(-1.0 * (4.0 - 1.5)), rel=1e-6, abs=0.0)


def test_WF11_guards_reject_the_three_silent_failures(demo1_system):
    """Each of these previously produced a plausible answer, not an error.

    Found by adversarial review of this feature.
    """
    exp = demo1_system.expand(("phi_a(x)", "phi_b(y)"), orders=[0])
    props = _wf11_props(demo1_system, t_max=6.0, n_grid_t=30)
    base = dict(
        positions_grid={"x": [0.0], "y": [0.0]},
        t_final_grid=[4.0],
        component_pairs=[(0, 0)],
        orders=[0],
        method="nquad",
    )

    # 1. A time past the propagator horizon used to clamp to the table edge.
    with pytest.raises(ValueError, match="exceed the propagator table horizon"):
        exp.sweep(props, external_times_grid={"x": [99.0], "y": [1.0]}, **base)

    # 2. An empty list gave zero rows and then an opaque pandas KeyError.
    with pytest.raises(ValueError, match="empty list"):
        exp.sweep(props, external_times_grid={"x": [], "y": [1.0]}, **base)

    # 3. A `t_<point>` column that shadows an existing one used to overwrite
    #    it silently.  `t_final` is the reserved name most likely to collide.
    exp_f = demo1_system.expand(("phi_a(final)", "phi_b(y)"), orders=[0])
    with pytest.raises(ValueError, match="collide with existing sweep"):
        exp_f.sweep(
            props,
            positions_grid={"final": [0.0], "y": [0.0]},
            t_final_grid=[4.0],
            external_times_grid={"final": [4.0], "y": [1.0]},
            component_pairs=[(0, 0)], orders=[0], method="nquad",
        )


# =====================================================================
# WF12 — the spatially-structureless-cache guard, rebuilt after review
# =====================================================================

def _wf12_setup():
    from sft_wick.workflow.propagators import propagators_from_cache
    dens = sw.SpectralDensity.from_samples(np.array([0.8, 1.0, 1.4]))
    props = propagators_from_cache(
        sw.spectral_cache(dens, noise_D=1.0, n_components=2))
    system = sw.System(
        field=sw.FieldSpec("phi", n_components=2),
        linear=sw.DiagonalA(gamma=[1.0, 1.0]),
        noise=sw.GaussianNoise(kappa2=sw.SeparableTranslation(
            temporal=sw.ExponentialTemporal(lam=0.05, sigma_t=0.3),
            spatial=sw.ExponentialSpatial(sigma_x=1.0))),
    )
    return system, props


def _spatial_warnings(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fn()
    return [w for w in caught if "no spatial structure" in str(w.message)]


_WF12_KW = dict(t_final_grid=[1.0], component_pairs=[(0, 0)], orders=[0],
                method="nquad")


def test_WF12_a_structureless_cache_warns_once_per_multi_separation_sweep():
    """A cache with no spatial table returns the same C at every separation,
    so the sweep produces a column of identical numbers next to a varying
    position column.

    The question is about the SWEEP -- "does this grid cover more than one
    position configuration" -- and is answerable only where the grid is.
    Asked per grid point instead ("are this point's two externals at different
    places?") it gets both halves wrong, which is what the first version did:
    silent on a sweep over one position key, and firing on every ordinary
    single-separation ``evaluate(x != y)``.
    """
    system, props = _wf12_setup()
    exp2 = system.expand(("phi_a(x)", "phi_b(y)"), orders=[0])

    hits = _spatial_warnings(lambda: exp2.sweep(
        props, positions_grid={"x": [0.0], "y": [0.0, 0.5, 1.0]},
        n_jobs=1, **_WF12_KW))
    assert len(hits) == 1, f"expected exactly one warning, got {len(hits)}"

    # and it must survive n_jobs > 1: the per-grid-point path runs inside a
    # loky subprocess, whose warnings never reach the parent
    hits = _spatial_warnings(lambda: exp2.sweep(
        props, positions_grid={"x": [0.0], "y": [0.0, 0.5, 1.0]},
        n_jobs=2, **_WF12_KW))
    assert len(hits) == 1, "the warning was lost to the worker processes"

    # a sweep over a SINGLE position key still varies the separation
    exp1 = system.expand(("phi_a(x)", "phi_b(x)"), orders=[0])
    hits = _spatial_warnings(lambda: exp1.sweep(
        props, positions_grid={"x": [0.0, 0.5, 1.0]}, n_jobs=1, **_WF12_KW))
    assert len(hits) == 1, "a one-key sweep over three positions was missed"


def test_WF12_the_guard_does_not_fire_on_the_ordinary_cases():
    """A warning that fires on normal use is worse than none: users learn to
    filter it, and it is then absent when it matters."""
    system, props = _wf12_setup()
    exp2 = system.expand(("phi_a(x)", "phi_b(y)"), orders=[0])

    # a plain single-separation evaluate, x != y -- no sweep, no column
    assert not _spatial_warnings(lambda: exp2.evaluate(
        props, positions={"x": 0.0, "y": 1.0}, t_final=1.0,
        component_pair=(0, 0), orders=[0], method="nquad"))

    # a sweep pinned to one position configuration
    assert not _spatial_warnings(lambda: exp2.sweep(
        props, positions_grid={"x": [0.0], "y": [1.0]}, n_jobs=1, **_WF12_KW))

    # a cache that DOES carry spatial structure
    spatial_props = system.propagators(t_max=2.0, n_grid_t=9)
    assert not _spatial_warnings(lambda: exp2.sweep(
        spatial_props, positions_grid={"x": [0.0], "y": [0.0, 0.5]},
        t_final_grid=[1.0], component_pairs=[(0, 0)], orders=[0]))


# ---------------------------------------------------------------------------
# WF13 -- collect_topology=False has no diagrams to evaluate past order 0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("orders", [1, [2], [0, 2]])
def test_WF13_collect_topology_false_is_refused_at_an_interacting_order(
        demo1_system, orders):
    """It builds no DiagramTerm, and the order used to evaluate to 0.0."""
    with pytest.raises(ValueError, match="collect_topology=False") as caught:
        demo1_system.expand(("phi_a(x)", "phi_b(y)"), orders=orders,
                            collect_topology=False)
    assert "compute_moment" in str(caught.value)


def test_WF13_collect_topology_false_at_order_0_is_the_default_expansion(
        demo1_system):
    observable = ("phi_a(x)", "phi_b(y)")
    off = demo1_system.expand(observable, orders=[0], collect_topology=False)
    on = demo1_system.expand(observable, orders=[0])
    assert off.diagrams(0) == on.diagrams(0)
    assert off.diagrams(0)


# ---------------------------------------------------------------------------
# Point names of ``positions``
# ---------------------------------------------------------------------------


def _named_points_system():
    return sw.System(
        field=sw.FieldSpec("phi", n_components=2),
        linear=sw.DiagonalA(gamma=[1.0, 1.3]),
        noise=sw.GaussianNoise(kappa2=sw.SeparableTranslation(
            temporal=sw.ExponentialTemporal(lam=0.3, sigma_t=0.4),
            spatial=sw.GaussianSpatial(sigma_x=0.8))),
        t_min=0.25,
    )


@pytest.mark.parametrize("positions", [{"x": 0.1}, {"x": 0.1, "z": 0.9},
                                       {"x": 0.0, "z": 0.9}])
def test_a_point_left_out_beside_a_located_one_is_refused(positions):
    """The omission used to return the value at the separation from 0, 30 %
    off at order 0, and a misspelt key was ignored the same way."""
    system = _named_points_system()
    exp = system.expand(("phi_a(x)", "phi_b(y)"), orders=[0], progress=False)
    props = system.propagators(t_max=3.0, n_grid_t=8, progress=False)
    kw = dict(t_final=2.3, component_pair=(0, 0))
    with pytest.raises(ValueError, match=r"no position for \['y'\]"):
        exp.evaluate(props, positions=positions, **kw)
    with pytest.raises(ValueError, match=r"no position for \['y'\]"):
        exp.sweep(props, positions_grid={k: [v] for k, v in positions.items()},
                  t_final_grid=[2.3], component_tuples=[(0, 0)])


def _unit_coupling(n_list, t_list):
    return np.exp(-0.5 * np.sum(np.asarray(n_list, dtype=float) ** 2)) * np.ones((2, 2, 2))


def test_a_callable_coupling_refuses_a_point_left_out_with_no_spatial_table():
    """A cache with no spatial table reads no position, but the coupling does:
    a left-out point read 0, 60 % above the value at ``y = 0.9``."""
    from sft_wick.evaluate import PropagatorCache

    system = sw.System(
        field=sw.FieldSpec("phi", 2),
        linear=sw.DiagonalA(gamma=[1.0, 1.0]),
        vertices=[sw.LocalVertex("F", coupling=np.ones((2, 2, 2)))],
        nonlocal_vertices=[sw.NonLocalVertex("K", order=3, coupling=_unit_coupling)],
        noise=sw.GaussianNoise(kappa2=sw.SeparableTranslation(
            temporal=sw.ExponentialTemporal(lam=1.0, sigma_t=0.5),
            spatial=sw.CustomKernel(fn=lambda r: 1.0))),
    )
    cache = PropagatorCache(system.build_propagator_model(), n_gauss=8)
    cache.precompute_C_table(2.0, n_grid=8)
    expansion = system.expand(("phi_a(x)", "phi_b(y)"), orders=[2], progress=False)
    with pytest.raises(ValueError, match=r"no position for \['y'\]"):
        expansion.evaluate(sw.propagators_from_cache(cache), positions={"x": 0.7},
                           t_final=2.0, component_pair=(0, 0), orders=[2],
                           method="gauss_legendre", n_gauss=4)


def test_positions_that_gave_the_right_number_stay():
    """A name the observable does not use, every position at 0, nothing at
    all, and a point an R chain ties to a located point."""
    system = _named_points_system()
    exp = system.expand(("phi_a(x)", "phi_b(y)"), orders=[0], progress=False)
    props = system.propagators(t_max=3.0, n_grid_t=8, progress=False)
    kw = dict(t_final=2.3, component_pair=(0, 0))
    both = exp.evaluate(props, positions={"x": 0.1, "y": 0.9}, **kw).total
    assert exp.evaluate(props, positions={"x": 0.1, "y": 0.9, "z": 7.0}, **kw).total == both
    origin = exp.evaluate(props, positions={"x": 0.0, "y": 0.0}, **kw).total
    assert exp.evaluate(props, positions={"x": 0.0}, **kw).total == origin
    assert exp.evaluate(props, positions={}, **kw).total == origin

    response = system.expand(("phi_a(x)", "psi_b(y)"), orders=[0], progress=False)
    times = {"x": 2.3, "y": 1.1}
    tied = response.evaluate(props, positions={"x": 0.1}, external_times=times, **kw)
    both = response.evaluate(props, positions={"x": 0.1, "y": 0.1},
                             external_times=times, **kw)
    assert tied.total == both.total != 0.0


@pytest.mark.parametrize("field,value", [("diag_R", "false"), ("iso_C", "no"),
                                         ("collect_topology", "off")])
def test_a_flag_word_is_refused_at_L1(field, value):
    """``'false'`` is truthy, and meant on."""
    with pytest.raises(TypeError, match=f"{field} must be a bool"):
        _named_points_system().expand(("phi_a(x)",), orders=[0], **{field: value})


@pytest.mark.parametrize("build", [
    lambda: sw.ExplicitR(lambda t, s: np.eye(2), iso_R="false"),
    lambda: _named_points_system().propagators(1.0, 4, diag_C="false"),
    lambda: _named_points_system().propagators(
        1.0, 4, c_closed_form_only="false"),
    lambda: sw.workflow.propagators.Propagators.build(
        _named_points_system(), t_max=1.0, n_grid_t=4, diag_C="false"),
], ids=["ExplicitR", "propagators", "c_closed_form_only", "build"])
def test_a_flag_word_is_refused_past_expand(build):
    """Each is its own guard, and a word that reached ``ExplicitR`` meant a
    scalar R."""
    with pytest.raises(TypeError, match="must be a bool"):
        build()


def test_a_flag_written_as_0_or_1_stays():
    system = _named_points_system()
    assert system.expand(("phi_a(x)",), orders=[0], diag_R=1, iso_C=0, progress=False)
    with pytest.raises(TypeError, match="coupling_vectorized must be a bool"):
        sw.NonLocalVertex("K", 3, lambda n, t: 0.0, coupling_vectorized="false")
    assert sw.NonLocalVertex("K", 3, np.ones((2, 2, 2)),
                             coupling_vectorized=0).coupling_vectorized is False

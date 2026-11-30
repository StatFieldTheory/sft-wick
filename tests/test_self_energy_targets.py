"""Rooted self-energy insertions, typed graph weights and routing parity."""
from __future__ import annotations

import numpy as np
import pytest

import sft_wick as sw
from sft_wick.ir import from_ir, to_ir
from sft_wick.workflow.config import _parse_expand


@pytest.mark.parametrize(
    "target,channel,expected",
    [
        ("skeleton", "R", [0, 3j, -18j, 432j, -17820j]),
        ("skeleton", "C", [0, 0, 6, -216, 10692]),
        ("self_energy", "R", [0, 3j, -36j, 1017j, -43524j]),
        ("self_energy", "C", [0, 0, 6, -324, 19062]),
    ],
)
def test_quartic_kernel_signed_phase_and_multiplicity(target, channel, expected):
    # The open R observable contributes a phase -i. In the rate convention
    # the amputated kernel has another minus, giving the signed sunset -18.
    phi, psi = sw.Field("phi", "physical"), sw.Field("psi", "response")
    obs = [phi("out"), (psi if channel == "R" else phi)("in")]
    action = sw.Action([sw.Vertex([psi, phi, phi, phi], "g")])
    result = sw.compute_moment(obs, action, 4, target=target, routing="multiplicity",
                               certify=True)
    assert [sum(t.evaluate_coupling({"g": 1j}) for t in result.diagram_terms(n))
            for n in range(5)] == expected
    assert all(from_ir(to_ir(t, target=target)) == t for t in result.diagram_terms(2))


@pytest.mark.parametrize("target", ["self_energy", "skeleton"])
def test_nonlocal_mixed_matrix_incidence_and_unequal_point_names(target):
    phi = sw.Field("h", "physical", 2)
    psi = sw.Field("r", "response", 2)
    noise = sw.Vertex([psi, psi], "Q", local=False)
    drift = sw.Vertex([psi, phi, phi, phi], "G")
    obs = [phi("i", "left"), phi("j", "right")]
    action = sw.Action([noise, drift])
    result = sw.compute_moment(obs, action, 2, target=target, certify=True)
    bare, = result.diagram_terms(1)
    # Two different leg positions on one non-local noise vertex are the
    # two attachments. Grouping by positions would split their common owner.
    external = [p for p in bare.propagators if p.kind == "R"]
    assert len({p.spatial_right for p in external}) == 2
    assert {p.spatial_left for p in external} == {"left", "right"}
    # This pair cannot be dressed by adding the cubic drift through a
    # single internal line. The external free covariance is also excluded.
    assert not result.diagram_terms(0)
    assert result.diagram_terms(2) == sw.compute_moment(
        obs, sw.Action([drift]), 2, target=target
    ).diagram_terms(2)


@pytest.mark.parametrize("target", ["self_energy", "skeleton"])
def test_local_mean_insertion_and_workflow_stream(target):
    system = sw.System(
        field=sw.FieldSpec("phi", n_components=1),
        linear=sw.DiagonalA(gamma=[1]),
        noise=sw.GaussianNoise(kappa2=sw.SeparableTranslation(
            temporal=sw.ExponentialTemporal(lam=0.1, sigma_t=0.2),
            spatial=sw.ExponentialSpatial(sigma_x=1))),
        vertices=[sw.LocalVertex("F", np.ones((1, 1, 1)))],
    )
    operators = ["phi(x)", "psi(y)"]
    assert _parse_expand({"observable": operators, "orders": [2],
                          "target": target}).target == target
    expansion = system.expand(operators, [2], target=target, routing="multiplicity",
                              progress=False)
    terms = expansion.diagrams(2)
    assert list(system.iter_diagrams(operators, order=2, target=target)) == list(terms)
    # A one-line branch attached to the same vertex as both external legs
    # corrects the mean. Dressing a propagator cannot generate this branch.
    local = [term for term in terms if
             next(p.spatial_right for p in term.propagators if p.spatial_left == "x") ==
             next(p.spatial_left for p in term.propagators if p.spatial_right == "y")]
    assert len(local) == 1
    with pytest.raises(ValueError, match="two external operators"):
        system.expand(["phi(x)"], [1], target=target)
    with pytest.raises(ValueError, match="physical external"):
        system.expand(["psi(x)", "psi(y)"], [1], target=target)

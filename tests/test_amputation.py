"""Open component and time slots in two-point kernels."""

from dataclasses import replace

import numpy as np
import pytest

from sft_wick import Action, Field, Vertex, compute_moment
from sft_wick.ext.amputation import amputate


def _single_term(ops, vertex, **kwargs):
    result = compute_moment(ops, Action([vertex]), order=1, target="connected", **kwargs)
    term, = result.diagram_terms(1)
    description = tuple((op.field.name, op.component_index, op.spatial_arg) for op in ops)
    return amputate(term, description)


@pytest.mark.parametrize("iso", [False, True])
def test_rate_has_open_inner_component_indices_and_dyson_sign(iso):
    phi, psi = Field("u", "physical", 2), Field("v", "response", 2)
    kernel = _single_term(
        [psi("q", "before"), phi("p", "after")], Vertex([psi, phi], "G"),
        iso_R=iso, diag_R=iso,
    )
    assert kernel.channel == "R" and kernel.local
    assert kernel.propagators == kernel.integration_times == kernel.summation_indices == ()
    a, b = kernel.ends
    core = np.array([[2.0, -0.1], [0.7, 1.2]])
    bare = replace(kernel.source, propagators=kernel.propagators,
                   summation_indices=kernel.summation_indices)
    for i, j in np.ndindex(2, 2):
        val = bare.evaluate_coupling({"G": 1j * core}, {a.index: i, b.index: j})
        assert kernel.dyson_factor * val == core[i, j]


@pytest.mark.parametrize("equal_time", [False, True])
def test_two_legs_of_one_noise_vertex_can_have_two_times(equal_time):
    phi, psi = Field("u", "physical"), Field("v", "response")
    out = _single_term(
        [phi("early"), phi("late")],
        Vertex([psi, psi], "noise", local=False, equal_time=equal_time),
    )
    assert out.channel == "C"
    assert out.local == equal_time
    assert len({end.point for end in out.ends}) == 2
    assert out.propagators == out.integration_times == ()
    assert out.dyson_factor == 1


def test_an_absorbed_external_response_requires_bare_kernel():
    phi, psi = Field("u", "physical"), Field("v", "response")
    with pytest.raises(ValueError, match="bare vertex kernel"):
        _single_term([phi("a"), phi("b")],
                     Vertex([psi, psi], "noise", local=False, already_R_contracted=True))


def test_a_shared_external_component_cannot_recover_two_free_isotropic_ends():
    phi, psi = Field("u", "physical", 2), Field("v", "response", 2)
    with pytest.raises(ValueError, match="distinct component labels"):
        _single_term([phi("k", "x"), psi("k", "y")], Vertex([psi, phi], "G"),
                     iso_R=True)

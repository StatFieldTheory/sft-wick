from dataclasses import replace

import numpy as np
import pytest

import sft_wick as sw
from tests.test_moment_polynomial import system


@pytest.mark.parametrize("callable_g", [False, True])
def test_tensor_entries_and_vertex_amplitude_use_original_diagrams(monkeypatch, callable_g):
    f = np.arange(8, dtype=float).reshape(2, 2, 2) / 10
    g = 0.6 * f[::-1]
    base = system(f, gamma=[0.9, 1.3])
    obs = ("phi_a(x)", "phi_b(y)")
    options = dict(positions={"x": 0.1, "y": 0.6}, component_pair=(0, 1),
                   t_final=1.2, external_times={"x": 1.0}, n_gauss=3)

    def model(tensor, amplitude):
        if callable_g:
            vertex = sw.LocalVertex(
                "G", lambda coords, times: amplitude * g * (1 + times[0]), rank=3,
            )
        else:
            vertex = sw.LocalVertex("G", amplitude * g)
        return replace(base, vertices=(replace(base.vertices[0], coupling=tensor), vertex))

    reference = model(f, 1)
    props = reference.propagators(t_max=1.2, c_closed_form_only=True, diag_C=False)
    ordinary = reference.expand(obs, 2, diag_C=False)
    parameters = {f"f{k}": ("F", *idx) for k, idx in enumerate(np.ndindex(f.shape))}
    parameters["g"] = "G"
    expanded = []
    expand = sw.System.expand

    def observe(self, *args, **kwargs):
        expanded.append(tuple(v.name for v in self.vertices))
        return expand(self, *args, **kwargs)

    monkeypatch.setattr(sw.System, "expand", observe)
    polynomial = sw.MomentPolynomial.from_system(reference, obs, 2, props,
                                                 parameters=parameters, **options)
    assert expanded == [("F", "G")]
    for tensor, amplitude in ((f, 1), (0.15 - f, -0.7), (f[::-1], 0)):
        direct = replace(ordinary, system=model(tensor, amplitude)).evaluate(
            props, method="gauss_legendre", **options
        )
        assert polynomial([*tensor.ravel(), amplitude]) == pytest.approx(direct.total, abs=2e-13)


def test_callable_tensor_and_covariance_units_preserve_mixed_derivatives():
    f = np.arange(8, dtype=float).reshape(2, 2, 2) / 10
    base = system(f)
    g = sw.LocalVertex("G", lambda x, t: f[::-1] * (1 + t[0]), rank=3)
    model = replace(base, vertices=(*base.vertices, g))
    obs = ("phi_a(x)", "phi_b(y)")
    options = dict(positions={"x": 0.1, "y": 0.6}, component_pair=(0, 1),
                   t_final=1.2, n_gauss=3, parameters={"f": ("F", 1, 0, 1), "g": "G"})
    a = np.array([[1.0, 0.4], [0.4, 0.6]])
    b = np.array([[0.7, -0.2], [-0.2, 0.8]])

    def kernel(matrix):
        return lambda x, t, y, s: matrix * (min(t, s) - base.t_min)

    def construct(scale):
        return sw.MomentPolynomial.from_system(
            model, obs, 2, covariance_channels={
                "a": (0.6 / scale, kernel(a * scale)), "b": (0.4, kernel(b)),
            }, **options
        )

    poly = construct(1)
    scale = 2.0**60
    changed = construct(scale)
    transform = np.array([1., 1., 1 / scale, 1.])
    assert abs(poly.hessian()[0, 2]) > 1e-7
    assert abs(poly.hessian()[2, 3]) > 1e-7
    assert changed() == pytest.approx(poly(), abs=1e-13)
    np.testing.assert_allclose(changed.grad() * transform, poly.grad(), atol=1e-13)
    np.testing.assert_allclose(changed.hessian() * np.outer(transform, transform),
                               poly.hessian(), atol=1e-13)

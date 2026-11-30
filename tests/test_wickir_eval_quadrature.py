"""Analytic domain, component, callback and phase checks for the NumPy evaluator."""
import numpy as np
import pytest

from tests.test_wickir_eval_standalone import _zero_order_response_record
from validation.wickir_eval import WickIRError, evaluate_diagram


def _edge(kind, left, right, i=None, j=None):
    return dict(type="propagator", kind=kind, spatial_left=left, spatial_right=right,
                index_left=i, index_right=j)


def _record(edges, variables=(), *, fixed=None, final=1.0, components=1, external_r=0):
    record = _zero_order_response_record()
    record["spatial_structure"] = None
    record["conventions"]["observable_time"].update(t_min=0.0, integrate_over=[])
    record["evaluation"].update(t_final=final, n_components=components, external_times=fixed)
    record["diagram"].update(propagators=edges, integration_vars=list(variables),
                             n_response=sum(p["kind"] == "R" for p in edges),
                             n_external_response=external_r)
    return record


def _evaluate(record, **kwargs):
    defaults = dict(c_fn=lambda x, t, y, s: np.ones_like(t),
                    r_fn=lambda t, s: np.ones_like(t), couplings={})
    return evaluate_diagram(record, **(defaults | kwargs))


@pytest.mark.parametrize("unit", [1.0, 1e-15])
def test_cut_cells_preserve_causal_volume_under_rescaling(unit):
    record = _record([_edge("R", "x", "u"), _edge("R", "y", "v"), _edge("C", "u", "v")],
                     ("u", "v"), final=unit, fixed={"x": unit / 10, "y": unit})
    record["diagram"]["rational_prefactor"]["numerator"] = -1
    value = _evaluate(record, r_fn=lambda t, s: np.ones_like(t) / unit,
                      n_gauss=3, n_gauss_refined=7)
    assert value.value == pytest.approx(0.1, rel=2e-15, abs=0)
    assert value.refined_value == pytest.approx(0.1, rel=2e-15, abs=0)


@pytest.mark.parametrize("ulps", [1, 513])
def test_translated_narrow_simplex_retains_its_volume(ulps):
    width = ulps * np.spacing(1.0)
    record = _record([_edge("R", "u", "v"), _edge("C", "v", "u")],
                     ("v", "u"), final=1.0 + width)
    record["diagram"]["coupling_sum"] = {"type": "imaginary_unit"}
    record["conventions"]["observable_time"]["t_min"] = 1.0
    assert _evaluate(record, n_gauss=3).value == pytest.approx(width**2 / 2, rel=2e-15, abs=0)


@pytest.mark.parametrize("integrated", [False, True])
def test_covariance_can_reuse_its_return_buffer(integrated):
    edges = [_edge("C", "a", "b"), _edge("C", "a", "c")]
    fixed = {"b": 2.0, "c": 3.0}
    if not integrated:
        fixed["a"] = 1.0
    record = _record(edges, ("a",) if integrated else (), fixed=fixed, final=3.0)
    scratch = {}

    def c_fn(x, t, y, s):
        buf = scratch.setdefault(t.shape, np.empty_like(t))
        return np.multiply(t, s, out=buf)

    # C(a,b) C(a,c) = 6 a², fixed at 1 or integrated from 0 to 3.
    assert _evaluate(record, c_fn=c_fn).value == pytest.approx(
        54 if integrated else 6, rel=2e-15, abs=0
    )


def test_unknown_response_kind_is_inferred_before_contracting_indices():
    record = _record([_edge("R", "x", "y")], fixed={"y": 0.0}, components=2, external_r=1)
    record["conventions"]["iso_R"] = None
    assert _evaluate(record).value == 1.0
    matrix = lambda t, s: np.broadcast_to(np.eye(2), t.shape + (2, 2))
    with pytest.raises(WickIRError, match="r_index_mismatch"):
        _evaluate(record, r_fn=matrix)
    record["diagram"]["propagators"] = [_edge("R", "x", "y", "1", "2")]
    with pytest.raises(WickIRError, match="r_index_mismatch"):
        _evaluate(record)
    assert _evaluate(record, r_fn=matrix).value == 0.0


def test_equal_time_zero_still_requires_each_external_component_label():
    record = _record([_edge("R", "x", "y", "a", "b")], fixed={"x": 1., "y": 1.},
                     components=2, external_r=1)
    record["conventions"]["iso_R"] = False
    with pytest.raises(WickIRError, match="fixed_indices") as exc:
        _evaluate(record, r_fn=lambda *args: pytest.fail("unexpected propagation"))
    assert exc.value.details["labels"] == ["a", "b"]
    assert _evaluate(record, fixed_indices={"a": 0, "b": 1}).value == 0.0


@pytest.mark.parametrize("variables", [(), ("u",)])
def test_zero_external_delta_still_checks_isotropic_covariance(variables):
    record = _record([_edge("C", "u", "x")], variables, components=2)
    record["conventions"]["iso_C"] = True
    record["diagram"]["coupling_sum"] = dict(type="kronecker_delta", index1="1", index2="2")
    with pytest.raises(WickIRError, match="incompatible_iso_c"):
        _evaluate(record, c_fn=lambda x, t, y, s: np.tile([1., 2.], (len(t), 1)))


def test_dynamic_phase_is_checked_before_nodes_cancel():
    record = _record([_edge("C", "u", "u")], ("u",))
    record["diagram"]["coupling_sum"] = dict(type="symbol", name="K", indices=[],
                                             spatial_args=["u"], local=True)
    with pytest.raises(WickIRError, match="imaginary"):
        _evaluate(record, couplings={"K": lambda x, t: 1 + 1j * (t[0] - 0.5)})
    value = _evaluate(record, couplings={"K": lambda x, t: (1 + x[0]**2) * np.exp(-t[0])})
    assert value.value == pytest.approx(1 - np.exp(-1), rel=1e-14, abs=0)


def test_dynamic_provider_names_an_unknown_time_coordinate():
    record = _record([_edge("C", "u", "u")], ("u",))
    record["diagram"]["coupling_sum"] = dict(type="symbol", name="K", indices=[],
                                             spatial_args=["ghost"], local=True)
    with pytest.raises(WickIRError, match="unknown time coordinates") as exc:
        _evaluate(record, couplings={"K": lambda *args: pytest.fail("unexpected call")})
    assert exc.value.details == {"coupling": "K", "points": ["ghost"]}


def test_dynamic_dimension_is_checked_before_index_enumeration(monkeypatch):
    from validation.wickir_eval import algebra

    record = _record([_edge("C", "u", "u", "a", "a")], ("u",), components=2)
    record["diagram"]["summation_indices"] = [["a", 3]]
    record["diagram"]["coupling_sum"] = dict(type="symbol", name="K", indices=["a"],
                                             spatial_args=["u"], local=True)
    monkeypatch.setattr(algebra.itertools, "product", lambda *a: pytest.fail("enumerated"))
    with pytest.raises(WickIRError, match="dimension 3, expected 2"):
        _evaluate(record, couplings={"K": lambda *a: pytest.fail("provider called")})


@pytest.mark.parametrize("kind", ["self", "fixed-reversed", "fixed-equal", "collapsed"])
def test_dynamic_phase_remains_checked_on_causal_zeros(kind):
    if kind == "self":
        record = _record([_edge("R", "u", "u")], ("u",))
        point, phase = "u", 1j
    elif kind == "collapsed":
        record = _record([_edge("R", "x", "u")], ("u",), fixed={"x": -0.3})
        point, phase = "u", 1j
    else:
        record = _record([_edge("R", "x", "y")], external_r=1,
                         fixed={"x": 0.4, "y": 0.6 if kind == "fixed-reversed" else 0.4})
        point, phase = "y", 1
    record["diagram"]["coupling_sum"] = dict(type="symbol", name="F", indices=[],
                                             spatial_args=[point], local=True)
    def evaluate_with(factor):
        return _evaluate(record, couplings={"F": lambda x, t: factor * (1 + t[0])},
                         r_fn=lambda *args: pytest.fail("a vanishing R should not run"))

    result = evaluate_with(phase)
    assert result.value == result.raw_value == result.n_cells == 0
    with pytest.raises(WickIRError, match="imaginary"):
        evaluate_with(1j * phase)


def test_static_phase_is_checked_before_factorization_and_component_cancellation():
    edges = [_edge("C", "u", "u", "a", "a"), _edge("C", "v", "v", "a", "a")]
    record = _record(edges, ("u", "v"), components=2)
    record["diagram"]["summation_indices"] = [["a", 2]]
    record["diagram"]["coupling_sum"] = dict(type="symbol", name="K", indices=["a"],
                                             spatial_args=[], local=True)
    with pytest.raises(WickIRError, match="imaginary"):
        _evaluate(record, couplings={"K": np.array([1 + 1j, 1 - 1j])},
                  c_fn=lambda x, t, y, s: np.ones((len(t), 2)))
    value = _evaluate(record, couplings={"K": np.array([1 + 1e-10j, 2])},
                      c_fn=lambda x, t, y, s: np.ones((len(t), 2)))
    assert value.value == pytest.approx(3, rel=1e-14, abs=0)
    assert value.raw_value.imag == pytest.approx(1e-10, rel=1e-14, abs=0)


def test_dynamic_phase_sums_coupling_only_indices_before_checking():
    record = _record([_edge("C", "u", "u")], ("u",), components=2)
    record["diagram"]["summation_indices"] = [["a", 2]]
    record["diagram"]["coupling_sum"] = dict(type="symbol", name="K", indices=["a"],
                                             spatial_args=["u"], local=True)

    def coupling(x, t):
        return np.tile([1 + 1j, 2 - 1j], (len(t[0]), 1))

    value = _evaluate(record, couplings={"K": coupling},
                      c_fn=lambda x, t, y, s: np.ones((len(t), 2)))
    assert value.value == pytest.approx(3, rel=1e-14, abs=0)


def test_position_inputs_and_swept_point_iterator():
    record = _zero_order_response_record()
    assert _evaluate(record, integrate_over=iter(["y"])).value == pytest.approx(0.8, abs=1e-15)
    assert _evaluate(record, positions={"unused": [[1.], [2., 3.]]}).value == pytest.approx(0.8)
    for invalid in ([], {"x": "bad"}, {"x": np.nan}, {"x": {"z": 0}}):
        with pytest.raises(WickIRError, match="invalid_provider_value"):
            _evaluate(record, positions=invalid)


def _symbol(name, *points, indices=()):
    return dict(type="symbol", name=name, indices=list(indices), spatial_args=list(points),
                local=False)


def test_unary_dynamic_factor_does_not_sample_independent_clocks():
    points = list("uvwxy")
    record = _record([_edge("C", p, p) for p in points], points)
    record["diagram"]["coupling_sum"] = _symbol("F", "u")
    samples = []

    def coupling(x, t):
        samples.append(len(t[0]))
        return 1 + t[0]

    result = _evaluate(record, couplings={"F": coupling}, n_gauss=5)
    assert result.value == pytest.approx(1.5, rel=2e-15, abs=0.0)
    assert (sum(samples), result.n_cells) == (5, 5)


def test_dynamic_sum_shares_indices_across_time_blocks():
    points = list("uvw")
    edges = [_edge("C", p, p, "a", "a") for p in points]
    record = _record(edges, points, components=2)
    record["diagram"]["summation_indices"] = [["a", 2]]
    record["diagram"]["coupling_sum"] = dict(
        type="sum", terms=[_symbol("K", "u", indices=["a"]), _symbol("L", "v", indices=["a"])]
    )
    branches = np.array([1, 2])
    k = lambda x, t: (branches + t[0][:, None]) * (1 + 1e-10j)
    l = lambda x, t: (2 * branches * t[0][:, None]) * (1 + 1e-10j)
    diagonal = lambda x, t, y, s: branches * (1 + t[:, None])
    result = _evaluate(record, couplings={"K": k, "L": l}, c_fn=diagonal, n_gauss=5)
    # Integrals of (1+t) and t(1+t) on [0,1].
    i, j = 1.5, 5/6
    expected = sum(b**3 * (b*i**3 + (1+2*b)*j*i**2) for b in branches)
    assert result.value == pytest.approx(expected, rel=2e-15, abs=0.0)
    assert result.raw_value.imag == pytest.approx(1e-10 * expected, rel=2e-15, abs=0.0)
    assert result.n_cells == 3
    with pytest.raises(WickIRError, match="imaginary"):
        _evaluate(record, couplings={"K": lambda x, t: 1j*k(x, t), "L": l}, c_fn=diagonal)


def test_fixed_dynamic_factor_is_evaluated_at_its_pinned_time():
    record = _record([_edge("C", "f", "f"), _edge("C", "u", "u")], ("u",), fixed={"f": 0.4})
    record["diagram"]["coupling_sum"] = _symbol("F", "f")
    sampled = []

    def coupling(x, t):
        sampled.extend(t[0])
        return 1 + t[0]

    result = _evaluate(record, couplings={"F": coupling}, n_gauss=3)
    assert result.value == pytest.approx(1.4, rel=2e-15, abs=0.0)
    assert sampled == [0.4]


@pytest.mark.parametrize("integrated", [False, True])
def test_component_contraction_preserves_a_small_surviving_term(integrated):
    record = _record([_edge("C", "u", "u", "a", "a")],
                     ("u",) if integrated else (), components=3)
    record["diagram"]["summation_indices"] = [["a", 3]]
    record["diagram"]["coupling_sum"] = _symbol("K", indices=["a"])
    result = _evaluate(record, n_gauss=1, couplings={"K": np.array([1e16, 1, -1e16])},
                       c_fn=lambda x, t, y, s: np.ones((len(t), 3)))
    assert result.value == result.raw_value == 1


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("indexed", [False, True])
def test_coupling_sum_retains_small_complex_term(dynamic, indexed):
    record = _record([_edge("C", "u", "u")], ("u",), components=5)
    values = np.array([2.**110 + 2.**111j, 2.**55 + 2.**56j, 1 + 1e-10j,
                       -2.**55 - 2.**56j, -2.**110 - 2.**111j])

    def symbol(name):
        return dict(type="symbol", name=name, indices=["a"] if indexed else [],
                    spatial_args=["u"], local=True)

    # Reuse the provider's buffer for successive calls at the same nodes.
    scratch = {}

    def binding(value):
        if not dynamic:
            return value

        def callback(x, t):
            shape = (len(t[0]),) + np.shape(value)
            out = scratch.setdefault(shape, np.empty(shape, dtype=complex))
            factor = (1 + t[0]).reshape((len(t[0]),) + (1,) * np.ndim(value))
            return np.multiply(factor, value, out=out)

        return callback

    diagram = record["diagram"]
    if indexed:
        diagram["summation_indices"] = [["a", 5]]
        diagram["coupling_sum"] = symbol("K")
        couplings = {"K": binding(values)}
    else:
        diagram["coupling_sum"] = dict(type="sum", terms=[symbol(name) for name in "ABCDE"])
        couplings = {name: binding(value) for name, value in zip("ABCDE", values)}
    result = _evaluate(record, c_fn=lambda x, t, y, s: np.ones((len(t), 5)), couplings=couplings,
                       n_gauss=3)
    expected = 1.5 if dynamic else 1
    assert result.value == pytest.approx(expected, rel=2e-15, abs=0)
    assert result.raw_value.imag == pytest.approx(expected * 1e-10, rel=2e-15, abs=0)


def test_phase_tolerance_is_invariant_to_partition():
    record = _record([_edge("C", "u", "u")], ("u",))
    record["diagram"]["coupling_sum"] = _symbol("K", "u")

    def coupling(positions, times):
        return np.where(times[0] < 0.2, 0.01, 1.0) + 1e-10j

    for kinks in ((), (0.2,)):
        result = _evaluate(record, couplings={"K": coupling}, n_gauss=4, kink_times=kinks)
        assert result.raw_value.imag == pytest.approx(1e-10, rel=2e-15, abs=0)

    edge = 1e-9
    for residual in (edge, np.nextafter(edge, np.inf)):
        binding = {"K": lambda x, t: np.full_like(t[0], 1 + 1j * residual, dtype=complex)}
        if residual == edge:
            assert _evaluate(record, couplings=binding).value == pytest.approx(1., rel=1e-15, abs=0)
        else:
            with pytest.raises(WickIRError, match="imaginary"):
                _evaluate(record, couplings=binding)


@pytest.mark.parametrize("vectorized", [True, False])
def test_dynamic_tensor_samples_keep_coordinate_axes_and_reuse_components(vectorized):
    record = _record([_edge("C", "x", "x", "i", "i")], components=3)
    record["diagram"].update(summation_indices=[["i", 3], ["j", 3]],
                             coupling_sum=_symbol("K", "x", indices=["i", "j"]))
    calls = []

    def tensor(coords, times):
        calls.append(1)
        norm2 = np.sum(coords[0] ** 2, axis=-1)
        return (norm2 + times[0])[..., None, None] * np.ones((3, 3))

    tensor.vectorized = vectorized
    result = _evaluate(record, positions={"x": [3., 4.]}, integrate_over=["x"], n_gauss=3,
                       c_fn=lambda x, t, y, s: np.ones((len(t), 3)), couplings={"K": tensor})
    assert result.value == pytest.approx(9 * 25.5, rel=2e-15, abs=0)
    assert len(calls) == (1 if vectorized else 3)


@pytest.mark.parametrize("kind", ["R", "C"])
@pytest.mark.parametrize("dtype, amplitude", [(np.float32, 2e38), (np.float64, 1e308)])
def test_common_diagonal_reduction_stays_in_range(kind, dtype, amplitude):
    record = _record([_edge(kind, "x", "y")], fixed={"x": 1., "y": 0.}, components=2,
                     external_r=int(kind == "R"))
    record["conventions"]["iso_" + kind] = True
    def diagonal(t):
        return np.full((len(t), 2), amplitude, dtype=dtype)
    result = _evaluate(record, r_fn=lambda t, s: diagonal(t),
                       c_fn=lambda x, t, y, s: diagonal(t))
    assert result.value == float(dtype(amplitude))


def test_star_integrates_children_at_fixed_center():
    leaves = tuple("abcd")
    record = _record([_edge("R", "u", leaf) for leaf in leaves], ("u", *leaves))
    calls = []
    def response(t, s):
        calls.append(len(t))
        return t + 2*s
    result = _evaluate(record, r_fn=response, n_gauss=6)
    # Each leaf gives 2*u**2. The last integral is int_0^1 16*u**8 du.
    assert result.value == pytest.approx(16/9, rel=3e-15, abs=0)
    assert sum(calls) == 4 * 6**2


def test_invalid_refinement_order_precedes_provider_sampling():
    record = _record([_edge("C", "u", "u")], ("u",))
    with pytest.raises(WickIRError, match="n_gauss_refined"):
        _evaluate(record, n_gauss_refined=0, c_fn=lambda *args: pytest.fail("sampled"))


@pytest.mark.parametrize("tree", [False, True])
def test_integral_retains_small_signed_interval(tree, monkeypatch):
    from validation.wickir_eval import quadrature

    # Five unit bands with exact representable samples and midpoint weights.
    # On the tree the signed factor lives in the conditional child integral.
    values = np.array([2.**110, 2.**55, 1., -2.**55, -2.**110])
    edges = [_edge("C", "z", "a")] if tree else [_edge("C", "a", "a")]
    record = _record(edges, ("a", "z") if tree else ("a",), final=5.)
    monkeypatch.setattr(quadrature, "_CHUNK_SIZE", 1)
    def covariance(x, t, y, s):
        return values[np.floor(s).astype(int)]
    result = _evaluate(record, n_gauss=1, kink_times=range(1, 5), c_fn=covariance)
    assert result.value == (5. if tree else 1.)


@pytest.mark.parametrize("value, valid", [(1j, True), (1., False)])
def test_ito_zero_keeps_only_coefficient_dependencies(value, valid):
    record = _record([_edge("R", "x", "x"), _edge("R", "a", "b"), _edge("C", "a", "u")],
                     ("a", "b", "u"), external_r=1, final=10.)
    record["diagram"]["coupling_sum"] = _symbol("K", "u")
    def kernel(*args):
        pytest.fail("sampled a propagator on a zero domain")
    def evaluate():
        return _evaluate(record, c_fn=kernel, r_fn=kernel, n_gauss=2,
                         couplings={"K": lambda x, t: np.full_like(t[0], value * 1e308, dtype=complex)})
    if valid:
        assert evaluate().value == 0
    else:
        with pytest.raises(WickIRError, match="imaginary"):
            evaluate()


@pytest.mark.parametrize("width", [1e-200, 1e200])
@pytest.mark.parametrize("joint", [True, False])
def test_causal_measure_restores_units_after_contraction(width, joint):
    record = _record([_edge("R", "u", "v")], ("u", "v"), final=width)
    record["diagram"]["coupling_sum"] = _symbol("K", "u", "v") if joint else _symbol("K")
    binding = (lambda x, t: np.full_like(t[0], 1j / width, dtype=complex)) if joint else 1j / width
    result = _evaluate(record, n_gauss=3, couplings={"K": binding})
    assert result.value == pytest.approx(width / 2, rel=2e-15, abs=0)


@pytest.mark.parametrize("exponent", [-540, 540])
@pytest.mark.parametrize("tree", [False, True])
def test_kernel_units_cancel_at_every_time_contraction(exponent, tree):
    width = 2.**exponent
    if tree:
        edges = [_edge("R", "u", "a"), _edge("R", "u", "b"), _edge("C", "u", "u")]
        record = _record(edges, ("u", "a", "b"), final=width)
        record["diagram"]["rational_prefactor"]["numerator"] = -1
    else:
        record = _record([_edge("C", "a", "a"), _edge("C", "b", "b")], ("a", "b"), final=width)
    result = _evaluate(record, n_gauss=2, r_fn=lambda t, s: np.full_like(t, 1 / width),
                       c_fn=lambda x, t, y, s: np.full_like(t, 1 / width))
    assert result.value == pytest.approx(1/3 if tree else 1., rel=2e-15, abs=0)


def test_local_integral_survives_extreme_difference_in_clock_scales():
    small, large = 2.**-550, 2.**550
    record = _record([_edge("R", "x", "u"), _edge("R", "y", "v"), _edge("C", "u", "v")],
                     ("u", "v"), final=large, fixed={"x": small, "y": large})
    record["diagram"]["coupling_sum"] = _symbol("K", "u", "v")
    result = _evaluate(record, n_gauss=5,
                       couplings={"K": lambda x, t: -np.where(t[1] < small, 1/small, 0.)})
    assert result.value == pytest.approx(small, rel=2e-15, abs=0)


def test_smallest_kernel_sample_has_finite_integrated_value():
    width = 2.**1000
    record = _record([_edge("C", "u", "u")], ("u",), final=width)
    result = _evaluate(record, kink_times=[width / 2], n_gauss=1,
                       c_fn=lambda x, t, y, s: np.where(t < width/2, 2.**-1074, 0.))
    assert result.value == 2.**-75


@pytest.mark.parametrize("e", [-1080, 1080])
def test_rational_coefficient_only_rounds_after_kernel_contraction(e):
    record = _record([_edge("C", "x", "x")])
    record["diagram"]["rational_prefactor"].update(numerator=1 << max(e, 0),
                                                   denominator=1 << max(-e, 0))
    kernel_power = 1000 if e < 0 else -1000
    result = _evaluate(record, c_fn=lambda x, t, y, s: np.full_like(t, 2.**kernel_power))
    assert result.value == 2.**(e + kernel_power)


def test_exact_rational_factors_cancel_with_a_sampled_symbol():
    record = _record([_edge("C", "u", "u")], ("u",))
    k = _symbol("K", "u")
    def ratio(n, d):
        return dict(type="rational", numerator=n, denominator=d)
    # K/(-3) * 3 + K is identically zero for each sample.
    record["diagram"]["coupling_sum"] = dict(type="sum", terms=[
        dict(type="product", factors=[ratio(1, -3), k, ratio(3, 1)]), k,
    ])
    result = _evaluate(record, couplings={"K": lambda x, t: 1e16*(1 + t[0])})
    assert result.raw_value == 0


def test_shared_partial_products_keep_each_outer_component(monkeypatch):
    from validation.wickir_eval import quadrature

    edges = [_edge("C", "x", "x", "i", "i"), _edge("C", "x", "y", "i", "j"),
             _edge("C", "y", "x", "j", "i")]
    record = _record(edges, fixed={"x": 1., "y": 0.}, components=2)
    record["diagram"].update(summation_indices=[["i", 2], ["j", 2]],
                             coupling_sum=_symbol("K", indices=["i", "j"]))
    coupling = np.array([[2., 3.], [-5., 7.]])
    matrix = np.array([[1., -2.], [4., 3.]])
    calls = []
    select = quadrature._select_component
    def counted(array, kind, a, b):
        calls.append((a, b))
        return select(array, kind, a, b)
    monkeypatch.setattr(quadrature, "_select_component", counted)
    result = _evaluate(record, couplings={"K": coupling},
                       c_fn=lambda x, t, y, s: matrix + (t + 2*s)[:, None, None])
    expected = sum(coupling[i, j] * (matrix[i, i] + 3) * (matrix[i, j] + 1) * (matrix[j, i] + 2)
                   for i in range(2) for j in range(2))
    assert result.value == expected
    assert len(calls) == 2 + 4 + 4

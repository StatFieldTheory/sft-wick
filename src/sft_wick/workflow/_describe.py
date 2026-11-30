"""Machine-readable model descriptions and their LaTeX view."""

from __future__ import annotations

import math

import numpy as np

from . import specs
from ._markov_embedding import _EmbeddedR


_KERNELS = {
    specs.ExponentialTemporal: ("exponential", ("lam", "sigma_t")),
    specs.GaussianTemporal: ("gaussian", ("lam", "sigma_t")),
    specs.Matern32Temporal: ("matern32", ("lam", "sigma_t")),
    specs.DampedCosineTemporal: ("damped_cosine", ("lam", "sigma_t", "omega")),
    specs.ExponentialSpatial: ("exponential", ("sigma_x",)),
    specs.GaussianSpatial: ("gaussian", ("sigma_x",)),
    specs.LegendreAngular: ("legendre", ("coeffs",)),
}


def _opaque(reason="user_defined"):
    return {"type": "opaque", "reason": reason}


def _data(value):
    """Copy native scalar and tensor inputs without interpreting callbacks."""
    if value is None or type(value) in (str, bool):
        return value
    if type(value) is np.bool_:
        return bool(value)
    if callable(value):
        return _opaque("callable")
    if type(value) is int or isinstance(value, np.integer):
        return int(value) if int(value).bit_length() <= 4096 else _opaque("integer_range")
    if type(value) is float or isinstance(value, np.floating):
        scalar = float(value)
        if not math.isfinite(scalar) or scalar != value:
            return _opaque("not_finite_binary64")
        return scalar
    if type(value) is complex or isinstance(value, np.complexfloating):
        return {"type": "complex", "real": _data(value.real), "imag": _data(value.imag)}
    if type(value) is np.ndarray and value.dtype.kind in "biufc":
        return _data(value.tolist())
    if type(value) in (list, tuple):
        return [_data(item) for item in value]
    return _opaque()


def _contains_opaque(value):
    if isinstance(value, dict):
        return value.get("type") == "opaque" or any(map(_contains_opaque, value.values()))
    return isinstance(value, list) and any(map(_contains_opaque, value))


def _kernel(kernel):
    native = _KERNELS.get(type(kernel))
    if native is None:
        return _opaque("callable")
    kind, fields = native
    data = {name: _data(getattr(kernel, name)) for name in fields}
    if kind == "legendre" and type(data["coeffs"]) is bool:
        data["coeffs"] = [int(data["coeffs"])]
    elif kind == "legendre" and type(data["coeffs"]) in (float, int):
        data["coeffs"] = [data["coeffs"]]
    return {"type": kind, **data}


def _drift(system):
    linear = system.linear
    if system.explicit_R is not None:
        return {"type": "supplied_response", "response": _opaque("callable")}
    if type(linear) is _EmbeddedR:
        return {"type": "matrix", "matrix": _data(linear.compiled.drift)}
    if type(linear) is specs.ExplicitR:
        return {
            "type": "supplied_response", "response": _opaque("callable"),
            "isotropic": _data(linear.iso_R),
        }
    if type(linear) is not specs.DiagonalA:
        return _opaque()
    if callable(linear.gamma):
        return {
            "type": "diagonal_time_dependent",
            "decay_rates": _opaque("callable"),
            "multiplier": -1,
        }
    rates = _data(linear.gamma)
    if _contains_opaque(rates):
        return _opaque("decay_rates")
    try:
        values = linear._float_rates()
    except (ValueError, TypeError, OverflowError):
        return _opaque("decay_rates")
    if not np.all(np.isfinite(values)):
        return _opaque("decay_rates")
    if linear._iso_from_array(values):
        values = np.repeat(values[:1], system.n_components)
    return {"type": "diagonal", "diagonal": (-values).tolist()}


def _noise(system):
    smooth = system.noise.kappa2
    if type(smooth) is specs.SeparableTranslation:
        coloured = {
            "type": "separable_translation", "temporal": _kernel(smooth.temporal),
            "spatial": _kernel(smooth.spatial), "components": "identity",
        }
    elif type(smooth) is specs.SeparableRotation:
        coloured = {
            "type": "separable_rotation", "temporal": _kernel(smooth.temporal),
            "angular": _kernel(smooth.angular), "components": "identity",
        }
    else:
        coloured = _opaque()

    impulse = system.noise.sigma2
    white = None
    if type(impulse) is specs.ConstantImpulse:
        covariance = _data(impulse.amplitude)
        white = {
            "type": "constant", "covariance": covariance,
            "components": "matrix" if isinstance(covariance, list) else "scalar_times_identity",
        }
    elif type(impulse) is specs.MultiplicativeImpulse:
        white = {
            "type": "polynomial_amplitude",
            "g0": _data(impulse.g0), "g1": _data(impulse.g1), "g2": _data(impulse.g2),
            "wiener_covariance": "identity",
            "input_alpha": impulse.effective_alpha,
            "ito_correction": "alpha * sum_jk(g[j,k] * d_j(g[a,k]))",
        }
    elif impulse is not None:
        white = _opaque()
    return {"coloured_covariance": coloured, "white_noise": white}


def _coupling(vertex, fields):
    return {
        "name": vertex.name,
        "fields": fields,
        "coupling": _data(vertex.coupling),
        "coupling_vectorized": vertex.coupling_vectorized,
    }


def describe_system(system):
    initial = system.initial_state
    return_value = {
        "schema": "sft-wick/system/v1",
        "field": {
            "name": system.field.name,
            "response_name": system.field.response_name,
            "n_components": int(system.n_components),
            "physical_components": int(system._observable_components),
        },
        "t_min": _data(system.t_min),
        "drift": _drift(system),
        "noise": _noise(system),
        "initial_state": {
            "type": "deterministic_zero",
        } if initial is None else {
            "type": "spatially_constant",
            "mean": _data(initial.mean),
            "covariance": _data(initial.covariance),
            "higher_cumulants": [
                {"order": tensor.ndim, "tensor": _data(tensor)} for tensor in initial.cumulants
            ],
            "independent_of_later_noise": True,
        },
        "local_drift": [
            _coupling(v, ["psi"] + ["phi"] * (v.n_legs - 1)) for v in system.vertices
        ],
        "nonlocal_cumulants": [
            {
                **_coupling(v, ["psi"] * v.order),
                "equal_time": v.equal_time,
                "representation": "response_contracted" if v.already_R_contracted else "bare",
                "leg_symmetry": v.leg_symmetry,
            }
            for v in system.nonlocal_vertices
        ],
        "generator_terms": [
            _coupling(v, ["psi"] * v.n_psi + ["phi"] * (v.n_legs - v.n_psi))
            for v in system.km_vertices
        ],
        "grouped_interactions": [
            {
                **_coupling(v, list(v.fields)), "group_mode": v.group_mode,
                "leg_groups": list(v.leg_groups), "group_lags": _data(v.group_lags),
            }
            for v in system.grouped_vertices
        ],
        "conventions": {
            "stochastic_calculus": "ito",
            "linear_drift": "dphi/dt = A phi + local_drift + noise",
            "retarded_equal_time_response": 0,
            "coupling_input": "bare",
            "coupling_axes": "listed_field_order",
            "msr_coupling": "-i**n_response / n_response!",
            "generator_terms": "D^(m) * partial_phi^m / m!",
            "perturbative_order": "vertex_count",
        },
    }
    return_value["fidelity"] = "partial" if _contains_opaque(return_value) else "complete"
    return return_value


def _number(value):
    """Use a shortest round-trip float spelling with a LaTeX exponent."""
    if isinstance(value, dict) and value.get("type") == "complex":
        return rf"\left({_number(value['real'])}+i\left({_number(value['imag'])}\right)\right)"
    mantissa, marker, exponent = str(value).partition("e")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}" if marker else mantissa


def _matrix(rows):
    return (r"\begin{pmatrix}" + r"\\".join(" & ".join(map(_number, row)) for row in rows)
            + r"\end{pmatrix}")


def _kernel_latex(kernel, argument, fallback):
    """Write a native covariance factor, with its own lag coordinate."""
    if _contains_opaque(kernel):
        return fallback
    kind = kernel["type"]
    if kind == "legendre":
        return " + ".join(
            rf"\left({_number(value)}\right)P_{{{degree}}}({argument})"
            for degree, value in enumerate(kernel["coeffs"])
        ) or "0"
    width = _number(kernel["sigma_t"] if "sigma_t" in kernel else kernel["sigma_x"])
    amplitude = _number(kernel["lam"]) + r"\," if "lam" in kernel else ""
    ratio = rf"\frac{{\left|{argument}\right|}}{{{width}}}"
    if kind == "gaussian":
        return amplitude + rf"\exp\!\left(-\tfrac12\left({ratio}\right)^2\right)"
    if kind == "matern32":
        ratio = rf"\sqrt{{3}}{ratio}"
        return amplitude + rf"\left(1+{ratio}\right)\exp\!\left(-{ratio}\right)"
    result = amplitude + rf"\exp\!\left(-{ratio}\right)"
    if kind == "damped_cosine":
        result += rf"\cos\!\left({_number(kernel['omega'])}\left({argument}\right)\right)"
    return result


def _coloured_latex(coloured):
    start = r"\langle\eta_a(x,t)\eta_b(y,s)\rangle &= "
    kind = coloured["type"]
    if kind == "opaque":
        return start + r"\kappa^{(2)}_{ab}(x,t;y,s)"
    temporal = _kernel_latex(coloured["temporal"], "t-s", r"K_t(t-s)")
    if kind == "separable_translation":
        spatial = _kernel_latex(coloured["spatial"], r"\lVert x-y\rVert", r"K_x(\lVert x-y\rVert)")
    else:
        spatial = _kernel_latex(coloured["angular"], r"\widehat{x}\cdot\widehat{y}",
                                r"K_{\Omega}(\widehat{x}\cdot\widehat{y})")
    return start + r"\delta_{ab}\left(" + temporal + r"\right)\left(" + spatial + r"\right)"


def system_latex(description):
    """Render the signed drift and driving convention of a description."""
    drift = description["drift"]
    kind = drift["type"]
    lines = []
    if kind == "supplied_response":
        lines.append(r"R_{ab}(t,s) &= R^{\mathrm{supplied}}_{ab}(t,s)\ (t>s),\quad R(t,s)=0\ (t\leq s)")
    elif kind == "opaque":
        lines.append(r"R_{ab}(t,s) &= R^{\mathrm{user}}_{ab}(t,s)")
    else:
        if kind == "diagonal":
            diagonal = ", ".join(map(_number, drift["diagonal"]))
            linear = rf"\operatorname{{diag}}\!\left({diagonal}\right)"
        elif kind == "matrix":
            linear = _matrix(drift["matrix"])
        else:
            linear = r"-\operatorname{diag}\!\bigl(\gamma_a(t)\bigr)"
        lines.append("A &= " + linear)
    equation = r"d\phi_a &= \left[\sum_b A_{ab}\phi_b"
    for index, vertex in enumerate(description["local_drift"], 1):
        order = len(vertex["fields"]) - 1
        if order == 0:
            equation += rf" + F^{{({index})}}_a"
        else:
            indices = "b_1" if order == 1 else rf"b_1\ldots b_{order}"
            equation += (rf" + \sum_{{{indices}}}"
                         rf" F^{{({index})}}_{{a {indices}}}"
                         rf"\prod_{{j=1}}^{{{order}}}\phi_{{b_j}}")
    white = description["noise"]["white_noise"]
    if white is not None and white["type"] == "polynomial_amplitude":
        equation += r" + \alpha\sum_{jk}g_{jk}\partial_{\phi_j}g_{ak}"
    equation += r" + \eta_a\right]\,dt"
    if white is not None:
        equation += (r" + \sum_k g_{ak}(\phi)\,dW_k" if white["type"] == "polynomial_amplitude"
                     else r" + dB_a")
    if kind not in ("supplied_response", "opaque"):
        if description["generator_terms"] or description["grouped_interactions"]:
            equation = equation.replace(r"d\phi_a", r"\left.d\phi_a\right|_{\mathrm{SDE\ terms}}", 1)
        lines.append(equation)
    lines.append(_coloured_latex(description["noise"]["coloured_covariance"]))
    if white is not None and white["type"] == "polynomial_amplitude":
        lines.extend([
            r"g_{ak}(\phi) &= g^{(0)}_{ak} + \sum_b g^{(1)}_{akb}\phi_b"
            + (r" + \sum_{bc} g^{(2)}_{akbc}\phi_b\phi_c" if white["g2"] is not None else ""),
            r"\langle dW_j\,dW_k\rangle &= \delta_{jk}\,dt,\quad \alpha=" + _number(white["input_alpha"]),
        ])
    elif white is not None:
        lines.append(r"\langle dB_a(x)dB_b(y)\rangle &= \Sigma_{ab}(x,t;y)\,dt")
        if white["type"] == "constant":
            covariance = white["covariance"]
            if type(covariance) in (int, float):
                lines.append(r"\Sigma &= " + _number(covariance) + " I")
            elif isinstance(covariance, list) and not _contains_opaque(covariance):
                lines.append(r"\Sigma &= " + _matrix(covariance))
    time = description["t_min"]
    start = r"t_{\min}" if isinstance(time, dict) else _number(time)
    initial = description["initial_state"]
    if initial["type"] == "deterministic_zero":
        lines.append(r"\phi_a(" + start + r") &= 0")
    else:
        lines.append(r"\phi_a(" + start + r") &\sim \text{given initial law}")
    if any(v["representation"] == "bare" for v in description["nonlocal_cumulants"]):
        lines.append(r"&\text{includes separately specified driving cumulants}")
    if any(v["representation"] == "response_contracted" for v in description["nonlocal_cumulants"]):
        lines.append(r"&\text{includes response-contracted cumulant terms}")
    if description["grouped_interactions"] or description["generator_terms"]:
        lines.append(r"&\text{includes separately specified interaction or generator terms}")
    lines.append(r"&\text{It\^o convention},\qquad \Theta(0)=0")
    lines.append(r"F_{\mathrm{MSR}} &=-iF,\qquad "
                 r"\kappa^{(m)}_{\mathrm{MSR}}=-\frac{i^m}{m!}\kappa^{(m)}")
    return r"\begin{aligned}" + "\n" + " \\\\\n".join(lines) + "\n" + r"\end{aligned}"

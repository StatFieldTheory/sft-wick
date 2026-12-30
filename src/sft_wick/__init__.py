"""sft-wick: Wick's theorem contractions for statistical field theory.

Usage:
    from sft_wick import Field, Vertex, Action, compute_moment

    phi = Field('phi', 'physical', n_components=3)
    psi = Field('psi', 'response', n_components=3)

    v = Vertex(fields=[phi, phi, psi], coupling='F')
    action = Action(vertices=[v])

    obs = [phi('a', 'x'), phi('b', 'y'), phi('c', 'z')]
    result = compute_moment(obs, action, order=1)
    print(result.to_latex())
"""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:
    from ._certificate import CertificateError, CountCertificate
    from . import (
        diagrams as diagrams,
        drawing as drawing,
        drawing_tikz as drawing_tikz,
        evaluate as evaluate,
        latex as latex,
        perturbation as perturbation,
        progress as progress,
        quadratic as quadratic,
        render_labels as render_labels,
        render_layout as render_layout,
        render_style as render_style,
        selfconsistency as selfconsistency,
        spectral as spectral,
        white_cumulant as white_cumulant,
        workflow as workflow,
    )
    from .workflow import (
        build_R_contracted_callable,
        ConstantImpulse,
        CustomImpulse,
        CustomKernel,
        DampedCosineTemporal,
        DiagonalA,
        Expansion,
        ExplicitR,
        TabulatedR,
        TabulatedC,
        ExponentialSpatial,
        ExponentialTemporal,
        FieldSpec,
        GaussianNoise,
        GaussianSpatial,
        GaussianTemporal,
        GeneralKappa2,
        Kappa2,
        LegendreAngular,
        LinearOp,
        LocalVertex,
        Matern32Temporal,
        MultiplicativeImpulse,
        NonLocalVertex,
        GroupedVertex,
        ColouredMultiplicativeNoise,
        InitialState,
        Continuous,
        Cumulant,
        EqualTime,
        FixedTime,
        KramersMoyalVertex,
        EmbeddedProcess,
        ErlangDelay,
        PronyMemory,
        embed_system,
        Propagators,
        propagators_from_cache,
        Result,
        SeparableRotation,
        SeparableTranslation,
        Sigma2,
        SweepResult,
        System,
    )
    from .perturbation import (
        DiagramTerm,
        PerturbativeResult,
        compute_moment,
        compute_moment_numerical,
    )
    from .evaluate import (
        DiagramIntegrand,
        PropagatorCache,
        PropagatorModel,
        SpatialStructure,
        analyze_spatial,
        integrate_diagrams,
        integrate_moment,
        integrate_two_point_qmc,
    )
    from .diagrams import FeynmanDiagram as FeynmanDiagram
    from .drawing import DiagramRenderer as DiagramRenderer
    from .drawing_tikz import TikzRenderer as TikzRenderer
    from .latex import LaTeXFormatter as LaTeXFormatter
    from .inference import PathFisherResult, SpatialImpulse, path_fisher
    from .moment_polynomial import MomentPolynomial as MomentPolynomial
    from .sensitivity import Insertion as Insertion, SensitivityResult as SensitivityResult
    from .quadratic import (
        GaussianQuadratic as GaussianQuadratic,
        GaussianQuadraticFamily as GaussianQuadraticFamily,
        GaussianQuadraticStatistics as GaussianQuadraticStatistics,
        GaussianSpectralTail as GaussianSpectralTail,
    )
    from .render_labels import (
        default_external_label as default_external_label,
        default_vertex_label as default_vertex_label,
        resolve_label as resolve_label,
    )
    from .render_layout import compute_layout as compute_layout
    from .render_style import (
        LABEL_COMPACT as LABEL_COMPACT,
        LABEL_FULL as LABEL_FULL,
        LABEL_TIME_F as LABEL_TIME_F,
        LabelStyle as LabelStyle,
        LayoutParams as LayoutParams,
        NodeStyle as NodeStyle,
        PropagatorStyle as PropagatorStyle,
        RenderStyle as RenderStyle,
        default_style as default_style,
        grayscale_style as grayscale_style,
        minimal_style as minimal_style,
        publication_style as publication_style,
    )
    from .selfconsistency import (
        SelfConsistencyResult as SelfConsistencyResult,
        max_abs_distance as max_abs_distance,
        solve_self_consistency as solve_self_consistency,
    )
    from .spectral import (
        QuenchedSpectral as QuenchedSpectral,
        SpectralDensity as SpectralDensity,
        SpectralPropagatorCache as SpectralPropagatorCache,
        spectral_cache as spectral_cache,
    )
    from .white_cumulant import OUWhiteCumulant as OUWhiteCumulant

from .action import Action
from .expressions import (
    I,
    ZERO,
    ONE,
    Expr,
    ImaginaryUnit,
    IntegralOver,
    Product,
    Propagator,
    Rational,
    Sum,
    SumOverIndex,
    Symbol,
    apply_response_phase,
)
from .fields import Field, FieldOperator, FieldType, reset_uid_counter
from .indices import IndexContext
from .propagators import contract_pair
from .simplify import (
    collect_by_diagram,
    collect_by_topology,
    diagonal_propagators,
    simplify,
)
from .vertices import Vertex, VertexInstance
from .wick import wick_contract


# Legacy module attributes and high-level exports are loaded on first access.
_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "MomentPolynomial": (".moment_polynomial", "MomentPolynomial"),
    **{name: (".sensitivity", name) for name in ("Insertion", "SensitivityResult")},
    **{name: (".inference", name) for name in ("path_fisher", "PathFisherResult", "SpatialImpulse")},
    "CertificateError": ("._certificate", "CertificateError"),
    "CountCertificate": ("._certificate", "CountCertificate"),
    "drawing": (".drawing", None),
    "diagrams": (".diagrams", None),
    "drawing_tikz": (".drawing_tikz", None),
    "latex": (".latex", None),
    "quadratic": (".quadratic", None),
    "render_labels": (".render_labels", None),
    "render_layout": (".render_layout", None),
    "render_style": (".render_style", None),
    "selfconsistency": (".selfconsistency", None),
    "spectral": (".spectral", None),
    "white_cumulant": (".white_cumulant", None),
    "evaluate": (".evaluate", None),
    "perturbation": (".perturbation", None),
    "progress": (".progress", None),
    "workflow": (".workflow", None),
    **{name: (".evaluate", name) for name in (
        "DiagramIntegrand", "PropagatorCache", "PropagatorModel", "SpatialStructure",
        "analyze_spatial", "integrate_diagrams", "integrate_moment",
        "integrate_two_point_qmc",
    )},
    **{name: (".perturbation", name) for name in (
        "DiagramTerm", "PerturbativeResult", "compute_moment", "compute_moment_numerical",
    )},
    **{name: (".workflow", name) for name in (
        "build_R_contracted_callable", "ConstantImpulse", "CustomImpulse", "CustomKernel",
        "DampedCosineTemporal", "DiagonalA", "Expansion", "ExplicitR", "ExponentialSpatial",
        "ExponentialTemporal", "FieldSpec", "GaussianNoise", "GaussianSpatial",
        "GaussianTemporal", "GeneralKappa2", "Kappa2", "LegendreAngular", "LinearOp",
        "LocalVertex", "Matern32Temporal", "MultiplicativeImpulse", "NonLocalVertex",
        "GroupedVertex", "ColouredMultiplicativeNoise", "InitialState", "KramersMoyalVertex",
        "Continuous", "Cumulant", "EqualTime", "FixedTime",
        "EmbeddedProcess", "ErlangDelay", "PronyMemory", "embed_system", "Propagators",
        "propagators_from_cache", "Result", "SeparableRotation", "SeparableTranslation",
        "Sigma2", "SweepResult", "System", "TabulatedR", "TabulatedC",
    )},
    "DiagramRenderer": (".drawing", "DiagramRenderer"),
    "FeynmanDiagram": (".diagrams", "FeynmanDiagram"),
    "TikzRenderer": (".drawing_tikz", "TikzRenderer"),
    "LaTeXFormatter": (".latex", "LaTeXFormatter"),
    "default_external_label": (".render_labels", "default_external_label"),
    "default_vertex_label": (".render_labels", "default_vertex_label"),
    "resolve_label": (".render_labels", "resolve_label"),
    "compute_layout": (".render_layout", "compute_layout"),
    "LABEL_COMPACT": (".render_style", "LABEL_COMPACT"),
    "LABEL_FULL": (".render_style", "LABEL_FULL"),
    "LABEL_TIME_F": (".render_style", "LABEL_TIME_F"),
    "LabelStyle": (".render_style", "LabelStyle"),
    "LayoutParams": (".render_style", "LayoutParams"),
    "NodeStyle": (".render_style", "NodeStyle"),
    "PropagatorStyle": (".render_style", "PropagatorStyle"),
    "RenderStyle": (".render_style", "RenderStyle"),
    "default_style": (".render_style", "default_style"),
    "grayscale_style": (".render_style", "grayscale_style"),
    "minimal_style": (".render_style", "minimal_style"),
    "publication_style": (".render_style", "publication_style"),
    "SelfConsistencyResult": (".selfconsistency", "SelfConsistencyResult"),
    "max_abs_distance": (".selfconsistency", "max_abs_distance"),
    "solve_self_consistency": (".selfconsistency", "solve_self_consistency"),
    "QuenchedSpectral": (".spectral", "QuenchedSpectral"),
    "SpectralDensity": (".spectral", "SpectralDensity"),
    "SpectralPropagatorCache": (".spectral", "SpectralPropagatorCache"),
    "spectral_cache": (".spectral", "spectral_cache"),
    "GaussianQuadratic": (".quadratic", "GaussianQuadratic"),
    "GaussianQuadraticFamily": (".quadratic", "GaussianQuadraticFamily"),
    "GaussianQuadraticStatistics": (".quadratic", "GaussianQuadraticStatistics"),
    "GaussianSpectralTail": (".quadratic", "GaussianSpectralTail"),
    "OUWhiteCumulant": (".white_cumulant", "OUWhiteCumulant"),
}

# Clear cached deferred bindings so ``importlib.reload(sft_wick)`` re-observes
# reloaded extension submodules on next attribute access without eager loading.
for _lazy_name in _LAZY_EXPORTS:
    globals().pop(_lazy_name, None)
del _lazy_name

__all__ = [
    "Insertion",
    "SensitivityResult",
    "MomentPolynomial",
    "path_fisher",
    "PathFisherResult",
    "SpatialImpulse",
    "GaussianQuadratic",
    "GaussianQuadraticFamily",
    "GaussianQuadraticStatistics",
    "GaussianSpectralTail",
    "OUWhiteCumulant",
    "SelfConsistencyResult",
    "max_abs_distance",
    "solve_self_consistency",
    "QuenchedSpectral",
    "SpectralDensity",
    "SpectralPropagatorCache",
    "spectral_cache",
    "build_R_contracted_callable",
    "Action",
    "CertificateError",
    "ConstantImpulse",
    "CountCertificate",
    "LABEL_COMPACT",
    "LABEL_FULL",
    "LABEL_TIME_F",
    "LabelStyle",
    "LayoutParams",
    "NodeStyle",
    "PropagatorStyle",
    "RenderStyle",
    "TikzRenderer",
    "compute_layout",
    "default_external_label",
    "default_style",
    "default_vertex_label",
    "grayscale_style",
    "minimal_style",
    "publication_style",
    "resolve_label",
    "CustomImpulse",
    "CustomKernel",
    "DampedCosineTemporal",
    "DiagonalA",
    "DiagramIntegrand",
    "DiagramRenderer",
    "DiagramTerm",
    "Expansion",
    "ExplicitR",
    "TabulatedR",
    "TabulatedC",
    "ExponentialSpatial",
    "ExponentialTemporal",
    "Expr",
    "FieldSpec",
    "GaussianNoise",
    "GaussianSpatial",
    "GaussianTemporal",
    "GeneralKappa2",
    "Kappa2",
    "LegendreAngular",
    "LinearOp",
    "LocalVertex",
    "Matern32Temporal",
    "MultiplicativeImpulse",
    "NonLocalVertex",
    "GroupedVertex",
    "ColouredMultiplicativeNoise",
    "InitialState",
    "Continuous",
    "Cumulant",
    "EqualTime",
    "FixedTime",
    "KramersMoyalVertex",
    "EmbeddedProcess",
    "ErlangDelay",
    "PronyMemory",
    "embed_system",
    "Propagators",
    "propagators_from_cache",
    "Result",
    "SeparableRotation",
    "SeparableTranslation",
    "Sigma2",
    "SweepResult",
    "System",
    "FeynmanDiagram",
    "Field",
    "FieldOperator",
    "FieldType",
    "I",
    "ImaginaryUnit",
    "IndexContext",
    "IntegralOver",
    "LaTeXFormatter",
    "ONE",
    "PerturbativeResult",
    "Product",
    "Propagator",
    "PropagatorCache",
    "PropagatorModel",
    "Rational",
    "Sum",
    "SpatialStructure",
    "SumOverIndex",
    "Symbol",
    "Vertex",
    "VertexInstance",
    "ZERO",
    "analyze_spatial",
    "integrate_diagrams",
    "integrate_moment",
    "integrate_two_point_qmc",
    "apply_response_phase",
    "collect_by_diagram",
    "collect_by_topology",
    "compute_moment",
    "compute_moment_numerical",
    "contract_pair",
    "diagonal_propagators",
    "reset_uid_counter",
    "simplify",
    "wick_contract",
]


def __getattr__(name: str) -> object:
    """Resolve a public module or symbol from its defining module on first access."""
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr = target
        module = _import_module(mod_name, __name__)
        value = module if attr is None else getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_EXPORTS.keys())

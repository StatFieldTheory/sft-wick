"""Release-maintainer attestations of numerical algorithms used by the drift gate.

Each site identifies an audited algorithm operation in its containing function.
The expression supplies the physical quantity to perturb. The SHA-256
covers source bytes from the first decorator or definition through the last
body line, including line endings. Append a digest after reviewing a changed
implementation. Assign a moved implementation the existing algorithm ID.
The scalar and vectorized Sobol paths share one ID. The manifests under test
cannot supply attestations.
"""

from __future__ import annotations

import ast
import hashlib
from functools import lru_cache
from typing import NamedTuple


class ReviewedCalculation(NamedTuple):
    algorithm: str
    operation: str
    definitions: dict[str, tuple[str, ...]]


# A calculation can move between releases. Different implementations of the
# same algorithm (e.g. scalar and vectorized Sobol) use separate entries.
_CALCULATIONS = (
    ReviewedCalculation(
        "gauss-legendre", "values * node_weights",
        {
            # Fixed and automatic public dispatch both call the audited node reduction.
            "sft_wick._adaptive_gl:AutoGaussLegendre.integrate_moment_gauss_legendre": (),
            "sft_wick._core.gauss_legendre:GaussLegendreIntegral.integrate_moment_gauss_legendre": (
                "4da10fe71491227f25a97e8a5a152ee20e3307c2b61fdbd2941345e32dcce745",
                "d92c1971daea47ffdccfde2df45c122af5fd204feef023565f5a6944c6006bb7",
            ),
            "sft_wick._core.gauss_legendre:GaussLegendreIntegral._integrate_gl_leaf": (
                "3de3d31636a83c7099097d59127b23cdc65fe5cb1d161a7de2ea4fd424816237",
            ),
            "sft_wick.evaluate:DiagramIntegrand.integrate_moment_gauss_legendre": (
                "904a22d64def20dc773d52c49f889e35ef0d170600f866cee9cae68363f8f33d",
            ),
        },
    ),
    ReviewedCalculation(
        "ou-exponential-polynomial", "_temporal_integral(bounds, count, strict, tuple(r_edges), c_edges)",
        {
            "sft_wick._core.ou:integrate_exact": (
                "e09627f2591f49a210909f80e3bed401605d2c69655099412cd65f76e341411d",
                "74fd4e05131a9471575fafc906c22c3f470eb06bd08a239e0b5d55be71f90a21",
            ),
            "sft_wick._exact:integrate_exact": (
                "ffe8c15955b4568372a1f527dd2fb305ccdc0785d067bc1dcadd996192edef34",
            ),
        },
    ),
    ReviewedCalculation(
        "adaptive-quadrature", "_nquad(integrand, _nquad_ranges(bounds, all_vars))",
        {
            "sft_wick.evaluate:DiagramIntegrand.integrate_moment_nquad": (
                "3415ac34b5352782f6e1c2364817af29083d5b963075c22cadce07040debc485",
                "432cc39561cd1f3aed17d49c5f426e4e0b9946a5d03dad1910aa3e491ac8fde5",
            ),
        },
    ),
    ReviewedCalculation(
        "sobol-qmc", "np.mean(values)",
        {
            "sft_wick.evaluate:DiagramIntegrand.integrate_moment_qmc": (
                "4df0127b94b212e8205c57ba608d6916541fd9cd15b2e3c46827ca53445f4e78",
            ),
            "sft_wick.ext.qmc:integrate_moment_qmc": (
                "2f1ab9799943461a3ec05e5484d60f0fc3c8a5016e8e3a4d27b24e89a2bb3b11",
                "4ae0fd82c8866559c8ba3476e3a4f741f00f11cc7f64c15ff77eeda08ee5b4a4",
            ),
        },
    ),
    ReviewedCalculation(
        "sobol-qmc", "np.mean(values)",
        {
            "sft_wick.evaluate:DiagramIntegrand.integrate_moment_qmc_vectorized": (
                "7f03a60e245265429f111f1e73f1af74645c1b7f746bc959265a8c28d0465456",
            ),
            "sft_wick.ext.qmc:integrate_moment_qmc_vectorized": (
                "f6d79625e0a74e21c09221078b69f054ed341012ce984f524fe317eaf9acd928",
                "9221dc415327d0e9d2f22682d1ff45c14e828ae7bc6335eb19f2a709fc569558",
            ),
        },
    ),
)

REVIEWED_ALGORITHMS = {
    site: calculation for calculation in _CALCULATIONS for site in calculation.definitions
}


@lru_cache(maxsize=32)
def _digests(raw):
    """Fingerprint only real function definitions, including class methods."""
    lines = raw.splitlines(keepends=True)
    tree = ast.parse(raw)
    result = {}
    scopes = [("", tree)] + [(n.name + ".", n) for n in tree.body if isinstance(n, ast.ClassDef)]
    for prefix, scope in scopes:
        for node in scope.body:
            if isinstance(node, ast.FunctionDef):
                first = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
                result[prefix + node.name] = hashlib.sha256(b"".join(lines[first:node.end_lineno])).hexdigest()
    return result


def attested_sites(root, algorithm):
    """Match audited definitions in the selected installation, including prior layouts."""
    matches = {}
    for site, calculation in REVIEWED_ALGORITHMS.items():
        if calculation.algorithm == algorithm:
            module, name = site.split(":")
            source = root.joinpath(*module.split("."))
            source = source / "__init__.py" if source.is_dir() else source.with_suffix(".py")
            if source.is_file():
                digest = _digests(source.read_bytes()).get(name)
                if digest in calculation.definitions[site]:
                    matches[site] = digest
    return matches

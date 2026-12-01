# Configuration file for the Sphinx documentation builder.

from importlib.metadata import PackageNotFoundError, version as get_version
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

# -- Project information -----------------------------------------------------

project = "sft-wick"
copyright = "2026-present, Zheng Zhang"
author = "Zheng Zhang"


def _release() -> str:
    """Version of the tree autodoc is about to read.

    ``sys.path`` above points autodoc at ``src/``, so the stamped version
    has to come from the same tree.  Reading it from installed metadata
    instead lets the two diverge: an editable install whose metadata has
    gone stale labels the build with whatever release it was installed at.
    Installed metadata is the fallback, for a build run from outside a
    checkout.
    """
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        pass
    else:
        try:
            with open(_ROOT / "pyproject.toml", "rb") as fh:
                return tomllib.load(fh)["project"]["version"]
        except (OSError, tomllib.TOMLDecodeError, KeyError):
            pass
    try:
        return get_version("sft-wick")
    except PackageNotFoundError:
        return "0.0.0+unknown"


release = _release()
version = release

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.autosummary",
    "sphinx_copybutton",
    "nbsphinx",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "**.ipynb_checkpoints", "research", "**/research"]

# -- Options for autodoc -----------------------------------------------------

autodoc_member_order = "bysource"
autodoc_typehints = "description"
# Public aliases can share one implementation module but use distinct anchors.
viewcode_follow_imported_members = False
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}

# -- Options for Napoleon (Google-style docstrings) --------------------------

napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_use_ivar = True
napoleon_preprocess_types = True

# -- Options for nbsphinx ---------------------------------------------------

nbsphinx_execute = "never"

# -- Options for intersphinx -------------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "networkx": ("https://networkx.org/documentation/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

# -- Options for HTML output -------------------------------------------------

html_theme = "furo"
html_title = f"sft-wick {release}"
html_static_path = ["_static"]
html_favicon = "_static/logo.svg"

html_theme_options = {
    "light_logo": "logo-light.svg",
    "dark_logo": "logo-dark.svg",
    "source_repository": "https://github.com/StatFieldTheory/sft-wick",
    "source_branch": "main",
    "source_directory": "docs/",
    "navigation_with_keys": True,
    "top_of_page_buttons": ["view", "edit"],
    "light_css_variables": {
        "color-brand-primary": "#0f5b78",
        "color-brand-content": "#0f5b78",
        "color-admonition-background": "rgba(15, 91, 120, 0.05)",
    },
    "dark_css_variables": {
        "color-brand-primary": "#5eb8d9",
        "color-brand-content": "#5eb8d9",
        "color-admonition-background": "rgba(94, 184, 217, 0.08)",
    },
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/StatFieldTheory/sft-wick",
            "html": (
                '<svg stroke="currentColor" fill="currentColor" stroke-width="0" '
                'viewBox="0 0 16 16"><path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 '
                '2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 '
                '1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 '
                '0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 '
                '0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 '
                '0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 '
                '8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path></svg>'
            ),
            "class": "",
        },
    ],
}

# -- MathJax configuration --------------------------------------------------

mathjax3_config = {
    "tex": {
        "macros": {
            "braket": [r"\langle #1 \rangle", 1],
            "sint": r"S_{\mathrm{int}}",
        },
    },
}

# Configuration file for the Sphinx documentation builder.

from importlib.metadata import PackageNotFoundError, version as get_version
import os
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
    "sphinx_design",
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

# Jupyter runs in a child process. Use the same source tree as autodoc,
# including changes that have not reached the package index yet.
os.environ["PYTHONPATH"] = os.pathsep.join(
    filter(None, (str(_ROOT / "src"), os.environ.get("PYTHONPATH")))
)
os.environ["SFT_WICK_QUIET_CACHE"] = "1"
nbsphinx_execute = "always"
nbsphinx_timeout = 90
nbsphinx_allow_errors = False

# nbsphinx copies each executed notebook beside its HTML page. Colab opens
# the corresponding source from the revision used by Read the Docs.
_revision = os.environ.get("READTHEDOCS_GIT_COMMIT_HASH") or "main"
nbsphinx_prolog = """
.. raw:: html

   <div class="sft-notebook-actions">
     <a href="{{ env.docname.split('/')[-1] | e }}.ipynb" download>Download notebook</a>
     <a href="https://colab.research.google.com/github/StatFieldTheory/sft-wick/blob/REVISION/docs/{{ env.docname | e }}.ipynb">Open in Colab</a>
   </div>

""".replace("REVISION", _revision)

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

html_theme = "shibuya"
html_title = f"sft-wick {release}"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_js_files = [("rtd-flyout.js", {"defer": "defer"})]
html_favicon = "_static/logo.svg"

html_theme_options = {
    "light_logo": "_static/logo-light.svg",
    "dark_logo": "_static/logo-dark.svg",
    "accent_color": "blue",
    "globaltoc_expand_depth": 0,
    "github_url": "https://github.com/StatFieldTheory/sft-wick",
    "readthedocs_url": "https://sft-wick.readthedocs.io",
    "nav_links": [
        {"title": "Start here", "url": "quickstart"},
        {"title": "User guide", "url": "user_guide/index"},
        {"title": "Examples", "url": "examples/index"},
        {"title": "Reference", "url": "api/index"},
        {"title": "Verification", "url": "verification/index"},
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

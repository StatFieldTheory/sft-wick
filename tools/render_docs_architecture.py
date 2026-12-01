"""Regenerate the standalone documentation diagram with Archify 2.17."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


DIAGRAM_DIR = Path(__file__).resolve().parents[1] / "docs" / "_static" / "architecture"

# The stock mobile toolbar retains the desktop offsets and right-aligns one
# row. Clear those offsets and anchor the menus below the wrapped toolbar.
MOBILE_TOOLBAR = """<style id="sft-wick-mobile-toolbar">
  @media (max-width: 720px) {
    .toolbar {
      inset: auto;
      flex-wrap: wrap;
    }
    .toolbar .preset-wrap,
    .toolbar .export-wrap {
      position: static;
    }
    .toolbar .preset-menu,
    .toolbar .export-menu {
      position: absolute;
      inset: calc(100% + 0.5rem) 0 auto;
    }
    html[data-present="true"]:not([data-embed="true"]) body {
      display: flex;
      flex-direction: column;
    }
    html[data-present="true"]:not([data-embed="true"]) .toolbar {
      position: relative;
      inset: auto;
      flex: none;
      margin: 0 0 0.5rem auto;
    }
    html[data-present="true"]:not([data-embed="true"]) .container {
      flex: 1;
      min-height: 0;
      height: auto;
    }
    html[data-present="true"]:not([data-embed="true"]) .header {
      padding-top: 0;
    }
  }
</style>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archify_dir", type=Path, help="Archify installation directory")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="sft-wick-archify-") as workdir:
        archify = Path(workdir) / "archify"
        shutil.copytree(
            args.archify_dir,
            archify,
            ignore=shutil.ignore_patterns(".git", "node_modules"),
        )
        template = archify / "assets" / "template.html"
        source = template.read_text(encoding="utf-8")
        if source.count("</head>") != 1:
            parser.error(f"expected a single closing head tag in {template}")
        template.write_text(
            source.replace("</head>", MOBILE_TOOLBAR + "</head>"), encoding="utf-8"
        )

        return subprocess.run(
            [
                "node",
                str(archify / "bin" / "archify.mjs"),
                "deliver",
                "architecture",
                str(DIAGRAM_DIR / "architecture.json"),
                str(DIAGRAM_DIR / "architecture.html"),
                "--quality",
                "showcase",
                "--json",
            ],
            env={**os.environ, "ARCHIFY_UPDATE_CHECK_DISABLED": "1"},
            check=False,
        ).returncode


if __name__ == "__main__":
    raise SystemExit(main())

"""Regenerate the standalone documentation diagram with Archify 2.17."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


DIAGRAM_DIR = Path(__file__).resolve().parents[1] / "docs" / "_static" / "architecture"

# Keep the mobile toolbar and zoom dock in flow, and leave the fitted canvas
# available for normal page scrolling until the reader zooms in.
RESPONSIVE_STYLE = """<style id="sft-wick-responsive-viewer">
  .sft-wick-viewer { display: flow-root; }
  html[data-sft-wick-opening] .sft-wick-viewer { opacity: 0; pointer-events: none; }
  .diagram-container.is-pannable { touch-action: none; }
  @media screen and (min-width: 1024px) {
    html:not([data-embed="true"]) {
      scrollbar-gutter: stable;
      overflow-y: scroll;
    }
  }
  html[data-present="true"]:not([data-embed="true"]) body {
    height: auto;
    overflow: visible;
  }
  @media (max-width: 1023px) {
    html:not([data-embed="true"]):not([data-present="true"]) .diagram-container {
      padding-bottom: 0.75rem;
    }
    html:not([data-embed="true"]):not([data-present="true"]) .diagram-container > svg {
      width: min(100%, var(--sft-wick-svg-fit-width, 100%));
      min-width: 0;
      margin-inline: auto;
    }
    html:not([data-embed="true"]):not([data-present="true"]) .diagram-nav {
      position: relative;
      inset: auto;
      width: fit-content;
      max-width: 100%;
      flex-wrap: wrap;
      justify-content: flex-end;
      margin: 0.75rem 0 0 auto;
    }
  }
  @media (max-width: 440px) {
    html:not([data-embed="true"]):not([data-present="true"]) .diagram-nav {
      display: grid;
      width: 100%;
      grid-template-columns: repeat(auto-fit, minmax(min(100%, 4.35rem), 1fr));
    }
  }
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
    html[data-present="true"]:not([data-embed="true"]) .sft-wick-viewer {
      display: flex;
      flex-direction: column;
      height: calc(100dvh - 1rem);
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


OPENING_BOOTSTRAP = """<script>
(() => {
  const root = document.documentElement;
  if (!matchMedia('screen and (min-width: 1024px)').matches ||
      root.dataset.present === 'true' || root.dataset.embed === 'true') return;
  root.setAttribute('data-sft-wick-opening', '');
  const ready = 'sft-wick-viewer-ready';
  function reveal() {
    clearTimeout(fallback);
    document.removeEventListener(ready, reveal);
    document.querySelector('.sft-wick-viewer')?.removeAttribute('inert');
    root.removeAttribute('data-sft-wick-opening');
  }
  const fallback = setTimeout(reveal, 1500);
  document.addEventListener(ready, reveal);
})();
</script>
"""

VIEWER_START = """  <div class="sft-wick-viewer">
  <script>
    if (document.documentElement.hasAttribute('data-sft-wick-opening')) {
      document.currentScript.parentElement.inert = true;
    }
  </script>
"""

VIEWER_FONTS_READY = """    // WebKit can hold document.fonts.ready until async page scripts finish.
    // Wait only for the bundled font subsets used by the viewer.
    Archify.viewerFontsReady = document.fonts
      ? document.fonts.load('600 16px "JetBrains Mono"',
          document.querySelector('.sft-wick-viewer').textContent).catch(function () {})
      : Promise.resolve();
"""

REVEAL_WHEN_READY = """<script>
(() => {
  if (!document.documentElement.hasAttribute('data-sft-wick-opening')) return;
  const reveal = () => document.dispatchEvent(new Event('sft-wick-viewer-ready'));
  Promise.all([Archify.readerLayout.whenStable(), Archify.viewerChromeLayout.whenStable()])
    .then(reveal, reveal);
})();
</script>
"""


NARROW_FIT = """      function flowHeight(element) {
        if (!visible(element)) return 0;
        var position = window.getComputedStyle(element).position;
        return position === 'absolute' || position === 'fixed' ? 0 : outerHeight(element);
      }
      function fitNarrowReader() {
        if (!shell || !svg || window.innerWidth >= MIN_DESKTOP_WIDTH ||
            html.getAttribute('data-embed') === 'true' ||
            html.getAttribute('data-present') === 'true' || window.matchMedia('print').matches) {
          html.style.removeProperty('--sft-wick-svg-fit-width');
          return;
        }
        var chrome = chromeMetrics();
        var fixed = chrome.bodyY + chrome.diagramY + SAFE_BOTTOM_GAP + outerHeight(header) +
          outerHeight(guided) + outerHeight(cards) + flowHeight(toolbar) + flowHeight(nav);
        // The viewport can scroll on a short screen with large viewer controls.
        var svgHeight = Math.max(120, window.innerHeight - fixed);
        html.style.setProperty('--sft-wick-svg-fit-width', Math.floor(svgHeight * ratio) + 'px');
      }
"""


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"unexpected Archify 2.17 template around {old.strip()!r}")
    return source.replace(old, new, 1)


def customize_template(source: str, flyout: str) -> str:
    source = replace_once(
        source, "</head>", RESPONSIVE_STYLE + OPENING_BOOTSTRAP + "</head>"
    )
    toolbar = "  <!-- Toolbar: theme, live visual style, trace motion, presentation stage, and export."
    source = replace_once(source, toolbar, VIEWER_START + toolbar)
    runtime = "  <script>\n    var Archify = {};"
    source = replace_once(
        source, runtime, "  </div>\n\n" + runtime + "\n" + VIEWER_FONTS_READY
    )
    source = replace_once(
        source, "</body>", REVEAL_WHEN_READY + f"<script>\n{flyout}</script>\n</body>"
    )
    cards = "      var cards = shell && shell.querySelector('.cards');\n"
    source = replace_once(
        source,
        cards,
        cards + "      var toolbar = document.querySelector('.toolbar');\n"
        "      var nav = diagram && diagram.querySelector('.diagram-nav');\n",
    )
    # Keep the authored shape and desktop width calculation. Narrow readers use
    # the same transform camera as desktops, with no separate 720 px scroller.
    source = replace_once(
        source, "        diagram.setAttribute('data-wide-diagram', 'true');\n", ""
    )
    source = replace_once(
        source,
        "      function measure() {\n        frame = 0;\n        if (!eligible()) {\n          clear();\n",
        NARROW_FIT
        + "      function measure() {\n        frame = 0;\n        fitNarrowReader();\n"
        "        if (!eligible()) {\n          clear();\n",
    )
    source = replace_once(
        source,
        "[header, guided, cards].forEach",
        "[header, guided, cards, toolbar, nav].forEach",
    )
    source = replace_once(
        source,
        "      var fontsReady = document.fonts && document.fonts.ready\n"
        "        ? document.fonts.ready.catch(function () {})\n"
        "        : Promise.resolve();\n"
        "      return fontsReady.then(function () {",
        "      return Archify.viewerFontsReady.then(function () {",
    )
    for layout_callback in ("schedule", "reprobe"):
        source = replace_once(
            source,
            f"if (document.fonts && document.fonts.ready) document.fonts.ready"
            f".then({layout_callback}).catch(function () {{}});",
            f"Archify.viewerFontsReady.then({layout_callback});",
        )
    source = replace_once(
        source,
        "if (document.fonts && document.fonts.ready) document.fonts.ready.then(layoutLegendBridge);",
        "Archify.viewerFontsReady.then(layoutLegendBridge);",
    )
    # The footer is outside the viewer. Use the viewer's height and available
    # width in both the sizing pass and its overflow check.
    source = replace_once(
        source,
        "          var overflow = Math.max(\n"
        "            document.documentElement.scrollHeight,\n"
        "            document.body.scrollHeight\n"
        "          ) - window.innerHeight;",
        "          var overflow = shell.getBoundingClientRect().height +\n"
        "            chromeMetrics().bodyY - window.innerHeight;",
    )
    source = replace_once(
        source,
        "        var viewportCap = Math.max(0, window.innerWidth - chrome.bodyX);",
        "        var viewportCap = shell.parentElement.clientWidth;",
    )
    source = replace_once(
        source,
        "          bodyX: number(bodyStyle.paddingLeft) + number(bodyStyle.paddingRight),\n",
        "",
    )
    source = replace_once(
        source,
        "          Math.ceil(document.documentElement.scrollWidth),\n"
        "          Math.ceil(document.documentElement.scrollHeight),\n"
        "          Math.ceil(document.body.scrollWidth),\n"
        "          Math.ceil(document.body.scrollHeight),\n",
        "          shell ? shell.parentElement.clientWidth : 0,\n",
    )
    return replace_once(
        source,
        "        if (window.innerWidth > 720) return frameDesktop(ids, options);",
        "        if (window.innerWidth > 720 || !container.hasAttribute('data-wide-diagram')) {\n"
        "          return frameDesktop(ids, options);\n"
        "        }",
    )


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
        flyout = (DIAGRAM_DIR.parent / "rtd-flyout.js").read_text(encoding="utf-8")
        try:
            customized = customize_template(source, flyout)
        except ValueError as error:
            parser.error(str(error))
        template.write_text(customized, encoding="utf-8")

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

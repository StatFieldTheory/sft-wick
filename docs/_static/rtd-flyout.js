// Keep the native Read the Docs version menu in the page's layout.
(() => {
  if (!document.head.querySelector('meta[name="readthedocs-project-slug"]')) return;

  const tag = "readthedocs-flyout";

  async function attach(flyout) {
    await customElements.whenDefined(tag);
    await flyout.updateComplete;
    const shadow = flyout.shadowRoot;
    const header = shadow?.querySelector(".container > header");
    const panel = shadow?.querySelector(".container > main");
    if (!header || !panel || shadow.querySelector("style[data-sft-wick-flyout]")) return;

    // Addons exposes palette and font variables, but its floating layout lives
    // inside the shadow tree.
    const style = document.createElement("style");
    style.dataset.sftWickFlyout = "";
    style.textContent = `
      :host {
        display: block;
        inline-size: fit-content;
        max-inline-size: calc(100% - 1rem);
        margin: 0.75rem auto;
      }
      :host > .container {
        box-sizing: border-box;
        position: static;
        max-inline-size: 100%;
        max-block-size: none;
        overflow: visible;
        overflow-wrap: anywhere;
      }
      :host > .container > header {
        position: static;
      }
      :host > .container > header:focus-visible {
        outline: 2px solid currentColor;
        outline-offset: 2px;
      }
      @media print {
        :host { display: none; }
      }
    `;
    shadow.append(style);

    // Addons currently uses a header with a click handler as its disclosure.
    // Keep native buttons intact when Addons provides its own keyboard UI.
    const nativeToggle = header.querySelector("button") || header;
    if (nativeToggle === header && !header.hasAttribute("role")) {
      header.setAttribute("role", "button");
      header.tabIndex = 0;
      header.setAttribute("aria-label", "Documentation version menu");
      header.addEventListener("keydown", event => {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        event.stopPropagation();
        if (!event.repeat) header.click();
      });
    }
    panel.id ||= "sft-wick-version-menu";
    nativeToggle.setAttribute("aria-controls", panel.id);
    shadow.addEventListener("keydown", event => {
      if (event.defaultPrevented || event.key !== "Escape" || panel.classList.contains("closed")) return;
      event.preventDefault();
      event.stopPropagation();
      nativeToggle.click();
      nativeToggle.focus({preventScroll: true});
    });
    function syncExpanded() {
      const expanded = !panel.classList.contains("closed");
      const wasExpanded = nativeToggle.getAttribute("aria-expanded");
      nativeToggle.setAttribute("aria-expanded", String(expanded));
      if (expanded && wasExpanded === "false") {
        flyout.scrollIntoView({block: "nearest", behavior: "instant"});
      }
    }
    syncExpanded();
    new MutationObserver(syncExpanded).observe(panel, {
      attributes: true,
      attributeFilter: ["class"],
    });
  }

  function findAndAttach() {
    const flyout = document.querySelector(tag);
    if (!flyout) return false;
    attach(flyout).catch(error => {
      console.warn("Could not place the Read the Docs version menu.", error);
    });
    return true;
  }

  if (findAndAttach()) return;
  const observer = new MutationObserver(() => {
    if (findAndAttach()) observer.disconnect();
  });
  observer.observe(document.body, {childList: true, subtree: true});
})();

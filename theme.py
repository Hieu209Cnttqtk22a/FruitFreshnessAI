"""Design system for the FruitFreshnessAI research console.

Contains the page catalogue, icon set, global stylesheet and the tiny client
script that powers navigation, the light/dark switch and KPI count-up.
Everything is local: no external fonts, images or animation libraries.
"""

import json

APP_TITLE = "FruitFreshnessAI"
APP_TAGLINE = "Fruit Quality Intelligence"
APP_SUBTITLE = "AI-powered fruit quality intelligence"

PAGE_META = [
    {
        "id": "dashboard",
        "label": "Dashboard",
        "title": "Research Dashboard",
        "eyebrow": "Overview",
        "context": "Verified model metrics, dataset facts and deployment health at a glance.",
    },
    {
        "id": "classification",
        "label": "Fruit Classification",
        "title": "Classification Studio",
        "eyebrow": "Analyze",
        "context": "Upload one fruit image and run a real inference with the selected model.",
    },
    {
        "id": "comparison",
        "label": "Model Comparison",
        "title": "Benchmark Laboratory",
        "eyebrow": "Benchmark",
        "context": "Three trained models, identical test metrics and the same uploaded image.",
    },
    {
        "id": "training",
        "label": "Training Analytics",
        "title": "Training Analytics",
        "eyebrow": "Research",
        "context": "Epoch-level curves, checkpoint selection and dataset evidence from the 50-epoch run.",
    },
    {
        "id": "architecture",
        "label": "Architecture & Methodology",
        "title": "Architecture & Methodology",
        "eyebrow": "Method",
        "context": "Pipeline, preprocessing and training configuration reflected from the verified source.",
    },
    {
        "id": "testing",
        "label": "Testing & History",
        "title": "Testing & History",
        "eyebrow": "Evaluate",
        "context": "Label test images, inspect the local analysis log and export the session CSV.",
    },
]

# Inner markup of a consistent 24px stroke icon set (Lucide-style geometry).
ICONS = {
    "dashboard": '<rect x="3" y="3" width="7" height="9" rx="1.6"/><rect x="14" y="3" width="7" height="5" rx="1.6"/><rect x="14" y="12" width="7" height="9" rx="1.6"/><rect x="3" y="16" width="7" height="5" rx="1.6"/>',
    "scan": '<path d="M3 8V5.5A2.5 2.5 0 0 1 5.5 3H8"/><path d="M16 3h2.5A2.5 2.5 0 0 1 21 5.5V8"/><path d="M21 16v2.5a2.5 2.5 0 0 1-2.5 2.5H16"/><path d="M8 21H5.5A2.5 2.5 0 0 1 3 18.5V16"/><path d="M7 12h10"/><circle cx="12" cy="12" r="2.6"/>',
    "compare": '<path d="M4 20V10"/><path d="M10 20V4"/><path d="M16 20v-6"/><path d="M22 20H2"/><path d="M16 14l3-6 3 6"/>',
    "analytics": '<path d="M3 17l6-6 4 4 8-9"/><path d="M15 6h6v6"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 13l9 5 9-5"/><path d="M3 17.5l9 5 9-5"/>',
    "history": '<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/><path d="M12 7v5l3.5 2"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="M4.9 4.9l1.4 1.4"/><path d="M17.7 17.7l1.4 1.4"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="M4.9 19.1l1.4-1.4"/><path d="M17.7 6.3l1.4-1.4"/>',
    "moon": '<path d="M21 12.8A8.5 8.5 0 1 1 11.2 3a6.6 6.6 0 0 0 9.8 9.8z"/>',
    "menu": '<path d="M4 6h16"/><path d="M4 12h16"/><path d="M4 18h16"/>',
    "close": '<path d="M6 6l12 12"/><path d="M18 6L6 18"/>',
    "upload": '<path d="M12 16V4"/><path d="M7 9l5-5 5 5"/><path d="M4 16v2.5A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5V16"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2.5"/><circle cx="9" cy="10" r="1.8"/><path d="M21 15l-5-5-9 9"/>',
    "trash": '<path d="M4 7h16"/><path d="M9 7V5a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/><path d="M6 7l1 13h10l1-13"/><path d="M10 11v5"/><path d="M14 11v5"/>',
    "download": '<path d="M12 4v12"/><path d="M7 11l5 5 5-5"/><path d="M4 16v2.5A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5V16"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/>',
    "refresh": '<path d="M20 11a8 8 0 1 0-2.3 6.5"/><path d="M20 4v7h-7"/>',
    "check": '<path d="M4 12.5l5 5L20 6.5"/>',
    "x": '<path d="M6 6l12 12"/><path d="M18 6L6 18"/>',
    "alert": '<path d="M12 3l10 18H2L12 3z"/><path d="M12 9v5"/><circle cx="12" cy="17.4" r=".9" fill="currentColor" stroke="none"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><circle cx="12" cy="7.8" r=".9" fill="currentColor" stroke="none"/>',
    "cpu": '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9.5" y="9.5" width="5" height="5" rx="1"/><path d="M9 2v2.5M15 2v2.5M9 19.5V22M15 19.5V22M2 9h2.5M2 15h2.5M19.5 9H22M19.5 15H22"/>',
    "database": '<ellipse cx="12" cy="5.5" rx="8" ry="3"/><path d="M4 5.5V18.5c0 1.7 3.6 3 8 3s8-1.3 8-3V5.5"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.4" fill="currentColor" stroke="none"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.5 2"/>',
    "zap": '<path d="M13 2L4 14h6l-1 8 9-12h-6l1-8z"/>',
    "leaf": '<path d="M20 4C11 4 5 9 5 17c0 2 .8 3.5 2 4 1-7 6-11 13-13-6 3-10 7-11 14"/>',
    "arrow-right": '<path d="M4 12h16"/><path d="M14 6l6 6-6 6"/>',
    "external": '<path d="M14 4h6v6"/><path d="M20 4l-9 9"/><path d="M19 15v4a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h4"/>',
    "flask": '<path d="M9 3h6"/><path d="M10 3v6l-5.5 9.2A1.8 1.8 0 0 0 6 21h12a1.8 1.8 0 0 0 1.5-2.8L14 9V3"/><path d="M7.5 15h9"/>',
    "shield": '<path d="M12 3l8 3v6c0 4.5-3.2 7.8-8 9-4.8-1.2-8-4.5-8-9V6l8-3z"/><path d="M9 12l2 2 4-4"/>',
    "pin": '<path d="M9 3h6"/><path d="M10 3l-1 7-3 3h12l-3-3-1-7"/><path d="M12 13v8"/>',
    "chevron": '<path d="M9 6l6 6-6 6"/>',
    "sparkles": '<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3z"/><path d="M19 15l.9 2.1L22 18l-2.1.9L19 21l-.9-2.1L16 18l2.1-.9L19 15z"/>',
}


def icon(name: str, size: int = 18, cls: str = "") -> str:
    body = ICONS.get(name, ICONS["info"])
    return (
        f'<svg class="ff-icon {cls}" width="{size}" height="{size}" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{body}</svg>'
    )


def brand_mark(size: int = 42) -> str:
    return f'''<svg class="ff-brand-mark" width="{size}" height="{size}" viewBox="0 0 48 48" role="img" aria-label="FruitFreshnessAI logo">
  <defs>
    <linearGradient id="ffBrandGrad" x1="6" y1="42" x2="42" y2="6" gradientUnits="userSpaceOnUse">
      <stop offset="0" stop-color="#10b981"/>
      <stop offset=".55" stop-color="#22d3ee"/>
      <stop offset="1" stop-color="#f97316"/>
    </linearGradient>
  </defs>
  <rect x="1.5" y="1.5" width="45" height="45" rx="13" fill="url(#ffBrandGrad)" opacity=".16"/>
  <rect x="1.5" y="1.5" width="45" height="45" rx="13" fill="none" stroke="url(#ffBrandGrad)" stroke-width="1.4" opacity=".55"/>
  <path d="M31.5 13.5c-8.2.5-13 4-13.4 12.4 0 2 .8 3.6 2 4.2.7-5.5 4.4-9.1 11.4-11.1-5.3 2.6-8.7 6.2-9.8 12.3 4.7.3 8.2-1.5 10.4-5 2.2-3.5 2.5-8 1.6-12.4z" fill="url(#ffBrandGrad)"/>
  <circle cx="18.2" cy="33.2" r="2.1" fill="#22d3ee"/>
  <circle cx="33.6" cy="28.6" r="1.5" fill="#f97316"/>
  <path d="M18.2 33.2l5.6-3.6 6.4-1.4" stroke="#22d3ee" stroke-width="1.3" fill="none" opacity=".8"/>
</svg>'''


_HEAD_JS_TEMPLATE = r"""
<script>
(function () {
  "use strict";
  var PAGES = __PAGE_META__;
  var THEME_KEY = "ff-theme";
  var PIN_KEY = "ff-sidebar-pinned";

  function storedTheme() {
    try { return localStorage.getItem(THEME_KEY); } catch (e) { return null; }
  }
  var initialTheme = storedTheme() === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-ff-theme", initialTheme);

  function theme() {
    return document.documentElement.getAttribute("data-ff-theme") || "dark";
  }

  function applyTheme(value) {
    var next = value === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-ff-theme", next);
    try { localStorage.setItem(THEME_KEY, next); } catch (e) {}
    if (document.body) {
      document.body.classList.toggle("dark", next === "dark");
    }
    document.querySelectorAll('[data-ff-action="toggle-theme"]').forEach(function (btn) {
      btn.setAttribute("aria-label", next === "dark" ? "Switch to light mode" : "Switch to dark mode");
      btn.setAttribute("aria-pressed", next === "light" ? "true" : "false");
    });
  }

  function tabButtons() {
    var root = document.getElementById("ff-tabs");
    if (!root) return [];
    var tabs = Array.prototype.slice.call(root.querySelectorAll('[role="tab"]'));
    if (tabs.length) return tabs;
    var container = root.querySelector(".tab-container");
    return container ? Array.prototype.slice.call(container.querySelectorAll("button")) : [];
  }

  function setNavOpen(isOpen) {
    document.body.classList.toggle("ff-nav-open", !!isOpen);
    document.querySelectorAll('[data-ff-action="toggle-sidebar"]').forEach(function (btn) {
      btn.setAttribute("aria-expanded", isOpen ? "true" : "false");
    });
  }

  function isPinned() {
    return document.body.classList.contains("ff-sidebar-pinned");
  }

  function syncPinButtons(pinned) {
    document.querySelectorAll('[data-ff-action="toggle-pin"]').forEach(function (btn) {
      btn.classList.toggle("is-pinned", !!pinned);
      btn.setAttribute("aria-pressed", pinned ? "true" : "false");
      btn.setAttribute("aria-label", pinned ? "Unpin sidebar" : "Pin sidebar");
      btn.setAttribute("title", pinned ? "Unpin sidebar" : "Pin sidebar");
    });
  }

  function setPinned(value, persist) {
    var allow = window.innerWidth > 1024;
    var next = !!value && allow;
    document.body.classList.toggle("ff-sidebar-pinned", next);
    setNavOpen(false);
    syncPinButtons(next);
    if (persist) {
      try { localStorage.setItem(PIN_KEY, next ? "1" : "0"); } catch (e) {}
    }
  }

  function goToPage(index) {
    var buttons = tabButtons();
    if (buttons[index]) buttons[index].click();
    setNavOpen(false);
  }

  function activeTabIndex(buttons) {
    for (var i = 0; i < buttons.length; i++) {
      if (buttons[i].getAttribute("aria-selected") === "true") return i;
      if (buttons[i].classList && buttons[i].classList.contains("active")) return i;
    }
    return 0;
  }

  function syncPageChrome() {
    var buttons = tabButtons();
    if (!buttons.length) return;
    var index = activeTabIndex(buttons);
    var meta = PAGES[index] || PAGES[0];
    document.querySelectorAll("[data-ff-page-title]").forEach(function (el) { el.textContent = meta.title; });
    document.querySelectorAll("[data-ff-page-eyebrow]").forEach(function (el) { el.textContent = meta.eyebrow; });
    document.querySelectorAll("[data-ff-page-context]").forEach(function (el) { el.textContent = meta.context; });
    document.querySelectorAll("[data-ff-page-label]").forEach(function (el) { el.textContent = meta.label; });
    document.querySelectorAll(".ff-topbar-cta").forEach(function (el) {
      el.style.display = meta.id === "classification" ? "none" : "inline-flex";
    });
    document.title = meta.title + " · FruitFreshnessAI";
    document.querySelectorAll("[data-ff-nav]").forEach(function (item) {
      var isActive = Number(item.getAttribute("data-ff-nav")) === index;
      item.classList.toggle("is-active", isActive);
      if (isActive) item.setAttribute("aria-current", "page");
      else item.removeAttribute("aria-current");
    });
  }

  var navObserver = null;
  function watchTabs() {
    if (navObserver) return;
    var root = document.getElementById("ff-tabs");
    if (!root) return;
    navObserver = new MutationObserver(function () { syncPageChrome(); });
    navObserver.observe(root, { subtree: true, attributes: true, attributeFilter: ["aria-selected", "class"] });
    syncPageChrome();
  }

  function setCountText(el, value, decimals, prefix, suffix) {
    var text = value.toLocaleString("en-US", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals
    });
    el.textContent = prefix + text + suffix;
  }

  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function animateCount(el) {
    if (el.dataset.ffDone === "1") return;
    var target = parseFloat(el.getAttribute("data-ff-count"));
    if (!isFinite(target)) return;
    el.dataset.ffDone = "1";
    var decimals = parseInt(el.getAttribute("data-ff-decimals") || "0", 10);
    var prefix = el.getAttribute("data-ff-prefix") || "";
    var suffix = el.getAttribute("data-ff-suffix") || "";
    if (reduceMotion) { setCountText(el, target, decimals, prefix, suffix); return; }
    var start = null;
    var duration = 950;
    function frame(now) {
      if (start === null) start = now;
      var progress = Math.min(1, (now - start) / duration);
      var eased = 1 - Math.pow(1 - progress, 3);
      setCountText(el, target * eased, decimals, prefix, suffix);
      if (progress < 1) requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }

  function processAdded(root) {
    if (!root || !root.querySelectorAll) return;
    root.querySelectorAll("[data-ff-count]").forEach(animateCount);
    if (root.matches && root.matches("[data-ff-count]")) animateCount(root);
  }

  var pending = false;
  var bodyObserver = new MutationObserver(function (mutations) {
    if (pending) return;
    pending = true;
    requestAnimationFrame(function () {
      pending = false;
      for (var i = 0; i < mutations.length; i++) {
        mutations[i].addedNodes.forEach(function (node) {
          if (node.nodeType === 1) processAdded(node);
        });
      }
      watchTabs();
      syncPageChrome();
    });
  });

  document.addEventListener("click", function (event) {
    var nav = event.target.closest("[data-ff-nav]");
    if (nav) {
      event.preventDefault();
      goToPage(Number(nav.getAttribute("data-ff-nav")) || 0);
      return;
    }
    var action = event.target.closest("[data-ff-action]");
    if (action) {
      var name = action.getAttribute("data-ff-action");
      if (name === "toggle-theme") {
        event.preventDefault();
        applyTheme(theme() === "dark" ? "light" : "dark");
      } else if (name === "toggle-sidebar") {
        event.preventDefault();
        if (window.innerWidth <= 1024) {
          setNavOpen(!document.body.classList.contains("ff-nav-open"));
        } else if (isPinned()) {
          setPinned(false, true);
        } else {
          setNavOpen(!document.body.classList.contains("ff-nav-open"));
        }
      } else if (name === "toggle-pin") {
        event.preventDefault();
        setPinned(!isPinned(), true);
      } else if (name === "close-nav") {
        setNavOpen(false);
      }
      return;
    }
    setTimeout(syncPageChrome, 60);
  }, true);

  document.addEventListener("keyup", function () { setTimeout(syncPageChrome, 60); }, true);
  window.addEventListener("resize", function () {
    if (window.innerWidth > 1024) {
      setNavOpen(false);
      var stored = false;
      try { stored = localStorage.getItem(PIN_KEY) === "1"; } catch (e) {}
      setPinned(stored, false);
    } else {
      setNavOpen(false);
      setPinned(false, false);
    }
  });

  function boot() {
    applyTheme(theme());
    try {
      var pinned = localStorage.getItem(PIN_KEY) === "1" && window.innerWidth > 1024;
      setPinned(pinned, false);
    } catch (e) {
      setPinned(false, false);
    }
    setNavOpen(false);
    watchTabs();
    document.querySelectorAll("[data-ff-count]").forEach(animateCount);
    bodyObserver.observe(document.body, { childList: true, subtree: true });
    setTimeout(syncPageChrome, 250);
    setTimeout(syncPageChrome, 900);
    setTimeout(function () { setPinned(isPinned(), false); }, 700);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
</script>
"""


def head_js() -> str:
    meta = [
        {"id": page["id"], "label": page["label"], "title": page["title"],
         "eyebrow": page["eyebrow"], "context": page["context"]}
        for page in PAGE_META
    ]
    return _HEAD_JS_TEMPLATE.replace("__PAGE_META__", json.dumps(meta))


APP_CSS = r"""
/* ============================================================
   FruitFreshnessAI - Premium AgriTech Research Console
   Design tokens, dark/light palettes and component styles.
   ============================================================ */

:root {
  --ff-font: "Inter", "Segoe UI Variable Text", "Segoe UI", system-ui, -apple-system, sans-serif;
  --ff-mono: "Cascadia Code", "JetBrains Mono", Consolas, "SFMono-Regular", monospace;
  --ff-radius-xl: 22px;
  --ff-radius-lg: 18px;
  --ff-radius-md: 14px;
  --ff-radius-sm: 10px;
  --ff-t: 180ms cubic-bezier(.2,.7,.3,1);
  --ff-ease: cubic-bezier(.22,.8,.26,1);
}

html[data-ff-theme="dark"],
html[data-ff-theme="dark"] body {
  color-scheme: dark;
  --ff-bg: #060b13;
  --ff-bg-soft: #081120;
  --ff-surface: rgba(12, 24, 39, .78);
  --ff-surface-solid: #0c1827;
  --ff-surface-2: #101f31;
  --ff-surface-3: #15283c;
  --ff-text: #e9f2fb;
  --ff-text-2: #a9bdd3;
  --ff-muted: #7e93aa;
  --ff-border: rgba(146, 190, 236, .13);
  --ff-border-strong: rgba(146, 190, 236, .26);
  --ff-emerald: #34d399;
  --ff-emerald-deep: #059669;
  --ff-teal: #2dd4bf;
  --ff-cyan: #22d3ee;
  --ff-orange: #fb923c;
  --ff-orange-strong: #f97316;
  --ff-lime: #a3e635;
  --ff-coral: #fb7185;
  --ff-red: #f43f5e;
  --ff-violet: #a78bfa;
  --ff-amber: #fbbf24;
  --ff-glow: rgba(52, 211, 153, .22);
  --ff-shadow: 0 18px 40px rgba(0, 0, 0, .34);
  --ff-shadow-soft: 0 10px 24px rgba(0, 0, 0, .22);
  --ff-hero-glow-1: rgba(16, 185, 129, .20);
  --ff-hero-glow-2: rgba(34, 211, 238, .14);
  --ff-hero-glow-3: rgba(249, 115, 22, .12);
  --ff-scan: rgba(34, 211, 238, .85);
  --ff-code-bg: rgba(4, 10, 18, .6);
}

html[data-ff-theme="light"],
html[data-ff-theme="light"] body {
  color-scheme: light;
  --ff-bg: #f1f5ef;
  --ff-bg-soft: #e8efe6;
  --ff-surface: rgba(255, 255, 255, .88);
  --ff-surface-solid: #ffffff;
  --ff-surface-2: #f3f7f1;
  --ff-surface-3: #e9f1e7;
  --ff-text: #10201a;
  --ff-text-2: #40584b;
  --ff-muted: #607a6c;
  --ff-border: rgba(21, 72, 48, .13);
  --ff-border-strong: rgba(21, 72, 48, .24);
  --ff-emerald: #0b9e6e;
  --ff-emerald-deep: #067a54;
  --ff-teal: #0d9488;
  --ff-cyan: #0891b2;
  --ff-orange: #ea7317;
  --ff-orange-strong: #ea580c;
  --ff-lime: #4d7c0f;
  --ff-coral: #e11d48;
  --ff-red: #dc2626;
  --ff-violet: #7c3aed;
  --ff-amber: #b45309;
  --ff-glow: rgba(11, 158, 110, .16);
  --ff-shadow: 0 18px 40px rgba(24, 61, 42, .10);
  --ff-shadow-soft: 0 10px 24px rgba(24, 61, 42, .07);
  --ff-hero-glow-1: rgba(16, 185, 129, .16);
  --ff-hero-glow-2: rgba(8, 145, 178, .10);
  --ff-hero-glow-3: rgba(234, 115, 23, .12);
  --ff-scan: rgba(8, 145, 178, .85);
  --ff-code-bg: rgba(16, 45, 32, .06);
}

/* Map Gradio theme variables onto our palette (wins over body.dark). */
html[data-ff-theme="dark"] body,
html[data-ff-theme="light"] body {
  --body-background-fill: var(--ff-bg);
  --body-text-color: var(--ff-text);
  --body-text-color-subdued: var(--ff-text-2);
  --background-fill-primary: var(--ff-surface-solid);
  --background-fill-secondary: var(--ff-surface-2);
  --block-background-fill: var(--ff-surface-solid);
  --block-border-color: var(--ff-border);
  --block-border-width: 1px;
  --block-radius: var(--ff-radius-lg);
  --block-shadow: none;
  --block-padding: 14px;
  --block-label-text-color: var(--ff-text-2);
  --input-background-fill: var(--ff-surface-2);
  --input-background-fill-focus: var(--ff-surface-2);
  --input-background-fill-hover: var(--ff-surface-3);
  --input-border-color: var(--ff-border-strong);
  --input-border-color-focus: var(--ff-emerald);
  --input-border-color-hover: var(--ff-border-strong);
  --input-placeholder-color: var(--ff-muted);
  --input-radius: var(--ff-radius-sm);
  --input-shadow: none;
  --input-shadow-focus: 0 0 0 3px var(--ff-glow);
  --button-primary-background-fill: var(--ff-orange-strong);
  --button-primary-background-fill-hover: var(--ff-orange);
  --button-primary-text-color: #190c02;
  --button-primary-text-color-hover: #190c02;
  --button-primary-border-color: transparent;
  --button-primary-border-color-hover: transparent;
  --button-primary-shadow: 0 10px 24px rgba(249, 115, 22, .28);
  --button-primary-shadow-hover: 0 12px 30px rgba(249, 115, 22, .36);
  --button-secondary-background-fill: var(--ff-surface-2);
  --button-secondary-background-fill-hover: var(--ff-surface-3);
  --button-secondary-text-color: var(--ff-text);
  --button-secondary-text-color-hover: var(--ff-text);
  --button-secondary-border-color: var(--ff-border-strong);
  --button-secondary-border-color-hover: var(--ff-emerald);
  --button-secondary-shadow: none;
  --checkbox-background-color-selected: var(--ff-emerald);
  --checkbox-border-color-selected: var(--ff-emerald);
  --checkbox-border-color-focus: var(--ff-emerald);
  --checkbox-label-text-color: var(--ff-text);
  --checkbox-label-text-color-selected: var(--ff-text);
  --slider-color: var(--ff-emerald);
  --loader-color: var(--ff-emerald);
  --link-text-color: var(--ff-teal);
  --link-text-color-hover: var(--ff-cyan);
  --accordion-text-color: var(--ff-text);
  --table-border-color: var(--ff-border);
  --table-even-background-fill: var(--ff-surface-2);
  --table-odd-background-fill: var(--ff-surface-solid);
  --table-text-color: var(--ff-text);
  --table-row-focus: var(--ff-surface-3);
  --panel-background-fill: var(--ff-surface-solid);
  --panel-border-color: var(--ff-border);
  --border-color-primary: var(--ff-border);
  --color-accent: var(--ff-emerald);
  --font: var(--ff-font);
  --font-mono: var(--ff-mono);
  --shadow-drop: var(--ff-shadow-soft);
  --shadow-drop-lg: var(--ff-shadow);
  --layout-gap: 14px;
  --form-gap-width: 12px;
  --error-text-color: var(--ff-coral);
  --error-icon-color: var(--ff-coral);
}

/* ---------- Base ---------- */
html { scroll-behavior: smooth; }

body {
  background:
    radial-gradient(1100px 620px at 82% -8%, var(--ff-hero-glow-2), transparent 60%),
    radial-gradient(900px 640px at -10% 20%, var(--ff-hero-glow-1), transparent 55%),
    radial-gradient(800px 500px at 70% 110%, var(--ff-hero-glow-3), transparent 60%),
    var(--ff-bg) !important;
  color: var(--ff-text);
  font-family: var(--ff-font);
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}

.gradio-container {
  max-width: 100% !important;
  background: transparent !important;
  font-family: var(--ff-font) !important;
  padding: 0 !important;
}
.gradio-container > .main,
.gradio-container .main.fillable {
  max-width: none !important;
  width: 100% !important;
  margin: 0 !important;
  padding: 0 !important;
  background: transparent !important;
}
.gradio-container .main,
.gradio-container .wrap { background: transparent; }
.gradio-container footer { display: none !important; }
.gradio-container .prose { color: var(--ff-text); max-width: none; }
.gradio-container .html-container { color: var(--ff-text); font-family: var(--ff-font); }
.gradio-container .html-container code,
.ff-card code,
.ff-table code {
  background: var(--ff-code-bg);
  border: 1px solid var(--ff-border);
  border-radius: 6px;
  padding: .12em .38em;
  color: var(--ff-teal);
  font-family: var(--ff-mono);
  font-size: .9em;
}
.gradio-container .html-container a { color: var(--ff-teal); }
.gradio-container .prose h1,
.gradio-container .prose h2,
.gradio-container .prose h3,
.gradio-container .prose h4 { color: var(--ff-text); letter-spacing: -.015em; }
.gradio-container .prose p,
.gradio-container .prose li { color: var(--ff-text-2); }
.gradio-container .prose strong { color: var(--ff-text); }
.gradio-container .prose code {
  background: var(--ff-code-bg);
  border: 1px solid var(--ff-border);
  border-radius: 6px;
  padding: .12em .38em;
  color: var(--ff-teal);
  font-family: var(--ff-mono);
  font-size: .9em;
}
.gradio-container .prose table { width: 100%; border-collapse: collapse; }
.gradio-container .prose th,
.gradio-container .prose td {
  border-bottom: 1px solid var(--ff-border);
  padding: 10px 12px;
  font-size: .86rem;
}
.gradio-container .prose th {
  color: var(--ff-muted);
  text-transform: uppercase;
  letter-spacing: .08em;
  font-size: .72rem !important;
}

::selection { background: var(--ff-glow); color: var(--ff-text); }

*:focus-visible {
  outline: 2px solid var(--ff-emerald) !important;
  outline-offset: 2px !important;
}

.ff-icon { flex: 0 0 auto; display: inline-block; vertical-align: -3px; }

/* ---------- Shell ---------- */
#ff-app {
  gap: 0 !important;
  align-items: stretch !important;
  flex-wrap: nowrap !important;
  flex-direction: row !important;
}
#ff-sidebar {
  flex: 0 0 282px !important;
  width: 282px;
  max-width: 282px;
  min-width: 0 !important;
  padding: 0 !important;
  position: fixed;
  left: 0;
  top: 0;
  bottom: 0;
  height: 100vh;
  overflow-y: auto;
  overflow-x: hidden;
  z-index: 60;
  border-right: 1px solid var(--ff-border);
  background: linear-gradient(180deg, rgba(7, 15, 26, .92), rgba(7, 15, 26, .72));
  backdrop-filter: blur(18px) saturate(1.15);
  transform: translateX(-103%);
  transition: transform .26s var(--ff-ease);
  box-shadow: 24px 0 60px rgba(0, 0, 0, .4);
  scrollbar-width: thin;
  scrollbar-color: var(--ff-border-strong) transparent;
}
body.ff-nav-open #ff-sidebar { transform: translateX(0); }
body.ff-sidebar-pinned #ff-sidebar {
  position: fixed;
  transform: none;
  flex: 0 0 282px !important;
  width: 282px;
  max-width: 282px;
  box-shadow: none;
}
body.ff-sidebar-pinned #ff-main { margin-left: 282px; }
html[data-ff-theme="light"] #ff-sidebar {
  background: linear-gradient(180deg, rgba(255, 255, 255, .94), rgba(244, 249, 243, .80));
}
#ff-sidebar::-webkit-scrollbar { width: 5px; }
#ff-sidebar::-webkit-scrollbar-thumb { background: var(--ff-border-strong); border-radius: 5px; }

#ff-main {
  flex: 1 1 0% !important;
  min-width: 0 !important;
  max-width: none !important;
  padding: 84px 0 0 !important;
  background: transparent;
}

.ff-sidebar-inner {
  min-height: 100%;
  display: flex;
  flex-direction: column;
  gap: 18px;
  padding: 22px 16px 18px;
  box-sizing: border-box;
}

.ff-brand { display: flex; align-items: center; gap: 12px; padding: 4px 6px 16px; border-bottom: 1px solid var(--ff-border); }
.ff-brand-text { min-width: 0; display: flex; flex-direction: column; gap: 2px; flex: 1 1 auto; }
.ff-side-head {
  display: flex; align-items: center; justify-content: space-between;
  gap: 10px;
  padding: 0 4px 0 10px;
  min-height: 30px;
}
.ff-side-head .ff-side-label { padding: 0; }
.ff-pin-btn {
  width: 30px; height: 30px;
  display: inline-flex; align-items: center; justify-content: center;
  border-radius: 8px;
  border: 1px solid var(--ff-border);
  background: transparent;
  color: var(--ff-muted);
  cursor: pointer;
  flex: 0 0 auto;
  margin: 0;
  transition: color var(--ff-t), border-color var(--ff-t), background var(--ff-t), transform var(--ff-t);
}
.ff-pin-btn:hover { color: var(--ff-text); border-color: var(--ff-border-strong); background: var(--ff-surface-2); }
.ff-pin-btn:active { transform: scale(.95); }
.ff-pin-btn.is-pinned {
  color: var(--ff-emerald);
  border-color: color-mix(in srgb, var(--ff-emerald) 38%, transparent);
  background: color-mix(in srgb, var(--ff-emerald) 10%, transparent);
}
.ff-brand-name {
  font-size: 1.06rem;
  font-weight: 800;
  letter-spacing: -.02em;
  color: var(--ff-text);
  white-space: nowrap;
}
.ff-brand-name em { font-style: normal; color: var(--ff-emerald); }
.ff-brand-sub {
  font-size: .66rem;
  text-transform: uppercase;
  letter-spacing: .14em;
  color: var(--ff-muted);
  font-weight: 600;
  white-space: nowrap;
}

.ff-side-label {
  font-size: .64rem;
  letter-spacing: .16em;
  text-transform: uppercase;
  color: var(--ff-muted);
  font-weight: 700;
  padding: 0 10px;
}

.ff-nav { display: flex; flex-direction: column; gap: 4px; }
.ff-nav-item {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 10px 12px;
  border-radius: 12px;
  color: var(--ff-text-2) !important;
  text-decoration: none !important;
  font-size: .84rem;
  font-weight: 600;
  line-height: 1.25;
  border: 1px solid transparent;
  transition: background var(--ff-t), color var(--ff-t), border-color var(--ff-t), transform var(--ff-t);
  position: relative;
  min-height: 40px;
  box-sizing: border-box;
}
.ff-nav-item .ff-icon { color: var(--ff-muted); transition: color var(--ff-t); }
.ff-nav-item:hover {
  background: color-mix(in srgb, var(--ff-surface-2) 82%, transparent);
  color: var(--ff-text) !important;
  border-color: var(--ff-border);
  text-decoration: none !important;
}
.ff-nav-item:hover .ff-icon { color: var(--ff-emerald); }
.ff-nav-item.is-active {
  background: linear-gradient(90deg, color-mix(in srgb, var(--ff-emerald) 16%, transparent), color-mix(in srgb, var(--ff-cyan) 7%, transparent));
  border-color: color-mix(in srgb, var(--ff-emerald) 38%, transparent);
  color: var(--ff-text) !important;
  box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--ff-emerald) 12%, transparent), 0 6px 18px rgba(5, 150, 105, .10);
}
.ff-nav-item.is-active::before {
  content: "";
  position: absolute;
  left: -1px;
  top: 9px;
  bottom: 9px;
  width: 3px;
  border-radius: 3px;
  background: linear-gradient(180deg, var(--ff-emerald), var(--ff-cyan));
  box-shadow: 0 0 12px var(--ff-glow);
}
.ff-nav-item.is-active .ff-icon { color: var(--ff-emerald); }
.ff-nav-label { min-width: 0; overflow-wrap: anywhere; }

.ff-side-status {
  margin-top: auto;
  border: 1px solid var(--ff-border);
  background: color-mix(in srgb, var(--ff-surface-2) 55%, transparent);
  border-radius: 14px;
  padding: 12px 12px 10px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.ff-side-status-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: .66rem;
  letter-spacing: .14em;
  text-transform: uppercase;
  color: var(--ff-muted);
  font-weight: 700;
}
.ff-live-dot {
  width: 7px; height: 7px; border-radius: 50%;
  background: var(--ff-emerald);
  box-shadow: 0 0 0 3px color-mix(in srgb, var(--ff-emerald) 18%, transparent);
  animation: ffLive 2.6s ease-in-out infinite;
}
.ff-status-row {
  display: flex; align-items: center; gap: 8px;
  font-size: .76rem; color: var(--ff-text-2); font-weight: 600;
  justify-content: space-between;
}
.ff-status-row > span:first-child { display: flex; align-items: center; gap: 8px; min-width: 0; }
.ff-dot { width: 7px; height: 7px; border-radius: 50%; flex: 0 0 auto; }
.ff-dot--ok { background: var(--ff-emerald); box-shadow: 0 0 8px color-mix(in srgb, var(--ff-emerald) 60%, transparent); }
.ff-dot--bad { background: var(--ff-coral); box-shadow: 0 0 8px color-mix(in srgb, var(--ff-coral) 60%, transparent); }
.ff-dot--idle { background: var(--ff-muted); }
.ff-status-state { font-size: .67rem; color: var(--ff-muted); text-transform: uppercase; letter-spacing: .08em; }
.ff-side-status-foot { font-size: .66rem; color: var(--ff-muted); line-height: 1.45; padding-top: 4px; border-top: 1px dashed var(--ff-border); }

.ff-theme-btn {
  display: flex; align-items: center; gap: 10px;
  width: 100%;
  padding: 10px 12px !important;
  border-radius: 12px !important;
  border: 1px solid var(--ff-border) !important;
  background: transparent !important;
  color: var(--ff-text-2);
  font: inherit; font-size: .8rem; font-weight: 600;
  cursor: pointer;
  transition: background var(--ff-t), border-color var(--ff-t), color var(--ff-t);
}
.ff-theme-btn:hover { background: var(--ff-surface-2); border-color: var(--ff-border-strong); color: var(--ff-text); }
.ff-theme-btn .ff-icon { color: var(--ff-amber); }
html[data-ff-theme="light"] .ff-theme-btn .ff-icon { color: var(--ff-cyan); }
.ff-switch {
  margin-left: auto;
  width: 34px; height: 18px; border-radius: 999px;
  background: color-mix(in srgb, var(--ff-muted) 35%, transparent);
  position: relative;
  transition: background var(--ff-t);
}
.ff-switch::after {
  content: ""; position: absolute; top: 2px; left: 2px;
  width: 14px; height: 14px; border-radius: 50%;
  background: var(--ff-text);
  transition: transform var(--ff-t), background var(--ff-t);
}
html[data-ff-theme="dark"] .ff-switch { background: color-mix(in srgb, var(--ff-emerald) 42%, transparent); }
html[data-ff-theme="dark"] .ff-switch::after { transform: translateX(16px); background: #06131f; }

html[data-ff-theme="dark"] .ff-when-dark { display: inline-block !important; }
html[data-ff-theme="dark"] .ff-when-light { display: none !important; }
html[data-ff-theme="light"] .ff-when-dark { display: none !important; }
html[data-ff-theme="light"] .ff-when-light { display: inline-block !important; }

/* ---------- Top bar ---------- */
.ff-topbar {
  position: fixed;
  top: 0;
  left: 0;
  right: 0;
  z-index: 50;
  display: flex;
  align-items: center;
  gap: 16px;
  padding: 14px 30px;
  border-bottom: 1px solid var(--ff-border);
  background: color-mix(in srgb, var(--ff-bg) 84%, transparent);
  backdrop-filter: blur(16px) saturate(1.2);
}
body.ff-sidebar-pinned .ff-topbar { left: 282px; }
.ff-topbar-context { min-width: 0; display: flex; flex-direction: column; gap: 2px; }
.ff-crumbs {
  display: flex; align-items: center; gap: 7px;
  font-size: .66rem; letter-spacing: .12em; text-transform: uppercase;
  color: var(--ff-muted); font-weight: 700;
}
.ff-crumbs .sep { opacity: .5; }
.ff-topbar-title {
  font-size: 1.02rem; font-weight: 800; letter-spacing: -.015em; color: var(--ff-text);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.ff-topbar-sub { display: none; }
.ff-topbar-actions { margin-left: auto; display: flex; align-items: center; gap: 10px; }

.ff-icon-btn {
  display: inline-flex; align-items: center; justify-content: center;
  width: 38px; height: 38px; border-radius: 11px !important;
  border: 1px solid var(--ff-border) !important;
  background: color-mix(in srgb, var(--ff-surface-2) 55%, transparent) !important;
  color: var(--ff-text-2);
  cursor: pointer;
  transition: background var(--ff-t), color var(--ff-t), border-color var(--ff-t), transform var(--ff-t);
}
.ff-icon-btn:hover { background: var(--ff-surface-3); color: var(--ff-text); border-color: var(--ff-border-strong); }
.ff-icon-btn:active { transform: scale(.96); }
.ff-menu-btn { display: inline-flex; }
body.ff-sidebar-pinned .ff-menu-btn { display: none; }

.ff-status-pill {
  display: inline-flex; align-items: center; gap: 8px;
  border-radius: 999px;
  padding: 7px 12px;
  font-size: .72rem; font-weight: 700; letter-spacing: .02em;
  border: 1px solid var(--ff-border);
  background: color-mix(in srgb, var(--ff-surface-2) 60%, transparent);
  color: var(--ff-text-2);
  white-space: nowrap;
}
.ff-status-pill .ff-dot { width: 7px; height: 7px; }
.ff-status-pill--ok { border-color: color-mix(in srgb, var(--ff-emerald) 35%, transparent); color: var(--ff-emerald); }
.ff-status-pill--warn { border-color: color-mix(in srgb, var(--ff-orange) 40%, transparent); color: var(--ff-orange); }
.ff-status-pill--bad { border-color: color-mix(in srgb, var(--ff-coral) 42%, transparent); color: var(--ff-coral); }

.ff-backdrop {
  position: fixed; inset: 0; z-index: 55;
  background: rgba(2, 7, 12, .55);
  backdrop-filter: blur(3px);
  opacity: 0; pointer-events: none;
  transition: opacity .22s var(--ff-ease);
  display: block;
}
body.ff-nav-open .ff-backdrop { opacity: 1; pointer-events: auto; }
body.ff-sidebar-pinned .ff-backdrop { opacity: 0 !important; pointer-events: none !important; }

/* ---------- Page scaffolding ---------- */
.ff-page {
  max-width: 1380px;
  margin: 0 auto;
  padding: 26px 30px 56px;
  display: flex;
  flex-direction: column;
  gap: 22px;
  box-sizing: border-box;
}
.ff-page-head { display: flex; align-items: flex-end; justify-content: space-between; gap: 18px; flex-wrap: wrap; }
.ff-eyebrow {
  display: inline-flex; align-items: center; gap: 7px;
  font-size: .66rem; font-weight: 800; letter-spacing: .16em; text-transform: uppercase;
  color: var(--ff-emerald);
  margin-bottom: 8px;
}
.ff-eyebrow .ff-icon { color: var(--ff-teal); }
.ff-page-title { font-size: clamp(1.6rem, 2.4vw, 2.1rem); font-weight: 850; letter-spacing: -.03em; margin: 0; line-height: 1.12; }
.ff-page-sub { color: var(--ff-text-2); font-size: .93rem; line-height: 1.6; margin: 8px 0 0; max-width: 720px; }
.ff-page-actions { display: flex; gap: 10px; flex-wrap: wrap; }

.ff-section { display: flex; flex-direction: column; gap: 14px; }
.ff-section-head { display: flex; align-items: flex-end; justify-content: space-between; gap: 14px; flex-wrap: wrap; }
.ff-section-head h2 { font-size: 1.06rem; font-weight: 800; letter-spacing: -.01em; margin: 0; display: flex; align-items: center; gap: 9px; }
.ff-section-head h2 .ff-icon { color: var(--ff-emerald); }
.ff-section-head p { margin: 5px 0 0; color: var(--ff-muted); font-size: .8rem; line-height: 1.5; max-width: 760px; }
.ff-kicker { font-size: .64rem; letter-spacing: .16em; text-transform: uppercase; font-weight: 800; color: var(--ff-muted); }

/* ---------- Surfaces ---------- */
.ff-card {
  position: relative;
  background: linear-gradient(180deg, color-mix(in srgb, var(--ff-surface-solid) 92%, transparent), color-mix(in srgb, var(--ff-surface-solid) 82%, transparent));
  border: 1px solid var(--ff-border);
  border-radius: var(--ff-radius-lg);
  padding: 18px 20px;
  box-shadow: var(--ff-shadow-soft);
  box-sizing: border-box;
  overflow: hidden;
}
.ff-card--pad-lg { padding: 22px 24px; }
.ff-card--glass { backdrop-filter: blur(14px); background: var(--ff-surface); }
.ff-card--grad {
  border: 1px solid transparent;
  background:
    linear-gradient(color-mix(in srgb, var(--ff-surface-solid) 96%, transparent), color-mix(in srgb, var(--ff-surface-solid) 88%, transparent)) padding-box,
    linear-gradient(135deg, color-mix(in srgb, var(--ff-emerald) 55%, transparent), color-mix(in srgb, var(--ff-cyan) 22%, transparent) 46%, color-mix(in srgb, var(--ff-orange) 45%, transparent)) border-box;
}
.ff-grid { display: grid; gap: 14px; }
.ff-grid--2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.ff-grid--3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.ff-grid--kpi { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.ff-grid--wide { grid-template-columns: minmax(0, 1.15fr) minmax(0, .85fr); }
.ff-stack { display: flex; flex-direction: column; gap: 14px; }
.ff-inline { display: flex; align-items: center; gap: 9px; flex-wrap: wrap; }

/* ---------- Buttons ---------- */
.ff-btn {
  display: inline-flex; align-items: center; justify-content: center; gap: 8px;
  border-radius: 12px !important;
  border: 1px solid var(--ff-border-strong) !important;
  background: var(--ff-surface-2) !important;
  color: var(--ff-text) !important;
  font: inherit; font-size: .82rem; font-weight: 700;
  padding: 10px 16px !important;
  cursor: pointer;
  text-decoration: none !important;
  transition: transform var(--ff-t), box-shadow var(--ff-t), background var(--ff-t), border-color var(--ff-t), color var(--ff-t);
  min-height: 40px;
  box-sizing: border-box;
}
.ff-btn:hover { transform: translateY(-1px); border-color: var(--ff-emerald); box-shadow: 0 8px 22px rgba(0, 0, 0, .18); }
.ff-btn:active { transform: translateY(0) scale(.985); }
.ff-btn-primary {
  background: linear-gradient(135deg, var(--ff-orange-strong), var(--ff-orange)) !important;
  border-color: transparent !important;
  color: #1b0d02 !important;
  box-shadow: 0 10px 26px rgba(249, 115, 22, .26) !important;
}
.ff-btn-primary:hover {
  background: linear-gradient(135deg, var(--ff-orange), var(--ff-orange-strong)) !important;
  box-shadow: 0 14px 32px rgba(249, 115, 22, .34) !important;
  border-color: transparent !important;
}
.ff-btn-ghost { background: transparent !important; border-color: var(--ff-border) !important; color: var(--ff-text-2) !important; }
.ff-btn-ghost:hover { color: var(--ff-text) !important; background: var(--ff-surface-2) !important; border-color: var(--ff-border-strong) !important; }
.ff-btn-sm { padding: 7px 12px !important; min-height: 34px; font-size: .76rem; }
.ff-btn-danger { background: color-mix(in srgb, var(--ff-coral) 14%, transparent) !important; border-color: color-mix(in srgb, var(--ff-coral) 40%, transparent) !important; color: var(--ff-coral) !important; }
.ff-btn-danger:hover { background: color-mix(in srgb, var(--ff-coral) 20%, transparent) !important; border-color: var(--ff-coral) !important; }
.ff-btn[disabled] { opacity: .5; cursor: not-allowed; transform: none; }

/* Style native Gradio buttons to match the system. */
.gradio-container button.primary,
.gradio-container .primary > button {
  background: linear-gradient(135deg, var(--ff-orange-strong), var(--ff-orange)) !important;
  border: 1px solid transparent !important;
  color: #1b0d02 !important;
  font-weight: 800 !important;
  border-radius: 12px !important;
  box-shadow: 0 10px 26px rgba(249, 115, 22, .24) !important;
}
.gradio-container button.primary:hover,
.gradio-container .primary > button:hover {
  filter: brightness(1.04);
  box-shadow: 0 14px 32px rgba(249, 115, 22, .32) !important;
}
.gradio-container button.secondary {
  background: var(--ff-surface-2) !important;
  border: 1px solid var(--ff-border-strong) !important;
  color: var(--ff-text) !important;
  border-radius: 12px !important;
  font-weight: 700 !important;
}
.gradio-container button.secondary:hover { border-color: var(--ff-emerald) !important; }
.gradio-container button.stop {
  background: color-mix(in srgb, var(--ff-coral) 12%, transparent) !important;
  border: 1px solid color-mix(in srgb, var(--ff-coral) 40%, transparent) !important;
  color: var(--ff-coral) !important;
  border-radius: 12px !important;
}
.gradio-container .ff-run-btn button { font-size: .9rem !important; min-height: 46px !important; }

/* ---------- Chips / badges / tips ---------- */
.ff-chip {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 5px 10px;
  border-radius: 999px;
  border: 1px solid var(--ff-border);
  background: color-mix(in srgb, var(--ff-surface-2) 68%, transparent);
  color: var(--ff-text-2);
  font-size: .7rem; font-weight: 650;
  line-height: 1.4;
  white-space: nowrap;
}
.ff-chip .ff-icon { color: var(--ff-teal); }
.ff-chip--emerald { color: var(--ff-emerald); border-color: color-mix(in srgb, var(--ff-emerald) 32%, transparent); background: color-mix(in srgb, var(--ff-emerald) 9%, transparent); }
.ff-chip--orange { color: var(--ff-orange); border-color: color-mix(in srgb, var(--ff-orange) 32%, transparent); background: color-mix(in srgb, var(--ff-orange) 8%, transparent); }
.ff-chip--coral { color: var(--ff-coral); border-color: color-mix(in srgb, var(--ff-coral) 34%, transparent); background: color-mix(in srgb, var(--ff-coral) 9%, transparent); }
.ff-chip--muted { color: var(--ff-muted); }

.ff-badge { display: inline-flex; align-items: center; gap: 6px; border-radius: 8px; padding: 4px 9px; font-size: .66rem; font-weight: 800; letter-spacing: .06em; text-transform: uppercase; white-space: nowrap; }
.ff-badge--fresh { background: color-mix(in srgb, var(--ff-emerald) 15%, transparent); color: var(--ff-emerald); border: 1px solid color-mix(in srgb, var(--ff-emerald) 32%, transparent); }
.ff-badge--rotten { background: color-mix(in srgb, var(--ff-coral) 14%, transparent); color: var(--ff-coral); border: 1px solid color-mix(in srgb, var(--ff-coral) 34%, transparent); }
.ff-badge--best { background: color-mix(in srgb, var(--ff-orange) 13%, transparent); color: var(--ff-orange); border: 1px solid color-mix(in srgb, var(--ff-orange) 35%, transparent); }
.ff-badge--stage { background: color-mix(in srgb, var(--ff-cyan) 11%, transparent); color: var(--ff-cyan); border: 1px solid color-mix(in srgb, var(--ff-cyan) 30%, transparent); }

.ff-tip { position: relative; display: inline-flex; align-items: center; justify-content: center; color: var(--ff-muted); cursor: help; }
.ff-tip .ff-icon { width: 14px; height: 14px; }
.ff-tip::after {
  content: attr(data-tip);
  position: absolute;
  bottom: calc(100% + 9px);
  left: 50%;
  transform: translateX(-50%) translateY(4px);
  width: max-content;
  max-width: 270px;
  background: var(--ff-surface-3);
  color: var(--ff-text);
  border: 1px solid var(--ff-border-strong);
  border-radius: 10px;
  padding: 8px 10px;
  font-size: .7rem;
  line-height: 1.45;
  font-weight: 500;
  box-shadow: var(--ff-shadow);
  opacity: 0;
  pointer-events: none;
  transition: opacity var(--ff-t), transform var(--ff-t);
  z-index: 80;
  white-space: normal;
  text-align: left;
}
.ff-tip:hover::after,
.ff-tip:focus-visible::after { opacity: 1; transform: translateX(-50%) translateY(0); }

/* ---------- Hero (dashboard) ---------- */
.ff-hero {
  position: relative;
  display: grid;
  grid-template-columns: minmax(0, 1.18fr) minmax(0, .82fr);
  gap: 18px;
  padding: 34px 34px 30px;
  border-radius: 26px;
  overflow: hidden;
  border: 1px solid transparent;
  background:
    radial-gradient(680px 320px at 88% 8%, var(--ff-hero-glow-2), transparent 60%),
    radial-gradient(520px 340px at 8% 90%, var(--ff-hero-glow-1), transparent 62%),
    linear-gradient(color-mix(in srgb, var(--ff-surface-solid) 94%, transparent), color-mix(in srgb, var(--ff-surface-solid) 86%, transparent)) padding-box,
    linear-gradient(140deg, color-mix(in srgb, var(--ff-emerald) 50%, transparent), color-mix(in srgb, var(--ff-cyan) 18%, transparent) 48%, color-mix(in srgb, var(--ff-orange) 42%, transparent)) border-box;
  box-shadow: var(--ff-shadow);
}
.ff-hero-copy { display: flex; flex-direction: column; justify-content: center; gap: 14px; min-width: 0; position: relative; z-index: 2; }
.ff-hero h1 {
  margin: 0;
  font-size: clamp(2rem, 3.6vw, 3.15rem);
  line-height: 1.04;
  letter-spacing: -.045em;
  font-weight: 900;
  background: linear-gradient(100deg, var(--ff-text) 26%, var(--ff-emerald) 62%, var(--ff-cyan) 96%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent !important;
  -webkit-text-fill-color: transparent;
}
.ff-hero p { margin: 0; color: var(--ff-text-2); font-size: .98rem; line-height: 1.65; max-width: 560px; }
.ff-hero-actions { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 4px; }
.ff-hero-chips { display: flex; gap: 7px; flex-wrap: wrap; }
.ff-hero-net { position: relative; min-height: 260px; display: flex; align-items: center; justify-content: center; z-index: 1; }
.ff-hero-net svg { width: 100%; max-width: 470px; height: auto; overflow: visible; }
.ff-net-edge { stroke: color-mix(in srgb, var(--ff-cyan) 42%, transparent); stroke-width: 1.1; fill: none; stroke-dasharray: 3 7; animation: ffDash 16s linear infinite; }
.ff-net-edge--warm { stroke: color-mix(in srgb, var(--ff-orange) 40%, transparent); }
.ff-net-node { fill: var(--ff-surface-solid); stroke: var(--ff-emerald); stroke-width: 1.3; }
.ff-net-node--core { fill: color-mix(in srgb, var(--ff-emerald) 24%, var(--ff-surface-solid)); stroke: var(--ff-cyan); }
.ff-net-node--warm { stroke: var(--ff-orange); }
.ff-net-pulse { fill: var(--ff-cyan); opacity: .85; animation: ffNodePulse 3.4s ease-in-out infinite; }
.ff-net-pulse--emerald { fill: var(--ff-emerald); }
.ff-net-pulse--orange { fill: var(--ff-orange); }
.ff-net-label { fill: var(--ff-muted); font-size: 9px; letter-spacing: .12em; font-weight: 700; font-family: var(--ff-mono); }
.ff-net-ring { fill: none; stroke: color-mix(in srgb, var(--ff-cyan) 35%, transparent); stroke-width: 1; stroke-dasharray: 2 6; animation: ffSpin 40s linear infinite; transform-origin: 210px 140px; }

/* Pipeline strip under hero */
.ff-steps { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
.ff-step {
  display: flex; align-items: center !important; gap: 10px;
  padding: 12px 14px;
  border-radius: 14px;
  border: 1px solid var(--ff-border);
  background: color-mix(in srgb, var(--ff-surface-2) 55%, transparent);
  min-width: 0;
}
.ff-step-num {
  width: 26px; height: 26px; border-radius: 8px;
  display: inline-flex !important; align-items: center !important; justify-content: center !important;
  background: color-mix(in srgb, var(--ff-emerald) 12%, transparent);
  border: 1px solid color-mix(in srgb, var(--ff-emerald) 30%, transparent);
  color: var(--ff-emerald);
  font-family: var(--ff-mono); font-size: .68rem; font-weight: 800;
  line-height: 1 !important;
  text-align: center;
  padding: 0 !important;
  align-self: center !important;
  flex: 0 0 auto;
}
.ff-step > div { display: flex; flex-direction: column; justify-content: center; min-width: 0; }
.ff-step b { font-size: .78rem; color: var(--ff-text); display: block; line-height: 1.3; }
.ff-step span { font-size: .68rem; color: var(--ff-muted); line-height: 1.35; display: block; }

/* ---------- KPI ---------- */
.ff-kpi {
  display: flex; flex-direction: column; gap: 7px;
  padding: 16px 17px;
  min-height: 118px;
}
.ff-kpi-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.ff-kpi-icon {
  width: 32px; height: 32px; border-radius: 9px;
  display: inline-flex; align-items: center; justify-content: center;
  background: color-mix(in srgb, var(--ff-emerald) 10%, transparent);
  border: 1px solid color-mix(in srgb, var(--ff-emerald) 24%, transparent);
  color: var(--ff-emerald);
}
.ff-kpi-icon--cyan { background: color-mix(in srgb, var(--ff-cyan) 10%, transparent); border-color: color-mix(in srgb, var(--ff-cyan) 26%, transparent); color: var(--ff-cyan); }
.ff-kpi-icon--orange { background: color-mix(in srgb, var(--ff-orange) 10%, transparent); border-color: color-mix(in srgb, var(--ff-orange) 26%, transparent); color: var(--ff-orange); }
.ff-kpi-icon--violet { background: color-mix(in srgb, var(--ff-violet) 10%, transparent); border-color: color-mix(in srgb, var(--ff-violet) 26%, transparent); color: var(--ff-violet); }
.ff-kpi-label { font-size: .68rem; letter-spacing: .1em; text-transform: uppercase; color: var(--ff-muted); font-weight: 750; display: flex; align-items: center; gap: 6px; }
.ff-kpi-value {
  font-size: clamp(1.5rem, 2.2vw, 1.95rem);
  font-weight: 830;
  letter-spacing: -.03em;
  line-height: 1.05;
  color: var(--ff-text);
  font-variant-numeric: tabular-nums;
}
.ff-kpi-value--sm { font-size: clamp(1.25rem, 1.8vw, 1.55rem); }
.ff-kpi-sub { font-size: .7rem; color: var(--ff-muted); line-height: 1.45; }
.ff-kpi--accent { border-color: color-mix(in srgb, var(--ff-emerald) 30%, transparent); }
.ff-kpi--accent .ff-kpi-value { color: var(--ff-emerald); }

/* ---------- Model health ---------- */
.ff-model-card { display: flex; flex-direction: column; gap: 12px; }
.ff-model-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 10px; }
.ff-model-name { font-size: .95rem; font-weight: 800; letter-spacing: -.01em; display: flex; align-items: center; gap: 8px; }
.ff-model-resource { font-size: .7rem; color: var(--ff-muted); margin-top: 3px; }
.ff-model-meta { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.ff-mini-stat { background: color-mix(in srgb, var(--ff-surface-2) 55%, transparent); border: 1px solid var(--ff-border); border-radius: 10px; padding: 8px 10px; }
.ff-mini-stat span { display: block; font-size: .62rem; text-transform: uppercase; letter-spacing: .08em; color: var(--ff-muted); font-weight: 700; }
.ff-mini-stat b { display: block; font-size: .86rem; margin-top: 3px; color: var(--ff-text); font-variant-numeric: tabular-nums; }
.ff-model-note { font-size: .7rem; color: var(--ff-muted); line-height: 1.5; }

/* ---------- Insight cards ---------- */
.ff-insight { display: flex; flex-direction: column; gap: 9px; }
.ff-insight-icon {
  width: 34px; height: 34px; border-radius: 10px;
  display: inline-flex; align-items: center; justify-content: center;
  background: color-mix(in srgb, var(--ff-cyan) 10%, transparent);
  border: 1px solid color-mix(in srgb, var(--ff-cyan) 26%, transparent);
  color: var(--ff-cyan);
}
.ff-insight h3 { margin: 0; font-size: .9rem; font-weight: 800; letter-spacing: -.01em; }
.ff-insight p { margin: 0; color: var(--ff-text-2); font-size: .78rem; line-height: 1.6; }
.ff-insight b { color: var(--ff-text); }
.ff-insight--warn .ff-insight-icon { background: color-mix(in srgb, var(--ff-orange) 10%, transparent); border-color: color-mix(in srgb, var(--ff-orange) 28%, transparent); color: var(--ff-orange); }

/* ---------- Upload / classification ---------- */
.ff-workspace { display: grid; grid-template-columns: minmax(0, .95fr) minmax(0, 1.05fr); gap: 16px; align-items: start; }
.ff-upload-meta { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-size: .72rem; color: var(--ff-muted); margin-top: 4px; }
.ff-upload-meta b { color: var(--ff-text-2); font-weight: 650; }
.ff-upload-actions { display: flex; gap: 8px; flex-wrap: wrap; }
.ff-empty {
  border: 1.5px dashed var(--ff-border-strong);
  border-radius: var(--ff-radius-lg);
  padding: 30px 24px;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  gap: 10px;
  text-align: center;
  color: var(--ff-text-2);
  background:
    radial-gradient(340px 160px at 50% 0%, color-mix(in srgb, var(--ff-emerald) 7%, transparent), transparent 70%),
    color-mix(in srgb, var(--ff-surface-2) 35%, transparent);
  min-height: 230px;
}
.ff-empty-icon {
  width: 48px; height: 48px; border-radius: 14px;
  display: inline-flex; align-items: center; justify-content: center;
  background: color-mix(in srgb, var(--ff-emerald) 10%, transparent);
  border: 1px solid color-mix(in srgb, var(--ff-emerald) 26%, transparent);
  color: var(--ff-emerald);
}
.ff-empty h3 { margin: 0; font-size: .98rem; font-weight: 800; color: var(--ff-text); }
.ff-empty p { margin: 0; font-size: .78rem; line-height: 1.55; color: var(--ff-muted); max-width: 380px; }
.ff-empty--sm { min-height: 150px; padding: 20px; }
.ff-empty--sm .ff-empty-icon { width: 38px; height: 38px; border-radius: 10px; }

.ff-segmented label {
  border: 1px solid var(--ff-border) !important;
  border-radius: 11px !important;
  padding: 8px 12px !important;
  background: color-mix(in srgb, var(--ff-surface-2) 62%, transparent) !important;
  color: var(--ff-text-2) !important;
  font-size: .78rem !important;
  font-weight: 650 !important;
  cursor: pointer;
  transition: background var(--ff-t), border-color var(--ff-t), color var(--ff-t);
  margin: 0 !important;
}
.ff-segmented label:hover { border-color: var(--ff-border-strong) !important; color: var(--ff-text) !important; }
.ff-segmented label:has(input:checked) {
  background: linear-gradient(135deg, color-mix(in srgb, var(--ff-emerald) 16%, transparent), color-mix(in srgb, var(--ff-cyan) 8%, transparent)) !important;
  border-color: color-mix(in srgb, var(--ff-emerald) 45%, transparent) !important;
  color: var(--ff-text) !important;
  box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--ff-emerald) 16%, transparent);
}
.ff-segmented input[type="radio"] { accent-color: var(--ff-emerald); }
.ff-segmented .wrap { display: flex !important; flex-wrap: wrap !important; gap: 8px !important; }

/* Native image upload area */
#ff-upload { background: transparent !important; border: none !important; }
#ff-upload .image-container,
#ff-upload .upload-container,
#ff-upload .dropzone {
  border: 1.5px dashed var(--ff-border-strong) !important;
  border-radius: var(--ff-radius-lg) !important;
  background:
    radial-gradient(360px 180px at 50% 0%, color-mix(in srgb, var(--ff-emerald) 6%, transparent), transparent 70%),
    color-mix(in srgb, var(--ff-surface-2) 30%, transparent) !important;
  transition: border-color var(--ff-t), background var(--ff-t);
}
#ff-upload .image-container:hover,
#ff-upload .upload-container:hover { border-color: var(--ff-emerald) !important; }
#ff-upload .image-frame, #ff-upload img { border-radius: 14px !important; }
.ff-preview { background: transparent !important; border: none !important; }
.ff-preview img { border-radius: 14px; }
.ff-preview .image-container { border: 1px solid var(--ff-border) !important; border-radius: 14px !important; background: var(--ff-surface-2) !important; }

/* ---------- Analysis panel ---------- */
.ff-analysis {
  display: grid;
  grid-template-columns: minmax(0, .92fr) minmax(0, 1.08fr);
  gap: 0;
  overflow: hidden;
  border-radius: var(--ff-radius-lg);
  border: 1px solid var(--ff-border);
  background: var(--ff-surface-solid);
  box-shadow: var(--ff-shadow-soft);
  min-height: 320px;
}
.ff-analysis-media { position: relative; min-height: 280px; background: var(--ff-surface-2); overflow: hidden; }
.ff-analysis-media img { width: 100%; height: 100%; object-fit: cover; display: block; position: absolute; inset: 0; }
.ff-analysis-media::after {
  content: "";
  position: absolute; inset: 0;
  background: linear-gradient(180deg, transparent 55%, rgba(3, 9, 15, .55));
  pointer-events: none;
}
.ff-media-tag {
  position: absolute; left: 12px; bottom: 12px; z-index: 3;
  display: inline-flex; align-items: center; gap: 6px;
  background: rgba(4, 11, 18, .62);
  border: 1px solid rgba(255,255,255,.16);
  color: #e9f2fb;
  border-radius: 999px;
  padding: 5px 10px;
  font-size: .68rem; font-weight: 650;
  backdrop-filter: blur(8px);
  font-family: var(--ff-mono);
}
.ff-analysis-body { padding: 22px 24px; display: flex; flex-direction: column; gap: 12px; min-width: 0; }
.ff-verdict-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.ff-verdict {
  font-size: clamp(1.9rem, 3vw, 2.55rem);
  font-weight: 900;
  letter-spacing: -.035em;
  line-height: 1.02;
}
.ff-verdict--fresh { color: var(--ff-emerald); }
.ff-verdict--rotten { color: var(--ff-coral); }
.ff-verdict--unknown { color: var(--ff-orange); font-size: clamp(1.35rem, 2.2vw, 1.7rem); }
.ff-analysis-fruit { font-size: 1.02rem; font-weight: 750; color: var(--ff-text); }
.ff-analysis-class { font-family: var(--ff-mono); font-size: .72rem; color: var(--ff-muted); }
.ff-analysis-score {
  display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap;
  border-top: 1px dashed var(--ff-border);
  padding-top: 10px;
}
.ff-analysis-score b { font-size: 1.15rem; font-variant-numeric: tabular-nums; color: var(--ff-text); }
.ff-analysis-score span { font-size: .7rem; color: var(--ff-muted); }
.ff-analysis-note { font-size: .68rem; color: var(--ff-muted); line-height: 1.5; margin: 0; }
.ff-analysis--empty { display: block; }

/* Scanning state */
.ff-scanning .ff-analysis-media img { filter: saturate(.75) brightness(.82); }
.ff-scan-overlay { position: absolute; inset: 0; z-index: 2; pointer-events: none;
  background-image: linear-gradient(rgba(34, 211, 238, .08) 1px, transparent 1px), linear-gradient(90deg, rgba(34, 211, 238, .08) 1px, transparent 1px);
  background-size: 28px 28px; }
.ff-scanline {
  position: absolute; left: 0; right: 0; height: 46px; z-index: 2;
  background: linear-gradient(180deg, transparent, color-mix(in srgb, var(--ff-scan) 22%, transparent) 55%, var(--ff-scan));
  box-shadow: 0 0 22px var(--ff-scan);
  animation: ffScan 2.1s ease-in-out infinite;
  opacity: .85;
}
.ff-scan-corner { position: absolute; width: 26px; height: 26px; border: 2px solid var(--ff-cyan); z-index: 3; opacity: .9; }
.ff-scan-corner--tl { top: 12px; left: 12px; border-right: 0; border-bottom: 0; border-radius: 6px 0 0 0; }
.ff-scan-corner--tr { top: 12px; right: 12px; border-left: 0; border-bottom: 0; border-radius: 0 6px 0 0; }
.ff-scan-corner--bl { bottom: 12px; left: 12px; border-right: 0; border-top: 0; border-radius: 0 0 0 6px; }
.ff-scan-corner--br { bottom: 12px; right: 12px; border-left: 0; border-top: 0; border-radius: 0 0 6px 0; }
.ff-scan-steps { display: flex; flex-direction: column; gap: 8px; margin-top: 4px; }
.ff-scan-step { display: flex; align-items: center; gap: 9px; font-size: .76rem; color: var(--ff-text-2); }
.ff-scan-step .ff-spinner { width: 13px; height: 13px; }
.ff-skeleton { height: 12px; border-radius: 6px; background: linear-gradient(90deg, var(--ff-surface-2), var(--ff-surface-3), var(--ff-surface-2)); background-size: 200% 100%; animation: ffShimmer 1.4s linear infinite; }
.ff-skeleton--wide { width: 86%; }
.ff-skeleton--mid { width: 64%; }
.ff-spinner {
  display: inline-block; width: 15px; height: 15px; border-radius: 50%;
  border: 2px solid color-mix(in srgb, var(--ff-emerald) 25%, transparent);
  border-top-color: var(--ff-emerald);
  animation: ffSpin 0.8s linear infinite;
}
.ff-status-line { display: flex; align-items: center; gap: 9px; font-size: .8rem; color: var(--ff-text-2); }
.ff-status-line b { color: var(--ff-text); }
.ff-status-line--error { color: var(--ff-coral); }
.ff-status-line--error .ff-icon { color: var(--ff-coral); }

/* Distribution bars */
.ff-dist { display: flex; flex-direction: column; gap: 6px; }
.ff-dist-head { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; }
.ff-dist-head span { font-size: .66rem; letter-spacing: .1em; text-transform: uppercase; color: var(--ff-muted); font-weight: 750; }
.ff-dist-row { display: grid; grid-template-columns: 116px minmax(0, 1fr) 64px; gap: 10px; align-items: center; font-size: .72rem; }
.ff-dist-label { color: var(--ff-text-2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ff-dist-row.is-top .ff-dist-label { color: var(--ff-text); font-weight: 750; }
.ff-dist-track { height: 8px; border-radius: 999px; background: color-mix(in srgb, var(--ff-muted) 16%, transparent); overflow: hidden; position: relative; }
.ff-dist-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--ff-emerald-deep), var(--ff-emerald)); }
.ff-dist-row.is-top .ff-dist-fill { background: linear-gradient(90deg, var(--ff-emerald), var(--ff-cyan)); box-shadow: 0 0 12px var(--ff-glow); }
.ff-dist-value { text-align: right; font-family: var(--ff-mono); font-size: .68rem; color: var(--ff-muted); font-variant-numeric: tabular-nums; }
.ff-dist-row.is-top .ff-dist-value { color: var(--ff-text); }
.ff-dist--signed .ff-dist-track::before { content: ""; position: absolute; left: 50%; top: -2px; bottom: -2px; width: 1px; background: var(--ff-border-strong); }
.ff-dist--signed .ff-dist-fill { position: absolute; top: 0; bottom: 0; }
.ff-dist-note { font-size: .66rem; color: var(--ff-muted); line-height: 1.5; margin: 2px 0 0; }

/* Compare cards */
.ff-compare-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
.ff-compare-card { display: flex; flex-direction: column; gap: 8px; padding: 15px 16px; }
.ff-compare-card.is-best { border-color: color-mix(in srgb, var(--ff-orange) 40%, transparent); box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--ff-orange) 16%, transparent); }
.ff-compare-name { display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: .82rem; font-weight: 800; }
.ff-compare-verdict { font-size: 1.3rem; font-weight: 850; letter-spacing: -.02em; }
.ff-compare-meta { font-size: .68rem; color: var(--ff-muted); font-family: var(--ff-mono); }
.ff-compare-score { font-size: .72rem; color: var(--ff-text-2); }
.ff-compare-error { font-size: .72rem; color: var(--ff-coral); line-height: 1.45; }

/* Agreement banner */
.ff-callout {
  display: flex; align-items: flex-start; gap: 10px;
  border-radius: 12px;
  border: 1px solid var(--ff-border);
  background: color-mix(in srgb, var(--ff-surface-2) 55%, transparent);
  padding: 11px 13px;
  font-size: .76rem; line-height: 1.55; color: var(--ff-text-2);
}
.ff-callout .ff-icon { margin-top: 1px; color: var(--ff-teal); }
.ff-callout--warn { border-color: color-mix(in srgb, var(--ff-orange) 34%, transparent); background: color-mix(in srgb, var(--ff-orange) 7%, transparent); }
.ff-callout--warn .ff-icon { color: var(--ff-orange); }
.ff-callout--ok { border-color: color-mix(in srgb, var(--ff-emerald) 30%, transparent); background: color-mix(in srgb, var(--ff-emerald) 6%, transparent); }
.ff-callout--ok .ff-icon { color: var(--ff-emerald); }
.ff-callout--danger { border-color: color-mix(in srgb, var(--ff-coral) 34%, transparent); background: color-mix(in srgb, var(--ff-coral) 7%, transparent); }
.ff-callout--danger .ff-icon { color: var(--ff-coral); }

/* ---------- Charts ---------- */
.ff-chart-card { display: flex; flex-direction: column; gap: 10px; padding: 16px 18px; }
.ff-chart-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
.ff-chart-title { font-size: .84rem; font-weight: 800; letter-spacing: -.01em; margin: 0; }
.ff-chart-sub { font-size: .68rem; color: var(--ff-muted); margin: 3px 0 0; line-height: 1.45; }
.ff-chart-legend { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; font-size: .66rem; color: var(--ff-muted); }
.ff-legend-item { display: inline-flex; align-items: center; gap: 6px; }
.ff-legend-swatch { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
.ff-chart-svg { width: 100%; height: auto; display: block; overflow: visible; }
.ff-chart-grid { stroke: var(--ff-border); stroke-width: .7; }
.ff-chart-axis { fill: var(--ff-muted); font-size: 11px; font-family: var(--ff-mono); }
.ff-chart-stage { fill: color-mix(in srgb, var(--ff-emerald) 5%, transparent); }
.ff-chart-stage--2 { fill: color-mix(in srgb, var(--ff-cyan) 6%, transparent); }
.ff-chart-best { stroke: color-mix(in srgb, var(--ff-orange) 65%, transparent); stroke-width: 1; stroke-dasharray: 4 4; }
.ff-chart-best-label { fill: var(--ff-orange); font-size: 10px; font-family: var(--ff-mono); font-weight: 700; }
.ff-chart-note { font-size: .65rem; color: var(--ff-muted); line-height: 1.5; margin: 0; }
.ff-figure-caption {
  display: flex; align-items: baseline; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  padding: 10px 2px 0;
  font-size: .7rem; color: var(--ff-muted);
}
.ff-figure-caption b { color: var(--ff-text-2); font-size: .78rem; font-weight: 750; }
.ff-figure-caption code { font-family: var(--ff-mono); font-size: .66rem; }
.ff-evidence-figure { border: 1px solid var(--ff-border) !important; border-radius: 14px !important; overflow: hidden !important; background: var(--ff-surface-solid) !important; }
.ff-chart-html details summary { cursor: pointer; }

/* ---------- Tables ---------- */
.ff-table { width: 100%; border-collapse: collapse; font-size: .76rem; }
.ff-table th {
  text-align: left; color: var(--ff-muted); font-size: .64rem;
  letter-spacing: .1em; text-transform: uppercase; font-weight: 800;
  padding: 8px 10px; border-bottom: 1px solid var(--ff-border);
  white-space: nowrap;
}
.ff-table td { padding: 8px 10px; border-bottom: 1px solid var(--ff-border); color: var(--ff-text-2); vertical-align: top; }
.ff-table tr:last-child td { border-bottom: none; }
.ff-table td.ff-num { font-family: var(--ff-mono); font-size: .72rem; font-variant-numeric: tabular-nums; color: var(--ff-text); white-space: nowrap; }
.ff-table--compact th, .ff-table--compact td { padding: 6px 8px; }
.ff-table-wrap { overflow-x: auto; border: 1px solid var(--ff-border); border-radius: 12px; background: color-mix(in srgb, var(--ff-surface-2) 35%, transparent); }

/* Native Gradio dataframe */
#ff-history-table, #ff-testing-table {
  border: 1px solid var(--ff-border) !important;
  border-radius: 14px !important;
  overflow: hidden !important;
  background: var(--ff-surface-solid) !important;
}
#ff-history-table table, #ff-testing-table table { font-size: .76rem !important; }
#ff-history-table thead th, #ff-testing-table thead th {
  background: color-mix(in srgb, var(--ff-surface-2) 80%, transparent) !important;
  color: var(--ff-muted) !important;
  font-size: .64rem !important; text-transform: uppercase; letter-spacing: .08em;
}
#ff-history-table tbody tr:hover, #ff-testing-table tbody tr:hover { background: color-mix(in srgb, var(--ff-emerald) 6%, transparent) !important; }

/* ---------- History ---------- */
.ff-stat-chips { display: flex; gap: 8px; flex-wrap: wrap; }
.ff-stat-chip {
  display: flex; flex-direction: column; gap: 2px;
  border: 1px solid var(--ff-border);
  border-radius: 11px;
  padding: 8px 12px;
  background: color-mix(in srgb, var(--ff-surface-2) 55%, transparent);
  min-width: 96px;
}
.ff-stat-chip span { font-size: .6rem; text-transform: uppercase; letter-spacing: .08em; color: var(--ff-muted); font-weight: 750; }
.ff-stat-chip b { font-size: 1rem; font-weight: 800; font-variant-numeric: tabular-nums; color: var(--ff-text); }
.ff-filter-grid { display: grid; grid-template-columns: minmax(0, 1.4fr) minmax(0, .8fr) minmax(0, .8fr) auto; gap: 10px; align-items: end; }
.ff-danger-zone { border-color: color-mix(in srgb, var(--ff-coral) 32%, transparent); background: color-mix(in srgb, var(--ff-coral) 4%, transparent); }
.ff-danger-zone summary { color: var(--ff-coral); }

/* ---------- Folds (native accordions) ---------- */
.ff-fold {
  border: 1px solid var(--ff-border);
  border-radius: 12px;
  background: color-mix(in srgb, var(--ff-surface-2) 32%, transparent);
  overflow: hidden;
}
.ff-fold > summary {
  cursor: pointer;
  padding: 11px 14px;
  font-size: .76rem;
  font-weight: 700;
  color: var(--ff-text-2);
  list-style: none;
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
}
.ff-fold > summary::-webkit-details-marker { display: none; }
.ff-fold > summary::after {
  content: "";
  width: 7px; height: 7px;
  border-right: 1.5px solid var(--ff-muted);
  border-bottom: 1.5px solid var(--ff-muted);
  transform: rotate(45deg);
  transition: transform var(--ff-t);
  margin-left: auto;
}
.ff-fold[open] > summary::after { transform: rotate(-135deg); }
.ff-fold > summary:hover { color: var(--ff-text); }
.ff-fold-body { padding: 2px 14px 14px; display: flex; flex-direction: column; gap: 10px; }
.ff-fold-body p { margin: 0; font-size: .76rem; line-height: 1.6; color: var(--ff-text-2); }
.ff-fold-body .ff-table-wrap { margin-top: 2px; }

/* Gradio accordion containers */
.ff-accordion { border: 1px solid var(--ff-border) !important; border-radius: 12px !important; background: color-mix(in srgb, var(--ff-surface-2) 30%, transparent) !important; }

/* ---------- Pipeline diagram ---------- */
.ff-diagram {
  border: 1px solid var(--ff-border);
  border-radius: var(--ff-radius-lg);
  background:
    radial-gradient(600px 280px at 50% 0%, color-mix(in srgb, var(--ff-emerald) 6%, transparent), transparent 70%),
    color-mix(in srgb, var(--ff-surface-2) 30%, transparent);
  padding: 18px 20px;
  overflow-x: auto;
}
.ff-diagram svg { display: block; width: 100%; min-width: 780px; height: auto; }
.ff-flow-line { stroke: var(--ff-muted); stroke-width: 1.4; fill: none; opacity: .65; stroke-dasharray: 5 6; animation: ffDash 18s linear infinite; }
.ff-flow-arrow { fill: var(--ff-muted); opacity: .8; }
.ff-flow-node rect { fill: var(--ff-surface-solid); stroke: var(--ff-border-strong); stroke-width: 1.2; }
.ff-flow-node.branch rect { fill: color-mix(in srgb, var(--ff-cyan) 7%, var(--ff-surface-solid)); stroke: color-mix(in srgb, var(--ff-cyan) 42%, transparent); }
.ff-flow-node.model rect { fill: color-mix(in srgb, var(--ff-emerald) 7%, var(--ff-surface-solid)); stroke: color-mix(in srgb, var(--ff-emerald) 44%, transparent); }
.ff-flow-node.output rect { fill: color-mix(in srgb, var(--ff-orange) 7%, var(--ff-surface-solid)); stroke: color-mix(in srgb, var(--ff-orange) 46%, transparent); }
.ff-flow-title { font-size: 20px; font-weight: 800; fill: var(--ff-text); font-family: var(--ff-font); }
.ff-flow-sub { font-size: 14.5px; fill: var(--ff-muted); font-family: var(--ff-mono); }
.ff-diagram-legend { display: flex; gap: 14px; flex-wrap: wrap; margin-top: 10px; font-size: .68rem; color: var(--ff-muted); }

/* ---------- Class map / methodology ---------- */
.ff-meta-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
.ff-meta-row { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; padding: 7px 0; border-bottom: 1px dashed var(--ff-border); font-size: .76rem; }
.ff-meta-row:last-child { border-bottom: none; }
.ff-meta-row span { color: var(--ff-muted); }
.ff-meta-row b { color: var(--ff-text); font-family: var(--ff-mono); font-size: .72rem; text-align: right; }

/* ---------- Progress bars in comparisons ---------- */
.ff-bar-row { display: grid; grid-template-columns: 110px minmax(0, 1fr) 64px; gap: 10px; align-items: center; font-size: .72rem; }
.ff-bar-label { color: var(--ff-text-2); }
.ff-bar-track { height: 9px; background: color-mix(in srgb, var(--ff-muted) 15%, transparent); border-radius: 999px; overflow: hidden; }
.ff-bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--ff-emerald-deep), var(--ff-cyan)); }
.ff-bar-value { font-family: var(--ff-mono); font-size: .68rem; color: var(--ff-text); text-align: right; font-variant-numeric: tabular-nums; }

/* ---------- Native Gradio component fine-tuning ---------- */
.gradio-container label,
.gradio-container .block-label {
  color: var(--ff-text-2) !important;
  font-weight: 650 !important;
}
.gradio-container .block-label {
  font-size: .72rem !important;
  letter-spacing: .04em;
}
.gradio-container input[type="text"],
.gradio-container textarea,
.gradio-container select {
  font-size: .82rem !important;
}
.gradio-container .wrap.svelte-1ipelgc { background: transparent; }
.gradio-container .table-wrap { border-radius: 14px; }
.gradio-container .toast-wrap { z-index: 9999; }
.gradio-container .progress-text { color: var(--ff-text-2) !important; font-size: .72rem; }
.gradio-container .eta-bar { background: var(--ff-emerald) !important; }

/* Hide native tab navigation - the sidebar is the navigation. */
#ff-tabs { gap: 0 !important; }
#ff-tabs > .tab-wrapper,
#ff-tabs > .tab-container,
#ff-tabs .tab-container { display: none !important; }
#ff-tabs > .tabitem { padding: 0 !important; border: 0 !important; background: transparent !important; }
#ff-tabs .tabitem { border: none !important; }

/* Empty/read-only image blocks */
.ff-preview-block { border: 1px solid var(--ff-border); border-radius: 14px; overflow: hidden; }

/* Layout helpers for Gradio Rows used as content grids */
#ff-tabs .ff-page {
  max-width: 1380px !important;
  margin: 0 auto !important;
  padding: 26px 30px 56px !important;
  display: flex !important;
  flex-direction: column !important;
  gap: 22px !important;
  width: 100% !important;
  box-sizing: border-box !important;
  flex: 1 1 auto !important;
}
.ff-row-2 {
  display: grid !important;
  grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
  gap: 16px !important;
  align-items: start !important;
  width: 100% !important;
}
.ff-row-2 > * { width: 100% !important; min-width: 0 !important; }
.ff-row-3 {
  display: grid !important;
  grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
  gap: 14px !important;
  align-items: start !important;
  width: 100% !important;
}
.ff-row-3 > * { width: 100% !important; min-width: 0 !important; }
.ff-filters-row {
  flex-wrap: wrap !important;
  gap: 10px !important;
  align-items: end !important;
  width: 100% !important;
}
.ff-filters-row > * { min-width: 150px !important; flex: 1 1 170px !important; }
.ff-filters-row > *:has(button) { flex: 0 0 auto !important; min-width: 0 !important; }
.ff-footer {
  max-width: 1380px;
  margin: 0 auto;
  padding: 0 30px 40px;
  color: var(--ff-muted);
  font-size: .7rem;
  line-height: 1.6;
  display: flex;
  flex-wrap: wrap;
  gap: 8px 18px;
  justify-content: space-between;
  align-items: center;
}
.ff-footer b { color: var(--ff-text-2); }
@media (max-width: 1024px) {
  .ff-row-2, .ff-row-3 { grid-template-columns: 1fr !important; }
  #ff-tabs .ff-page { padding: 22px 20px 46px !important; }
}
@media (max-width: 720px) {
  #ff-tabs .ff-page { padding: 18px 14px 40px !important; }
  .ff-footer { padding: 0 14px 34px; }
}

/* ---------- Motion ---------- */
@keyframes ffDash { to { stroke-dashoffset: -160; } }
@keyframes ffSpin { to { transform: rotate(360deg); } }
@keyframes ffLive { 0%, 100% { opacity: 1; } 50% { opacity: .45; } }
@keyframes ffNodePulse { 0%, 100% { opacity: .45; } 50% { opacity: 1; } }
@keyframes ffShimmer { 0% { background-position: 200% 0; } 100% { background-position: -200% 0; } }
@keyframes ffScan { 0% { top: -46px; opacity: 0; } 12% { opacity: .9; } 88% { opacity: .9; } 100% { top: 100%; opacity: 0; } }
@keyframes ffFadeUp { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
@keyframes ffPulseGlow { 0%, 100% { box-shadow: 0 0 0 0 var(--ff-glow); } 50% { box-shadow: 0 0 0 6px transparent; } }

.ff-reveal { animation: ffFadeUp .5s var(--ff-ease) both; }
.ff-kpi-grid > .ff-kpi:nth-child(1) { animation-delay: .02s; }
.ff-kpi-grid > .ff-kpi:nth-child(2) { animation-delay: .06s; }
.ff-kpi-grid > .ff-kpi:nth-child(3) { animation-delay: .1s; }
.ff-kpi-grid > .ff-kpi:nth-child(4) { animation-delay: .14s; }
.ff-kpi-grid > .ff-kpi:nth-child(5) { animation-delay: .18s; }
.ff-kpi-grid > .ff-kpi:nth-child(6) { animation-delay: .22s; }
.ff-kpi-grid > .ff-kpi:nth-child(7) { animation-delay: .26s; }
.ff-kpi-grid > .ff-kpi:nth-child(8) { animation-delay: .3s; }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: .001ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: .001ms !important;
    scroll-behavior: auto !important;
  }
  .ff-scanline { display: none; }
}

/* ---------- Responsive ---------- */
@media (max-width: 1460px) {
  .ff-chart-grid { grid-template-columns: 1fr !important; }
}

@media (max-width: 1240px) {
  .ff-grid--kpi { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .ff-hero { grid-template-columns: minmax(0, 1fr) minmax(0, .75fr); padding: 28px; }
  .ff-hero-net { min-height: 220px; }
  .ff-workspace { grid-template-columns: minmax(0, 1fr); }
  .ff-grid--wide { grid-template-columns: minmax(0, 1fr); }
  .ff-grid--3 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

@media (max-width: 1024px) {
  #ff-sidebar {
    position: fixed;
    left: 0; top: 0; bottom: 0;
    height: 100vh;
    transform: translateX(-103%);
    transition: transform .26s var(--ff-ease);
    width: 290px;
    flex-basis: 290px;
    max-width: 290px;
    box-shadow: 24px 0 60px rgba(0, 0, 0, .4);
  }
  body.ff-nav-open #ff-sidebar { transform: translateX(0); }
  body.ff-sidebar-pinned #ff-sidebar {
    position: fixed;
    transform: translateX(-103%);
    align-self: auto;
    flex-basis: 290px;
    width: 290px;
    max-width: 290px;
    box-shadow: 24px 0 60px rgba(0, 0, 0, .4);
  }
  body.ff-sidebar-pinned.ff-nav-open #ff-sidebar { transform: translateX(0); }
  body.ff-sidebar-pinned #ff-main { margin-left: 0; }
  body.ff-sidebar-pinned .ff-topbar { left: 0; }
  #ff-main { padding-top: 76px !important; }
  .ff-pin-btn { display: none !important; }
  .ff-menu-btn { display: inline-flex !important; }
  .ff-topbar { padding: 12px 18px; }
  .ff-topbar-sub { display: none; }
  .ff-page { padding: 22px 20px 46px; }
  .ff-hero { grid-template-columns: 1fr; }
  .ff-hero-net { display: none; }
  .ff-steps { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .ff-compare-grid { grid-template-columns: 1fr; }
  .ff-analysis { grid-template-columns: 1fr; }
  .ff-analysis-media { min-height: 240px; max-height: 320px; }
  .ff-meta-grid { grid-template-columns: 1fr; }
  .ff-filter-grid { grid-template-columns: 1fr 1fr; }
  .ff-topbar-actions .ff-btn { display: none; }
}

@media (max-width: 720px) {
  .ff-page { padding: 18px 14px 40px; gap: 18px; }
  .ff-topbar { padding: 10px 14px; gap: 10px; }
  #ff-main { padding-top: 70px !important; }
  .ff-topbar-title { font-size: .92rem; }
  .ff-crumbs { display: none; }
  .ff-status-pill { font-size: .66rem; padding: 6px 9px; }
  .ff-hero { padding: 22px 18px; border-radius: 20px; }
  .ff-hero h1 { font-size: clamp(1.8rem, 8vw, 2.4rem); }
  .ff-steps { grid-template-columns: 1fr; }
  .ff-grid--kpi { grid-template-columns: 1fr; }
  .ff-grid--2, .ff-grid--3 { grid-template-columns: 1fr; }
  .ff-card { padding: 15px 16px; }
  .ff-page-head { align-items: flex-start; }
  .ff-stat-chips { width: 100%; }
  .ff-filter-grid { grid-template-columns: 1fr; }
  .ff-dist-row { grid-template-columns: 92px minmax(0, 1fr) 54px; }
  .ff-analysis-body { padding: 18px 16px; }
  .ff-analysis-media { min-height: 210px; }
  .ff-section-head h2 { font-size: 1rem; }
  .ff-btn { width: 100%; }
  .ff-hero-actions .ff-btn, .ff-page-actions .ff-btn { width: 100%; }
  .ff-topbar-actions { gap: 6px; }
}
"""


def head_html() -> str:
    """Raw head payload: stylesheet + client script, injected without Gradio CSS scoping."""
    newline = chr(10)
    return "<style>" + newline + APP_CSS + newline + "</style>" + newline + head_js()

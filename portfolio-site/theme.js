/**
 * Centralized 4-theme switcher shared across index.html and all 21 projects/*.html.
 * Loaded synchronously in <head> so data-theme is set before first paint (no FOUC).
 *
 * Themes:
 *   cyanotype  — Prussian blue & white ("Possible Futures" sibling, default)
 *   monograph  — Warm editorial light / lab notebook (Distill-inspired)
 *   slate      — Calm dark slate without neon or motion gimmicks
 *   noir       — Original BioTech Noir (neon fluorescence + DNA canvas)
 */
(function () {
  "use strict";

  var STORAGE_KEY = "applied-ml-portfolio-theme";
  var DEFAULT_THEME = "cyanotype";
  var THEMES = [
    { id: "cyanotype", label: "Cyanotype", swatch: "#11325f", ring: "#f3f6fa" },
    { id: "monograph", label: "Monograph", swatch: "#f7f6f2", ring: "#1d4e89" },
    { id: "slate", label: "Slate", swatch: "#0e1116", ring: "#58a6ff" },
    { id: "noir", label: "Noir", swatch: "#06060c", ring: "#00e5ff" },
  ];
  var VALID = {};
  THEMES.forEach(function (t) {
    VALID[t.id] = true;
  });

  function resolveInitialTheme() {
    try {
      var params = new URLSearchParams(window.location.search);
      var fromUrl = params.get("theme");
      if (fromUrl && VALID[fromUrl]) {
        localStorage.setItem(STORAGE_KEY, fromUrl);
        return fromUrl;
      }
      var stored = localStorage.getItem(STORAGE_KEY);
      if (stored && VALID[stored]) return stored;
    } catch (_) {
      // Ignore storage access restrictions
    }
    return DEFAULT_THEME;
  }

  function applyTheme(themeId, persist) {
    if (!VALID[themeId]) themeId = DEFAULT_THEME;
    document.documentElement.setAttribute("data-theme", themeId);

    // Update theme-color meta tag if present
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      var found = THEMES.filter(function (t) {
        return t.id === themeId;
      })[0];
      if (found) meta.setAttribute("content", found.swatch);
    }

    if (persist) {
      try {
        localStorage.setItem(STORAGE_KEY, themeId);
      } catch (_) {}
      // Keep URL clean or sync ?theme if it was already present
      try {
        var url = new URL(window.location.href);
        if (url.searchParams.has("theme")) {
          url.searchParams.set("theme", themeId);
          window.history.replaceState({}, "", url.toString());
        }
      } catch (_) {}
    }

    // Sync active button state if switcher is mounted
    var buttons = document.querySelectorAll(".theme-pill-btn");
    buttons.forEach(function (btn) {
      var active = btn.getAttribute("data-theme-choice") === themeId;
      btn.setAttribute("aria-checked", active ? "true" : "false");
      btn.classList.toggle("active", active);
    });

    // Notify main.js (e.g. to start/pause DNA canvas & card glow)
    window.dispatchEvent(
      new CustomEvent("portfolio:themechange", { detail: { theme: themeId } }),
    );
  }

  function mountSwitcher() {
    if (document.getElementById("theme-switcher")) return;

    var bar = document.createElement("aside");
    bar.id = "theme-switcher";
    bar.className = "theme-switcher";
    bar.setAttribute("aria-label", "Visual theme switcher");

    var label = document.createElement("span");
    label.className = "theme-switcher-label";
    label.textContent = "Style";
    bar.appendChild(label);

    var group = document.createElement("div");
    group.className = "theme-switcher-group";
    group.setAttribute("role", "radiogroup");
    group.setAttribute("aria-label", "Choose portfolio theme");

    var current = document.documentElement.getAttribute("data-theme") || DEFAULT_THEME;

    THEMES.forEach(function (t) {
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "theme-pill-btn" + (t.id === current ? " active" : "");
      btn.setAttribute("role", "radio");
      btn.setAttribute("aria-checked", t.id === current ? "true" : "false");
      btn.setAttribute("data-theme-choice", t.id);
      btn.title = "Switch to " + t.label + " theme";

      var dot = document.createElement("span");
      dot.className = "theme-dot";
      dot.style.background = t.swatch;
      dot.style.boxShadow = "inset 0 0 0 1.5px " + t.ring;

      var text = document.createElement("span");
      text.textContent = t.label;

      btn.appendChild(dot);
      btn.appendChild(text);
      btn.addEventListener("click", function () {
        applyTheme(t.id, true);
      });
      group.appendChild(btn);
    });

    bar.appendChild(group);
    document.body.appendChild(bar);
  }

  // Apply synchronously before first paint
  var initial = resolveInitialTheme();
  applyTheme(initial, false);

  // Expose tiny API for main.js or console testing
  window.PortfolioTheme = {
    get: function () {
      return document.documentElement.getAttribute("data-theme") || DEFAULT_THEME;
    },
    set: function (id) {
      applyTheme(id, true);
    },
    themes: THEMES.map(function (t) {
      return t.id;
    }),
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountSwitcher);
  } else {
    mountSwitcher();
  }
})();

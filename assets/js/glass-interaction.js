/* ==========================================================================
   IntelliRetain AI — Cursor-Responsive Optical Glass & Chromium SVG Gate
   Smooth LERP pointer reflections on glass surfaces + Display-P3-safe SVG
   displacement filters injected into the live DOM (bypassing DOMPurify).
   Zero Streamlit reruns on pointer movement; idles at 0% CPU when still.
   ========================================================================== */
(function () {
  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");

  // 1. Chromium-only SVG backdrop-filter gate (Safari parses url() but drops blur!)
  function installSvgFilters(filterSpecs) {
    if (!("userAgentData" in navigator)) return;
    document.documentElement.dataset.lgSvg = "1";
    if (!Array.isArray(filterSpecs) || !filterSpecs.length) return;

    const NS = "http://www.w3.org/2000/svg";
    let svg = document.getElementById("ir-svg-defs");
    if (!svg) {
      svg = document.createElementNS(NS, "svg");
      svg.id = "ir-svg-defs";
      svg.setAttribute("aria-hidden", "true");
      svg.setAttribute("width", "0");
      svg.setAttribute("height", "0");
      svg.style.cssText =
        "position:fixed;width:0;height:0;overflow:hidden;pointer-events:none;";
      document.body.appendChild(svg);
    }

    for (const cfg of filterSpecs) {
      if (document.getElementById(cfg.id)) continue;
      const f = document.createElementNS(NS, "filter");
      f.id = cfg.id;
      f.setAttribute("filterUnits", "objectBoundingBox");
      f.setAttribute("primitiveUnits", "objectBoundingBox");
      f.setAttribute("color-interpolation-filters", "sRGB");
      f.setAttribute("x", "0");
      f.setAttribute("y", "0");
      f.setAttribute("width", "1");
      f.setAttribute("height", "1");

      const img = document.createElementNS(NS, "feImage");
      img.setAttribute("preserveAspectRatio", "none");
      img.setAttribute("x", "0");
      img.setAttribute("y", "0");
      img.setAttribute("width", "1");
      img.setAttribute("height", "1");
      img.setAttribute("href", cfg.href);
      img.setAttribute("result", "xy");

      const mat = document.createElementNS(NS, "feColorMatrix");
      mat.setAttribute("in", "xy");
      mat.setAttribute("type", "matrix");
      mat.setAttribute("values", cfg.unpack);
      mat.setAttribute("result", "rmap");

      const disp = document.createElementNS(NS, "feDisplacementMap");
      disp.setAttribute("in", "SourceGraphic");
      disp.setAttribute("in2", "rmap");
      disp.setAttribute("xChannelSelector", "R");
      disp.setAttribute("yChannelSelector", "G");
      disp.setAttribute("scale", String(cfg.scale));

      f.append(img, mat, disp);
      svg.appendChild(f);
    }
  }

  if (window.__IR_GLASS_ENGINE__) {
    window.__IR_GLASS_ENGINE__.installSvgFilters = installSvgFilters;
    return;
  }

  const SURFACE_SELECTOR =
    '[class*="st-key-lg_metric_"], [class*="st-key-lg_chart_"], [class*="st-key-lg_ctrl_"], .ir-kpi-card';

  const tracked = new Map(); // element -> { tx, ty, cx, cy, th, ch }
  let bgTargetX = 50;
  let bgTargetY = 24;
  let bgCurX = 50;
  let bgCurY = 24;
  let activeEl = null;
  let rafId = 0;

  function isReduced() {
    return (
      reducedMotionQuery.matches ||
      document.documentElement.dataset.irReduced === "1"
    );
  }

  function scheduleTick() {
    if (!rafId && !isReduced()) {
      rafId = requestAnimationFrame(tick);
    }
  }

  function tick() {
    rafId = 0;
    if (isReduced()) return;

    let keepGoing = false;

    // Smooth ambient background light response
    bgCurX += (bgTargetX - bgCurX) * 0.08;
    bgCurY += (bgTargetY - bgCurY) * 0.08;
    if (Math.abs(bgTargetX - bgCurX) > 0.08 || Math.abs(bgTargetY - bgCurY) > 0.08) {
      document.documentElement.style.setProperty("--bg-mx", bgCurX.toFixed(2) + "%");
      document.documentElement.style.setProperty("--bg-my", bgCurY.toFixed(2) + "%");
      keepGoing = true;
    }

    // Smooth LERP per hovered/fading glass surface
    for (const [el, s] of tracked.entries()) {
      if (!el.isConnected) {
        tracked.delete(el);
        continue;
      }
      s.cx += (s.tx - s.cx) * 0.16;
      s.cy += (s.ty - s.cy) * 0.16;
      s.ch += (s.th - s.ch) * 0.14;

      el.style.setProperty("--lg-mx", s.cx.toFixed(1) + "px");
      el.style.setProperty("--lg-my", s.cy.toFixed(1) + "px");
      el.style.setProperty("--lg-hover", s.ch.toFixed(3));

      const settled =
        Math.abs(s.tx - s.cx) < 0.4 &&
        Math.abs(s.ty - s.cy) < 0.4 &&
        Math.abs(s.th - s.ch) < 0.008;

      if (settled && s.th === 0) {
        el.style.setProperty("--lg-hover", "0");
        tracked.delete(el);
      } else if (!settled) {
        keepGoing = true;
      }
    }

    if (keepGoing) {
      rafId = requestAnimationFrame(tick);
    }
  }

  document.addEventListener(
    "pointermove",
    (e) => {
      if (isReduced()) return;
      const vw = Math.max(1, window.innerWidth);
      const vh = Math.max(1, window.innerHeight);
      bgTargetX = 25 + (e.clientX / vw) * 50;
      bgTargetY = 12 + (e.clientY / vh) * 48;

      const hit = e.target instanceof Element ? e.target.closest(SURFACE_SELECTOR) : null;
      if (activeEl && activeEl !== hit && tracked.has(activeEl)) {
        tracked.get(activeEl).th = 0;
      }
      activeEl = hit;

      if (hit) {
        const rect = hit.getBoundingClientRect();
        const lx = e.clientX - rect.left;
        const ly = e.clientY - rect.top;
        let state = tracked.get(hit);
        if (!state) {
          state = { tx: lx, ty: ly, cx: lx, cy: ly, th: 1, ch: 0 };
          tracked.set(hit, state);
        } else {
          state.tx = lx;
          state.ty = ly;
          state.th = 1;
        }
      }
      scheduleTick();
    },
    { passive: true }
  );

  document.addEventListener(
    "pointerleave",
    () => {
      if (activeEl && tracked.has(activeEl)) {
        tracked.get(activeEl).th = 0;
      }
      activeEl = null;
      bgTargetX = 50;
      bgTargetY = 24;
      scheduleTick();
    },
    { passive: true }
  );

  window.__IR_GLASS_ENGINE__ = {
    installSvgFilters,
  };
})();

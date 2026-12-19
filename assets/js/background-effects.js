/* ==========================================================================
   IntelliRetain AI — Layer 1 & 2 Living Background + Neural Particle Network
   Idempotent client-side Canvas engine with visibility, DPR & reduced-motion
   safeguards. Never intercepts pointer events or triggers Streamlit reruns.
   ========================================================================== */
(function () {
  if (window.__IR_BG_ENGINE__) {
    window.__IR_BG_ENGINE__.syncReducedState();
    return;
  }

  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");

  function ensureAmbientMesh() {
    let mesh = document.getElementById("ir-ambient-mesh");
    if (!mesh) {
      mesh = document.createElement("div");
      mesh.id = "ir-ambient-mesh";
      mesh.setAttribute("aria-hidden", "true");
      for (const cls of ["ir-orb ir-orb-a", "ir-orb ir-orb-b", "ir-orb ir-orb-c"]) {
        const orb = document.createElement("div");
        orb.className = cls;
        mesh.appendChild(orb);
      }
      document.body.prepend(mesh);
    }
    return mesh;
  }

  function ensureCanvas() {
    let canvas = document.getElementById("ir-bg-canvas");
    if (!canvas) {
      canvas = document.createElement("canvas");
      canvas.id = "ir-bg-canvas";
      canvas.setAttribute("aria-hidden", "true");
      const mesh = ensureAmbientMesh();
      mesh.after(canvas);
    }
    return canvas;
  }

  ensureAmbientMesh();
  const canvas = ensureCanvas();
  const ctx = canvas.getContext("2d", { alpha: true });

  const PALETTE = [
    [114, 221, 247], // Soft cyan
    [114, 182, 255], // Info oceanic blue
    [146, 134, 237], // Muted indigo
    [65, 217, 168],  // Restrained teal
  ];

  let width = 0;
  let height = 0;
  let dpr = 1;
  let particles = [];
  let rafId = 0;
  let lastTime = 0;
  const pointer = { x: -9999, y: -9999, active: false };

  function isReduced() {
    return (
      reducedMotionQuery.matches ||
      document.documentElement.dataset.irReduced === "1"
    );
  }

  function particleBudget(w) {
    if (w < 680) return 20;
    if (w < 1120) return 34;
    return 50;
  }

  function seedParticles() {
    const count = particleBudget(width);
    particles = [];
    for (let i = 0; i < count; i++) {
      const color = PALETTE[i % PALETTE.length];
      const angle = Math.random() * Math.PI * 2;
      const speed = 0.12 + Math.random() * 0.24;
      particles.push({
        x: Math.random() * width,
        y: Math.random() * height,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed,
        r: 1.15 + Math.random() * 1.45,
        baseAlpha: 0.22 + Math.random() * 0.26,
        pulseSpeed: 0.0005 + Math.random() * 0.0009,
        phase: Math.random() * Math.PI * 2,
        color,
      });
    }
  }

  function resize() {
    width = window.innerWidth;
    height = window.innerHeight;
    dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    canvas.width = Math.max(1, Math.round(width * dpr));
    canvas.height = Math.max(1, Math.round(height * dpr));
    canvas.style.width = width + "px";
    canvas.style.height = height + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (particles.length !== particleBudget(width)) {
      seedParticles();
    }
  }

  function drawFrame(now) {
    rafId = 0;
    if (document.hidden || isReduced()) {
      ctx.clearRect(0, 0, width, height);
      return;
    }

    const dt = lastTime ? Math.min(34, now - lastTime) / 16.667 : 1;
    lastTime = now;

    ctx.clearRect(0, 0, width, height);
    const linkDist = width < 768 ? 115 : 148;
    const linkDistSq = linkDist * linkDist;
    const pointerDistSq = 185 * 185;

    // Update organic particle drift
    for (let i = 0; i < particles.length; i++) {
      const p = particles[i];
      p.x += p.vx * dt;
      p.y += p.vy * dt;

      // Subtle organic response near cursor (no jarring jump)
      if (pointer.active) {
        const dx = p.x - pointer.x;
        const dy = p.y - pointer.y;
        const d2 = dx * dx + dy * dy;
        if (d2 > 4 && d2 < pointerDistSq) {
          const d = Math.sqrt(d2);
          const influence = (1 - d / 185) * 0.18 * dt;
          p.x += (dx / d) * influence;
          p.y += (dy / d) * influence;
        }
      }

      // Soft wrap around edges with margin
      if (p.x < -24) p.x = width + 24;
      else if (p.x > width + 24) p.x = -24;
      if (p.y < -24) p.y = height + 24;
      else if (p.y > height + 24) p.y = -24;
    }

    // Draw delicate neural connections with smooth quadratic distance fade
    ctx.lineWidth = 0.75;
    for (let i = 0; i < particles.length; i++) {
      const a = particles[i];
      for (let j = i + 1; j < particles.length; j++) {
        const b = particles[j];
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const d2 = dx * dx + dy * dy;
        if (d2 < linkDistSq) {
          const t = 1 - Math.sqrt(d2) / linkDist;
          const alpha = t * t * 0.16;
          if (alpha > 0.008) {
            ctx.strokeStyle = `rgba(114, 206, 247, ${alpha.toFixed(3)})`;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
          }
        }
      }
    }

    // Draw softly illuminated particles
    for (let i = 0; i < particles.length; i++) {
      const p = particles[i];
      const wave = 0.78 + 0.22 * Math.sin(now * p.pulseSpeed + p.phase);
      const alpha = p.baseAlpha * wave;
      const [r, g, b] = p.color;

      // Soft outer halo
      ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${(alpha * 0.24).toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r * 2.5, 0, Math.PI * 2);
      ctx.fill();

      // Core node
      ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fill();
    }

    rafId = requestAnimationFrame(drawFrame);
  }

  function start() {
    if (!rafId && !document.hidden && !isReduced()) {
      lastTime = 0;
      rafId = requestAnimationFrame(drawFrame);
    }
  }

  function stop() {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    if (isReduced()) {
      ctx.clearRect(0, 0, width, height);
    }
  }

  function syncReducedState() {
    if (isReduced() || document.hidden) stop();
    else start();
  }

  window.addEventListener("resize", resize, { passive: true });
  document.addEventListener("visibilitychange", syncReducedState, { passive: true });
  if (reducedMotionQuery.addEventListener) {
    reducedMotionQuery.addEventListener("change", syncReducedState);
  }
  document.addEventListener(
    "pointermove",
    (e) => {
      pointer.x = e.clientX;
      pointer.y = e.clientY;
      pointer.active = true;
    },
    { passive: true }
  );
  document.addEventListener(
    "pointerleave",
    () => {
      pointer.active = false;
    },
    { passive: true }
  );

  resize();
  syncReducedState();

  window.__IR_BG_ENGINE__ = {
    start,
    stop,
    syncReducedState,
  };
})();

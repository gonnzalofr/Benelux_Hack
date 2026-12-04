// Screen modes (app/API.md "Screen mode"): the server says what this page shows, so the tablet
// opens one URL once, goes full screen once, and scripts switch it from the laptop:
//   app      the tap app (index.html)
//   board    the ChArUco calibration board, pixel-exact (like scripts/board_server.py)
//   latency  the time-coded ArUco clock marker (like scripts/latency_page.py)
//   blank    a black screen
//   centre   a white screen with thin crosshairs and a red centre dot (alignment)
//   probe    a calm screen for the calibrations (scripts/tablet_probe.py, the 4-corner fit): it
//            does not change per probe pass: black, no text, touches as red dots; with "calib"
//            info also every planned target in white (see "calibration targets" below)
// Touches are sent as trial taps only in "app" and "probe"; the other modes ignore them.
// Everything happens in this one document (no reload, no iframe), so full screen is kept.
// Uses index.html's globals: displayMode(), enterFullscreen(), fullscreenAsked and onTouch().
(() => {
  const $ = (id) => document.getElementById(id);
  const layer = $("screenLayer");
  let mode = "app";  // active layer mode (blocks trial taps at once in a mode that takes none)
  let shownMode = "app";  // last mode whose content finished rendering
  let shownVersion = null;  // last server version whose content finished rendering
  let pendingVersion = null;  // server version currently being rendered (null = retryable)
  let polling = false;
  window.currentScreenMode = () => mode;
  // The modes that send touches to the server as trial taps (TAP_MODES in server.py).
  const takesTouches = (m) => m === "app" || m === "probe";
  window.screenTakesTouches = () => takesTouches(mode);

  // ---- board: ask the server for a board image of exactly the viewport's physical pixels ----
  let hideTimer = null;
  let boardGeneration = 0;  // id of the newest showBoard() call
  async function showBoard() {
    const generation = ++boardGeneration;
    const dpr = window.devicePixelRatio || 1, cw = innerWidth, ch = innerHeight;
    const w = Math.round(cw * dpr), h = Math.round(ch * dpr), display = displayMode();
    // Save results/board.json only once this page was tapped: it is the tablet, not a laptop
    // tab someone opened to look.
    const armed = fullscreenAsked;
    const q = new URLSearchParams({ w, h, css_w: cw, css_h: ch, dpr, display,
                                    save: armed ? 1 : 0, t: Date.now() });
    const hint = $("boardHint");
    try {
      const r = await fetch("/board.png?" + q, { cache: "no-store" });
      if (!r.ok) {
        let message = "HTTP " + r.status;
        try { const body = await r.json(); if (body && body.message) message = body.message; } catch (_) {}
        throw new Error(message);
      }
      if (mode !== "board" || generation !== boardGeneration) return;
      const blob = await r.blob();
      if (mode !== "board" || generation !== boardGeneration) return;
      const img = $("boardImg");
      const prevSrc = img.src;
      img.src = URL.createObjectURL(blob);
      if (prevSrc && prevSrc.startsWith("blob:")) URL.revokeObjectURL(prevSrc);
      img.style.width = cw + "px"; img.style.height = ch + "px";
      if (typeof img.decode === "function") {
        try { await img.decode(); } catch (_) {}
        if (mode !== "board" || generation !== boardGeneration) return;
      }
      const full = display !== "browser";
      hint.textContent = cw + "x" + ch + " CSS px x " + dpr + " = " + w + "x" + h + " px, "
        + display + ", square " + r.headers.get("X-Square-Mm") + " mm"
        + (armed ? " - saved" : " - tap to go full screen and save")
        + (full ? "" : " - NOT FULL SCREEN");
      hint.style.color = full && armed ? "#52525b" : "#b91c1c";
      if (pendingVersion !== null) { shownVersion = pendingVersion; shownMode = "board"; }
    } catch (e) {
      if (mode !== "board" || generation !== boardGeneration) return;
      hint.textContent = "board failed: " + e.message;
      hint.style.color = "#b91c1c";
      if (shownVersion !== pendingVersion) pendingVersion = null;
    }
    if (mode !== "board" || generation !== boardGeneration) return;
    hint.hidden = false;
    clearTimeout(hideTimer);
    if (displayMode() !== "browser" && armed) hideTimer = setTimeout(() => { hint.hidden = true; }, 5000);
  }

  // ---- latency: marker floor(laptop_ms / slot) % n, synced to the laptop clock (/time) ----
  let markers = null, offset = null, rtt = null, shownId = -1, syncTimer = null, raf = null;
  let clockGeneration = 0;
  async function sync(samples) {
    let best = null;
    for (let i = 0; i < samples; i++) {
      const t0 = performance.now();
      const r = await fetch("/time?n=" + Math.random(), { cache: "no-store" });
      if (!r.ok) throw new Error("HTTP " + r.status);
      const server = (await r.json()).ms;
      const t1 = performance.now();
      if (typeof server !== "number" || !Number.isFinite(server)) throw new Error("bad time");
      if (best === null || t1 - t0 < best.rtt) best = { rtt: t1 - t0, offset: server - (t0 + t1) / 2 };
    }
    offset = best.offset; rtt = best.rtt;
  }
  function layoutCanvas() {
    const c = $("clock"), dpr = window.devicePixelRatio || 1;
    c.width = Math.round(innerWidth * dpr); c.height = Math.round(innerHeight * dpr);
    c.style.width = innerWidth + "px"; c.style.height = innerHeight + "px";
    shownId = -1;
  }
  function drawMarker(id) {
    const c = $("clock"), ctx = c.getContext("2d");
    const bits = markers.bits[id], n = bits.length, W = c.width, H = c.height;
    const cell = Math.floor(Math.min(W, H) / (n + 2));  // one white cell of quiet zone each side
    const x0 = Math.floor((W - cell * n) / 2), y0 = Math.floor((H - cell * n) / 2);
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#000";
    for (let r = 0; r < n; r++)
      for (let col = 0; col < n; col++)
        if (!bits[r][col]) ctx.fillRect(x0 + col * cell, y0 + r * cell, cell, cell);
  }
  function drawCurrentMarker() {
    if (offset === null || !markers) return false;
    const id = ((Math.floor((performance.now() + offset) / markers.slot_ms) % markers.n) + markers.n) % markers.n;
    if (id !== shownId) {
      drawMarker(id); shownId = id;
      const padded = String(id).padStart(2, "0");
      $("clockInfo").textContent = "ID " + padded + " · RTT " + rtt.toFixed(1) + " ms";
    }
    return true;
  }
  function tick() {
    raf = null;
    if (mode !== "latency") return;
    drawCurrentMarker();
    raf = requestAnimationFrame(tick);
  }
  async function startClock() {
    const generation = ++clockGeneration;
    layoutCanvas();
    try {
      if (!markers) {
        const r = await fetch("/api/latency_markers", { cache: "no-store" });
        let data = null;
        try { data = await r.json(); } catch (_) {}
        if (!r.ok) throw new Error((data && data.message) || "HTTP " + r.status);
        if (!data || !data.bits) throw new Error((data && data.message) || "no markers");
        markers = data;
      }
      if (mode !== "latency" || generation !== clockGeneration) return;
      if (offset === null) await sync(12);
    } catch (e) {
      if (mode !== "latency" || generation !== clockGeneration) return;
      $("clockInfo").textContent = "clock failed: " + e.message;
      if (shownVersion !== pendingVersion) pendingVersion = null;
      return;
    }
    if (mode !== "latency" || generation !== clockGeneration) return;
    drawCurrentMarker();
    if (pendingVersion !== null) { shownVersion = pendingVersion; shownMode = "latency"; }
    if (!syncTimer) syncTimer = setInterval(() => sync(6).catch(() => {}), 10000);
    if (!raf) raf = requestAnimationFrame(tick);
  }
  function stopClock() {
    ++clockGeneration;
    clearInterval(syncTimer); syncTimer = null;
    if (raf) cancelAnimationFrame(raf);
    raf = null;
  }

  // ---- calibration targets on the probe screen (GET /api/screen "calib", app/API.md) ----
  // calib = {kind, step, steps, targets: [{x, y}, ...] | null, marker: {x, y} | null,
  //          points: [{step, marker, touch: {x, y}}], ...}, all positions normalised 0..1.
  // Pure black with no text: every target of the plan as thin white rings and a fine crosshair
  // (upcoming faint, active full white and slowly breathing, done dimmed) and every touch as a
  // red dot. Redrawn only when the server's calib_version changes (a new step or a touch).
  let calib = null;  // what the server says now (null: the plain black probe screen)
  let calibVersion = null;
  const SHOW_GRID = false;  // a barely visible 10 mm grid, off by default
  const whole = (v) => Math.round(Number(v)) || 0;

  // The plan: one spot per step, or only this step's marker when there is no plan.
  function planOf(c) {
    if (Array.isArray(c.targets) && c.targets.length)
      return c.targets.map((t, i) => ({ step: i + 1, at: t }));
    return c.marker ? [{ step: whole(c.step), at: c.marker }] : [];
  }

  // The SVG drawing: numbers only, so plain markup is safe.
  function calibDrawing(W, H) {
    const out = [];
    const step = whole(calib.step);
    const points = (Array.isArray(calib.points) ? calib.points : []).filter((p) => p && p.touch);
    const touched = new Set(points.map((p) => p.step));
    const el = (name, attrs) => {
      let s = "<" + name;
      for (const k in attrs) s += " " + k + '="' + attrs[k] + '"';
      out.push(s + "/>");
    };
    if (SHOW_GRID) {
      const mmPerPx = Number(calib.mm_per_px);
      const mm10 = 10 * (mmPerPx > 0 ? 1 / (mmPerPx * (window.devicePixelRatio || 1)) : W / 227);
      const grid = { stroke: "#fff", "stroke-opacity": 0.06, "stroke-width": 1,
                     "shape-rendering": "crispEdges" };
      for (let k = -Math.floor(W / 2 / mm10); W / 2 + k * mm10 <= W; k++) {
        const x = Math.round(W / 2 + k * mm10) + 0.5;
        el("line", Object.assign({ x1: x, y1: 0, x2: x, y2: H }, grid));
      }
      for (let k = -Math.floor(H / 2 / mm10); H / 2 + k * mm10 <= H; k++) {
        const y = Math.round(H / 2 + k * mm10) + 0.5;
        el("line", Object.assign({ x1: 0, y1: y, x2: W, y2: y }, grid));
      }
    }
    // Every target: two thin concentric rings and a fine crosshair with an open centre.
    for (const t of planOf(calib)) {
      const x = t.at.x * W, y = t.at.y * H;
      const state = touched.has(t.step) ? "done" : t.step === step ? "active" : "next";
      const opacity = { next: 0.38, active: 1, done: 0.6 }[state];
      const width = state === "active" ? 2 : 1;
      out.push('<g class="target ' + state + (state === "active" ? " breathe" : "")
        + '" opacity="' + opacity + '" fill="none" stroke="#fff" stroke-width="' + width + '">');
      el("circle", { cx: x, cy: y, r: 22 });
      el("circle", { cx: x, cy: y, r: 10 });
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        el("line", { x1: x + dx * 4, y1: y + dy * 4, x2: x + dx * 32, y2: y + dy * 32 });
      }
      out.push("</g>");
    }
    // Every touch of this calibration: a solid red dot.
    for (const p of points) {
      el("circle", { class: "hit", cx: p.touch.x * W, cy: p.touch.y * H, r: 4.5, fill: "#ff2b2b" });
    }
    return out.join("");
  }

  function renderCalib() {
    const svg = $("calibSvg");
    if (!svg || !calib) return;
    svg.setAttribute("viewBox", "0 0 " + innerWidth + " " + innerHeight);
    svg.innerHTML = calibDrawing(innerWidth, innerHeight);
  }

  // Show the plain black probe screen or the calibration targets, whichever the server says.
  function applyCalib() {
    const stepping = mode === "probe" && calib !== null;
    layer.className = mode + (stepping ? " calib" : "");
    $("probeView").hidden = mode !== "probe" || stepping;
    const view = $("calibView");
    if (view) view.hidden = !stepping;
    if (stepping) renderCalib();
  }

  // ---- switching ----
  function show(newMode, targetVersion) {
    mode = newMode;
    pendingVersion = targetVersion;
    layer.hidden = mode === "app";
    $("boardView").hidden = mode !== "board";
    $("clockView").hidden = mode !== "latency";
    $("centreView").hidden = mode !== "centre";
    applyCalib();  // sets the layer's class and the probe / calibration views
    // Red touch dots drawn on the probe screen belong to the calibration that just ended.
    document.querySelectorAll("#screenLayer .touch").forEach((el) => el.remove());
    if (mode !== "latency") stopClock();
    if (mode !== "board") ++boardGeneration;
    if (mode === "latency") startClock();
    else if (mode === "board") showBoard();
    else { shownVersion = targetVersion; shownMode = mode; }
    if (typeof showViewport === "function") showViewport();
  }

  // Ask the server which mode to show, ~4 times a second, telling it what is shown now.
  async function poll() {
    if (polling) return;
    polling = true;
    try {
      const params = {
        shown: shownVersion === null ? -1 : shownVersion,
        mode: shownMode,
        display: displayMode(),
        touch: takesTouches(shownMode) ? 1 : 0,
      };
      if (innerWidth > 0 && innerHeight > 0) {
        params.w = innerWidth;
        params.h = innerHeight;
      }
      const q = new URLSearchParams(params);
      const r = await fetch("/api/screen?" + q, { cache: "no-store" });
      if (!r.ok) return;
      const data = await r.json();
      // A server without calibration steps sends no calib_version: then calib stays null.
      const calibChanged = data.calib_version !== calibVersion;
      if (calibChanged) {
        calibVersion = data.calib_version;
        calib = data.calib && typeof data.calib === "object" ? data.calib : null;
      }
      if (data.version !== shownVersion && data.version !== pendingVersion) {
        show(data.mode, data.version);
      } else if (calibChanged) {
        applyCalib();  // a new step or a touch: redraw only the calibration picture
      }
    } catch (e) {
      // Server not reachable: keep showing what we have; index.html's status line says so.
    } finally {
      polling = false;
    }
  }

  // A tap on the board / clock / blank / centre screen: the first one goes full screen (like the
  // app), later ones toggle the board's info line. Never a trial tap: the layer covers the app.
  layer.addEventListener("click", () => {
    const first = !fullscreenAsked;
    enterFullscreen();
    if (navigator.wakeLock) navigator.wakeLock.request("screen").catch(() => {});
    if (mode === "board") {
      if (first) showBoard(); else $("boardHint").hidden = !$("boardHint").hidden;
    }
  });
  // The probe screen covers the app, so the stylus lands on this layer: hand the touch to the
  // app's own onTouch() (index.html), which sends it for the current trial like any other tap.
  layer.addEventListener("pointerdown", (ev) => { if (mode === "probe") onTouch(ev); });
  const relayout = () => setTimeout(() => {
    if (mode === "board") showBoard();
    if (mode === "latency") { layoutCanvas(); drawCurrentMarker(); }
    if (mode === "probe") renderCalib();
  }, 300);
  window.addEventListener("resize", relayout);
  document.addEventListener("fullscreenchange", relayout);
  document.addEventListener("webkitfullscreenchange", relayout);
  setInterval(poll, 250);
  poll();
})();

// Screen modes (app/API.md "Screen mode"): the server says what this page shows, so the tablet
// opens one URL once, goes full screen once, and scripts switch it from the laptop:
//   app      the tap app (index.html, the only mode whose taps are sent)
//   board    the ChArUco calibration board, pixel-exact (like scripts/board_server.py)
//   latency  the time-coded ArUco clock marker (like scripts/latency_page.py)
//   blank    a black screen
//   centre   a white screen with thin crosshairs and a red centre dot (alignment)
// Everything happens in this one document (no reload, no iframe), so full screen is kept.
// Uses index.html's globals: displayMode(), enterFullscreen() and fullscreenAsked.
(() => {
  const $ = (id) => document.getElementById(id);
  const layer = $("screenLayer");
  let mode = "app";  // active layer mode (blocks trial taps immediately when not "app")
  let shownMode = "app";  // last mode whose content finished rendering
  let shownVersion = null;  // last server version whose content finished rendering
  let pendingVersion = null;  // server version currently being rendered (null = retryable)
  let polling = false;
  window.currentScreenMode = () => mode;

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

  // ---- switching ----
  function show(newMode, targetVersion) {
    mode = newMode;
    pendingVersion = targetVersion;
    layer.hidden = mode === "app";
    layer.className = mode;
    $("boardView").hidden = mode !== "board";
    $("clockView").hidden = mode !== "latency";
    $("centreView").hidden = mode !== "centre";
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
      };
      if (innerWidth > 0 && innerHeight > 0) {
        params.w = innerWidth;
        params.h = innerHeight;
      }
      const q = new URLSearchParams(params);
      const r = await fetch("/api/screen?" + q, { cache: "no-store" });
      if (!r.ok) return;
      const data = await r.json();
      if (data.version !== shownVersion && data.version !== pendingVersion) {
        show(data.mode, data.version);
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
  const relayout = () => setTimeout(() => {
    if (mode === "board") showBoard();
    if (mode === "latency") { layoutCanvas(); drawCurrentMarker(); }
  }, 300);
  window.addEventListener("resize", relayout);
  document.addEventListener("fullscreenchange", relayout);
  document.addEventListener("webkitfullscreenchange", relayout);
  setInterval(poll, 250);
  poll();
})();

// Screen modes (app/API.md "Screen mode"): the server says what this page shows, so the tablet
// opens one URL once, goes full screen once, and scripts switch it from the laptop:
//   app      the tap app (index.html, the only mode whose taps are sent)
//   board    the ChArUco calibration board, pixel-exact (like scripts/board_server.py)
//   latency  the time-coded ArUco clock marker (like scripts/latency_page.py)
//   blank    a black screen
// Everything happens in this one document (no reload, no iframe), so full screen is kept.
// Uses index.html's globals: displayMode(), enterFullscreen() and fullscreenAsked.
(() => {
  const $ = (id) => document.getElementById(id);
  const layer = $("screenLayer");
  let mode = "app";  // what this page shows now
  let version = null;  // the server's screen version this page has drawn
  let polling = false;
  window.currentScreenMode = () => mode;

  // ---- board: ask the server for a board image of exactly the viewport's physical pixels ----
  let hideTimer = null;
  async function showBoard() {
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
      if (!r.ok) throw new Error((await r.json()).message || "HTTP " + r.status);
      if (mode !== "board") return;  // switched away while loading
      const img = $("boardImg");
      if (img.src) URL.revokeObjectURL(img.src);
      img.src = URL.createObjectURL(await r.blob());
      img.style.width = cw + "px"; img.style.height = ch + "px";
      const full = display !== "browser";
      hint.textContent = cw + "x" + ch + " CSS px x " + dpr + " = " + w + "x" + h + " px, "
        + display + ", square " + r.headers.get("X-Square-Mm") + " mm"
        + (armed ? " - saved" : " - tap to go full screen and save")
        + (full ? "" : " - NOT FULL SCREEN");
      hint.style.color = full && armed ? "#888" : "#c00";
    } catch (e) {
      hint.textContent = "board failed: " + e.message;
      hint.style.color = "#c00";
    }
    hint.hidden = false;
    clearTimeout(hideTimer);
    if (displayMode() !== "browser" && armed) hideTimer = setTimeout(() => { hint.hidden = true; }, 5000);
  }

  // ---- latency: marker floor(laptop_ms / slot) % n, synced to the laptop clock (/time) ----
  let markers = null, offset = null, rtt = null, shownId = -1, syncTimer = null, raf = null;
  async function sync(samples) {
    let best = null;
    for (let i = 0; i < samples; i++) {
      const t0 = performance.now();
      const r = await fetch("/time?n=" + Math.random(), { cache: "no-store" });
      const server = (await r.json()).ms;
      const t1 = performance.now();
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
  function tick() {
    raf = null;
    if (mode !== "latency") return;
    if (offset !== null && markers) {
      const id = Math.floor((performance.now() + offset) / markers.slot_ms) % markers.n;
      if (id !== shownId) {
        drawMarker(id); shownId = id;
        $("clockInfo").textContent = "id " + id + "  rtt " + rtt.toFixed(1) + " ms";
      }
    }
    raf = requestAnimationFrame(tick);
  }
  async function startClock() {
    layoutCanvas();
    try {
      if (!markers) markers = await (await fetch("/api/latency_markers")).json();
      if (!markers.bits) throw new Error(markers.message || "no markers");
      if (offset === null) await sync(12);
    } catch (e) {
      $("clockInfo").textContent = "clock failed: " + e.message;
      return;
    }
    if (mode !== "latency") return;
    if (!syncTimer) syncTimer = setInterval(() => sync(6).catch(() => {}), 10000);
    if (!raf) raf = requestAnimationFrame(tick);
  }
  function stopClock() {
    clearInterval(syncTimer); syncTimer = null;
    if (raf) cancelAnimationFrame(raf);
    raf = null;
  }

  // ---- switching ----
  function show(newMode) {
    mode = newMode;
    layer.hidden = mode === "app";
    layer.className = mode;
    $("boardView").hidden = mode !== "board";
    $("clockView").hidden = mode !== "latency";
    if (mode === "latency") startClock(); else stopClock();
    if (mode === "board") showBoard();
    if (typeof showViewport === "function") showViewport();
  }

  // Ask the server which mode to show, ~4 times a second, telling it what is shown now.
  async function poll() {
    if (polling) return;
    polling = true;
    try {
      const q = new URLSearchParams({ shown: version === null ? -1 : version, mode,
                                      display: displayMode(), w: innerWidth, h: innerHeight });
      const data = await (await fetch("/api/screen?" + q, { cache: "no-store" })).json();
      if (data.version !== version) { version = data.version; show(data.mode); }
    } catch (e) {
      // Server not reachable: keep showing what we have; index.html's status line says so.
    } finally {
      polling = false;
    }
  }

  // A tap on the board / clock / blank screen: the first one goes full screen (like the app),
  // later ones toggle the board's info line. Never a trial tap: the layer covers the app.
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
    if (mode === "latency") layoutCanvas();
  }, 300);
  window.addEventListener("resize", relayout);
  document.addEventListener("fullscreenchange", relayout);
  document.addEventListener("webkitfullscreenchange", relayout);
  setInterval(poll, 250);
  poll();
})();

# Full-Stack Architecture Audit & PR #59 Review (`gonnzalofr/Benelux_Hack`)

- **Audit Date:** 2026-12-04
- **Audited Base:** `origin/main` @ `2b74271` (`Chart: add ?ymax= outlier cap & active threshold pills; align Friday runbooks (#66)`)
- **Open PR Reviewed:** PR #59 (`gonnzalofr/calibration-mode`, base `c5c1167`)
- **Baseline Verification on `main` (`2b74271`):**
  - `ruff check .`: pass (0 warnings/errors)
  - `ruff format --check .`: pass (117 files formatted)
  - Local `pytest -q` (`lerobot` env, Python 3.12.16): `877 passed in 137.03s`
  - GitHub Actions CI `pytest -q` on `main` (run `47244758246`, bare `pip install pytest`): `678 passed, 85 skipped in 82.03s` (with `pytest.importorskip` skipping individual test functions and optional-dependency modules; adding `flask`, `numpy`, and `pillow` in PR #67 raised CI passed count from `678` to `834` — `+82` previously skipped + `74` new tests — with `56` skips remaining for `cv2`/`torch`/`av`)

---

## 1. Executive Summary & Layer Scorecard

`Benelux_Hack` has a remarkably strong engineering core for a hackathon codebase: defense-in-depth Dobot safety (`dobot.py`, `tablet_probe.py`, `bump_pause.py`), an inventive 4-instrument iPad kiosk (`app/server.py`, `board.py`, `latency.py`), cleanly factored online RLS/map/neural correctors (`bench.py`, `neural_corrector.py`), thorough Jetson streaming/service design (`wendy_camera.py`, `jetson/dobot_service/`), and disciplined commit-guard & gitleaks CI hooks.

However, the audit uncovered **two blocking defects in open PR #59**, a **major CI coverage blind spot** (bare `pip install pytest` ran only `678` tests on `main` with `85` skips via `pytest.importorskip`), **safety/math invariant gaps** in Layer 1 (`clamp_to_limits` passing `NaN` through, singular `Affine.inverse()` raising raw `ZeroDivisionError`, non-atomic `TabletFrame.save()`), **unvalidated/TOCTOU endpoints** in `app/server.py`, **ambient-proxy & URL validation inconsistencies** across HTTP clients (`vlm_grab.py`, `screen.py`), and **port collision + server shutdown hygiene gaps** (`camera_view.py` colliding with VLM tunnel on port `8090`, missing `daemon_threads` and handler timeouts on local servers).

| Layer | Scope | Score (1–10) | Primary Strengths | Primary Gaps |
| --- | --- | :---: | --- | --- |
| **Layer 1** | Core robotics, control, calibration, correctors (`src/benelux_hack/`, `jetson/`) | **8.2 / 10** | Strong Dobot workspace/floor/stop-path safety, `OutlierGate` innovation+debounce, pure-NumPy `NeuralCorrector`, solid Jetson sync service | `arm.clamp_to_limits` passes `NaN`; `Affine.inverse` raises `ZeroDivisionError`; unvalidated RLS/EMA hyperparams; non-atomic `TabletFrame.save()`; `RemoteDobotArm` missing `recover()` & hover check parity |
| **Layer 2** | Tablet app, live chart, visual sim, camera viz, HF Space (`app/`, `chart/`, `viz/`, `space/`) | **7.5 / 10** | Clean single-URL iPad kiosk, strong `live_chart.py` loopback+CSRF pause guard, zero-CDN offline pitch decks | `app/server.py` `POST /api/tap` TOCTOU & missing input validation (can poison `taps.csv` and DoS `GET /api/taps`); `camera_view.py` default port `8090` collides with VLM; missing `daemon_threads`/`timeout` on 3 local servers |
| **Layer 3** | Security, network/port hygiene, CI, hooks, testing (`.github/`, `.githooks/`, `tests/`, `pyproject.toml`) | **7.4 / 10** | Commit guard + gitleaks in CI, 877 passing tests locally, `preflight.open_http` shared proxy/redirect policy | CI installs only `pytest` (`678 passed, 85 skipped` on `main`, skipping Flask/NumPy/Pillow suites); `vlm_grab.py` & `screen.py` bypass `preflight.open_http`/`validate_http_url`; `camera_view.py` lacks loopback `Host` check on `POST`; minimal `pyproject.toml` |
| **Layer 4** | Open issues (#3, #4, #6, #8, #9, #14, #22, #45) & backlog hygiene | **8.0 / 10** | Clear issue tracking, honest sim-vs-hardware separation in `REVIEW_OF_APPROACH.md` and runbooks | Software tasks on #6/#8/#9/#22 are largely done while real Friday hardware closure remains the critical path; PR #59 needs conflict+bug fix for #45 |
| **Overall** | **Full-Stack Architecture** | **7.8 / 10** | Production-minded safety & test culture | Fix PR #59 blockers, close Layer 1/3 invariants & CI skip gap, then focus 100% on real hardware runs |

---

## 2. Open PR #59 Review (`gonnzalofr/calibration-mode`)

### Explicit Verdict: **`REQUEST_CHANGES`**

- **PR:** `#59` — *Calibration mode: 4-corner iPad screen + bench calibration flow*
- **Head branch:** `gonnzalofr/calibration-mode` (based on `c5c1167`, 10 files changed, `+811 / -40`)
- **Files touched by PR #59:** `app/API.md`, `app/server.py`, `app/static/index.html`, `docs/SETUP_AND_CALIBRATION.md`, `docs/TAP_BENCH.md`, `scripts/run_tap_bench.py`, `src/benelux_hack/bench_app.py`, `tests/test_app_screen.py`, `tests/test_app_server.py`, `tests/test_bench_app.py`.
- **GitHub Merge State:** `mergeable: CONFLICTING`, `mergeStateStatus: DIRTY` (verified via `git merge-tree --write-tree origin/main FETCH_HEAD`).
- **CI Checks on PR #59's stale base:** `lint` SUCCESS, `CodeRabbit` SUCCESS (with actionable Major comments), Copilot review skipped (quota).

### What PR #59 Does Well
- Implements the full 4-corner calibration contract cleanly across `app/API.md`, `app/server.py`, `app/static/index.html`, `src/benelux_hack/bench_app.py`, and `scripts/run_tap_bench.py`.
- Properly isolates calibration touches into `results/calibration.csv` (preventing pollution of `results/taps.csv` and the live chart).
- Enforces viewport-change detection (`expected_screen_px`) during calibration and subsequent trials so a Safari address-bar shift stops the run instead of silently skewing coordinates by ~14 mm.

### Blocking Findings (Must Fix Before Merge)

1. **`[BLOCKER]` Merge conflict in `scripts/run_tap_bench.py` (`origin/main` vs PR #59)**
   - PR #59 branched before PR #60 (Safe Bump Pause) refactored `scripts/run_tap_bench.py:run()` to call `_run_trial_with_retries(...)` (`scripts/run_tap_bench.py:228-291`) instead of `run_app_trial_with_retries(...)` directly.
   - PR #59 adds `expected_screen_px=expected_screen_px` to the `run_app_trial_with_retries(...)` call inside `run()`.
   - **Required fix:** Rebase PR #59 onto `origin/main` and thread `expected_screen_px: tuple[int, int] | None = None` through `_run_trial_with_retries(...)` on **both** its fast path (`tap_retries == 0`) and retry loop (`tap_retries > 0`).

2. **`[BLOCKER]` Test overwrites working-tree `results/tablet_frame.json` (`tests/test_bench_app.py`, PR #59 diff line ~2122)**
   - `test_run_stops_immediately_when_viewport_changes_after_calibration` calls `script.run(..., None, ...)` with `tablet=None` and `calibrate=True`.
   - In `scripts/run_tap_bench.py:325`, `if tablet is None: frame.save()` writes directly to the repo's default `DEFAULT_FRAME` (`results/tablet_frame.json`), silently clobbering any real hardware calibration file whenever `pytest` runs!
   - **Required fix:** Pass the fake `tablet` object (with `bump_at=None`) instead of `None`, or monkeypatch `TabletFrame.save` to redirect writes to `tmp_path`.

### Non-Blocking / Should-Fix Findings in PR #59

3. **`[SHOULD-FIX]` `GET /api/calibration` crashes on legacy CSV schema & scans unbounded CSV under global `lock` (`app/server.py`, PR #59 lines 328-340, 655-678)**
   - `GET /api/calibration` reads `calibration.csv` without calling `archive_old_calibration()` first; if an older/corrupted `calibration.csv` lacks expected columns, `format_calibration_tap()` raises `KeyError` (HTTP 500).
   - Both `new_calibration_id()` and `GET /api/calibration` re-read the entire `calibration.csv` while holding the global `lock`.
4. **`[SHOULD-FIX]` Local timezone offset `+` in `calibration_id` (`app/server.py`)**
   - `cal_id` uses `datetime.now().astimezone().isoformat(timespec="seconds")` which contains `+01:00`. `AppClient.calibration()` uses `urlencode` (safe), but manual `curl` or browser queries without URL-encoding turn `+` into a space, yielding HTTP 404. Prefer UTC `Z` or `strftime("%Y-%m-%dT%H:%M:%SZ")`.
5. **`[SHOULD-FIX]` Multi-client session contention & post-restart calibration tap fallback (`app/server.py`, `app/static/index.html`)**
   - A concurrent `POST /api/next {"calibration": true, "corner": 0}` silently replaces `active_calibration_id` for an in-progress calibration session.
   - After server restart or `TRIAL_HISTORY_SIZE` (1000) eviction, a late calibration tap falls through to `taps.csv` because `POST /api/tap` does not carry `calibration: true` from the page.
6. **`[INFO]` Merge-Conflict Avoidance in This Audit PR**
   - To avoid creating merge conflicts for PR #59, **this audit PR intentionally avoids editing all 10 files touched by PR #59**. The `app/server.py` and `bench_app.py` hardening items identified below are documented for immediate follow-up once PR #59 lands (or directly on PR #59's branch).

---

## 3. Multi-Layer Architectural Audit of `main` (`2b74271`)

### Layer 1: Core Robotics, Control, Calibration & Neural Corrector (`src/benelux_hack/`, `jetson/`) — **8.2 / 10**

| Severity | Tag | Location | Finding & Concrete Risk | Status |
| :---: | --- | --- | --- | --- |
| **P0** | `[SAFE-AUTO]` | `src/benelux_hack/arm.py:53-71` | **`clamp_to_limits` silently passes `NaN` through!** In Python, `min(max(float("nan"), low), high)` evaluates to `nan` (because `nan > low` is `False`, `max` returns `nan`, and `nan < high` is `False`, `min` returns `nan`). Also `bool` values (`True`→`1.0`) pass `clamp_to_limits` and `check_workspace`, and `MotionLimits` never validates `max_joint_speed > 0` or `workspace_min <= workspace_max`. Violates `REVIEW.md` rule 3 (joint limits enforced before every command). | **Fixed in this PR (TDD)** |
| **P1** | `[SAFE-AUTO]` | `src/benelux_hack/bench.py:172-176` | `Affine.inverse()` divides by `det` without checking finiteness or `abs(det) <= 1e-12`, raising raw `ZeroDivisionError` (or producing `NaN`/`Inf`) on singular or degenerate transforms instead of `ValueError`. | **Fixed in this PR (TDD)** |
| **P1** | `[SAFE-AUTO]` | `src/benelux_hack/bench.py:232-244` | `TabletFrame.from_dict()` accepts `NaN`/`Inf`/`bool` affine coefficients and non-positive `size_px`; `TabletFrame.save()` uses non-atomic `path.write_text(...)` without `allow_nan=False` (can leave a half-written JSON file if interrupted while `camera_view.py` reads `results/tablet_frame.json`). | **Fixed in this PR (TDD)** |
| **P1** | `[SAFE-AUTO]` | `src/benelux_hack/bench.py:355-366, 400-425` | `MeanOffsetCorrector.__init__` does not validate `alpha` (`0 < alpha <= 1`, finite, non-bool); `AffineCorrector.__init__` does not validate `centre` (finite pair), `scale_mm > 0`, `0 < forgetting <= 1`, `prior > 0`, or reject `bool` in guard limits/jump thresholds. Invalid values cause silent `ZeroDivisionError` or numerical blow-up during RLS updates. | **Fixed in this PR (TDD)** |
| **P1** | `[SAFE-AUTO]` | `src/benelux_hack/vlm_grab.py:91-99, 797` | `VLMGrabClient._call()` uses raw `urllib.request.urlopen` instead of `preflight.open_http`: any ambient `HTTP_PROXY`/`HTTPS_PROXY` hijacks loopback SSH tunnels (`http://127.0.0.1:8090`). `_validate_http_url()` also allows embedded URL credentials (`user:pass@host`) and out-of-range ports (unlike `preflight.validate_http_url`). | **Fixed in this PR (TDD)** |
| **P1** | `[SAFE-AUTO]` | `src/benelux_hack/dobot.py:701` | `PydobotDevice.__init__` opens `serial.Serial(port, baudrate=115200)` with no read/write `timeout` (blocking indefinitely if USB serial stalls mid-packet). Leaving unchanged without live Dobot verification to avoid breaking `pydobot` packet timing on hardware; verify on bench. | `[HARDWARE/HUMAN-GATED]` |
| **P2** | `[SAFE-AUTO]` | `src/benelux_hack/dobot.py:119-129` | `Workspace.check()` accepts Python `bool` (`isinstance(True, int)`) as coordinate values (`1.0`/`0.0`). | Backlog (P2) |
| **P2** | `[SAFE-AUTO]` | `src/benelux_hack/remote_dobot.py:140-265`, `src/benelux_hack/bump_pause.py:202-206` | `RemoteDobotArm` lacks `recover()` and `approach()` parity with `DobotArm` (silently disabling `--tap-retries` recovery on `DobotError` via Jetson), and `bump_pause.verify_parked()` always returns `paused_unverified` for `RemoteDobotArm` because `arm.tablet` is `None` (even though Jetson `/health` returns `tablet.surface_z`). | Backlog (P2) |
| **P2** | `[SAFE-AUTO]` | `src/benelux_hack/neural_corrector.py:1279-1288`, `scripts/run_tap_bench.py:163` | On `OutlierGate` `debounced_step` (>25 mm jump), `NeuralCorrector.update` appends the post-bump tap without clearing pre-bump `_history` (training only saw 3–10 mm bumps). Also `run_tap_bench.py:163` did not pass the calibrated tablet `centre` to `NeuralCorrector` (hardcoded `(220, 0)`). | `run_tap_bench.py` calibrated `centre` **Completed post-PR-#59 (TDD)**; `_history` reset in Backlog (P2) |
| **P2** | `[SAFE-AUTO]` | `src/benelux_hack/bench.py:374-382` | `MeanOffsetCorrector.update` still filters outliers by raw `distance(command, touch)` rather than `OutlierGate` (a persistent offset > `max_outlier_mm` permanently locks out learning). | Backlog (P2) |
| **P2** | `[SAFE-AUTO]` | `src/benelux_hack/vision.py:149` | `_write_json()` uses non-atomic `write_text()` without `allow_nan=False` (contrast with `board.save_board_record`). | Backlog (P2) |
| **P3** | `[SAFE-AUTO]` | `scripts/dobot_check.py`, `scripts/dobot_grid_test.py` | Neither supports `DOBOT_URL` (`RemoteDobotArm`), only local `DOBOT_PORT` (inconsistent with `tablet_probe.py` and `run_tap_bench.py`). | Backlog (P3) |

---

### Layer 2: Tablet App, Live Chart, Visual Sim, Camera Viz & Space (`app/`, `chart/`, `viz/`, `space/`) — **7.5 / 10**

| Severity | Tag | Location | Finding & Concrete Risk | Status |
| :---: | --- | --- | --- | --- |
| **P1** | `[SAFE-AUTO]` | `app/server.py` (`POST /api/tap`, `GET /api/taps`) | **`POST /api/tap` TOCTOU race & missing payload validation:** (1) `screen["mode"]` was checked under `lock`, released, and re-acquired — a concurrent `POST /api/screen` switch to `"board"` could race and still record a tap. (2) `request.get_json(force=True)` did not verify `isinstance(data, dict)`, `touch["x"]`/`touch["y"]` were not validated as finite non-bool JSON numbers, `trial_id` was not validated as non-bool `int` (non-int `"abc"` could poison `taps.csv` and break `GET /api/taps` with HTTP 500), and non-dict `touch_px`/`screen_px` crashed with `AttributeError`. | **Completed post-PR-#59 (TDD)** — single-lock atomic mode check + strict payload validation, `MAX_CONTENT_LENGTH` 413 JSON, corrupted-row resilience in `GET /api/taps` |
| **P1** | `[SAFE-AUTO]` | `app/server.py` (`/api/screen`, `/api/latency_markers`, `APP_PORT`) | `POST /api/screen` raised HTTP 500 `AttributeError` on JSON array payloads like `[1]`; `GET /api/screen` accepted `nan`/`inf`/invalid params into `shown`; `GET /api/latency_markers` performed unlocked lazy global init; `APP_PORT` lacked `[1, 65535]` range check. | **Completed post-PR-#59 (TDD)** — `parse_json_object`, strict `GET /api/screen` param validation, `latency_markers_lock`, `default_port()` range check |
| **P1** | `[SAFE-AUTO]` | `scripts/camera_view.py:8, 70`, `docs/CAMERA_VIEW.md:23` | **Port 8090 collision:** `camera_view.py` defaults to `DEFAULT_PORT = 8090`, directly colliding with `VLM_TUNNEL_PORT = 8090` (`vlm_server.py`, `vlm_grab.py`), even though `preflight.py:58` defines `CAMERA_VIEW_PORT = 8080` and `DEMO_SCRIPT.md:208` instructs using `--port 8080`. | **Fixed in this PR (TDD)** — changed default to `8080` & updated doc |
| **P1** | `[SAFE-AUTO]` | `scripts/camera_view.py:436-499` | Missing `Handler.timeout`, missing loopback `Host` check on `POST` (DNS-rebinding exposure on `/api/save_pose` and `/api/snapshot` when bound to loopback), and permissive `int(raw_len)` on `Content-Length` (accepts Unicode digits / leading `+` / whitespace). | **Fixed in this PR (TDD)** |
| **P1** | `[SAFE-AUTO]` | `scripts/sim_bench_view.py:312-393` | Missing `server.daemon_threads = True` (can hang Ctrl+C shutdown), missing `Handler.timeout`, permissive `Content-Length` parsing, and `float(body.get("shift_mm", 4.0))` / `_parse_target` accept Python `bool` (`True`→`1.0`). | **Fixed in this PR (TDD)** |
| **P1** | `[SAFE-AUTO]` | `scripts/board_server.py:92-153`, `scripts/latency_page.py:109-142`, `scripts/live_chart.py:180-187` | `board_server.py` and `latency_page.py` omit `server.daemon_threads = True` and `Handler.timeout`; `latency_page.py` omits `server.server_close()` in `finally` and `LATENCY_PORT` range check; `live_chart.py:default_port()` does not validate `1 <= port <= 65535`. | **Fixed in this PR (TDD)** |
| **P2** | `[SAFE-AUTO]` | `scripts/sim_bench_view.py:50` | `DEFAULT_PORT = 8070` matches `jetson/dobot_service/app.py` (`8070`). Low impact in normal use (Jetson runs remote), but worth noting if running Dobot service locally. Also `sim_bench_view.py` only exposes `("none", "offset", "affine")` (missing `"map"`). | Backlog (P2) |
| **P2** | `[SAFE-AUTO]` | `app/objects.json:1-7` | All 5 demo object grab points cluster within `r <= 29.8 mm` of screen centre (`0.37..0.63, 0.50..0.54`), limiting rotational/scale leverage during live demos (already documented in `REVIEW_OF_APPROACH.md`). | Backlog (P2) / Demo tuning |
| **P2** | `[SAFE-AUTO]` | `app/static/index.html` | `wakeLock` was not requested in `app` mode; `onTouch` did not filter secondary pointers (`ev.isPrimary === false`); `#controls` sits inside tap area (mitigated operationally via iOS Guided Access + Auto-Lock Never in `DEMO_SCRIPT.md:54-58`). | **Completed post-PR-#59 (TDD)** — `wakeLock` requested on `enterFullscreen()` and `ev.isPrimary === false` ignored |

---

### Layer 3: Security, Input Validation, Network/Port Hygiene, CI/Hooks/Testing — **7.4 / 10**

| Severity | Tag | Location | Finding & Concrete Risk | Status |
| :---: | --- | --- | --- | --- |
| **P0** | `[SAFE-AUTO]` | `.github/workflows/ci.yml:41-46` | **CI Coverage Blind Spot (optional-dependency skips):** CI ran `python -m pip install pytest` only (`678 passed, 85 skipped` on `main` run `47244758246`, where `pytest.importorskip` skipped tests per-function and skipped whole optional-dep modules including `test_app_server.py`, `test_bench_vlm_retry.py`, `test_demo_preflight.py`, `test_doctor.py`, `test_morning_setup.py`, `test_outlier_gate.py`, and Pillow/NumPy tests). Regressions in `app/server.py`, `preflight.py`, `morning_setup.py`, and `neural_corrector.py` could merge green in CI without running. Installing `flask`, `numpy`, and `pillow` raised CI passed count from `678` to `834` (`+82` previously skipped + `74` new tests; `56` remaining skips for `cv2`/`torch`/`av`). | **Fixed in this PR** — install lightweight `pytest flask numpy pillow` wheels in CI (~5–10 s) |
| **P1** | `[SAFE-AUTO]` | `src/benelux_hack/screen.py:26-59` | `_request()` uses raw `urllib.request.urlopen` with **no URL scheme check** (allows `file://` if untrusted `--server` or `APP_URL` is passed), no ambient-proxy bypass for loopback (`127.0.0.1:5000`), unbounded `reply.read()`, unclosed `HTTPError`, and unvalidated `APP_PORT`. | **Fixed in this PR (TDD)** — routed through `preflight.validate_http_url` & `preflight.open_http` + bounded reads |
| **P1** | `[SAFE-AUTO]` | `src/benelux_hack/bench_app.py` | `AppClient._call()` performed unbounded `reply.read()`, did not close `HTTPError` in `finally`, allowed `JSONDecodeError`/`UnicodeDecodeError` to escape uncaught instead of raising `AppError`, lacked `preflight.validate_http_url`/`APP_PORT` validation, and `_NO_REDIRECT_OPENER` did not bypass ambient proxies on loopback. | **Completed post-PR-#59 (TDD)** — routed via `preflight.validate_http_url`, `open_http` / `build_http_opener` (loopback proxy bypass + no-redirect), bounded reads, clean `HTTPError` closing, and `AppError` JSON/type wrapping |
| **P2** | `[SAFE-AUTO]` | `pyproject.toml:1-20` | Minimal metadata only — no `[project.optional-dependencies]` (`dev`, `app`, `neural`, `vision`, `dobot`), making reproducible developer/CI environment setup ad hoc. | Backlog (P2) |
| **P2** | `[SAFE-AUTO]` | `scripts/run_tap_bench.py` | CLI did not validate `--trials >= 1`, finite `--delay >= 0`, finite `--timeout > 0`, or `--server` URL cleanly; `main()` did not catch `ValueError` from collinear calibration taps (`TabletFrame.from_taps`). | **Completed post-PR-#59 (TDD)** — strict CLI bounds + deferred `--server` URL validation + clean `ValueError` exit in `main()` |
| **P3** | `[SAFE-AUTO]` | `.githooks/pre-commit:72-78` | Hook is strong (blocks `main`, secrets, >5 MB, gitignored force-adds, ruff on staged `.py`, runs in CI with `BASE=origin/main`), minor limitation: `ruff` lookup only checks `PATH` and `.venv/`, missing unactivated conda envs on Windows. | Backlog (P3) |

#### Canonical Port Allocation Map (Post-Fix)

| Service | Script / Module | Default Bind | Default Port | Env Override | Notes |
| --- | --- | --- | :---: | --- | --- |
| Tablet App (Kiosk) | `app/server.py` | `0.0.0.0` | `5000` | `APP_PORT` | Single URL for iPad (`app`, `board`, `latency`, `blank`, `centre`) |
| Live Accuracy Chart | `scripts/live_chart.py` | `127.0.0.1` | `8050` | `CHART_PORT` | Loopback-only `POST /api/pause` guard |
| Standalone Board | `scripts/board_server.py` | `0.0.0.0` | `8060` | `BOARD_PORT` | Fallback without `app/server.py` |
| Standalone Latency | `scripts/latency_page.py` | `0.0.0.0` | `8061` | `LATENCY_PORT` | Fallback without `app/server.py` |
| Jetson Dobot Service | `jetson/dobot_service/app.py` | `0.0.0.0` | `8070` | `DOBOT_SERVICE_PORT` | Runs on Jetson; optional `DOBOT_API_TOKEN` |
| 2D Visual Sim | `scripts/sim_bench_view.py` | `127.0.0.1` | `8070` | `SIM_VIEW_PORT` | Laptop-only offline sim (override if running Dobot service locally) |
| **Camera Field View** | `scripts/camera_view.py` | `127.0.0.1` | **`8080`** *(was `8090`)* | CLI `--port` | **Fixed collision with VLM tunnel (`8090`)**; matches `preflight.CAMERA_VIEW_PORT` |
| VLM Grab Server / Tunnel | `scripts/vlm_server.py` | `127.0.0.1` | `8090` | `VLM_PORT` / `VLM_URL` | SSH-forwarded from L4 VM to laptop loopback |

---

### Layer 4: Open Issues & Backlog Classification — **8.0 / 10**

| Issue | Title | Software Status | Classification | Remaining Action |
| :---: | --- | --- | --- | --- |
| **#3** | Dev environment for everyone | Complete | `[HARDWARE/HUMAN-GATED]` | Teammate laptop setup checkboxes (`@jaimeb7d`, `@danitrrga`) |
| **#4** | Install LeRobot and run smoke test | Complete | `[HARDWARE/HUMAN-GATED]` | Teammate LeRobot smoke test checkboxes |
| **#14** | Turn on the commit guard on every laptop | Complete (`.githooks/pre-commit` + CI) | `[HARDWARE/HUMAN-GATED]` | Per-laptop `git config core.hooksPath .githooks` (`@tuanacelikbilek`, `@jaimeb7d`) |
| **#6** | Role A: Dobot tapping arm & hardware check | Complete (`dobot.py`, `dobot_check.py`, `dobot_grid_test.py`, `tablet_probe.py`) | `[HARDWARE/HUMAN-GATED]` | Physical USB COM, stylus grounding, real Z probe, 100+ real taps, bump test, `docs/bringup.md` |
| **#8** | Role C: correction loop, adaptive learning & bump test | Complete (`bench.py`, `neural_corrector.py`, `run_tap_bench.py`, `bench_fit.py`) | `[HARDWARE/HUMAN-GATED]` | Collect 100+ real hardware taps + physical bump recovery measurement |
| **#9** | Role D: live accuracy chart, demo script, post & pitch | Complete (`chart/index.html`, `live_chart.py`, `push_results_hf.py`, `DEMO_SCRIPT.md`, `docs/pitch/*`) | `[HARDWARE/HUMAN-GATED]` | Film 30 s hardware video, publish Build-in-Public post, rehearse 2-min live pitch |
| **#22** | Role B: tablet test app | Complete (`app/server.py`, `app/static/index.html`, `app/API.md`) | `[HARDWARE/HUMAN-GATED]` | Verify iPad Wi-Fi / hotspot reachability & fullscreen tap on venue network |
| **#45** | Handover: Tuana's Task B (lighting & calibration mode) | Lighting merged (#51); calibration mode in open PR #59 | **`[ACTIONABLE-NOW]`** *(software)* + `[HARDWARE/HUMAN-GATED]` *(physical)* | Resolve PR #59's conflict (`run_tap_bench.py`) & test bug (`test_bench_app.py`), merge PR #59; then test real Dobot stylus on iPad |

---

## 4. Prioritized Action Plan

### P0 — Immediate (High Impact, Safe Automation)
1. **`[SAFE-AUTO]` `[IMPLEMENTED IN THIS PR]`** Reject `NaN`/`Inf`/`bool` in `src/benelux_hack/arm.py` (`clamp_to_limits`, `check_workspace`, `MotionLimits`).
2. **`[SAFE-AUTO]` `[IMPLEMENTED IN THIS PR]`** Install `flask`, `numpy`, and `pillow` alongside `pytest` in `.github/workflows/ci.yml` (raised CI passed tests from `678` to `834`: `+82` previously skipped + `74` new tests; `56` skips remain for `cv2`/`torch`/`av`).
3. **`[ACTIONABLE-NOW]` `[COORDINATOR DECISION]`** Fix PR #59's `scripts/run_tap_bench.py` merge conflict + `tests/test_bench_app.py` `results/tablet_frame.json` clobber bug before merging PR #59.

### P1 — High-Leverage Architecture & Security Hardening
4. **`[SAFE-AUTO]` `[IMPLEMENTED IN THIS PR]`** Harden `src/benelux_hack/bench.py` (`Affine.inverse` singular guard, `TabletFrame.from_dict` validation + atomic `allow_nan=False` `save()`, `AffineCorrector` & `MeanOffsetCorrector` constructor invariant checks).
5. **`[SAFE-AUTO]` `[IMPLEMENTED IN THIS PR]`** Standardize HTTP client hygiene in `src/benelux_hack/vlm_grab.py` and `src/benelux_hack/screen.py` via `preflight.validate_http_url` and `preflight.open_http` (loopback proxy bypass, SSRF/credential rejection, bounded reads, clean `HTTPError` closing).
6. **`[SAFE-AUTO]` `[IMPLEMENTED IN THIS PR]`** Fix port `8090` collision (`scripts/camera_view.py` default `8080` + `docs/CAMERA_VIEW.md`); add loopback `Host` check, `Handler.timeout`, and strict ASCII `Content-Length` to `scripts/camera_view.py`; add `daemon_threads = True`, `Handler.timeout`, strict ASCII `Content-Length`, and `bool`/overflow rejection to `scripts/sim_bench_view.py`; add `daemon_threads = True`, timeouts, and clean socket close to `board_server.py` and `latency_page.py`; and validate port ranges in `live_chart.py`, `latency_page.py`, and `board_server.py`.
7. **`[SAFE-AUTO]` `[COMPLETED POST-PR-#59]`** Follow-up PR landed all deferred post-PR-#59 hardening & polish:
   - `app/server.py`: atomic single-lock `POST /api/tap` mode check + strict validation of `data`, `touch`, `trial_id`, `touch_px`/`screen_px`, `run_id`/`calibration_id`/`corner`/`client_time_ms`, `MAX_CONTENT_LENGTH` JSON 413, resilient `GET /api/taps`, hardened `POST`/`GET /api/screen`, thread-safe `GET /api/latency_markers`, and `APP_PORT` range check.
   - `src/benelux_hack/bench_app.py`: `preflight.validate_http_url` & `APP_PORT` validation, `preflight.open_http` / `build_http_opener` loopback proxy bypass (including redirect-refusing image fetches), bounded response/error reads, clean `HTTPError` closing, and JSON/type wrapping in `AppError`.
   - `scripts/run_tap_bench.py`: CLI argument bounds (`--trials >= 1`, finite `--delay >= 0`, finite `--timeout > 0`, validated `--server`), catch `ValueError` on collinear calibration taps, and pass calibrated tablet `centre` to `NeuralCorrector` (including updating preloaded weights after `--calibrate`).

### P2 / P3 — Post-Demo / Opportunistic Backlog
8. **`[HARDWARE/HUMAN-GATED]`** Verify `pydobot` serial read/write timeout behavior on live Dobot Magician (`src/benelux_hack/dobot.py:701`).
9. **`[SAFE-AUTO]`** Add `recover()` / `approach()` and `/health` hover-height parity to `RemoteDobotArm` (`remote_dobot.py`, `bump_pause.py`).
10. **`[SAFE-AUTO]`** Clear pre-bump `_history` on `OutlierGate` `debounced_step` in `NeuralCorrector.update`, migrate `MeanOffsetCorrector` to `OutlierGate`, make `vision._write_json` atomic with `allow_nan=False`, and declare `[project.optional-dependencies]` in `pyproject.toml`.

---

## 5. Aesthetics & Visual Craft Review (Superpowers)

- **Review Pass:** Principal Design Engineer audit & TDD polish (`superpowers` v7.0.2: `using-superpowers`, `writing-plans`, `test-driven-development`, `verification-before-completion`)
- **Offline / Zero-CDN Guarantee:** Verified across all surfaces — zero external fonts, stylesheets, or CDN `<script>` references (safe for air-gapped venue Wi-Fi / local LAN demos).
- **Post-PR-#59 Update:** All queued `app/static/` (`index.html`, `screen.js`) aesthetics, touch-target, calibration-reticle, and a11y polish items were implemented via TDD in the post-PR-#59 follow-up PR, bringing the tablet app surface from **7.3 → 9.0 / 10** while maintaining offline zero-CDN compliance and PR #59's calibration protocol.
- **Overall Aesthetics & Visual Craft Score:** **7.6 / 10 (pre-polish) → 9.1 / 10 (post-polish)** across all demo-critical projector, operator, and iPad kiosk views.

### Surface Scorecard

| Surface | Pre → Post | Key Findings | Exact Polish Applied in PR #67 |
| --- | :---: | --- | --- |
| **`chart/index.html`** *(Live Accuracy Chart & HF Space)* | **8.0 → 9.3 / 10** | Hero/metric digits lacked `tabular-nums` (causing horizontal jitter on live updates); `--text-3` (`#62666d`) sat ~3.2:1 on `#111214`; bump recovery lacked phase shading, spike highlight, and recovery node; `.flag`/`.tip` could clip left on narrow viewports; `.pause-btn` lacked hover/active/`:focus-visible` states; `#plot` lacked keyboard scrubbing & polite status regions. | Added `tabular-nums` to `.big`, `.better`, `.count b`, `.count p strong`, `.flag`, `.tip`, `.object-name`; raised `--text-2`/`--text-3` to `#9ca2ad`/`#7c818c` (>=4.8:1 AA on projector); added emerald `<1 mm` target floor wash, crimson-to-emerald bump recovery phase band, crimson bump-spike node, and emerald recovery milestone node; clamped `.flag` & `.tip` strictly inside viewport bounds; added tactile `.pause-btn` hover/active/`:focus-visible` states, reduced-motion transition gating, `role="status" aria-live="polite"`, and `tabindex="0"` arrow-key tap scrubbing (`ArrowLeft`/`ArrowRight`/`Home`/`End`/`Escape`). |
| **`viz/camera_view.html`** *(Camera & 3D Field HUD)* | **7.5 → 9.0 / 10** | Zero `:focus-visible` states and no `prefers-reduced-motion: reduce`; 3D preset view buttons (`3D`/`Top`/`From the arm`/`through cam`) never reflected active `.on` / `aria-pressed` state; `.armsrc`/`.hint` floated directly over 3D grid lines without frosted scrims; narrow viewports could collide `.controls` with `.armsrc` or overflow the 7–8 column Objects table; `--text-3` contrast was low. | Unified card inner-hairline highlights, top radial glow, and AA inks (`#9ca2ad`/`#7c818c`) with `chart/index.html`; added `:focus-visible`, `prefers-reduced-motion: reduce`, and `tabular-nums` on logs/inputs/tags/armsrc; wired live active-view tracking (`syncViewButtons()` syncing `.on` + `aria-pressed` and clearing on manual orbit drag) and `#demo` `aria-pressed`; added frosted HUD scrims on `.armsrc`/`.hint`/`.controls`; upgraded `.topbar` to `<header>`, added `role="status" aria-live="polite"` on `#pills`/`#toast`, responsive `<=720px` toolbar flow, and `.table-wrap` horizontal scroll container around `#objects`. |
| **`scripts/sim_bench_view.py`** *(2D Visual Simulator)* | **7.1 → 8.9 / 10** | Off-brand blue-slate palette drifted from `chart/` and `viz/`; mini chart Y-axis truncated `"mm"` to `"4m"` (reads as meters!) and had dim `#475569` empty state; rigid `580px` canvas height and `minmax(420px, 1fr)` grid risked overflow on tablets; workspace label could clip right; missing `tabular-nums`, `:focus-visible`, `prefers-reduced-motion` (CSS + JS arm animation), `type="button"`, `aria-pressed`, and `role="status"` toast. | Harmonized obsidian/hairline visual system (`#08090a`/`#111214`, `#7c84f6`/`#40b57f`/`#e8a23a`/`#d9434a`/`#5bc0f8`) across both chrome and canvas primitives; fixed mini chart Y-axis to right-aligned `"4 mm"` / `"1 mm"` / `"0"` (`pad.l = 42`) with emerald `<1 mm` floor wash; centered workspace label; switched to `minmax(0, 1fr)` + `clamp(360px, 62vh, 600px)` canvas height; added `tabular-nums`, `:focus-visible`, CSS + JS `prefers-reduced-motion: reduce` (snapping arm motion & disabling pulse ripples), `role="status"` toast, `type="button"`, `aria-pressed`, and unobtrusive `Space`/`N`/`B`/`R` shortcuts. |
| **`scripts/latency_page.py`** *(Tablet ArUco Clock)* | **7.4 → 9.0 / 10** | Missing `<html lang="en">` and `color-scheme: light`; `#info` corner text jittered horizontally (`id 9` vs `id 10`, no `tabular-nums`), lacked safe-area insets for modern iPads, and had no sync-health indicator or ARIA live status. | Preserved pure `#000` on `#fff` ArUco marker with strict >=1-cell quiet zone for CV accuracy; added `<html lang="en">`, `color-scheme: light`, `role="status" aria-live="polite"`, `prefers-reduced-motion: reduce`, `:focus-visible`, `env(safe-area-inset-*)` corner positioning, hairline pill HUD with syncing/ok/error dot, and zero-padded `tabular-nums` telemetry (`ID 07 · RTT 4.2 ms · tap for fullscreen`). |
| **`space/README.md` & HF Space** | **8.4 / 10** *(Verified)* | Static HF Space deploys `chart/index.html` via `scripts/push_results_hf.py` (`for_space_page`). | Verified zero-CDN static compatibility and preserved exact `VitruvianHackathon/tap-bench-results`, `/resolve/main/trials.csv`, `BUMP_DEFAULT_JS`, and Build-in-Public tag contracts; Space inherits all `chart/index.html` visual & a11y upgrades automatically on next publish. |
| **`app/static/` (`index.html`, `screen.js`)** *(iPad Kiosk & Calibration Surface)* | **7.3 → 9.0 / 10** | Generic `sans-serif` stack; missing `tabular-nums` on `#status`/`#viewport`/`#panel output`/`#boardHint`/`#clockInfo`; `#status`/`#controls`/`#viewport` translucent white pills lost crispness on bright `bg-white`/`bg-plain` or textured `cloth`/`concrete` surfaces; `.touch` red dot lacked a white contrast halo; `#gear` lacked `aria-label`/`aria-expanded`/`:focus-visible`; `#panel` controls were smaller than 44 px touch targets; missing `env(safe-area-inset-*)` & `prefers-reduced-motion`; `screen.js` used `#888` on `#fff` (~3.5:1 contrast, below WCAG AA 4.5:1). | **Completed post-PR-#59 (TDD):** added system UI font stack + `tabular-nums` across `#status`/`#viewport`/`#calText`/`#panel output`/`#boardHint`/`#clockInfo`; frosted pill surfaces (`backdrop-filter: blur(8px)`, hairline borders, dark-mode `body.bg-calibration` HUD); white halo ring on `.touch` dots; crisp calibration reticle centre pip & pill caption; `viewport-fit=cover` + `env(safe-area-inset-*)` corner positioning + narrow-screen stacking; `>=44px` iPad touch targets; `role="status" aria-live="polite"`, `role="dialog"`, `#gear` `aria-label`/`aria-expanded`/`aria-controls` + `Escape` close, `:focus-visible`, `prefers-reduced-motion: reduce`; `wakeLock` in `app` mode & `ev.isPrimary === false` filter; darkened `screen.js` `#boardHint` ink to WCAG AA `#52525b`/`#b91c1c`, zero-padded `ID 07 · RTT` clock readout, and omitted zero-sized `w`/`h` params. |

### Regression & Visual-Craft Test Coverage
- Expanded [`tests/test_visual_craft.py`](../../tests/test_visual_craft.py) (TDD red → green) verifying offline zero-CDN compliance, `node --check` syntax across all inline scripts and `app/static/screen.js`, `chart/index.html` bump/recovery canvas phases + narrow-viewport badge/tooltip clamping + keyboard scrubbing, `viz/camera_view.html` active view-button & Demo `aria-pressed` synchronization, `scripts/sim_bench_view.py` `"mm"` chart labels + reduced-motion animation snap, `scripts/latency_page.py` zero-padded telemetry + pure `#000`/`#fff` quiet-zone integrity, and `app/static/index.html` + `app/static/screen.js` frosted HUD contrast, `>=44px` touch targets, ARIA dialog/expanded state transitions, primary-pointer filtering, wakeLock, WCAG AA board hint ink, and zero-padded clock readout.

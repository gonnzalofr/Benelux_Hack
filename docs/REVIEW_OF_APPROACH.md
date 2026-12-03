# Critical review of our approach (Thu 3 Dec, before Day 2 demo)

## (a) What is strong

- **Closed-loop ground truth without motion capture:** using the tablet touchscreen (`app/server.py`,
  `app/static/index.html`) as the metrology sensor gives sub-mm feedback automatically, cleanly
  decoupled via `app/API.md`, `src/benelux_hack/bench.py` (`Corrector`), and `bench_app.py`
  (`Tapper`). PR #33 added 5 top-down SVG object pictures with random rotation, and PR #41 added
  per-trial target history, `run_id` tracking across restarts, and tap-to-full-screen.
- **Real hardware safety:** `src/benelux_hack/dobot.py`, `scripts/dobot_check.py`, and
  `scripts/dobot_grid_test.py` (#36) bypass pydobot's unsafe startup order, enforce a convex
  workspace box and `z_floor`, require a 3 mm approach check before tapping, and run a `try/finally`
  stop path that halts on error/Ctrl+C and lifts to hover only after the arm settles (skipping the
  lift with a warning if the rest wait, pose read, or lift raises `DobotError`/`WorkspaceError`).
  PR #37 added the 11" iPad frame (`IPAD_11`, 227.1×157.8 mm, 19 mm inset) with preflight corner
  workspace checks, and PR #44 added corrector step clamping (`--max-correction-mm`), outlier
  rejection (`--max-outlier-mm`), and clean `DobotError`/`WorkspaceError` handling in
  `run_tap_bench.py`.
- **Offline, honest live observability:** `chart/index.html` + `scripts/live_chart.py` need no
  internet or JS deps, restart the 5-tap rolling mean after bumps, show the tapped object (#40),
  and report an honest same-window improvement aligned with `scripts/push_results_hf.py` for
  Build-in-Public. `docs/pitch/tap-bench-architecture.html` (#39) gives an offline pitch visual.
- **Testable software core:** `tests/` covers `bench`, `bench_app`, `bench_fit` (#34), `dobot`,
  `dobot_grid_test` (#36), `app_server`, `live_chart`, and `vlm_grab` (#42).

## (b) 5 biggest risks for tomorrow's live demo (ranked)

1. **Unverified physical tap loop on the real Dobot + iPad.** Software preflight is now much
   stronger — PR #37 switched `--tapper dobot` to the 11" iPad A16 frame (227.1×157.8 mm, 264 ppi,
   19 mm inset, preflight corner check), PR #36 added the arm-only grid test, and PR #44 catches
   `DobotError`/`WorkspaceError` cleanly instead of crashing with a traceback — **but the closed
   loop has still not been verified end-to-end on real hardware.** Stylus grounding, corner `z`
   flatness, arm repeatability/backlash, and touch registration are unmeasured. Also, catching
   `DobotError`/`TimeoutError` exits cleanly rather than retrying, so pydobot's 2/256 checksum
   timeout (`docs/DOBOT.md`) or a single missed touch still stops a live run, and the iPad's near
   edge (`x=141 mm`) and far corners (`reach=320 mm > 310 mm`) lie outside `dobot.Workspace`.
   *Mitigation:* run `scripts/dobot_grid_test.py` and 30–50 real taps following
   [SETUP_AND_CALIBRATION.md](SETUP_AND_CALIBRATION.md), verify stylus grounding and corner `z`,
   keep targets inside the reachable interior, and add optional per-tap retry only if hardware runs
   actually hit transient checksum drops or missed touches.
2. **Stereo camera + ChArUco scope creep starving core integration.** Draft PR #32 (`docs/CAMERAS.md`,
   `board.py`, `vision.py`, `cameras.py`, layout C) is untested on hardware and not yet wired into
   `run_tap_bench.py` or registered into Dobot arm mm; glass glare, USB bandwidth, and arm occlusion
   remain unverified. (The GPU VLM service in #42 is cleanly decoupled via `docs/GPU_VLM.md` and
   does not block Demo v1.) *Mitigation:* freeze Dobot + iPad + live-chart bump recovery as Demo v1
   first; keep camera integration isolated so vision cannot break v1.
3. **Untuned noise/bump thresholds and centrally clustered grab points.** `app/objects.json` now
   has 5 top-down SVG objects with random rotation (#33), which is far better than 3 fixed points —
   but all 5 grab points still sit within ~0.03–0.13 of the screen centre `(0.5, 0.5)`, so rotating
   around the centre still leaves the outer cells of `ResidualMap`'s 5×8 grid sparse and limits
   leverage on `AffineCorrector`'s rotation/scale terms. Meanwhile, if real tap jitter exceeds
   ~0.6 mm, the default `--jump-mm 2.0` (`bench.py`) falsely resets RLS covariance (blocking
   `ResidualMap`'s `settle_taps=10`) and `chart/index.html` spams bump markers. *Mitigation:* fit
   real tap noise `σ` from the first hardware run (`bench_fit.recommend_jump_mm`, #34), pass tuned
   `--jump-mm` and `?bump=<mm>` (~6.5σ, min 2.0 mm), and optionally widen grab-point spread while
   staying inside the safe workspace interior.
4. **Venue Wi-Fi drops, Safari chrome shifts, or iPad sleep mid-demo.** `app/static/index.html`
   normalises touches by `window.innerWidth/Height` and polls over Wi-Fi. PR #41 added
   tap-to-full-screen, a viewport/fullscreen status line, and `run_id` tracking, which prevents
   most accidental chrome shifts and restart mismatches — but a `WLAN-PUB` hiccup, leaving
   fullscreen, rotation, or Auto-Lock can still shift calibration or trip `wait_for_tap()`'s 30 s
   timeout (and forgetting the initial finger tap to enter fullscreen consumes the robot's first
   tap). *Mitigation:* use a private phone hotspot/tether, lock orientation + Guided Access +
   Auto-Lock Never, tap once by hand to enter fullscreen before starting the loop, and keep a
   recorded video + `--tapper sim` backup ready.
5. **Hard or mid-move judge bump pushing targets off-screen or outside `dobot.Workspace`.** PR #44
   now clamps corrections (`--max-correction-mm 15`), rejects stray touches (`--max-outlier-mm 25`),
   and exits cleanly on `WorkspaceError`. Even so, bumping the iPad while the arm is descending
   risks scraping glass, and a >15–20 mm bump can still saturate the clamp or push targets onto the
   bezel or outside `x=300` / `max_reach=310`. *Mitigation:* cue judges to bump between taps (or
   pause briefly) and keep targets inset ≥20 mm from screen and workspace edges.

## (c) Decisions I would change and why

- **Be honest about what the simulator proves (`bench_sim.py`, `sim_tap_bench.py`, `bench_fit.py`).**
  `SimTablet` injects an error model of our own choosing (exact affine pose + smooth harmonic
  `arm_error_mm` + 0.3 mm i.i.d. Gaussian noise), matching `MapCorrector`'s exact structure.
  `bench_fit.py` (#34) will fit real affine pose and noise once real `trials.csv` data exists, but
  simulation alone still cannot prove immunity to direction-dependent Dobot backlash/hysteresis,
  stylus flex, capacitive quantization, uneven `z`, or dropped touches.
- **Default to `AffineCorrector`, not `MapCorrector`, for Demo v1 (`bench.py`, `run_tap_bench.py`).**
  In a 2-minute demo (~30–60 Dobot taps), a 40-cell `ResidualMap` (`memory=100`, `settle_taps=10`)
  barely fills and only saves ~0.1–0.2 mm in 600-tap sim runs, while adding coupling fragility if
  `--jump-mm` misfires or error is backlash. PR #44 already added the step clamp and outlier guard
  we wanted; prefer `--corrector affine` for Demo v1 (the CLI currently defaults to `map`) unless
  real Dobot data shows >1 mm repeatable non-affine residual.
- **Start with one fixed overhead C920 (`ray_plane`), not layout C's two front 45° cameras (PR #32,
  `docs/CAMERAS.md`, `vision.py`).** Objects on a flat table/iPad have known height, where
  single-camera `ray_plane` already hits ~0.15 mm synthetic RMS without dual-USB bandwidth limits,
  stereo sync, or the Dobot arm occluding angled views. (`cameras.py` rightly disables autofocus.)
- **Verify iPad ChArUco calibration physically (PR #32: `board.py`, `scripts/board_server.py`).**
  Even with a pixel-exact server page, Safari viewport/Retina zoom on the 11" iPad (2360×1640,
  264 ppi) can silently break `mm_per_px`; glossy glass adds glare and ~0.5–1 mm refraction at 45°;
  and `z=0` sits at the pixel plane below the glass. Verify square mm with a ruler, dim brightness
  to cut glare, and keep a printed matte ChArUco board as fallback.

## (d) 3 highest-value things to do next

1. **Close the real hardware loop end-to-end:** follow
   [SETUP_AND_CALIBRATION.md](SETUP_AND_CALIBRATION.md) (home Dobot, measure `DOBOT_TABLET_Z`,
   verify stylus grounding, run `scripts/dobot_grid_test.py` + 40 real taps + a live bump through
   `app/server.py` + `scripts/run_tap_bench.py` + `scripts/live_chart.py`), then measure real tap
   noise `σ` with `bench_fit.py` and tune `--jump-mm` / `?bump=<mm>`.
2. **Lock down the live demo environment:** pin the iPad in fullscreen + Guided Access + Auto-Lock
   Never on a private hotspot, verify the one-tap-to-fullscreen workflow before launching the loop,
   and add optional transient `DobotError`/missed-touch retry only if real runs hit pydobot's 2/256
   checksum drops.
3. **Secure judging deliverables before adding cameras:** record a clean 30 s video of real bump
   recovery on arm + chart, publish a real run with `scripts/push_results_hf.py --yes`, rehearse
   with `docs/pitch/tap-bench-architecture.html`, and draft the Build-in-Public post. Only add one
   overhead C920 after Demo v1 passes two rehearsals cleanly.

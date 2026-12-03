# Critical review of our approach (Thu 3 Dec, ~2 h left before Day 2 demo)

## (a) What is strong

- **Closed-loop ground truth without motion capture:** using the tablet touchscreen (`app/server.py`,
  `app/static/index.html`) as the metrology sensor gives sub-mm feedback automatically, cleanly
  decoupled via `app/API.md` and `src/benelux_hack/bench.py` (`Corrector` / `Tapper` protocols).
- **Real hardware safety:** `src/benelux_hack/dobot.py` and `scripts/dobot_check.py` bypass
  pydobot's unsafe startup order, enforce a convex workspace box and `z_floor`, require a 3 mm
  approach check before tapping, and force-stop + lift in `try/finally`.
- **Offline, honest live observability:** `chart/index.html` + `scripts/live_chart.py` need no
  internet or JS deps, restart the 5-tap rolling mean after bumps, and report an honest same-window
  improvement aligned with `scripts/push_results_hf.py` for Build-in-Public.
- **Testable software core:** `tests/` covers `bench`, `bench_app`, `dobot`, `app_server` (trial-0
  and double-tap 409 fixes) and `live_chart`.

## (b) 5 biggest risks for tomorrow's live demo (ranked)

1. **Unverified physical tap loop on the real Dobot + iPad.** `bench_sim.nominal_frame()` assumes a
   10.1" 218×136 mm screen, whereas our demo iPad (A16, 11", body 248.6×179.5×7 mm, 2360×1640 at
   264 ppi) has a 227×158 mm screen (~22 mm taller); `--calibrate` corners can miss the viewport or
   hit `dobot.Workspace` limits. Also, `scripts/run_tap_bench.py` catches `AppError`/`TimeoutError`
   but not `DobotError`, so pydobot's 2/256 checksum timeout (`docs/DOBOT.md`) aborts a live run.
   *Mitigation:* run 30–50 real taps today, verify stylus grounding and corner `z`, update
   `nominal_frame` to 227×158 mm, and catch/retry transient `DobotError` or missed touches.
2. **Stereo camera + ChArUco scope creep starving core integration.** Draft PR #32 (`docs/CAMERAS.md`,
   `board.py`, `vision.py`, `cameras.py`, layout C) is untested on hardware and not yet wired into
   `run_tap_bench.py` or registered into Dobot arm mm; glass glare, USB bandwidth, and arm occlusion
   remain unverified. *Mitigation:* freeze Dobot + iPad + live-chart bump recovery as Demo v1 first;
   keep PR #32 isolated so vision cannot break v1.
3. **Untuned noise/bump thresholds and only 3 clustered targets.** `app/objects.json` has 3 central
   points (`image: null`), leaving most of `ResidualMap`'s 5×8 grid empty and poorly conditioning
   `AffineCorrector`. If real jitter exceeds ~0.6 mm, `AffineCorrector.jump_mm=2.0` (`bench.py`)
   falsely resets covariance (blocking `ResidualMap`'s `settle_taps=10`) and `chart/index.html` spams
   bump lines. *Mitigation:* add 8–12 spread targets with photos in `app/objects.json` /
   `app/static/images/`, and tune `jump_mm` and `?bump=<mm>` from measured real tap noise (~5–6σ).
4. **Venue Wi-Fi drops, Safari chrome shifts, or iPad sleep mid-demo.** `app/static/index.html`
   normalises touches by `window.innerWidth/Height` and polls over Wi-Fi; an address-bar toggle,
   rotation, or `WLAN-PUB` hiccup shifts calibration or trips `wait_for_tap()`'s 30 s timeout.
   *Mitigation:* use a private phone hotspot/tether, lock orientation + Guided Access + Auto-Lock
   Never, and keep a recorded video + `--tapper sim` backup ready.
5. **Hard or mid-move judge bump pushing targets off-screen or outside `dobot.Workspace`.** Moving
   the iPad while descending risks scraping glass; a >20 mm bump can push `AffineCorrector.command()`
   past `x=300` / `max_reach=310` (`WorkspaceError`) or onto the bezel. *Mitigation:* cue judges to
   bump between taps (or add a pause key) and inset targets ≥20 mm from screen and workspace edges.

## (c) Decisions I would change and why

- **Be honest about what the simulator proves (`bench_sim.py`, `sim_tap_bench.py`).** `SimTablet`
  injects an error model of our own choosing (exact affine pose + smooth harmonic `arm_error_mm` +
  0.3 mm i.i.d. Gaussian noise), matching `MapCorrector`'s exact structure. It only proves the
  algorithm recovers *that* systematic error — not Dobot backlash/hysteresis (direction-dependent),
  stylus flex, capacitive quantization, uneven `z`, or dropped touches.
- **Default to `AffineCorrector`, not `MapCorrector`, for Demo v1 (`bench.py`, `run_tap_bench.py`).**
  In a 2-minute demo (~30–60 Dobot taps), a 40-cell `ResidualMap` (`memory=100`, `settle_taps=10`)
  barely fills and only saves ~0.1–0.2 mm in 600-tap sim runs, while adding coupling fragility if
  `jump_mm` misfires or error is backlash. Keep `MapCorrector` opt-in unless real Dobot data today
  shows >1 mm repeatable non-affine residual; also clamp `AffineCorrector.command()` step/determinant.
- **Start with one fixed overhead C920 (`ray_plane`), not layout C's two front 45° cameras (PR #32,
  `docs/CAMERAS.md`, `vision.py`).** Objects on a flat table/iPad have known height, where
  single-camera `ray_plane` already hits ~0.15 mm synthetic RMS without dual-USB bandwidth limits,
  stereo sync, or the Dobot arm occluding angled views. (`cameras.py` rightly disables autofocus.)
- **Verify iPad ChArUco calibration physically (PR #32: `board.py`, `scripts/board_server.py`).**
  Even with a pixel-exact server page, Safari viewport/Retina zoom on the 11" iPad (2360×1640,
  264 ppi) can silently break `mm_per_px`; glossy glass adds glare and ~0.5–1 mm refraction at 45°;
  and `z=0` sits at the pixel plane below the glass. Verify square mm with a ruler, dim brightness
  to cut glare, and keep a printed matte ChArUco board as fallback.

## (d) 3 highest-value things to do in the remaining ~2 hours today

1. **Close the real hardware loop end-to-end:** home Dobot, measure `DOBOT_TABLET_Z`, verify stylus
   grounding, run 40 real taps + a live bump through `app/server.py` + `scripts/run_tap_bench.py` +
   `scripts/live_chart.py`, and measure real tap noise `σ` and non-affine residual.
2. **Harden the demo path:** catch/retry transient `DobotError` and missed touches in
   `run_tap_bench.py`, populate `app/objects.json` + `app/static/images/` with 8–10 spread targets,
   and lock down the iPad display + private hotspot.
3. **Secure judging deliverables before adding cameras:** record a clean 30 s video of real bump
   recovery on arm + chart, publish a real run with `scripts/push_results_hf.py --yes`, and draft
   the Build-in-Public post. Only add one overhead C920 after Demo v1 passes two rehearsals cleanly.

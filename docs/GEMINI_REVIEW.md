# Gemini Project Review — Friday On-Site Readiness (4 Dec, 08:30–14:00)

Consolidated findings from two parallel Gemini (`antigravity`) review passes against `origin/main` (`c5c1167`):

- **Reviewer A (iPad Screen, Model & Pipeline Integration):** [docs/reviews/gemini_screen_and_pipeline_review.md](reviews/gemini_screen_and_pipeline_review.md)
- **Reviewer B (Overall Concept, Judging Rubric & Presentation):** [docs/reviews/gemini_presentation_and_concept_review.md](reviews/gemini_presentation_and_concept_review.md)

---

## Executive Verdict

- **Strong core concept & engineering:** Turning a consumer 11" iPad into 4 locked-viewport lab instruments (`0.096 mm/px` touch metrology, `0.1 mm` capacitive Z-bed probe, pixel-exact ChArUco board, ArUco latency clock) paired with defense-in-depth Dobot safety, a measured **20.3× Jetson dual-C920 latency win** (`>5,000 ms → 246 ms`), pure-NumPy `NeuralCorrector` inference (**`0.58–0.64 ms`** median on this Windows laptop), and 667+ passing tests is genuinely podium-grade.
- **Confirmed schedule change (organiser kickoff slide):** Official project submission & judging start is **Friday 4 December at `14:00`** — 90 minutes later than the `12:30` freeze written in `docs/PROJECT_PLAN.md` and `docs/DEMO_SCRIPT.md`. Use `12:30` as an internal freeze/rehearsal milestone and `12:30–13:45` for Build-in-Public posting, submission, and safety buffer.
- **Top non-negotiable priority at 08:30:** End-to-end physical Dobot → iPad tap data is still unverified (`0` real closed-loop taps logged so far), and `sim-l4` auto-stops at **`09:00`**. Pull tonight's `best.npz` + `best_summary.json` first thing at **08:30**, then close the physical tap loop before touching optional layers.
- **Already fixed in parallel PRs tonight:**
  - Safe mid-demo bump pause/resume (Reviewer B P0 #2 & Reviewer A P0 #5 timing bottleneck) is addressed in **PR `#60`** (`danitrrga/safe-bump-pause`, adding `/api/pause` + hover verification + `chart/index.html` pause button so judges never reach near a live moving arm and `--delay` can stay fast).
  - Test count & merged PR `#52` wording in pitch docs are addressed in **PR `#61`** (`danitrrga/pitch-polish`).
  - `demo_preflight.py` accepting iPad `standalone` Home Screen mode + `ipad_screen.py app` before probing + `--max-travel 8` + centred `(220, 0)` placement guidance + `08:30` `sim-l4` fetch are folded into **`danitrrga/morning-bringup`** (`docs/MORNING_CHECKLIST.md`).

---

## Prioritized Gaps & Risks for Tomorrow

### P0 — Must Avoid / Verify at 08:30–09:30

| # | Area | Exact Location | Concrete Failure Mode Tomorrow | Mitigation / Status |
|---|---|---|---|---|
| **P0-1** | Hardware closed loop | `docs/REVIEW_OF_APPROACH.md:28-36`, `docs/pitch/judging-showcase.html:1248` | Zero real Dobot-to-iPad taps logged yet (`real_csv_summary: null`). Showing sim-only at 14:00 tanks **Live Demo** & **Technical Execution**. | Priority #1 from 08:30–10:30: home, probe, 40-tap calibration, `bench_fit`, 2 real bump runs, and immediately film a 30 s phone backup clip. |
| **P0-2** | `sim-l4` `09:00` power-off | `docs/DEMO_SCRIPT.md:137`, `docs/PROJECT_PLAN.md:60` | `sim-l4` shuts down 30 min after 08:30 arrival, cutting off easy SSH access to overnight `best.npz` / `best_summary.json` and `Qwen2.5-VL-3B`. | **08:30 sharp:** pull `best.npz` + `best_summary.json` from `sim-l4` (or `work@vitruvian` backup) into `results/neural_best.npz` before homing. |
| **P0-3** | Kiosk 423 lockout during probe | `docs/DEMO_SCRIPT.md:57-79`, `app/server.py:393-396`, `app/static/index.html:315` | `DEMO_SCRIPT.md` runs `tablet_probe.py` while iPad is still in `centre` mode, where touches are ignored / rejected with HTTP 423 (dangerous if `--skip-touch-check` is used). | Fixed in `docs/MORNING_CHECKLIST.md`: always run `python scripts/ipad_screen.py app` immediately **after** `--save-anchor` and **before** `tablet_probe.py --anchor-file`. |
| **P0-4** | Anchor `(225.2, -38.9)` breaks `--calibrate` | `scripts/run_tap_bench.py:454-455, 538`, `src/benelux_hack/bench.py:202, 206` | Without `--level-file`, default `(220, 0)` corners miss the shifted iPad by 9 mm onto the bare table; *with* `--level-file`, corner 1 hits `reach = 314.8 mm > 310 mm` (`WorkspaceError`). | Physically align & tape iPad centred near **`(220, 0)`** (`x ∈ [210, 224]`, `|y| ≤ 12 mm`) using `ipad_screen.py centre` before probing. |
| **P0-5** | `--save-anchor` + `--max-travel 6` mid-air abort | `scripts/tablet_probe.py:294, 311, 347` | `--save-anchor` adds `+5 mm` (`ANCHOR_START_GAP_MM`), leaving only 1 mm margin if `--max-travel 6` is used when stylus sat >1 mm above glass. | Position stylus ~0.5–1.0 mm off glass during `--save-anchor` and use `--max-travel 8` (covered in `docs/MORNING_CHECKLIST.md`). |
| **P0-6** | Live bump safety / timing conflict | `docs/DEMO_SCRIPT.md:113, 118-128`, `docs/pitch/JUDGING_GUIDE.md:115`, `src/benelux_hack/bench.py:562` | `--delay 3` (~9.3 s/tap) only fits 3–4 taps in the 35 s judge bump slot, and stopping/restarting `run_tap_bench.py` wipes `trials.csv` (`open("w")`) and resets the learner. | **Solved by PR `#60`** (`danitrrga/safe-bump-pause`): Pause for Bump button parks arm verified at hover, lets judge move iPad safely, and resumes the exact same `trials.csv` & corrector. |
| **P0-7** | Preflight rejects iPad `standalone` mode | `scripts/demo_preflight.py:402-408`, `app/static/screen.js:29` | Hard-fails Home Screen `standalone` mode (`display != "fullscreen"`), and `screen.js:29` skips `board.json` save until tapped once. | `standalone` acceptance folded into `danitrrga/morning-bringup`; tap iPad once on launch and verify fullscreen/standalone pill. |

### P1 — High-Risk Items to Manage During Morning Testing & Pitch

1. **Do NOT open `http://<LAPTOP-IP>:5000/` on a laptop tab (`app/server.py:268, 492`):** Any second browser tab overwrites global `screen_aspect` and `screen.shown`, warping SVG targets and breaking preflight. Watch the `:8050` live chart on the laptop instead.
2. **iPad sleep & accidental UI taps (`app/static/index.html:54-62, 172-181, 311-318`):** `wakeLock` is not requested in `app` mode, `onTouch` doesn't check `ev.isPrimary`, and `#controls` (`finger mode` / `⚙`) sits inside the stage. Enable **Auto-Lock: Never**, **Rotation Lock**, **Guided Access**, and disable Apple Pencil corner swipes.
3. **Target spatial collapse & `NeuralCorrector` transfer (`app/objects.json:1-7`, `scripts/run_tap_bench.py:163, 465`):** All 5 targets sit within `r ≤ 29.8 mm` (`7.78%` of iPad area — `8.3×` smaller than `NeuralCorrector`'s training area), and `run_tap_bench.py` never passes the calibrated `centre` to `NeuralCorrector` (hardcoding `(220, 0)`). **Recommendation:** Keep iPad near `(220, 0)`, run `AffineCorrector` first for baseline + `bench_fit`, then run an honest real-hardware A/B test with `best.npz` (`--out results/trials_neural_*.csv`) and deploy whichever proves stronger on real hardware by 11:30.
4. **Tell ONE crisp AI story instead of 3 competing models (`docs/DEMO_SCRIPT.md:188`, `docs/pitch/JUDGING_GUIDE.md:29`):** Unify under **"Semantic Brain + Self-Calibrating Reflex"** — if `NeuralCorrector` (`best.npz`) wins on real hardware, headline it as live zero-shot physical AI; if `AffineCorrector` wins, frame `MapCorrector` (600-tap) and `NeuralCorrector` (overnight L4 ablation) honestly as scaling/research comparisons rather than claiming they are active during a 40-tap live demo.
5. **Keep `--vlm` OFF for Demo v1 (`src/benelux_hack/vlm_grab.py:637`, `src/benelux_hack/bench_app.py:415, 458`):** Four unpatched traps: (a) `Qwen2.5-VL` native `(0..800, 0..500)` pixels get mis-scaled by `/1000` (~40 mm Y error), (b) default `--vlm-timeout 30` stalls on dropped tunnels, (c) iPad/chart green target rings never update to VLM targets (making dead-on taps look like misses to judges!), and (d) edge VLM predictions can trigger unretried `WorkspaceError`. Only demonstrate VLM offline via `scripts/vlm_predict.py` unless fixed first.
6. **Cumulative-offset outlier lockout (`src/benelux_hack/bench.py:398, 538`, `neural_corrector.py:1264`):** Outlier check compares `distance(command, touch) > 25 mm` instead of prediction residual; keep `--calibrate` fresh before judging and keep judge bumps within `3–8 mm` (or pass `--max-outlier-mm 35`).
7. **Tilted-plane `DOBOT_Z_MIN` headroom (`src/benelux_hack/tablet_probe.py:673-676`):** Give `DOBOT_Z_MIN` in `.env` **5–10 mm headroom** below the lowest probed corner (not just centre) so a tilted corner never triggers `WorkspaceError` mid-run.
8. **Live chart & showcase presentation hygiene (`chart/index.html:280, 286, 541`, `docs/pitch/judging-showcase.html:1224, 1347, 2527`, `scripts/push_results_hf.py:110, 145`):**
   - Show **only** physical arm + iPad + `:8050` live chart during the 2-minute demo; use `judging-showcase.html` strictly for Q&A (avoid juggling 5–6 screens).
   - Watch for Fig 3.4 dropzone bugs (3-tap warmup false bumps, `segStart = i` rolling-5 mismatch, 6.0 mm slider cap) — pre-check your real Friday CSV before judging rather than testing drag-and-drop cold in front of judges.
   - Note HF Space caveats: Object Replay card is hidden (`TAPS_URL=null`), default bump threshold on Space is `2.0 mm`, and `push_results_hf.py` overwrites `trials.csv` (archive/upload distinct CSVs if comparing `affine` vs `neural`).
   - Add a 15-second **Build in Public** beat to your table pitch (`northstar`, `imec NL and partners`, `#beneluxroboticshackhton`, and paste post URL into submission before `14:00`).

### P2 — Polish / Aware-Only Items (Do Not Over-Engineer Before 14:00)

- **ElRobot vs Dobot Magician framing (`docs/BRIEF.md:8-14`):** State proactively in 1 sentence that `Corrector` is arm-agnostic (SO-101 supported in `arm.py`) and Dobot Magician's ~0.2 mm repeatability makes sub-mm calibration visible live in 2 minutes.
- **Cameras (`scripts/camera_view.py:70`, `viz/camera_view.html:150, 581`):** Keep closed during the 2-minute demo (default port `8090` collides with VLM; `Demo` mode still shows empty `"No marker 90-99"` card; `~72%` CPU). Open with `--port 8080` only if a judge asks to inspect stereo calibration.
- **Archive `results/taps.csv` before final judging run** so calibration/probe rows don't bloat `GET /api/taps` polling.
- **Offline HTML honesty polish:** `ipad-four-instruments.html` lacks an explicit `sim / illustrative` tag on `Δ = 0.42 mm`, `tap-bench-architecture.html:714` wipes `residuals = []` on bump, and `judging-showcase.html` uses green `pill-hw` styling for both measured hardware and software-verified features (keep verbal claims strictly aligned with what ran on Friday hardware).

---

## Full Detailed Gemini Reports

- [Gemini Reviewer A — iPad Screen, Model & Pipeline Audit](reviews/gemini_screen_and_pipeline_review.md)
- [Gemini Reviewer B — Overall Concept, Judging Rubric & Presentation Audit](reviews/gemini_presentation_and_concept_review.md)

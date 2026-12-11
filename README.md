# Self-Testing Tap-Bench

**Benelux Robotics Hackathon — Embodied AI track** (`northstar` · `imec NL and partners` · `#beneluxroboticshackhton`)

> **Status: Hackathon complete (archived).** The Benelux Robotics Hackathon (December 2026) has wrapped up. This repository is preserved as a read-only reference snapshot of the final hackathon build on `main`—including the complete offline simulation/demo stack, interactive judging pack, Dobot + iPad hardware bringup tooling, and automated test suite.

Factory and lab robots lose accuracy the moment a mount is bumped, a tool bends, or temperature drifts — and recalibrating them normally requires a specialist and expensive metrology gear. **We inverted robot evaluation:** a **Dobot Magician** taps object grab points shown on a flat **€200 consumer 11" iPad**, the capacitive touchscreen measures where every tap landed at **0.096 mm/px** with zero human labelling, and an online **Dual-Frame adaptive corrector** re-aims the arm after every tap while a live offline chart tracks convergence and bump recovery.

[How It Works](#how-it-works) · [Interactive Pitch Pack](#interactive-pitch-and-judging-pack-100-offline) · [Measured Hardware vs Simulation](#measured-hardware-vs-simulation-status) · [Quick Start](#quick-start-zero-hardware) · [Hardware Demo Runbook](#hardware-demo-preflight-and-bringup) · [Safety](#safety-by-design) · [Docs](#documentation) · [Layout](#repository-layout)

---

## How It Works

```mermaid
flowchart LR
    Loop["Tap Bench Loop (run_tap_bench.py)"] -->|POST /api/next| App["Tablet App (app/server.py)"]
    App -->|target x,y| VLM["Target (objects.json or L4 Qwen2.5-VL)"]
    VLM -->|target mm| Corr["Online Corrector (RLS + ResidualMap)"]
    Corr -->|command mm| Arm["Dobot Magician (USB or Jetson HTTP)"]
    Arm -->|capacitive tap| iPad["11-inch iPad Kiosk (0.096 mm/px)"]
    iPad -->|POST /api/tap| App
    App -->|GET /api/taps| Corr
    Corr -->|flushed row/tap| CSV["results/trials.csv"]
    CSV --> Chart["Live Chart (:8050) + HF Dataset"]
```

### Three Core Engineering Ideas

1. **One Locked iPad URL = Four Calibrated Lab Instruments** ([`scripts/ipad_screen.py`](scripts/ipad_screen.py), [`app/API.md`](app/API.md))
   iPadOS Safari normalizes touch coordinates by the active viewport — showing or hiding Safari's address bar shifts the viewport by ~75 CSS px (**~14 mm error in Y**). Opening `http://LAPTOP-IP:5000/` **once fullscreen** and switching modes remotely from the laptop (`app`, `board`, `latency`, `centre`, `blank`) turns one consumer tablet into four geometrically locked instruments:
   - **Touch metrology target (`app`)**: rotated top-down object photos with randomized tabletop scenes & lighting, logging exact normalized touches.
   - **0.1 mm capacitive Z-bed probe** ([`scripts/tablet_probe.py`](scripts/tablet_probe.py)): 5-point coarse (`0.5 mm`) + fine (`0.1 mm`) glass-height and tilt-plane finder — zero force sensor required.
   - **Pixel-exact ChArUco camera calibration board (`board`)**: self-sized to physical screen pixels for stereo camera intrinsics/extrinsics.
   - **Optical ArUco latency clock (`latency`)**: 100 ms `DICT_4X4_50` marker clock synced to the laptop to measure end-to-end camera pipeline latency.

2. **Dual-Frame Online Adaptation (`MapCorrector`)** ([`docs/TAP_BENCH.md`](docs/TAP_BENCH.md))
   When someone bumps the tablet, the *tablet* moved — the Dobot's own link-length and gear nonlinearity did not. `MapCorrector` separates:
   - **Fast tablet-frame RLS (`AffineCorrector`)**: forgetting factor `0.95` with a 7σ jump detector that resets RLS covariance after a bump so the arm re-learns the new tablet pose in a few taps.
   - **Slow 5×8 arm-frame `ResidualMap`**: indexed in *arm* coordinates and preserved across tablet bumps (only updating once affine has settled for 10 taps).
   - **Hardened guards & 4-corner calibration**: shared `OutlierGate` (60 mm hard cap + 4 mm innovation 2-tap debounce across `AffineCorrector`, `MapCorrector`, and `NeuralCorrector`), 15 mm step clamp (`--max-correction-mm`), and dedicated 4-corner calibration mode with live viewport-change detection (`--calibrate`, [`app/API.md`](app/API.md)).

3. **Modular AI & Edge Stack (Optional Extensions)**
   - **Zero-shot VLM grab points (`--vlm`)**: [`Qwen2.5-VL-3B`/`7B`](docs/GPU_VLM.md) hosted on a cloud NVIDIA L4 GPU predicts normalized grab points on novel objects over an SSH tunnel, with automatic per-object caching and instant fallback to [`app/objects.json`](app/objects.json) on any timeout or error.
   - **In-Context Neural Corrector (simulation ablation)**: 3-layer Pre-LN Transformer (~411k params) meta-trained across domain-randomized trajectories with directional backlash, bumps, and stray touches, exported to portable `<1 ms` pure-NumPy `.npz` CPU inference ([`docs/NEURAL_CORRECTOR.md`](docs/NEURAL_CORRECTOR.md)).
   - **Dual-C920 Stereo & Jetson Orin Nano (WendyOS)**: real-time 3D camera field view ([`docs/CAMERA_VIEW.md`](docs/CAMERA_VIEW.md)) with an H.264 AUD splitter + PyAV decode pipeline, plus an optional containerized Jetson Dobot HTTP bridge ([`docs/DOBOT_ON_JETSON.md`](docs/DOBOT_ON_JETSON.md)).

---

## Interactive Pitch and Judging Pack (100% Offline)

Open these directly in any browser at the table — zero Wi-Fi or external CDNs required (see [`docs/pitch/README.md`](docs/pitch/README.md)):

| Resource | Purpose | Controls / Notes |
|---|---|---|
| [`docs/pitch/judging-showcase.html`](docs/pitch/judging-showcase.html) | Interactive Judging Evidence Deck (**Creativity** & **Technical Execution**) | Hotkeys `[0]` Overview, `[1]` Creativity, `[2]` Technical Execution, `[T]` Dark/Light. Includes 30-seed curves, Jetson latency chart, 5-Change Stress Matrix, 5×8 `ResidualMap` heatmaps, and a drag-and-drop analyzer for real `results/trials.csv` logs. |
| [`docs/pitch/ipad-four-instruments.html`](docs/pitch/ipad-four-instruments.html) | Isometric figure: 1 locked €200 iPad = 4 lab instruments | Keys `1`–`4`, `Space` next, `P` pause, `T` Dark/Light. |
| [`docs/pitch/tap-bench-architecture.html`](docs/pitch/tap-bench-architecture.html) | Interactive isometric bench architecture (**simulation**) | `Space` tap, `B` bump 4 mm, `P` pause, `R` reset. Runs `AffineCorrector` + `SimTablet` math and is labelled `sim`. |
| [`docs/pitch/JUDGING_GUIDE.md`](docs/pitch/JUDGING_GUIDE.md) | 3-minute spoken pitch playbook & Top 10 judge Q&As | 20-second hook, timed rubric beats, split Hardware vs Sim cheat sheet, and safe table choreography. |

Re-run the reproducible 30-seed benchmark and rebuild the offline showcase (~8 s, pure Python stdlib):

```bash
python scripts/benchmark_judging.py --seeds 30 --out results/judging_benchmark.json
python scripts/build_judging_showcase.py --in results/judging_benchmark.json --out docs/pitch/judging-showcase.html
```

---

## Measured Hardware vs Simulation Status

> **Honesty & verification rule:** we strictly separate **measured real-hardware / CI results** from **reproducible simulation benchmarks**. This archived snapshot preserves the verified hardware subsystem measurements below alongside the reproducible 30-seed `SimTablet` benchmarks and full hardware bringup tooling; [`src/benelux_hack/bench_fit.py`](src/benelux_hack/bench_fit.py) fits real pose, noise `σ`, and `recommend_jump_mm(σ)` directly from hardware `results/trials.csv` logs.

### A. Verified on Real Hardware & CI

| Subsystem / Metric | Before | After | Source |
|---|---|---|---|
| **Jetson dual-C920 latency (1080p)** | `>5,000 ms` growing backlog (`7.7 fps`) | **`246 ms` median** (`~300 ms` p90, `10–11 fps`) | [`docs/CAMERAS.md`](docs/CAMERAS.md), [`scripts/camera_latency.py`](scripts/camera_latency.py) |
| **Jetson dual-C920 latency (720p live)** | `>5,000 ms` backlog | **`207 ms` median** (`16–17 fps/cam`) | [`src/benelux_hack/wendy_camera.py`](src/benelux_hack/wendy_camera.py) |
| **Laptop CPU (dual 1080p streams)** | `233%` | **`72%`** (**3.2× lower**) | H.264 AUD splitter + in-process PyAV |
| **iPad metrology & viewport lock** | ~75 CSS px (~14 mm Y) Safari chrome drift | **0.096 mm/px** (11" A16, 264 ppi), **0 mm** chrome drift | [`src/benelux_hack/screen.py`](src/benelux_hack/screen.py), [`app/static/screen.js`](app/static/screen.js) |
| **Dobot safety & Jetson deploy path** | Unchecked `pydobot` queue startup | Convex workspace, `SetHOMECmd(31)`, 0.1 mm Z-probe, 3 mm gate, 50 ms stop-fence | [`docs/DOBOT.md`](docs/DOBOT.md), [`docs/DOBOT_ON_JETSON.md`](docs/DOBOT_ON_JETSON.md) |
| **Automated CI verification** | — | **1,085 pytest tests passing** (`63` optional-dep skips), `ruff check` & `ruff format` green, secret/binary guard | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |

### B. Reproducible Simulation Benchmarks (`SimTablet`, 30 seeds unless noted)

*Conditions: `SimTablet` (10.1" sim frame, σ = 0.3 mm/axis → `0.376 mm` Rayleigh noise floor, 0.8 mm smooth arm-error field, 4 mm / 1.0° bump).*

| Experiment | Baseline / Ablation | Full System (`MapCorrector`) | Gain |
|---|---|---|---|
| **200-tap bump (30 seeds, bump @ tap 100)** — final-20 error | `none`: `5.26 mm` · `offset`: `2.14 mm` · `affine`: `0.62 mm` | **`0.436 mm`** (pre-bump `0.485 mm`) | **12×** vs none, **−30%** vs affine |
| **Post-bump recovery (30 seeds)** — elapsed taps to confirm 5-tap `<1 mm` [IQR] | `affine_no_reset`: **31** [29–34] · `affine`: **6** [5–9] | **`5` elapsed taps** [5–7] (enters `<1 mm` @ tap 1, 100% rec) | **6.2× faster** vs un-reset RLS |
| **Dual-frame 5×8 map retention** | Single-seed (`seed=0`, 6 mm / 1.5° bump) · 30-seed 600-tap post-bump 50 (`map_wiped`: `0.816 mm`) | **`r = 0.9956`** map correlation · **`0.615 mm`** post-bump 50 · **`0.417 mm`** final-100 | **−24.6%** post-bump vs wiped; **−31.7%** final-100 vs affine |
| **35 mm stray capacitive touches (30 seeds)** — next-tap error | Unguarded RLS: **`27.05 mm`** | Guarded (25 mm outlier + 15 mm clamp): **`0.515 mm`** (100% rejected) | **52.5×** lower post-glitch error |
| **Continuous drift (30 seeds, 8 mm / 2.4° over 200 taps)** — final-20 | `none`: `7.95 mm` · `offset`: `2.79 mm` · `affine`: `0.93 mm` | **`0.823 mm`** | **9.7×** lower drift error |
| **High noise (30 seeds, σ = 0.8 mm)** — paired no-bump false resets | Fixed `jump_mm=2.0`: **66.3** resets (`2.07 mm` steady) | Auto `recommend_jump_mm=5.2`: **0.43** resets (`1.27 mm` steady) | **154×** fewer false resets |

---

## Quick Start (Zero Hardware)

Requires **Python 3.12+** (see [`docs/LAPTOP_SETUP.md`](docs/LAPTOP_SETUP.md) for the full team checklist, or paste [`docs/LOCAL_AGENT_PROMPT.md`](docs/LOCAL_AGENT_PROMPT.md) into your AI coding assistant):

```bash
pip install flask numpy pillow "opencv-contrib-python>=4.7" pytest ruff==0.17.6
git config core.hooksPath .githooks          # enable local secret/binary/ruff commit guard
```

Copy `.env.example` to `.env` (gitignored; leave hardware ports blank for offline sim).

### Try the Full Stack Offline in 30 Seconds

```bash
# 1. End-to-end offline rehearsal (starts app/server.py in a temp dir, runs 25 sim taps + bump, verifies CSVs)
python scripts/demo_preflight.py --rehearse

# 2. Interactive 2D visual tap-bench simulator in your browser (http://127.0.0.1:8070/)
python scripts/sim_bench_view.py --open

# 3. Live accuracy chart (terminal 1) + simulated tap bench (terminal 2, separate --out so real trials.csv is never overwritten)
python scripts/live_chart.py --csv results/sim_trials.csv --open
python scripts/sim_tap_bench.py --delay 0.3 --trials 200 --bump-at 100 --out results/sim_trials.csv

# 4. Virtual dual-camera 3D field view (no cameras needed, http://127.0.0.1:8080/)
python scripts/camera_view.py --sim --open
```

---

## Hardware Demo Preflight and Bringup

Follow the fast-path **[`docs/MORNING_CHECKLIST.md`](docs/MORNING_CHECKLIST.md)**, the full **[`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md)**, and **[`docs/SETUP_AND_CALIBRATION.md`](docs/SETUP_AND_CALIBRATION.md)**. Use `python scripts/morning_setup.py --launch-services` to start the tablet app and live chart. Only after completing homing, anchoring, and Z-bed probing below, you can run either `run_tap_bench.py` directly or the one-command physical Dobot demo wrapper `python scripts/demo.py` (which passes `--yes` to `run_tap_bench.py` and moves the arm). Keep a hand near the **Dobot base power switch** whenever running `scripts/demo.py` or any command with `--yes`.

```powershell
# 1. One-command status + launch tablet app (:5000) & live chart (:8050), then print timestamped run plan
$env:PYTHONPATH = "$PWD\src"
python scripts/morning_setup.py --launch-services     # open printed http://<LAN-IP>:5000/ on iPad ONLY
python scripts/morning_setup.py --plan-data-run       # read-only plan with fresh timestamped CSV paths

# 2. Home Dobot (iPad OUT of the way!), centre anchor & 5-point capacitive Z-bed levelling (docs/DOBOT.md)
python scripts/dobot_check.py --home --yes
python scripts/ipad_screen.py centre                  # red dot on iPad; guide stylus ~0.5-1 mm above dot
python scripts/tablet_probe.py --save-anchor          # read-only -> results/tablet_anchor.json
python scripts/ipad_screen.py app                     # return to app mode before probing (centre mode returns HTTP 423)
python scripts/tablet_probe.py --anchor-file --max-travel 6          # plan only; verify floor / DOBOT_Z_MIN first (docs/DEMO_SCRIPT.md)
python scripts/tablet_probe.py --anchor-file --max-travel 6 --yes    # probes glass -> results/tablet_level.json
python scripts/demo_preflight.py --anchor-file results/tablet_anchor.json --level-file results/tablet_level.json

# 3. Live calibration & tap-bench run (use a fresh timestamped --out from --plan-data-run, and point live_chart.py --csv at it; click "Pause for Bump" on :8050 before a judge moves the iPad)
python scripts/run_tap_bench.py --tapper dobot --trials 40 --calibrate --corrector affine --level-file results/tablet_level.json --tap-retries 1 --out results/trials_affine_run1.csv --yes
```

*Optional extensions:* pass `--corrector neural --weights results/neural_best.npz` to compare the GPU-trained in-context neural corrector ([`docs/NEURAL_CORRECTOR.md`](docs/NEURAL_CORRECTOR.md)), or add `--vlm --vlm-timeout 5` with `vlm_server.py` tunnelled on port `8090` ([`docs/GPU_VLM.md`](docs/GPU_VLM.md)).

---

## Safety by Design

Every motion path adheres to [`REVIEW.md`](REVIEW.md) rule 3:

- **Dry-run by default:** `dobot_check.py`, `dobot_grid_test.py`, `tablet_probe.py`, and `run_tap_bench.py --tapper dobot` print their plan/checklist and **never move without `--yes`**.
- **Workspace & floor enforcement:** strict convex workspace box (`x ∈ [150, 300]`, `|y| ≤ 150`, `reach ≤ 310 mm`), configurable `DOBOT_Z_MIN` floor, conservative default speed (`25`), and 19 mm calibration inset.
- **Glass protection:** 0.1 mm capacitive Z-probe (`tablet_probe.py`) with hard `--max-travel` limits plus mandatory 3 mm visual hover gate (`dobot_check.py --tap`) before tapping.
- **Estimator bounds & Safe Bump Pause:** shared `OutlierGate` (60 mm cap + 4 mm innovation 2-tap debounce) and 15 mm correction step clamp (`bench.py`, `neural_corrector.py`), plus **Safe Bump Pause** (`bump_pause.py`) which parks and verifies the stylus at hover height before signalling `PAUSED AT HOVER — SAFE TO MOVE IPAD`.
- **Guaranteed stop path:** `try/finally` context managers halt the queue, wait for rest, and conditionally lift to hover once settled on error or Ctrl+C (skipping the lift with a warning if settling or pose read fails); the Jetson service adds 50 ms stop-fencing and fault latching.

---

## Build in Public

Publish real runs to the public Hugging Face dataset (**[`VitruvianHackathon/tap-bench-results`](https://huggingface.co/datasets/VitruvianHackathon/tap-bench-results)**) and static live-chart Space (**`VitruvianHackathon/tap-bench-chart`**):

```bash
python scripts/push_results_hf.py                                                  # dry run (uploads nothing)
python scripts/push_results_hf.py --space VitruvianHackathon/tap-bench-chart --yes # public upload
```

Mandatory hackathon social tags for X / LinkedIn posts (drafts in [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md)): **northstar**, **imec NL and partners**, and **#beneluxroboticshackhton**.

---

## Documentation

### Demo, Pitch & Strategy
- [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) — proposal, team roles, architecture flow, and timeline.
- [`docs/MORNING_CHECKLIST.md`](docs/MORNING_CHECKLIST.md) — fast-path Friday connect-and-go checklist (`morning_setup.py`) and troubleshooting table.
- [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) — Friday morning bringup runbook, 2-minute live judge demo, fallback ladder, and Build-in-Public drafts.
- [`docs/pitch/README.md`](docs/pitch/README.md) — offline interactive figures and rebuild/audit commands.
- [`docs/pitch/JUDGING_GUIDE.md`](docs/pitch/JUDGING_GUIDE.md) — 3-minute spoken pitch playbook, verified numbers cheat sheet, and Top 10 judge Q&As.
- [`docs/REVIEW_OF_APPROACH.md`](docs/REVIEW_OF_APPROACH.md) — critical design review, ranked live-demo risks, and priorities.
- [`docs/GEMINI_REVIEW.md`](docs/GEMINI_REVIEW.md) — pre-demo review index ([screen & pipeline](docs/reviews/gemini_screen_and_pipeline_review.md), [presentation & concept](docs/reviews/gemini_presentation_and_concept_review.md)).
- [`docs/audits/2026-12-04-architecture-audit.md`](docs/audits/2026-12-04-architecture-audit.md) — end-to-end architecture audit and P0/P1 safety, HTTP & CI hardening record.

### Setup & Hardware
- [`docs/LAPTOP_SETUP.md`](docs/LAPTOP_SETUP.md) — laptop Python/conda, USB, commit-hook, and PR checklist.
- [`docs/LOCAL_AGENT_PROMPT.md`](docs/LOCAL_AGENT_PROMPT.md) — copy-paste prompt for AI coding assistants to set up a teammate's laptop.
- [`docs/SETUP_AND_CALIBRATION.md`](docs/SETUP_AND_CALIBRATION.md) — step-by-step physical assembly and calibration checklist.
- [`docs/DOBOT.md`](docs/DOBOT.md) — Dobot Magician driver, homing, safety defaults, 5-point Z-probe, and grid test.
- [`docs/DOBOT_ON_JETSON.md`](docs/DOBOT_ON_JETSON.md) — running the Dobot via the containerized Jetson WendyOS HTTP service (`BuildKit` deploy path).
- [`docs/JETSON.md`](docs/JETSON.md) — Jetson Orin Nano (WendyOS) connection, Wi-Fi, and entitlements.

### Bench, Learning & Vision
- [`docs/TAP_BENCH.md`](docs/TAP_BENCH.md) — correction loop math (`AffineCorrector`, `MapCorrector`), simulator, and `run_tap_bench.py` CLI.
- [`docs/SIM_VIEW.md`](docs/SIM_VIEW.md) — 2D Canvas simulator (`sim_bench_view.py`) and real-to-sim calibration (`bench_fit.py`).
- [`docs/NEURAL_CORRECTOR.md`](docs/NEURAL_CORRECTOR.md) — In-Context Neural Corrector Transformer, overnight L4 trainer, and `<1 ms` pure-NumPy inference.
- [`docs/LIVE_CHART.md`](docs/LIVE_CHART.md) — offline accuracy chart (`live_chart.py`), object card, and Hugging Face publishing.
- [`docs/GPU_VLM.md`](docs/GPU_VLM.md) — `Qwen2.5-VL` grab-point server on GCP L4, SSH tunnel, stdlib client, and `--vlm` bench integration.
- [`docs/CAMERAS.md`](docs/CAMERAS.md) — dual Logitech C920 layout C study, iPad ChArUco calibration, latency measurement, and PyAV optimization.
- [`docs/CAMERA_VIEW.md`](docs/CAMERA_VIEW.md) — live dual-camera overlays and real-time 3D workspace view (`camera_view.py`).
- [`docs/CAMERA.md`](docs/CAMERA.md) — optional one-camera screen check from ArUco corner markers (`/?markers=1`, off by default; `camera_check.py`).
- [`app/API.md`](app/API.md) — single-source-of-truth contract for the tablet Flask server, coordinates, scenes, and remote screen modes.

### Track Background & SO-101
- [`docs/BRIEF.md`](docs/BRIEF.md) — hackathon day brief, judging criteria, and ElRobot/SO-101 hardware overview.
- [`docs/PROPOSED_IDEAS.md`](docs/PROPOSED_IDEAS.md) — organiser starting points.
- [`docs/RESOURCES.md`](docs/RESOURCES.md) — LeRobot, hardware, and sponsor tooling crash course.
- [`docs/SIM.md`](docs/SIM.md) — MuJoCo SO-101 simulation setup and scripted pick-and-place demo (paused stretch goal).

---

## Repository Layout

- **`src/benelux_hack/`** — shared library (pure-stdlib core where possible):
  - *Bench & learning:* `bench.py` (`TabletFrame`, `AffineCorrector`, `MapCorrector`, `ResidualMap`, `TrialLog`), `bench_sim.py` (`SimTablet`), `bench_fit.py` (real-to-sim empirical fit & `recommend_jump_mm`), `bench_app.py` (`AppClient`, `VLMTargetResolver`, retries), `neural_corrector.py` (in-context Transformer + pure-NumPy `.npz` runtime), `judging_bench.py` (30-seed benchmark suite).
  - *Hardware & safety:* `config.py` (`.env` loader), `safety.py` (`safe_robot()`), `bump_pause.py` (Safe Bump Pause hover lock), `dobot.py` (`DobotArm`, workspace box, `SetHOMECmd`), `remote_dobot.py` (Jetson HTTP client), `tablet_probe.py` (5-point capacitive bed levelling), `preflight.py` (shared read-only checks), `arm.py` & `sim.py` (SO-101 MuJoCo interface).
  - *Tablet kiosk, vision & VLM:* `screen.py` (single-URL remote iPad modes), `board.py` (ChArUco board math), `vision.py` (intrinsics/extrinsics/triangulation), `cameras.py` & `wendy_camera.py` (local + low-latency Jetson PyAV/AUD cameras), `camera_scene.py` (3D live scene builder), `camera_target.py` (camera-based target finder), `screen_camera.py` (optional corner-marker screen check), `latency.py` (optical ArUco clock math), `vlm_grab.py` (stdlib GPU VLM client).
- **`scripts/`** — CLI entry points:
  - *Preflight & bringup:* `demo.py`, `morning_setup.py`, `doctor.py`, `demo_preflight.py` (`--rehearse`), `dobot_check.py`, `dobot_grid_test.py`, `tablet_probe.py`, `ipad_screen.py`, `run_tap_bench.py`.
  - *Charts, sim & judging:* `live_chart.py`, `push_results_hf.py`, `sim_tap_bench.py`, `sim_bench_view.py`, `benchmark_judging.py`, `build_judging_showcase.py`, `train_neural_corrector.py`.
  - *VLM, cameras & SO-101:* `vlm_server.py`, `vlm_predict.py`, `camera_view.py`, `camera_calibrate.py`, `camera_latency.py`, `camera_layout_study.py`, `camera_target_eval.py`, `camera_check.py`, `make_markers.py`, `board_server.py`, `latency_page.py`, `fetch_sim_assets.py`, `sim_pick_place.py`.
- **`app/`** — tablet test app (`app/server.py`, `app/static/index.html`, `app/static/screen.js`, `app/objects.json`, `app/API.md`).
- **`chart/` & `space/`** — zero-dependency offline live accuracy chart (`?ymax=` cap, threshold pills, Pause for Bump) and Hugging Face Space card.
- **`viz/`** — 3D camera field viewer HTML (`viz/camera_view.html`).
- **`jetson/dobot_service/`** — containerized WendyOS HTTP service (`app.py`, `Dockerfile`, `wendy.json`, `sync_driver.py`).
- **`docs/pitch/`** — offline interactive HTML pitch visuals, Anatomy build scripts, and judging guide.
- **`tests/`** — 1,085 pytest unit and integration tests passing in CI (plus 63 optional-dependency skips).

---

## Archive & Local Verification

This repository is archived (read-only) following the Benelux Robotics Hackathon. For historical workflow and safety review standards, see [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`REVIEW.md`](REVIEW.md).

If you fork or run the codebase locally, run the repo checks as separate commands (Windows PowerShell 5.1 does not support `&&`):

```powershell
ruff check .
ruff format --check .
pytest -q
```

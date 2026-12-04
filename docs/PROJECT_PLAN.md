# Project plan: grasp-accuracy self-test bench

## The idea (proposal)

A robot that **tests and improves its own accuracy**.

- A tablet lies flat in front of the Dobot Magician and shows photos of real objects (mug, pen, screw).
  Each photo has a marked grab point.
- The arm taps the grab point with a stylus. The touchscreen records exactly where it landed, so the
  **error is measured automatically**, in millimetres, with no human in the loop.
- After every tap the arm **corrects itself**. Over hundreds of runs the error drops, and a live chart
  shows it.

> **Update, Thu 3 Dec afternoon:** we switched the tapping arm from the SO-101 to the **Dobot
> Magician** (Gonzalo owns it; it holds a stylus in the pen holder). Daniel owns simulation, the
> correction loop and the cloud side (Google Cloud, the Hugging Face dataset and Space). The
> correction loop is developed against a simulated tablet first, so it works before the hardware does.

**Why it matters:** robots in factories and labs lose accuracy (wear, a bumped mount, temperature).
Re-calibrating them needs an expert and expensive tools. This bench does it with a €200 tablet, by itself.

**Live demo (Friday):** the judges bump the table or move the tablet. The error jumps on the chart, then
the arm learns it back down in front of them.

**Judging fit:** creativity (the robot grades itself), live demo (the chart moves live), technical
execution (calibration, error model, before/after numbers), build in public (a time-lapse of the chart).

## Status, Thu 3 Dec ~15:00

**Merged and working (in simulation and against the real app; not yet on the real arm):**

- Tablet app with first-tap and double-tap fixes (#23, #26, Tuana).
- Tap bench core, simulator and the loop joined to the app, `scripts/run_tap_bench.py` (#24, #27,
  Daniel).
- Fast correction (affine, resets on a bump) and slow correction (residual map over the arm
  workspace) (#24, #28, Daniel).
- Dobot Magician driver with safety defaults and homing (#21, Daniel; Gonzalo owns the arm) and the
  required tablet-height check before a real run (#30, Gonzalo).
- Live accuracy chart and Hugging Face publish script (#29 with #31, Daniel and Jaime), plus the
  per-tap object card (#40).
- Visual 2D simulator and real-to-sim fit `bench_fit.py` (#34, Gonzalo).
- Top-down object pictures with a random rotation (#33, Tuana) and tablet app trial history,
  tap-to-full-screen and `run_id` (#41).
- Arm-only Dobot grid test `scripts/dobot_grid_test.py` (#36) and 11" iPad default frame with
  corner preflight in `run_tap_bench.py` (#37).
- Hardened tap-bench correctors (step clamp, outlier guard), clean `DobotError`/`WorkspaceError`
  exit handling and Windows `127.0.0.1` default URL (#44).
- GPU VLM grab-point server, client and CLI (`docs/GPU_VLM.md`, #42) and interactive isometric
  pitch architecture figure (`docs/pitch/`, #39).

**In review:** #32 cameras: two C920s calibrated on a ChArUco board shown on the iPad (Daniel,
draft until run on hardware).

**Next:**

1. First real Dobot run through the app, following
   [SETUP_AND_CALIBRATION.md](SETUP_AND_CALIBRATION.md) (Gonzalo on the arm, Daniel on the loop).
2. Calibration mode in the app, spec "PROPOSED: calibration mode" in
   [app/API.md](../app/API.md) (Tuana).
3. Overnight rendered simulation on cloud L4 GPU (`sim-l4`): auto-powers off at **09:00** Friday
   (first action at **08:30** arrival: pull tonight's `best.npz` + `best_summary.json` from
   `sim-l4` before its **09:00** power-off, with `work@vitruvian` as backup; Daniel).

**Simulation honesty:** the simulator's default error (offset, rotation, scale, arm error field,
noise) is a model we chose, so the sim numbers only show that the pipeline works. Once real trials
exist, Gonzalo's fit (#34) sets the simulator's error model from the real `results/trials.csv`, so
the sim then matches the real bench.

## Roles (4 people)

| Role | Owns | Done when |
|---|---|---|
| **A. Arm & calibration** | Home the Dobot, measure tablet height (`DOBOT_TABLET_Z`), stylus in pen holder, `DobotArm.tap(x, y)` | The arm taps any tablet point within about 1 cm |
| **B. Test app** | A web page on the tablet: shows the target, records the touch, sends both to the laptop | Every tap shows up on the laptop as one line of data |
| **C. Learning & correction** | Turns errors into a correction, run loop of hundreds of taps | Error after 100 taps is clearly lower than at the start |
| **D. Results & show** | Live accuracy chart, demo script, video, X/LinkedIn post, pitch | A 2-minute demo that works and a posted video |

## How the parts connect

Everything runs from one laptop, on the same Wi-Fi as the tablet.

1. **C asks the app for a target** (`POST /api/next`): the app picks an object from `app/objects.json` and returns `{trial_id, object, image, target: {x, y}}` (normalised `0..1`, see `app/API.md`).
2. **B's app shows it** on the tablet.
3. **C asks A to move:** `arm.tap(x_mm, y_mm)`. It goes to the target plus the current correction, presses down, and lifts.
4. **B's app records the touch** (`POST /api/tap`, normalised `touch: {x, y}`) to `results/taps.csv`, and C reads it back via `GET /api/taps?since=`.
5. **C logs the error** (touch minus target, in mm) to `results/trials.csv` and updates the correction.
6. **D's chart reads** `results/trials.csv` and plots the error per trial live.

Tablet pixels to millimetres: tap the 4 corners once at the start and fit a simple mapping (`--calibrate` in `scripts/run_tap_bench.py`).

## Steps and timeline

### Today (Thu, until 16:00)

| Time | A. Arm | B. App | C. Learning | D. Results |
|---|---|---|---|---|
| 12:30–13:30 | Home the Dobot, measure tablet height, check pose (`scripts/dobot_check.py`) | Web page that shows an image and logs touches | Plan the data format, write `trials.csv` logger | Find object photos, mark grab points |
| 13:30–14:30 | Mount the stylus in the pen holder; **check the tablet registers it** | Send touches to the laptop (small Flask server) | 4-corner calibration: tablet px ↔ arm mm | Chart script reading `trials.csv` |
| 14:30–16:00 | `DobotArm.tap(x, y)` in `dobot.py` (workspace-checked, lifts on stop) | Full screen, big photos, test on the tablet | **First full loop: target → tap → error logged** | Film the first taps, draft the post |

**Goal by 16:00:** one full loop works, even if it's inaccurate.

### Tomorrow (Fri, 08:30–14:00; internal freeze 12:30)

| Time | Everyone |
|---|---|
| 08:30 | **Arrival — first action:** pull tonight's `best.npz` + `best_summary.json` from `sim-l4` before its **09:00** power-off (backup on `work@vitruvian`), then preflight & home the Dobot |
| 08:45–10:00 | Bed probe, 40-tap calibration, correction on: check the error goes down (C leads, A watches the arm) |
| 10:00–11:00 | "Bump test": move the tablet, check it recovers. Fix what breaks. |
| 11:00–11:45 | D: final chart and before/after numbers, record 30 s video, draft Build-in-Public post |
| 11:45–12:30 | Rehearse the 2-minute demo twice. **12:30 internal code & demo freeze.** |
| 12:30–13:45 | **75-minute buffer:** final rehearsal, publish Build-in-Public post (tag **northstar**, **imec NL and partners**, `#beneluxroboticshackhton`), and upload submission with post link |
| **14:00** | **Official hard deadline:** submit project before judging starts (per organisers' kickoff slide) |

## Risks and backups

- **Stylus not detected:** a capacitive stylus held by plastic often doesn't register. Wrap it in foil and
  run a thin wire to a metal part or someone's hand. Test this first (A, 13:30).
- **Arm wobbles:** borrow 2 G-clamps from the organisers. Never hand-hold it.
- **Correction too slow to show:** start the demo with a big fake offset, so the learning curve is obvious.
- **Wi-Fi problems:** run the app in the laptop's browser with a touchscreen, or use the venue hotspot.

## Using the repo

- Arm code goes in `src/benelux_hack/`: `dobot.py` (`DobotArm` context manager: halts on
  error/Ctrl+C and lifts to hover once settled) for the Dobot tap bench, and `arm.py` +
  `safe_robot()` for the SO-101.
- No ports in code: put them in `.env` (see `.env.example`).
- Tap logs (`results/`) stay out of git.
- One small PR per part. Branches are named `<name>/<topic>`, e.g. `tuana/test-app`.

## Task B: tablet test app

**What it is:** a small web server on the laptop and one web page on the tablet. The tablet joins the
same Wi-Fi and opens `http://LAPTOP-IP:5000/`. The page shows an object and its grab point, and
sends every touch to the server, which saves it to `results/taps.csv`.

**Files:**

| File | Owner | Job |
|---|---|---|
| `app/static/index.html` | Tuana | The tablet page: shows the target, catches touches, sends them |
| `app/server.py` | Teammate | Flask server: picks targets, saves taps, serves data to A and C |
| `app/API.md` | Both | **The contract.** Endpoints, JSON fields, coordinates, CSV columns |
| `app/CLAUDE.md` / `AGENTS.md` | Both | Rules for your AI agents so they stay consistent |
| `app/objects.json` | Both (D adds photos) | Objects and their grab points |

**Setup (both laptops):**

1. GitHub Desktop: **Fetch origin**, **Pull**.
2. Activate your Python 3.12 environment (`conda activate lerobot` or your `.venv`), then `pip install flask` (if not already installed).
3. Start the server: `python app/server.py`. Open `http://localhost:5000/?finger=1` (port `5000`
   is the default; use `APP_PORT` if configured differently) and click: a row appears in
   `results/taps.csv`.
4. Find the laptop's IP with `ipconfig` (IPv4 address) and open `http://LAPTOP-IP:5000/?finger=1`
   on the tablet for the finger-tap test (leave off `?finger=1` during a robot run, since finger
   mode is off by default; replace `5000` with `APP_PORT` if configured differently). If it doesn't
   load, allow Python through the Windows firewall (private networks).

**How you two work together:**

- Each person works on their own branch: `tuana/tablet-page` and `FRIEND/server`.
- Only edit your own file. If you need a change in the other file or in the API, say it out loud,
  update `app/API.md` first, then both code it.
- Commit and open a small PR often (every hour or so), so you both stay up to date.

**Steps:**

| | Tuana (page) | Teammate (server) |
|---|---|---|
| 1 | Run the starter, tap with a finger, see the red dot | Run the starter, check `taps.csv` fills |
| 2 | Full-screen button, bigger target, hide the controls | Keep a history of targets per `trial_id` |
| 3 | Test with the stylus on the real tablet | `GET /api/taps?since=` & double-tap guard (done); optional reset endpoint |
| 4 | Show the last error big on screen for the demo | Test C's loop (`scripts/run_tap_bench.py`) end to end against the app |

**First goal:** a finger tap on the tablet makes a new row in `results/taps.csv`. The starter code
already does this, so step 1 is just checking it works on your laptops and the tablet.

# Friday Judging Pitch & Q&A Playbook — Self-Testing Tap-Bench

Read this in **3 minutes** before judges arrive at the table. Everything below is grounded in real merged code, real hardware measurements, and our reproducible 30-seed benchmark (`results/judging_benchmark.json`).

**Open these 3 offline tabs in your browser before judging starts** (zero Wi-Fi needed):
1. `docs/pitch/judging-showcase.html` — main rubric deck (hotkeys: `[0]` Overview, `[1]` Creativity, `[2]` Technical Execution, `[T]` Dark/Light theme)
2. `docs/pitch/ipad-four-instruments.html` — companion isometric visual for Criterion 1
3. `docs/pitch/tap-bench-architecture.html` — companion interactive bench (`Space` tap, `B` bump, `R` reset)
*(Plus `http://127.0.0.1:8050/` live chart when the real Dobot is running.)*

---

## 1. The 20-Second Elevator Hook

> "Factory and lab robots lose accuracy the moment someone bumps a table or temperature drifts — and recalibrating them takes a specialist and a €20,000 motion-capture rig. **We inverted robot evaluation:** a €200 consumer iPad becomes the target, the 0.096 mm/px ground-truth metrology sensor, the Z-bed probe, the camera calibration board, and the latency clock — all in one locked fullscreen page. In our 30-seed `SimTablet` benchmark (4 mm / 1° bump, σ = 0.3 mm), our dual-frame online learner enters `<1 mm` error on tap 1 and completes a sustained 5-tap `<1 mm` recovery window in 5 elapsed taps — and once we capture a physical Friday run, we load its actual measured `trials.csv` live at the table *(end-to-end physical-arm recovery remains unverified until that hardware run completes)*."

---

## 2. Rubric #1 — Creativity Pitch (45–60 seconds)

*Goal: show why both the **idea** and **how we made it work** are genuinely original.*

**Visual cue:** Press **`1`** in `judging-showcase.html` (Tab `1 · Creativity`), then pop open `ipad-four-instruments.html` for 10 seconds, then scroll to **Fig 1.2 (Dual-Frame 5×8 Heatmaps)**.

> "Three things make this genuinely different from standard robot demos:
>
> **First, one locked iPad viewport acts as four calibrated lab instruments** *(click `ipad-four-instruments.html`)*. We noticed that even Safari's address bar shifting by 75 pixels introduces a 14 mm calibration error. So the iPad opens **one URL once, fullscreen**, and our laptop switches it remotely between four instruments: the rotated object tap target, a 0.1 mm capacitive Z-bed levelling probe (zero force sensor needed!), a pixel-exact ChArUco camera calibration board, and an ArUco latency clock.
>
> **Second, Dual-Frame Memory: separating 'the world moved' from 'my arm is crooked'** *(point at Fig 1.2's three 5×8 heatmaps and hover a cell)*. When the iPad is bumped, the tablet moved — the Dobot's own link-length and gear nonlinearity did not. Our `MapCorrector` splits fast tablet-frame RLS (which resets on a 7σ jump) from a slow 5×8 arm-frame `ResidualMap` indexed by arm command. Two separate simulation experiments prove it: in our single-seed (`seed=0`) 5×8 map proof after a **6 mm / 1.5°** knock, **spatial correlation stays at r = 0.9956**; and in our separate 30-seed 600-tap run with a **4 mm / 1°** bump at tap 300 *(click 'Compare MapCorrector (Kept) vs Wiped')*, keeping the map cuts immediate post-bump 50-tap error by **24.6%** (`0.615 mm` vs `0.816 mm`) versus wiping it.
>
> **Third, semantic-versus-precision split:** our cloud L4 `Qwen2.5-VL` picks a zero-shot grab point on *any* object photo a judge hands us, while our lightweight local online learner executes to sub-mm precision without ever retraining the VLM."

---

## 3. Rubric #3 — Technical Execution Pitch (60–75 seconds)

*Goal: prove systematic testing, measurable hardware breakthroughs, and resilience to task-relevant change.*

**Visual cue:** Press **`2`** in `judging-showcase.html` (Tab `3 · Technical Execution`). Keep it interactive — click the chips!

> "We engineered this like a real robotics system, not a fragile hackathon script — and we separate **Measured Hardware** (green pills) from **30-Seed Reproducible Sim** (blue pills) everywhere.
>
> **What we tested and fixed on real hardware** *(scroll to Fig 3.2)*: When we streamed dual Logitech C920s from our Jetson Orin Nano, latency blew past **5,000 ms** as an unbounded backlog at **233% laptop CPU**. Using our own iPad ArUco latency clock (`camera_latency.py`), we root-caused it to `ffmpeg`'s 5 MB probe buffer and an 8 fps Windows `bgr24` pipe bottleneck. Writing an H.264 Access-Unit-Delimiter splitter + in-process PyAV decode dropped latency **20.3×** to **246 ms at 1080p** (**207 ms at 720p**, 16–17 fps) and cut CPU **3.2×** to **72%**. We also built convex workspace bounds, firmware `SetHOMECmd`, 0.1 mm Z-probing, 50 ms stop-fencing on the Jetson bridge, and **419+ automated pytest tests** passing CI.
>
> **What we ablated and how it handles change** *(point to Fig 3.1, click 'Reset Ablation', then click through Fig 3.3 tabs)*: Across 30 `SimTablet` seeds (4 mm / 1° bump, σ = 0.3 mm), mean-offset fails on rotation (`2.14 mm`), and naive affine RLS drags for **31 elapsed taps** to confirm a 5-tap `<1 mm` window (window starts at tap 27). Adding our 7σ covariance reset + dual-frame memory cuts elapsed 5-tap `<1 mm` recovery to **5 taps** (entering `<1 mm` at tap 1, `100%` recovery) and reaches **`0.417 mm`** over 600 taps — **31.7% better than affine** and nearly on the `0.376 mm` theoretical noise floor.
>
> And we stress-tested **five task-relevant changes** *(click tabs 1–5 in Fig 3.3)*:
> 1. **Physical bumps from 2 mm up to 12 mm / 3°** — 100% recovery across all levels in 30-seed sim (`6.5 → 13.5` elapsed taps to confirm a 5-tap `<1 mm` window).
> 2. **Continuous thermal/wear drift (8 mm + 2.4° over 200 taps)** — `MapCorrector` holds `0.82 mm` while uncalibrated diverges to `7.95 mm`.
> 3. **Capacitive stray touches (35 mm glitches, PR #44)** — unguarded RLS blows up to **`27.05 mm`** on the next tap; our 25 mm outlier guard + 15 mm clamp rejects **100%** of glitches and holds **`0.515 mm`** (a **52.5× improvement**).
> 4. **Higher hardware noise (σ = 0.3 → 1.2 mm)** — in paired no-bump episodes, fixed `jump_mm=2.0` collapses with **66.3 false resets** at σ=0.8 mm (`97.1` at σ=1.2 mm); `bench_fit.recommend_jump_mm(σ)` cuts paired no-bump false resets to **0.43** (`0.30` at σ=1.2 mm), while transparently trading off sub-threshold bump triggers (a 4 mm bump triggers `63%` at `jump_mm=5.2` and `10%` at `jump_mm=7.8`, letting RLS forgetting absorb smaller shifts without false-reset collapse), and `bench_fit` recovers pose within `0.053 mm` MAE.
> 5. **Novel objects, lighting, table height, and moved cameras** — handled by random 0–360° scenes, L4 Qwen2.5-VL, our 5-point Z-probe, and self-posing dual C920s.
>
> *(If real Friday `results/trials.csv` is ready, drag it into Fig 3.4 right in front of the judge to show live measured hardware stats!)*"

---

## 4. Verified Numbers Cheat Sheet

Never guess a number — keep this split clear so judges trust our scientific rigor.

### A. Measured on Real Hardware & CI (`[Measured Hardware]` / `[Repo Verified]`)

| Metric | Before | After | Proof / PR |
|---|---|---|---|
| Jetson dual-C920 latency (1080p) | **>5,000 ms** growing backlog (7.7 fps) | **246 ms** median / ~300 ms p90 (10–11 fps) | PR #48 (`camera_latency.py`, iPad clock) |
| Jetson dual-C920 latency (720p live) | >5,000 ms backlog | **207 ms** median (16–17 fps/cam) | PR #48 (`wendy_camera.py`) |
| Laptop CPU (dual 1080p streams) | **233%** | **72%** (**3.2× lower**) | PR #48 (PyAV + AUD splitter) |
| iPad touch metrology pitch | Manual / external rig | **0.096 mm/px** (11" A16, 2360×1640, 264 ppi) | PR #37 (`bench.IPAD_11`) |
| Viewport chrome drift eliminated | ~75 CSS px (~**14 mm** Y error) | **0 mm** (1 locked fullscreen URL, 4 modes) | PR #50 (`screen.py`, `app/static/screen.js`) |
| Capacitive Z-bed levelling probe | Hand-jog / ruler guess | **0.5 mm coarse → 0.1 mm fine** + tilt plane (>1° warn) | PR #49 (`tablet_probe.py`) |
| Dobot safety & remote bridge | Unchecked pydobot startup | Convex box, `SetHOMECmd(31)`, 3 mm gate, **50 ms** stop-fence | PR #21, #30, #36, #46 |
| Automated test coverage | Ad-hoc scripts | **440+ pytest tests**, ruff lint/format green | 50+ PRs, pure-stdlib core |

### B. Reproducible Simulation Benchmarks (`[30-Seed Sim]` & `[Single-Seed Sim]`, `results/judging_benchmark.json`)
*Conditions: `SimTablet` (10.1" sim frame, σ = 0.3 mm/axis → **0.376 mm** Rayleigh noise floor, 0.8 mm smooth arm-error field). End-to-end physical-arm recovery is unverified until a real Friday `trials.csv` run is captured and reported.*

| Experiment / Metric | Baseline / Ablation | Our Full System (`MapCorrector`) | Headline Gain |
|---|---|---|---|
| **200-tap bump (30 seeds, 4 mm / 1.0° @ tap 100):** Final-20 error | `none`: 5.26 mm · `offset`: 2.14 mm · `affine`: 0.62 mm | **`0.436 mm`** (pre-bump `0.485 mm`) | **12×** vs none, **−30%** vs affine |
| **Post-bump recovery (30 seeds, 4 mm / 1.0°):** Elapsed taps to confirm 5-tap `<1 mm` [IQR] | `affine_no_reset`: **31** [29–34] (starts @ 27) · `affine`: **6** [5–9] (starts @ 2) | **`5` elapsed taps** [5–7] (starts @ 1; **100%** rec) | **6.2× faster** elapsed confirmation vs un-reset RLS |
| **Dual-frame 5×8 map proof (single-seed `seed=0`, 6 mm / 1.5° bump after 400 taps):** Map retention | True RMS `0.464 mm` · pre fit RMS `0.353 mm` | **`r = 0.9956`** pre-vs-post correlation (post fit RMS `0.343 mm`) | Preserves arm-frame field intact |
| **600-tap long horizon (30 seeds, 4 mm / 1.0° bump @ tap 300):** Post-bump 50 & Final-100 | Post-bump 50: `map_wiped` `0.816 mm` · Final-100: `affine` `0.611 mm` | Post-bump 50: **`0.615 mm`** · Final-100: **`0.417 mm`** (floor `0.376 mm`) | **−24.6%** post-bump vs wiped; **−31.7%** final-100 vs affine |
| **Bump severity sweep (30 seeds, 2 → 12 mm / 0.5° → 3°):** Elapsed 5-tap recovery | `none`: 0–10% · `offset`: 10–40% | **`100%`** at all 4 levels (`6.5t → 13.5t` elapsed) | Recovers even at 12 mm / 3° |
| **Continuous drift (30 seeds, 8 mm / 2.4° over 200 taps):** Final-20 | `none`: `7.95 mm` · `offset`: `2.79 mm` · `affine`: `0.93 mm` | **`0.823 mm`** (mean `0.774 mm`) | **9.7×** lower drift error vs none |
| **35 mm stray touches (30 seeds, PR #44):** Next-tap error after glitch | Unguarded: **`27.05 mm`** (`3.67 mm` clean mean) | Guarded: **`0.515 mm`** (**6/6 rejected**) | **52.5×** lower post-glitch error |
| **High noise (30 seeds, σ = 0.8 mm):** Paired no-bump false resets & bump trade-off | Fixed `jump_mm=2.0`: **66.3** no-bump resets (`2.07 mm` steady) | Auto `recommend_jump_mm=5.2`: **0.43** no-bump resets (`1.27 mm` steady; 63% det on 4 mm bump, `2.32 mm` post-20) | **154×** fewer no-bump false resets (−38.7% steady err) |
| **`bench_fit.py` real-to-sim recovery (30 seeds):** MAE | — | Offset **`0.053 mm`**, Rot **`0.036°`**, Noise **`0.013 mm`** | **100%** bump detection rate |

---

## 5. Top 10 Tough Judge Questions & Evidence-Backed Answers

Keep every answer **2–3 sentences**, direct, and completely honest.

1. **"Where is the AI here versus classical control?"**
   We deliberately separate *where neural models shine* from *where online adaptive estimators shine*: **Qwen2.5-VL** (hosted on our GCP L4 GPU, PR #42) handles zero-shot semantic perception ("where is the handle/grab point on a novel object?"), while **Dual-Frame RLS + ResidualMap** gives mathematically bounded online adaptation with zero GPU latency (in 30-seed `SimTablet` tests at σ = 0.3 mm after a 4 mm / 1° bump, it enters `<1 mm` on tap 1 and completes a 5-tap `<1 mm` window in 5 elapsed taps; physical-arm recovery timing awaits our first end-to-end hardware run). We also built a meta-learned **In-Context Neural Corrector Transformer** exported to `<1 ms` pure-NumPy CPU inference (PR #52) trained on `SimTablet` trajectories, directly benchmarked against our parametric baseline.

2. **"Why tap an iPad instead of grasping real 3D objects?"**
   Grasp failure in manipulation conflates two problems: *semantic target selection* and *kinematic/calibration drift*. By using the iPad as a 0.096 mm/px self-grading plane, we isolate and solve kinematic self-calibration with thousands of automatic sub-mm ground-truth labels and zero human resets — and our dual C920 stereo system (`camera_scene.py`, PR #47) + VLM service already bridge from the same tablet frame to 3D table coordinates (`screen_mm_to_arm_mm`).

3. **"Does your simulator actually generalize to real Dobot backlash and stylus flex?"**
   Honest answer: **no simulator alone proves immunity to direction-dependent backlash, stylus flex, or capacitive quantization** — we state that explicitly in `docs/REVIEW_OF_APPROACH.md` and on Slide 0. That's why we built `bench_fit.py` (PR #34) to fit the real hardware's empirical pose, noise `σ`, and `recommend_jump_mm(σ)` from `results/trials.csv`, and why we prefer pure `AffineCorrector` over `MapCorrector` during short 30–60 tap demos unless real logs show >1 mm repeatable non-affine residual.

4. **"Why did you switch from the SO-101 to the Dobot Magician?"**
   Our bench tests *sub-millimetre repeatability and self-calibration*; the Dobot Magician gives ~0.2 mm Cartesian repeatability and holds a capacitive stylus cleanly in its rigid pen holder, whereas hobby-servo arms like SO-101 have higher gear backlash that can mask sub-mm learning curves in a 2-minute live demo. Our `bench.py` core is completely arm-agnostic (`Corrector` only needs a `tap(x, y)` callback), so swapping arms requires changing one function.

5. **"What actually broke during the hackathon, and how did you fix it?"**
   Two major real-hardware bugs: first, dual 1080p streams from our Jetson hit **>5,000 ms growing latency** and 233% CPU — we built an iPad ArUco latency clock to measure it, found `ffmpeg`'s 5 MB probe + Windows pipe saturation, and replaced it with an H.264 AUD splitter + PyAV (**246 ms, 72% CPU**). Second, `pydobot`'s default startup order can trigger motion before safety limits load and lacks homing — we bypassed it in `dobot.py`, implemented native `SetHOMECmd` (id 31), and added a 3 mm pre-tap visual gate.

6. **"How do you stop the robot arm from cracking the iPad screen?"**
   Five layers of defense: (1) `tablet_probe.py` (PR #49) finds the exact glass plane in 0.1 mm fine steps using the iPad's own touch event with hard travel limits; (2) `dobot.py` enforces a strict convex workspace box, `z_floor`, and 3 mm approach confirmation (`--tap` asks before first press); (3) 19 mm calibration inset keeps corners inside the 310 mm reach; (4) `MapCorrector` clamps steps to `15 mm` and rejects `>25 mm` stray touches (PR #44); and (5) `try/finally` cleanup + 50 ms Jetson stop-fencing immediately halt motion on fault or Ctrl+C, and then *conditionally* attempt to lift to hover once the arm settles — cleanup skips the lift with a warning if the rest wait, pose read, or lift fails (`DobotError`/`WorkspaceError`), so the operator never treats a stop request alone as confirmation that the stylus has lifted and always visually verifies the arm is halted and clear.

7. **"What if someone bumps the iPad *while* the arm is moving?"**
   **Nobody touches the iPad while the arm can move.** For a physical bump we use **Safe Bump Pause**: the operator clicks **Pause for Bump** on the live chart, `run_tap_bench.py` finishes the current tap, lifts to hover and starts no new tap, then reads the arm's pose (read-only) and only if the stylus is at or above hover height does the chart show the green **"PAUSED AT HOVER — SAFE TO MOVE IPAD"** banner. The judge moves the iPad a few millimetres and steps back, the operator clicks **Resume**, and the same run continues on the same live chart with the same `trials.csv` and corrector state: the next tap spikes red and recovers. If the pose check fails or cannot be done (e.g. the Jetson-hosted arm), the banner stays red ("NOT VERIFIED SAFE — DO NOT TOUCH") and the operator presses Ctrl+C (halt and lift) before anyone touches the tablet. If an unexpected contact glitch (>25 mm from command) still occurs, PR #44's outlier guard ignores that sample rather than poisoning RLS covariance. Judges can also bump the offline figure (`tap-bench-architecture.html`, press `B`).

8. **"Why did you build four modes into one iPad URL instead of four web apps?"**
   Because iPadOS Safari normalizes touch coordinates by the active viewport — showing or hiding the address bar changes the viewport by ~75 CSS px, shifting every camera-to-arm projection by up to **~14 mm in Y**. One fullscreen URL (`screen.py`, PR #50) switched remotely by laptop scripts guarantees the ChArUco camera calibration board, Z-bed probe, latency clock, and tap bench share the *exact same pixel geometry*.

9. **"Could a single outlier or noisy hardware ruin your 7σ bump detector?"**
   Yes — and we explicitly tested both failure modes in 30-seed simulation! On stray touches (35 mm capacitive glitches), PR #44 rejects touches >25 mm from the command *before* bump detection, cutting post-glitch error 52.5× (`27.05 mm → 0.515 mm`). On noisier hardware (σ = 0.8–1.2 mm), fixed `jump_mm=2.0` suffers `66.3–97.1` false resets in paired no-bump episodes; `bench_fit.recommend_jump_mm(σ) = max(2.0, 6.5σ)` cuts paired no-bump false resets to `<0.5` per 160 taps, with an explicit sensitivity trade-off at high σ (a 4 mm bump triggers `63%` at σ=0.8 mm and `10%` at σ=1.2 mm, where `7.8 mm` exceeds the bump so RLS forgetting absorbs it instead of false-resetting).

10. **"How does this scale beyond a hackathon tabletop demo?"**
    Any planar or quasi-planar precision workcell — PCB probing, dispensing, pick-and-place kitting, optical alignment — faces thermal drift and fixture bumps. Replacing a €20,000 external metrology station with a cheap touch/optical self-check pad + our dual-frame online corrector lets a workcell verify and recalibrate itself in seconds between batches without stopping the line or calling an engineer.

---

## 6. 3-Minute Table Choreography

| Time | Who / Screen | What Happens |
|---|---|---|
| **0:00 – 0:20** | Lead · Bench + Live Chart (`:8050`) / Offline Sim | Deliver the **20-second hook** while showing the live chart (or `--tapper sim` backup if physical calibration is not active). Keep all hands outside the physical arm workspace while the runner is active. |
| **0:20 – 1:05** | Judge Interaction · Live Chart Safe Bump Pause + Offline Figure (`tap-bench-architecture.html`) | **Physical bump with Safe Bump Pause** ([DEMO_SCRIPT.md](../DEMO_SCRIPT.md) step 4): operator clicks **Pause for Bump**, waits for the green **"PAUSED AT HOVER — SAFE TO MOVE IPAD"** banner, the judge moves the iPad a few millimetres and steps back, operator clicks **Resume** — then report the actual measured recovery taps on the same live chart (keeping simulated 30-seed recovery separate from live hardware results). Red "NOT VERIFIED SAFE" banner: Ctrl+C before anyone touches the tablet. Without the bench, the judge presses `B` on the offline figure. |
| **1:05 – 1:50** | Co-presenter · `judging-showcase.html` (`[1]`) + `ipad-four-instruments.html` | **Criterion 1 (Creativity):** Show the 4-instruments-in-1-viewport kiosk visual, then hover Fig 1.2's single-seed (`seed=0`, 6 mm / 1.5° bump) 5×8 heatmaps (`r = 0.9956`) and toggle to the separate 30-seed 600-tap run (4 mm / 1° bump, `−24.6%` post-bump error vs wiped). |
| **1:50 – 2:45** | Co-presenter · `judging-showcase.html` (`[2]`) | **Criterion 3 (Technical Execution):** Click `Reset Ablation` on the 30-seed curve (`31` → `5` elapsed taps to confirm 5-tap `<1 mm`, entering at tap 1), flash the PR #48 Jetson bar chart (**>5,000 ms → 246 ms, 233% → 72% CPU**), and click through tabs 1–4 of the 5-Change Stress Matrix (highlighting PR #44's 52.5× glitch protection and the noise/detection trade-off table). Drop today's real `trials.csv` into Fig 3.4 if captured! |
| **2:45 – 3:00** | Lead · Table Wrap-Up | **Closing punchline + Q&A:** *"€200 iPad, zero human grading, 20.3× faster edge vision, 440+ CI tests, and 5-tap simulated 5-window sub-mm recovery — what would you like to inspect or test on the offline bench?"* |

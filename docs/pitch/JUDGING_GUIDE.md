# Friday Judging Pitch & Q&A Playbook — Self-Testing Tap-Bench

Read this in **3 minutes** before judges arrive at the table. Everything below is grounded in real merged code, real hardware measurements, and our reproducible 30-seed benchmark (`results/judging_benchmark.json`).

**Open these 3 offline tabs in your browser before judging starts** (zero Wi-Fi needed):
1. `docs/pitch/judging-showcase.html` — main rubric deck (hotkeys: `[0]` Overview, `[1]` Creativity, `[2]` Technical Execution, `[T]` Dark/Light theme)
2. `docs/pitch/ipad-four-instruments.html` — companion isometric visual for Criterion 1
3. `docs/pitch/tap-bench-architecture.html` — companion interactive bench (`Space` tap, `B` bump, `R` reset)
*(Plus `http://127.0.0.1:8050/` live chart when the real Dobot is running.)*

---

## 1. The 20-Second Elevator Hook

> "Factory and lab robots lose accuracy the moment someone bumps a table or temperature drifts — and recalibrating them takes a specialist and a €20,000 motion-capture rig. **We inverted robot evaluation:** a €200 consumer iPad becomes the target, the 0.096 mm/px ground-truth metrology sensor, the Z-bed probe, the camera calibration board, and the latency clock — all in one locked fullscreen page. Knock the iPad mid-run right now, and watch the robot grade itself and learn back below 1 millimetre in 2–3 taps."

---

## 2. Rubric #1 — Creativity Pitch (45–60 seconds)

*Goal: show why both the **idea** and **how we made it work** are genuinely original.*

**Visual cue:** Press **`1`** in `judging-showcase.html` (Tab `1 · Creativity`), then pop open `ipad-four-instruments.html` for 10 seconds, then scroll to **Fig 1.2 (Dual-Frame 5×8 Heatmaps)**.

> "Three things make this genuinely different from standard robot demos:
>
> **First, one locked iPad viewport acts as four calibrated lab instruments** *(click `ipad-four-instruments.html`)*. We noticed that even Safari's address bar shifting by 75 pixels introduces a 14 mm calibration error. So the iPad opens **one URL once, fullscreen**, and our laptop switches it remotely between four instruments: the rotated object tap target, a 0.1 mm capacitive Z-bed levelling probe (zero force sensor needed!), a pixel-exact ChArUco camera calibration board, and an ArUco latency clock.
>
> **Second, Dual-Frame Memory: separating 'the world moved' from 'my arm is crooked'** *(point at Fig 1.2's three 5×8 heatmaps and hover a cell)*. When a judge bumps the iPad, the tablet moved — the Dobot's own link-length and gear nonlinearity did not. Our `MapCorrector` splits fast tablet-frame RLS (which resets on a 7σ jump) from a slow 5×8 arm-frame `ResidualMap` indexed by arm command. Look at the pre-bump vs post-bump heatmaps: after a 6 mm / 1.5° knock, **spatial correlation stays at r = 0.996** — the arm keeps its hard-earned calibration *(click 'Compare Kept vs Wiped')* and cuts immediate post-bump error by **24.6%** vs wiping the map.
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
> **What we ablated and how it handles change** *(point to Fig 3.1, click 'Reset Ablation', then click through Fig 3.3 tabs)*: Across 30 seeds, mean-offset fails on rotation (`2.14 mm`), and naive affine RLS drags for **27 taps** after a bump. Adding our 7σ covariance reset + dual-frame memory cuts recovery to **1–2 taps** (`100%` recovery) and reaches **`0.417 mm`** over 600 taps — **31.7% better than affine** and nearly on the `0.376 mm` theoretical noise floor.
>
> And we stress-tested **five task-relevant changes** *(click tabs 1–5 in Fig 3.3)*:
> 1. **Physical bumps from 2 mm up to 12 mm / 3°** — 100% recovery across all levels.
> 2. **Continuous thermal/wear drift (8 mm + 2.4° over 200 taps)** — `MapCorrector` holds `0.82 mm` while uncalibrated diverges to `7.95 mm`.
> 3. **Capacitive stray touches (35 mm glitches, PR #44)** — unguarded RLS blows up to **`27.05 mm`** on the next tap; our 25 mm outlier guard + 15 mm clamp rejects **100%** of glitches and holds **`0.515 mm`** (a **52.5× improvement**).
> 4. **Higher hardware noise (σ = 0.3 → 1.2 mm)** — fixed `jump_mm=2.0` collapses with **67 false resets** at σ=0.8 mm; `bench_fit.recommend_jump_mm(σ)` drops false resets to **0.87** and recovers real pose within `0.053 mm` MAE.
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
| Automated test coverage | Ad-hoc scripts | **419+ pytest tests**, ruff lint/format green | 50+ PRs, pure-stdlib core |

### B. 30-Seed Reproducible Benchmark (`[30-Seed Sim]`, `results/judging_benchmark.json`)
*Conditions: `SimTablet` (10.1" sim frame, σ = 0.3 mm/axis → **0.376 mm** Rayleigh noise floor, 0.8 mm smooth arm-error field).*

| Experiment / Metric | Baseline / Ablation | Our Full System (`MapCorrector`) | Headline Gain |
|---|---|---|---|
| **200-tap bump (4 mm / 1.0° @ tap 100):** Final-20 error | `none`: 5.26 mm · `offset`: 2.14 mm · `affine`: 0.62 mm | **`0.436 mm`** (pre-bump `0.485 mm`) | **12×** vs none, **−30%** vs affine |
| **Post-bump recovery (<1 mm):** Median taps [IQR] | `affine_no_reset`: **27** [25–30] · `affine`: **2** [1–5] | **`1` tap** [1–3] (**100%** recovery) | **27× faster** than un-reset RLS |
| **Dual-frame memory (6 mm / 1.5° bump):** Map retention | Wiping map loses learned field (`0.816 mm` post-bump 50) | **`r = 0.9956`** correlation (`0.615 mm` post-bump 50) | **−24.6%** immediate post-bump error |
| **600-tap long horizon:** Final-100 error | `affine`: `0.611 mm` · `map_wiped`: `0.437 mm` | **`0.417 mm`** (noise floor `0.376 mm`) | **−31.7%** vs affine |
| **Bump severity sweep (2 → 12 mm / 0.5° → 3°):** Recovery | `none`: 0–10% · `offset`: 10–40% | **`100%`** at all 4 levels (2.5t → 9.5t) | Recovers even at 12 mm / 3° |
| **Continuous drift (8 mm / 2.4° over 200 taps):** Final-20 | `none`: `7.95 mm` · `offset`: `2.79 mm` · `affine`: `0.93 mm` | **`0.823 mm`** (mean `0.774 mm`) | **9.7×** lower drift error vs none |
| **35 mm stray touches (PR #44):** Next-tap error after glitch | Unguarded: **`27.05 mm`** (`3.67 mm` clean mean) | Guarded: **`0.515 mm`** (**6/6 rejected**) | **52.5×** lower post-glitch error |
| **High noise (σ = 0.8 mm):** False bump resets | Fixed `jump_mm=2.0`: **67.1** resets (`2.07 mm`) | Auto `recommend_jump_mm=5.2`: **0.87** resets (`1.27 mm`) | **77×** fewer false resets (−38.7% err) |
| **`bench_fit.py` real-to-sim recovery (30 seeds):** MAE | — | Offset **`0.053 mm`**, Rot **`0.036°`**, Noise **`0.013 mm`** | **100%** bump detection rate |

---

## 5. Top 10 Tough Judge Questions & Evidence-Backed Answers

Keep every answer **2–3 sentences**, direct, and completely honest.

1. **"Where is the AI here versus classical control?"**
   We deliberately separate *where neural models shine* from *where online adaptive estimators shine*: **Qwen2.5-VL** (hosted on our GCP L4 GPU, PR #42) handles zero-shot semantic perception ("where is the handle/grab point on a novel object?"), while **Dual-Frame RLS + ResidualMap** guarantees mathematically bounded, 1–3 tap physical adaptation with zero GPU latency on the robot. We also prototyped a meta-learned **In-Context Neural Corrector Transformer** exported to `<1 ms` pure-NumPy CPU inference (PR #52) trained on `SimTablet` trajectories, directly benchmarked against our parametric baseline.

2. **"Why tap an iPad instead of grasping real 3D objects?"**
   Grasp failure in manipulation conflates two problems: *semantic target selection* and *kinematic/calibration drift*. By using the iPad as a 0.096 mm/px self-grading plane, we isolate and solve kinematic self-calibration with thousands of automatic sub-mm ground-truth labels and zero human resets — and our dual C920 stereo system (`camera_scene.py`, PR #47) + VLM service already bridge from the same tablet frame to 3D table coordinates (`screen_mm_to_arm_mm`).

3. **"Does your simulator actually generalize to real Dobot backlash and stylus flex?"**
   Honest answer: **no simulator alone proves immunity to direction-dependent backlash, stylus flex, or capacitive quantization** — we state that explicitly in `docs/REVIEW_OF_APPROACH.md` and on Slide 0. That's why we built `bench_fit.py` (PR #34) to fit the real hardware's empirical pose, noise `σ`, and `recommend_jump_mm(σ)` from `results/trials.csv`, and why we prefer pure `AffineCorrector` over `MapCorrector` during short 30–60 tap demos unless real logs show >1 mm repeatable non-affine residual.

4. **"Why did you switch from the SO-101 to the Dobot Magician?"**
   Our bench tests *sub-millimetre repeatability and self-calibration*; the Dobot Magician gives ~0.2 mm Cartesian repeatability and holds a capacitive stylus cleanly in its rigid pen holder, whereas hobby-servo arms like SO-101 have higher gear backlash that can mask sub-mm learning curves in a 2-minute live demo. Our `bench.py` core is completely arm-agnostic (`Corrector` only needs a `tap(x, y)` callback), so swapping arms requires changing one function.

5. **"What actually broke during the hackathon, and how did you fix it?"**
   Two major real-hardware bugs: first, dual 1080p streams from our Jetson hit **>5,000 ms growing latency** and 233% CPU — we built an iPad ArUco latency clock to measure it, found `ffmpeg`'s 5 MB probe + Windows pipe saturation, and replaced it with an H.264 AUD splitter + PyAV (**246 ms, 72% CPU**). Second, `pydobot`'s default startup order can trigger motion before safety limits load and lacks homing — we bypassed it in `dobot.py`, implemented native `SetHOMECmd` (id 31), and added a 3 mm pre-tap visual gate.

6. **"How do you stop the robot arm from cracking the iPad screen?"**
   Five layers of defense: (1) `tablet_probe.py` (PR #49) finds the exact glass plane in 0.1 mm fine steps using the iPad's own touch event with hard travel limits; (2) `dobot.py` enforces a strict convex workspace box, `z_floor`, and 3 mm approach confirmation (`--tap` asks before first press); (3) 19 mm calibration inset keeps corners inside the 310 mm reach; (4) `MapCorrector` clamps steps to `15 mm` and rejects `>25 mm` stray touches (PR #44); and (5) `try/finally` + 50 ms Jetson stop-fencing lift the stylus cleanly on any fault or Ctrl+C.

7. **"What if a judge bumps the iPad *while* the arm is moving down?"**
   We cue judges to bump *between* taps so the descending stylus doesn't scrape glass, and physically tape bumper stops so it can't slide off the table. In software, if a bump during touch registers a wild glitch (>25 mm from command), PR #44's outlier guard ignores that single corrupted sample rather than poisoning the RLS covariance, and the very next tap cleanly triggers the 7σ bump reset.

8. **"Why did you build four modes into one iPad URL instead of four web apps?"**
   Because iPadOS Safari normalizes touch coordinates by the active viewport — showing or hiding the address bar changes the viewport by ~75 CSS px, shifting every camera-to-arm projection by up to **~14 mm in Y**. One fullscreen URL (`screen.py`, PR #50) switched remotely by laptop scripts guarantees the ChArUco camera calibration board, Z-bed probe, latency clock, and tap bench share the *exact same pixel geometry*.

9. **"Could a single outlier or noisy hardware ruin your 7σ bump detector?"**
   Yes — and we explicitly tested both failure modes! On stray touches (35 mm capacitive glitches), PR #44 rejects touches >25 mm from the command *before* bump detection, cutting post-glitch error 52.5× (`27.05 mm → 0.515 mm`). On noisier hardware (σ = 0.8–1.2 mm), fixed `jump_mm=2.0` suffers 67–95 false resets; `bench_fit.recommend_jump_mm(σ) = max(2.0, 6.5σ)` eliminates false resets automatically (`<1` per 160 taps).

10. **"How does this scale beyond a hackathon tabletop demo?"**
    Any planar or quasi-planar precision workcell — PCB probing, dispensing, pick-and-place kitting, optical alignment — faces thermal drift and fixture bumps. Replacing a €20,000 external metrology station with a cheap touch/optical self-check pad + our dual-frame online corrector lets a workcell verify and recalibrate itself in seconds between batches without stopping the line or calling an engineer.

---

## 6. 3-Minute Table Choreography

| Time | Who / Screen | What Happens |
|---|---|---|
| **0:00 – 0:20** | Lead · Physical Dobot + Live Chart (`:8050`) | Deliver the **20-second hook** while the arm is already tapping below 1 mm on rotated objects. Point at the live sub-mm digits. |
| **0:20 – 1:05** | Judge Interaction · Physical Bench + Live Chart | Hand the judge the cue: *"Wait for the stylus to lift, then bump the iPad a few millimetres and twist it slightly!"* Point at the red bump marker on the live chart as the error jumps, then drops back under the green 1.0 mm line in 2–3 taps. |
| **1:05 – 1:50** | Co-presenter · `judging-showcase.html` (`[1]`) + `ipad-four-instruments.html` | **Criterion 1 (Creativity):** Show the 4-instruments-in-1-viewport kiosk visual, then hover Fig 1.2's 5×8 heatmaps (`r = 0.996` post-bump retention) and toggle Kept vs Wiped (`−24.6%`). |
| **1:50 – 2:45** | Co-presenter · `judging-showcase.html` (`[2]`) | **Criterion 3 (Technical Execution):** Click `Reset Ablation` on the 30-seed curve (27 taps → 1–2 taps), flash the PR #48 Jetson bar chart (**>5,000 ms → 246 ms, 233% → 72% CPU**), and click through tabs 1–4 of the 5-Change Stress Matrix (highlighting PR #44's 52.5× glitch protection). Drop today's real `trials.csv` into Fig 3.4 if captured! |
| **2:45 – 3:00** | Lead · Physical Bench | **Closing punchline + Q&A:** *"€200 iPad, zero human grading, 20× faster edge vision, 419+ CI tests, and sub-mm recovery in 2 taps — what would you like to stress-test?"* |

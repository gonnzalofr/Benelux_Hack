# Friday Judging Pitch & Q&A Playbook — Self-Healing Lab-Automation Bench

Read this in **3 minutes** before judges arrive at the table. Everything below is grounded in real merged code, real hardware measurements, our reproducible 30-seed benchmark (`results/judging_benchmark.json`), and our completed overnight L4 GPU benchmark (`results/overnight_report.md`).

**Table screen discipline (keep it crisp):**
- **Primary live view during the 2-minute demo:** Physical Dobot Magician + iPad kiosk + full-screen `http://127.0.0.1:8050/` live accuracy chart.
- **One backup tab for Q&A / Technical Execution deep-dives (100% offline, zero Wi-Fi):**
  1. `docs/pitch/judging-showcase.html` — main rubric deck (hotkeys: `[0]` Overview, `[1]` Creativity, `[2]` Technical Execution, `[T]` Dark/Light theme)
  2. `docs/pitch/ipad-four-instruments.html` — open only if asked how 1 viewport replaces 4 lab instruments
  3. `docs/pitch/tap-bench-architecture.html` — hardware-dead fallback (`Space` tap, `B` bump, `R` reset)

---

## 1. The 20-Second Elevator Hook (Biotech Lab Automation Anchor)

> "A **384-well biotech microplate** has **4.5 mm well pitch** (~3.3 mm well opening). If someone bumps a sample rack by 2 mm or a mount drifts with temperature, a benchtop robot crashes pipette tips or cross-contaminates clinical samples — which is why commercial liquid-handling robots cost **€30,000–€150,000** and require technician recalibration.
>
> **We built a self-healing, self-grading precision reflex for low-cost lab arms.** A **€200 consumer iPad** sits on the deck as a **0.096 mm/px digital well-plate surrogate and 4-in-1 lab instrument** — target, touch metrology pad, **0.1 mm capacitive Z-bed probe** (zero force sensor), ChArUco camera board, and latency clock. After a bump, our online learner detects the shift and heals its aim automatically — and overnight on an L4 GPU we trained a **`<1 ms` CPU In-Context Transformer** that cuts 3-suite validation error by **42.4%** vs `MapCorrector` — and **54%** (`9.6×` faster recovery) under directional gear backlash — in simulation *(with physical-arm numbers loaded live from Friday's `trials.csv`)*."

---

## 2. Rubric #1 — Creativity Pitch (45–60 seconds)

*Goal: show why both the **biotech deck inversion** and **how we made it work** are genuinely original.*

**Visual cue (Q&A / deck):** Press **`1`** in `judging-showcase.html` (Tab `1 · Creativity`), optionally flash `ipad-four-instruments.html` for 10 s, then point to **Fig 1.2 (Dual-Frame 5×8 Heatmaps)**.

> "Three design choices make this different from standard pick-and-place hackathon demos:
>
> **First, one locked €200 iPad viewport replaces four separate lab calibration instruments** *(flash `ipad-four-instruments.html` if asked)*. In biotech automation, deck Z-height calibration alone usually needs a €5,000 capacitive liquid-level or force sensor. We also caught that Safari's address bar shifting by 75 pixels introduces a **14 mm** calibration error. So the iPad opens **one fullscreen URL once**, and our laptop switches it remotely between four instruments: the target/well-plate surrogate (`0.096 mm/px`), a **0.1 mm capacitive Z-bed levelling probe** (zero force sensor!), a pixel-exact ChArUco camera board, and an ArUco optical latency clock.
>
> **Second, Dual-Frame Memory: separating 'the plate rack shifted' from 'my cheap arm is crooked'** *(point at Fig 1.2's 5×8 heatmaps)*. When a lab tech bumps a microplate rack, the deck moved — the benchtop arm's own link-length and gear nonlinearity did not. Our long-horizon `MapCorrector` splits fast deck-frame RLS (resets on a 7σ bump) from a slow 5×8 arm-frame `ResidualMap` indexed by arm command. In simulation: across a **6 mm / 1.5°** knock (`seed=0`), arm-map correlation stays at **`r = 0.9956`**; over 600 taps (30 seeds, **4 mm / 1°** bump), keeping the map cuts immediate post-bump 50-tap error by **24.6%** (`0.615 mm` vs `0.816 mm`) versus wiping it. *(For short 40-tap table runs we run fast `AffineCorrector` or our `NeuralCorrector` and reserve the 40-cell map for long multi-plate runs.)*
>
> **Third, Semantic Brain + Sub-mm Reflex:** a vision-language model (`Qwen2.5-VL-3B` on L4) decides *which* object/sample point to target semantically, while our `<1 ms` online adaptive reflex — either classical RLS or our overnight L4-trained **In-Context Neural Corrector** — executes to sub-millimetre well accuracy without ever retraining the VLM."

---

## 3. Rubric #3 — Technical Execution Pitch (60–75 seconds)

*Goal: prove systematic testing, measurable hardware breakthroughs, overnight AI ablations, and resilience to lab disturbances.*

**Visual cue:** Press **`2`** in `judging-showcase.html` (Tab `3 · Technical Execution`). Keep every badge honest: **Measured Hardware** (green), **Repo Verified** (amber), **Reproducible Sim / Overnight L4 Sim** (blue).

> "We engineered this like real lab-automation infrastructure — **986 automated pytest tests**, strict hardware safety envelopes, and an honest split between **Measured Hardware** and **Reproducible Simulation**.
>
> **1. Real hardware breakthrough we measured and fixed** *(Fig 3.2)*: Streaming dual Logitech C920s from our Jetson Orin Nano initially hit **>5,000 ms growing latency** at **233% laptop CPU** — unusable for closed-loop deck vision. Using our own iPad ArUco latency clock (`camera_latency.py`), we root-caused it to `ffmpeg`'s 5 MB probe buffer and an 8 fps Windows `bgr24` pipe bottleneck. Building an H.264 Access-Unit-Delimiter splitter + in-process PyAV decode cut latency **20.3×** to **246 ms at 1080p** (**207 ms at 720p**, 16–17 fps) and cut CPU **3.2×** to **72%**. We also engineered 4-corner kiosk calibration (PR #59), **Safe Bump Pause** with live hover-pose verification (PR #60), shared innovation + 2-tap debounce `OutlierGate` (PR #64), convex workspace bounds, firmware `SetHOMECmd(31)`, and 50 ms stop-fencing on the Jetson bridge.
>
> **2. Classical vs. Overnight GPU-Trained Neural AI ablations** *(Fig 3.1 + `NeuralCorrector` card)*:
> - Across 30 `SimTablet` seeds (4 mm / 1° bump, σ = 0.3 mm), naive un-reset affine RLS drags for **31 elapsed taps** to confirm a 5-tap `<1 mm` window; our 7σ covariance reset + dual-frame memory cuts elapsed confirmation to **5 taps** (entering `<1 mm` at tap 1, `100%` recovery) and reaches **`0.417 mm`** over 600 taps — **31.7% better than affine** and nearly on the `0.376 mm` noise floor.
> - **Overnight L4 GPU training (`7` completed ablations, `results/overnight_report.md`):** Because cheap benchtop arms suffer **directional gear backlash** that affine RLS cannot model, we meta-trained an **`846k`-param In-Context Transformer** (`d=160, L=4, K=16`, exported to pure-NumPy CPU `best.npz`, **`0.97 ms/tap`** on this laptop). Across 3 validation/selection suites (50 episodes each, seeds `10000..10049` disjoint from training: `standard_sim`, `nonlinear_backlash`, `outlier_stress`), it achieved **`0.7445 mm` composite** — **`-42.4%`** vs `MapCorrector` (`1.2935 mm`) — and on `nonlinear_backlash` cut error **54%** (`0.9648` vs `2.0991 mm`) while recovering in **`1.67` taps vs `16.05` taps (`9.6×` faster)**! *(Strictly labeled as simulation until verified head-to-head on Friday's physical Dobot.)*
>
> **3. Five lab-relevant disturbances stress-tested** *(Fig 3.3 tabs 1–5)*:
> 1. **Bumped plate racks (2 → 12 mm / 3°)** — `100%` 30-seed sim recovery (`6.5 → 13.5` elapsed taps to confirm 5-tap `<1 mm`).
> 2. **Thermal/wear drift (8 mm + 2.4° over 200 taps)** — `MapCorrector` holds `0.823 mm` while uncalibrated drifts to `7.95 mm` (misses every 384-well target!).
> 3. **Capacitive stray touches / liquid-drop glitches (35 mm, PR #44 + PR #64)** — unguarded RLS spikes to **`27.05 mm`**; our 25 mm guard + 15 mm clamp rejects **100%** and holds **`0.515 mm`** (**52.5×** better).
> 4. **Higher hardware noise (σ = 0.3 → 1.2 mm)** — `bench_fit.recommend_jump_mm(σ)` cuts paired no-bump false resets **154×** at σ=0.8 mm (`66.3 → 0.43`) while transparently documenting the sub-threshold bump trade-off.
> 5. **New labware, table height, and moved cameras** — handled by rotated scenes, L4 Qwen2.5-VL, our 5-point 0.1 mm Z-probe, and self-posing dual C920s."

---

## 4. Rubric #4 — Build in Public Beat (15–20 seconds)

*Never skip Criterion 4 — judges score it explicitly, and the submission requires the post URL before `14:00`.*

> "In biotech and lab automation, every calibration check needs an **audit trail**. Any run publishes deliberately with one command (`python scripts/push_results_hf.py --yes`; dry-runs without `--yes`) to our public Hugging Face Dataset & live chart Space (`VitruvianHackathon/tap-bench-results` & `tap-bench-chart`), our **986-test** pure-stdlib codebase is fully open on GitHub, and we shared our real progress and lessons live on X/LinkedIn tagging **northstar**, **imec NL and partners**, and **`#beneluxroboticshackhton`**."

---

## 5. Verified Numbers Cheat Sheet

Keep **Measured Hardware**, **Repo Verified**, and **Simulation** strictly separate so judges trust every word.

### A. Measured on Real Hardware & CI (`[Measured Hardware]` / `[Repo Verified]`)

| Metric | Before | After | Proof / PR |
|---|---|---|---|
| Jetson dual-C920 latency (1080p) | **>5,000 ms** growing backlog (7.7 fps) | **246 ms** median / ~300 ms p90 (10–11 fps) | PR #48 (`camera_latency.py`, iPad clock) |
| Jetson dual-C920 latency (720p live) | >5,000 ms backlog | **207 ms** median (16–17 fps/cam) | PR #48 (`wendy_camera.py`) |
| Laptop CPU (dual 1080p streams) | **233%** | **72%** (**3.2× lower**) | PR #48 (PyAV + AUD splitter) |
| iPad touch metrology pitch | Manual / €20k external rig | **0.096 mm/px** (11" A16, 2360×1640, 264 ppi) | PR #37 (`bench.IPAD_11`) |
| `NeuralCorrector` pure-NumPy CPU speed | PyTorch/GPU needed | **`0.97 ms/tap`** champion (`0.49 ms` speed backup) on demo laptop | PR #52 + `results/overnight_report.md` |
| Viewport chrome drift eliminated | ~75 CSS px (~**14 mm** Y error) | **0 mm** (1 locked fullscreen URL, 4 modes) | PR #50 (`screen.py`, `app/static/screen.js`) |
| Capacitive Z-bed levelling probe | Hand-jog / €5k force sensor | **0.5 mm coarse → 0.1 mm fine** + tilt plane (>1° warn) | PR #49 (`tablet_probe.py`) |
| Dobot safety, 4-corner cal & Safe Bump Pause | Unchecked pydobot / live-hand risk | Convex box, `SetHOMECmd(31)`, 4-corner cal, hover-verified pause, shared `OutlierGate`, **50 ms** stop-fence | PR #21, #30, #36, #46, #59, #60, #64, #67 |
| Automated test coverage | Ad-hoc scripts | **986 pytest tests**, ruff lint/format green | 67 PRs, pure-stdlib core |

### B. Reproducible Simulation & Overnight L4 Benchmarks (`[30-Seed Sim]` & `[Overnight L4 Sim]`)
*Conditions: `SimTablet` (10.1" sim frame, σ = 0.3 mm/axis → **0.376 mm** Rayleigh floor, 0.8 mm arm-error field) and `RandomizedBench` (3 validation/selection suites × 50 episodes, seeds `10000..10049` disjoint from training). End-to-end physical-arm recovery is reported separately from Friday's real `trials.csv`.*

| Experiment / Metric | Baseline / Ablation | Our System | Headline Gain |
|---|---|---|---|
| **200-tap bump (30 seeds, 4 mm / 1.0° @ tap 100):** Final-20 error | `none`: 5.26 mm · `offset`: 2.14 mm · `affine`: 0.62 mm | `MapCorrector`: **`0.436 mm`** (pre-bump `0.485 mm`) | **12×** vs none, **−30%** vs affine |
| **Post-bump recovery (30 seeds, 4 mm / 1.0°):** Elapsed taps to confirm 5-tap `<1 mm` [IQR] | `affine_no_reset`: **31** [29–34] · `affine`: **6** [5–9] | `MapCorrector`: **`5` elapsed taps** [5–7] (starts @ 1; **100%** rec) | **6.2× faster** confirmation vs un-reset RLS |
| **Overnight L4 `NeuralCorrector` (`846k` params, 3 validation suites × 50 eps, `[Overnight L4 Sim]`):** Composite mean | `none`: 5.655 · `affine`: 1.321 · `map`: 1.294 mm | `NeuralCorrector` (`best.npz`): **`0.7445 mm`** | **`−42.4%`** vs `map` (`−43.6%` vs `affine`) |
| **Overnight L4 `NeuralCorrector` on `nonlinear_backlash` (`0.5 mm` directional backlash + 2 bumps):** `<1 mm` recovery | `map`: `2.099 mm` mean, **`16.05` taps** (`78%` rec) | `NeuralCorrector`: **`0.9648 mm`** mean, **`1.67` taps** (`98%` rec) | **`−54%` error · `9.6×` faster** recovery under backlash |
| **Overnight L4 `NeuralCorrector` on `outlier_stress` (3% 50 mm glitches):** Mean / `<1 mm` | `map`: `0.937 mm` / `6.00` taps | `NeuralCorrector`: **`0.6397 mm`** / **`1.34` taps** (`100%` rec) | **4.5× faster** recovery with stray glitches |
| **Dual-frame 5×8 map proof (`seed=0`, 6 mm / 1.5° bump):** Map retention | True RMS `0.464 mm` · pre fit RMS `0.353 mm` | **`r = 0.9956`** pre-vs-post correlation (post fit `0.343 mm`) | Preserves arm-frame field intact |
| **600-tap long horizon (30 seeds, 4 mm / 1.0° @ tap 300):** Post-bump 50 & Final-100 | Post-50 `map_wiped`: `0.816 mm` · Final-100 `affine`: `0.611 mm` | Post-50: **`0.615 mm`** · Final-100: **`0.417 mm`** (floor `0.376 mm`) | **−24.6%** post-bump vs wiped; **−31.7%** vs affine |
| **Bump severity sweep (30 seeds, 2 → 12 mm / 0.5° → 3°):** Elapsed 5-tap recovery | `none`: 0–10% · `offset`: 10–40% | **`100%`** at all 4 levels (`6.5t → 13.5t` elapsed) | Recovers even at 12 mm / 3° |
| **Continuous thermal drift (30 seeds, 8 mm / 2.4° over 200 taps):** Final-20 | `none`: `7.95 mm` · `offset`: `2.79 mm` · `affine`: `0.93 mm` | `MapCorrector`: **`0.823 mm`** (mean `0.774 mm`) | **9.7×** lower drift error (stays inside 384-well radius!) |
| **35 mm stray touches (30 seeds, PR #44):** Next-tap error after glitch | Unguarded: **`27.05 mm`** (`3.67 mm` clean mean) | Guarded: **`0.515 mm`** (**6/6 rejected**) | **52.5×** lower post-glitch error |
| **High noise (30 seeds, σ = 0.8 mm):** Paired no-bump false resets | Fixed `jump_mm=2.0`: **66.3** (`2.07 mm` steady) | Auto `recommend_jump_mm=5.2`: **0.43** (`1.27 mm` steady) | **154×** fewer false resets (`63%` 4 mm bump trigger trade-off) |
| **`bench_fit.py` real-to-sim recovery (30 seeds):** MAE | — | Offset **`0.053 mm`**, Rot **`0.036°`**, Noise **`0.013 mm`** | **100%** bump detection rate |

---

## 6. Top 10 Tough Judge Questions & Evidence-Backed Answers

Keep every answer **2–3 sentences**, direct, and completely honest.

1. **"Where is the AI here versus classical control?"**
   We use a **"Semantic Brain + Self-Calibrating Reflex"** split. **Qwen2.5-VL-3B** (GCP L4, PR #42) handles zero-shot semantic perception (*which object/sample point to target*), while on the control reflex we systematically benchmarked **classical online RLS** against an **overnight L4-trained `846k`-param In-Context Transformer** (`NeuralCorrector`, PR #52) that adapts zero-shot from the last 16 taps in **`<1 ms` pure-NumPy CPU**, cutting 3-suite validation error by **42.4%** vs `MapCorrector` and **54%** (`9.6×` faster recovery) under directional backlash in simulation. On the physical arm today, we run our classical `AffineCorrector` baseline (or `--corrector neural` only if verified in a recorded head-to-head hardware run) and keep simulation metrics strictly labeled as simulation.

2. **"Why tap an iPad instead of pipetting into a real 384-well microplate today?"**
   Pipette crashes in lab automation conflate two problems: *end-effector liquid hardware* and *sub-millimetre deck calibration after bumps/drift*. Using a €200 iPad (`0.096 mm/px`) as a **digital well-plate surrogate and self-grading calibration tile** lets us run hundreds of unattended closed-loop accuracy tests with zero broken tips, zero wasted reagents, and automatic sub-mm ground truth — while our dual C920 stereo pipeline (`camera_scene.py`, PR #47) already bridges that exact frame (`screen_mm_to_arm_mm`) to physical 3D deck objects.

3. **"Does your simulator actually generalize to real Dobot backlash and stylus flex?"**
   Honest answer: **no simulator alone proves real-hardware performance** — we say that openly in `docs/REVIEW_OF_APPROACH.md` and on Slide 0. That's why we trained `NeuralCorrector` across randomized **directional backlash (`0–0.8 mm`)**, nonlinear fields, bumps, and glitches, AND built `bench_fit.py` (PR #34) to fit real hardware noise `σ` and `recommend_jump_mm(σ)` from Friday's `results/trials.csv` (and fine-tune via `--trials-csv --empirical-mix`).

4. **"Why did you switch from the ElRobot / SO-101 to the Dobot Magician?"**
   Our `Corrector` protocol (`bench.py`) is completely arm-agnostic — we also built `arm.py` and `safety.py` for the SO-101. We ran today's live deck on the Dobot Magician because its ~0.2 mm Cartesian repeatability lets judges *see* sub-millimetre well-plate self-calibration cleanly in 2 minutes instead of drowning in hobby-servo gear play; swapping arms is a single `tap(x, y)` callback.

5. **"What actually broke during the hackathon, and how did you fix it?"**
   Two concrete hardware engineering wins: first, dual 1080p C920 streams from our Jetson Orin Nano hit **>5,000 ms growing backlog** at 233% CPU — we built an iPad ArUco optical clock (`camera_latency.py`) to root-cause `ffmpeg`'s 5 MB probe + Windows pipe saturation, replacing it with an H.264 AUD splitter + PyAV (**246 ms, 72% CPU**). Second, `pydobot`'s default startup can move before safety bounds load and lacks homing — we bypassed it in `dobot.py`, added native `SetHOMECmd(31)`, 0.1 mm capacitive Z-probing, and Safe Bump Pause hover verification.

6. **"How do you stop the arm from cracking the iPad — or crashing a pipette rack in a real lab?"**
   Five layers of defense: (1) `tablet_probe.py` (PR #49) maps the glass/deck plane in `0.1 mm` steps with hard travel caps and warns on `>1°` tilt; (2) `dobot.py` enforces a convex workspace box, `DOBOT_Z_MIN` floor, and 3 mm pre-tap visual gate; (3) 19 mm corner inset keeps 4-corner calibration inside the 310 mm reach; (4) `OutlierGate` (PR #64) + 15 mm correction clamp reject `>25 mm` glitches; and (5) `try/finally` + 50 ms Jetson stop-fencing immediately halt motion on fault or Ctrl+C and only lift to hover after verifying the arm settled.

7. **"What if someone bumps the iPad *while* the arm is moving?"**
   **Nobody touches the deck while the arm can move.** We built **Safe Bump Pause** (PR #60) directly into the live chart: clicking **Pause for Bump** finishes the current tap, parks at hover, reads the arm's pose, and only turns green (**"PAUSED AT HOVER — SAFE TO MOVE IPAD"**) once hover height is verified. The judge nudges the iPad 3–5 mm and steps back, we click **Resume**, and the exact same run, CSV, and learner continue live on the chart. If pose verification fails, the banner stays red (**"DO NOT TOUCH"**) and we Ctrl+C halt first.

8. **"Why build four instruments into one iPad URL instead of four web apps?"**
   Because iPadOS Safari normalizes touch coordinates by the active viewport — showing or hiding the address bar shifts the viewport by ~75 CSS px, creating up to **~14 mm of Y calibration error** (more than three 384-well pitches!). One locked fullscreen URL (`screen.py`, PR #50) switched remotely guarantees the ChArUco camera board, Z-bed probe, latency clock, and tap deck share identical pixel geometry.

9. **"Could a single capacitive glitch or noisy robot ruin your 7σ bump detector?"**
   We stress-tested both failure modes across 30 seeds: on 35 mm stray touches, our shared `OutlierGate` (PR #44 + PR #64) rejects single-tap glitches before RLS updates, cutting next-tap error **52.5×** (`27.05 mm → 0.515 mm`), while a 2-tap debounce distinguishes genuine large bumps from single-tap glitches. On noisier arms (`σ = 0.8–1.2 mm`), `bench_fit.recommend_jump_mm(σ) = max(2.0, 6.5σ)` cuts paired no-bump false resets **154×** (`66.3 → 0.43`).

10. **"How does this scale into a real product beyond a hackathon tabletop?"**
    **Beachhead: Biotech & clinical lab automation** — putting a compact capacitive/optical self-check tile beside a 96- or 384-well microplate deck lets €1k–€5k benchtop pipetting and sample-handling arms self-level Z height, recover from bumped racks in seconds, and log a daily mechanical-wear health fingerprint (`ResidualMap` + `σ`) before tips ever crash. The exact same primitive transfers straight to **PCB flying-probe QA / micro-dispensing / photonics alignment** (imec NL) and **automated touchscreen / medical-device HIL testing** (replacing €50k+ OptoFidelity-class test rigs).

---

## 7. 3-Minute Table Choreography (One Primary Screen + Q&A Deck)

| Time | Who / Screen | What Happens |
|---|---|---|
| **0:00 – 0:20** | Lead · Physical Bench + Live Chart (`:8050`) | Deliver the **Biotech 384-well Elevator Hook** while the live Dobot taps the iPad and `:8050` plots real error live. Keep hands outside the workspace while active. |
| **0:20 – 1:05** | Judge Interaction · Safe Bump Pause on `:8050` | Click **Pause for Bump** → wait for green **"PAUSED AT HOVER — SAFE TO MOVE IPAD"** → judge bumps the iPad 3–5 mm ("simulating a bumped microplate rack") and steps back → click **Resume** → watch the red spike and live recovery on the same chart. *(Hardware-down fallback: press `B` on `tap-bench-architecture.html` and state it is sim.)* |
| **1:05 – 1:50** | Co-presenter · `judging-showcase.html` (`[1]`) | **Criterion 1 (Creativity):** Show the €30k–€150k liquid-handler vs €200 4-instrument iPad inversion (flash `ipad-four-instruments.html` only if asked) + Fig 1.2 Dual-Frame Memory ("deck rack shifted" vs "arm nonlinearity", `r = 0.9956`, `−24.6%` post-bump error in 600-tap sim). |
| **1:50 – 2:40** | Co-presenter · `judging-showcase.html` (`[2]`) | **Criterion 3 (Technical Execution):** Show the overnight L4 **`NeuralCorrector` (`0.7445 mm`, `−42.4%` vs `map`, `9.6×` faster backlash recovery, `<1 ms` CPU)** alongside the 30-seed RLS Reset Ablation (`31 → 5` elapsed taps), flash PR #48 Jetson latency (**>5,000 ms → 246 ms, 233% → 72% CPU**), and mention 52.5× glitch rejection + **986 CI tests**. |
| **2:40 – 3:00** | Lead · Build in Public + Close | **Criterion 4 & Punchline:** Show the Hugging Face audit dataset (`VitruvianHackathon/tap-bench-results`) + X/LinkedIn post (`northstar`, `imec NL and partners`, `#beneluxroboticshackhton`). *"€200 self-check deck, 0.1 mm Z-probe, 20.3× faster edge vision, overnight `<1 ms` neural reflex, and 986 CI tests — making sub-mm lab automation accessible to any benchtop arm."* |

# Gemini Reviewer B — Concept, Judging Rubric & Presentation Review

**Scope:** Judge-perspective audit of **Benelux_Hack** (`origin/main` `c5c1167`) ahead of Friday 4 Dec on-site bringup (08:30 arrival; official submission & judging start at **14:00** per organiser kickoff slide).
**Pillars audited:**
1. Overall project concept & competitiveness against all four `docs/BRIEF.md` criteria.
2. Live & offline presentation assets (`chart/index.html`, `scripts/live_chart.py`, `docs/pitch/*.html`, `scripts/build_judging_showcase.py`, `viz/camera_view.html`, `scripts/camera_view.py`, `scripts/push_results_hf.py`, `space/README.md`).

---

## Executive Verdict

- **Concept is genuinely podium-tier — *if* a real Dobot closes the loop tomorrow morning.** Turning a €200 consumer iPad into a self-grading `0.096 mm/px` metrology surface + 4 remotely switched lab instruments (`app/server.py`, `src/benelux_hack/screen.py`, `scripts/tablet_probe.py`) is immediately memorable, physically intuitive, and solves a real robotics problem (recalibration after bumps/drift without a €20k motion-capture rig).
- **Engineering depth is far above typical hackathon level, but right now it has zero end-to-end physical arm-to-iPad taps (`docs/REVIEW_OF_APPROACH.md:28-36`, `docs/DEMO_SCRIPT.md:8-10`).** Everything on the chart and in `docs/pitch/judging-showcase.html` is simulation (`real_csv_summary: null`), except the Jetson dual-C920 latency benchmark (`PR #48`). Showing a 2,800-line interactive simulation deck while the physical Dobot sits idle or crashes at 14:00 will tank both **Live Demo** and **Technical Execution**.
- **The live bump demo has an unresolved P0 safety-vs-code contradiction.** `docs/DEMO_SCRIPT.md:118-128, 189` tells a judge to shove the iPad with a 30 cm ruler *while `run_tap_bench.py` is actively looping* (`--delay 3`), whereas `docs/pitch/JUDGING_GUIDE.md:115, 133` forbids hands near the workspace and instructs the operator to **stop and resume** the runner — which is impossible today because `TrialLog.__init__` (`src/benelux_hack/bench.py:562`) opens `results/trials.csv` with mode `"w"` (wiping the chart) and `scripts/run_tap_bench.py:225` instantiates a fresh corrector with zero memory.
- **Narrative & screen sprawl will dilute your strongest punchline.** Between `AffineCorrector`, `MapCorrector` (5×8 residual grid), overnight L4-trained `NeuralCorrector` (`best.npz`), `Qwen2.5-VL-3B`, and dual Jetson C920 cameras — spread across **5–6 screens** (arm+iPad, `:8050` live chart, 3 offline HTML showcase files, optional `:8080` camera view) — a judge given 2–3 minutes will struggle to tell **what AI is actually controlling the arm in front of them**.
- **Unplanned 90-minute runway + 09:00 GPU cliff:** Both `docs/PROJECT_PLAN.md:102` and `docs/DEMO_SCRIPT.md:3, 27` schedule code freeze at **12:30**, missing that official judging starts at **14:00**; meanwhile `sim-l4` powers off at **09:00** (`docs/DEMO_SCRIPT.md:137`, contradicting `07:00` in `docs/PROJECT_PLAN.md:60`) — only 30 minutes after arrival, putting overnight `best.npz` weights and live VLM hosting at immediate risk unless pulled/managed first thing at 08:30.

---

## Part 1 — Overall Idea & Judging Rubric Audit (`docs/BRIEF.md`)

### Rubric Scorecard (Brutally Honest Judge Assessment as of 00:00 Fri 4 Dec)

| Criterion (`docs/BRIEF.md:23-29`) | Current Score (if judged right now, sim-only) | Potential Score (if real Dobot loop + crisp story land by 14:00) | Core Verdict |
|---|---|---|---|
| **1. Creativity** | **8.0 / 10** | **9.5 / 10** | Strongest pillar. "€200 iPad = 4 lab instruments in 1 locked fullscreen viewport + self-grading closed-loop metrology" is genuinely original. Risk: hyping `MapCorrector` in pitch slides while running plain `AffineCorrector` on hardware. |
| **2. Live Demo** ("explain what the AI does during the demo") | **3.0 / 10** | **9.0 / 10** | Make-or-break. Zero real hardware taps verified yet; live bump procedure is contradictory/unsafe; "what the AI does" is muddled across 3 competing models. |
| **3. Technical Execution** ("what you tested, improved, and how it handles a change") | **7.5 / 10** | **9.5 / 10** | Massive real engineering: Jetson latency `>5,000 ms → 246 ms` (measured hardware), 0.1 mm capacitive Z-probe, 517 pytest tests (`tests/test_*.py`), 30-seed ablations, outlier clamping. Needs real Dobot before/after & real bump CSV to close the sim-to-real credibility gap. |
| **4. Build in Public** (`northstar`, `imec NL and partners`, `#beneluxroboticshackhton`, link in submission) | **5.0 / 10** | **9.0 / 10** | Tooling (`scripts/push_results_hf.py`, `space/README.md`, `docs/DEMO_SCRIPT.md:218-256`) gets the exact organiser spelling `#beneluxroboticshackhton` right! Still unposted (rightly awaiting real numbers), and **completely omitted** from `docs/pitch/judging-showcase.html` and `docs/pitch/JUDGING_GUIDE.md`. |

---

### Deep Critique by Criterion

#### 1. Creativity (`docs/BRIEF.md:23`)
- **What wins judges immediately:** Inverting the problem from "robot grasps object while human eyeballs success" to **"the target itself is a sub-millimetre sensor"** (`0.096 mm/px` on 11" iPad A16, `src/benelux_hack/bench.py:251`) is a genuine "why didn't I think of that?" insight. Extending that single locked Safari viewport (`app/static/index.html`, `app/static/screen.js`, `src/benelux_hack/screen.py`) into **4 instruments** (tap target, 0.1 mm capacitive Z-bed probe, ChArUco board, 100 ms ArUco latency clock) to eliminate ~14 mm Safari chrome drift is cohesive, clever engineering.
- **Track-hardware risk (`docs/BRIEF.md:8-14`):** The official brief explicitly says *"Build a useful behaviour on a real robot with North Star... Each team will have its own ElRobot set: one leader arm and one follower arm."* Your team switched from SO-101/ElRobot to Gonzalo's **Dobot Magician** (`docs/PROJECT_PLAN.md:14-15`). `docs/pitch/JUDGING_GUIDE.md:105-106` has a decent Q&A answer, **but do not wait to be asked**: proactively state in 1 sentence that your `Corrector` interface (`src/benelux_hack/bench.py:278-283`) is arm-agnostic (and you also built `src/benelux_hack/arm.py` + `safety.py` for SO-101), and you chose the Dobot Magician specifically because its ~0.2 mm Cartesian repeatability lets judges *see* sub-millimetre self-calibration cleanly in 2 minutes instead of drowning in hobby-servo gear backlash.
- **Credibility trap inside Creativity:** `docs/pitch/JUDGING_GUIDE.md:29` and `docs/pitch/judging-showcase.html:809-818, 853-859` make **Dual-Frame Memory (`MapCorrector` keeping its 5×8 arm-frame `ResidualMap` at `r = 0.9956` across bumps)** one of your top two creative inventions — yet `docs/REVIEW_OF_APPROACH.md:81-86` and `docs/DEMO_SCRIPT.md:91-92, 113` explicitly tell you to run **`--corrector affine`** (no 5×8 map!) during the live demo because 30–60 taps barely populate 40 cells (and `app/objects.json:1-7` clusters all 5 grab points within `0.03–0.13` of screen center `(0.5, 0.5)`!). If a judge asks *"is that 5×8 residual map active right now on this Dobot?"* and you have to say *"no, that's simulation only, we turned it off"*, it takes the air out of Fig 1.2. Frame Dual-Frame Memory honestly as your **long-horizon scaling architecture** (proven over 600-tap runs), not as something running during a 40-tap table demo.

#### 2. Live Demo (`docs/BRIEF.md:24`)
- **Rubric phrasing matters:** *"Show your prototype performing its task and **explain what the AI does during the demo**."*
- **The "Where is the AI?" vulnerability:** If you run plain `--corrector affine` on the 5 hardcoded SVG grab points in `app/objects.json` with `--vlm` off and `NeuralCorrector` off, a skeptical robotics/AI judge will legitimately ask: *"Isn't 6-parameter recursive least squares classical 1960s system identification? Where is the AI during this demo?"*
- **Live bump safety/continuity trap (P0):**
  - `docs/DEMO_SCRIPT.md:118-128, 189` instructs handing a judge a 30 cm ruler to nudge the iPad during a live `--delay 3` loop while the operator hovers over `Ctrl+C`. A 3-second blind sleep (`scripts/run_tap_bench.py:292-293`) with no arm-parked confirmation is stressful and unsafe if a judge hesitates.
  - `docs/pitch/JUDGING_GUIDE.md:115, 133` correctly refuses live workspace intrusion and instead tells the operator to **"stop the runner first... shift the iPad... before resuming"**. **That does not work in code:** stopping `run_tap_bench.py` exits the process; restarting it opens `results/trials.csv` with `"w"` (`src/benelux_hack/bench.py:562`), wipes all pre-bump points from `chart/index.html`, resets the corrector (`scripts/run_tap_bench.py:225`), and — if `--calibrate` is left on — silently recalibrates away the bump!
  - Fix before 14:00: add an interactive pause/resume hook in `run_tap_bench.py` that halts/parks the arm at hover, requires confirmed workspace clearance, and waits for an explicit operator resume (e.g., pressing `Enter`) before continuing into the *same* `TrialLog` and *same* `Corrector` — do **not** use a fixed-duration delay pause, because the runner sleeps blindly and can move into a ruler if the judge hesitates. Until a confirmed pause/resume exists, use the offline bump demonstration (`docs/pitch/tap-bench-architecture.html`, press `B`) for judge-operated bumps or the stop-and-confirm manual procedure in `docs/pitch/JUDGING_GUIDE.md:115, 133`.
- **Physical pre-warm latency:** Because `chart/index.html:290, 472` enforces `BUMP_GAP = 10` (no bump marker before tap 10), and real Dobot taps with `--delay 3` take ~5–6 s each, you need **75–90 seconds of warm-up tapping before judges arrive** (`docs/DEMO_SCRIPT.md:181-183`). Between back-to-back judging groups, you cannot afford to restart from tap 0.

#### 3. Technical Execution (`docs/BRIEF.md:25-26`)
- **What is genuinely strong:**
  - **Real hardware debugging story (`PR #48`):** Measuring dual-C920 Jetson lag (`>5,000 ms` growing backlog, `233%` laptop CPU) with your own iPad ArUco optical clock (`scripts/camera_latency.py`), root-causing `ffmpeg`'s 5 MB probe + Windows `bgr24` pipe bottleneck, and dropping it **20.3× to 246 ms @ 1080p (207 ms @ 720p) and 72% CPU** is *textbook* Technical Execution evidence.
  - **Defense-in-depth hardware safety:** Bypassing pydobot's unsafe startup, native `SetHOMECmd (31)`, convex workspace box + `DOBOT_Z_MIN` floor, 5-point capacitive Z-bed levelling (`scripts/tablet_probe.py`), 19 mm corner inset preflight (`src/benelux_hack/bench.py:206`), outlier guard (`25 mm`) + step clamp (`15 mm`, `PR #44`), and **517 unit/integration tests** (`def test_` across `tests/test_*.py`).
  - **Systematic disturbance handling:** 30-seed benchmarks covering 2–12 mm bumps, continuous drift, 35 mm stray capacitive touches (`52.5×` post-glitch reduction), and noise-adaptive `recommend_jump_mm(σ)` (`src/benelux_hack/judging_bench.py`).
- **What will cost points if unaddressed:**
  - Until you execute real Dobot taps tomorrow morning, **zero closed-loop accuracy numbers are physical** (`docs/REVIEW_OF_APPROACH.md:28-36`). As `REVIEW_OF_APPROACH.md:75-80` candidly admits, `SimTablet` uses an exact affine + smooth harmonic error model tailored to `MapCorrector` — it proves zero immunity to Dobot backlash, stylus flex, capacitive quantization, or missed touches.
  - Real `bench_fit.py` noise `σ` fitting + real hardware head-to-head (`NoCorrection` vs `Affine` vs overnight `NeuralCorrector` `best.npz`) on Friday morning will convert this criterion from a 7.5 to a 9.5+.

#### 4. Build in Public (`docs/BRIEF.md:27-29`)
- **Compliance check:** `docs/DEMO_SCRIPT.md:218-256`, `scripts/push_results_hf.py:114, 124`, and `space/README.md:12-14, 24-25` all faithfully include **northstar**, **imec NL and partners**, and the exact organiser spelling **#beneluxroboticshackhton** (note the missing `a` in `hackhton`!). `DEMO_SCRIPT.md:220-221` smartly warns to replace `{northstar}` and `{imec NL and partners}` with real `@` platform mentions via the picker rather than guessed handles.
- **Presentation blind spots:**
  - `docs/pitch/judging-showcase.html` has tabs ONLY for `0 · Overview`, `1 · Creativity`, and `3 · Technical Execution` (`scripts/build_judging_showcase.py:2967-2973`) — **zero mention of Criterion 4 (Build in Public)**, no HF Dataset/Space link, no QR code, no X/LinkedIn post link.
  - `docs/pitch/JUDGING_GUIDE.md` (3-minute pitch script) likewise **completely drops Build in Public** (zero mentions of X, LinkedIn, HF, or `#beneluxroboticshackhton`), whereas `docs/DEMO_SCRIPT.md:190` allocates the final 30 seconds to it.
  - **Submission link trap:** `docs/BRIEF.md:29` requires **including the X/LinkedIn post URL inside the official submission** (deadline 14:00). Do not wait until 13:55 — publish by **12:30–13:00** with real Friday numbers and a 20–30 s phone clip of arm + live chart recovering from a bump, then immediately paste the post URL + HF Dataset/Space URLs into the submission form.

---

### Narrative Tension Audit: 3 Competing AIs → ONE Crisp Story

Right now, the repo's pitch docs split the team's AI story across **three separate mechanisms** (plus a 4th edge-vision subsystem):
1. **Classical online RLS (`AffineCorrector` / `MapCorrector`)** — `src/benelux_hack/bench.py:329-555`.
2. **Overnight L4-trained In-Context Transformer (`NeuralCorrector`, `best.npz`, ~411k params, `<1 ms` pure-NumPy CPU)** — `docs/NEURAL_CORRECTOR.md:35-58`, `scripts/run_tap_bench.py:120-167`.
3. **Cloud L4 Vision-Language Model (`Qwen2.5-VL-3B`)** — `docs/GPU_VLM.md:1-12`, `scripts/run_tap_bench.py:381-401, 497-517`.

Look at how messy this sounds in `docs/DEMO_SCRIPT.md:188`:
> *"After every tap, an online adaptive corrector, recursive least squares on an affine model, updates the arm's aim. A vision-language model, Qwen2.5-VL-3B on a cloud L4, can predict where to grab each object. We also trained a neural in-context corrector overnight on the GPU and compared it against the classic one: so far that comparison is in simulation only, so the arm runs the classic corrector."*

To a judge at a noisy table, that reads as **defensive feature-listing**: *"we built three AIs, turned two of them off, and are running linear regression."*

#### How to Tell ONE Crisp, Unstoppable Story

Unify everything under ONE two-layer physical-AI mental model — **"Semantic Brain + Self-Calibrating Reflex"** — and commit to ONE active configuration on the robot based on Friday morning's real hardware test:

> **The One-Sentence Architecture:** *"Our system separates **where to grab** (semantic perception) from **how to hit it to the millimetre** (online physical adaptation)."*

Then branch cleanly on Friday morning's actual real-hardware evidence (decide by **11:30**):

- **Best-Case Story A (if `NeuralCorrector` `best.npz` works cleanly on the real Dobot — *especially* if it matches or beats `Affine` under real backlash!):**
  - **Headline:** *"We trained a 411k-parameter In-Context Transformer overnight on an L4 GPU over domain-randomized bumps and backlash, exported it to `<1 ms` pure-NumPy CPU, and it adapts zero-shot on the real Dobot from just the last 16 taps — head-to-head against classical RLS on the exact same physical bench."*
  - **Why it destroys the rubric:** Answers *"what does the AI do during the demo?"* directly on the live robot (no cloud dependency, zero Wi-Fi/tunnel fragility, genuinely learned physical AI adapting in real time!), AND lets you show an honest real-hardware comparison (`NoCorrection` vs `Affine RLS` vs `NeuralCorrector`).
  - Keep `Qwen2.5-VL-3B` as a **1-sentence optional extension** (or live bonus ONLY if the L4 tunnel is rock-solid and the target-display fix is in place) and keep Jetson C920 latency strictly as your **Technical Execution engineering highlight** (not a 4th demo).
- **Strong Backup Story B (if `Affine` beats `NeuralCorrector` on real Dobot, AND `Qwen2.5-VL-3B` tunnel is live & reliable, AND the target-display fix is applied so the iPad green ring and `:8050` Object Replay card display the exact VLM point the arm targets — see Line 261; otherwise drop live `--vlm` and use Story C):**
  - **Headline:** *"**Qwen2.5-VL-3B** decides semantically where to grab each novel object, while our **online adaptive corrector** learns the physical arm-to-tablet kinematics live and recovers from bumps in seconds. We also benchmarked a meta-learned In-Context Transformer trained overnight against classical RLS — and on real hardware today, [honest number X vs Y], so we deliberately deploy the winner."*
  - **Why judges love this:** Honesty + ablation discipline. Saying *"we trained a Transformer overnight, tested it head-to-head against online RLS on the real arm, and deployed the one with lower measured error"* scores *higher* with robotics judges than hand-waving!
- **Safe Floor Story C (if neither L4 VLM nor `NeuralCorrector` beats `Affine` on real hardware):**
  - **Headline:** *"Physical AI fails when kinematics drift. We built a self-grading physical-AI calibration bench where the robot autonomously labels and corrects its own aim after every tap — and we systematically benchmarked classical online RLS against an overnight meta-learned Transformer (`best.npz`) on the same real bench."*
  - Do **NOT** talk about `Qwen2.5-VL` if `--vlm` is off (`DEMO_SCRIPT.md:188` already gets this right). Drop `MapCorrector` hype if running `Affine`, and keep the focus 100% on real live recovery + real `PR #48` Jetson measurement + real `Affine` vs `Neural` ablation.

---

### Schedule Discrepancy (`14:00` vs `12:30`) & `sim-l4` Power-Off Audit

Two concrete scheduling errors exist across the planning docs:

1. **90-minute judging-start discrepancy:**
   - Organiser kickoff slide: **official submission & judging start at `14:00`**.
   - `docs/PROJECT_PLAN.md:102-109` & `docs/DEMO_SCRIPT.md:3, 27-40, 175`: plan the entire Friday runbook for **`08:30–12:30`** (rehearse & freeze at `11:45`).
   - Also stale branch table: `docs/DEMO_SCRIPT.md:14-22` still lists `demo_preflight.py`, `ipad-centre-dot`, `tablet-probe-anchor-zmin`, and `demo-vlm-resilience` as *"still in open branches on Thursday evening"*, even though PRs `#53`, `#54`, `#56`, and `#58` are already merged in `c5c1167`!
2. **Contradictory & dangerous `sim-l4` shutdown window:**
   - `docs/PROJECT_PLAN.md:60` says the overnight L4 VM *"stops at 07:00 and writes its results to a Cloud Storage bucket"*.
   - `docs/DEMO_SCRIPT.md:137` says *"the overnight `sim-l4` powers off at 09:00"* — just **30 minutes after 08:30 arrival**, BEFORE step 5 (`10:45`) even tries to launch `vlm_server.py`!
   - **Double impact at 09:00:**
     1. If `results/neural_corrector/best.npz`, `best_summary.json`, `eval_log.csv`, and `best_pointer.json` are sitting on `sim-l4` (not yet pulled to the demo laptop or uploaded to GCS/HF), **09:00 auto-shutdown cuts off SSH access right while the team is doing Dobot homing & Z-probing**.
     2. If you want `Qwen2.5-VL-3B` live for judging at 14:00, `sim-l4` must be **explicitly restarted or have its auto-shutdown extended past 16:00** (or explicitly dropped from the live demo plan).

#### Corrected Friday Timeline (`08:30–14:00`, Exploiting the Extra 90 Minutes)

| Window | Action | Deliverable / Gate |
|---|---|---|
| **08:30–08:45** | **IMMEDIATE (before 09:00 `sim-l4` shutdown):** Pull `best.npz`, `best_summary.json`, `eval_log.csv`, `best_pointer.json` from `sim-l4` / GCS to demo laptop; decide whether to extend `sim-l4` past 14:00 for VLM or leave it off. Run `demo_preflight.py` + `dobot_check.py --home --yes`. | Overnight `best.npz` safely on laptop SSD; arm homed. |
| **08:45–09:45** | iPad fullscreen + Guided Access + Auto-Lock Never (phone hotspot ready); centre anchor (`ipad_screen.py centre` + `tablet_probe.py --save-anchor`), switch back to `ipad_screen.py app`, review the dry-run plan and set `--max-travel` from the measured anchor gap checked against the safe probe floor before running 5-point Z-probe (`tablet_probe.py --anchor-file --max-travel <N> --yes`); first real tap check (`dobot_check.py --tap`). | `DOBOT_TABLET_Z`, `DOBOT_PRESS_MM`, `results/tablet_level.json` verified. |
| **09:45–10:45** | First real 40-tap calibration run (`--corrector affine --level-file results/tablet_level.json --tap-retries 1 --out results/real_affine_cal.csv`, with `live_chart.py --csv results/real_affine_cal.csv`); run `bench_fit.py` to measure real `σ` and bump threshold `J`; verify **2 clean real bump recoveries** (`--out results/real_affine_bump.csv` paired with `live_chart.py --csv results/real_affine_bump.csv` so nothing is overwritten!). | Real `σ`, real `J`, backed-up `results/real_affine_bump.csv`. |
| **10:45–11:45** | **Use the bonus 90-min runway for the killer differentiator:** run a real 40–60 tap hardware head-to-head with overnight `NeuralCorrector` (`--corrector neural --weights results/neural_corrector/best.npz --out results/real_neural_bump.csv` paired with `live_chart.py --csv results/real_neural_bump.csv`) + optional 10-tap `--vlm` check if L4 is up. Lock ONE pitch story (A, B if target-display fix is in place, or C). | Real hardware comparison numbers (`Affine` vs `Neural`). |
| **11:45–12:45** | Re-bake `judging-showcase.html` with the selected real Friday CSV (`python scripts/build_judging_showcase.py --csv results/<selected_real_run>.csv`) + fresh `517` test count; publish that exact named run to HF Dataset & Space (`python scripts/push_results_hf.py --csv results/<selected_real_run>.csv --space VitruvianHackathon/tap-bench-chart --yes`, e.g. `results/real_affine_bump.csv` or `results/real_neural_bump.csv`, rather than omitting `--csv` and reading a stale/missing `results/trials.csv`); film 30 s real bump recovery video (arm + chart in one frame). | Live HF Dataset/Space + 30 s backup video. |
| **12:45–13:15** | Publish X & LinkedIn Build-in-Public posts with real numbers, video, `@northstar`, `@imec NL and partners`, `#beneluxroboticshackhton`; **paste post link into official submission**. | Submission form drafted & Build-in-Public criterion locked. |
| **13:15–14:00** | Two timed 2-minute live rehearsals (with real bump procedure tested!), submit before 14:00, start pre-warm taps at 13:55 so ≥15 taps are on `:8050` before the first judge walks up. | Code frozen; table live at 14:00. |

---

## Part 2 — Results & Live Presentation Audit

### 2.1 Live Telemetry Chart (`chart/index.html`, `scripts/live_chart.py`, `docs/LIVE_CHART.md`)

**What works well:**
- Zero internet / zero JS dependencies, pure-stdlib server (`scripts/live_chart.py:41-98`), `500 ms` polling with `no-store` caching and change-detection redraws (`chart/index.html:277, 689, 706-714`).
- Honest same-window improvement calculation (`1 - mean(error_mm) / mean(|touch - command|)` over last 20 taps, `chart/index.html:327, 509-524`) that exactly matches `scripts/push_results_hf.py:69-84`.
- Hero digits `.big` (`clamp(72px, 9.5vw, 168px)`, `chart/index.html:112`) and `.better` / `.count b` (`clamp(34px, 3.8vw, 64px)`, `lines 131, 149`) are genuinely readable across a table.

**Concrete gaps & visual failure modes at a noisy hackathon table:**

1. **2-metre legibility breaks down on canvas text, secondary labels, and the replay card:**
   - Canvas axis ticks (`0 mm`, `2 mm`, tap indices) use `fontPx = Math.max(12, Math.min(16, w / 80))` (`chart/index.html:538`) drawn in `--text-3: #62666d` (`line 13, 548`) over `--surface: #111214` (`line 11`). `#62666d` on `#111214` is ~3.1:1 contrast — barely acceptable on a dimmed monitor up close, and **washed out from 2 metres under bright conference-hall overhead lights**. The same dim `#62666d` is used on `.subtitle` (`line 160`) and `.object-key` (`line 106`).
   - Bump recovery flags (`.flag`, `line 174`) sit at `clamp(12px, 1vw, 15px)` — the single most important live callout (`"✓ back under 1 mm in N taps"`) is only `13–15px` tall on a 14–16" laptop!
   - When the Object Replay card is visible (`.top:has(.object:not([hidden]))`, `line 60-61`), it receives `0.7fr / 3.27fr` (~21% width), making `.screen` small and rendering the target ring at `16px` and red hit dot at `8px` (`lines 98-100`) — too small for a standing judge 2 metres back to read the tap miss on the object.
2. **One outlier or initial miss permanently crushes the Y-axis (`chart/index.html:541`):**
   - `const yMax = Math.max(3, Math.ceil(Math.max(...errors, 0) + 0.5));`
   - If tap 1 (uncalibrated) or a single capacitive stray touch lands `25–35 mm` off, `yMax` jumps to `36 mm` for the rest of the entire demo. That squashes the green `1 mm` target line down to **~2.8% of plot height** (~8–12 pixels above the X-axis!), making the `4 mm → 0.5 mm` bump recovery curve look visually flat and unimpressive! (A capped/clamped display scale like `Math.min(12, ...)` with an off-scale indicator or `?ymax=` override would prevent this.)
3. **Bump detection pitfalls & metric contradiction with `judging-showcase.html`:**
   - **`BUMP_GAP = 10` pre-warm trap (`chart/index.html:288-290, 470-479`):** No bump is marked before index `10` (`for (let i = BUMP_GAP; i < a.length; i++)`) or within 10 taps of a prior bump. If a judge bumps early (tap 8), the chart draws **zero red bump line and zero recovery flag**, and does not restart the rolling mean.
   - **Invisible `?bump=` threshold:** `BUMP_JUMP_MM` defaults to `2.0` (`line 286`), overridable via `?bump=<J>`, **but the UI never displays the active threshold**. If the operator launches `run_tap_bench.py --jump-mm 3.5` and forgets `?bump=3.5` on `:8050`, nobody notices until false red bump flags spam across the screen.
   - **1-tap recovery inflation vs 5-tap sustained window (`chart/index.html:462-468, 481-485`):** Because `rolling(errors, marks)` restarts at `from = bump + 1`, `roll[bump + 1]` is the average of **just 1 tap** (`errors[bump + 1]`). `recovery()` returns `j - i` as soon as `roll[j] < 1.0`, so a single lucky tap `<1 mm` immediately stamps `"✓ back under 1 mm in 1 tap"` even if taps 2–4 bounce back above `1 mm`. Contrast this with `src/benelux_hack/judging_bench.py:285-298`, which requires a **full 5-tap mean `<1.0 mm` (`RECOVERY_WINDOW = 5`)**.
   - **Un-restarted baseline in `bumps()` (`chart/index.html:567`):** `bumps(errors, rolling(errors))` passes the *un-restarted* rolling mean into bump detection (mostly benign at `BUMP_GAP=10`, though if `?gap=3` is used after a bump, the un-restarted mean stays artificially high).
4. **Cannot compare Classical (`Affine`/`Map`) vs. `NeuralCorrector` real runs — and `trials.csv` overwrites previous runs:**
   - `TrialLog.__init__` (`src/benelux_hack/bench.py:562`) opens `results/trials.csv` with mode `"w"`. Every single run of `scripts/run_tap_bench.py` **permanently destroys the prior run** unless `--out results/<name>.csv` is passed manually.
   - `LOG_COLUMNS` (`src/benelux_hack/bench.py:28-38`) stores **no `corrector`, `tapper` (real vs sim), `weights`, or `vlm` metadata**.
   - `chart/index.html` has **no banner/badge** identifying whether the plotted curve is `REAL DOBOT · AFFINE`, `REAL DOBOT · NEURAL (best.npz)`, or `SIM`, and **cannot plot two CSVs side-by-side or overlaid**. Showing a judge `Affine` vs `NeuralCorrector` live requires either launching two `live_chart.py` servers (`:8050` and `:8051`) in split browser windows or verbally reading numbers off a terminal.
5. **Object replay card edge cases & verified `--vlm` target mismatch (`chart/index.html:357, 373-441`, `src/benelux_hack/bench_app.py:454-464`, `app/static/index.html:275-279`):**
   - **Verified visual bug when `--vlm` is enabled:** `run_app_trial()` (`src/benelux_hack/bench_app.py:455-458`) replaces `trial.target` **only locally in Python** and never updates `app/server.py`. As a result, whenever `Qwen2.5-VL` picks a different point than `app/objects.json`, **both the iPad's green target ring (`app/static/index.html:275-279`) and the live chart's Object Replay card (`chart/index.html:357, 436`, reading `target_x, target_y` from `results/taps.csv`) stay on the old hardcoded `objects.json` target**, while the Dobot taps the VLM point! A judge sees the red tap dot land centimetres away from the green ring while the hero readout declares `"0.45 mm · On target"` — instantly making the live chart look rigged.
   - `SAME_TAP_S = 30` (`chart/index.html:373`) matches `trials.csv` to `taps.csv` live, and `ZOOM = 1.6` centered at `(0.5, 0.5)` (`lines 395-396`) clips coordinates outside `[0.1875, 0.8125]` to the thumbnail border (`2%..98%`), pinning edge targets or large misses to the frame edge.

---

### 2.2 Offline Showcase Trio (`judging-showcase.html`, `ipad-four-instruments.html`, `tap-bench-architecture.html`) & `scripts/build_judging_showcase.py`

#### A. Severe Cognitive Overload / Screen-Sprawl Risk
Look at what `docs/pitch/JUDGING_GUIDE.md:5-9, 128-136` asks the team to put in front of a judge in **3 minutes** (actually 2 minutes in `docs/DEMO_SCRIPT.md:179`):
1. Physical Dobot Magician + iPad kiosk on the table
2. Live accuracy chart (`http://127.0.0.1:8050/`)
3. `docs/pitch/judging-showcase.html` (3 top views, 4 KPIs, 5 invention cards, 3 synchronized 5×8 heatmaps + 600-tap toggle, 6-method interactive curve + 3 presets + table, PR #48 bar chart + 6 hardware cards, 5-tab stress matrix, and Fig 3.4 CSV dropzone)
4. `docs/pitch/ipad-four-instruments.html` (4 interactive instrument modes)
5. `docs/pitch/tap-bench-architecture.html` (interactive virtual bump bench)
6. Optional `viz/camera_view.html` (`:8080`)

**Judge reality check:** You have **2–3 minutes** of uninterrupted attention at a crowded table. Switching between 3 dark-mode HTML browser tabs while a real robot sits on the table triggers an instant judge red flag (*"Are they hiding behind slides because the robot is flaky?"*).
- **Prescription:** Keep **ONLY ONE** screen primary during the live pitch: **the physical robot + iPad + full-screen `:8050` live chart**. Keep `judging-showcase.html` (with Friday's real CSV baked in!) in a single second tab **strictly for Q&A / Technical Execution deep-dives** (PR #48 Jetson chart, 30-seed ablation, real CSV summary). Only open `ipad-four-instruments.html` if a judge specifically asks about the 4-mode kiosk, and reserve `tap-bench-architecture.html` strictly as your **hardware-dead fallback** (Rung 4 in `DEMO_SCRIPT.md:209`).

#### B. Sim-vs-Real Honesty & Stale-Build Audit
The honesty framework in `judging-showcase.html` (`Scientific Honesty Protocol` at `line 645`, separate `Measured Hardware` vs `30-Seed Sim` pills) and `tap-bench-architecture.html` (`sim · tap 5 · ...` at `line 153`) is admirable — **but we found 6 concrete credibility leaks in the checked-in HTML files:**

1. **Checked-in `docs/pitch/judging-showcase.html` is stale from Thu 3 Dec 19:52 (`line 1242, 1248`) and contradicts itself on PR/test status:**
   - Embedded `window.__BENCH_DATA__` (`line 1248`, built from `src/benelux_hack/judging_bench.py:158, 167`) still prints **`"PR #52 in review"`** — even though PR #52 (`NeuralCorrector`) was merged into `main` (`1305885`)!
   - Four different pytest counts appear across your pitch assets for the exact same repo:
     - `403+` in `judging-showcase.html:1248` (`judging_bench.py:178`)
     - `419+` in `docs/pitch/JUDGING_GUIDE.md:43` and `scripts/build_judging_showcase.py:692`
     - `435+` in `judging-showcase.html:648, 1242` (`judging_bench.py:1142`)
     - `440+` in `docs/pitch/JUDGING_GUIDE.md:73, 136`
     - Actual `def test_` count in `tests/test_*.py` right now: **`517`**!
2. **Green `pill-hw` ("Measured Hardware") badge bleeds onto unverified/software-only features:**
   - In `scripts/build_judging_showcase.py:2038-2040`, ANY evidence item whose `source` contains `"hardware"`, `"ci"`, or `"verified"` receives the **exact same green `pill-hw` styling** as physical Jetson measurements. Thus in Fig 3.2, `capacitive_z_bed_levelling`, `dobot_safety_and_wendyos`, `ipad_single_url_kiosk`, and `ai_vlm_and_neural_corrector` all light up green alongside `jetson_dual_camera_latency`.
   - Worse, in Fig 1.1 (`judging-showcase.html:837`, `build_judging_showcase.py:3185`), Card `05 / ZERO-SHOT` puts a green `pill-hw` badge reading **`L4 Qwen2.5-VL`**, and Fig 3.3 Tab 5 (`build_judging_showcase.py:3495, 3507, 3519, 3531`) tags `PR #42` (VLM), `PR #49` (Z-probe), and `PR #47/#50` (dual C920s) with green `pill-hw` pills — even though `Q&A #1` and `REVIEW_OF_APPROACH.md` explicitly note the end-to-end hardware loop and cameras are not yet verified on the live bench! Judges who spot green hardware pills on unverified features immediately lose trust in the green badge everywhere else.
3. **`docs/pitch/ipad-four-instruments.html` has ZERO "sim" or "illustrative" disclaimer:**
   - Mode 1 (`app`, `lines 982-986, 1001`) animates hardcoded sub-millimetre errors (`Δ = 0.42 MM`, `0.36 MM`, `0.39 MM`) under a readout claiming `REPLACES €20K MOCAP RIG · 0.096 MM/PX · ZERO HUMAN IN LOOP` (`line 272, 787`), with no "illustrative" or "sim" label anywhere in the corner readout or caption (`line 322`).
   - Mode 2 (`probe`, `line 737`) animates hardcoded `zMm: -54.12 .. -54.21`, whereas `docs/DEMO_SCRIPT.md:66` notes the real iPad actually sat near `z = -100 mm`.
4. **`docs/pitch/tap-bench-architecture.html` has a math/narrative self-contradiction:**
   - At `line 714`, its embedded JS `createCorrector()` executes `if (lastReset) { cov = diag(); residuals = []; }` — **wiping the spatial residual memory on every bump!** Yet the entire Creativity pitch (`JUDGING_GUIDE.md:29`, `judging-showcase.html:813-817`) boasts that your bench *preserves* the residual map across bumps!
   - Its caption (`line 158`) quotes **`"under 0.5 mm and 2–3 taps to recover a 4 mm bump"`**, directly contradicting `docs/DEMO_SCRIPT.md:192` (*"Words to avoid unless the hardware run proved them: 'sub-millimetre', '2–3 taps'"*) and `judging-showcase.html`'s `5 elapsed taps` metric.
5. **`NeuralCorrector` is absent from Fig 3.1 (`judging-showcase.html:1248`, `judging_bench.py:436-443`):**
   - If tonight's L4 training produces strong `best.npz` numbers in `best_summary.json`, there is currently **no curve, no table row, and no slot** in `judging-showcase.html` to compare `NeuralCorrector` against `Affine` and `Map`.
6. **Navigation tab numbering quirk (`build_judging_showcase.py:2967-2973`):**
   - Top bar reads: `All / Overview [0]` | `1 · Creativity [1]` | `3 · Technical Execution [2]`. Pressing `[2]` opens Rubric `3` (because Rubric `2 · Live Demo` and `4 · Build in Public` are skipped). A judge glancing at the header immediately notices the missing `2` and `4`.

#### C. Audit of Fig 3.4 Real-Hardware CSV Drag-and-Drop (`judging-showcase.html:1196-1234, 2436-2776`, `build_judging_showcase.py:2497-2837`)

Does loading Friday's real `results/trials.csv` into Fig 3.4 actually work offline?
- **Basic parsing works cleanly:** `FileReader.readAsText` (`judging-showcase.html:2720-2741`) works offline on `file://` URLs without CORS issues, validates `error_mm`, skips malformed/empty rows, and computes `first_10_mean`, `last_20_mean`, `uncorrected_last_20_mean`, and `improvement_pct` identically to `chart/index.html` and `push_results_hf.py`.
- **However, we verified 6 concrete bugs/flaws that can embarrass you live in front of a judge:**
  1. **Warmup-period false bumps (`judging-showcase.html:1347`, `build_judging_showcase.py:1408`):** `detectErrorJumpBumps` starts flagging bumps at `i - segStart >= 3` (tap index **3**!), NOT `BUMP_GAP = 10` like `chart/index.html:290, 472`. During a real Dobot run's first 5 settling taps, any initial overshoot triggers a **false bump at tap 3–5**!
  2. **Recovery calculation only checks `activeBumps[0]` AND poisons the rolling mean with the bump peak (`judging-showcase.html:2526-2548`, `build_judging_showcase.py:2586-2609`):**
     - If a false bump fires at tap 3, `const b0 = activeBumps[0]` (`line 2535`) reports recovery for the bogus tap-3 jitter (and stops scanning at `activeBumps[1]`), **completely ignoring the real judge bump at tap 40!**
     - `if (bumpSet.has(i)) segStart = i;` (`line 2527`) **includes the bump tap `errs[b0]` itself** inside `rolling[b0+1..b0+4]`, unlike `chart/index.html:465` (`bump + 1`), causing Fig 3.4's recovery tap count and rolling-mean curve to **visibly disagree with the live chart** on the exact same `trials.csv`!
  3. **Threshold slider caps at `6.0 mm` (`judging-showcase.html:1224`):** `min="1.0" max="6.0" step="0.5"`. If real Dobot hardware noise `σ` is `≥ 0.95 mm` (so `recommend_jump_mm = 6.5–7.8 mm`, as shown in your own Fig 3.3 Tab 4!), the slider literally cannot reach the recommended threshold.
  4. **Slider does not update KPI bump count if baked via `benchmark_judging.py --csv` (`judging-showcase.html:2522, 2573-2582`):** Because `summarize_real_csv` sets `bump_detector: "pose_fit"` (`judging_bench.py:1108`), `state.csvPoseBumps` stays non-null and `activeBumps` stays frozen on `poseBumps` when dragging the slider (only adding secondary amber lines). *(Drag-and-dropping a file in the browser clears `state.csvPoseBumps = null` at `line 2731`, so the slider works for dropped files, creating inconsistent behavior between baked vs dropped runs.)*
  5. **Bare-bones SVG & zero provenance (`judging-showcase.html:2556-2631`):** Unlike Fig 3.1, Fig 3.4's chart has **no X-axis tick numbers, no axis labels, no legend, no hover tooltip**, and **never displays the filename** of the dropped CSV — yet hardcodes the KPI label **`"Real Taps Logged"`** (`line 2617`) even if you drop a simulator CSV! Also cannot load 2 CSVs side-by-side (`Affine` vs `Neural`).
  6. **Biased `Est σ` after a late bump (`judging-showcase.html:2483-2486`):** Estimates `sigma = median(last 30 errors) / 1.1774`. If a 40-tap run had a bump at tap 25, those 30 tail taps include the bump + recovery, inflating `Est σ` and `jump_mm`; and `|| 0.35` silently injects `0.35` if `medTail === 0`.

---

### 2.3 Camera Field View (`viz/camera_view.html`, `scripts/camera_view.py`)

- **What works:** Clean dark aesthetic matching `chart/index.html`, zero external deps, live MJPEG + SVG ChArUco corner/reprojection overlays, interactive 3D orbit/frustum view, and a thoughtful `Demo` button (`D` key, `viz/camera_view.html:118-119, 128`) that strips diagnostics (`Events`, `Camera placement`, `error map`, `Lock pose`, `Save as calibration pose`).
- **Why you should keep it CLOSED during the 2-minute live pitch (open only if asked):**
  1. **Default port collision with VLM tunnel (`scripts/camera_view.py:70` vs `scripts/vlm_server.py:33`):** Both default to port **`8090`**. Forgetting `--port 8080` (`docs/DEMO_SCRIPT.md:157-160`) fails immediately if the VLM SSH tunnel is up.
  2. **Stale setup prompt on screen (`viz/camera_view.html:581`):** If cameras lose pose, the 3D canvas prints `"No camera has a pose yet: show the ChArUco board on the iPad (board_server.py)"` — referencing deprecated `board_server.py` instead of `ipad_screen.py board`.
  3. **Confusing `Objects (markers 90–99)` table stays visible in Demo mode (`viz/camera_view.html:150, 355`):** Even after pressing `D` (`Demo`), the lower card remains on screen reading **`"No marker 90–99 in view. Put a marked object on the tablet."`** During a tap-bench demo (which displays rotated SVG pictures, not physical ArUco-tagged blocks), a judge looking at that empty card assumes vision is broken.
  4. **Engineering-tool typography (`11–13px`, `lines 32, 50, 65, 98`):** Unreadable from 2 metres away, plus streaming dual MJPEG cameras + OpenCV ChArUco detection eats CPU (`~72%`) and holds exclusive camera handles on the Jetson (`docs/DEMO_SCRIPT.md:153-154`).

---

### 2.4 Hugging Face Public Artifacts (`scripts/push_results_hf.py`, `space/README.md`)

**What works well:**
- Safe dry-run default (`--yes` required, `scripts/push_results_hf.py:194, 202-204`), atomic single-commit updates (dataset first, then Space, `lines 171-186`), dynamic `for_dataset()` rewriting so custom `--repo` IDs stay wired cleanly (`lines 156-162`), exact metric parity with `chart/index.html`, and correct Build-in-Public tags (`northstar`, `imec-nl-and-partners`, `#beneluxroboticshackhton` at `push_results_hf.py:114, 124` and `space/README.md:12-14, 24-25`).

**What breaks or falls short on HF Space when showcasing Friday's real runs:**

1. **Object Replay card is permanently broken/hidden on HF Space (`chart/index.html:280`, `scripts/push_results_hf.py:148-153`):**
   - `chart/index.html:280`: `const TAPS_URL = params.get("taps") || (CSV_URL === "trials.csv" ? "taps.csv" : null);`
   - On `*.hf.space`, `CSV_URL` switches to `DATASET_CSV` (`line 276`), forcing `TAPS_URL = null`, so `loadPictures()` and `pollTaps()` (`lines 741-744`) never execute. Even with `?taps=`, `push_results_hf.py:144-153` never uploads `results/taps.csv`, `app/objects.json`, or `app/static/images/*.svg` to the Space or dataset!
   - **Impact:** Remote judges or social-media viewers clicking your HF Space see a sparser 3-card chart with zero object visuals, missing the most visual part of the demo.
2. **Hardcoded `BUMP_JUMP_MM = 2.0` on HF Space (`chart/index.html:286`, `scripts/push_results_hf.py:110, 150`):**
   - `push_results_hf.py` uploads `chart/index.html` verbatim (only replacing `DEFAULT_REPO`), with **no `--bump-mm` option**, and links the dataset card to bare `https://huggingface.co/spaces/{space_id}` (`line 110`).
   - **Impact:** If Friday's real Dobot + iPad noise `σ` requires `J = 3.5 mm` (`bench_fit.recommend_jump_mm`), the local chart (`?bump=3.5`) looks clean, **but the public HF Space uses `2.0 mm` and spams false red bump flags across your published hardware run!**
3. **Zero real-vs-sim or corrector provenance, and destructive overwrite of `trials.csv` (`scripts/push_results_hf.py:122-147`):**
   - `dataset_card()` unconditionally writes `"A robot arm taps targets on a tablet..."` (`line 122`) without stating hardware vs sim, corrector (`affine` / `map` / `neural`), `--vlm` status, or bump recovery taps (`run_stats()` only computes `taps`, `corrected`, `uncorrected`, `improvement`, `lines 85-91`).
   - Every push overwrites the single `trials.csv` file (`line 145`). If you run both `Affine` and `NeuralCorrector` (`best.npz`) on the real Dobot on Friday, pushing the second run wipes the first from the dataset and Space!

---

## Prioritized Concrete Gaps & Risks for Tomorrow (`P0` / `P1` / `P2`)

| Severity | Area | Exact File:Line | What Judges Would Notice / What Could Go Wrong | Concrete Fix or Pitch Adjustment |
|---|---|---|---|---|
| **P0 Blocker** | Real Hardware Closed Loop | `docs/REVIEW_OF_APPROACH.md:28-36`<br>`docs/DEMO_SCRIPT.md:8-10`<br>`docs/pitch/judging-showcase.html:1248` (`real_csv_summary: null`) | Zero end-to-end physical Dobot → iPad taps verified yet. Showing a simulation-only deck at 14:00 loses **Live Demo** and undercuts **Technical Execution**. | Priority #1 at 08:30–10:30: home, 5-point Z-probe, 40-tap real calibration run, `bench_fit` noise `σ`, and 2 real bump-recovery runs — backup each CSV (`real_affine_bump.csv`). |
| **P0 Blocker** | Live Physical Bump Procedure & `trials.csv` Overwrite | `docs/DEMO_SCRIPT.md:118-128, 189`<br>`docs/pitch/JUDGING_GUIDE.md:115, 133`<br>`src/benelux_hack/bench.py:562`<br>`scripts/run_tap_bench.py:225, 237, 292-293` | Direct contradiction: `DEMO_SCRIPT` has a judge shove the iPad during a live 3 s sleep (unsafe if judge hesitates), while `JUDGING_GUIDE` says "stop & resume" — which actually **wipes `trials.csv` (`open("w")`) and resets the corrector**, destroying the live bump chart! | Add an operator pause/resume control in `run_tap_bench.py` that parks the arm at hover, requires confirmed workspace clearance, and waits for an explicit operator resume before continuing in the *same* `TrialLog` & `Corrector` (never rely on a fixed-duration `--delay` pause). Until that merges, present the offline bump demonstration (`tap-bench-architecture.html`, press `B`) for judge-operated bumps or use the stop-and-confirm manual procedure in `JUDGING_GUIDE.md:115, 133`. Reconcile both docs to ONE procedure. |
| **P0 Blocker** | `sim-l4` `09:00` Shutdown vs Overnight `best.npz` & VLM | `docs/DEMO_SCRIPT.md:137`<br>`docs/PROJECT_PLAN.md:60` | `sim-l4` powers off at **09:00** (or 07:00 per `PROJECT_PLAN.md`), 30 min after arrival. Risk of losing easy SSH access to overnight `best.npz` / `best_summary.json` / `eval_log.csv` and killing `Qwen2.5-VL-3B` before 14:00 judging. | **At 08:30 sharp** (before homing!), copy `results/neural_corrector/` (`best_pointer.json` target generation) from `sim-l4`/GCS to the demo laptop; decide immediately whether to keep `sim-l4` up past 14:00 for VLM or cut VLM from the live demo. |
| **P1 High Risk** | 3 Competing AIs + `MapCorrector` vs `Affine` Pitch Mismatch | `docs/DEMO_SCRIPT.md:91-92, 188`<br>`docs/pitch/JUDGING_GUIDE.md:29, 97`<br>`docs/pitch/judging-showcase.html:809-846, 1248` | Pitching `Affine`, `MapCorrector` (5×8 grid), `NeuralCorrector` (`best.npz`), AND `Qwen2.5-VL` simultaneously — while running plain `Affine` live — triggers *"where is the AI?"* and *"why isn't the 5×8 map running?"* | Commit to **ONE** crisp story by 11:30: test `NeuralCorrector` (`best.npz`) head-to-head against `Affine` on the real Dobot using the bonus 12:30–14:00 window. Deploy the winner live and state the real hardware comparison honestly; frame `MapCorrector` as long-horizon (600-tap) architecture, not a 40-tap live claim. |
| **P1 High Risk** | Schedule Mismatch (`12:30` vs `14:00`) & Build-in-Public Omission | `docs/PROJECT_PLAN.md:102-109`<br>`docs/DEMO_SCRIPT.md:3, 14-22, 27-40`<br>`docs/BRIEF.md:27-29`<br>`docs/pitch/JUDGING_GUIDE.md:128-136` | Runbook stops at 12:30 (wasting 90 min before 14:00 judging/submission), lists already-merged PRs `#53/#54/#56/#58` as unmerged, and `JUDGING_GUIDE.md` + `judging-showcase.html` completely omit **Build in Public**. | Re-plan Friday to 14:00 (use 10:45–12:30 for real `Affine` vs `Neural` run + showcase rebuild + video); publish X/LinkedIn post (`@northstar`, `@imec NL and partners`, `#beneluxroboticshackhton`) by **13:00** and paste URL into official submission; add a 15-sec Build-in-Public beat + QR/link to the table pitch. |
| **P1 High Risk** | Live Chart Y-Axis Crush, Hidden `?bump=`, & No Run Comparison | `chart/index.html:13, 286, 290, 465, 483, 538, 541, 548`<br>`src/benelux_hack/bench.py:28-38` | One 25–35 mm outlier stretches `yMax` to 36 mm and crushes the `1 mm` target line to the bottom ~3% of the screen; active `?bump=` and corrector/real-vs-sim mode are invisible; dim `#62666d` 14 px axis labels fade at 2 m; 1-tap recovery flag (`bump+1`) contradicts benchmark's 5-tap window. | Cap/clamp plot display Y-scale (or add `?ymax=10`), brighten canvas labels (`#9aa0aa` at ≥16 px) and bump flags (`18–20 px`), show active corrector/threshold in top bar, and always pass `--out results/<run>.csv` to `run_tap_bench.py` paired with `python scripts/live_chart.py --csv results/<run>.csv` so the chart plots the active run and `Affine` and `Neural` real runs don't overwrite each other. |
| **P1 High Risk** | HF Space Missing Replay Card & Wrong Bump Threshold | `chart/index.html:280, 286`<br>`scripts/push_results_hf.py:110, 122-153` | On `*.hf.space`, `TAPS_URL` is hardcoded `null` and object assets aren't pushed (Object Replay card vanishes); hardcoded `BUMP_JUMP_MM = 2.0` spams false bumps if real `J > 2.0`; dataset card omits hardware/sim tag, corrector name, and bump recovery taps, and overwrites `trials.csv`. | Add `--bump-mm` (patching `BUMP_JUMP_MM` or Space link `?bump=J`) + `--note` / corrector provenance to `push_results_hf.py`, or clearly note in the Space/dataset README which corrector and `?bump=J` apply; upload comparison CSVs alongside `trials.csv` (e.g., `real_affine.csv`, `real_neural.csv`) if both run. |
| **P1 High Risk** | Fig 3.4 Real-CSV Dropzone Bugs & Metric Mismatch | `docs/pitch/judging-showcase.html:1224, 1347, 2484, 2522, 2527, 2535, 2617`<br>`scripts/build_judging_showcase.py:1408, 2588-2600` | Warmup of only 3 taps (`i - segStart >= 3`) triggers false bumps during settling, breaking `activeBumps[0]` recovery; `segStart = i` includes the bump spike in rolling-5 (disagreeing with `:8050` live chart); slider max `6.0 mm` cannot reach high-noise `recommend_jump_mm`; no filename, hover, or X-axis ticks; labels any dropped CSV `"Real Taps Logged"`. | Fix `detectErrorJumpBumps` warmup to `10` (matching `chart/index.html`), restart rolling mean at `bump + 1`, raise slider max to `10.0 mm`, display filename, and pre-bake Friday's verified CSV via `build_judging_showcase.py --csv ...` before judging rather than dragging live under pressure. |
| **P1 High Risk** | Screen Sprawl & Honesty Leaks in Offline Showcase Trio | `docs/pitch/JUDGING_GUIDE.md:5-9, 128-136`<br>`docs/pitch/judging-showcase.html:648, 837, 1242, 1248`<br>`docs/pitch/ipad-four-instruments.html:737, 787, 982`<br>`docs/pitch/tap-bench-architecture.html:158, 714` | Juggling 5–6 screens in 2–3 min overwhelms judges; `judging-showcase.html` is stale (`PR #52 in review`, `403+`/`419+`/`435+`/`440+` vs real `517` tests) and puts green `pill-hw` badges on unverified VLM/Z-probe items; `ipad-four-instruments.html` lacks a "sim/illustrative" label on `Δ = 0.42 MM`; `tap-bench-architecture.html:714` wipes `residuals = []` on bump and quotes forbidden `"2–3 taps"`. | Show **ONLY** physical bench + `:8050` live chart during the 2-min demo; keep rebuilt `judging-showcase.html` as the single Q&A deck (update test count to `517`, remove `"PR #52 in review"`, distinguish `Repo Verified` from `Measured Hardware` visually, and add `NeuralCorrector` results if available). Keep `tap-bench-architecture.html` strictly as fallback. |
| **P1 High Risk** | `--vlm` Target Mismatch on iPad & Replay Card | `src/benelux_hack/bench_app.py:454-464`<br>`app/static/index.html:275-279`<br>`chart/index.html:357, 436` | `run_app_trial()` overrides `trial.target` with the VLM prediction **only in local Python** without updating `app/server.py`. Both the iPad screen and `:8050` Object Replay card still draw the green ring at `app/objects.json`'s old grab point — so a dead-on VLM tap visibly misses the green ring while the hero number says `"0.45 mm · On target"`! | Do **not** run `--vlm` during the main live table demo unless `app/server.py` accepts a target override (or `vlm_predict.py` pre-writes a novel judge object into `objects.json` so the iPad ring matches the VLM grab point). |
| **P2 Polish** | Track Hardware Framing (`ElRobot` vs `Dobot Magician`) | `docs/BRIEF.md:8-14`<br>`docs/PROJECT_PLAN.md:14-15`<br>`docs/pitch/JUDGING_GUIDE.md:105-106` | Organiser brief expects North Star + ElRobot (SO-101); judges may wonder why you brought a Dobot Magician. | Add one proactive sentence in the 20-sec hook: *"Our `Corrector` core is arm-agnostic (we also support SO-101 in `arm.py`); we mounted the stylus on a Dobot Magician so you can see sub-mm self-calibration live instead of servo backlash."* |
| **P2 Polish** | `camera_view.html` Clutter, Port Collision & Stale Prompt | `scripts/camera_view.py:70`<br>`viz/camera_view.html:150, 355, 581` | Default port `8090` collides with `vlm_server.py`; empty `"No marker 90–99 in view"` card stays visible even in `Demo` mode; pose prompt cites legacy `board_server.py`; 11–13 px UI is illegible at 2 m. | Keep `camera_view.py` **closed** during the 2-min live pitch (avoiding CPU/USB load and visual clutter). Only launch with `--port 8080` if a judge explicitly asks to inspect the stereo C920 calibration. |

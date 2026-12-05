# Friday demo script (Fri 4 Dec)

Three parts: the Friday bringup runbook (08:30–14:00; internal code & demo freeze at 12:30,
official submission & judging start at 14:00), the 2-minute live demo for the judges, and the
Build-in-Public posts. The setup details behind each step are in
[SETUP_AND_CALIBRATION.md](SETUP_AND_CALIBRATION.md), [DOBOT.md](DOBOT.md) and
[LIVE_CHART.md](LIVE_CHART.md).

**Honesty rule for the whole day:** every number we say or post comes from Friday's hardware run,
or is called a simulation number out loud. Today the only numbers we have are simulation numbers
from an error model we chose ([REVIEW_OF_APPROACH.md](REVIEW_OF_APPROACH.md)).

All code and runbooks below are on `main` (run `git pull` first). The overnight L4 GPU training
completed **7 runs** (`results/overnight_report.md`, champion `results/neural_best.npz`:
`0.7445 mm` 3-suite validation/selection sim composite, `-42.4%` vs `MapCorrector`, `-54%` error /
`9.6×` faster recovery on `nonlinear_backlash`, `<1 ms` pure-NumPy CPU). Because checkpoints are
gitignored (`REVIEW.md` rule 2), fetch `results/neural_best.npz` per
[MORNING_CHECKLIST.md](MORNING_CHECKLIST.md) (or from the team's `work@vitruvian` backup), and
keep its sim metrics strictly labeled as simulation unless verified live on Friday's Dobot with
`--corrector neural --weights results/neural_best.npz`.

## Bringup runbook, 08:30–14:00 (internal freeze 12:30)

PowerShell in the repo folder with the venv active. A hand stays near the **power switch at the
back of the Dobot's base** whenever a command has `--yes`. Ctrl+C halts and lifts the stylus.

| Time | Step | Done when |
|---|---|---|
| 08:30 | 1. Pull `sim-l4` weights (before **09:00** power-off), preflight, homing, app, chart | `best.npz` + `best_summary.json` saved locally (or from `work@vitruvian` backup), preflight passes, iPad in kiosk, chart open |
| 08:45 | 2. Centre anchor and 5-point bed levelling | `DOBOT_TABLET_Z`, `DOBOT_PRESS_MM` and safe full-area `DOBOT_Z_MIN` in `.env`, one good tap |
| 09:30 | 3. 40-tap calibration run and noise fit | Noise σ and the bump threshold `J` written down |
| 10:00 | 4. Live bump test, twice | Rolling mean back under 1 mm after a bump, both times |
| 10:45 | 5. Optional: VLM and Jetson cameras | Only if steps 1–4 are solid |
| 11:15 | 6. Publish, video, draft post | Dataset on the Hub, 30 s video recorded, Build-in-Public draft ready |
| 11:45–12:30 | 7. Rehearse twice & **12:30 internal code & demo freeze** | Two clean rehearsals; no more code merges after 12:30 |
| 12:30–13:45 | 8. **75-minute buffer:** final rehearsal, Build-in-Public post, submission upload | Post live (`northstar`, `imec NL and partners`, `#beneluxroboticshackhton`), submission uploaded with post link |
| **14:00** | **Official hard deadline:** submit project before judging starts (per organisers' kickoff slide) | Submission locked, bench pre-warmed |

### 1. Pull `sim-l4` weights, preflight, homing, app, chart (08:30)

**First action at 08:30 arrival (before `sim-l4` powers off at 09:00):** pull tonight's `best.npz` +
`best_summary.json` from `sim-l4` onto this laptop (`work@vitruvian` has the backup if `sim-l4` is
already down). Then run preflight, home the arm, and start the app and chart:

```powershell
python scripts/demo_preflight.py                 # read-only checks; nothing moves
python scripts/dobot_check.py --home --yes       # iPad out of the way: homing sweeps the arm
python app/server.py                             # terminal 1, leave running
python scripts/live_chart.py --open              # terminal 2, http://127.0.0.1:8050/
```

Place and tape the iPad flat in landscape centred near arm **`(220, 0)`** (within **~15 mm in `y`**)
so `--calibrate` corners stay inside the Dobot's 310 mm reach. On the iPad only, open
`http://LAPTOP-IP:5000/` (or `APP_PORT` from `.env`) and tap once by hand for full screen (that tap
must come before the robot's first one). **Never open the app URL in a laptop browser tab** — a
second tab overwrites the server's global `screen_aspect` and `screen.shown`, warping targets and
breaking preflight; watch the live chart on `:8050` on the laptop instead. Use a phone hotspot if
`WLAN-PUB` drops. `python scripts/ipad_screen.py` prints what the iPad shows.

> **iPad iOS Kiosk Settings (Before First Tap)**
> - **Auto-Lock:** `Never` (Settings → Display & Brightness → Auto-Lock)
> - **Rotation Lock:** `ON` (landscape, screen top away from the arm)
> - **Guided Access:** `ON` (locks out Safari chrome, corner swipes, and accidental `#controls` taps)
> - **Apple Pencil corner swipes:** `OFF` (Settings → Apple Pencil → disable bottom-corner gestures)

### 2. Centre anchor and 5-point bed levelling (08:45)

1. Put the iPad in red-dot centre mode (`python scripts/ipad_screen.py centre`; one red dot at the
   screen centre) and confirm the iPad sits centred near arm `(220, 0)` within ~15 mm in `y` so
   `--calibrate` corners stay inside the 310 mm reach.
2. **Save the anchor (read-only, nothing moves):** hold the Dobot unlock button, place the stylus
   **~0.5–1 mm above the red centre dot** (paper thickness, not touching — `--save-anchor` adds a
   `+5 mm` start gap), **release the unlock button**, then run `--save-anchor`:

   ```powershell
   python scripts/tablet_probe.py --save-anchor
   ```

3. **Switch the iPad back to `app` mode BEFORE probing** (`centre` mode ignores touches and rejects
   `/api/tap` with **HTTP 423**):

   ```powershell
   python scripts/ipad_screen.py app
   ```

4. If `--save-anchor` prints a `DOBOT_Z_MIN` hint because the glass sits below the `-80` mm default
   floor (our iPad sat near `z = -100` mm), set a temporary pre-probe floor via `--floor <Z>` or
   `DOBOT_Z_MIN` in `.env` (allowed `-140` to `-20` mm). Review the dry-run plan and its `floor_z`
   first (nothing moves), then run the first 5-point probe with `--max-travel 6` (matching
   [DOBOT.md](DOBOT.md): with the stylus anchored ~0.5–1 mm above the glass plus the `+5 mm` start
   gap, `6 mm` reaches a 5.5–6.0 mm gap; never skip the touch check on the first probe). Because the
   5-point probe uses one shared `start_z` and one shared `floor_z`, the ~0.5 mm missed-touch cap
   holds at the anchor (for a 0.5 mm gap on a level tablet); on a tilted tablet, a corner sitting
   `delta_z` mm higher than the anchor can overshoot by up to `(~0.5 + delta_z)` mm on a missed
   touch, so lay the iPad flat on the table and check `floor_z` in the dry-run plan before passing
   `--yes`. If the probe stops short in mid-air without registering a touch (for example because the
   anchor gap was >1 mm), check stylus registration and re-measure the anchor closer to the glass
   before increasing `--max-travel`:

   ```powershell
   python scripts/tablet_probe.py --anchor-file --max-travel 6          # plan only; review floor_z (nothing moves)
   python scripts/tablet_probe.py --anchor-file --max-travel 6 --yes    # hand on the power switch
   ```

5. Copy the printed `DOBOT_TABLET_Z` and `DOBOT_PRESS_MM` into `.env`, and set `DOBOT_Z_MIN`
   explicitly:
   - **Safe `DOBOT_Z_MIN` rule:** `DOBOT_Z_MIN` is a workspace floor (**NOT** a contact stop — on a
     missed touch the probe can descend all the way to `floor_z`). Because the 5-point probe spans
     only ±50 mm while 4-corner calibration and tapping reach **~83.5 mm** along the iPad's long
     axis, evaluate the fitted plane over the full intended calibration/tap area and set
     `DOBOT_Z_MIN` to `floor(min_tap_area_z - DOBOT_PRESS_MM)` (within `-140` to `-20` mm — down to
     `-140` mm as needed, never arbitrarily 5–10 mm below the glass, and do not assume the probe's
     output tightens an already-lowered pre-probe floor).
6. Check one tap at the probed centre (iPad is already in `app` mode from substep 3):

   ```powershell
   python scripts/dobot_check.py --tap <cx> <cy>          # plan only; nothing moves
   python scripts/dobot_check.py --tap <cx> <cy> --yes    # stops 3 mm above the glass, asks first
   ```

### 3. 40-tap calibration run and noise fit (09:30)

```powershell
python scripts/run_tap_bench.py --tapper dobot --trials 40 --calibrate --corrector affine --yes
```

Add `--level-file results/tablet_level.json` if step 2 saved one (tilted glass plane) and
`--tap-retries 1` for one retry on a missed touch. Use `affine`, not the CLI's default `map`: 40
taps barely fill the residual map.

Fit the real touch noise and the bump threshold from that run:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -c "from benelux_hack.bench_fit import fit_sim_config, load_trial_pairs; print(fit_sim_config(load_trial_pairs('results/trials.csv')).to_dict())"
```

Write down `noise_mm` (σ) and `recommended_jump_mm` (call it `J`: `max(2.0, 6.5 σ)`), plus the
chart's **Uncorrected** and **Corrected** numbers (last 20 taps). Those two are
`[REAL_BEFORE_MM]` and `[REAL_AFTER_MM]` for the posts.

### 4. Live bump test, twice (10:00)

Put the fitted threshold in a variable (the number is step 3's `recommended_jump_mm`; `3.0` is
only an example), reload the chart with the same number (and optional `?ymax=10` outlier cap so a
stray spike cannot squash the curve), e.g. `http://127.0.0.1:8050/?bump=3.0&ymax=10` (verify the
legend shows `Bump ≥ 3.0 mm`), then run:

```powershell
$J = 3.0   # replace with recommended_jump_mm from step 3
python scripts/run_tap_bench.py --tapper dobot --trials 200 --calibrate --corrector affine --jump-mm $J --delay 3 --yes
```

- Wait for **at least 15 taps** before bumping: the chart marks no bump before tap 10 or within
  10 taps of the last one (`BUMP_GAP = 10`), and the rolling mean needs 5 taps.
- **Safe Bump Pause.** While the bench runs, the chart on this laptop shows a **Pause for Bump**
  button in its top bar. The run, its `trials.csv` and the corrector's state carry on across the
  pause: nothing restarts.
  1. The operator clicks **Pause for Bump**. It turns yellow, "Pausing after current tap…": the
     tap in progress finishes and lifts to hover, and no new tap starts.
  2. Hands stay off until the button turns into the green banner **PAUSED AT HOVER — SAFE TO
     MOVE IPAD — Click to Resume**. It only turns green after the bench has read the arm's pose
     (read-only) and found the stylus at or above hover height; the bench terminal prints the
     same. While paused the bench sends no motion at all.
  3. The judge pushes the iPad's edge **farthest from the arm** 3–5 mm, by hand or with the
     ruler, and steps back. Keep the bump under 10 mm: the corrector clamps corrections at 15 mm
     and ignores touches more than 25 mm off.
  4. The operator checks that no hand is near the arm, then clicks the banner to resume. The next
     tap lands off target: a red bump line, then the recovery, on the same live chart.
  - A red **PAUSED — NOT VERIFIED SAFE — DO NOT TOUCH** banner means the bench could not confirm
    that the stylus is up (the pose read failed, the stylus sits low, or the arm runs through the
    Jetson service, which does not report hover height). Do not touch the iPad: press Ctrl+C in
    the bench terminal (it halts and lifts), check the arm by eye, then move the iPad.
  - Only the laptop's own browser can pause or resume (`localhost`). A projector or phone that
    opens the chart over `--host 0.0.0.0` shows the state, with the button greyed out.
  - Ctrl+C in the bench terminal stops the run at any time, paused or not.
- **Backup without the button** (`--no-pause-control`, or no chart on this laptop): the bench does
  not pause, so it starts the next tap `--delay` seconds after the last touch, whether or not a
  hand is near the iPad. The operator keeps a hand on Ctrl+C and calls "now" just after the stylus
  lifts; the judge pushes the far edge with a 30 cm ruler and pulls it back before the 3 s
  `--delay` ends. If anything is still near the iPad when the arm starts to move, press Ctrl+C
  and run the command again once the area is clear.
- Pass: red bump line, then the rolling mean back under the green 1 mm line. The flag says after
  how many taps: that is `[REAL_RECOVERY_TAPS]`.
- If the chart marks bumps nobody made, raise `$J` and the chart's `?bump=` to the same number.

### 5. Optional: VLM and Jetson cameras (10:45)

Only once steps 1–4 pass. Neither is needed for the demo.

- **VLM grab points (Qwen2.5-VL-3B).** Needs an L4 VM that is up (the overnight `sim-l4` powers
  off at 09:00). On the VM, then on the laptop ([GPU_VLM.md](GPU_VLM.md)):

  ```bash
  python scripts/vlm_server.py --backend qwen2_vl --model Qwen/Qwen2.5-VL-3B-Instruct
  ```

  ```powershell
  gcloud compute ssh <VM> --zone <ZONE> --project <PROJECT_ID> -- -N -L 8090:127.0.0.1:8090
  curl.exe http://127.0.0.1:8090/health
  $J = 3.0   # same value as step 4; set it again in a new terminal
  python scripts/run_tap_bench.py --tapper dobot --trials 40 --calibrate --corrector affine --jump-mm $J --vlm --yes
  ```

  With `--vlm` the bench asks the model for each object's grab point and falls back to the app's
  target on any error. `--backend mock` is plumbing only: never call its output AI.
- **Jetson cameras.** The C920s run on the Jetson (WendyOS). Only one program streams them at a
  time, so stop the viewer before `camera_calibrate.py` or `camera_latency.py`:

  ```powershell
  python scripts/camera_view.py --cams wendy:0,wendy:2 --device wendyos-hackathon-device-5.local --size 1280x720 --port 8080 --open
  ```

  Use `--port 8080` so the camera viewer does not collide with the VLM tunnel's default port `8090`.

- **Dobot through the Jetson** ([DOBOT_ON_JETSON.md](DOBOT_ON_JETSON.md)) stays off for the demo
  unless a full tap run through it passed this morning. The laptop-connected arm is the default.

### 6. Publish, video, post (11:15)

```powershell
python scripts/push_results_hf.py                                                  # dry run
python scripts/push_results_hf.py --space VitruvianHackathon/tap-bench-chart --yes # public
```

Record 30 s of a real bump and recovery (arm and chart in one shot). Fill the placeholders in the
posts below from step 3 and step 4, post, and put the post link in the submission.

### 7. Rehearse and internal freeze (11:45–12:30)

Run the 2-minute script below twice with the real arm, timing each beat. **12:30 is the internal
code & demo freeze:** no more merges after 12:30.

### 8. Final buffer and 14:00 official deadline (12:30–14:00)

- **12:30–13:45 (75-minute buffer):** final rehearsal on the frozen build, publish the
  Build-in-Public post (`northstar`, `imec NL and partners`, `#beneluxroboticshackhton`) with the
  real Friday numbers and 30 s video, and upload the official submission (including the post link).
- **14:00 (official hard deadline):** submit project before judging starts (per organisers' kickoff
  slide). Start pre-warm taps a few minutes before 14:00 so ≥15 taps are already on the chart.

## The 2-minute live demo

**Before the judges arrive:** start the step 4 command (`--trials 200`) about two minutes early
(each tap plus the 3 s pause takes several seconds) so at least 15 taps are on the chart, the error has already dropped and bump marking is armed. Chart
full screen (F11) on the big screen, iPad and arm in view.

| Time | Say | Do / show |
|---|---|---|
| 0:00–0:25 **Hook (Biotech Lab Wedge)** | "A 384-well biotech microplate has 4.5 mm well pitch — bump a rack by 2 mm and a benchtop arm crashes tips or cross-contaminates samples, which is why lab liquid handlers cost €30k–€150k. We turned a €200 iPad into a 0.096 mm/px digital well-plate surrogate and self-check deck so a low-cost arm grades and heals its own aim automatically, live." | Point at the arm tapping, then the iPad showing the target and landing mark. |
| 0:25–0:55 **What the AI does** | "The touchscreen measures every landing error in millimetres with zero human labelling. Our 'Semantic Brain + Self-Calibrating Reflex' pairs optional VLM target selection (`Qwen2.5-VL-3B`) with an online adaptive learner that re-aims after every tap. Overnight on an L4 GPU we trained an 846k-param In-Context Transformer (`<1 ms` CPU) that cuts 3-suite sim error 42.4% vs `MapCorrector` — and 54% (9.6× faster recovery) under gear backlash in simulation — and right now the physical arm is running [Affine RLS / our Neural Corrector] live." | Chart: the error dropping under the green 1 mm line. State honestly which corrector (`affine` or `neural`) is driving the real arm right now, and label the overnight L4 benchmark as simulation unless verified on today's hardware CSV. |
| 0:55–1:30 **Live bump ("Bumped Sample Rack")** | "Let's simulate someone bumping a microplate rack in a lab. I'll pause the arm between taps... It's parked at hover and verified safe: push the far edge of the tablet 3–5 mm. ... Now it resumes the exact same run. Error spikes, the learner detects the shift, resets, and heals back under 1 mm in N taps." | Click **Pause for Bump**; wait for the green **PAUSED AT HOVER — SAFE TO MOVE IPAD** banner before the judge touches the iPad (step 4). Judge steps back, then click the banner to resume. Point at the red line, then at the recovery flag. Read N off the flag; don't promise a number. Red banner or no button: step 4's backup. |
| 1:30–2:00 **Safety, engineering, build in public** | "Just like a clinical deck, safety is layered: the arm probes glass height itself to 0.1 mm with zero force sensor, stays inside a convex box and Z-floor, rejects stray glitches, and we cut dual-C920 Jetson vision lag 20× to 246 ms across 986 CI tests. Every run publishes to our public Hugging Face audit dataset with one explicit command (`python scripts/push_results_hf.py --yes`), and we posted our real numbers." | Show the HF dataset page or Build-in-Public post on a phone. |

Words to avoid unless the hardware run proved them: "sub-millimetre", "2–3 taps",
"production-ready". The animated figure in [pitch/](pitch/README.md) is a simulation and is
labelled "sim".

### Fallback ladder (go down one rung, keep talking)

1. **One missed touch or arm timeout.** A new run overwrites `results/trials.csv`, so copy the
   interrupted run first, then rerun the step 4 command with `--tap-retries 1`:
   `Copy-Item results\trials.csv results\interrupted_run.csv`. The open chart follows the new run;
   to show the interrupted one, use rung 2's command with `results/interrupted_run.csv`.
2. **Arm fault or unsafe motion.** Power switch off. Show the morning's real run on a second port
   (the step 1 chart still holds 8050):
   `python scripts/live_chart.py --csv results/<morning_run>.csv --port 8051 --open` (copy
   `trials.csv` after step 4, because each new run overwrites it).
3. **iPad or Wi-Fi gone.** Phone hotspot. If it stays down, run the simulator and **say it is the
   simulator**: `python scripts/sim_tap_bench.py --delay 0.3 --trials 200 --bump-at 100` with the
   chart open.
4. **Laptop gone.** The 30 s video from step 6, then `docs/pitch/tap-bench-architecture.html`
   offline on any laptop (B bumps, Space taps).

## Build in public: ready-to-post drafts

**Don't post a draft until every `[REAL_…]` placeholder holds a number from Friday's hardware
run** (step 3 and step 4, or the HF dataset card, which uses the same last-20-tap numbers as the
chart). If no hardware run worked, post the simulation variant at the end instead.

Mandatory tags, exactly: **northstar**, **imec NL and partners**, and the hashtag
**#beneluxroboticshackhton** (that spelling, "hackhton", is the organisers' official tag). Replace
`{northstar}` and `{imec NL and partners}` with real mentions through the platform's @ picker;
don't paste a guessed handle.

### X (fits in 280 characters with the numbers filled in)

```text
A 384-well biotech plate has 4.5 mm pitch — a 2 mm rack bump ruins assays. We turned a €200 iPad into a self-grading calibration deck so a Dobot heals its aim live: [REAL_BEFORE_MM]→[REAL_AFTER_MM] mm, bump recovery in [REAL_RECOVERY_TAPS] taps. {northstar} {imec NL and partners} #beneluxroboticshackhton
```

### LinkedIn

```text
A 384-well biotech microplate has 4.5 mm well pitch. Bump a sample rack by 2 mm and a benchtop robot crashes pipette tips or ruins an assay — which is why commercial liquid-handling robots cost €30k–€150k and need specialist recalibration.

At the Benelux Robotics Hackathon we built a self-healing, self-grading precision reflex for low-cost lab arms. A Dobot Magician taps targets on a €200 11" iPad acting as a 0.096 mm/px digital well-plate surrogate and 4-in-1 lab instrument (metrology deck, 0.1 mm capacitive Z-bed probe with zero force sensor, ChArUco camera board, and latency clock). After every tap, the touchscreen grades its own landing error in millimetres and an online learner re-aims automatically.

Today on the real hardware:
• Uncorrected error: [REAL_BEFORE_MM] mm (mean of the last 20 taps)
• With online self-correction: [REAL_AFTER_MM] mm
• After a judge bumped the deck: back under 1 mm in [REAL_RECOVERY_TAPS] taps

What else we built and tested:
• Overnight on a cloud L4 GPU (7 runs), we trained an 846k-param In-Context Neural Corrector Transformer (<1 ms pure-NumPy CPU) that cut error -42.4% vs classical MapCorrector and recovered 9.6x faster under directional gear backlash in simulation.
• Measured on real Jetson Orin Nano + dual C920 cameras: cut streaming latency 20.3x (>5,000 ms backlog -> 246 ms @ 1080p) and CPU 3.2x (233% -> 72%).
• Open audit trail: every run publishes to Hugging Face with one explicit command (`python scripts/push_results_hf.py --yes`, [HF_DATASET_URL]), backed by 986 automated CI tests.

Next: putting a compact self-check tile beside real 96/384-well lab decks (and PCB / micro-dispensing workcells) so low-cost arms stay sub-millimetre without downtime.

Thanks to {northstar} and {imec NL and partners} for the hackathon.
#beneluxroboticshackhton #robotics #physicalAI #labautomation
```

### Simulation variant (only if no hardware run worked)

```text
A 384-well biotech plate has 4.5 mm pitch — bump a rack and benchtop arms crash tips. We turned a €200 iPad into a 4-in-1 self-grading deck + trained a <1 ms neural reflex overnight (-42% error in sim; real Dobot run next). {northstar} {imec NL and partners} #beneluxroboticshackhton
```

## One-command demo: with or without the cameras

```
.venv\Scripts\python.exe scripts\demo.py            # safe: the app's targets, 3 +- 0.5 s "detect" wait
.venv\Scripts\python.exe scripts\demo.py --camera   # the cameras find each target (app target on a miss)
```

Both use the same arm settings. If the camera run looks bad, run it again without `--camera`:
nothing else changes. Each run writes `results/demo_live.csv`, which the live chart
(`scripts/live_chart.py --csv results/demo_live.csv`, port 8050) reads; the previous run is moved
to `results/demo_runs/` first. Extra flags go straight to `run_tap_bench.py` (e.g. `--trials 20`).

No `--calibrate` here, on purpose: the launcher takes the tablet frame from the height probe's
level file (`results/tablet_level.json`: the nominal frame centred on the probed centre) and the
affine corrector learns the rest from the first taps, so no four corner taps before the show.
Without that calibration the bench knows no viewport size, so it does not check one: keep the
page full screen (no address bar) for the whole run. After the stylus or the tablet moved,
re-run the height probe first (it writes the level file: height and centre). `--calibrate`
(passed through) is a separate step on top: a fresh four-corner XY fit with the viewport check.
It does not re-measure the height.

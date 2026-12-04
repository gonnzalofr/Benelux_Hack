# Pitch Resources — Self-Healing Lab-Automation Bench

Offline, zero-dependency interactive figures and judging materials for the Friday Embodied AI demo and rubric pitch — anchored on **Biotech / Clinical Lab Automation** (384-well 4.5 mm pitch precision decks, self-healing bump recovery, and autonomous policy evaluation).
For the full run of show (morning bringup, the 2-minute judge demo, fallbacks, and Build-in-Public posts), see [DEMO_SCRIPT.md](../DEMO_SCRIPT.md).

## Open Offline Before Judging (zero internet required)

1. **`judging-showcase.html`** — Interactive Judging Evidence Deck aligned to all four rubric criteria (**1. Creativity**, **2. Live Demo**, **3. Technical Execution**, **4. Build in Public**; hotkeys: `0` Overview, `1` Creativity, `2` Technical Execution, `T` Dark/Light theme). Includes the biotech 384-well lab-automation framing, 30-seed interactive learning/recovery curves, overnight L4 `NeuralCorrector` results (`0.7445 mm` composite, `-42.4%` vs `MapCorrector`, `9.6×` faster backlash recovery in sim), PR #48 Jetson latency bars, the 5-Change Stress-Test Matrix, 5×8 dual-frame `ResidualMap` heatmaps (`seed=0`), and a client-side drag-and-drop analyzer for Friday's real `results/trials.csv`.
2. **`ipad-four-instruments.html`** — Interactive Anatomy isometric figure (`FIG. 02 — CREATIVITY`) showing how one locked €200 iPad viewport replaces 4 separate lab instruments: Touch Metrology (`app`), Capacitive 0.1 mm Z-Bed Probe (`probe`), ChArUco Calibration Board (`board`), and Optical Latency Clock (`latency`). Controls (when focused inside the figure, or via the toolbar buttons): keys `1`–`4`, `Space` next, `P` pause/resume animation & auto-tour, `T` Dark/Light theme.
3. **`tap-bench-architecture.html`** — Interactive Anatomy isometric architecture figure showing the Dobot Magician tapping an 11" iPad kiosk, twin C920s cabled into a Jetson Orin Nano (WendyOS, which can also host the Dobot service), and the laptop running the online adaptive corrector and offline live chart (the optional Qwen2.5-VL-3B grab-point model on an L4 GPU is off-bench and appears in the legend only).
   - **It is a simulation.** The animation runs our `AffineCorrector` + `SimTablet` math, so its readout says "sim". Simulation baselines are measured on an error model we chose ([REVIEW_OF_APPROACH.md](../REVIEW_OF_APPROACH.md)); quote the Friday hardware numbers instead once they exist.
   - **Live pitch controls (judge-operated virtual bump):** click the bench (or press `Space`) to step taps, press `B` (or click **Bump 4 mm**) to jolt the virtual iPad and show the red error spike and simulated recovery on the laptop chart, press `P` (or click **Pause**) to hold/resume the automatic tour, and press `R` to reset. Left untouched, the figure runs a calm automatic demo tour.
4. **`JUDGING_GUIDE.md`** — 3-minute Friday spoken pitch playbook: 20-second hook, timed Creativity & Technical Execution scripts with visual cues, split Measured-Hardware vs Reproducible-Sim cheat sheets, Top 10 tough judge Q&As, and 3-minute table choreography.

## Rebuild & Audit

- **Re-run 30-seed Technical Execution benchmark & regenerate showcase** (pure Python stdlib, ~8 s):
  ```bash
  python scripts/benchmark_judging.py --seeds 30 --out results/judging_benchmark.json
  python scripts/build_judging_showcase.py --in results/judging_benchmark.json --out docs/pitch/judging-showcase.html
  # Optional: bake Friday's real hardware run directly into the HTML:
  python scripts/build_judging_showcase.py --in results/judging_benchmark.json --csv results/trials.csv --out docs/pitch/judging-showcase.html
  ```
- **Rebuild & audit isometric figures** (requires Node.js 20.10+ and the [Anatomy skill kit](https://github.com/wheresryan22/anatomy) installed at `~/.agents/skills/anatomy` — install via `npx skills add wheresryan22/anatomy -g -a claude-code` or clone `https://github.com/wheresryan22/anatomy` and set `ANATOMY_SKILL_DIR` to the checkout path; viewing the checked-in HTML files requires neither):
  ```bash
  node docs/pitch/build_architecture.mjs --audit
  node docs/pitch/build_four_instruments.mjs --audit
  ```
  (Add `--light` for the light-theme variant. Both audits must print `audit passed`.)

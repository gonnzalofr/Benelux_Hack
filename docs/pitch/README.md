# Pitch Resources — Self-Testing Tap-Bench

Offline, zero-dependency interactive figures and judging materials for the Friday Embodied AI demo and rubric pitch.

## Open Offline Before Judging (zero internet required)

1. **`judging-showcase.html`** — Interactive Judging Evidence Deck aligned to **1. Creativity** and **3. Technical Execution** (hotkeys: `0` Overview, `1` Creativity, `2` Technical Execution, `T` Dark/Light theme). Includes 30-seed interactive learning/recovery curves, PR #48 Jetson latency bars, the 5-Change Stress-Test Matrix, 5×8 dual-frame `ResidualMap` heatmaps, and a client-side drag-and-drop analyzer for Friday's real `results/trials.csv`.
2. **`ipad-four-instruments.html`** — Interactive Anatomy isometric figure (`FIG. 02 — CREATIVITY`) showing how one locked €200 iPad viewport replaces 4 separate lab instruments: Touch Metrology (`app`), Capacitive 0.1 mm Z-Bed Probe (`probe`), ChArUco Calibration Board (`board`), and Optical Latency Clock (`latency`). Controls (when focused inside the figure, or via the toolbar buttons): keys `1`–`4`, `Space` next, `P` pause/resume animation & auto-tour, `T` Dark/Light theme.
3. **`tap-bench-architecture.html`** — Interactive Anatomy isometric system architecture figure for judge-operated virtual bump demos (simulated convergence, bump spikes, and RLS recovery). Controls: click bench or `Space` to step taps, `B` (or **Bump 4 mm**) to jolt the virtual iPad, `P` pause/resume tour, `R` reset.
4. **`JUDGING_GUIDE.md`** — 3-minute Friday spoken pitch playbook: 20-second hook, timed Creativity & Technical Execution scripts with visual cues, split Measured-Hardware vs 30-Seed-Sim cheat sheets, Top 10 tough judge Q&As, and 3-minute table choreography.

## Rebuild & Audit

- **Re-run 30-seed Technical Execution benchmark & regenerate showcase** (pure Python stdlib, ~6 s):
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
  (Add `--light` to build light-theme defaults.)

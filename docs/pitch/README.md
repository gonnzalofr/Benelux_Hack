# Pitch Resources — Self-Testing Tap-Bench

Interactive isometric architecture figure for the Friday pitch (`tap-bench-architecture.html`).
For the run of show (morning bringup, the 2-minute judge demo, fallbacks and the Build-in-Public
posts) see [DEMO_SCRIPT.md](../DEMO_SCRIPT.md).

- **What it shows:** the Dobot Magician tapping an 11" iPad kiosk, the twin C920s cabled into a
  Jetson Orin Nano (WendyOS, which can also host the Dobot service), and the laptop running the
  online adaptive corrector and the offline live chart. The optional Qwen2.5-VL-3B grab-point
  model on an L4 GPU is off-bench and appears in the legend only.
- **It is a simulation.** The animation runs our `AffineCorrector` + `SimTablet` math, so its
  readout says "sim". "Under 0.5 mm" and "2–3 taps to recover a 4 mm bump" are a simulation
  baseline on an error model we chose ([REVIEW_OF_APPROACH.md](../REVIEW_OF_APPROACH.md)); quote
  the Friday hardware numbers instead once they exist.
- **Open offline:** double-click `docs/pitch/tap-bench-architecture.html` in any browser (zero external assets, runs fully offline — no Node.js or Anatomy skill required).
- **Live pitch controls:** click the bench (or press `Space`) to step taps, press `B` (or click **Bump 4 mm**) to jolt the iPad and show the red error spike and the simulated recovery on the laptop chart, press `P` (or click **Pause**) to hold/resume the automatic tour, and press `R` to reset.
- **Hands-free mode:** left untouched, the figure runs a calm automatic demo tour showing initial convergence, a 4 mm bump, and recovery.
- **Rebuild & audit prerequisites:** rebuilding or auditing requires Node.js 20.10+ and the Anatomy skill installed at `~/.agents/skills/anatomy` (override this path with the `ANATOMY_SKILL_DIR` environment variable). Viewing the checked-in HTML does not require the skill.
- **Rebuild & audit:** run `node docs/pitch/build_architecture.mjs --audit` (add `--light` for the light-theme variant). The audit must print `audit passed`.

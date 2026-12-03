# Pitch Resources — Self-Testing Tap-Bench

Interactive isometric architecture figure for the Friday pitch (`tap-bench-architecture.html`).

- **Open offline:** double-click `docs/pitch/tap-bench-architecture.html` in any browser (zero external assets, runs fully offline — no Node.js or Anatomy skill required).
- **Live pitch controls:** click the bench (or press `Space`) to step taps, press `B` (or click **Bump 4 mm**) to jolt the iPad and show the red error spike + 2–3 tap RLS recovery on the laptop chart, press `P` (or click **Pause**) to hold/resume the automatic tour, and press `R` to reset.
- **Hands-free mode:** left untouched, the figure runs a calm automatic demo tour showing initial convergence, a 4 mm bump, and recovery.
- **Rebuild & audit prerequisites:** rebuilding or auditing requires Node.js 20.10+ and the Anatomy skill installed at `~/.agents/skills/anatomy` (override this path with the `ANATOMY_SKILL_DIR` environment variable). Viewing the checked-in HTML does not require the skill.
- **Rebuild & audit:** run `node docs/pitch/build_architecture.mjs --audit` (add `--light` for the light-theme variant).

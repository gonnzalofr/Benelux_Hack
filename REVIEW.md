# Review rules

Every author checks their own PR against these rules before asking to merge, using their
own AI assistant (for example Claude Code: `/code-review` with "review against REVIEW.md").
CodeRabbit applies the same rules on the PR. Fix it, or explain in the PR why a rule does not apply.

## Blockers (must fix before merge)

1. **No secrets in git.** No API keys, HF/W&B tokens, passwords or `.env` files. Read them from
   environment variables. If one was committed, rotate it: deleting the file is not enough.
2. **No datasets or model checkpoints in git.** No `data/`, `outputs/`, `wandb/`, `*.safetensors`,
   `*.pt`, `*.ckpt`, videos or large binaries. Push them to the Hugging Face Hub and link the
   repo id (e.g. `our-team/so101-pick-cube`) in the PR or README.
3. **Hardware and motion code is safe by default.**
   - There is a clear stop path: Ctrl+C / exceptions disable torque or return the arm to rest
     (`try/finally`, context manager or signal handler). Nothing leaves motors powered on error.
   - Speed, acceleration and torque defaults are conservative. Faster settings are opt-in
     through a flag or config, never the default.
   - Joint limits and workspace bounds are checked before sending commands.
4. **No hard-coded serial ports or device paths.** No `/dev/ttyACM0`, `/dev/tty.usbmodem…`,
   `COM3` or camera indices in code. Use config, CLI arguments or environment variables
   (e.g. `ROBOT_PORT`), with a helpful error when they are missing.
5. **The demo still runs.** If the PR touches the demo path, run the demo script (on hardware or
   in sim) and say which in "How tested".

## Should fix

6. **Small, focused PRs.** One area per PR (e.g. teleop, data collection, policy training, eval).
   Split unrelated changes. Aim for a diff a teammate can read in five minutes.
7. **Docs follow setup.** If install steps, env vars, ports, calibration or commands change,
   update `README.md` (or `docs/`) in the same PR.
8. **CI is green.** `ruff check .` and `ruff format --check .` pass; tests pass if `tests/` exists.
9. **Readable code.** Clear names, no dead code or commented-out experiments, no stray debug
   prints in the main loop.

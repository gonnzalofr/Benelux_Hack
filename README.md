# Benelux_Hack
Benelux Hackathon – Embodied AI track (northstar)

## Docs

**Getting started:** set up your laptop with the [laptop setup checklist](docs/LAPTOP_SETUP.md),
or paste the [local agent prompt](docs/LOCAL_AGENT_PROMPT.md) into your AI coding session.
Then copy `.env.example` to `.env`, fill it in, and check everything with
`python scripts/doctor.py` (read-only; nothing moves).

## Layout

- `src/benelux_hack/`: shared code. `config.py` reads ports and hosts from `.env`; `safety.py`
  has `safe_robot()` (torque off on exit, error or Ctrl+C) and the conservative motion default.
  `arm.py` is the backend-neutral SO-101 interface; `sim.py` implements it in MuJoCo.
- `scripts/`: command-line tools: `doctor.py`, and the simulation demo `sim_pick_place.py`.
- `app/`: Task B tablet test app (Flask server + one HTML page). Contract in `app/API.md`.
- `tests/`: pytest, run in CI.

- [Hackathon day brief](docs/BRIEF.md): the challenge, judging criteria, the two arms and the suggested workflow.
- [Proposed ideas](docs/PROPOSED_IDEAS.md): project starting points from the organisers.
- [Crash-course resources](docs/RESOURCES.md): LeRobot, hardware and sponsor tooling.
- [SO-101 simulation](docs/SIM.md): MuJoCo setup and the scripted pick-and-place demo.
- [Jetson (WendyOS)](docs/JETSON.md): connecting, internet, and what deploying apps still needs.

## Contributing

All changes go through a pull request (no direct pushes to `main`). Read
[CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and [REVIEW.md](REVIEW.md) for the review
rules every PR is checked against.

# Benelux_Hack
Benelux Hackathon – Embodied AI track (northstar)

**What we're building:** a self-test bench where a robot arm taps targets on a tablet, measures its
own error and corrects itself. See the [project plan](docs/PROJECT_PLAN.md).

## Getting started

Set up your laptop with the [laptop setup checklist](docs/LAPTOP_SETUP.md), or paste the
[local agent prompt](docs/LOCAL_AGENT_PROMPT.md) into your AI coding session. Then copy
`.env.example` to `.env`, fill it in, and check the laptop with `python scripts/doctor.py`
(read-only; checks Python, Flask, Dobot/pydobot/pyserial, `DOBOT_PORT`/`DOBOT_URL`,
`DOBOT_TABLET_Z`, tablet app, optional VLM/Jetson, and `--so101` for SO-101). Before a live run,
start `python app/server.py` and open it fullscreen on the iPad, then run
`python scripts/demo_preflight.py` (read-only live readiness check); or run
`python scripts/demo_preflight.py --rehearse` for an offline end-to-end sim check (no running app,
iPad, or hardware required).

## Docs

- [Project plan](docs/PROJECT_PLAN.md): the idea, roles, how the parts connect and the timeline.
- [Hackathon day brief](docs/BRIEF.md): the challenge, judging criteria, the two arms and the suggested workflow.
- [Proposed ideas](docs/PROPOSED_IDEAS.md): project starting points from the organisers.
- [Crash-course resources](docs/RESOURCES.md): LeRobot, hardware and sponsor tooling.
- [SO-101 simulation](docs/SIM.md): MuJoCo setup and the scripted pick-and-place demo.
- [Friday morning checklist](docs/MORNING_CHECKLIST.md): timed connect-and-go playbook,
  `scripts/morning_setup.py`, and a troubleshooting table.
- [Setup and calibration](docs/SETUP_AND_CALIBRATION.md): the checklist to run every time the
  bench is put together, before any run.
- [Tap bench](docs/TAP_BENCH.md): the correction loop, its simulator and the measured results.
- [Visual tap-bench simulator](docs/SIM_VIEW.md): 2D browser visualizer and real-to-sim calibration (`bench_fit.py`).
- [Dobot Magician](docs/DOBOT.md): the tap-bench arm driver, safety defaults, grid test and tablet calibration.
- [Dobot on the Jetson](docs/DOBOT_ON_JETSON.md): the arm plugged into the Jetson, driven from the
  laptop over HTTP (a Wendy app), and how to switch back.
- [Live chart](docs/LIVE_CHART.md): the demo's accuracy chart and publishing runs to Hugging Face.
- [Cameras](docs/CAMERAS.md): the two-camera layout, calibration on the tablet and locating objects.
- [GPU VLM grab-point service](docs/GPU_VLM.md): Qwen2.5-VL server on the cloud L4 VM, stdlib client and CLI.
- [Pitch architecture figure](docs/pitch/README.md): offline interactive isometric diagram for the demo pitch.
- [Review of approach](docs/REVIEW_OF_APPROACH.md): critical review of the design, top demo risks and remaining priorities.
- [Jetson (WendyOS)](docs/JETSON.md): connecting, internet, and what deploying apps still needs.

## Layout

- `src/benelux_hack/`: shared code. `config.py` reads ports and hosts from `.env`; `safety.py`
  has `safe_robot()` (torque off on exit, error or Ctrl+C) and the conservative motion default.
  `arm.py` is the backend-neutral SO-101 interface; `sim.py` implements it in MuJoCo.
  `bench.py` is the tap bench core (tablet frame, correctors, trial log); `bench_sim.py` simulates it;
  `bench_fit.py` fits the simulator from real logs; `bench_app.py` connects the loop to the tablet
  app (`AppClient`, `run_app_trial`). `dobot.py` drives the Dobot Magician for the tap bench
  (`DobotArm.tap(x_mm, y_mm)`); `remote_dobot.py` drives it through the Jetson service in
  `jetson/dobot_service/`; `vlm_grab.py` is the stdlib client for the GPU VLM service;
  `preflight.py` holds the shared read-only Friday stack checks.
- `scripts/`: command-line tools: `doctor.py`, `demo_preflight.py` (read-only Friday demo
  readiness check and `--rehearse` offline sim test), `morning_setup.py` (Friday connect-and-go
  status, `--launch-services`, `--plan-data-run`), `dobot_check.py` (Dobot pose; moves only with
  `--yes`), `dobot_grid_test.py` (arm-only hover/draw grid test; moves only with `--yes`),
  `tablet_probe.py` (the arm finds the iPad's glass height, docs/DOBOT.md),
  `run_tap_bench.py` (tap-bench loop against the tablet app, `--tapper sim|dobot`),
  `fetch_sim_assets.py` and the simulation tools `sim_pick_place.py`, `sim_tap_bench.py`, and
  `sim_bench_view.py`, plus `live_chart.py`, `push_results_hf.py`, and the GPU VLM tools
  `vlm_server.py` and `vlm_predict.py`.
- `chart/`: the live chart page; `space/`: its Hugging Face Space card.
- `app/`: Task B tablet test app (Flask server + one HTML page). Contract in `app/API.md`.
- `docs/pitch/`: offline interactive isometric architecture figure (`tap-bench-architecture.html`).
- `tests/`: pytest, run in CI.

## Contributing

All changes go through a pull request (no direct pushes to `main`). Read
[CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and [REVIEW.md](REVIEW.md) for the review
rules every PR is checked against.

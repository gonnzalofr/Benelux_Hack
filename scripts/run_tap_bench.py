"""Run the tap bench through the tablet app (app/server.py must be running).

    python scripts/run_tap_bench.py --tapper sim --trials 60 --bump-at 30   # no hardware
    python scripts/run_tap_bench.py --tapper dobot --trials 40 --calibrate --yes

Each trial: POST /api/next -> target (normalised) -> mm -> corrector -> tap -> touch from the app
-> mm -> corrector learns -> one row in results/trials.csv (same trial_id as results/taps.csv).
`sim`: SimTablet decides where the tap lands and POSTs it to /api/tap as the page would.
`dobot`: the real arm taps the tablet and the page POSTs the touch. See docs/TAP_BENCH.md.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402
from benelux_hack.bench import (  # noqa: E402
    DEFAULT_LOG,
    AffineCorrector,
    Corrector,
    MapCorrector,
    MeanOffsetCorrector,
    NoCorrection,
    ResidualMap,
    TabletFrame,
    TrialLog,
)
from benelux_hack.bench_app import (  # noqa: E402
    AppClient,
    AppError,
    SimTapper,
    Tapper,
    calibrate_via_app,
    default_url,
    run_app_trial,
)
from benelux_hack.bench_sim import SimTablet, nominal_frame  # noqa: E402

DOBOT_WARNING = """\
--tapper dobot MOVES A REAL ARM. Before adding --yes, check:
  - DOBOT_PORT and the measured DOBOT_TABLET_Z are in .env (docs/DOBOT.md), or, for the arm on
    the Jetson, DOBOT_URL is set and the service runs with them (docs/DOBOT_ON_JETSON.md),
  - since DOBOT_TABLET_Z last changed, `python scripts/dobot_check.py --tap 220 0 --yes`
    has stopped the stylus just above the glass (not touching) and its test tap registered,
  - the tablet sits where the frame guess puts it (centred ~220 mm in front of the base, screen
    top away from the arm) or use --calibrate, and the area is clear of hands and cables,
  - the page is open full screen on the tablet with 'finger mode' OFF.
Ctrl+C stops the arm and lifts the stylus."""


def open_dobot():
    """The arm on the Jetson's Dobot service if DOBOT_URL is set, else the one on this laptop."""
    if config.get("DOBOT_URL"):
        from benelux_hack.remote_dobot import RemoteDobotArm

        arm = RemoteDobotArm.from_config()
        print(f"Dobot service at {arm.url}")
        return arm
    from benelux_hack.dobot import DobotArm  # pydobot only needed here

    return DobotArm.from_config()


class DobotTapper:
    """The real arm taps; the page on the tablet POSTs the touch."""

    def __init__(self, arm) -> None:  # a DobotArm or RemoteDobotArm, already opened
        self.arm = arm

    def tap(self, trial_id: int, command_mm: tuple[float, float]) -> None:
        self.arm.tap(*command_mm)


def make_corrector(name: str, frame: TabletFrame) -> Corrector:
    w, h = frame.size_px
    centre = frame.to_mm((w / 2, h / 2))
    if name == "map":
        return MapCorrector(AffineCorrector(centre=centre), ResidualMap(*frame.bounds_mm()))
    if name == "affine":
        return AffineCorrector(centre=centre)
    if name == "offset":
        return MeanOffsetCorrector()
    return NoCorrection()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def run(
    args: argparse.Namespace, client: AppClient, tapper: Tapper, tablet: SimTablet | None
) -> list[float]:
    """Calibrate if asked, then run the trials; returns the error (mm) of every trial."""
    frame = nominal_frame()  # the guess: where the tablet is meant to be
    if args.calibrate:
        frame = calibrate_via_app(client, tapper, frame, args.timeout)
        print("Calibrated the tablet frame from 4 corner taps.")
    corrector = make_corrector(args.corrector, frame)
    errors: list[float] = []
    last_id = None
    with TrialLog(args.out) as log:
        for k in range(args.trials):
            if tablet is not None and k == args.bump_at:
                tablet.bump()
                print("-- bump --")
            trial, error = run_app_trial(client, frame, corrector, tapper, log, args.timeout)
            if last_id is not None and trial.trial_id != last_id + 1:
                print(f"warning: trial ids jumped {last_id} -> {trial.trial_id}: is 'finger mode'")
                print("         on in the page, or another client calling /api/next?")
            last_id = trial.trial_id
            errors.append(error)
            print(f"trial {trial.trial_id:4d}  {trial.object or '':<8} error {error:6.2f} mm")
            if args.delay:
                time.sleep(args.delay)
    return errors


def summarize(errors: list[float], bump_at: int | None) -> None:
    split = bump_at if bump_at is not None else len(errors)
    before, after = errors[:split], errors[split:]
    print(
        f"Mean error (mm): first 10 {mean(errors[:10]):.2f}, before bump {mean(before[-10:]):.2f}"
    )
    if after:
        print(f"  bump peak {max(after[:5]):.2f}, last 10 {mean(errors[-10:]):.2f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tapper", choices=("sim", "dobot"), required=True)
    parser.add_argument("--server", default=default_url(), help="app URL (env APP_URL)")
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--corrector", choices=("map", "affine", "offset", "none"), default="map")
    parser.add_argument("--calibrate", action="store_true", help="4-corner frame fit first")
    parser.add_argument("--bump-at", type=int, help="sim only: knock the tablet before this trial")
    parser.add_argument("--seed", type=int, default=0, help="sim only")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds between trials")
    parser.add_argument("--timeout", type=float, default=30.0, help="seconds to wait for a touch")
    parser.add_argument("--out", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--yes", action="store_true", help="dobot: I checked, move the arm")
    args = parser.parse_args(argv)
    if args.tapper == "dobot" and args.bump_at is not None:
        parser.error("--bump-at is for --tapper sim (bump the real table by hand)")
    if args.bump_at is not None and not 0 < args.bump_at < args.trials:
        parser.error("--bump-at must be between 1 and --trials - 1")
    if args.tapper == "dobot" and not args.yes:
        print(DOBOT_WARNING)
        print("Not moving: re-run with --yes.")
        return 2

    client = AppClient(args.server)
    try:
        client.current()  # fail fast, before anything moves
    except AppError as error:
        print(error)
        return 1
    print(f"Tablet app at {client.url}; logging to {args.out}")

    try:
        if args.tapper == "sim":
            tablet = SimTablet(seed=args.seed)
            errors = run(args, client, SimTapper(client, tablet), tablet)
        else:
            from benelux_hack.dobot import DobotArm  # pydobot only needed here

            with DobotArm.from_config() as arm:  # leaving it (also on Ctrl+C) stops the arm
                errors = run(args, client, DobotTapper(arm), None)
    except KeyboardInterrupt:
        print("Stopped (Ctrl+C).")
        return 130
    except (AppError, TimeoutError) as error:
        print(f"Stopped: {error}")
        return 1
    summarize(errors, args.bump_at)
    return 0


if __name__ == "__main__":
    sys.exit(main())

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
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402
from benelux_hack.bench import (  # noqa: E402
    CALIBRATION_INSET_MM,
    DEFAULT_LOG,
    DEFAULT_MAX_CORRECTION_MM,
    DEFAULT_MAX_OUTLIER_MM,
    AffineCorrector,
    Corrector,
    MapCorrector,
    MeanOffsetCorrector,
    NoCorrection,
    ResidualMap,
    TabletFrame,
    TrialLog,
    real_tablet,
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
from benelux_hack.dobot import DobotError, WorkspaceError  # noqa: E402

DOBOT_WARNING = """\
--tapper dobot MOVES A REAL ARM. Before adding --yes, check:
  - DOBOT_PORT and the measured DOBOT_TABLET_Z are in .env (docs/DOBOT.md), or, for the arm on
    the Jetson, DOBOT_URL is set and the service runs with them (docs/DOBOT_ON_JETSON.md),
  - since DOBOT_TABLET_Z last changed, `python scripts/dobot_check.py --tap 220 0 --yes`
    has stopped the stylus just above the glass (not touching) and its test tap registered,
  - the tablet sits where the frame guess puts it (an iPad 11", 264 ppi or TABLET_PPI, landscape,
    centred ~220 mm in front of the base, screen top away from the arm), then --calibrate,
  - the area is clear of hands and cables,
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


def frame_guess(tapper: str) -> tuple[TabletFrame, float]:
    """Where the tablet is meant to be, and the calibration corner inset (px) for it.

    `sim` keeps the simulator's 10.1" tablet; `dobot` uses the real iPad (`bench.real_tablet`).
    """
    if tapper == "sim":
        return nominal_frame(), 100.0
    tablet = real_tablet()
    return tablet.frame(), tablet.px(CALIBRATION_INSET_MM)


def _load_neural_corrector(
    weights: Path | str,
    *,
    max_correction_mm: float | None = DEFAULT_MAX_CORRECTION_MM,
    max_outlier_mm: float | None = DEFAULT_MAX_OUTLIER_MM,
) -> Corrector:
    """Load `.npz` or `.pt` weights into a safety-guarded `NeuralCorrector`."""
    from benelux_hack.neural_corrector import NeuralCorrector

    weights_path = Path(weights)
    if not weights_path.is_file():
        raise FileNotFoundError(f"neural weights file not found: {weights_path}")
    suffix = weights_path.suffix.lower()
    if suffix == ".npz":
        return NeuralCorrector.from_npz(
            weights_path,
            max_correction_mm=max_correction_mm,
            max_outlier_mm=max_outlier_mm,
        )
    if suffix == ".pt":
        return NeuralCorrector.from_pt(
            weights_path,
            max_correction_mm=max_correction_mm,
            max_outlier_mm=max_outlier_mm,
        )
    raise ValueError(
        f"unsupported neural weights format {weights_path.suffix!r} (expected .npz or .pt)"
    )


def make_corrector(
    name: str,
    frame: TabletFrame,
    jump_mm: float = 2.0,
    max_correction_mm: float | None = DEFAULT_MAX_CORRECTION_MM,
    max_outlier_mm: float | None = DEFAULT_MAX_OUTLIER_MM,
    weights: Path | None = None,
) -> Corrector:
    w, h = frame.size_px
    centre = frame.to_mm((w / 2, h / 2))
    if name == "neural":
        if weights is None:
            raise ValueError("--weights is required when --corrector neural is used")
        return _load_neural_corrector(
            weights,
            max_correction_mm=max_correction_mm,
            max_outlier_mm=max_outlier_mm,
        )
    if name in ("map", "affine"):
        base = AffineCorrector(
            centre=centre,
            jump_mm=jump_mm,
            max_correction_mm=max_correction_mm,
            max_outlier_mm=max_outlier_mm,
        )
        return MapCorrector(base, ResidualMap(*frame.bounds_mm())) if name == "map" else base
    if name == "offset":
        return MeanOffsetCorrector(
            max_correction_mm=max_correction_mm,
            max_outlier_mm=max_outlier_mm,
        )
    return NoCorrection()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def check_calibration_plan(frame: TabletFrame, inset_px: float, arm) -> None:
    """Check all 4 calibration corners against the arm's workspace before any tap."""
    from benelux_hack.dobot import tap_waypoints

    corners = [frame.to_mm(corner_px) for corner_px in frame.corners_px(inset_px)]
    if hasattr(arm, "check_tap"):
        for x, y in corners:
            arm.check_tap(x, y)
        return
    if arm.tablet is None:
        raise DobotError("no tablet height: measure it and set DOBOT_TABLET_Z (docs/DOBOT.md)")
    for x, y in corners:
        for point in tap_waypoints(x, y, arm.tablet):
            arm.check(*point)


def run(
    args: argparse.Namespace,
    client: AppClient,
    tapper: Tapper,
    tablet: SimTablet | None,
    frame: TabletFrame | None = None,
    inset_px: float | None = None,
    corrector: Corrector | None = None,
) -> list[float]:
    """Calibrate if asked, then run the trials; returns the error (mm) of every trial."""
    if frame is None or inset_px is None:
        frame, inset_px = frame_guess(args.tapper)  # the guess: where the tablet is meant to be
    if args.calibrate:
        frame = calibrate_via_app(client, tapper, frame, args.timeout, inset_px)
        print("Calibrated the tablet frame from 4 corner taps.")
        if tablet is None:  # the real arm: keep the fit for the cameras (docs/CAMERAS.md)
            print(f"Saved it to {frame.save()}")
    if corrector is None:
        corrector = make_corrector(
            args.corrector,
            frame,
            jump_mm=args.jump_mm,
            max_correction_mm=args.max_correction_mm,
            max_outlier_mm=args.max_outlier_mm,
            weights=getattr(args, "weights", None),
        )
    errors: list[float] = []
    last_id = None
    with TrialLog(args.out) as log:
        for k in range(args.trials):
            if tablet is not None and k == args.bump_at:
                tablet.bump()
                print("-- bump --")
            skipped_before = getattr(corrector, "skipped_outliers", 0)
            trial, error = run_app_trial(client, frame, corrector, tapper, log, args.timeout)
            if last_id is not None and trial.trial_id != last_id + 1:
                print(f"warning: trial ids jumped {last_id} -> {trial.trial_id}: is 'finger mode'")
                print("         on in the page, or another client calling /api/next?")
            last_id = trial.trial_id
            errors.append(error)
            print(f"trial {trial.trial_id:4d}  {trial.object or '':<8} error {error:6.2f} mm")
            if getattr(corrector, "skipped_outliers", 0) > skipped_before:
                print(
                    f"warning: trial {trial.trial_id} touch skipped as outlier "
                    f"(>{args.max_outlier_mm:g} mm); learning unchanged "
                    "(re-calibrate or raise --max-outlier-mm if the tablet moved)"
                )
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
    parser.add_argument(
        "--corrector", choices=("map", "affine", "offset", "neural", "none"), default="map"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="path to .npz or .pt weights file (required for --corrector neural)",
    )
    parser.add_argument(
        "--jump-mm",
        type=float,
        default=2.0,
        help="bump-reset threshold in mm for affine/map correctors",
    )
    parser.add_argument(
        "--max-correction-mm",
        type=float,
        default=DEFAULT_MAX_CORRECTION_MM,
        help=(
            "clamp |command - target| to this many mm for map/affine/offset/neural (unused by none)"
        ),
    )
    parser.add_argument(
        "--max-outlier-mm",
        type=float,
        default=DEFAULT_MAX_OUTLIER_MM,
        help=(
            "ignore touches farther than this many mm from the command "
            "for map/affine/offset/neural (unused by none)"
        ),
    )
    parser.add_argument("--calibrate", action="store_true", help="4-corner frame fit first")
    parser.add_argument("--bump-at", type=int, help="sim only: knock the tablet before this trial")
    parser.add_argument("--seed", type=int, default=0, help="sim only")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds between trials")
    parser.add_argument("--timeout", type=float, default=30.0, help="seconds to wait for a touch")
    parser.add_argument("--out", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--yes", action="store_true", help="dobot: I checked, move the arm")
    args = parser.parse_args(argv)
    for flag, value in (
        ("--jump-mm", args.jump_mm),
        ("--max-correction-mm", args.max_correction_mm),
        ("--max-outlier-mm", args.max_outlier_mm),
    ):
        if not math.isfinite(value) or value <= 0:
            parser.error(f"{flag} must be a finite number > 0")
    if args.corrector == "neural" and args.weights is None:
        parser.error("--weights is required when --corrector neural is used")
    if args.weights is not None and args.corrector != "neural":
        parser.error("--weights is only valid with --corrector neural")
    if args.tapper == "dobot" and args.bump_at is not None:
        parser.error("--bump-at is for --tapper sim (bump the real table by hand)")
    if args.bump_at is not None and not 0 < args.bump_at < args.trials:
        parser.error("--bump-at must be between 1 and --trials - 1")
    if args.tapper == "dobot" and not args.yes:
        print(DOBOT_WARNING)
        print("Not moving: re-run with --yes.")
        return 2

    try:
        frame, inset_px = frame_guess(args.tapper)
        if args.calibrate:
            frame.corners_px(inset_px)
    except ValueError as error:
        print(f"Bad tablet frame settings: {error}")
        return 1

    preloaded_corrector: Corrector | None = None
    if args.corrector == "neural":
        try:
            preloaded_corrector = make_corrector(
                args.corrector,
                frame,
                jump_mm=args.jump_mm,
                max_correction_mm=args.max_correction_mm,
                max_outlier_mm=args.max_outlier_mm,
                weights=args.weights,
            )
        except (FileNotFoundError, ImportError, RuntimeError, ValueError) as error:
            print(f"Bad neural weights: {error}")
            return 1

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
            errors = run(
                args,
                client,
                SimTapper(client, tablet),
                tablet,
                frame=frame,
                inset_px=inset_px,
                corrector=preloaded_corrector,
            )
        else:
            try:
                arm = open_dobot()
                if args.calibrate:
                    check_calibration_plan(frame, inset_px, arm)
            except (DobotError, RuntimeError, ValueError) as error:
                print(f"Refusing: {error}")
                return 1
            with arm:  # leaving it (also on Ctrl+C) stops the arm
                errors = run(
                    args,
                    client,
                    DobotTapper(arm),
                    None,
                    frame=frame,
                    inset_px=inset_px,
                    corrector=preloaded_corrector,
                )
    except KeyboardInterrupt:
        print("Stopped (Ctrl+C).")
        return 130
    except (AppError, DobotError, TimeoutError, WorkspaceError) as error:
        print(f"Stopped: {error}")
        return 1
    summarize(errors, args.bump_at)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Run the tablet tap bench against the app and either a Dobot or the simulator."""

from __future__ import annotations

import argparse
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack.bench import (  # noqa: E402
    DEFAULT_LOG,
    AffineCorrector,
    Corrector,
    MeanOffsetCorrector,
    NoCorrection,
    TabletFrame,
    TrialLog,
    run_trial,
)
from benelux_hack.bench_live import (  # noqa: E402
    DEFAULT_FRAME,
    DEFAULT_TIMEOUT_S,
    BenchAppClient,
    calibrate_live,
    live_tap,
    load_frame,
    save_frame,
)
from benelux_hack.bench_sim import SimTablet, nominal_frame  # noqa: E402


def make_corrector(name: str, frame: TabletFrame) -> Corrector:
    if name == "none":
        return NoCorrection()
    if name == "offset":
        return MeanOffsetCorrector()
    width, height = frame.size_px
    return AffineCorrector(centre=frame.to_mm((width / 2, height / 2)))


def target_mm(trial: dict[str, Any], frame: TabletFrame) -> tuple[float, float]:
    target = trial.get("target")
    if not isinstance(target, dict) or "x" not in target or "y" not in target:
        raise ValueError(f"trial {trial.get('trial_id')} has no target")
    x, y = float(target["x"]), float(target["y"])
    if not math.isfinite(x + y) or not 0 <= x <= 1 or not 0 <= y <= 1:
        raise ValueError(f"trial {trial.get('trial_id')} returned an invalid normalized target")
    width, height = frame.size_px
    return frame.to_mm((x * width, y * height))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=10, help="number of live trials")
    parser.add_argument("--corrector", choices=("none", "offset", "affine"), default="affine")
    parser.add_argument(
        "--calibrate", action="store_true", help="fit the frame from four corner taps"
    )
    parser.add_argument(
        "--sim", action="store_true", help="use SimTablet and post its touches to the app"
    )
    parser.add_argument("--yes", action="store_true", help="allow real-arm motion")
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="seconds to wait for each touch"
    )
    parser.add_argument("--seed", type=int, default=0, help="simulator random seed")
    args = parser.parse_args()

    if args.trials < 1:
        parser.error("--trials must be at least 1")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if not args.sim and not args.yes:
        parser.error("real-arm mode requires --yes before the Dobot can move")

    app = BenchAppClient()
    try:
        app.get_current()
    except Exception as error:
        print(f"Cannot reach the tablet app at {app.base_url}: {error}", file=sys.stderr)
        return 1

    if args.calibrate or args.sim:
        frame = nominal_frame()
    else:
        try:
            frame = load_frame(DEFAULT_FRAME)
        except FileNotFoundError:
            print(
                f"No fitted frame at {DEFAULT_FRAME}; run with --calibrate first.",
                file=sys.stderr,
            )
            return 1

    if args.sim:
        arm = SimTablet(seed=args.seed)
        arm_context = nullcontext(arm)
    else:
        from benelux_hack.dobot import DobotArm

        arm = DobotArm.from_config()
        arm_context = arm

    try:
        with arm_context as active_arm:
            if args.calibrate:
                frame = calibrate_live(
                    active_arm,
                    app,
                    nominal_frame(),
                    simulated=args.sim,
                    timeout_s=args.timeout,
                )
                save_frame(frame, DEFAULT_FRAME)
                print(
                    f"Calibrated frame from four corner taps ({frame.size_px[0]}x"
                    f"{frame.size_px[1]} px); saved {DEFAULT_FRAME}"
                )

            corrector = make_corrector(args.corrector, frame)
            tap = live_tap(
                active_arm,
                app,
                frame,
                simulated=args.sim,
                timeout_s=args.timeout,
            )
            errors = []
            with TrialLog(DEFAULT_LOG) as log:
                for _ in range(args.trials):
                    trial = app.next_trial()
                    error = run_trial(
                        int(trial["trial_id"]),
                        target_mm(trial, frame),
                        corrector,
                        tap,
                        log,
                    )
                    errors.append(error)
                    print(f"trial {trial['trial_id']}: error={error:.3f} mm")

            mean_error = sum(errors) / len(errors)
            print(f"Summary: {len(errors)} trials, mean error={mean_error:.3f} mm")
            print(f"Logged {DEFAULT_LOG}")
    except KeyboardInterrupt:
        print("Stopped; arm context has exited safely.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

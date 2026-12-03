"""Simulated tap bench: run the correction loop against `SimTablet`, with a bump halfway.

    python scripts/sim_tap_bench.py                          # 200 taps, bump at tap 100
    python scripts/sim_tap_bench.py --delay 0.5              # slow, to watch a live chart
    python scripts/sim_tap_bench.py --calibrate --plot curve.png
    python scripts/sim_tap_bench.py --trials 600 --bump-at 300 --window 50   # slow learning

Runs every corrector on the same targets and bump, prints their errors and logs the chosen one
(`--log`, default map) to results/trials.csv, the file the live chart reads.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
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
    calibrate,
    run_trial,
)
from benelux_hack.bench_sim import SimTablet, nominal_frame  # noqa: E402

TARGET_MARGIN_PX = 100  # keep targets about 11 mm inside the screen edge
RECOVERED_MM = 1.0
WINDOW = 5  # taps averaged when deciding the error is back under RECOVERED_MM


CORRECTORS = ("none", "offset", "affine", "map")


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


def run(name: str, args: argparse.Namespace, log: TrialLog | None) -> list[float]:
    """Tap `args.trials` times with corrector `name`; returns the error (mm) of every tap."""
    tablet = SimTablet(seed=args.seed)
    frame = nominal_frame()
    if args.calibrate:
        frame = calibrate(tablet.tap, frame)
    w, h = frame.size_px
    corrector = make_corrector(name, frame)
    targets = random.Random(args.seed + 1)  # same targets for every corrector

    def tap(command: tuple[float, float]) -> tuple[float, float]:
        return frame.to_mm(tablet.tap(command))

    errors = []
    for trial in range(args.trials):
        if trial == args.bump_at:
            tablet.bump(args.bump_mm, args.bump_deg)
        target_px = (
            targets.uniform(TARGET_MARGIN_PX, w - TARGET_MARGIN_PX),
            targets.uniform(TARGET_MARGIN_PX, h - TARGET_MARGIN_PX),
        )
        errors.append(run_trial(trial, frame.to_mm(target_px), corrector, tap, log))
        if log and args.delay:
            time.sleep(args.delay)
    return errors


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def summarize(errors: list[float], bump_at: int) -> dict[str, float | int | None]:
    before, after = errors[:bump_at], errors[bump_at:]
    recover = next(
        (k for k in range(len(after) - WINDOW + 1) if mean(after[k : k + WINDOW]) < RECOVERED_MM),
        None,
    )
    return {
        "start": mean(errors[:10]),
        "pre-bump": mean(before[-20:]),
        "post-bump peak": max(after[:WINDOW]),
        "taps to <1mm": recover,
        "final": mean(errors[-20:]),
    }


def cell(value: float | int | None) -> str:
    if value is None:
        return "never"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def plot(curves: dict[str, list[float]], bump_at: int, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, errors in curves.items():
        ax.plot(errors, label=name, linewidth=1.2)
    ax.axvline(bump_at, color="0.5", linestyle="--", linewidth=1)
    ax.text(bump_at + 2, ax.get_ylim()[1] * 0.92, "bump", color="0.4")
    ax.axhline(RECOVERED_MM, color="0.7", linewidth=0.8)
    ax.set(xlabel="tap", ylabel="error (mm)", title="Simulated tap bench: error per tap")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--bump-at", type=int, default=100, help="tap index of the bump")
    parser.add_argument("--bump-mm", type=float, default=4.0, help="bump shift (mm)")
    parser.add_argument("--bump-deg", type=float, default=1.0, help="bump rotation (degrees)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--calibrate", action="store_true", help="fit the tablet frame from 4 corner taps first"
    )
    parser.add_argument("--log", choices=CORRECTORS, default="map")
    parser.add_argument("--out", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--delay", type=float, default=0.0, help="seconds between logged taps")
    parser.add_argument(
        "--window", type=int, default=0, help="also print the mean error per WINDOW taps"
    )
    parser.add_argument("--plot", type=Path, help="save a learning-curve PNG (needs matplotlib)")
    args = parser.parse_args()
    if not 0 < args.bump_at <= args.trials - 20:
        parser.error("--bump-at must leave at least 20 taps before the end")

    curves = {}
    for name in CORRECTORS:
        if name == args.log:
            with TrialLog(args.out) as log:
                curves[name] = run(name, args, log)
        else:
            curves[name] = run(name, args, None)

    summaries = {name: summarize(errors, args.bump_at) for name, errors in curves.items()}
    print(f"{'corrector':<10}" + "".join(f"{k:>16}" for k in summaries["none"]))
    for name, summary in summaries.items():
        print(f"{name:<10}" + "".join(f"{cell(v):>16}" for v in summary.values()))
    print(f"Mean error in mm; bump at tap {args.bump_at}. Logged '{args.log}' to {args.out}")
    if args.window:
        starts = range(0, args.trials, args.window)
        print(f"\nMean error per {args.window} taps")
        print(f"{'taps':<10}" + "".join(f"{name:>10}" for name in curves))
        for k in starts:
            row = "".join(f"{mean(c[k : k + args.window]):>10.2f}" for c in curves.values())
            print(f"{k:>4}-{min(k + args.window, args.trials) - 1:<5}" + row)

    if args.plot:
        try:
            plot(curves, args.bump_at, args.plot)
        except ImportError:
            print("--plot needs matplotlib: pip install matplotlib")
            return 1
        print(f"Saved {args.plot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

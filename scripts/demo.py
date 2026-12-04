"""One command for the live demo, with or without camera targets.

    python scripts/demo.py            # the safe demo: the app's targets, 3 +- 0.5 s "detect" wait
    python scripts/demo.py --camera   # the cameras find each target (app target on a camera miss)

Both use the same arm settings (affine corrector, one retry, the height probe's level file).
If the camera run looks bad, just run it again without --camera: nothing else changes.

Each run writes results/demo_live.csv (the file the live chart reads). The previous run's file is
moved to results/demo_runs/demo_<time>.csv first, so a run never overwrites another.
Extra arguments go straight to run_tap_bench.py (e.g. `--trials 20`).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIVE_CSV = ROOT / "results" / "demo_live.csv"
ARCHIVE = ROOT / "results" / "demo_runs"

# The settings of the demo that works today (keep these in one place).
SAFE_ARGS = [
    "--tapper", "dobot",
    "--corrector", "affine",
    "--jump-mm", "5",  # ring targets reach the edges: a 2 mm "bump" gate kept resetting the fit
    "--trials", "40",
    "--tap-retries", "1",
    "--detect-delay", "3",
    "--detect-jitter", "0.5",
    "--level-file", "results/tablet_level.json",
    "--yes",
]  # fmt: skip
CAMERA_ARGS = ["--camera-targets", "--camera-miss", "fallback"]


def archive_previous(live: Path = LIVE_CSV, archive: Path = ARCHIVE) -> Path | None:
    """Move the last run's CSV aside (timestamped) so the next run starts a fresh file."""
    if not live.exists():
        return None
    archive.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromtimestamp(live.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
    target = archive / f"demo_{stamp}.csv"
    n = 1
    while target.exists():
        target = archive / f"demo_{stamp}_{n}.csv"
        n += 1
    live.rename(target)
    return target


def build_command(camera: bool, extra: list[str]) -> list[str]:
    cmd = [sys.executable, str(ROOT / "scripts" / "run_tap_bench.py"), *SAFE_ARGS]
    if camera:
        cmd += CAMERA_ARGS
    return [*cmd, "--out", str(LIVE_CSV.relative_to(ROOT)), *extra]


def run_child(cmd: list[str], cwd: Path, popen=subprocess.Popen) -> int:
    """Run the bench and wait for it to exit, through Ctrl+C too.

    Ctrl+C reaches the bench as well (same console), whose stop path halts the arm and lifts the
    stylus. subprocess.call would kill it 0.25 s after Ctrl+C, before that lift. If the bench
    hangs, Ctrl+Break still ends both; the e-stop stays the last resort.
    """
    child = popen(cmd, cwd=cwd)
    while True:
        try:
            return child.wait()
        except KeyboardInterrupt:
            print("Ctrl+C: waiting for the bench to stop the arm and lift the stylus ...")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--camera", action="store_true", help="aim at the targets the cameras find")
    args, extra = parser.parse_known_args(argv)
    moved = archive_previous()
    if moved is not None:
        print(f"Previous run saved as {moved.relative_to(ROOT)}")
    mode = "CAMERA targets (app target on a camera miss)" if args.camera else "APP targets"
    print(f"Demo: {mode}, 3 +- 0.5 s detect wait; log {LIVE_CSV.relative_to(ROOT)}")
    return run_child(build_command(args.camera, extra), cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())

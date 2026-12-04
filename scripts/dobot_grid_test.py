"""Arm-only test for the Dobot Magician: no tablet, no cameras. Moves only with --yes.

    python scripts/dobot_grid_test.py                # print the hover plan; nothing moves
    python scripts/dobot_grid_test.py --yes          # 4x3 grid at z=30 mm, 3 shuffled rounds
    python scripts/dobot_grid_test.py --draw         # print the drawing plan; nothing moves
    python scripts/dobot_grid_test.py --draw --yes   # one pen dot per grid point, on paper

hover: visits a grid of points in the air and logs the commanded point, the pose the Dobot reports
after it arrives and the move time (results/dobot_grid.csv). The reported pose is the arm's own
encoder estimate, so this measures repeatability and timing, NOT real accuracy.
draw: a pen in the holder dots a sheet of paper at DOBOT_TABLET_Z (the paper surface) and draws an
orientation cross at P1. Measuring the dots with a ruler is a real accuracy check. docs/DOBOT.md.

The port comes from DOBOT_PORT (.env). Ctrl+C at any point halts the arm, lifts to hover when
DOBOT_TABLET_Z is set, and closes the port.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack.dobot import (  # noqa: E402
    APPROACH_GAP_MM,
    UNCALIBRATED_Z_FLOOR,
    DobotArm,
    DobotError,
    TabletSetup,
    Workspace,
    WorkspaceError,
    tap_waypoints,
)

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "results" / "dobot_grid.csv"
FIELDS = [
    "mode",
    "round",
    "seq",
    "point",
    "cmd_x",
    "cmd_y",
    "cmd_z",
    "rep_x",
    "rep_y",
    "rep_z",
    "err_x",
    "err_y",
    "err_z",
    "err_mm",
    "move_s",
    "error",
]
# Orientation cross around P1 (mm from its centre). The gap keeps P1's own dot visible and the
# longer arm points to +x (away from the base), so the photo shows which way the frame faces.
CROSS_GAP_MM = 3.0
CROSS_ARM_MM = 8.0
CROSS_LONG_ARM_MM = 14.0
ENCODER_NOTE = (
    "Reported poses are the Dobot's own encoder estimate, not a measurement of where the tool "
    "really is: these numbers show repeatability and timing, NOT real accuracy. For accuracy, "
    "run --draw and measure the dots (docs/DOBOT.md)."
)
NOT_HOMED = """\
Not moving: the arm reports {pose}, outside the workspace box ({error}).
Home it first (prints the plan, then runs it):
    python scripts/dobot_check.py --home
    python scripts/dobot_check.py --home --yes
or hold the unlock button and guide it by hand into the box (docs/DOBOT.md)."""


def axis_values(low: float, high: float, n: int) -> list[float]:
    if n == 1:
        return [(low + high) / 2]
    return [low + (high - low) * i / (n - 1) for i in range(n)]


def grid_points(
    x_range: tuple[float, float], y_range: tuple[float, float], nx: int, ny: int
) -> list[tuple[float, float]]:
    """nx x ny points; P1 is the corner nearest the base on the right (lowest x, lowest y)."""
    return [(x, y) for y in axis_values(*y_range, ny) for x in axis_values(*x_range, nx)]


def visit_order(n_points: int, rounds: int, seed: int) -> list[tuple[int, int]]:
    """(round, point index) for every move; each round visits every point once, shuffled."""
    rng = random.Random(seed)
    order = []
    for rnd in range(1, rounds + 1):
        indices = list(range(n_points))
        rng.shuffle(indices)
        order += [(rnd, i) for i in indices]
    return order


def cross_strokes(x: float, y: float) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Four pen strokes around (x, y): the +x arm is longer, the centre is left blank."""
    g = CROSS_GAP_MM
    return [
        ((x + g, y), (x + CROSS_LONG_ARM_MM, y)),
        ((x - g, y), (x - CROSS_ARM_MM, y)),
        ((x, y + g), (x, y + CROSS_ARM_MM)),
        ((x, y - g), (x, y - CROSS_ARM_MM)),
    ]


def planned_targets(
    points: list[tuple[float, float]], z: float, tablet: TabletSetup | None
) -> list[tuple[float, float, float]]:
    """Every point the run will command, so all of them are checked before anything moves."""
    if tablet is None:
        return [(x, y, z) for x, y in points]
    targets = [wp for x, y in points for wp in tap_waypoints(x, y, tablet)]
    for start, end in cross_strokes(*points[0]):
        for px, py in (start, end):
            targets += [(px, py, tablet.hover_z), (px, py, tablet.tap_z)]
    return targets


def hover_z_floor(tablet: TabletSetup | None) -> float:
    """Lowest z allowed in hover mode: at or above hover height if a surface height is set."""
    return tablet.hover_z if tablet is not None else UNCALIBRATED_Z_FLOOR


def draw_cross(arm: DobotArm, x: float, y: float, tablet: TabletSetup) -> None:
    # Lift straight up from the 3 mm approach height before moving sideways to the first stroke.
    arm.move_to(x, y, tablet.hover_z)
    for (x0, y0), (x1, y1) in cross_strokes(x, y):
        arm.move_to(x0, y0, tablet.hover_z)
        arm.move_to(x0, y0, tablet.tap_z)
        arm.move_to(x1, y1, tablet.tap_z)  # pen on the paper
        arm.move_to(x1, y1, tablet.hover_z)


def pen_height_looks_right(arm: DobotArm, x: float, y: float) -> bool:
    """Stop just above the paper and let the person check DOBOT_TABLET_Z before the first dot."""
    arm.approach(x, y)
    print(f"The pen should hang about {APPROACH_GAP_MM:g} mm above the paper, not touch it.")
    try:
        answer = input("Does it? Type y to draw, anything else to stop: ")
    except EOFError:  # no one at the keyboard
        return False
    return answer.strip().lower() == "y"


def run_moves(
    arm: DobotArm,
    move: Callable[[float, float], tuple[float, float, float]],
    points: list[tuple[float, float]],
    order: list[tuple[int, int]],
    mode: str,
    settle_s: float,
    log: Callable[[dict], None],
) -> None:
    """Visit `order`, logging each move. `move(x, y)` moves and returns the commanded pose."""
    for seq, (rnd, i) in enumerate(order, start=1):
        x, y = points[i]
        row = {"mode": mode, "round": rnd, "seq": seq, "point": f"P{i + 1}"}
        started = time.perf_counter()
        try:
            cmd = move(x, y)
        except DobotError as error:  # timeout: log it, then let the `with` block halt the arm
            log({**row, "cmd_x": x, "cmd_y": y, "error": str(error)})
            raise
        seconds = time.perf_counter() - started
        arm.sleep(settle_s)  # move_to returns within 1 mm of the target; let it come to rest
        rep = arm.pose()
        diff = [r - c for r, c in zip((rep.x, rep.y, rep.z), cmd, strict=True)]
        log(
            {
                **row,
                **dict(zip(("cmd_x", "cmd_y", "cmd_z"), cmd, strict=True)),
                **dict(zip(("rep_x", "rep_y", "rep_z"), rep[:3], strict=True)),
                **dict(zip(("err_x", "err_y", "err_z"), diff, strict=True)),
                "err_mm": math.hypot(*diff),
                "move_s": seconds,
                "error": "",
            }
        )


def summarize(rows: list[dict]) -> list[str]:
    ok = [r for r in rows if not r.get("error")]
    failed = len(rows) - len(ok)
    lines = [f"{len(rows)} moves logged, {failed} failed (timeouts or alarms)."]
    if not ok:
        return lines
    lines.append("point     cmd x    cmd y    cmd z   n  mean |rep-cmd|  spread (max from mean)")
    by_point: dict[str, list[dict]] = {}
    for r in ok:
        by_point.setdefault(r["point"], []).append(r)
    spreads = []
    for name in sorted(by_point, key=lambda p: int(p[1:])):
        group = by_point[name]
        reported = [(r["rep_x"], r["rep_y"], r["rep_z"]) for r in group]
        centre = [statistics.fmean(axis) for axis in zip(*reported, strict=True)]
        spread = max(math.dist(p, centre) for p in reported)
        spreads.append(spread)
        first = group[0]
        lines.append(
            f"{name:<5} {first['cmd_x']:8.1f} {first['cmd_y']:8.1f} {first['cmd_z']:8.1f} "
            f"{len(group):3d} {statistics.fmean(r['err_mm'] for r in group):11.2f} mm "
            f"{spread:14.2f} mm"
        )
    errors = [r["err_mm"] for r in ok]
    times = [r["move_s"] for r in ok]
    lines += [
        f"Repeatability: worst per-point spread {max(spreads):.2f} mm "
        f"(mean {statistics.fmean(spreads):.2f} mm).",
        f"|reported - commanded|: mean {statistics.fmean(errors):.2f} mm, "
        f"max {max(errors):.2f} mm.",
        f"Move time: mean {statistics.fmean(times):.2f} s, max {max(times):.2f} s.",
        ENCODER_NOTE,
    ]
    return lines


def print_plan(args, points, tablet, arm) -> None:
    moves = len(points) * args.rounds
    if args.draw:
        print(
            f"Mode: draw (pen on paper). {len(points)} points x {args.rounds} round(s) = ", end=""
        )
        print(f"{moves} dots, shuffled (seed {args.seed}).")
        print(f"Paper surface z={tablet.surface_z:.1f} mm (DOBOT_TABLET_Z), pen down to ", end="")
        print(f"z={tablet.tap_z:.1f}, travel between dots at z={tablet.hover_z:.1f}.")
        print(f"First the pen stops {APPROACH_GAP_MM:g} mm above the paper at P1 and asks you.")
        print(f"Then an orientation cross around P1 (long arm = +x, {CROSS_LONG_ARM_MM:g} mm).")
    else:
        floor = hover_z_floor(tablet)
        print(f"Mode: hover (nothing touches the table). {len(points)} points x ", end="")
        print(f"{args.rounds} round(s) = {moves} moves, shuffled (seed {args.seed}).")
        print(f"Every move at z={args.z:.1f} mm (floor z={floor:.1f}).")
    print(
        f"Speeds in mm/s: {arm.travel_speed:g} sideways, {arm.z_speed:g} vertical, "
        f"{arm.approach_speed:g} onto the paper; acceleration {arm.acceleration:g} mm/s^2."
    )
    print("Grid in mm, Dobot frame (x forward from the base, y to the left):")
    x1, y1 = points[0]
    for i, (x, y) in enumerate(points, start=1):
        print(f"  P{i:<3} x={x:6.1f} y={y:6.1f}   (from P1: dx={x - x1:6.1f} dy={y - y1:6.1f})")
    print(f"Log: {args.out}")
    lift_note = " and lifts to hover" if tablet is not None else ""
    print(f"Keep a hand on the power switch at the back of the base; Ctrl+C halts{lift_note}.")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", help="serial port (default: DOBOT_PORT from .env)")
    parser.add_argument("--draw", action="store_true", help="pen dots on paper at DOBOT_TABLET_Z")
    parser.add_argument("--x", nargs=2, type=float, default=(180.0, 260.0), metavar=("MIN", "MAX"))
    parser.add_argument("--y", nargs=2, type=float, default=(-60.0, 60.0), metavar=("MIN", "MAX"))
    parser.add_argument("--nx", type=int, default=4, help="points along x (default 4)")
    parser.add_argument("--ny", type=int, default=3, help="points along y (default 3)")
    parser.add_argument("--z", type=float, default=30.0, help="hover mode height, mm (default 30)")
    parser.add_argument("--rounds", type=int, help="visits per point (default 3, --draw: 1)")
    parser.add_argument("--seed", type=int, default=0, help="shuffle seed (default 0)")
    parser.add_argument("--settle", type=float, default=0.5, help="s to wait before reading pose")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="CSV log path")
    parser.add_argument("--yes", action="store_true", help="really move the arm")
    args = parser.parse_args(argv)
    if args.rounds is None:
        args.rounds = 1 if args.draw else 3
    if not all(math.isfinite(v) for v in (*args.x, *args.y, args.z, args.settle)):
        parser.error("--x, --y, --z and --settle must be finite numbers")
    if args.x[0] > args.x[1] or args.y[0] > args.y[1]:
        parser.error("--x and --y must be given as MIN MAX (MIN <= MAX)")
    if min(args.nx, args.ny, args.rounds) < 1 or args.settle < 0:
        parser.error("--nx, --ny and --rounds must be at least 1, --settle at least 0")
    return args


def main(argv: list[str] | None = None, open_arm: Callable[..., DobotArm] | None = None) -> int:
    args = parse_args(argv)
    open_arm = open_arm or DobotArm.from_config
    port = {"port": args.port} if args.port else {}
    try:
        tablet = TabletSetup.from_env()
        arm = open_arm(tablet=tablet, **port)
    except ValueError as error:
        print(f"The DOBOT_TABLET_Z settings in .env are not usable: {error}")
        if args.draw:
            return 1
        print("Ignoring them for hover mode (the z floor stays at 0).")
        tablet = None
        arm = open_arm(tablet=None, workspace=Workspace(), **port)
    if args.draw and tablet is None:
        print("--draw needs DOBOT_TABLET_Z: the paper surface height, measured like the tablet")
        print("(pen just touching the paper, then `python scripts/dobot_check.py`, docs/DOBOT.md).")
        return 1

    points = grid_points(tuple(args.x), tuple(args.y), args.nx, args.ny)
    z_floor = arm.z_floor if args.draw else hover_z_floor(tablet)
    for x, y, z in planned_targets(points, args.z, tablet if args.draw else None):
        try:
            arm.workspace.check(x, y, z, z_floor)
        except WorkspaceError as error:
            print(f"Refusing: ({x:.1f}, {y:.1f}, {z:.1f}) is not allowed: {error}")
            return 1
    print_plan(args, points, tablet, arm)
    if not args.yes:
        print("Nothing moved. Add --yes to run it.")
        return 0

    order = visit_order(len(points), args.rounds, args.seed)
    rows: list[dict] = []
    log_written = False
    status = 0
    try:
        with arm:
            start = arm.pose()
            try:
                arm.workspace.check(start.x, start.y, start.z, arm.z_floor - arm.tolerance_mm)
            except WorkspaceError as error:
                pose = f"x={start.x:.1f} y={start.y:.1f} z={start.z:.1f}"
                print(NOT_HOMED.format(pose=pose, error=error))
                return 1
            if args.draw and not pen_height_looks_right(arm, *points[0]):
                print("Not drawing. Re-measure DOBOT_TABLET_Z (docs/DOBOT.md).")
                return 1  # leaving the `with` block lifts the pen back to hover

            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", newline="", encoding="utf-8") as f:
                log_written = True
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()

                def log(row: dict) -> None:
                    rows.append(row)
                    writer.writerow(row)
                    f.flush()  # a Ctrl+C keeps every move logged so far

                if args.draw:
                    draw_cross(arm, *points[0], tablet)

                    def move(x: float, y: float) -> tuple[float, float, float]:
                        arm.tap(x, y)  # hover, press, lift: ends at hover height
                        return (x, y, tablet.hover_z)
                else:
                    # Lift straight up to hover height first so we never sweep sideways low.
                    if start.z < args.z - arm.tolerance_mm:
                        arm.move_to(start.x, start.y, args.z)

                    def move(x: float, y: float) -> tuple[float, float, float]:
                        arm.move_to(x, y, args.z)
                        return (x, y, args.z)

                run_moves(
                    arm, move, points, order, "draw" if args.draw else "hover", args.settle, log
                )
    except DobotError as error:
        print(f"Stopped: {error}")
        status = 1
    except KeyboardInterrupt:
        print("Stopped by Ctrl+C (check any dobot warnings above before touching the arm).")
        status = 130

    print()
    if rows or status == 0:
        print("\n".join(summarize(rows)))
    else:
        print("No grid moves were logged.")
    if log_written:
        print(f"Log: {args.out}")
    if args.draw and rows:
        print("Now measure the dots from the cross centre (P1) and compare with the grid above.")
    return status


if __name__ == "__main__":
    sys.exit(main())

"""Level the tablet: the Dobot finds the glass height by itself, like a 3D printer's bed probe.

    python scripts/tablet_probe.py --start-z -40              # print the plan; nothing moves
    python scripts/tablet_probe.py --start-z -40 --yes        # probe 5 points, fit the plane
    python scripts/tablet_probe.py --start-z -40 --max-travel 6 --yes   # the safe first run
    python scripts/tablet_probe.py --start-z -40 --manual --yes         # paper test by hand

--start-z: the stylus a few mm (about 5) ABOVE the glass. Measure it by hand: hold the unlock
button, lower the stylus to about 5 mm above the glass, release, run `python scripts/dobot_check.py`
and read z. The stylus never goes more than --max-travel (default 8 mm) below it.

The tablet app (python app/server.py, page open on the iPad, finger mode off) is the contact
sensor: each probe pass starts a trial and the first touch for it means contact. Results go to
results/tablet_level.json; the script prints the .env lines to set. docs/DOBOT.md has the safe
first-use procedure. Ctrl+C halts the arm, lifts it and closes the port.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402
from benelux_hack.bench import real_tablet  # noqa: E402
from benelux_hack.bench_app import AppClient, AppError, norm_to_mm  # noqa: E402
from benelux_hack.dobot import (  # noqa: E402
    MAX_PRESS_MM,
    TABLET_Z_RANGE,
    DobotArm,
    DobotError,
    TabletSetup,
    WorkspaceError,
)
from benelux_hack.tablet_probe import (  # noqa: E402
    DEFAULT_CLEARANCE_MM,
    DEFAULT_DWELL_S,
    DEFAULT_FINE_STEP_MM,
    DEFAULT_INSET_MM,
    DEFAULT_MAX_TRAVEL_MM,
    DEFAULT_PLACE_TOLERANCE_MM,
    DEFAULT_PRESS_MM,
    DEFAULT_STEP_MM,
    GLOBAL_FLOOR_Z,
    AppTouches,
    ProbeAbort,
    ProbeSettings,
    TabletProber,
    check_points,
    env_lines,
    level,
    save,
    start_z_from_saved,
)

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "results" / "tablet_level.json"
PROBE_SPEED = 10.0  # mm/s and mm/s^2 on the local arm: slower than the driver's default 25
PROBE_TOLERANCE_MM = 0.3  # a move has arrived within this (the driver's default 1 mm > one step)
TOUCH_CHECK_S = 30.0


def default_points(inset_mm: float) -> list[tuple[float, float]]:
    """Centre first, then the 4 screen corners inset `inset_mm`, from the iPad frame guess."""
    geometry = real_tablet()
    frame = geometry.frame()
    w, h = frame.size_px
    corners = frame.corners_px(geometry.px(inset_mm))
    return [frame.to_mm((w / 2, h / 2))] + [frame.to_mm(c) for c in corners]


def parse_points(texts: list[str]) -> list[tuple[float, float]]:
    points = []
    for text in texts:
        try:
            x, y = (float(v) for v in text.split(","))
        except ValueError:
            raise SystemExit(f"--points: {text!r} is not X,Y in mm (e.g. 220,0)") from None
        points.append((x, y))
    return points


def probe_envelope(settings: ProbeSettings) -> TabletSetup:
    """The local arm's own floor and stop-path lift height for this probe.

    Its 'surface' is the probe floor with no press, so the driver itself refuses anything lower,
    and its hover height is the travel height, so Ctrl+C lifts the stylus clear of the glass.
    """
    return TabletSetup(
        surface_z=settings.floor_z,
        press_mm=0.0,
        hover_mm=settings.travel_z - settings.floor_z,
    )


def open_arm(settings: ProbeSettings):
    """The arm on the Jetson's Dobot service if DOBOT_URL is set, else the one on this laptop."""
    if config.get("DOBOT_URL"):
        try:
            from benelux_hack.remote_dobot import RemoteDobotArm
        except ImportError:
            raise SystemExit(
                "DOBOT_URL is set but this checkout has no remote_dobot.py (PR #46). "
                "Unset DOBOT_URL to use the Dobot on this laptop."
            ) from None
        return RemoteDobotArm.from_config()
    return DobotArm.from_config(
        tablet=probe_envelope(settings),
        speed=PROBE_SPEED,
        acceleration=PROBE_SPEED,
        tolerance_mm=PROBE_TOLERANCE_MM,
    )


def touch_check(touches: AppTouches) -> None:
    """Prove the app sees touches before the arm relies on it: one finger touch, this trial."""
    input("On the iPad: tap the page once with a finger (it goes full screen). Then press Enter. ")
    trial_id, run_id = touches.begin()
    print(f"Touch check: touch the screen once with a finger now ({TOUCH_CHECK_S:.0f} s)...")
    deadline = time.monotonic() + TOUCH_CHECK_S
    while time.monotonic() < deadline:
        for touch in touches.poll():
            if touch.trial_id != trial_id or (run_id and touch.run_id and touch.run_id != run_id):
                raise ProbeAbort(
                    f"touch check: a touch for trial {touch.trial_id} "
                    f"(run {touch.run_id or '?'}), not {trial_id}"
                )
            print("Touch check OK: the app registers touches for the probe's trials.")
            return
        time.sleep(0.2)
    raise ProbeAbort(
        "touch check: no touch arrived. Is the page open on the iPad (APP_URL), full screen, "
        "with finger mode off?"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start-z", type=float, help="mm, about 5 mm above the glass (measure it)")
    parser.add_argument("--max-travel", type=float, default=DEFAULT_MAX_TRAVEL_MM, help="mm")
    parser.add_argument("--step", type=float, default=DEFAULT_STEP_MM, help="coarse step, mm")
    parser.add_argument("--fine-step", type=float, default=DEFAULT_FINE_STEP_MM, help="mm")
    parser.add_argument("--no-refine", action="store_true", help="skip the fine pass")
    parser.add_argument("--dwell", type=float, default=DEFAULT_DWELL_S, help="s after each step")
    parser.add_argument("--clearance", type=float, default=DEFAULT_CLEARANCE_MM, help="mm")
    parser.add_argument("--floor", type=float, default=GLOBAL_FLOOR_Z, help="global z floor, mm")
    parser.add_argument("--points", nargs="+", metavar="X,Y", help="probe points in mm")
    parser.add_argument("--inset", type=float, default=DEFAULT_INSET_MM, help="corner inset, mm")
    parser.add_argument("--manual", action="store_true", help="paper test: step on Enter")
    parser.add_argument("--no-app", action="store_true", help="--manual only: eyes, no app")
    parser.add_argument("--no-place-check", action="store_true", help="skip the touch-place check")
    parser.add_argument(
        "--place-tolerance", type=float, default=DEFAULT_PLACE_TOLERANCE_MM, help="mm"
    )
    parser.add_argument("--skip-touch-check", action="store_true", help="skip the finger check")
    parser.add_argument("--press", type=float, default=DEFAULT_PRESS_MM, help="mm to recommend")
    parser.add_argument("--stylus", default="Apple Pencil in the pen holder", help="saved note")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--app-url", help="tablet app URL (default APP_URL or 127.0.0.1:5000)")
    parser.add_argument("--yes", action="store_true", help="really move the arm")
    args = parser.parse_args(argv)

    if args.no_app and not args.manual:
        parser.error("--no-app needs --manual: the automatic probe senses contact with the app")
    start_z = args.start_z
    if start_z is None:
        start_z = start_z_from_saved(args.out)
        if start_z is None:
            parser.error(
                "--start-z is required on first use. Hold the unlock button, lower the stylus to "
                "about 5 mm above the glass, release, run `python scripts/dobot_check.py`, use z."
            )
        print(
            f"No --start-z: using {start_z:.2f} (highest contact in {args.out} + 5 mm). Only valid "
            "if neither the stylus nor the tablet has moved since. Watch the first descent."
        )
    try:
        settings = ProbeSettings(
            start_z=start_z,
            max_travel_mm=args.max_travel,
            step_mm=args.step,
            fine_step_mm=args.fine_step,
            refine=not args.no_refine,
            dwell_s=args.dwell,
            clearance_mm=args.clearance,
            global_floor_z=args.floor,
            place_tolerance_mm=args.place_tolerance,
        )
        if not (math.isfinite(args.press) and 0.0 <= args.press <= MAX_PRESS_MM):
            raise ValueError(f"--press {args.press} mm must be in [0, {MAX_PRESS_MM:g}]")
        points = parse_points(args.points) if args.points else default_points(args.inset)
        check_points(points, settings)
        remote = bool(config.get("DOBOT_URL"))
        if not remote:
            low, high = TABLET_Z_RANGE
            if not low <= settings.floor_z <= high:
                raise ValueError(
                    f"probe floor {settings.floor_z:.2f} is outside [{low:g}, {high:g}]: a start "
                    "height this high means the glass is above z = 0, which the driver does not "
                    "accept for DOBOT_TABLET_Z. Check the pen holder / end-effector settings."
                )
            probe_envelope(settings)
    except (ValueError, WorkspaceError) as error:
        print(f"Not moving: {error}")
        return 2

    frame = real_tablet().frame()
    use_app = not args.no_app
    place_check = use_app and not args.no_place_check
    print(f"Mode: {'manual (paper test)' if args.manual else 'automatic'}")
    print(f"Arm: {'Dobot service at ' + str(config.get('DOBOT_URL')) if remote else 'local'}")
    print(
        f"Start z {settings.start_z:.2f}, floor {settings.floor_z:.2f} "
        f"(max travel {settings.max_travel_mm:g} mm), sideways moves at {settings.travel_z:.2f}"
    )
    if not args.manual:
        print(
            f"Steps {settings.step_mm:g} mm, then {settings.fine_step_mm:g} mm from 1 mm above "
            f"the contact; {settings.dwell_s:g} s wait after each step"
            + ("" if settings.refine else " (no fine pass)")
        )
    for i, (x, y) in enumerate(points, start=1):
        print(f"  P{i}: x={x:.1f} y={y:.1f}")
    if place_check:
        print(f"Touches must land within {settings.place_tolerance_mm:g} mm (iPad frame guess).")
    if remote:
        print(
            "Note: the Dobot service applies its own z floor (its DOBOT_TABLET_Z). It must allow "
            f"z down to {settings.floor_z:.2f}, or the probe stops with a workspace error."
        )
    if not args.yes:
        print("Nothing moved. Add --yes to probe (hand on the arm's power switch).")
        return 0

    touches = None
    if use_app:
        client = AppClient(args.app_url)
        touches = AppTouches(client)
        try:
            client.current()
            if not args.skip_touch_check:
                touch_check(touches)
        except (AppError, ProbeAbort) as error:
            print(f"Not moving: {error}")
            return 1

    to_mm = (lambda p: norm_to_mm(frame, p)) if place_check else None
    ask = input if args.manual else None
    prober: TabletProber | None = None
    try:
        with open_arm(settings) as arm:
            print(f"Connected. Pose {tuple(round(v, 1) for v in arm.pose())}")
            prober = TabletProber(arm, touches, settings, to_mm=to_mm, ask=ask)
            contacts = prober.probe_all(points)
    except KeyboardInterrupt:
        print(
            "\nStopped (Ctrl+C): halt and lift requested (check the stylus is clear of the "
            "glass). Nothing saved."
        )
        return 130
    except (ProbeAbort, DobotError, WorkspaceError, AppError, TimeoutError) as error:
        if prober is None:
            print(f"ABORTED before probing (nothing moved): {error}")
        elif prober.lifted_after_abort:
            print(f"ABORTED (stylus lifted to travel height; verify clearance): {error}")
        else:
            print(
                f"ABORTED (lift NOT confirmed — check the stylus is clear of the glass!): {error}"
            )
        return 1

    print("\nContacts:")
    try:
        result = level(contacts)
    except ValueError as error:
        for c in contacts:
            print(f"  P{c.index}: x={c.x:.1f} y={c.y:.1f} z={c.z:.2f}")
        print(f"No plane: {error}")
        return 1
    for c, r in zip(contacts, result.residuals, strict=True):
        place = (
            "" if c.touch_mm is None else f"  touch at ({c.touch_mm[0]:.1f}, {c.touch_mm[1]:.1f})"
        )
        print(f"  P{c.index}: x={c.x:.1f} y={c.y:.1f} z={c.z:.2f} residual {r:+.2f} mm{place}")
    plane = result.plane
    print(
        f"Plane z = {plane.a:.3f} + {plane.b:.5f} x + {plane.c:.5f} y, "
        f"tilt {plane.tilt_deg:.2f} deg"
    )
    print(
        f"Glass at the centre ({result.centre[0]:.1f}, {result.centre[1]:.1f}): "
        f"z = {result.centre_z:.2f}"
    )
    highest = max(c.z for c in contacts)
    if highest - result.centre_z > 0.05:
        print(
            f"Highest contact is {highest - result.centre_z:.2f} mm above the centre: taps there "
            f"press that much deeper than DOBOT_PRESS_MM."
        )
    for warning in result.warnings:
        print(f"WARNING: {warning}")
    mode = "manual" if args.manual else "auto"
    save(args.out, contacts, result, settings, mode, args.stylus, args.press)
    print(f"Saved {args.out}\nSet in .env:")
    for line in env_lines(result, args.press):
        print(f"  {line}")
    print("Then check one tap: python scripts/dobot_check.py --tap 220 0 --yes")
    if any(not math.isfinite(v) for c in contacts for v in c.touch):
        print("(Manual contacts were judged by eye; the plane is as good as those judgements.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

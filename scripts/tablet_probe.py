"""Level the tablet: the Dobot finds the glass height by itself, like a 3D printer's bed probe.

    python scripts/tablet_probe.py --save-anchor               # read-only: record tablet centre
    python scripts/tablet_probe.py --anchor-file               # print the plan; nothing moves
    python scripts/tablet_probe.py --anchor-file --max-travel 6 --yes   # safe first run
    python scripts/tablet_probe.py --start-z -40               # default (220, 0) frame; plan only
    python scripts/tablet_probe.py --start-z -40 --manual --yes         # paper test by hand

--start-z: the stylus a few mm (about 5) ABOVE the glass. Measure it by hand: hold the unlock
button, lower the stylus to about 5 mm above the glass, release, run `python scripts/dobot_check.py`
(or `python scripts/tablet_probe.py --save-anchor` over the tablet centre) and read z. The stylus
never goes more than --max-travel (default 8 mm) below it.

The tablet app (python app/server.py, page open on the iPad, finger mode off) is the contact
sensor: each probe pass starts a trial and the first touch for it means contact. Results go to
results/tablet_level.json; the script prints the .env lines to set. docs/DOBOT.md has the safe
first-use procedure. Ctrl+C requests a halt and lift and closes the port.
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
    DEFAULT_Z_MAX,
    DEFAULT_Z_MIN,
    HARD_Z_MIN_RANGE,
    MAX_PRESS_MM,
    TABLET_Z_RANGE,
    DobotArm,
    DobotError,
    TabletSetup,
    Workspace,
    WorkspaceError,
    dobot_z_min,
)
from benelux_hack.tablet_probe import (  # noqa: E402
    ANCHOR_START_GAP_MM,
    DEFAULT_CLEARANCE_MM,
    DEFAULT_DWELL_S,
    DEFAULT_FINE_STEP_MM,
    DEFAULT_INSET_MM,
    DEFAULT_MAX_TRAVEL_MM,
    DEFAULT_PLACE_TOLERANCE_MM,
    DEFAULT_PRESS_MM,
    DEFAULT_SPAN_MM,
    DEFAULT_STEP_MM,
    Anchor,
    AppTouches,
    ProbeAbort,
    ProbeSettings,
    TabletProber,
    anchor_points,
    check_points,
    env_lines,
    level,
    load_anchor,
    save,
    save_anchor,
    start_z_from_saved,
)

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "results" / "tablet_level.json"
DEFAULT_ANCHOR = Path(__file__).resolve().parents[1] / "results" / "tablet_anchor.json"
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


def parse_xy(text: str, flag: str) -> tuple[float, float]:
    parts = text.split(",")
    if len(parts) != 2:
        raise ValueError(f"{flag}: {text!r} is not X,Y in mm (e.g. 220,0)")
    try:
        x, y = float(parts[0]), float(parts[1])
    except ValueError:
        raise ValueError(f"{flag}: {text!r} is not X,Y in mm (e.g. 220,0)") from None
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"{flag}: {text!r} must be finite numbers in mm")
    return (x, y)


def parse_points(texts: list[str]) -> list[tuple[float, float]]:
    points = []
    for text in texts:
        try:
            points.append(parse_xy(text, "--points"))
        except ValueError as error:
            raise SystemExit(str(error)) from None
    return points


def quote_path(path: Path) -> str:
    """A path for a printed command line: double-quoted (bash, PowerShell, cmd) if it has spaces."""
    text = str(path)
    return f'"{text}"' if any(ch.isspace() for ch in text) else text


def resolve_z_limits(floor_arg: float | None) -> tuple[float, Workspace]:
    """Resolve (global_floor_z, workspace) from DOBOT_Z_MIN and optional --floor."""
    env_z_min = dobot_z_min()
    if floor_arg is None:
        return env_z_min, Workspace(z=(env_z_min, DEFAULT_Z_MAX))
    if not math.isfinite(floor_arg):
        raise ValueError(f"--floor {floor_arg} is not a finite number (mm)")
    if floor_arg < HARD_Z_MIN_RANGE[0]:
        raise ValueError(
            f"--floor {floor_arg:g} mm is below the hard mechanical floor "
            f"{HARD_Z_MIN_RANGE[0]:g} mm"
        )
    ws_z_min = min(env_z_min, floor_arg)
    return floor_arg, Workspace(z=(ws_z_min, DEFAULT_Z_MAX))


def probe_envelope(settings: ProbeSettings) -> TabletSetup:
    """The local arm's own floor and stop-path lift height for this probe.

    Its 'surface' is the probe floor with no press, so the driver itself refuses anything lower,
    and its hover height is the travel height, so Ctrl+C lifts the stylus clear of the glass.
    """
    return TabletSetup(
        surface_z=settings.floor_z,
        press_mm=0.0,
        hover_mm=settings.travel_z - settings.floor_z,
        z_min=settings.workspace.z[0],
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
        workspace=settings.workspace,
        speed=PROBE_SPEED,
        acceleration=PROBE_SPEED,
        tolerance_mm=PROBE_TOLERANCE_MM,
    )


class _ReadOnlyRemoteArm:
    """Pose-only context manager around RemoteDobotArm: never sends POST /stop on exit."""

    def __init__(self, arm) -> None:
        self._arm = arm

    def __enter__(self) -> _ReadOnlyRemoteArm:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def pose(self):
        return self._arm.pose()


def open_arm_readonly():
    """Open the arm without tablet height checks, for read-only pose capture (--save-anchor)."""
    if config.get("DOBOT_URL"):
        try:
            from benelux_hack.remote_dobot import RemoteDobotArm
        except ImportError:
            raise SystemExit(
                "DOBOT_URL is set but this checkout has no remote_dobot.py (PR #46). "
                "Unset DOBOT_URL to use the Dobot on this laptop."
            ) from None
        return _ReadOnlyRemoteArm(RemoteDobotArm.from_config())
    return DobotArm.from_config(tablet=None, workspace=Workspace())


def touch_check(touches: AppTouches) -> None:
    """Prove the app sees touches before the arm relies on it: one finger touch, this trial."""
    try:
        input(
            "On the iPad: tap the page once with a finger (it goes full screen). Then press Enter. "
        )
    except EOFError:
        raise ProbeAbort("touch check cancelled (input closed)") from None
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
    parser.add_argument(
        "--floor",
        type=float,
        default=None,
        help="global z floor, mm (default: DOBOT_Z_MIN or -80; hard min -140)",
    )
    parser.add_argument("--points", nargs="+", metavar="X,Y", help="probe points in mm")
    parser.add_argument("--inset", type=float, default=DEFAULT_INSET_MM, help="corner inset, mm")
    parser.add_argument(
        "--save-anchor",
        action="store_true",
        help="read-only: save current arm pose to --anchor-file and exit",
    )
    parser.add_argument(
        "--anchor",
        metavar="X,Y",
        help="tablet centre in arm mm; probes (ax, ay) and (ax+-span, ay+-span)",
    )
    parser.add_argument(
        "--anchor-file",
        type=Path,
        nargs="?",
        const=DEFAULT_ANCHOR,
        default=None,
        metavar="PATH",
        help=f"anchor JSON path (default with --save-anchor or bare flag: {DEFAULT_ANCHOR})",
    )
    parser.add_argument(
        "--span",
        type=float,
        default=DEFAULT_SPAN_MM,
        help=f"half-width around anchor in mm (default {DEFAULT_SPAN_MM:g})",
    )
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

    if args.save_anchor:
        if args.anchor is not None:
            parser.error("use --save-anchor with optional --anchor-file, not --anchor")
        anchor_path = args.anchor_file or DEFAULT_ANCHOR
        try:
            with open_arm_readonly() as arm:
                pose = arm.pose()
            record = save_anchor(anchor_path, pose)
        except (DobotError, RuntimeError, ValueError, OSError) as error:
            print(f"Could not save anchor: {error}")
            return 1
        print(
            f"Saved anchor to {anchor_path}: x={record['x']:.1f} y={record['y']:.1f} "
            f"z_above_glass={record['z_above_glass']:.1f} mm, r={record['r']:.1f} deg"
        )
        est_start_z = record["z_above_glass"] + ANCHOR_START_GAP_MM
        est_floor_z = est_start_z - 6.0
        try:
            current_z_min = dobot_z_min()
        except ValueError:
            current_z_min = DEFAULT_Z_MIN
        extra = ""
        if est_floor_z < current_z_min:
            suggested_min = max(HARD_Z_MIN_RANGE[0], math.floor(est_floor_z / 5.0) * 5.0 - 5.0)
            print(
                f"Note: z_above_glass={record['z_above_glass']:.1f} mm needs a lower floor than "
                f"{current_z_min:g} mm. Set DOBOT_Z_MIN={suggested_min:g} in .env "
                f"(or pass --floor {suggested_min:g})."
            )
            extra = f" --floor {suggested_min:g}"
        quoted = quote_path(anchor_path)
        print("Next, review the plan (nothing moves), then run with --yes:")
        print(f"  python scripts/tablet_probe.py --anchor-file {quoted} --max-travel 6{extra}")
        print(
            f"  python scripts/tablet_probe.py --anchor-file {quoted} --max-travel 6{extra} --yes"
        )
        return 0

    if args.no_app and not args.manual:
        parser.error("--no-app needs --manual: the automatic probe senses contact with the app")
    if args.anchor is not None and args.anchor_file is not None:
        parser.error("use either --anchor or --anchor-file, not both")

    anchor: Anchor | None = None
    anchor_meta: dict[str, object] | None = None
    try:
        if args.anchor is not None:
            ax, ay = parse_xy(args.anchor, "--anchor")
            anchor = Anchor(x=ax, y=ay)
            anchor_meta = {"x": ax, "y": ay, "source": "cli"}
        elif args.anchor_file is not None:
            anchor = load_anchor(args.anchor_file)
            anchor_meta = {
                "x": anchor.x,
                "y": anchor.y,
                "z_above_glass": anchor.z_above_glass,
                "r": anchor.r,
                "timestamp": anchor.timestamp,
                "file": str(args.anchor_file),
            }
    except ValueError as error:
        print(f"Not moving: {error}")
        return 2

    start_z = args.start_z
    start_z_note: str | None = None
    if start_z is None:
        if anchor is not None and anchor.z_above_glass is not None:
            start_z = anchor.z_above_glass + ANCHOR_START_GAP_MM
            start_z_note = (
                f"No --start-z: using {start_z:.2f} (anchor z_above_glass "
                f"{anchor.z_above_glass:.2f} + {ANCHOR_START_GAP_MM:g} mm from {args.anchor_file})."
            )
        else:
            start_z = start_z_from_saved(args.out)
            if start_z is None:
                parser.error(
                    "--start-z is required on first use. Hold the unlock button, lower the stylus "
                    "to about 5 mm above the glass, release, run `python scripts/dobot_check.py`, "
                    "use z (or save an anchor with `python scripts/tablet_probe.py --save-anchor`)."
                )
            start_z_note = (
                f"No --start-z: using {start_z:.2f} (highest contact in {args.out} + 5 mm). Only "
                "valid if neither the stylus nor the tablet has moved since. Watch the first "
                "descent."
            )

    try:
        if not (math.isfinite(args.press) and 0.0 <= args.press <= MAX_PRESS_MM):
            raise ValueError(f"--press {args.press} mm must be in [0, {MAX_PRESS_MM:g}]")
        global_floor_z, workspace = resolve_z_limits(args.floor)
        settings = ProbeSettings(
            start_z=start_z,
            max_travel_mm=args.max_travel,
            step_mm=args.step,
            fine_step_mm=args.fine_step,
            refine=not args.no_refine,
            dwell_s=args.dwell,
            clearance_mm=args.clearance,
            global_floor_z=global_floor_z,
            place_tolerance_mm=args.place_tolerance,
            workspace=workspace,
        )
        if args.points:
            points = parse_points(args.points)
        elif anchor is not None:
            points = anchor_points(anchor.xy, args.span)
            assert anchor_meta is not None
            anchor_meta["span_mm"] = args.span
        else:
            points = default_points(args.inset)
        check_points(points, settings)
        remote = bool(config.get("DOBOT_URL"))
        if not remote:
            low, high = settings.workspace.z[0], TABLET_Z_RANGE[1]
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

    if start_z_note:
        print(start_z_note)
    frame = (
        real_tablet().frame(centre_mm=anchor.xy) if anchor is not None else real_tablet().frame()
    )
    use_app = not args.no_app
    place_check = use_app and not args.no_place_check
    print(f"Mode: {'manual (paper test)' if args.manual else 'automatic'}")
    print(f"Arm: {'Dobot service at ' + str(config.get('DOBOT_URL')) if remote else 'local'}")
    if anchor is not None:
        src = f" from {args.anchor_file}" if args.anchor_file is not None else ""
        span_note = "" if args.points else f", span {args.span:g} mm"
        print(f"Anchor: ({anchor.x:.1f}, {anchor.y:.1f}) mm{src}{span_note}")
    print(
        f"Start z {settings.start_z:.2f}, floor {settings.floor_z:.2f} "
        f"(max travel {settings.max_travel_mm:g} mm, workspace z_min {settings.workspace.z[0]:g}), "
        f"sideways moves at {settings.travel_z:.2f}"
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
        if anchor is not None:
            print(
                f"Touches must land within {settings.place_tolerance_mm:g} mm "
                f"(iPad frame centred at ({anchor.x:.1f}, {anchor.y:.1f}))."
            )
        else:
            print(
                f"Touches must land within {settings.place_tolerance_mm:g} mm (iPad frame guess)."
            )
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
            "\nStopped (Ctrl+C): halt and lift were requested — check any dobot warnings above "
            "and verify the stylus is clear of the glass before intervening. Nothing saved."
        )
        return 130
    except (ProbeAbort, DobotError, WorkspaceError, AppError, TimeoutError) as error:
        if prober is None:
            print(f"ABORTED before probing (nothing moved): {error}")
        elif prober.lifted_after_abort is True:
            print(
                f"ABORTED (stylus lifted to z={settings.travel_z:.2f} mm; verify clearance before "
                f"intervening): {error}"
            )
        else:
            print(
                "ABORTED (lift NOT confirmed — check any dobot warnings above and verify the "
                f"stylus is clear of the glass before intervening): {error}"
            )
        return 1

    print("\nContacts:")
    try:
        result = level(
            contacts,
            centre=anchor.xy if anchor is not None else None,
            z_min=settings.workspace.z[0],
        )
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
    save(args.out, contacts, result, settings, mode, args.stylus, args.press, anchor=anchor_meta)
    print(f"Saved {args.out}")
    try:
        lines = env_lines(result, args.press, settings.workspace.z[0])
    except ValueError as error:
        print(f"WARNING: {error}")
        return 1
    print("Set in .env:")
    for line in lines:
        print(f"  {line}")
    cx, cy = round(result.centre[0], 1), round(result.centre[1], 1)
    print(f"Then check one tap: python scripts/dobot_check.py --tap {cx:g} {cy:g} --yes")
    if any(not math.isfinite(v) for c in contacts for v in c.touch):
        print("(Manual contacts were judged by eye; the plane is as good as those judgements.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

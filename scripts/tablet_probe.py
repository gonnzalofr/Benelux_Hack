"""Level the tablet: the Dobot finds the glass height by itself, like a 3D printer's bed probe.

    python scripts/tablet_probe.py --save-anchor               # read-only: record tablet centre
    python scripts/tablet_probe.py --anchor-file               # print the plan; nothing moves
    python scripts/tablet_probe.py --anchor-file --max-travel 6 --yes   # safe first run
    python scripts/tablet_probe.py --start-z -40               # default (220, 0) frame; plan only
    python scripts/tablet_probe.py --start-z -40 --manual --yes         # paper test by hand
    python scripts/tablet_probe.py --auto --anchor-file --glass-hint -90 --write-env --yes
                                                               # hands-off, see below

--auto: nobody places the stylus and nobody taps the screen. It needs only a rough glass height
(--glass-hint, or the last results/tablet_level.json): the centre is searched from 6 mm above the
hint to 2.5 mm below it (so a stylus that makes no touch, e.g. an Apple Pencil with an empty
battery, presses at most that far), the corners start above the centre contact, and a corner the
arm cannot reach is skipped (its alarm is cleared) instead of ending the run. --write-env puts the
DOBOT_* lines into .env.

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
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402
from benelux_hack.bench import real_tablet  # noqa: E402
from benelux_hack.bench_app import AppClient, AppError, mm_to_norm, norm_to_mm  # noqa: E402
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
    speed_limits_from_env,
)
from benelux_hack.screen import (  # noqa: E402
    MAX_TARGETS,
    ScreenError,
    default_url,
    get_screen,
    show_calibration_step,
    show_probe_screen,
    try_set_screen,
)
from benelux_hack.tablet_probe import (  # noqa: E402
    ANCHOR_START_GAP_MM,
    AUTO_BELOW_HINT_MM,
    AUTO_START_GAP_MM,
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
    AutoProber,
    Levelling,
    Plane,
    ProbeAbort,
    ProbeSettings,
    TabletProber,
    anchor_points,
    auto_settings,
    check_points,
    env_lines,
    fit_arm_speeds,
    level,
    load_anchor,
    save,
    save_anchor,
    start_z_from_saved,
)

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "results" / "tablet_level.json"
DEFAULT_ANCHOR = Path(__file__).resolve().parents[1] / "results" / "tablet_anchor.json"
# Speeds are the driver's own (real mm/s, benelux_hack.dobot): sideways moves and lifts at its
# defaults (DOBOT_TRAVEL_SPEED, DOBOT_Z_SPEED), and every move down at the speed the probe asks
# for (ProbeSettings.start_speed / step_speed), by the height left above the estimated glass.
PROBE_TOLERANCE_MM = 0.3  # a move has arrived within this (the driver's default 1 mm > one step)
TOUCH_CHECK_S = 30.0
PAGE_FRESH_S = 5.0  # --auto: the tablet page must have reported to the server this recently
AUTO_STEP_MM = 1.0  # --auto coarse step (the plain probe's default is 0.5)
AUTO_DWELL_S = 0.2  # --auto wait per step for the touch to reach the server
DEFAULT_PARK = (250.0, 0.0, 0.0)  # mm: straight ahead of the base at z = 0, the arm's "zero"


def park_pose() -> tuple[float, float, float]:
    """Where the arm rests after a levelling: DOBOT_PARK="X,Y,Z" in .env, else `DEFAULT_PARK`."""
    text = config.get("DOBOT_PARK")
    if not text:
        return DEFAULT_PARK
    try:
        x, y, z = (float(part) for part in text.split(","))
    except ValueError:
        raise ValueError(f"DOBOT_PARK={text!r} is not X,Y,Z in mm (e.g. 250,0,0)") from None
    return (x, y, z)


def park(arm) -> None:
    """After a finished levelling: straight up, then to the rest pose, clear of the tablet.

    The levelling is already measured, so a park that fails only prints why (the stylus is lifted
    to the travel height either way).
    """
    try:
        x, y, z = park_pose()
        now = arm.pose()
        if now.z < z:
            arm.move_to(now.x, now.y, z)  # never sideways below the rest height
        arm.move_to(x, y, z)
        print(f"Parked at ({x:g}, {y:g}, {z:g}).")
    except (DobotError, WorkspaceError, ValueError) as error:
        print(f"Not parked: {error}")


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


def _follow_window(arm):
    """--search: how the local arm's own floor and stop-path lift height follow the search down.

    The driver holds the envelope of the window being searched (`probe_envelope`), so each
    further window hands it the next one. The arm behind DOBOT_URL keeps its service's floor.
    """
    if not isinstance(arm, DobotArm):
        return None

    def follow(envelope: ProbeSettings) -> None:
        arm.tablet = probe_envelope(envelope)

    return follow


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


# App URLs this process switched to the calm "probe" screen; main() puts them back on "app".
_probe_screens: set[str] = set()


def calm_screen(app_url: str | None) -> str:
    """Show the calm height-calibration screen instead of a new object picture for every pass.

    Returns the screen mode the tablet is in afterwards: "probe" (app/API.md: a static screen
    whose touches are recorded like the app's), or "app" when the server or the page on the
    tablet is too old for it, in which case the probe runs on the app screen as it always did.
    """
    base = (app_url or default_url()).rstrip("/")
    _probe_screens.add(base)  # before the switch, so Ctrl+C in the middle of it is undone too
    if show_probe_screen(base):
        return "probe"
    _probe_screens.discard(base)  # show_probe_screen already put the tablet back on "app"
    return "app"


def screen_plan(frame, points, trusted: bool):
    """The probe points as normalised screen spots for the calibration screen, and whether that
    plan is only approximate: (plan or None, approx).

    `trusted` (the place check uses the iPad frame): where `frame` puts them, if all are on the
    screen. Otherwise their nominal layout: the iPad frame guess centred on the points' middle,
    kept on the screen, and flagged approximate. More points than the screen draws: no plan.
    """
    if not points or len(points) > MAX_TARGETS:
        return None, True
    if trusted:
        plan = [mm_to_norm(frame, p) for p in points]
        if all(0.0 <= v <= 1.0 for spot in plan for v in spot):
            return plan, False
    middle = (sum(x for x, _ in points) / len(points), sum(y for _, y in points) / len(points))
    nominal = real_tablet().frame(centre_mm=middle)
    spots = (mm_to_norm(nominal, p) for p in points)
    return [(min(max(x, 0.04), 0.96), min(max(y, 0.04), 0.96)) for x, y in spots], True


def screen_steps(app_url: str | None, frame, points, trusted: bool):
    """`on_point` for the probers: "point k of N" on the calm calibration screen before each
    point, with every point drawn as a numbered target from the start (`screen_plan`). Only a
    picture: `show_calibration_step` never raises."""
    base = (app_url or default_url()).rstrip("/")
    plan, approx = screen_plan(frame, points, trusted)

    def show(index: int, x: float, y: float) -> None:
        show_calibration_step(
            "height", index, len(points), targets=plan, approx=approx, server=base
        )

    return show


def restore_screen() -> None:
    """Back to the app screen after the calibration: on success, abort, error and Ctrl+C."""
    while _probe_screens:
        try_set_screen("app", wait=0, server=_probe_screens.pop())


def page_check(app_url: str | None, mode: str = "app") -> None:
    """The hands-off stand-in for the finger check: the page itself reports it is ready.

    The tablet page tells the server every poll what it shows (GET /api/screen, app/API.md). The
    probe may start only if that report is fresh, in screen mode `mode` ("app", or "probe" after
    `calm_screen`; the other modes drop touches) and not in a browser tab with the address bar
    (touches would land shifted). On the probe screen the page must also say it sends touches.
    """
    base = (app_url or default_url()).rstrip("/")
    try:
        shown = get_screen(base, timeout=5).get("shown") or {}
        at = datetime.fromisoformat(str(shown.get("at")))
        age_s = (datetime.now().astimezone() - at).total_seconds()
    except (ScreenError, OSError, ValueError, TypeError, AttributeError) as error:
        raise ProbeAbort(
            f"page check: no usable /api/screen report from {base} ({error})"
        ) from None
    if age_s > PAGE_FRESH_S:
        raise ProbeAbort(
            f"page check: the tablet page last reported {age_s:.0f} s ago. Open the app page on "
            "the iPad (is it asleep?)."
        )
    if shown.get("mode") != mode or shown.get("display") == "browser":
        raise ProbeAbort(
            f"page check: the tablet shows mode {shown.get('mode')!r}, display "
            f"{shown.get('display')!r}; it must be the {mode} screen, full screen "
            "(python scripts/ipad_screen.py app, then tap the page once)."
        )
    if mode == "probe" and shown.get("touch") is not True:
        raise ProbeAbort(
            "page check: the tablet page does not say it sends touches on the probe screen. "
            "Reload the page on the iPad, tap it once for full screen, and run again."
        )
    print(f"Page check OK: the tablet page is up, full screen, in {mode} mode.")


def saved_glass_z(path: Path) -> float | None:
    """The glass height at the centre from an earlier levelling file, if there is one."""
    try:
        return float(json.loads(path.read_text(encoding="utf-8"))["centre"]["z"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def write_env(path: Path, lines: list[str]) -> None:
    """Set `KEY=value` lines in the .env file: replace a key that is there, append a new one."""
    wanted = dict(line.split("=", 1) for line in lines)
    out = []
    if path.is_file():
        for raw in path.read_text(encoding="utf-8").splitlines():
            key = raw.split("=", 1)[0].strip()
            if "=" in raw and not raw.lstrip().startswith("#") and key in wanted:
                out.append(f"{key}={wanted.pop(key)}")
            else:
                out.append(raw)
    out.extend(f"{key}={value}" for key, value in wanted.items())
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        return search(argv) if "--search" in argv else run(argv)
    finally:
        # run() may have put the tablet on the calm "probe" screen (calm_screen): whatever
        # happened (done, abort, error, Ctrl+C), the tablet goes back to the tap app.
        restore_screen()


def search(argv: list[str]) -> int:
    """--search: like a 3D printer's bed probe, from wherever the stylus hangs now.

    Reads the arm's current height (the stylus must be above the glass, anywhere over the tablet)
    and runs --auto with that as the only thing known: the centre is stepped down from there in
    even steps, with no lift on the way, until the tablet reports the touch; the same run then
    does the corners. It ends at the z floor (DOBOT_Z_MIN / --floor). The tablet's touch is the
    only stop signal on the way down, so use it only with a stylus that is known to register.
    """
    args = [a for a in argv if a != "--search"]
    if "--auto" not in args:
        args.append("--auto")
    if "--yes" not in args:
        print("Search: would start at the arm's current height and step down until a touch.")
        print("Nothing moved. Add --yes to probe (hand on the arm's power switch).")
        return 0
    try:
        with open_arm_readonly() as arm:
            top = arm.pose().z
    except (DobotError, RuntimeError, OSError) as error:
        print(f"Not moving: cannot read the arm's height ({error})")
        return 1
    print(f"\nSearch: stepping down from z={top:.2f}")
    return run(args, search_top=top)


def run(argv: list[str], search_top: float | None = None) -> int:
    """One probe run. `search_top` (from `search()`): the height the stylus hangs at now, the
    start of a search with no glass height known."""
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
    parser.add_argument(
        "--auto",
        action="store_true",
        help="hands-off: find the glass from a rough height (--glass-hint or the last levelling), "
        "skip corners the arm cannot reach; no stylus placing, no finger check",
    )
    parser.add_argument(
        "--search",
        action="store_true",
        help="--auto with no height at all: start at the arm's current height, step down until "
        "the tablet reports the touch (stylus above the glass, somewhere over the tablet)",
    )
    parser.add_argument(
        "--glass-hint",
        type=float,
        help="--auto: rough glass z in mm (default: the last levelling in --out, else the anchor)",
    )
    parser.add_argument(
        "--write-env", action="store_true", help="write the DOBOT_* lines into .env when done"
    )
    parser.add_argument("--yes", action="store_true", help="really move the arm")
    args = parser.parse_args(argv)
    if args.auto and args.manual:
        parser.error("--auto and --manual do not go together")
    if args.auto and args.start_z is not None:
        parser.error("--auto works from --glass-hint, not --start-z")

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
    glass_hint: float | None = None
    if args.auto:
        glass_hint, source = args.glass_hint, "--glass-hint"
        if search_top is not None:
            # Not an estimate: only the number that makes the first window start at `search_top`.
            glass_hint, source = search_top - AUTO_START_GAP_MM, "the arm's current height"
        if glass_hint is None:
            glass_hint, source = saved_glass_z(args.out), f"the last levelling in {args.out}"
        if glass_hint is None and anchor is not None and anchor.z_above_glass is not None:
            glass_hint, source = anchor.z_above_glass, f"the anchor in {args.anchor_file}"
        if glass_hint is None or not math.isfinite(glass_hint):
            parser.error(
                "--auto needs a rough glass height: pass --glass-hint Z (mm; the z that "
                "`python scripts/dobot_check.py` shows with the stylus near the glass)"
            )
        start_z = glass_hint + AUTO_START_GAP_MM
        args.max_travel = AUTO_START_GAP_MM + AUTO_BELOW_HINT_MM
        # Hands-off runs cover more height, so unless asked otherwise they take bigger coarse
        # steps and wait less per step. The fine pass (0.1 mm) still sets the contact height.
        if args.step == DEFAULT_STEP_MM:
            args.step = AUTO_STEP_MM
        if args.dwell == DEFAULT_DWELL_S:
            args.dwell = AUTO_DWELL_S
        start_z_note = (
            f"Auto: glass expected near z={glass_hint:.2f} (from {source}). Centre search from "
            f"{start_z:.2f} down to at most {start_z - args.max_travel:.2f}."
        )
        if search_top is not None:
            start_z_note = (
                f"Search: glass height unknown. Centre search from {start_z:.2f} (the arm's "
                "current height) down to the z floor, in even steps without lifting."
            )
    elif start_z is None:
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
        remote = bool(config.get("DOBOT_URL"))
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
        if not remote:
            # The local arm refuses a descent faster than its own .env speeds: probe within them.
            fitted = fit_arm_speeds(settings, *speed_limits_from_env())
            if fitted != settings:
                print(
                    f"Probe speeds lowered to the arm's: z {fitted.z_speed:g} mm/s, approach "
                    f"{fitted.approach_speed:g} mm/s (DOBOT_Z_SPEED / DOBOT_APPROACH_SPEED)"
                )
            settings = fitted
        if args.points:
            points = parse_points(args.points)
        elif anchor is not None:
            points = anchor_points(anchor.xy, args.span)
            assert anchor_meta is not None
            anchor_meta["span_mm"] = args.span
        else:
            points = default_points(args.inset)
        base_settings = settings
        if glass_hint is not None:
            # The arm's own floor and lift height must cover the corner passes too. Only the
            # centre has to be reachable: --auto skips corners it cannot reach.
            _, settings = auto_settings(base_settings, glass_hint)
            check_points(points[:1], settings)
        else:
            check_points(points, settings)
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
    screen_mode = "app"
    if use_app:
        client = AppClient(args.app_url)
        touches = AppTouches(client)
        try:
            client.current()
            # One calm, static screen for the whole calibration instead of a new object picture
            # for every probe pass. Touches still arrive as trial taps; main() restores "app".
            screen_mode = calm_screen(args.app_url)
            if args.auto:
                # no finger needed: the page says it is up and listening
                page_check(args.app_url, screen_mode)
            elif not args.skip_touch_check:
                touch_check(touches)
        except (AppError, ProbeAbort) as error:
            print(f"Not moving: {error}")
            return 1

    to_mm = (lambda p: norm_to_mm(frame, p)) if place_check else None
    # "Point k of N", with all the points drawn as targets, on the calm screen if it is up.
    on_point = (
        screen_steps(args.app_url, frame, points, place_check) if screen_mode == "probe" else None
    )
    ask = input if args.manual else None
    prober: TabletProber | AutoProber | None = None
    try:
        with open_arm(settings) as arm:
            print(f"Connected. Pose {tuple(round(v, 1) for v in arm.pose())}")
            if glass_hint is not None:
                assert touches is not None
                prober = AutoProber(
                    arm,
                    touches,
                    base_settings,
                    glass_hint,
                    to_mm=to_mm,
                    recover=getattr(arm, "recover", None),
                    search=search_top is not None,
                    rewindow=_follow_window(arm),
                    on_point=on_point,
                )
            else:
                prober = TabletProber(
                    arm, touches, settings, to_mm=to_mm, ask=ask, on_point=on_point
                )
            contacts = prober.probe_all(points)
            park(arm)
    except KeyboardInterrupt:
        print(
            "\nStopped (Ctrl+C): halt and lift were requested — check any dobot warnings above "
            "and verify the stylus is clear of the glass before intervening. Nothing saved."
        )
        return 130
    except (ProbeAbort, DobotError, WorkspaceError, AppError, TimeoutError, ValueError) as error:
        # ValueError: a target or speed the arm refused (nothing was sent for that move).
        if prober is None:
            print(f"ABORTED before probing (nothing moved): {error}")
        elif prober.lifted_after_abort is True:
            last = prober.settings if isinstance(prober, AutoProber) else settings
            print(
                f"ABORTED (stylus lifted to z={last.travel_z:.2f} mm; verify clearance before "
                f"intervening): {error}"
            )
        else:
            print(
                "ABORTED (lift NOT confirmed — check any dobot warnings above and verify the "
                f"stylus is clear of the glass before intervening): {error}"
            )
        return 1

    if isinstance(prober, AutoProber):
        settings = prober.settings  # what the saved file should describe: the corner passes
        for s in prober.skipped:
            print(f"Skipped P{s.index} ({s.x:.1f}, {s.y:.1f}): {s.reason}")
    print("\nContacts:")
    try:
        result = level(
            contacts,
            centre=anchor.xy if anchor is not None else None,
            z_min=settings.workspace.z[0],
        )
    except ValueError as error:
        if not args.auto:
            for c in contacts:
                print(f"  P{c.index}: x={c.x:.1f} y={c.y:.1f} z={c.z:.2f}")
            print(f"No plane: {error}")
            return 1
        # Hands-off run with too few points for a plane: the centre contact alone still gives
        # the glass height. Tilt is then unknown, and the file says so.
        first = contacts[0]
        result = Levelling(
            Plane(first.z, 0.0, 0.0),
            (first.x, first.y),
            first.z,
            [c.z - first.z for c in contacts],
            [
                f"only {len(contacts)} contact(s): no plane ({error}). Using the centre contact "
                "as a flat glass height; tilt is not measured."
            ],
        )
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
    if args.write_env:
        write_env(config.ENV_FILE, lines)
        print(f"Wrote to {config.ENV_FILE}:")
    else:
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

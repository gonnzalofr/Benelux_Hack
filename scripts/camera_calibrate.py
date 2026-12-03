"""Calibrate the C920 cameras against the board on the tablet, then locate a marked object.

The tablet shows the board through the app's one URL: run `python app/server.py`, open
http://LAPTOP-IP:5000/ on the tablet once and tap it for full screen. `focus`, `views` and `pose`
switch it to the board themselves (that writes results/board.json, the board's size) and back to
the tap app at the end; without the app server they warn and use the board already showing
(`python scripts/board_server.py` still works). Then, per camera:

    python scripts/camera_calibrate.py list                # cameras on the Jetson (wendy:N)
    python scripts/camera_calibrate.py focus --cam 1       # pick a fixed focus (+/-), Q quits
    python scripts/camera_calibrate.py views --cam 1       # live; SPACE saves a view, Q quits
    python scripts/camera_calibrate.py intrinsics --cam 1  # lens model from the saved views
    python scripts/camera_calibrate.py pose --cam 1        # where the camera is, tablet flat
    python scripts/camera_calibrate.py locate --cams 1,2   # live 3D position of marker 90

`--cam` is a laptop webcam index (1) or a C920 on the Jetson (wendy:0), see docs/CAMERAS.md.
Use the same --focus (or CAMERA_FOCUS in .env) for every step: focus changes the lens model.
`views`: hold the tablet (board showing) at 10-15 different tilts and distances, including near
the image corners. `pose`: put the tablet back flat where it stays, then run it; repeat whenever
a camera or the tablet moves. Results go to results/cameras/ (gitignored). Nothing moves an arm.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402
from benelux_hack.bench import DEFAULT_FRAME, TabletFrame  # noqa: E402
from benelux_hack.board import (  # noqa: E402
    BoardSpec,
    check_tablet_frame_scale,
    screen_mm_to_arm_mm,
    spec_from_record,
    viewport_problem,
)
from benelux_hack.cameras import (  # noqa: E402
    camera_indices,
    camera_slug,
    default_focus,
    grab,
    normalize_focus,
    open_camera,
    set_focus,
)
from benelux_hack.screen import try_set_screen  # noqa: E402
from benelux_hack.vision import (  # noqa: E402
    OBJECT_MARKER_IDS,
    CameraPose,
    Intrinsics,
    calibrate_intrinsics,
    camera_pose_frames,
    check_image_size,
    detect,
    detect_marker,
    ray_plane,
    screen_mm_to_normalised,
    sharpness,
    triangulate_robust,
)
from benelux_hack.wendy_camera import camera_rows, list_cameras  # noqa: E402

RESULTS = config.REPO_ROOT / "results"
BOARD_FILE = RESULTS / "board.json"
CAMERAS_DIR = RESULTS / "cameras"
WINDOW_WIDTH = 960  # preview size on the laptop screen
QUIT_KEYS = (ord("q"), ord("Q"), 27)
VIEW_RE = re.compile(r"view_(\d+)\.png$")


def load_board() -> dict:
    if not BOARD_FILE.exists():
        raise SystemExit(
            "No results/board.json: open http://LAPTOP-IP:5000/ on the tablet (python "
            "app/server.py), tap it once, then run this again (or use scripts/board_server.py)"
        )
    return json.loads(BOARD_FILE.read_text())


def load_board_spec(args, need_fullscreen: bool) -> tuple[BoardSpec, dict]:
    """The board's validated spec and raw record; pose/locate refuse a non-fullscreen board."""
    record = load_board()
    problem = viewport_problem(record)
    if problem:
        if need_fullscreen and not args.allow_windowed:
            raise SystemExit(f"{problem}. (--allow-windowed overrides this.)")
        print(f"warning: {problem}", file=sys.stderr)
    return spec_from_record(record), record


def load_spec(args, need_fullscreen: bool) -> BoardSpec:
    """The board's spec; pose and locate refuse a board that was not full screen."""
    return load_board_spec(args, need_fullscreen)[0]


# Steps that need the board on the tablet: they switch the app's screen to it and back.
BOARD_STEPS = ("focus", "views", "pose")


def wait_for_board_file(before: float, timeout: float = 3.0) -> None:
    """Wait for the tablet page to write a fresh results/board.json."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if BOARD_FILE.exists() and BOARD_FILE.stat().st_mtime > before:
            return
        time.sleep(0.1)
    print(
        "warning: the tablet did not save results/board.json: tap the page once (full screen) "
        "so it knows it is the tablet; using the board.json already there",
        file=sys.stderr,
    )


def show_board_on_tablet(timeout: float = 3.0) -> bool:
    """Switch the tablet to the board and wait for the page to save results/board.json."""
    before = BOARD_FILE.stat().st_mtime if BOARD_FILE.exists() else 0.0
    if not try_set_screen("board"):
        return False
    wait_for_board_file(before, timeout)
    return True


def resolve_focus(args, intr: Intrinsics | None = None) -> int:
    """Pick focus: explicit --focus, else the camera's saved Intrinsics.focus, else default."""
    if getattr(args, "focus", None) is not None:
        focus = normalize_focus(args.focus)
        if intr is not None and intr.focus is not None and focus != intr.focus:
            print(
                f"warning: --focus {focus} differs from calibrated focus {intr.focus}",
                file=sys.stderr,
            )
        return focus
    if intr is not None and intr.focus is not None:
        return normalize_focus(intr.focus)
    return normalize_focus(default_focus())


def views_dir(cam) -> Path:
    return CAMERAS_DIR / f"cam{camera_slug(cam)}_views"


def intrinsics_path(cam) -> Path:
    return CAMERAS_DIR / f"cam{camera_slug(cam)}_intrinsics.json"


def pose_path(cam) -> Path:
    return CAMERAS_DIR / f"cam{camera_slug(cam)}_pose.json"


def next_view_index(folder: Path) -> int:
    """One more than the highest view_NN.png, so deleting a view never leads to an overwrite."""
    numbers = [int(m.group(1)) for p in folder.glob("view_*.png") if (m := VIEW_RE.match(p.name))]
    return max(numbers, default=-1) + 1


def show(name: str, frame, lines: list[str], points=None, wait: bool = True) -> int:
    """Draw and show a preview; returns the key pressed (Q if the window was closed)."""
    view = frame.copy()
    if points is not None:
        for u, v in np.asarray(points).reshape(-1, 2):
            cv2.circle(view, (int(u), int(v)), 6, (0, 200, 0), 2)
    for k, text in enumerate(lines):
        cv2.putText(view, text, (20, 50 + 45 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 6)
        cv2.putText(view, text, (20, 50 + 45 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 2)
    scale = WINDOW_WIDTH / view.shape[1]
    cv2.imshow(name, cv2.resize(view, None, fx=scale, fy=scale))
    return wait_key([name]) if wait else -1


def wait_key(names: list[str]) -> int:
    key = cv2.waitKey(1) & 0xFF
    if any(cv2.getWindowProperty(n, cv2.WND_PROP_VISIBLE) < 1 for n in names):
        return ord("q")  # a window was closed with its X button
    return key


def board_sharpness(frame, px: np.ndarray) -> float:
    """Sharpness of the board area (whole frame if fewer than 4 corners are seen)."""
    if len(px) >= 4:
        x0, y0 = np.floor(px.min(axis=0)).astype(int)
        x1, y1 = np.ceil(px.max(axis=0)).astype(int)
        frame = frame[max(y0, 0) : y1 + 1, max(x0, 0) : x1 + 1]
    return sharpness(frame)


def parse_focus_values(raw: str) -> list[int]:
    try:
        values = sorted({normalize_focus(int(v)) for v in raw.split(",") if v.strip()})
    except ValueError as error:
        raise SystemExit(f"--values must be comma-separated integers: {error}") from None
    if not values:
        raise SystemExit("--values must contain at least one focus value")
    return values


def _open_cam(cam, focus: int, args):
    allow_af = bool(getattr(args, "allow_autofocus", False))
    if allow_af:
        return open_camera(cam, focus, args.allow_resolution, allow_autofocus=True)
    return open_camera(cam, focus, args.allow_resolution)


def cmd_focus(args, spec: BoardSpec) -> int:
    values = parse_focus_values(args.values)
    cam = camera_indices(args.cam)[0]
    cap = _open_cam(cam, values[0], args)
    name = f"camera {cam} focus"
    try:
        scores = []
        for value in values:  # sweep: let the lens move, then score the board area
            value = set_focus(cap, value)
            for _ in range(10):
                grab(cap)
            frame = grab(cap)
            px, _ = detect(frame, spec)
            scores.append((board_sharpness(frame, px), value))
            show(name, frame, [f"sweep: focus {value}  sharpness {scores[-1][0]:.0f}"], px)
        print("focus  sharpness (board area; higher is sharper)")
        for score, value in scores:
            print(f"{value:5d}  {score:9.0f}")
        focus = max(scores)[1]
        set_focus(cap, focus)
        print(f"Sharpest of the sweep: {focus}. Fine-tune with +/- in the window, Q when done.")
        while True:
            frame = grab(cap)
            px, ids = detect(frame, spec)
            lines = [
                f"focus {focus}  sharpness {board_sharpness(frame, px):.0f}",
                f"corners {len(ids)}   +/- focus, Q done",
            ]
            key = show(name, frame, lines, px)
            if key in (ord("+"), ord("=")):
                focus = set_focus(cap, min(250, focus + 5))
            elif key in (ord("-"), ord("_")):
                focus = set_focus(cap, max(0, focus - 5))
            elif key in QUIT_KEYS:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print(f"Use --focus {focus} (or CAMERA_FOCUS={focus} in .env) for every step of camera {cam}.")
    return 0


def cmd_views(args, spec: BoardSpec, board_record: dict | None = None) -> int:
    cam = camera_indices(args.cam)[0]
    focus = resolve_focus(args)
    out = views_dir(cam)
    out.mkdir(parents=True, exist_ok=True)
    board_copy = out / "board.json"  # the board these views show; intrinsics uses it
    if board_copy.exists() and spec_from_record(json.loads(board_copy.read_text())) != spec:
        raise SystemExit(
            f"The views in {out} show a different board than results/board.json now: "
            "move them away (or restore that board) before adding views"
        )
    record_to_save = dict(board_record) if board_record is not None else load_board()
    record_to_save["camera_focus"] = focus
    index = next_view_index(out)
    saved = 0
    board_written = False
    cap = _open_cam(cam, focus, args)
    try:
        while True:
            frame = grab(cap)
            px, ids = detect(frame, spec)
            lines = [f"corners {len(ids)}", f"saved {saved}  SPACE save, Q quit"]
            key = show(f"camera {cam}", frame, lines, px)
            if key == ord(" ") and len(ids) >= 8:
                if not board_written:
                    board_copy.write_text(json.dumps(record_to_save, indent=2), encoding="utf-8")
                    board_written = True
                cv2.imwrite(str(out / f"view_{index:02d}.png"), frame)
                index += 1
                saved += 1
            elif key in QUIT_KEYS:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print(f"{saved} new views, {len(list(out.glob('view_*.png')))} in {out}")
    return 0


def cmd_intrinsics(args, spec: BoardSpec) -> int:
    cam = camera_indices(args.cam)[0]
    folder = views_dir(cam)
    board_copy = folder / "board.json"
    saved_focus: int | None = None
    if board_copy.exists():
        saved_record = json.loads(board_copy.read_text(encoding="utf-8"))
        spec = spec_from_record(saved_record)  # the board in the views
        if saved_record.get("camera_focus") is not None:
            saved_focus = normalize_focus(int(saved_record["camera_focus"]))
    paths = sorted(folder.glob("view_*.png"))
    if len(paths) < 6:
        raise SystemExit(f"Only {len(paths)} views for camera {cam}: save at least 6 (10-15 best)")
    intr = calibrate_intrinsics([cv2.imread(str(p)) for p in paths], spec)
    if getattr(args, "focus", None) is not None:
        intr.focus = normalize_focus(args.focus)
    elif saved_focus is not None:
        intr.focus = saved_focus
    else:
        intr.focus = normalize_focus(default_focus())
    intr.save(intrinsics_path(cam))
    fx, fy = intr.K[0, 0], intr.K[1, 1]
    print(
        f"camera {cam}: {intr.n_views} of {len(paths)} views used, RMS {intr.rms:.2f} px, "
        f"fx {fx:.0f} fy {fy:.0f}, {intr.image_size[0]}x{intr.image_size[1]}, focus {intr.focus}"
    )
    print("Good if RMS < 0.5 px. Saved", intrinsics_path(cam))
    return 0


def load_intrinsics(cam) -> Intrinsics:
    if not intrinsics_path(cam).exists():
        raise SystemExit(f"No intrinsics for camera {cam}: run `views` and `intrinsics` first")
    return Intrinsics.load(intrinsics_path(cam))


def load_pose(cam) -> CameraPose:
    if not pose_path(cam).exists():
        raise SystemExit(f"No pose for camera {cam}: run `pose --cam {cam}` first")
    return CameraPose.load(pose_path(cam))


def cmd_pose(args, spec: BoardSpec) -> int:
    if args.frames < 1:
        raise SystemExit("--frames must be at least 1")
    cam = camera_indices(args.cam)[0]
    intr = load_intrinsics(cam)
    cap = _open_cam(cam, resolve_focus(args, intr), args)
    try:
        frames = [grab(cap) for _ in range(args.frames)]
    finally:
        cap.release()
    CAMERAS_DIR.mkdir(parents=True, exist_ok=True)
    last = CAMERAS_DIR / f"cam{camera_slug(cam)}_pose.png"
    cv2.imwrite(str(last), frames[-1])  # to look at if it fails
    try:
        pose, spread, used = camera_pose_frames(frames, intr, spec)
    except ValueError as error:
        raise SystemExit(f"camera {cam}: {error} (last frame in results/cameras/)") from None
    x, y, z = pose.center
    print(
        f"camera {cam} at x {x:.0f} y {y:.0f} z {z:.0f} mm (screen frame), reprojection "
        f"{pose.rms:.2f} px over {pose.n_points} corners, {used}/{len(frames)} frames, "
        f"single frames within {spread:.1f} mm"
    )
    if pose.rms > args.max_rms:
        raise SystemExit(
            f"Not saved: reprojection {pose.rms:.2f} px > {args.max_rms} px. Check focus, glare "
            "and that the intrinsics were made at this focus (--max-rms to override)."
        )
    if spread > 2.0:
        print("warning: single-frame poses spread over 2 mm: noisy image or something moved")
    pose.save(pose_path(cam))
    print("Saved", pose_path(cam))
    return 0


def load_arm_bridge(spec: BoardSpec) -> TabletFrame | None:
    """The tap bench's last real 4-corner fit, if any, after a scale sanity check."""
    if not DEFAULT_FRAME.exists():
        return None
    try:
        frame = TabletFrame.load(DEFAULT_FRAME)
        check_tablet_frame_scale(spec, frame)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"warning: {DEFAULT_FRAME.name}: {error}", file=sys.stderr)
        return None
    return frame


def cmd_locate(args, spec: BoardSpec) -> int:
    cams = camera_indices(args.cams)
    models = [(load_intrinsics(c), load_pose(c)) for c in cams]
    arm = load_arm_bridge(spec)
    surface_z = config.get("DOBOT_TABLET_Z")
    names = [f"camera {c}" for c in cams]
    caps = []
    try:
        for c, (intr, _) in zip(cams, models, strict=True):
            caps.append(_open_cam(c, resolve_focus(args, intr), args))
        for c, cap, (intr, _) in zip(cams, caps, models, strict=True):
            try:
                check_image_size(grab(cap), intr.image_size)
            except ValueError as error:
                raise SystemExit(f"camera {c}: {error}") from None
        while True:
            frames = [grab(cap) for cap in caps]
            seen = [detect_marker(f, args.marker) for f in frames]
            hits = [(*m, px) for m, px in zip(models, seen, strict=True) if px is not None]
            try:
                if len(hits) >= 2:
                    result = triangulate_robust(hits, args.max_reproj)
                    xyz = result.xyz
                    how = (
                        f"{len(result.used)} of {len(hits)} cameras, "
                        f"reprojection {result.reproj_px.max():.1f} px"
                    )
                elif hits:
                    xyz = ray_plane(*hits[0], z=-args.height)
                    how = f"1 camera, assumed {args.height:g} mm tall"
                else:
                    xyz, how = None, "marker not seen"
            except ValueError as error:
                xyz, how = None, f"no position: {error}"
            lines = [how]
            if xyz is not None:
                nx, ny = screen_mm_to_normalised(spec, xyz[0], xyz[1])
                lines += [
                    f"x {xyz[0]:.1f}  y {xyz[1]:.1f}  z {xyz[2]:.1f} mm",
                    f"tablet {nx:.3f}, {ny:.3f}",
                ]
                if arm is not None:
                    ax, ay = screen_mm_to_arm_mm(spec, arm, xyz[0], xyz[1])
                    az = f"  z {float(surface_z) - xyz[2]:.1f}" if surface_z else ""
                    lines.append(f"arm x {ax:.1f}  y {ay:.1f}{az} mm")
            for name, f, px in zip(names, frames, seen, strict=True):
                show(name, f, lines, px, wait=False)
            if wait_key(names) in QUIT_KEYS:
                break
    finally:
        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()
    return 0


def cmd_list(args) -> int:
    """The Jetson's cameras (WENDY_DEVICE) and the --cam spec for each."""
    cameras = list_cameras(args.device)
    if not cameras:
        print("No cameras on the Jetson: plug the C920s into its USB ports, then run this again")
        return 1
    print(f"{'--cam':<10} {'or, surviving re-plugging':<62} camera")
    for spec, stable, name in camera_rows(cameras):
        print(f"{spec:<10} {stable:<62} {name}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("list", "focus", "views", "intrinsics", "pose", "locate"))
    parser.add_argument("--cam", help="camera for focus/views/intrinsics/pose: 1 or wendy:0")
    parser.add_argument("--cams", help="cameras for locate, e.g. 1,2 or wendy:0,wendy:1")
    parser.add_argument("--device", help="list: Jetson host (default WENDY_DEVICE)")
    parser.add_argument(
        "--focus",
        type=int,
        default=None,
        help="fixed C920 focus, 0-250 (default: saved per-camera focus, else CAMERA_FOCUS)",
    )
    parser.add_argument(
        "--values", default="20,30,40,50,60,70,80,100", help="focus: values to sweep"
    )
    parser.add_argument(
        "--marker", type=int, default=OBJECT_MARKER_IDS[0], help="ArUco id on the object (90-99)"
    )
    parser.add_argument("--height", type=float, default=0.0, help="object height for 1 camera, mm")
    parser.add_argument("--frames", type=int, default=10, help="pose: frames to average")
    parser.add_argument("--max-rms", type=float, default=0.5, help="pose: refuse above this, px")
    parser.add_argument(
        "--max-reproj", type=float, default=10.0, help="locate: max camera disagreement, px"
    )
    parser.add_argument(
        "--allow-resolution", action="store_true", help="accept a camera that is not 1920x1080"
    )
    parser.add_argument(
        "--allow-autofocus",
        action="store_true",
        help="accept a camera whose driver still reports autofocus enabled",
    )
    parser.add_argument(
        "--allow-windowed", action="store_true", help="accept a board that was not full screen"
    )
    args = parser.parse_args()
    if args.step == "list":
        return cmd_list(args)
    if args.step == "focus":
        parse_focus_values(args.values)
    if args.step == "pose" and args.frames < 1:
        raise SystemExit("--frames must be at least 1")
    switched = False
    try:
        if args.step in BOARD_STEPS:
            before = BOARD_FILE.stat().st_mtime if BOARD_FILE.exists() else 0.0
            switched = try_set_screen("board")
            if switched:
                wait_for_board_file(before)
        spec, record = load_board_spec(args, need_fullscreen=args.step in ("pose", "locate"))
        if args.step == "views":
            return cmd_views(args, spec, board_record=record)
        steps = {
            "focus": cmd_focus,
            "intrinsics": cmd_intrinsics,
            "pose": cmd_pose,
            "locate": cmd_locate,
        }
        return steps[args.step](args, spec)
    finally:
        if switched:
            try_set_screen("app", wait=0)


if __name__ == "__main__":
    sys.exit(main())

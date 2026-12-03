"""Calibrate the C920 cameras against the board on the tablet, then locate a marked object.

Show the board on the tablet first: `python scripts/board_server.py`, open it on the tablet, tap
for full screen (that writes results/board.json, the board's size). Then, per camera:

    python scripts/camera_calibrate.py views --cam 1       # live; SPACE saves a view, Q quits
    python scripts/camera_calibrate.py intrinsics --cam 1  # lens model from the saved views
    python scripts/camera_calibrate.py pose --cam 1        # where the camera is, tablet flat
    python scripts/camera_calibrate.py locate --cams 1,2   # live 3D position of marker 90

`views`: hold the tablet (board showing) at 10-15 different tilts and distances, including near
the image corners. `pose`: put the tablet back flat where it stays, then run it; repeat whenever
a camera or the tablet moves. Results go to results/cameras/ (gitignored). Nothing moves an arm.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402
from benelux_hack.board import BoardSpec  # noqa: E402
from benelux_hack.cameras import camera_indices, grab, open_camera  # noqa: E402
from benelux_hack.vision import (  # noqa: E402
    OBJECT_MARKER_IDS,
    CameraPose,
    Intrinsics,
    calibrate_intrinsics,
    camera_pose,
    detect,
    detect_marker,
    ray_plane,
    screen_mm_to_normalised,
    triangulate,
)

RESULTS = config.REPO_ROOT / "results"
BOARD_FILE = RESULTS / "board.json"
CAMERAS_DIR = RESULTS / "cameras"
WINDOW_WIDTH = 960  # preview size on the laptop screen


def load_spec() -> BoardSpec:
    if not BOARD_FILE.exists():
        raise SystemExit(
            "No results/board.json: run scripts/board_server.py and open it on the tablet first"
        )
    data = json.loads(BOARD_FILE.read_text())
    return BoardSpec(tuple(data["screen_px"]), data["mm_per_px"])


def views_dir(cam: int) -> Path:
    return CAMERAS_DIR / f"cam{cam}_views"


def intrinsics_path(cam: int) -> Path:
    return CAMERAS_DIR / f"cam{cam}_intrinsics.json"


def pose_path(cam: int) -> Path:
    return CAMERAS_DIR / f"cam{cam}_pose.json"


def show(name: str, frame, lines: list[str], points=None) -> int:
    view = frame.copy()
    if points is not None:
        for u, v in np.asarray(points).reshape(-1, 2):
            cv2.circle(view, (int(u), int(v)), 6, (0, 200, 0), 2)
    for k, text in enumerate(lines):
        cv2.putText(view, text, (20, 50 + 45 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 6)
        cv2.putText(view, text, (20, 50 + 45 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 2)
    scale = WINDOW_WIDTH / view.shape[1]
    cv2.imshow(name, cv2.resize(view, None, fx=scale, fy=scale))
    return cv2.waitKey(1) & 0xFF


def cmd_views(args, spec: BoardSpec) -> int:
    cam = camera_indices(args.cam)[0]
    out = views_dir(cam)
    out.mkdir(parents=True, exist_ok=True)
    saved = len(list(out.glob("*.png")))
    cap = open_camera(cam, args.focus)
    try:
        while True:
            frame = grab(cap)
            px, ids = detect(frame, spec)
            n = 0 if ids is None else len(ids)
            key = show(
                f"camera {cam}", frame, [f"corners {n}", f"saved {saved}  SPACE save, Q quit"], px
            )
            if key == ord(" ") and n >= 8:
                cv2.imwrite(str(out / f"view_{saved:02d}.png"), frame)
                saved += 1
            elif key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print(f"{saved} views in {out}")
    return 0


def cmd_intrinsics(args, spec: BoardSpec) -> int:
    cam = camera_indices(args.cam)[0]
    images = [cv2.imread(str(p)) for p in sorted(views_dir(cam).glob("*.png"))]
    if len(images) < 6:
        raise SystemExit(f"Only {len(images)} views for camera {cam}: save at least 6 (10-15 best)")
    intr = calibrate_intrinsics(images, spec)
    intr.save(intrinsics_path(cam))
    fx, fy = intr.K[0, 0], intr.K[1, 1]
    print(f"camera {cam}: {len(images)} views, RMS {intr.rms:.2f} px, fx {fx:.0f} fy {fy:.0f}")
    print("Good if RMS < 0.5 px. Saved", intrinsics_path(cam))
    return 0


def cmd_pose(args, spec: BoardSpec) -> int:
    cam = camera_indices(args.cam)[0]
    intr = Intrinsics.load(intrinsics_path(cam))
    cap = open_camera(cam, args.focus)
    try:
        frames = [grab(cap) for _ in range(10)]
    finally:
        cap.release()
    pose = camera_pose(frames[-1], intr, spec)
    pose.save(pose_path(cam))
    x, y, z = pose.center
    print(
        f"camera {cam} at x {x:.0f} y {y:.0f} z {z:.0f} mm (screen frame), "
        f"reprojection {pose.rms:.2f} px over {pose.n_points} corners"
    )
    print("Good if under 0.5 px. Saved", pose_path(cam))
    return 0


def cmd_locate(args, spec: BoardSpec) -> int:
    cams = camera_indices(args.cams)
    models = [(Intrinsics.load(intrinsics_path(c)), CameraPose.load(pose_path(c))) for c in cams]
    caps = [open_camera(c, args.focus) for c in cams]
    try:
        while True:
            frames = [grab(cap) for cap in caps]
            seen = [(m, detect_marker(f, args.marker)) for m, f in zip(models, frames, strict=True)]
            hits = [(intr, pose, px) for (intr, pose), px in seen if px is not None]
            if len(hits) >= 2:
                xyz = triangulate(hits)
                how = f"{len(hits)} cameras"
            elif hits:
                xyz = ray_plane(*hits[0], z=-args.height)
                how = f"1 camera, assumed {args.height:g} mm tall"
            else:
                xyz, how = None, "marker not seen"
            lines = [how]
            if xyz is not None:
                nx, ny = screen_mm_to_normalised(spec, xyz[0], xyz[1])
                lines += [
                    f"x {xyz[0]:.1f}  y {xyz[1]:.1f}  z {xyz[2]:.1f} mm",
                    f"tablet {nx:.3f}, {ny:.3f}",
                ]
            keys = [show(f"camera {c}", f, lines) for c, f in zip(cams, frames, strict=True)]
            if any(k in (ord("q"), 27) for k in keys):
                break
    finally:
        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("views", "intrinsics", "pose", "locate"))
    parser.add_argument("--cam", help="camera index for views/intrinsics/pose (or CAMERAS)")
    parser.add_argument("--cams", help="camera indices for locate, e.g. 1,2 (or CAMERAS)")
    parser.add_argument("--focus", type=int, default=20, help="fixed C920 focus (0-255)")
    parser.add_argument(
        "--marker", type=int, default=OBJECT_MARKER_IDS[0], help="ArUco id on the object (90-99)"
    )
    parser.add_argument("--height", type=float, default=0.0, help="object height for 1 camera, mm")
    args = parser.parse_args()
    spec = load_spec()
    steps = {
        "views": cmd_views,
        "intrinsics": cmd_intrinsics,
        "pose": cmd_pose,
        "locate": cmd_locate,
    }
    return steps[args.step](args, spec)


if __name__ == "__main__":
    sys.exit(main())

"""Look at the tablet through a camera. Read-only: opens the camera, nothing moves.

Detects the four corner markers the tablet page draws when opened as `/?markers=1`, prints the
homography and reprojection error, and saves (or shows) the frame with markers drawn next to the
rectified screen (docs/CAMERA.md).

    python scripts/camera_check.py --cam 1 --save out.png             # headless
    python scripts/camera_check.py --image frame.png --save out.png   # use a saved frame

The camera comes from --cam or the first entry of CAMERAS in .env, opened like every other camera
script (benelux_hack.cameras: fixed focus CAMERA_FOCUS, 1080p, `wendy:0` for a Jetson camera).
`python scripts/camera_calibrate.py list` shows which cameras there are. The marker layout must
match the page: same --screen size, --marker-frac and --margin-frac.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benelux_hack import cameras  # noqa: E402
from benelux_hack import screen_camera as sc  # noqa: E402


def grab_frame(cam: str | None) -> np.ndarray:
    """One frame from the camera given by --cam (else CAMERAS), opened by benelux_hack.cameras."""
    camera = cameras.camera_indices(cam)[0]
    # Any resolution and autofocus are fine: this only looks for markers, it calibrates nothing.
    cap = cameras.open_camera(
        camera, cameras.default_focus(), allow_resolution=True, allow_autofocus=True
    )
    try:
        return cameras.grab(cap)
    finally:
        cap.release()


def annotate(frame: np.ndarray, detected: dict[int, np.ndarray]) -> np.ndarray:
    out = frame.copy()
    for marker_id, quad in detected.items():
        pts = quad.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, (0, 255, 0), 2)
        origin = (int(pts[0, 0, 0]), int(pts[0, 0, 1]))
        cv2.putText(out, str(marker_id), origin, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    return out


def side_by_side(left: np.ndarray, right: np.ndarray, height: int = 720) -> np.ndarray:
    def fit(img: np.ndarray) -> np.ndarray:
        return cv2.resize(img, (round(img.shape[1] * height / img.shape[0]), height))

    return np.hstack([fit(left), fit(right)])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cam", help="camera, e.g. 1 or wendy:0 (default: first of CAMERAS in .env)")
    ap.add_argument("--image", help="use this image instead of a camera")
    ap.add_argument("--save", help="write the annotated frame + rectified screen to this PNG")
    ap.add_argument("--show", action="store_true", help="also open a window (needs GUI opencv)")
    ap.add_argument("--screen", nargs=2, type=int, default=(1280, 800), metavar=("W", "H"))
    ap.add_argument("--marker-frac", type=float, default=0.2)
    ap.add_argument("--margin-frac", type=float, default=0.0)
    args = ap.parse_args(argv)

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"Cannot read {args.image}")
            return 1
    else:
        frame = grab_frame(args.cam)
    print("frame size:", frame.shape[1], "x", frame.shape[0])

    screen_w, screen_h = args.screen
    layout = sc.marker_layout(screen_w, screen_h, args.marker_frac, args.margin_frac)
    detected = sc.detect_markers(frame)
    print("markers found:", sorted(detected) or "none")
    fit = sc.estimate_homography(detected, layout)
    shown = annotate(frame, detected)

    if fit is None:
        print("Not enough markers (need 2+). Is the iPad in view with ?markers=1 open?")
    else:
        homography, rms, used = fit
        np.set_printoptions(precision=5, suppress=True)
        print(f"homography camera px -> screen px ({used} markers):\n{homography}")
        print(f"reprojection error: {rms:.2f} screen px RMS")
        corners = sc.screen_to_camera(homography, sc.screen_corners(screen_w, screen_h))
        cv2.polylines(shown, [corners.astype(np.int32).reshape(-1, 1, 2)], True, (255, 0, 0), 2)
        rect = sc.rectify_screen(frame, homography, screen_w, screen_h)
        shown = side_by_side(shown, rect)

    if args.save:
        if not cv2.imwrite(args.save, shown):
            print(f"Could not write {args.save} (does the folder exist?)")
            return 1
        print("saved", args.save)
    if args.show:
        cv2.imshow("camera_check", shown)
        cv2.waitKey(0)
    return 0 if fit else 2


if __name__ == "__main__":
    raise SystemExit(main())

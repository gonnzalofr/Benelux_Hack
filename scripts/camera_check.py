"""Look at the tablet through a camera. Read-only: opens the camera, nothing moves.

Detects the four corner markers, prints the homography and reprojection error, and saves (or
shows) the frame with markers drawn next to the rectified screen.

    python scripts/camera_check.py --list                            # which indices open
    python scripts/camera_check.py --camera 1 --save out.png         # headless
    python scripts/camera_check.py --image frame.png --save out.png  # use a saved frame

The camera comes from --camera or CAMERA_INDEX in .env. The marker layout must match the page
(?markers=1): same --screen size, --marker-frac and --margin-frac.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benelux_hack import screen_camera as sc  # noqa: E402


def list_cameras(max_index: int = 6) -> None:
    for index in range(max_index):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, frame = cap.read()
            shape = frame.shape[1::-1] if ok else "no frame"
            print(f"index {index}: opens, frame {shape}")
        cap.release()


def grab_frame(source: int | str, width: int, height: int) -> np.ndarray:
    cap = sc.open_camera(source, width, height)
    try:
        ok, frame = False, None
        for _ in range(15):  # let auto exposure settle
            ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Camera opened but gave no frame.")
        return frame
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--camera", help="camera index or device (default: CAMERA_INDEX from .env)")
    ap.add_argument("--image", help="use this image instead of a camera")
    ap.add_argument("--list", action="store_true", help="list camera indices that open, then exit")
    ap.add_argument("--save", help="write the annotated frame + rectified screen to this PNG")
    ap.add_argument("--show", action="store_true", help="also open a window (needs GUI opencv)")
    ap.add_argument("--screen", nargs=2, type=int, default=(1280, 800), metavar=("W", "H"))
    ap.add_argument("--marker-frac", type=float, default=0.2)
    ap.add_argument("--margin-frac", type=float, default=0.0)
    ap.add_argument("--resolution", nargs=2, type=int, default=(1920, 1080), metavar=("W", "H"))
    args = ap.parse_args()

    if args.list:
        list_cameras()
        return 0

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"Cannot read {args.image}")
            return 1
    else:
        frame = grab_frame(sc.camera_source(args.camera), *args.resolution)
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
        cv2.imwrite(args.save, shown)
        print("saved", args.save)
    if args.show:
        cv2.imshow("camera_check", shown)
        cv2.waitKey(0)
    return 0 if fit else 2


if __name__ == "__main__":
    raise SystemExit(main())

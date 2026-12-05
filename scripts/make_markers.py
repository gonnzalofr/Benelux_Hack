"""Write the four corner marker PNGs the tablet page shows (app/static/markers/m0..m3.png).

The page draws them only when opened as `/?markers=1` (docs/CAMERA.md). The PNGs are generated,
not committed (gitignored). Run once per clone (needs OpenCV):
    python scripts/make_markers.py
"""

import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from benelux_hack import screen_camera  # noqa: E402

OUT_DIR = REPO_ROOT / "app" / "static" / "markers"
SIZE_PX = 400  # padded square; the page scales it, so this only sets sharpness


def main(out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for marker_id in screen_camera.CORNER_IDS:
        path = out_dir / f"m{marker_id}.png"
        if not cv2.imwrite(str(path), screen_camera.make_marker_image(marker_id, SIZE_PX)):
            raise SystemExit(f"Could not write {path}")
        print("wrote", path)


if __name__ == "__main__":
    main()

"""Write the four corner marker PNGs the tablet page shows (app/static/markers/m0..m3.png).

The PNGs are generated, not committed (gitignored). Run once per clone:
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for marker_id in screen_camera.CORNER_IDS:
        path = OUT_DIR / f"m{marker_id}.png"
        cv2.imwrite(str(path), screen_camera.make_marker_image(marker_id, SIZE_PX))
        print("wrote", path.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()

"""Download the official SO-101 MuJoCo model (MuJoCo Menagerie, Apache-2.0) into third_party/.

The model is ~19 MB of meshes, so it stays out of git (third_party/ is gitignored).
Usage: python scripts/fetch_sim_assets.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/google-deepmind/mujoco_menagerie.git"
FOLDER = "robotstudio_so101"
DEST = Path(__file__).resolve().parents[1] / "third_party" / "mujoco_menagerie"


def main() -> int:
    if (DEST / FOLDER / "so101.xml").exists():
        print(f"Already there: {DEST / FOLDER}")
        return 0
    DEST.parent.mkdir(parents=True, exist_ok=True)
    clone = ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, str(DEST)]
    subprocess.run(clone, check=True)
    subprocess.run(["git", "-C", str(DEST), "sparse-checkout", "set", FOLDER], check=True)
    print(f"SO-101 model ready in {DEST / FOLDER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Copy the Dobot driver from src/benelux_hack into this app's build context, before `wendy run`.

    python jetson/dobot_service/sync_driver.py

Wendy builds the image from this folder only (a build context cannot reach `../..`), so the driver
is copied into `vendor/benelux_hack/` (gitignored). src/ stays the one source of truth.
"""

from __future__ import annotations

import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "src" / "benelux_hack"
TARGET = HERE / "vendor" / "benelux_hack"
FILES = ("__init__.py", "config.py", "dobot.py")  # all that app.py imports


def main() -> None:
    if TARGET.exists():
        shutil.rmtree(TARGET)
    TARGET.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(SOURCE / name, TARGET / name)
    print(f"Copied {', '.join(FILES)} to {TARGET}")


if __name__ == "__main__":
    main()

"""Copy the Dobot driver from src/benelux_hack into this app's build context, before `wendy run`.

    python jetson/dobot_service/sync_driver.py
    python jetson/dobot_service/sync_driver.py --check

Wendy builds the image from this folder only (a build context cannot reach `../..`), so the driver
is copied into `vendor/benelux_hack/` (gitignored). src/ stays the one source of truth.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "src" / "benelux_hack"
TARGET = HERE / "vendor" / "benelux_hack"
FILES = ("__init__.py", "config.py", "dobot.py")  # all that app.py imports


def sync(source: Path = SOURCE, target: Path = TARGET) -> list[Path]:
    """Copy `FILES` from `source` into `target`, replacing any previous vendored copy."""
    missing = [name for name in FILES if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing driver file(s) in {source}: {', '.join(missing)}")
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    copied: list[Path] = []
    for name in FILES:
        dest = target / name
        shutil.copy2(source / name, dest)
        copied.append(dest)
    return copied


def check_parity(source: Path = SOURCE, target: Path = TARGET) -> list[str]:
    """Return file names in `FILES` that are missing or differ from `source`."""
    drifted: list[str] = []
    for name in FILES:
        src = source / name
        dst = target / name
        if not src.is_file() or not dst.is_file() or src.read_bytes() != dst.read_bytes():
            drifted.append(name)
    return drifted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify vendor/ matches src/benelux_hack without modifying files",
    )
    args = parser.parse_args(argv)
    if args.check:
        drifted = check_parity()
        if drifted:
            names = ", ".join(drifted)
            print(
                f"Out of sync ({names}): run `python jetson/dobot_service/sync_driver.py`",
                file=sys.stderr,
            )
            return 1
        print(f"In sync: {', '.join(FILES)}")
        return 0
    sync()
    print(f"Copied {', '.join(FILES)} to {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

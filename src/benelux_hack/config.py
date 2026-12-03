"""Machine-specific settings (serial ports, device hosts) from env vars or the repo's .env file.

Nothing machine-specific is hard-coded: each laptop keeps its own values in `.env`
(gitignored, see `.env.example`). Real environment variables win over `.env`.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = REPO_ROOT / ".env"


def load_env(path: Path = ENV_FILE) -> None:
    """Copy `KEY=VALUE` lines from `path` into `os.environ`, without overriding set values."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip("'\"")
        if value and not os.environ.get(key.strip()):
            os.environ[key.strip()] = value


def get(name: str, path: Path = ENV_FILE) -> str | None:
    """Return the setting `name`, or None when it is unset or empty."""
    load_env(path)
    return os.environ.get(name, "").strip() or None


def require(name: str, hint: str = "", path: Path = ENV_FILE) -> str:
    """Return the setting `name`, or stop with a message that says how to set it."""
    value = get(name, path)
    if value is None:
        raise RuntimeError(f"{name} is not set. Add `{name}=...` to .env (see .env.example) {hint}")
    return value

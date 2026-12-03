"""Check this laptop is ready for the hackathon. Read-only: nothing moves, nothing is installed.

    python scripts/doctor.py

FAIL means fix it before working on the arms; WARN is fine until that piece is plugged in.
"""

import importlib.metadata
import shutil
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402

WENDY_AGENT_PORT = 50051
failures = 0


def report(level: str, message: str) -> None:
    global failures
    failures += level == "FAIL"
    print(f"{level:<4}  {message}")


def check_python_tools() -> None:
    version = ".".join(map(str, sys.version_info[:3]))
    report("OK" if sys.version_info >= (3, 12) else "FAIL", f"Python {version} (needs 3.12+)")
    try:
        report("OK", f"lerobot {importlib.metadata.version('lerobot')}")
    except importlib.metadata.PackageNotFoundError:
        report("FAIL", 'lerobot not installed: pip install "lerobot[feetech,core_scripts]"')
    has_ffmpeg = shutil.which("ffmpeg")
    report("OK" if has_ffmpeg else "FAIL", "ffmpeg on PATH" if has_ffmpeg else "ffmpeg missing")
    try:
        report("OK", f"PyAV {importlib.metadata.version('av')} (Jetson cameras, low latency)")
    except importlib.metadata.PackageNotFoundError:
        report("WARN", "PyAV missing: pip install av (Jetson cameras lag ~0.2 s more without)")
    try:
        from huggingface_hub import get_token

        logged_in = get_token() is not None
    except ImportError:
        logged_in = False
    report("OK" if logged_in else "FAIL", "HF token found" if logged_in else "run hf auth login")


def check_arm_ports() -> None:
    try:
        from serial.tools import list_ports
    except ImportError:
        report("WARN", "pyserial missing, cannot list ports (it comes with lerobot[feetech])")
        return
    present = {port.device: port.description for port in list_ports.comports()}
    listing = ", ".join(f"{dev} ({desc})" for dev, desc in sorted(present.items())) or "none"
    report("OK", f"serial ports: {listing}")
    for name in ("ROBOT_FOLLOWER_PORT", "ROBOT_LEADER_PORT"):
        port = config.get(name)
        if port is None:
            report("WARN", f"{name} not set: plug the arm in, run lerobot-find-port, add to .env")
        elif port in present:
            report("OK", f"{name}={port} is connected")
        else:
            report("FAIL", f"{name}={port} is not connected (unplugged, or the port changed)")


def check_jetson() -> None:
    host = config.get("WENDY_DEVICE")
    if host is None:
        report("WARN", "WENDY_DEVICE not set: run `wendy discover`, add the hostname to .env")
        return
    if not shutil.which("wendy"):
        report("WARN", "wendy CLI not installed (only needed to deploy to the Jetson)")
    try:
        with socket.create_connection((host, WENDY_AGENT_PORT), timeout=3):
            report("OK", f"Jetson agent reachable at {host}")
    except OSError as error:
        report("WARN", f"Jetson {host} not reachable ({error}): check its USB cable")


if __name__ == "__main__":
    check_python_tools()
    check_arm_ports()
    check_jetson()
    print("\nAll required checks passed." if not failures else f"\n{failures} check(s) failed.")
    sys.exit(1 if failures else 0)

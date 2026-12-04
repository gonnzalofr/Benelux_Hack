"""Check this laptop is ready for the Friday demo (Dobot / iPad / cameras / Jetson / model / VLM).

Read-only: nothing moves, no serial port is opened, nothing is installed.

    python scripts/doctor.py           # Friday Dobot / iPad / cameras / Jetson / model / VLM stack
    python scripts/doctor.py --so101   # also require SO-101 tools and ports

Each problem prints its likely cause and the exact fix (the `.env` line, command or cable to check).

FAIL means fix it before running on hardware; WARN is fine until that piece is started or plugged
in; INFO is optional context (for example SO-101 tools on a Dobot laptop).
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config, preflight  # noqa: E402
from benelux_hack.preflight import (  # noqa: E402
    HTTP_TIMEOUT_S,
    Reporter,
    check_app_and_screen,
    check_cameras_and_jetson,
    check_dobot_connection,
    check_dobot_tablet_z,
    check_neural_weights,
    check_vlm_health,
)


def check_friday_packages(rep: Reporter) -> None:
    version = ".".join(map(str, sys.version_info[:3]))
    rep.report("OK" if sys.version_info >= (3, 12) else "FAIL", f"Python {version} (needs 3.12+)")

    flask_ver = preflight.package_version("flask")
    if flask_ver is not None:
        rep.report("OK", f"flask {flask_ver} (tablet app server)")
    else:
        rep.report("FAIL", "flask not installed: pip install flask")

    numpy_ver = preflight.package_version("numpy")
    if numpy_ver is not None:
        rep.report("OK", f"numpy {numpy_ver} (neural corrector inference)")
    else:
        rep.report("WARN", "numpy not installed: pip install numpy (needed for --corrector neural)")

    uses_remote_dobot = bool(config.get("DOBOT_URL"))
    uses_local_dobot = bool(config.get("DOBOT_PORT")) and not uses_remote_dobot
    missing_serial_level = "INFO" if uses_remote_dobot else ("FAIL" if uses_local_dobot else "WARN")

    pyserial_ver = preflight.package_version("pyserial")
    if pyserial_ver is not None:
        rep.report("OK", f"pyserial {pyserial_ver}")
    else:
        hint = (
            "not needed while DOBOT_URL is set"
            if uses_remote_dobot
            else 'pip install "pyserial>=3.5"'
        )
        rep.report(missing_serial_level, f"pyserial not installed ({hint})")

    pydobot_ver = preflight.package_version("pydobot")
    if pydobot_ver is not None:
        rep.report("OK", f"pydobot {pydobot_ver}")
    else:
        hint = (
            "not needed while DOBOT_URL is set"
            if uses_remote_dobot
            else "pip install --no-deps pydobot (docs/DOBOT.md)"
        )
        rep.report(missing_serial_level, f"pydobot not installed ({hint})")


def check_so101(
    rep: Reporter,
    present_ports: dict[str, str] | None,
    *,
    strict: bool = False,
) -> None:
    """SO-101 / LeRobot / HF checks: WARN/INFO by default, FAIL with --so101."""
    missing_tool_level = "FAIL" if strict else "INFO"
    missing_hf_level = "FAIL" if strict else "WARN"
    unplugged_port_level = "FAIL" if strict else "WARN"
    unset_port_level = "FAIL" if strict else "INFO"

    lerobot_ver = preflight.package_version("lerobot")
    if lerobot_ver is not None:
        rep.report("OK", f"lerobot {lerobot_ver}")
    else:
        rep.report(
            missing_tool_level,
            'lerobot not installed (SO-101 only; pip install "lerobot[feetech,core_scripts]")',
        )

    if shutil.which("ffmpeg"):
        rep.report("OK", "ffmpeg on PATH")
    else:
        rep.report(missing_tool_level, "ffmpeg not on PATH (SO-101 / camera recording only)")

    try:
        from huggingface_hub import get_token

        logged_in = get_token() is not None
    except ImportError:
        logged_in = False
    if logged_in:
        rep.report("OK", "HF token found")
    else:
        rep.report(
            missing_hf_level,
            "HF token not found: run `hf auth login` (needed for scripts/push_results_hf.py)",
        )

    for name in ("ROBOT_FOLLOWER_PORT", "ROBOT_LEADER_PORT"):
        port = config.get(name)
        if port is None:
            rep.report(unset_port_level, f"{name} not set (SO-101 only)")
        elif present_ports is None:
            rep.report(
                unplugged_port_level,
                f"{name}={port} is set, but pyserial is not installed to verify it",
            )
        elif port in present_ports:
            rep.report("OK", f"{name}={port} is connected")
        else:
            rep.report(
                unplugged_port_level,
                f"{name}={port} is not connected (unplugged, or the port changed)",
            )


def run_checks(
    *,
    strict_so101: bool = False,
    timeout: float = HTTP_TIMEOUT_S,
    quiet: bool = False,
) -> Reporter:
    rep = Reporter(quiet=quiet)
    check_friday_packages(rep)

    present_ports = preflight.list_serial_ports()
    if present_ports is not None:
        rep.report("INFO", f"serial ports: {preflight.format_serial_ports(present_ports)}")

    dobot_status = check_dobot_connection(rep, present_ports, timeout=timeout)
    check_dobot_tablet_z(rep, status=dobot_status)
    # The app server may not be started yet, so problems here are WARN, not FAIL.
    check_app_and_screen(rep, timeout=timeout, level="WARN")
    check_cameras_and_jetson(rep, timeout=timeout)
    check_neural_weights(rep)
    check_vlm_health(rep, timeout=timeout)
    check_so101(rep, present_ports, strict=strict_so101)
    return rep


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--so101",
        action="store_true",
        help="require SO-101 tools (lerobot, ffmpeg, HF token) and configured SO-101 ports",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=HTTP_TIMEOUT_S,
        help=f"HTTP probe timeout in seconds (default: {HTTP_TIMEOUT_S:g})",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite number")

    rep = run_checks(strict_so101=args.so101, timeout=args.timeout)
    if not rep.failures:
        suffix = f" ({rep.warnings} warning(s))" if rep.warnings else ""
        print(f"\nAll required checks passed{suffix}.")
        return 0
    print(f"\n{rep.failures} check(s) failed ({rep.warnings} warning(s)).")
    return 1


if __name__ == "__main__":
    sys.exit(main())

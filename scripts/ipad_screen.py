"""Switch what the iPad shows, without touching it: app, board, latency, blank, centre, probe.

    python scripts/ipad_screen.py board      # the ChArUco calibration board (camera_calibrate.py)
    python scripts/ipad_screen.py latency    # the latency clock marker (camera_latency.py)
    python scripts/ipad_screen.py blank      # a black screen
    python scripts/ipad_screen.py centre     # white screen with crosshair and red centre dot
    python scripts/ipad_screen.py probe      # calm height-calibration screen (touches recorded);
                                             # scripts/tablet_probe.py switches to it by itself
    python scripts/ipad_screen.py app        # back to the tap app
    python scripts/ipad_screen.py            # print the current mode and what the iPad shows

The iPad opens http://LAPTOP-IP:5000/ once (app/server.py) and is tapped once for full screen;
from then on this switches it (app/API.md "Screen mode"). The server is --server, else APP_URL,
else http://127.0.0.1:APP_PORT (default 5000). Exit code 1 if the server is not reachable, 2 if
--wait is given and the iPad page did not confirm the switch in time.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack.screen import MODES, ScreenError, get_screen, set_screen  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", nargs="?", choices=MODES, help="what to show (omit to query)")
    parser.add_argument("--server", help="app URL (default APP_URL or 127.0.0.1:APP_PORT)")
    parser.add_argument(
        "--wait", type=float, default=2.0, help="seconds to wait for the iPad to confirm (0: none)"
    )
    args = parser.parse_args(argv)
    try:
        if args.mode is None:
            print(json.dumps(get_screen(args.server), indent=2))
            return 0
        state = set_screen(args.mode, server=args.server, wait=args.wait)
    except (ScreenError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args.wait > 0 and not state["confirmed"]:
        print(
            f"screen mode set to {args.mode} (version {state['version']}), but the iPad page did "
            f"not confirm it within {args.wait:g} s: is http://LAPTOP-IP:<APP_PORT>/ open on it?",
            file=sys.stderr,
        )
        return 2
    shown = "shown on the iPad" if args.wait > 0 else "set"
    print(f"screen mode {args.mode} {shown} (version {state['version']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Inspect, focus-tune, preview, and snapshot cameras plugged into the Jetson (WendyOS).

Read-only camera diagnostic tool: nothing on the robot moves. Uses `wendy device camera` +
`ffmpeg` via `benelux_hack.wendy_camera` (no Docker or container deploys needed).

Examples:
    python scripts/wendy_camera_check.py --list
    python scripts/wendy_camera_check.py --controls 0
    python scripts/wendy_camera_check.py --set-focus 0 50
    python scripts/wendy_camera_check.py --preview 0,2
    python scripts/wendy_camera_check.py --save results/cameras/snap.png --id 0
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benelux_hack import config  # noqa: E402
from benelux_hack.wendy_camera import (  # noqa: E402
    CAP_PROP_FOCUS,
    DEFAULT_FOCUS,
    DEFAULT_FPS,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    FOCUS_STEP,
    WendyCameraCapture,
    WendyCameraError,
    clamp_focus,
    list_wendy_cameras,
    list_wendy_controls,
    parse_camera_spec,
    resolve_wendy_device,
    set_wendy_focus,
)

RESULTS_CAMERAS_DIR = config.REPO_ROOT / "results" / "cameras"
QUIT_KEYS = (ord("q"), ord("Q"), 27)
HIGHLIGHT_KEYWORDS = ("focus", "exposure", "backlight", "gain")


def _first_present(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _is_highlighted_control(name: str) -> bool:
    lower = name.lower()
    return any(keyword in lower for keyword in HIGHLIGHT_KEYWORDS)


def _format_control_row(ctrl: dict[str, Any]) -> tuple[bool, str]:
    name = str(_first_present(ctrl, "name", "id", "control") or "<unknown>")
    current = _first_present(ctrl, "value", "current", "current_value", "currentValue")
    minimum = _first_present(ctrl, "min", "minimum")
    maximum = _first_present(ctrl, "max", "maximum")
    step = _first_present(ctrl, "step")
    default = _first_present(ctrl, "default", "default_value", "defaultValue")
    mutable = _first_present(ctrl, "mutable", "writable")
    read_only = _first_present(ctrl, "read_only", "readOnly")
    if mutable is None and read_only is not None:
        mutable = not bool(read_only)

    bounds = "-"
    if minimum is not None or maximum is not None:
        bounds = f"{minimum}..{maximum}"
        if step is not None:
            bounds += f" (step {step})"

    mut_label = "-" if mutable is None else ("yes" if mutable else "no")
    cur_label = "-" if current is None else str(current)
    def_label = "-" if default is None else str(default)
    highlighted = _is_highlighted_control(name)
    marker = "*" if highlighted else " "
    row = f"{marker} {name:<30} {cur_label:<10} {bounds:<22} {def_label:<10} {mut_label}"
    return highlighted, row


def _cmd_list(device: str | None) -> int:
    host = resolve_wendy_device(device)
    cameras = list_wendy_cameras(device=host)
    print(f"WendyOS device: {host}")
    if not cameras:
        print("No cameras reported. Plug the webcam(s) into the Jetson USB-A ports and retry.")
        return 0

    print(f"{'ID':<4} {'Transport':<10} {'Name':<32} {'Path':<18} Stable ID")
    print("-" * 92)
    for cam in cameras:
        stable = cam.stable_id or "-"
        print(f"{cam.id:<4} {cam.transport:<10} {cam.name:<32} {cam.path:<18} {stable}")
    return 0


def _cmd_controls(cam_id: int, device: str | None) -> int:
    host = resolve_wendy_device(device)
    controls = list_wendy_controls(cam_id, device=host)
    print(f"Controls for camera {cam_id} on {host} (* = focus / exposure):")
    if not controls:
        print("No tunable controls reported by the camera driver.")
        return 0

    print(f"  {'Name':<30} {'Current':<10} {'Range':<22} {'Default':<10} Mutable")
    print("-" * 86)
    rows = [_format_control_row(ctrl) for ctrl in controls]
    # Print focus/exposure controls first so they are easy to spot.
    for highlighted, row in sorted(rows, key=lambda item: not item[0]):
        _ = highlighted
        print(row)
    return 0


def _cmd_set_focus(cam_id: int, focus: int, device: str | None, *, persist: bool) -> int:
    host = resolve_wendy_device(device)
    applied = set_wendy_focus(cam_id, focus, device=host, persist=persist)
    mode = "persisted on device" if persist else "temporary (--no-persist)"
    print(f"Camera {cam_id} on {host}: autofocus=0, focus_absolute={applied} ({mode})")
    return 0


def _parse_preview_targets(raw: str) -> list[tuple[int | None, str | None, str]]:
    targets: list[tuple[int | None, str | None, str]] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        if token.isdigit():
            cam_id = int(token)
            targets.append((cam_id, None, f"cam{cam_id}"))
            continue
        kind, ident = parse_camera_spec(token if ":" in token else f"wendy:{token}")
        if kind == "wendy":
            assert isinstance(ident, int)
            targets.append((ident, None, f"cam{ident}"))
        elif kind == "wendy_stable":
            assert isinstance(ident, str)
            safe_label = ident.replace(":", "_").replace("/", "_")
            targets.append((None, ident, safe_label))
        else:
            raise ValueError(f"Expected Jetson camera id or stable id, got {token!r}")
    if not targets:
        raise ValueError(f"No camera ids found in {raw!r}; example: --preview 0,2")
    return targets


def _cmd_save(args: argparse.Namespace) -> int:
    import cv2

    if args.id is None and args.stable_id is None:
        raise SystemExit("--save requires --id <id> (or --stable-id <stable_id>)")
    if args.id is not None and args.stable_id is not None:
        raise SystemExit("Pass only one of --id or --stable-id with --save")

    host = resolve_wendy_device(args.device)
    out_path = Path(args.save)
    focus = None if args.no_focus else args.focus

    t0 = time.perf_counter()
    with WendyCameraCapture(
        cam_id=args.id,
        stable_id=args.stable_id,
        width=args.width,
        height=args.height,
        fps=args.fps,
        focus=focus,
        device=host,
        allow_resolution=args.allow_resolution,
    ) as cap:
        ok, frame = cap.read(timeout_s=5.0)
        elapsed = time.perf_counter() - t0
        if not ok or frame is None:
            raise WendyCameraError("Failed to read a frame from the Wendy camera stream")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out_path), frame):
            raise WendyCameraError(f"OpenCV failed to write image to {out_path}")
        h, w = frame.shape[:2]
        focus_info = "n/a" if cap.focus is None else str(cap.focus)
        print(f"Saved {out_path} ({w}x{h}, focus={focus_info}, {elapsed:.2f}s)")
    return 0


def _draw_overlay(
    frame: Any,
    *,
    label: str,
    width: int,
    height: int,
    fps: float,
    focus: int | None,
    max_width: int,
) -> Any:
    import cv2

    display = frame
    if width > max_width:
        scale = max_width / float(width)
        display = cv2.resize(
            frame,
            (int(round(width * scale)), int(round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        display = frame.copy()

    focus_text = "n/a" if focus is None else str(focus)
    hud = f"{label} | {width}x{height} | {fps:.1f} fps | focus {focus_text}"
    hint = "+/- focus   S save   Q/Esc quit"

    cv2.rectangle(display, (8, 8), (min(display.shape[1] - 8, 620), 68), (0, 0, 0), -1)
    cv2.putText(
        display, hud, (16, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 255, 80), 2, cv2.LINE_AA
    )
    cv2.putText(
        display, hint, (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv2.LINE_AA
    )
    return display


def _cmd_preview(args: argparse.Namespace) -> int:
    import cv2

    targets = _parse_preview_targets(args.preview)
    host = resolve_wendy_device(args.device)
    focus = None if args.no_focus else args.focus
    max_width = 960 if len(targets) == 1 else 720

    print(
        f"Opening {len(targets)} camera(s) on {host} "
        f"({args.width}x{args.height} @ {args.fps} fps)..."
    )
    print("Controls in window: +/- adjust focus (step 5), S save PNG snapshot, Q/Esc quit.")

    with contextlib.ExitStack() as stack:
        streams: list[tuple[str, str, WendyCameraCapture]] = []
        for cam_id, stable_id, label in targets:
            cap = stack.enter_context(
                WendyCameraCapture(
                    cam_id=cam_id,
                    stable_id=stable_id,
                    width=args.width,
                    height=args.height,
                    fps=args.fps,
                    focus=focus,
                    device=host,
                    allow_resolution=args.allow_resolution,
                )
            )
            win_name = f"Wendy {label} ({host})"
            streams.append((label, win_name, cap))

        latest_frames: dict[str, Any] = {}
        last_ts: dict[str, float] = {}
        ema_fps: dict[str, float] = {label: 0.0 for label, _, _ in streams}

        try:
            while True:
                any_open = False
                for label, win_name, cap in streams:
                    if cap.isOpened():
                        any_open = True
                    ok, frame = cap.read(timeout_s=0.05)
                    if ok and frame is not None:
                        now = time.monotonic()
                        prev = last_ts.get(label)
                        if prev is not None and now > prev:
                            inst_fps = 1.0 / (now - prev)
                            ema_fps[label] = (
                                inst_fps
                                if ema_fps[label] == 0.0
                                else 0.85 * ema_fps[label] + 0.15 * inst_fps
                            )
                        last_ts[label] = now
                        latest_frames[label] = frame

                    cached = latest_frames.get(label)
                    if cached is not None:
                        h, w = cached.shape[:2]
                        vis = _draw_overlay(
                            cached,
                            label=label,
                            width=w,
                            height=h,
                            fps=ema_fps[label],
                            focus=cap.focus,
                            max_width=max_width,
                        )
                        cv2.imshow(win_name, vis)

                if not any_open:
                    print("All camera streams ended.", file=sys.stderr)
                    break

                window_closed = False
                for label, win_name, _ in streams:
                    if label not in latest_frames:
                        continue
                    try:
                        if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                            window_closed = True
                            break
                    except cv2.error:
                        pass
                if window_closed:
                    break

                key = cv2.waitKey(1) & 0xFF
                if key in QUIT_KEYS:
                    break
                if key in (ord("+"), ord("=")):
                    for label, _, cap in streams:
                        if cap.cam_id is None:
                            continue
                        base = cap.focus if cap.focus is not None else DEFAULT_FOCUS
                        target_focus = clamp_focus(base + FOCUS_STEP)
                        if cap.set(CAP_PROP_FOCUS, target_focus):
                            print(f"{label}: focus -> {cap.focus}")
                elif key in (ord("-"), ord("_")):
                    for label, _, cap in streams:
                        if cap.cam_id is None:
                            continue
                        base = cap.focus if cap.focus is not None else DEFAULT_FOCUS
                        target_focus = clamp_focus(base - FOCUS_STEP)
                        if cap.set(CAP_PROP_FOCUS, target_focus):
                            print(f"{label}: focus -> {cap.focus}")
                elif key in (ord("s"), ord("S")):
                    RESULTS_CAMERAS_DIR.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    for label, _, _ in streams:
                        raw_frame = latest_frames.get(label)
                        if raw_frame is None:
                            continue
                        out_file = RESULTS_CAMERAS_DIR / f"wendy_{label}_{stamp}.png"
                        if cv2.imwrite(str(out_file), raw_frame):
                            h, w = raw_frame.shape[:2]
                            print(f"Saved snapshot: {out_file} ({w}x{h})")
                        else:
                            print(f"Failed to save snapshot: {out_file}", file=sys.stderr)
        finally:
            cv2.destroyAllWindows()

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect, focus-tune, preview, and snapshot Jetson (WendyOS) cameras."
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--list",
        action="store_true",
        help="Discover the Jetson and print all attached cameras",
    )
    action.add_argument(
        "--controls",
        type=int,
        metavar="ID",
        help="Print V4L2 tunable controls for camera ID (highlighting focus/exposure)",
    )
    action.add_argument(
        "--set-focus",
        nargs=2,
        type=int,
        metavar=("ID", "VALUE"),
        help="Disable autofocus and set manual focus (0..250, step 5) on camera ID",
    )
    action.add_argument(
        "--preview",
        metavar="IDS",
        help="Live preview for one or more comma-separated camera IDs (e.g. 0 or 0,2)",
    )
    action.add_argument(
        "--save",
        metavar="PATH",
        help="Capture one frame headlessly to PATH (requires --id or --stable-id)",
    )

    parser.add_argument("--id", type=int, help="Numeric camera ID for --save")
    parser.add_argument("--stable-id", help="Camera stable ID (e.g. by-path:...) for --save")
    parser.add_argument(
        "--device",
        help="WendyOS host/IP (default: WENDY_DEVICE in .env, else `wendy discover`)",
    )
    parser.add_argument(
        "--width", type=int, default=DEFAULT_WIDTH, help=f"Frame width (default {DEFAULT_WIDTH})"
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_HEIGHT,
        help=f"Frame height (default {DEFAULT_HEIGHT})",
    )
    parser.add_argument(
        "--fps", type=int, default=DEFAULT_FPS, help=f"Framerate (default {DEFAULT_FPS})"
    )
    parser.add_argument(
        "--focus",
        type=int,
        default=DEFAULT_FOCUS,
        help=f"Manual focus 0..250 in steps of 5 (default {DEFAULT_FOCUS})",
    )
    parser.add_argument(
        "--no-focus",
        action="store_true",
        help="Skip setting manual focus on open (useful for cameras without focus control)",
    )
    parser.add_argument(
        "--persist",
        action="store_true",
        help="With --set-focus: persist the control on the Jetson across reconnects/reboots",
    )
    parser.add_argument(
        "--allow-resolution",
        action="store_true",
        help="Accept a stream whose resolution differs from --width x --height",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.list:
            return _cmd_list(args.device)
        if args.controls is not None:
            return _cmd_controls(args.controls, args.device)
        if args.set_focus is not None:
            cam_id, value = args.set_focus
            return _cmd_set_focus(cam_id, value, args.device, persist=args.persist)
        if args.preview is not None:
            return _cmd_preview(args)
        if args.save is not None:
            return _cmd_save(args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except (WendyCameraError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

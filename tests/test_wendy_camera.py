from __future__ import annotations

import json
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from benelux_hack import wendy_camera
from benelux_hack.wendy_camera import (
    CAP_PROP_AUTOFOCUS,
    CAP_PROP_FOCUS,
    CAP_PROP_FPS,
    CAP_PROP_FRAME_HEIGHT,
    CAP_PROP_FRAME_WIDTH,
    WendyCameraCapture,
    WendyCameraError,
    WendyCameraInfo,
    clamp_focus,
    list_wendy_cameras,
    list_wendy_controls,
    parse_camera_spec,
    parse_ffmpeg_resolution,
    resolve_wendy_device,
    set_wendy_focus,
)


def _completed(stdout: str = "", stderr: str = "", returncode: int = 0) -> SimpleNamespace:
    return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=returncode)


# ---------------------------------------------------------------------------
# resolve_wendy_device
# ---------------------------------------------------------------------------


def test_resolve_wendy_device_prefers_explicit_over_env_and_discover(monkeypatch):
    monkeypatch.setenv("WENDY_DEVICE", "env-jetson.local")
    called = []

    def fail_runner(*args, **kwargs):
        called.append(args)
        raise AssertionError("discover should not run when device is explicit")

    assert resolve_wendy_device("explicit-jetson.local", runner=fail_runner) == (
        "explicit-jetson.local"
    )
    assert called == []


def test_resolve_wendy_device_uses_config_env_var(monkeypatch):
    monkeypatch.setenv("WENDY_DEVICE", "configured-orin.local")

    def fail_runner(*args, **kwargs):
        raise AssertionError("discover should not run when WENDY_DEVICE is set")

    assert resolve_wendy_device(runner=fail_runner) == "configured-orin.local"


def test_resolve_wendy_device_discovers_single_usb_device_and_deduplicates(monkeypatch):
    monkeypatch.setattr(wendy_camera.config, "get", lambda name: None)
    payload = {
        "usbDevices": [
            {
                "hostname": "orin-nano.local",
                "ipAddress": "169.254.10.2",
                "isWendyDevice": True,
            }
        ],
        "lanDevices": [
            {
                "hostname": "orin-nano.local",
                "address": "192.168.1.44:50051",
                "isWendyDevice": True,
            },
            {
                "hostname": "printer.local",
                "ipAddress": "192.168.1.99",
                "isWendyDevice": False,
            },
            {
                "hostname": "localhost",
                "isLocal": True,
                "isWendyDevice": True,
            },
        ],
    }
    seen_cmds: list[list[str]] = []

    def fake_runner(cmd, **kwargs):
        seen_cmds.append(cmd)
        return _completed(stdout=json.dumps(payload))

    assert resolve_wendy_device(runner=fake_runner) == "orin-nano.local"
    assert seen_cmds == [["wendy", "discover", "--json"]]


def test_resolve_wendy_device_accepts_ethernet_device_without_flag(monkeypatch):
    monkeypatch.setattr(wendy_camera.config, "get", lambda name: None)
    payload = {
        "ethernetDevices": [{"address": "169.254.20.5"}],
    }
    assert (
        resolve_wendy_device(runner=lambda cmd, **kw: _completed(stdout=json.dumps(payload)))
        == "169.254.20.5"
    )


def test_resolve_wendy_device_raises_when_none_found(monkeypatch):
    monkeypatch.setattr(wendy_camera.config, "get", lambda name: None)
    payload = {
        "usbDevices": [],
        "lanDevices": [{"hostname": "other.local", "isWendyDevice": False}],
    }
    with pytest.raises(WendyCameraError, match="wendy discover"):
        resolve_wendy_device(runner=lambda cmd, **kw: _completed(stdout=json.dumps(payload)))


def test_resolve_wendy_device_raises_when_multiple_devices_found(monkeypatch):
    monkeypatch.setattr(wendy_camera.config, "get", lambda name: None)
    payload = {
        "lanDevices": [
            {"hostname": "jetson-a.local", "isWendyDevice": True},
            {"hostname": "jetson-b.local", "isWendyDevice": True},
        ]
    }
    with pytest.raises(WendyCameraError, match="Multiple WendyOS devices"):
        resolve_wendy_device(runner=lambda cmd, **kw: _completed(stdout=json.dumps(payload)))


def test_resolve_wendy_device_raises_when_cli_missing(monkeypatch):
    monkeypatch.setattr(wendy_camera.config, "get", lambda name: None)

    def missing_runner(cmd, **kwargs):
        raise FileNotFoundError("wendy not found")

    with pytest.raises(WendyCameraError, match="not found on PATH"):
        resolve_wendy_device(runner=missing_runner)


# ---------------------------------------------------------------------------
# list_wendy_cameras / list_wendy_controls / set_wendy_focus
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        [
            {
                "id": 0,
                "name": "HD Pro Webcam C920",
                "transport": "usb",
                "path": "/dev/video0",
                "stable_id": "by-path:usb-0:1",
            },
            {
                "id": 2,
                "name": "HD Pro Webcam C920",
                "transport": "usb",
                "path": "/dev/video2",
                "stable_id": "",
            },
        ],
        {
            "cameras": [
                {
                    "id": 0,
                    "name": "HD Pro Webcam C920",
                    "transport": "usb",
                    "path": "/dev/video0",
                    "stableId": "by-path:usb-0:1",
                },
                {
                    "device_id": 2,
                    "displayName": "HD Pro Webcam C920",
                    "type": "usb",
                    "device_path": "/dev/video2",
                },
            ]
        },
        {
            "devices": [
                {
                    "id": 0,
                    "name": "HD Pro Webcam C920",
                    "transport": "usb",
                    "path": "/dev/video0",
                    "stable_id": "by-path:usb-0:1",
                },
                {
                    "id": 2,
                    "name": "HD Pro Webcam C920",
                    "transport": "usb",
                    "path": "/dev/video2",
                    "stable_id": None,
                },
            ]
        },
    ],
)
def test_list_wendy_cameras_tolerates_json_shapes(payload, monkeypatch):
    monkeypatch.setattr(wendy_camera.config, "get", lambda name: None)
    seen: list[list[str]] = []

    def fake_runner(cmd, **kwargs):
        seen.append(cmd)
        return _completed(stdout=json.dumps(payload))

    cams = list_wendy_cameras(device="jetson.local", runner=fake_runner)
    assert seen == [["wendy", "device", "camera", "list", "--json", "--device", "jetson.local"]]
    assert cams == [
        WendyCameraInfo(
            id=0,
            name="HD Pro Webcam C920",
            transport="usb",
            path="/dev/video0",
            stable_id="by-path:usb-0:1",
        ),
        WendyCameraInfo(
            id=2,
            name="HD Pro Webcam C920",
            transport="usb",
            path="/dev/video2",
            stable_id=None,
        ),
    ]


def test_list_wendy_controls_parses_wrapped_json(monkeypatch):
    monkeypatch.setattr(wendy_camera.config, "get", lambda name: None)
    payload = {
        "controls": [
            {"name": "focus_automatic_continuous", "value": 0, "min": 0, "max": 1},
            {"name": "focus_absolute", "value": 50, "min": 0, "max": 250, "step": 5},
        ]
    }
    seen: list[list[str]] = []

    def fake_runner(cmd, **kwargs):
        seen.append(cmd)
        return _completed(stdout=json.dumps(payload))

    controls = list_wendy_controls(2, device="jetson.local", runner=fake_runner)
    assert seen == [
        ["wendy", "device", "camera", "controls", "2", "--json", "--device", "jetson.local"]
    ]
    assert [c["name"] for c in controls] == ["focus_automatic_continuous", "focus_absolute"]


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        (-50, 0),
        (0, 0),
        (2, 0),
        (3, 5),
        (52, 50),
        (53, 55),
        (248, 250),
        (253, 250),
        (999, 250),
    ],
)
def test_clamp_focus_rounds_to_step_of_5_and_clamps(requested, expected):
    assert clamp_focus(requested) == expected


def test_set_wendy_focus_builds_expected_command_with_no_persist(monkeypatch):
    monkeypatch.setattr(wendy_camera.config, "get", lambda name: None)
    seen: list[list[str]] = []

    def fake_runner(cmd, **kwargs):
        seen.append(cmd)
        return _completed()

    applied = set_wendy_focus(2, 53, device="jetson.local", persist=False, runner=fake_runner)
    assert applied == 55
    assert seen == [
        [
            "wendy",
            "device",
            "camera",
            "set-control",
            "2",
            "focus_automatic_continuous=0",
            "focus_absolute=55",
            "--no-persist",
            "--device",
            "jetson.local",
        ]
    ]


def test_set_wendy_focus_omits_no_persist_when_persist_true(monkeypatch):
    monkeypatch.setattr(wendy_camera.config, "get", lambda name: None)
    seen: list[list[str]] = []

    def fake_runner(cmd, **kwargs):
        seen.append(cmd)
        return _completed()

    applied = set_wendy_focus(0, 300, persist=True, runner=fake_runner)
    assert applied == 250
    assert "--no-persist" not in seen[0]
    assert "focus_absolute=250" in seen[0]


# ---------------------------------------------------------------------------
# parse_camera_spec & parse_ffmpeg_resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("0", ("local", 0)),
        ("1", ("local", 1)),
        (" 2 ", ("local", 2)),
        ("local:3", ("local", 3)),
        ("wendy:0", ("wendy", 0)),
        ("jetson:2", ("wendy", 2)),
        ("WENDY:4", ("wendy", 4)),
        (
            "wendy:by-path:platform-3610000.usb-usb-0:2.1:1.0-video-index0",
            ("wendy_stable", "by-path:platform-3610000.usb-usb-0:2.1:1.0-video-index0"),
        ),
        (
            "jetson:by-id:usb-Logitech_C920-video-index0",
            ("wendy_stable", "by-id:usb-Logitech_C920-video-index0"),
        ),
    ],
)
def test_parse_camera_spec_valid(spec, expected):
    assert parse_camera_spec(spec) == expected


@pytest.mark.parametrize("bad", ["", "   ", "-1", "cam0", "wendy:", "wendy:-1", "local:abc", "x:0"])
def test_parse_camera_spec_rejects_invalid(bad):
    with pytest.raises(ValueError):
        parse_camera_spec(bad)


def test_parse_ffmpeg_resolution_handles_real_ffmpeg_output_and_ignores_hex_tag():
    stderr = (
        "Input #0, h264, from 'pipe:0':\n"
        "  Duration: N/A, bitrate: N/A\n"
        "  Stream #0:0: Video: h264 (High), yuv420p(progressive), 1920x1080 [SAR 1:1 DAR 16:9], "
        "30 fps\n"
        "Stream mapping:\n"
        "  Stream #0:0 -> #0:0 (h264 (native) -> rawvideo (native))\n"
        "Output #0, rawvideo, to 'pipe:1':\n"
        "  Stream #0:0: Video: rawvideo (BGR[24] / 0x18524742), bgr24(progressive), "
        "1920x1080 [SAR 1:1 DAR 16:9], 30 fps\n"
    )
    assert parse_ffmpeg_resolution(stderr) == (1920, 1080)


def test_parse_ffmpeg_resolution_prefers_output_stream_dimensions():
    stderr = (
        "Input #0, mjpeg, from 'pipe:0':\n"
        "  Stream #0:0: Video: mjpeg, yuvj422p, 1920x1080, 30 fps\n"
        "Output #0, rawvideo, to 'pipe:1':\n"
        "  Stream #0:0: Video: rawvideo (BGR[24] / 0x18524742), bgr24, 640x480, 30 fps\n"
    )
    assert parse_ffmpeg_resolution(stderr) == (640, 480)


def test_parse_ffmpeg_resolution_handles_single_lines_and_non_video():
    assert parse_ffmpeg_resolution("Stream #0:0(und): Video: vp8, yuv420p, 1280x720, 30 fps") == (
        1280,
        720,
    )
    assert parse_ffmpeg_resolution("Output #0, rawvideo, to 'pipe:1': 640x480") == (640, 480)
    assert parse_ffmpeg_resolution("Stream #0:1: Audio: opus, 48000 Hz, stereo") is None
    assert parse_ffmpeg_resolution("codec tag 0x18524742 frame=12 fps=30.0") is None


# ---------------------------------------------------------------------------
# Real subprocess pipeline integration tests for WendyCameraCapture
# ---------------------------------------------------------------------------


def _py_cmd(code: str) -> list[str]:
    return [sys.executable, "-u", "-c", code]


def _make_fake_wendy_cmd(count: int = 0, interval_s: float = 0.01) -> list[str]:
    """Emit small 1-byte frame tokens to stdout (count=0 streams indefinitely)."""
    code = f"""
import sys, time
out = sys.stdout.buffer
count = {count}
i = 0
try:
    while count == 0 or i < count:
        out.write(bytes([i % 256]))
        out.flush()
        i += 1
        time.sleep({interval_s})
except BrokenPipeError:
    pass
"""
    return _py_cmd(code)


def _make_fake_ffmpeg_cmd(
    width: int,
    height: int,
    *,
    report_stderr: bool = True,
    stderr_dims: tuple[int, int] | None = None,
) -> list[str]:
    """Read 1-byte frame tokens from stdin and emit raw BGR24 frames encoding the token."""
    sw, sh = stderr_dims if stderr_dims is not None else (width, height)
    code = f"""
import sys
inp = sys.stdin.buffer
out = sys.stdout.buffer
w, h = {width}, {height}
if {report_stderr!r}:
    sys.stderr.write(
        "Input #0, h264, from 'pipe:0':\\n"
        "  Stream #0:0: Video: h264, yuv420p, {sw}x{sh}, 30 fps\\n"
        "Output #0, rawvideo, to 'pipe:1':\\n"
        "  Stream #0:0: Video: rawvideo (BGR[24] / 0x18524742), bgr24, {sw}x{sh}, 30 fps\\n"
    )
    sys.stderr.flush()
try:
    while True:
        tok = inp.read(1)
        if not tok:
            break
        v = tok[0]
        pixel = bytes([v, (255 - v) % 256, (v * 3) % 256])
        out.write(pixel * (w * h))
        out.flush()
except BrokenPipeError:
    pass
"""
    return _py_cmd(code)


def test_pipeline_decodes_exact_bgr_frames_and_supports_focus_props():
    width, height = 16, 12
    focus_calls: list[list[str]] = []

    def fake_runner(cmd, **kwargs):
        focus_calls.append(cmd)
        return _completed()

    with WendyCameraCapture(
        cam_id=0,
        width=width,
        height=height,
        fps=30,
        focus=52,
        device="jetson.local",
        startup_timeout_s=5.0,
        runner=fake_runner,
        wendy_cmd=_make_fake_wendy_cmd(count=0, interval_s=0.015),
        ffmpeg_cmd=_make_fake_ffmpeg_cmd(width, height, report_stderr=True),
    ) as cap:
        assert cap.isOpened()
        assert cap.resolution == (width, height)
        assert cap.get(CAP_PROP_FRAME_WIDTH) == float(width)
        assert cap.get(CAP_PROP_FRAME_HEIGHT) == float(height)
        assert cap.get(CAP_PROP_FPS) == 30.0
        assert cap.get(CAP_PROP_FOCUS) == 50.0
        assert cap.get(CAP_PROP_AUTOFOCUS) == 0.0

        ok, frame = cap.read(timeout_s=3.0)
        assert ok and frame is not None
        assert frame.shape == (height, width, 3)
        assert frame.dtype == np.uint8
        assert frame.flags.writeable

        seq = int(frame[0, 0, 0])
        expected_pixel = np.array([seq, (255 - seq) % 256, (seq * 3) % 256], dtype=np.uint8)
        assert np.all(frame == expected_pixel)

        # Updating focus via OpenCV-compatible set() delegates to set_wendy_focus.
        assert cap.set(CAP_PROP_FOCUS, 78) is True
        assert cap.get(CAP_PROP_FOCUS) == 80.0
        assert len(focus_calls) == 2
        assert "focus_absolute=50" in focus_calls[0]
        assert "focus_absolute=80" in focus_calls[1]


def test_pipeline_drops_stale_frames_and_returns_latest():
    width, height = 16, 12
    # Producer emits frames 0..24 rapidly (2ms apart) and holds the pipe open afterwards.
    wendy_code = """
import sys, time
out = sys.stdout.buffer
try:
    for i in range(25):
        out.write(bytes([i]))
        out.flush()
        time.sleep(0.004)
    time.sleep(10)
except BrokenPipeError:
    pass
"""
    with WendyCameraCapture(
        cam_id=0,
        width=width,
        height=height,
        fps=30,
        focus=None,
        startup_timeout_s=5.0,
        wendy_cmd=_py_cmd(wendy_code),
        ffmpeg_cmd=_make_fake_ffmpeg_cmd(width, height, report_stderr=True),
    ) as cap:
        # Let frames 0..24 stream through without reading them.
        time.sleep(0.35)
        ok, frame = cap.read(timeout_s=2.0)
        assert ok and frame is not None
        got_seq = int(frame[0, 0, 0])
        assert got_seq >= 15, f"expected latest frame after dropping stale ones, got seq={got_seq}"


def test_pipeline_rejects_resolution_mismatch_unless_allowed():
    # Stream is actually 16x12 while caller demands 32x24.
    with pytest.raises(WendyCameraError, match="16x12"):
        WendyCameraCapture(
            cam_id=0,
            width=32,
            height=24,
            fps=30,
            focus=None,
            allow_resolution=False,
            startup_timeout_s=5.0,
            wendy_cmd=_make_fake_wendy_cmd(count=0, interval_s=0.01),
            ffmpeg_cmd=_make_fake_ffmpeg_cmd(16, 12, report_stderr=True),
        )

    # With allow_resolution=True, actual 16x12 frames are decoded accurately.
    with WendyCameraCapture(
        cam_id=0,
        width=32,
        height=24,
        fps=30,
        focus=None,
        allow_resolution=True,
        startup_timeout_s=5.0,
        wendy_cmd=_make_fake_wendy_cmd(count=0, interval_s=0.01),
        ffmpeg_cmd=_make_fake_ffmpeg_cmd(16, 12, report_stderr=True),
    ) as cap:
        assert cap.resolution == (16, 12)
        assert cap.get(CAP_PROP_FRAME_WIDTH) == 16.0
        assert cap.get(CAP_PROP_FRAME_HEIGHT) == 12.0
        ok, frame = cap.read(timeout_s=3.0)
        assert ok and frame is not None
        assert frame.shape == (12, 16, 3)


def test_pipeline_fallback_resolution_when_ffmpeg_emits_no_stderr():
    width, height = 16, 12
    with WendyCameraCapture(
        cam_id=0,
        width=width,
        height=height,
        fps=30,
        focus=None,
        startup_timeout_s=5.0,
        wendy_cmd=_make_fake_wendy_cmd(count=5, interval_s=0.01),
        ffmpeg_cmd=_make_fake_ffmpeg_cmd(width, height, report_stderr=False),
    ) as cap:
        assert cap.resolution == (width, height)
        ok, frame = cap.read(timeout_s=3.0)
        assert ok and frame is not None
        assert frame.shape == (height, width, 3)
        seq = int(frame[0, 0, 0])
        assert tuple(frame[0, 0]) == (seq, (255 - seq) % 256, (seq * 3) % 256)


def test_pipeline_release_terminates_both_subprocesses_cleanly():
    width, height = 16, 12
    cap = WendyCameraCapture(
        cam_id=0,
        width=width,
        height=height,
        fps=30,
        focus=None,
        startup_timeout_s=5.0,
        wendy_cmd=_make_fake_wendy_cmd(count=0, interval_s=0.02),
        ffmpeg_cmd=_make_fake_ffmpeg_cmd(width, height, report_stderr=True),
    )
    wendy_proc = cap._wendy_proc
    ffmpeg_proc = cap._ffmpeg_proc
    assert wendy_proc is not None and ffmpeg_proc is not None
    assert wendy_proc.poll() is None
    assert ffmpeg_proc.poll() is None

    ok, frame = cap.read(timeout_s=3.0)
    assert ok and frame is not None

    t0 = time.monotonic()
    cap.release()
    elapsed = time.monotonic() - t0
    assert elapsed < 4.0

    # Calling release() again is safe and idempotent.
    cap.release()

    assert not cap.isOpened()
    assert cap.read(timeout_s=0.1) == (False, None)
    assert wendy_proc.poll() is not None
    assert ffmpeg_proc.poll() is not None


def test_pipeline_reports_early_crash_diagnostics_without_waiting_for_timeout():
    wendy_fail = _py_cmd("import sys; sys.stderr.write('camera 9 busy\\n'); sys.exit(1)")
    t0 = time.monotonic()
    with pytest.raises(WendyCameraError, match="camera 9 busy"):
        WendyCameraCapture(
            cam_id=9,
            width=16,
            height=12,
            fps=30,
            focus=None,
            startup_timeout_s=10.0,
            wendy_cmd=wendy_fail,
            ffmpeg_cmd=_make_fake_ffmpeg_cmd(16, 12, report_stderr=False),
        )
    assert time.monotonic() - t0 < 4.0


def test_pipeline_warns_instead_of_crashing_when_focus_unsupported(capsys):
    def fail_focus(cmd, **kwargs):
        return _completed(stderr="control focus_absolute not supported", returncode=1)

    with WendyCameraCapture(
        cam_id=0,
        width=16,
        height=12,
        fps=30,
        focus=50,
        startup_timeout_s=5.0,
        runner=fail_focus,
        wendy_cmd=_make_fake_wendy_cmd(count=5, interval_s=0.01),
        ffmpeg_cmd=_make_fake_ffmpeg_cmd(16, 12, report_stderr=True),
    ) as cap:
        assert cap.focus is None
        assert cap.get(CAP_PROP_FOCUS) == -1.0
        assert cap.get(CAP_PROP_AUTOFOCUS) == -1.0
        ok, frame = cap.read(timeout_s=3.0)
        assert ok and frame is not None

    assert "warning: could not set focus=50" in capsys.readouterr().err


def test_missing_binaries_and_command_builders(monkeypatch):
    monkeypatch.setattr(wendy_camera.shutil, "which", lambda name: None)
    with pytest.raises(WendyCameraError, match="wendy"):
        WendyCameraCapture(cam_id=0)

    monkeypatch.setattr(
        wendy_camera.shutil,
        "which",
        lambda name: "/usr/bin/wendy" if name == "wendy" else None,
    )
    with pytest.raises(WendyCameraError, match="ffmpeg"):
        WendyCameraCapture(cam_id=0)

    with WendyCameraCapture(
        stable_id="by-path:usb-0:2.1",
        width=16,
        height=12,
        fps=30,
        focus=None,
        device="orin.local",
        startup_timeout_s=5.0,
        wendy_cmd=_make_fake_wendy_cmd(count=3, interval_s=0.01),
        ffmpeg_cmd=_make_fake_ffmpeg_cmd(16, 12, report_stderr=True),
    ) as cap:
        built = cap._build_wendy_cmd()
        assert built == [
            "wendy",
            "device",
            "camera",
            "view",
            "--device",
            "orin.local",
            "--stable-id",
            "by-path:usb-0:2.1",
            "--width",
            "16",
            "--height",
            "12",
            "--fps",
            "30",
            "--stdout",
            "--non-interactive",
        ]


def test_check_cli_script_help_and_missing_save_id():
    proc = subprocess.run(
        [sys.executable, "scripts/wendy_camera_check.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--list" in proc.stdout
    assert "--preview" in proc.stdout
    assert "--set-focus" in proc.stdout

    bad_save = subprocess.run(
        [sys.executable, "scripts/wendy_camera_check.py", "--save", "out.png"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_save.returncode != 0
    assert "--id" in bad_save.stderr

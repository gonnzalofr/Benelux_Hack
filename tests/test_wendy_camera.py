"""Jetson cameras through the wendy CLI, with a fake `wendy` subprocess (no Jetson needed)."""

import shutil
import subprocess
import sys
import textwrap

import pytest

from benelux_hack import wendy_camera as wc

LAYOUT_LINE = "raw frames: 8x4 YUYV, 20 bytes per line, 80 bytes per frame"


def test_parse_spec_id_and_stable_id():
    assert wc.parse_spec("wendy:0") == wc.WendySelector(camera_id=0)
    assert wc.parse_spec(" WENDY:12 ").camera_id == 12
    stable = wc.parse_spec("wendy:by-id:usb-046d_HD_Pro_Webcam_C920_762B1F5F-video-index0")
    assert stable.camera_id is None and stable.stable_id.startswith("by-id:usb-046d")
    assert stable.view_args()[0] == "--stable-id"
    assert wc.parse_spec("wendy:3").view_args() == ["--id", "3"]
    with pytest.raises(ValueError):
        wc.parse_spec("wendy:")
    with pytest.raises(ValueError):
        wc.parse_spec("1")
    assert not wc.is_wendy_spec(1) and not wc.is_wendy_spec("1")


def test_spec_slug_is_file_name_safe():
    assert wc.spec_slug(1) == "1"  # local webcams keep their result paths
    assert wc.spec_slug("wendy:0") == "wendy0"
    slug = wc.spec_slug("wendy:by-id:usb-046d_C920:x/y")
    assert ":" not in slug and "/" not in slug and slug.startswith("wendy-")


def test_parse_layout():
    layout = wc.parse_layout("noise\n" + LAYOUT_LINE)
    assert layout == wc.RawLayout(8, 4, "YUYV", 20, 80)
    assert wc.parse_layout("connecting to device...") is None
    full_hd = "raw frames: 1920x1080 YUYV, 3840 bytes per line, 4147200 bytes per frame"
    with pytest.raises(ValueError):  # over Wendy's 4 MiB - 64 KiB raw limit
        wc.parse_layout(full_hd)
    with pytest.raises(ValueError):
        wc.parse_layout("raw frames: 8x4 YUYV, 10 bytes per line, 40 bytes per frame")
    with pytest.raises(ValueError):
        wc.parse_layout("raw frames: 8x4 MJPG, 20 bytes per line, 80 bytes per frame")


def test_camera_rows_give_the_spec_to_use():
    # as `wendy --json device camera list` printed it for our two C920s: id 0 is left out
    cams = [
        {"name": "HD Pro Webcam C920", "path": "/dev/video0", "stable_id": "by-id:usb-a"},
        {"id": 2, "name": "HD Pro Webcam C920", "path": "/dev/video2", "online": False},
    ]
    rows = wc.camera_rows(cams)
    assert rows[0] == ("wendy:0", "wendy:by-id:usb-a", "HD Pro Webcam C920 /dev/video0")
    assert rows[1][0] == "wendy:2" and rows[1][1] == "-" and rows[1][2].endswith("(offline)")


def yuyv_frame(width=8, height=4, pad=4, left=50, right=200, order="YUYV"):
    """Left half dark, right half bright, neutral chroma, `pad` bytes of 0xFF row padding."""
    rows = []
    for _ in range(height):
        row = bytearray()
        for x in range(0, width, 2):
            y = left if x < width // 2 else right
            row += bytes((y, 128, y, 128)) if order == "YUYV" else bytes((128, y, 128, y))
        rows.append(bytes(row) + b"\xff" * pad)
    return b"".join(rows)


def test_decode_yuyv_and_uyvy_skip_row_padding():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    for order in ("YUYV", "UYVY"):
        layout = wc.RawLayout(8, 4, order, 20, 80)
        bgr = wc.decode_raw(yuyv_frame(order=order), layout)
        assert bgr.shape == (4, 8, 3) and bgr.dtype == np.uint8
        assert np.ptp(bgr[:, :4].astype(int)) <= 2 and np.ptp(bgr[:, 4:].astype(int)) <= 2
        assert bgr[0, 0, 0] < 60 < 190 < bgr[0, 7, 0]  # gray, dark left, bright right


def test_decode_grey():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    layout = wc.RawLayout(4, 2, "GREY", 6, 12)
    buf = bytes([10, 20, 30, 40, 0, 0, 50, 60, 70, 80, 0, 0])
    bgr = wc.decode_raw(buf, layout)
    assert bgr.shape == (2, 4, 3) and bgr[1, 3].tolist() == [80, 80, 80]
    assert np.array_equal(bgr[..., 0], bgr[..., 2])


FAKE_RAW = textwrap.dedent(
    """
    import sys, time
    sys.stderr.write("connecting\\n{layout}\\n"); sys.stderr.flush()
    frame = {frame!r}
    for brightness in (0, 1):
        sys.stdout.buffer.write(frame); sys.stdout.buffer.flush()
        time.sleep(0.2)
    time.sleep(30)  # like a live stream: killed by release()
    """
)


def fake_command(tmp_path, source: str, name="fake_wendy.py") -> list[str]:
    script = tmp_path / name
    script.write_text(source)
    return [sys.executable, str(script)]


def test_reader_with_fake_raw_subprocess(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    command = fake_command(tmp_path, FAKE_RAW.format(layout=LAYOUT_LINE, frame=yuyv_frame()))
    cam = wc.WendyCamera("wendy:0", 8, 4, view_command=command, start_timeout=15)
    try:
        assert cam.isOpened() and cam.mode == "raw" and cam.layout.fourcc == "YUYV"
        ok, frame = cam.read()
        assert ok and frame.shape == (4, 8, 3) and cam.frame_time > 0
        ok2, _ = cam.read(timeout=5)  # the second frame is new, so read() returns it
        assert ok2 and cam.frames == 2
        ok3, _ = cam.read(timeout=0.3)  # nothing newer: read() does not repeat a frame
        assert not ok3
        procs = list(cam._procs)
    finally:
        cam.release()
    assert not cam.isOpened()
    assert all(p.poll() is not None for p in procs)  # the fake wendy was killed


def test_raw_failure_is_reported(tmp_path):
    pytest.importorskip("numpy")
    source = "import sys; sys.stderr.write('raw frames are unavailable: MJPEG capture\\n')"
    command = fake_command(tmp_path, source)
    with pytest.raises(SystemExit, match="unavailable"):
        wc.WendyCamera("wendy:0", 8, 4, raw=True, view_command=command, start_timeout=10)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_encoded_stream_through_ffmpeg(tmp_path):
    pytest.importorskip("numpy")
    clip = tmp_path / "clip.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=10"]
        + ["-frames:v", "5", "-c:v", "mjpeg", "-f", "matroska", str(clip)],
        check=True,
    )
    source = (
        "import sys, time, pathlib\n"
        f"sys.stdout.buffer.write(pathlib.Path({str(clip)!r}).read_bytes())\n"
        "sys.stdout.buffer.flush()\n"
    )
    cam = wc.WendyCamera(
        "wendy:0", 64, 48, raw=False, view_command=fake_command(tmp_path, source), start_timeout=15
    )
    try:
        ok, frame = cam.read()
        assert ok and frame.shape == (48, 64, 3) and cam.mode == "encoded"
    finally:
        cam.release()

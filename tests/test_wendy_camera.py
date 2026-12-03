"""Jetson cameras through the wendy CLI, with a fake `wendy` subprocess (no Jetson needed)."""

import shutil
import subprocess
import sys
import textwrap
import time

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
    pytest.importorskip("cv2")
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


AUD4 = b"\x00\x00\x00\x01\x09\xf0"  # 4-byte start code + access unit delimiter, as the Jetson


def test_access_units_split_at_delimiters_across_chunks():
    units = wc.AccessUnits()
    frame1 = AUD4 + b"\x00\x00\x00\x01\x67sps" + b"\x00\x00\x00\x01\x65idr"
    frame2 = AUD4 + b"\x00\x00\x00\x01\x41p1"
    frame3 = AUD4 + b"\x00\x00\x01\x41p2"  # a 3-byte start code inside is not a delimiter
    assert units.feed(frame1[:7]) == []  # nothing complete yet
    assert units.feed(frame1[7:]) == [] and units.buffered
    assert units.feed(frame2 + frame3[:3]) == [frame1]  # frame2's delimiter ends frame1
    assert units.feed(frame3[3:]) == [frame2]
    assert units.flush() == frame3 and not units.buffered
    assert units.feed(b"") == [] and units.flush() == b""


def test_access_units_keep_leading_bytes_and_3_byte_delimiters():
    units = wc.AccessUnits()
    assert units.feed(b"junk" + b"\x00\x00\x01\x09\xf0a" + b"\x00\x00\x01\x09\xf0b") == [
        b"junk\x00\x00\x01\x09\xf0a"
    ]
    assert units.flush() == b"\x00\x00\x01\x09\xf0b"


def test_ffmpeg_command_does_not_probe_ahead():
    cmd = wc.ffmpeg_command("ffmpeg", h264=True)
    assert cmd[cmd.index("-probesize") + 1] == "32" and cmd[cmd.index("-f") + 1] == "h264"
    assert cmd[cmd.index("-analyzeduration") + 1] == "0" and "passthrough" in cmd
    assert cmd[-2:] == ["yuv420p", "pipe:1"]
    webm = wc.ffmpeg_command("ffmpeg", h264=False, yuv=False)
    assert "h264" not in webm and webm[-2] == "bgr24"
    assert wc.is_annex_b(AUD4) and wc.is_annex_b(b"\x00\x00\x01\x09")
    assert not wc.is_annex_b(b"\x1a\x45\xdf\xa3")  # WebM


def h264_clip(tmp_path, frames=12, size="64x48") -> bytes:
    """A short H.264 Annex B stream with a delimiter before every frame, like the Jetson's."""
    clip = tmp_path / "clip.h264"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={size}:rate=10"]
        + ["-frames:v", str(frames), "-c:v", "libx264", "-bf", "0", "-g", "5"]
        + ["-bsf:v", "h264_metadata=aud=insert", "-f", "h264", str(clip)],
        check=True,
    )
    return clip.read_bytes()


# Writes the clip one frame per write, a frame every 50 ms, as `wendy ... --stdout` does; then
# keeps the stream open (`linger` s) like a live camera, or ends it (linger 0).
FAKE_H264 = textwrap.dedent(
    """
    import sys, time
    data = open({path!r}, "rb").read()
    aud = bytes([0, 0, 0, 1, 9])
    frames = [aud + f for f in data.split(aud)[1:]]
    for frame in frames:
        sys.stdout.buffer.write(frame); sys.stdout.buffer.flush()
        time.sleep(0.05)
    time.sleep({linger})
    """
)


def encoded_camera(tmp_path, monkeypatch, pyav: bool, linger: float):
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg (to make the H.264 clip)")
    try:
        h264_clip(tmp_path)
    except subprocess.CalledProcessError:
        pytest.skip("ffmpeg without libx264")
    if not pyav:
        monkeypatch.setattr(wc, "pyav_available", lambda: False)
    source = FAKE_H264.format(path=str(tmp_path / "clip.h264"), linger=linger)
    return wc.WendyCamera(
        "wendy:0", 64, 48, raw=False, view_command=fake_command(tmp_path, source), start_timeout=15
    )


def read_all(cam, frames=12, seconds=10.0):
    deadline = time.monotonic() + seconds
    while cam.frames < frames and cam.isOpened() and time.monotonic() < deadline:
        cam.read(timeout=0.5)


def test_pyav_decodes_each_frame_as_it_arrives(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    pytest.importorskip("av")
    cam = encoded_camera(tmp_path, monkeypatch, pyav=True, linger=30)
    try:
        assert cam.mode == "encoded" and cam.decoder == "pyav"
        ok, frame = cam.read()
        assert ok and frame.shape == (48, 64, 3) and frame.dtype.name == "uint8"
        read_all(cam)
        # all 12 frames are out while the stream is still open: the last one was not held
        # back waiting for a following frame's delimiter
        assert cam.frames == 12 and cam.isOpened()
    finally:
        cam.release()


@pytest.mark.parametrize("pyav", [True, False])
def test_h264_stream_decodes_to_the_end(tmp_path, monkeypatch, pyav):
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    if pyav:
        pytest.importorskip("av")
    cam = encoded_camera(tmp_path, monkeypatch, pyav, linger=0)
    try:
        assert cam.decoder == ("pyav" if pyav else "ffmpeg")
        read_all(cam)
        if pyav:
            assert cam.frames == 12  # nothing lost, the last frame included
        else:  # ffmpeg's `nobuffer` drops the packets it read while opening the stream
            assert 6 <= cam.frames <= 12
        ok, frame = cam.read(timeout=0.2)
        assert not ok and not cam.isOpened()  # the stream ended
    finally:
        cam.release()


def test_parse_spec_rejects_non_ascii_digits():
    # Unicode superscripts / Arabic-Indic digits are .isdigit() in Python, not ASCII camera IDs.
    sup = wc.parse_spec("wendy:\u00b2")
    assert sup.camera_id is None and sup.stable_id == "\u00b2"
    arabic = wc.parse_spec("wendy:\u0660")
    assert arabic.camera_id is None and arabic.stable_id == "\u0660"


def test_camera_rows_handles_null_id():
    rows = wc.camera_rows([{"id": None, "name": "HD Pro Webcam C920", "path": "/dev/video0"}])
    assert rows[0][0] == "wendy:0"


def test_list_cameras_raises_runtime_error_on_non_json(monkeypatch):
    monkeypatch.setattr(wc, "run_wendy", lambda *a, **kw: "not json output")
    with pytest.raises(RuntimeError, match="JSON"):
        wc.list_cameras()


def test_camera_id_caches_resolved_stable_id(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    command = fake_command(tmp_path, FAKE_RAW.format(layout=LAYOUT_LINE, frame=yuyv_frame()))
    cam = wc.WendyCamera("wendy:by-id:usb-a", 8, 4, view_command=command, start_timeout=15)
    calls = []

    def fake_list(_device=None):
        calls.append(1)
        return [{"id": 2, "stable_id": "by-id:usb-a", "name": "C920"}]

    monkeypatch.setattr(wc, "list_cameras", fake_list)
    try:
        assert cam.camera_id() == 2
        assert cam.camera_id() == 2
        assert len(calls) == 1
    finally:
        cam.release()


def test_pump_stderr_handles_closed_stream_and_log_lock():
    import io

    cam = wc.WendyCamera.__new__(wc.WendyCamera)
    cam._log = wc.deque(maxlen=40)
    cam._log_lock = wc.threading.Lock()
    closed = io.BytesIO(b"line\n")
    closed.close()
    # Must swallow ValueError/OSError on closed pipe without crashing a daemon thread.
    cam._pump_stderr(closed, lambda _line: None)


def test_read_timed_returns_paired_frame_and_timestamp(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    command = fake_command(tmp_path, FAKE_RAW.format(layout=LAYOUT_LINE, frame=yuyv_frame()))
    cam = wc.WendyCamera("wendy:0", 8, 4, view_command=command, start_timeout=15)
    try:
        ok1, frame1, ts1 = cam.read_timed(timeout=5)
        assert ok1 and frame1 is not None and frame1.flags.writeable and ts1 > 0
        ok2, frame2, ts2 = cam.read_timed(timeout=5)
        assert ok2 and frame2 is not None and ts2 > ts1
    finally:
        cam.release()


def test_camera_latency_uses_read_timed_not_racy_frame_time():
    import importlib.util
    import threading
    from pathlib import Path

    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from benelux_hack.latency import DICTIONARY, SLOT_MS, marker_bits

    lat_path = Path(__file__).resolve().parents[1] / "scripts" / "camera_latency.py"
    spec = importlib.util.spec_from_file_location("camera_latency_test", lat_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    bits = marker_bits(DICTIONARY)[0]
    cells = np.array(bits, np.uint8) * 255
    img = cv2.resize(cells, None, fx=30, fy=30, interpolation=cv2.INTER_NEAREST)
    img = cv2.copyMakeBorder(img, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # Frame A shows marker id 0 (slot midpoint at T0 + 50 ms) with arrival T0 + 150 ms (100 ms).
    # Simulate a racing producer immediately advancing cap.frame_time to +950 ms!
    t0_s = 1_764_000_000.0
    arrival_a = t0_s + 0.150

    class RacyCap:
        def __init__(self):
            self.frame_time = t0_s + 0.950  # already overwritten by a newer frame B!
            self.calls = 0

        def read_timed(self):
            self.calls += 1
            if self.calls == 1:
                return True, bgr, arrival_a
            time.sleep(0.05)
            return False, None, 0.0

        def read(self):
            ok, f, _ = self.read_timed()
            return ok, f

    stats = mod.Stats("wendy:0")
    mod._measure(RacyCap(), stats, seconds=0.08, start=threading.Barrier(1))
    assert len(stats.arrival) == 1
    # Expected arrival latency for marker 0 at +150 ms is 150 - 50 = 100 ms (NOT 900 ms!).
    assert stats.arrival[0] == pytest.approx(100.0, abs=SLOT_MS / 10)


def test_publish_ignores_stale_generation_and_reset_invalidates_before_kill(monkeypatch):
    np = pytest.importorskip("numpy")
    cam = wc.WendyCamera.__new__(wc.WendyCamera)
    cam._cond = wc.threading.Condition()
    cam._log = wc.deque(maxlen=40)
    cam._log_lock = wc.threading.Lock()
    cam._stop = wc.threading.Event()
    cam._frame = None
    cam.frame_time = 0.0
    cam.frames = 0
    cam._seq = 0
    cam._returned = 0
    cam._error = None
    cam.layout = None
    cam._gen = 0

    events = []

    class FakePipe:
        def __init__(self, name):
            self.name = name
            self.closed = False

        def close(self):
            self.closed = True
            events.append(f"close:{self.name}")

    class FakeProc:
        def __init__(self):
            self.stdin = FakePipe("stdin")
            self.stdout = FakePipe("stdout")
            self.stderr = FakePipe("stderr")

        def poll(self):
            return None

        def kill(self):
            events.append(f"kill:gen={cam._gen}")

        def wait(self, timeout=None):
            return 0

    proc = FakeProc()
    cam._procs = [proc]
    stale_gen = cam._gen
    cam._reset()
    # Generation MUST be bumped BEFORE proc.kill(), and all three pipes must be closed.
    assert events[0] == "kill:gen=1"
    assert proc.stdin.closed and proc.stdout.closed and proc.stderr.closed

    # Stale frame from abandoned generation MUST be rejected.
    cam._publish(np.zeros((4, 8, 3), np.uint8), stale_gen)
    assert cam.frames == 0 and cam._seq == 0 and cam._frame is None
    # Frame from current generation is accepted and writable.
    ro = np.zeros((4, 8, 3), np.uint8)
    ro.setflags(write=False)
    cam._publish(ro, cam._gen)
    assert cam.frames == 1 and cam._frame.flags.writeable


def test_ffmpeg_drains_stdout_before_stderr_eof_fails(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    monkeypatch.setattr(wc, "pyav_available", lambda: False)

    # Fake wendy sends 4 bytes of non-Annex-B stream and exits.
    wendy_cmd = fake_command(
        tmp_path,
        "import sys; sys.stdout.buffer.write(b'FAKE'); sys.stdout.buffer.flush()\n",
        name="fake_wendy_short.py",
    )
    # Fake ffmpeg writes size line, closes stderr IMMEDIATELY, sleeps 0.15 s (so stderr thread
    # finishes first), then writes 1 complete 16x12 bgr24 frame to stdout and exits.
    ffmpeg_script = textwrap.dedent(
        """
        import os, sys, time
        sys.stdin.buffer.read()
        sys.stderr.write("  Stream #0:0: Video: rawvideo, bgr24, 16x12\\n")
        sys.stderr.flush()
        os.close(2)
        time.sleep(0.15)
        sys.stdout.buffer.write(bytes([i % 256 for i in range(16 * 12 * 3)]))
        sys.stdout.buffer.flush()
        """
    )
    ffmpeg_cmd = fake_command(tmp_path, ffmpeg_script, name="fake_ffmpeg_drain.py")
    monkeypatch.setattr(
        wc.shutil, "which", lambda name: "fake-ffmpeg" if name == "ffmpeg" else None
    )
    monkeypatch.setattr(wc, "ffmpeg_command", lambda *_a, **_kw: ffmpeg_cmd)

    cam = wc.WendyCamera("wendy:0", 16, 12, raw=False, view_command=wendy_cmd, start_timeout=10)
    try:
        ok, frame = cam.read(timeout=2)
        assert ok and frame.shape == (12, 16, 3) and frame.flags.writeable
        ok2, _ = cam.read(timeout=1)
        assert not ok2
    finally:
        cam.release()


def test_ffmpeg_stdin_failure_stops_wendy_producer(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    monkeypatch.setattr(wc, "pyav_available", lambda: False)

    # Fake wendy streams indefinitely until terminated.
    wendy_script = textwrap.dedent(
        """
        import sys, time
        chunk = b"X" * 4096
        while True:
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            time.sleep(0.01)
        """
    )
    wendy_cmd = fake_command(tmp_path, wendy_script, name="fake_wendy_forever.py")
    # Fake ffmpeg reads one chunk, writes 1 valid 16x12 bgr24 frame, waits briefly so startup
    # succeeds, then exits abruptly while fake wendy is still streaming forever.
    ffmpeg_script = textwrap.dedent(
        """
        import sys, time
        sys.stdin.buffer.read(16)
        sys.stderr.write("  Stream #0:0: Video: rawvideo, bgr24, 16x12\\n")
        sys.stderr.flush()
        sys.stdout.buffer.write(bytes(16 * 12 * 3))
        sys.stdout.buffer.flush()
        time.sleep(0.3)
        """
    )
    ffmpeg_cmd = fake_command(tmp_path, ffmpeg_script, name="fake_ffmpeg_crash.py")
    monkeypatch.setattr(
        wc.shutil, "which", lambda name: "fake-ffmpeg" if name == "ffmpeg" else None
    )
    monkeypatch.setattr(wc, "ffmpeg_command", lambda *_a, **_kw: ffmpeg_cmd)

    cam = wc.WendyCamera("wendy:0", 16, 12, raw=False, view_command=wendy_cmd, start_timeout=10)
    try:
        wendy_proc = cam._procs[0]
        deadline = time.monotonic() + 3.0
        while wendy_proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        # Wendy producer MUST have been stopped automatically without calling cam.release()!
        assert wendy_proc.poll() is not None
        assert not cam.isOpened()
    finally:
        cam.release()

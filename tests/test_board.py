"""results/board.json checks and the bridge from camera results (screen mm) to arm mm."""

import json

import pytest

from benelux_hack.bench import Affine, TabletFrame
from benelux_hack.bench_sim import CENTRE_MM, MM_PER_PX, SIZE_PX, nominal_frame
from benelux_hack.board import (
    BoardSpec,
    check_tablet_frame_scale,
    screen_mm_to_arm_mm,
    spec_from_record,
    viewport_problem,
)

# The sim tablet's screen, described at twice the app's pixel count (like an iPad's dpr 2): the
# bridge goes through normalised coordinates, so the pixel count must not matter.
SPEC = BoardSpec((2 * SIZE_PX[0], 2 * SIZE_PX[1]), MM_PER_PX / 2)


def test_spec_from_record_round_trip():
    spec = BoardSpec((2732, 2048), 25.4 / 264, (9, 6), 40, 0.75)
    record = {"screen_px": [2732, 2048], "mm_per_px": 25.4 / 264, "squares": [9, 6]}
    assert spec_from_record(json.loads(json.dumps(record))) == spec


def test_viewport_problem():
    assert viewport_problem({"fullscreen": True}) is None
    assert "NOT full screen" in viewport_problem({"fullscreen": False})
    assert "predates" in viewport_problem({"screen_px": [1, 1]})


def test_screen_mm_to_arm_mm_matches_the_tablet_frame():
    frame = nominal_frame()
    w_mm, h_mm = SPEC.screen_px[0] * SPEC.mm_per_px, SPEC.screen_px[1] * SPEC.mm_per_px
    assert screen_mm_to_arm_mm(SPEC, frame, w_mm / 2, h_mm / 2) == pytest.approx(CENTRE_MM)
    assert screen_mm_to_arm_mm(SPEC, frame, 0.0, 0.0) == pytest.approx(frame.to_mm((0, 0)))
    # 10 mm right on the screen is 10 mm towards arm -y (nominal_frame's axes)
    x0, y0 = screen_mm_to_arm_mm(SPEC, frame, 50.0, 40.0)
    x1, y1 = screen_mm_to_arm_mm(SPEC, frame, 60.0, 40.0)
    assert (x1 - x0, y1 - y0) == pytest.approx((0.0, -10.0))


def test_check_tablet_frame_scale_accepts_a_consistent_frame():
    pitch = check_tablet_frame_scale(SPEC, nominal_frame())
    assert pitch == pytest.approx((SPEC.mm_per_px, SPEC.mm_per_px))


def fitted_frame(app_to_screen_px) -> TabletFrame:
    """The frame a 4-corner fit gives when the app's pixels sit on the screen as given."""
    true = nominal_frame()  # app viewport == screen: app px -> mm
    app = [(0.0, 0.0), (1920.0, 0.0), (1920.0, 1200.0), (0.0, 1200.0)]
    return TabletFrame.from_taps(app, [true.to_mm(app_to_screen_px(p)) for p in app], SIZE_PX)


def test_check_tablet_frame_scale_catches_the_safari_bar():
    bar = 75  # app px the address bar takes at the top when the app is not full screen
    frame = fitted_frame(lambda p: (p[0], bar + p[1] * (1200 - bar) / 1200))
    with pytest.raises(ValueError, match="along screen y"):
        check_tablet_frame_scale(SPEC, frame)


def test_check_tablet_frame_scale_catches_a_wrong_ppi_and_a_mirror():
    wrong_ppi = BoardSpec(SPEC.screen_px, SPEC.mm_per_px * 264 / 326)
    with pytest.raises(ValueError, match="along screen x"):
        check_tablet_frame_scale(wrong_ppi, nominal_frame())
    m = nominal_frame().px_to_mm
    mirrored = TabletFrame(Affine(m.a, -m.b, m.c, m.d, m.e, m.f), SIZE_PX)
    with pytest.raises(ValueError, match="mirrored"):
        check_tablet_frame_scale(SPEC, mirrored)


def test_tablet_frame_save_load(tmp_path):
    frame = nominal_frame()
    path = frame.save(tmp_path / "sub" / "tablet_frame.json")
    data = json.loads(path.read_text())
    assert data["size_px"] == list(SIZE_PX) and "saved_at" in data
    back = TabletFrame.load(path)
    assert back == frame


def test_save_board_record_is_atomic_and_thread_safe(tmp_path, monkeypatch):
    import os
    import threading

    from benelux_hack.board import board_record, save_board_record

    replaces = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replaces.append((str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    path = tmp_path / "board.json"
    errors = []

    def writer(i: int):
        try:
            rec = board_record(SPEC, {"display": ["fullscreen"], "dpr": ["2"]}, f"10.0.0.{i}")
            save_board_record(rec, path)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(replaces) == 12
    assert json.loads(path.read_text())["screen_px"] == list(SPEC.screen_px)
    assert list(tmp_path.glob("*.tmp")) == []


def test_validate_board_spec_enforces_bounds_and_area():
    from benelux_hack.board import validate_board_spec

    spec = validate_board_spec(2360, 1640, 25.4 / 264)
    assert spec.screen_px == (2360, 1640) and spec.square_px >= 10
    for w, h in [(199, 1000), (1000, 199), (8193, 1000), (1000, 8193), (8000, 8000), (0, 0)]:
        with pytest.raises(ValueError):
            validate_board_spec(w, h, 25.4 / 264)
    # 200x200 with margin_px=60 leaves (200-120)//9 = 8 < 10 px per square -> refused.
    with pytest.raises(ValueError, match="square"):
        validate_board_spec(200, 200, 25.4 / 264, margin_px=60)

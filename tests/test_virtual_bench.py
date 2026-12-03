"""The rendered virtual bench: scene, renders, calibration, locating and a short loop."""

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
pytest.importorskip("mujoco")

from benelux_hack import virtual_bench as vb  # noqa: E402
from benelux_hack import vision  # noqa: E402

SMALL = dict(width=960, height=540, supersample=1, calib_views=8)


@pytest.fixture(scope="module")
def bench():
    with vb.VirtualBench(vb.Scenario(**SMALL), seed=1) as b:
        yield b


@pytest.fixture(scope="module")
def calibrated(bench):
    return vb.calibrate_cameras(bench, np.random.default_rng(1))


def test_render_size_and_content(bench):
    bench.set_screen("board")
    img = bench.render(0)
    assert img.shape == (540, 960, 3) and img.dtype == np.uint8
    assert img.std() > 10  # not a blank frame


def test_board_render_matches_true_camera(bench):
    """The textured screen is where the screen frame says: the true pose reprojects the
    detected corners to well under a pixel (catches flipped textures or wrong axes)."""
    bench.set_screen("board")
    for i in range(2):
        px, ids = vision.detect(bench.render(i, clean=True), bench.spec)
        assert len(ids) >= 30
        obj = vision.board_corners_screen_mm(bench.spec)[ids]
        reproj = vision.project(bench.intrinsics, bench.true_pose(i), obj)
        assert np.sqrt(np.mean(np.sum((reproj - px) ** 2, 1))) < 0.8


def test_calibration_recovers_cameras(bench, calibrated):
    rep = calibrated["report"]
    for i in range(2):
        assert abs(rep[f"cam{i}_f_err_pct"]) < 1.0
        assert rep[f"cam{i}_c_err_px"] < 8.0
        assert rep[f"cam{i}_centre_err_mm"] < 5.0
        assert rep[f"cam{i}_rot_err_deg"] < 0.5


def test_locate_object_within_mm(bench, calibrated):
    bench.set_screen("target")
    truth = bench.place_object(90, 80.0, 60.0, yaw_deg=25.0)
    assert truth[2] < -19  # top of a 20 mm block is above the glass (negative z)
    found = vb.locate(bench, calibrated["intrinsics"], calibrated["poses"], 90)
    bench.hide_objects()
    assert found is not None
    assert np.linalg.norm(found - truth) < 3.0


def test_touch_follows_true_tablet_pose(bench):
    frame = vb.nominal_frame()
    centre = frame.to_mm((1180.0, 820.0))
    assert bench.touch_px(centre) == pytest.approx((1180.0, 820.0), abs=1e-6)
    home = bench.tablet
    bench.set_tablet(vb.TabletPose(home.x_mm + 5.0, home.y_mm))  # tablet 5 mm away from arm
    px = bench.touch_px(centre)
    bench.set_tablet(home)
    assert px[1] == pytest.approx(820.0 + 5.0 / bench.spec.mm_per_px, abs=1e-6)  # +x = screen -y
    assert bench.touch_px((0.0, 0.0)) is None  # off the glass


def test_short_loop_writes_rows(tmp_path):
    sc = vb.Scenario(**SMALL, bump_every=6)
    out = tmp_path / "run.csv"
    res = vb.run(sc, 10, out, seed=3)
    lines = out.read_text().strip().splitlines()
    assert lines[0].split(",") == list(vb.VIRTUAL_LOG_COLUMNS)
    assert len(lines) == 11
    assert len(res.bumps) == 1
    s = vb.summarize(res, sc.bump_every)
    assert s["locate_fail"] == 0 and s["missed"] == 0
    assert s["locate_mean_mm"] < 3.0
    assert s["tap_settled_mm"] < 1.5

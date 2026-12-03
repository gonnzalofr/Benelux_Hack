"""Camera maths checked on synthetic views: the board image rendered through known cameras."""

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from benelux_hack import vision as v  # noqa: E402
from benelux_hack.board import BoardSpec, ppi_to_mm_per_px  # noqa: E402

SPEC = BoardSpec((2732, 2048), ppi_to_mm_per_px(264))  # iPad Pro 12.9"
F = 960 / np.tan(np.radians(35))  # C920-like: 1920 px wide, ~70 deg horizontal FOV
K_TRUE = np.array([[F, 0, 959.5], [0, F, 539.5], [0, 0, 1]])
INTR = v.Intrinsics(K_TRUE, np.zeros(5), 0.0, (1920, 1080))
CENTRE = np.array([*SPEC.px_to_mm(SPEC.screen_px[0] / 2, SPEC.screen_px[1] / 2), 0.0])

# Layout C: two cameras in front of the tablet (+y side), 40 cm apart, ~45 deg down, ~0.5 m away
LEFT = v.look_at(CENTRE + [-200, 330, -330], CENTRE)
RIGHT = v.look_at(CENTRE + [200, 330, -330], CENTRE)


@pytest.fixture(scope="module")
def screen():
    return v.board_image(SPEC)


def rot_err_deg(Ra, Rb):
    return np.degrees(np.linalg.norm(cv2.Rodrigues(Ra @ Rb.T)[0]))


def test_board_image_geometry(screen):
    assert screen.shape == (SPEC.screen_px[1], SPEC.screen_px[0])
    assert screen.dtype == np.uint8
    ox, oy = SPEC.origin_px
    assert screen[oy, ox] == 0  # the top-left square is black
    assert screen[oy - 1, ox - 1] == 255  # white margin
    n = v.n_board_markers(SPEC)
    assert max(v.OBJECT_MARKER_IDS) < 100 and min(v.OBJECT_MARKER_IDS) >= n


def test_detect_finds_corners_without_bias(screen):
    img = v.render_screen(screen, SPEC, INTR, LEFT)
    px, ids = v.detect(img, SPEC)
    n_corners = (SPEC.squares[0] - 1) * (SPEC.squares[1] - 1)
    assert len(ids) >= 0.9 * n_corners
    err = px - v.project(INTR, LEFT, v.board_corners_screen_mm(SPEC)[ids])
    assert np.all(np.abs(err.mean(axis=0)) < 0.1)
    assert np.sqrt(np.mean(err**2)) < 0.25


def test_detect_empty_image():
    px, ids = v.detect(np.full((480, 640), 255, np.uint8), SPEC)
    assert px.shape == (0, 2) and ids.shape == (0,)


def calibration_views():
    views = [
        ((0, 300, -450), (0, 0), 0),
        ((250, 250, -400), (40, 0), 5),
        ((-250, 250, -400), (-40, 20), -5),
        ((0, -250, -450), (0, 30), 0),
        ((150, 50, -550), (80, 60), 0),
        ((-150, 350, -350), (-60, -50), 15),
        ((300, -100, -450), (0, 0), -10),
        ((-50, 150, -600), (100, -60), 0),
    ]
    return [v.look_at(CENTRE + c, CENTRE + [*a, 0], r) for c, a, r in views]


def test_calibrate_intrinsics_recovers_K(screen, tmp_path):
    images = [v.render_screen(screen, SPEC, INTR, p) for p in calibration_views()]
    intr = v.calibrate_intrinsics(images, SPEC)
    assert intr.image_size == (1920, 1080)
    assert intr.rms < 0.3
    assert abs(intr.K[0, 0] / F - 1) < 0.01 and abs(intr.K[1, 1] / F - 1) < 0.01
    assert abs(intr.K[0, 2] - 959.5) < 10 and abs(intr.K[1, 2] - 539.5) < 10
    assert np.all(np.abs(intr.dist[:2]) < 0.05)

    path = tmp_path / "cam0_intrinsics.json"
    intr.save(path)
    back = v.Intrinsics.load(path)
    assert np.allclose(back.K, intr.K) and np.allclose(back.dist, intr.dist)
    assert back.image_size == intr.image_size and back.rms == pytest.approx(intr.rms)


def test_calibrate_intrinsics_needs_views():
    with pytest.raises(ValueError), pytest.warns(UserWarning, match="only 0 board corners"):
        v.calibrate_intrinsics([np.full((480, 640), 255, np.uint8)], SPEC)


@pytest.mark.parametrize("true_pose", [LEFT, RIGHT], ids=["left", "right"])
def test_camera_pose_recovers_pose(screen, true_pose, tmp_path):
    img = v.render_screen(screen, SPEC, INTR, true_pose)
    pose = v.camera_pose(img, INTR, SPEC)
    assert np.linalg.norm(pose.center - true_pose.center) < 1.0
    assert rot_err_deg(pose.R, true_pose.R) < 0.2
    assert pose.rms < 0.3 and pose.n_points >= 36

    path = tmp_path / "cam_pose.json"
    pose.save(path)
    back = v.CameraPose.load(path)
    assert np.allclose(back.R, pose.R) and np.allclose(back.t, pose.t)
    assert back.n_points == pose.n_points


def test_camera_pose_without_board_raises():
    with pytest.raises(ValueError):
        v.camera_pose(np.full((1080, 1920), 255, np.uint8), INTR, SPEC)


def test_triangulate_with_pixel_noise():
    rng = np.random.default_rng(0)
    errors = []
    for _ in range(50):
        p = CENTRE + rng.uniform([-100, -80, -80], [100, 80, 0])
        obs = [
            (INTR, pose, v.project(INTR, pose, p)[0] + rng.normal(0, 0.3, 2))
            for pose in (LEFT, RIGHT)
        ]
        errors.append(np.linalg.norm(v.triangulate(obs) - p))
    assert np.max(errors) < 1.0


def test_triangulate_undistorts():
    intr = v.Intrinsics(K_TRUE, np.array([0.1, -0.2, 0.001, -0.001, 0.0]), 0.0, (1920, 1080))
    p = CENTRE + [50, -30, -40]
    obs = [(intr, pose, v.project(intr, pose, p)[0]) for pose in (LEFT, RIGHT)]
    assert np.linalg.norm(v.triangulate(obs) - p) < 1e-3
    with pytest.raises(ValueError):
        v.triangulate(obs[:1])


def test_triangulate_with_estimated_poses(screen):
    """End to end: both camera poses from rendered board views, then a point above the glass."""
    left = v.camera_pose(v.render_screen(screen, SPEC, INTR, LEFT), INTR, SPEC)
    right = v.camera_pose(v.render_screen(screen, SPEC, INTR, RIGHT), INTR, SPEC)
    rng = np.random.default_rng(1)
    for _ in range(20):
        p = CENTRE + rng.uniform([-100, -80, -80], [100, 80, 0])
        obs = [
            (INTR, est, v.project(INTR, true, p)[0]) for est, true in ((left, LEFT), (right, RIGHT))
        ]
        assert np.linalg.norm(v.triangulate(obs) - p) < 1.5


@pytest.mark.parametrize("z", [0.0, -40.0])
def test_ray_plane(z):
    p = CENTRE + [60, -25, z]
    hit = v.ray_plane(INTR, LEFT, v.project(INTR, LEFT, p)[0], z=z)
    assert np.allclose(hit, p, atol=1e-6)


def test_screen_mm_to_px_round_trip():
    for x_px, y_px in [(0, 0), (1366, 1024), (2731.5, 17.25)]:
        x_mm, y_mm = SPEC.px_to_mm(x_px, y_px)
        assert v.screen_mm_to_px(SPEC, x_mm, y_mm) == pytest.approx((x_px, y_px))
    assert v.screen_mm_to_normalised(SPEC, *SPEC.px_to_mm(1366, 512)) == pytest.approx((0.5, 0.25))


def test_detect_marker_centre():
    side, x0, y0, marker_id = 300, 900, 1200, 93
    screen = np.full((SPEC.screen_px[1], SPEC.screen_px[0]), 255, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, v.DICTIONARY))
    screen[y0 : y0 + side, x0 : x0 + side] = cv2.aruco.generateImageMarker(d, marker_id, side)
    img = v.render_screen(screen, SPEC, INTR, LEFT)
    centre = v.detect_marker(img, marker_id)
    assert centre is not None
    truth = v.project(INTR, LEFT, [*SPEC.px_to_mm(x0 + side / 2, y0 + side / 2), 0.0])[0]
    assert np.linalg.norm(np.array(centre) - truth) < 0.5
    assert v.detect_marker(img, 94) is None
    # and the located marker maps back to the right screen pixel through ray_plane
    hit = v.ray_plane(INTR, LEFT, centre)
    assert v.screen_mm_to_px(SPEC, hit[0], hit[1]) == pytest.approx((x0 + 150, y0 + 150), abs=3)


# -- degenerate and mismatched inputs (review of PR #32) -------------------------------------

ONE_ROW = np.arange(SPEC.squares[0] - 1)  # the 8 corners of the top row


def test_view_problem():
    two_rows = np.arange(2 * (SPEC.squares[0] - 1))
    assert v.view_problem(two_rows, SPEC, 6) is None
    assert "along a line" in v.view_problem(ONE_ROW, SPEC, 6)
    assert "only 5" in v.view_problem(np.arange(5), SPEC, 6)
    column = np.arange(SPEC.squares[1] - 1) * (SPEC.squares[0] - 1)
    assert "along a line" in v.view_problem(column, SPEC, 4)


def only_one_row(monkeypatch, which=lambda k: True):
    """Make `detect` keep only the top row of corners for the calls where which(k) is true."""
    real, calls = v.detect, []

    def detect(image, spec, refine_win=3):
        px, ids = real(image, spec, refine_win)
        calls.append(None)
        if which(len(calls) - 1):
            keep = np.isin(ids, ONE_ROW)
            return px[keep], ids[keep]
        return px, ids

    monkeypatch.setattr(v, "detect", detect)


def test_camera_pose_single_row_raises_not_nan(screen, monkeypatch):
    img = v.render_screen(screen, SPEC, INTR, LEFT)
    only_one_row(monkeypatch)
    with pytest.raises(ValueError, match="along a line"):
        v.camera_pose(img, INTR, SPEC)


def test_calibrate_intrinsics_skips_bad_views(screen, monkeypatch):
    images = [v.render_screen(screen, SPEC, INTR, p) for p in calibration_views()]
    only_one_row(monkeypatch, which=lambda k: k == 0)
    with pytest.warns(UserWarning) as record:
        intr = v.calibrate_intrinsics([None, *images], SPEC)
    assert intr.n_views == len(images) - 1
    assert len(record) == 2 and "unreadable" in str(record[0].message)
    assert "along a line" in str(record[1].message)
    assert abs(intr.K[0, 0] / F - 1) < 0.01


def test_calibrate_intrinsics_rejects_mixed_sizes(screen):
    img = v.render_screen(screen, SPEC, INTR, LEFT)
    with pytest.raises(ValueError, match="calibration is for"):
        v.calibrate_intrinsics([img, cv2.resize(img, (640, 360))], SPEC)


def test_camera_pose_rejects_other_image_size(screen):
    small = cv2.resize(v.render_screen(screen, SPEC, INTR, LEFT), (640, 480))
    with pytest.raises(ValueError, match="640x480"):
        v.camera_pose(small, INTR, SPEC)


def test_camera_pose_frames_averages_and_reports_spread(screen):
    rng = np.random.default_rng(2)
    clean = v.render_screen(screen, SPEC, INTR, LEFT)
    frames = [
        np.clip(clean + rng.normal(0, 4, clean.shape), 0, 255).astype(np.uint8) for _ in range(5)
    ]
    blank = np.full_like(clean, 255)
    pose, spread, used = v.camera_pose_frames([blank, *frames], INTR, SPEC)
    assert used == 5
    assert np.linalg.norm(pose.center - LEFT.center) < 1.0
    assert 0 <= spread < 2.0 and pose.rms < 0.5
    with pytest.raises(ValueError, match="no usable frame"):
        v.camera_pose_frames([blank], INTR, SPEC)


def test_save_creates_the_folder(tmp_path):
    path = tmp_path / "new" / "cam1_intrinsics.json"
    INTR.save(path)
    assert v.Intrinsics.load(path).image_size == (1920, 1080)


def test_sharpness_prefers_the_sharp_image(screen):
    img = v.render_screen(screen, SPEC, INTR, LEFT)
    assert v.sharpness(img) > 2 * v.sharpness(cv2.GaussianBlur(img, (9, 9), 3))


TOP = v.look_at(CENTRE + [0, 120, -500], CENTRE)


def test_triangulate_rejects_same_camera_twice():
    p = CENTRE + [10, 20, -30]
    obs = [(INTR, LEFT, v.project(INTR, LEFT, p)[0])] * 2
    with pytest.raises(ValueError, match="same camera"):
        v.triangulate(obs)


def test_triangulate_rejects_point_behind_cameras():
    obs = [(INTR, LEFT, (200.0, 540.0)), (INTR, RIGHT, (1720.0, 540.0))]
    with pytest.raises(ValueError, match="behind"):
        v.triangulate(obs)


def test_triangulate_robust_reports_agreement():
    p = CENTRE + [40, -20, -30]
    obs = [(INTR, pose, v.project(INTR, pose, p)[0]) for pose in (LEFT, RIGHT, TOP)]
    result = v.triangulate_robust(obs)
    assert result.used == (0, 1, 2) and result.reproj_px.max() < 1e-3
    assert np.linalg.norm(result.xyz - p) < 1e-3


def test_triangulate_robust_drops_an_outlier_with_three_cameras():
    p = CENTRE + [40, -20, -30]
    obs = [(INTR, pose, v.project(INTR, pose, p)[0]) for pose in (LEFT, RIGHT, TOP)]
    obs[1] = (INTR, RIGHT, obs[1][2] + [200, 150])  # a glare spot taken for the marker
    result = v.triangulate_robust(obs)
    assert result.used == (0, 2)
    assert np.linalg.norm(result.xyz - p) < 1e-3


def test_triangulate_robust_refuses_two_cameras_that_disagree():
    p = CENTRE + [40, -20, -30]
    obs = [(INTR, pose, v.project(INTR, pose, p)[0]) for pose in (LEFT, RIGHT)]
    obs[1] = (INTR, RIGHT, obs[1][2] + [200, 150])
    with pytest.raises(ValueError, match="disagree"):
        v.triangulate_robust(obs, max_reproj_px=10)


def test_triangulate_rejects_nan_without_bypass(monkeypatch):
    # If the final Gauss-Newton step (iteration 5 of 5) produces NaN, `(R @ X + t)[2] <= 1.0`
    # evaluates to False (NaN bypass) and triangulate() silently returns [nan, nan, nan]!
    p = CENTRE + [40, -20, -30]
    obs = [(INTR, pose, v.project(INTR, pose, p)[0]) for pose in (LEFT, RIGHT)]
    real_lstsq = v.np.linalg.lstsq
    calls = 0

    def lstsq_nan_on_last(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls < 5:
            return (np.array([1e-3, 0.0, 0.0]),)  # stay above 1e-6 so all 5 iterations run
        return (np.array([np.nan, np.nan, np.nan]),)

    monkeypatch.setattr(v.np.linalg, "lstsq", lstsq_nan_on_last)
    with pytest.raises(ValueError):
        v.triangulate(obs)
    assert real_lstsq is not None


def test_detect_marker_guards_degenerate_parallel_diagonals(monkeypatch):
    class FakeDetector:
        def __init__(self, _dict):
            pass

        def detectMarkers(self, _gray):  # noqa: N802
            collinear = np.array([[[[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]]]])
            return [collinear], np.array([[93]]), None

    monkeypatch.setattr(v.cv2.aruco, "ArucoDetector", FakeDetector)
    assert v.detect_marker(np.zeros((64, 64), np.uint8), 93) is None


def test_missing_aruco_or_charuco_detector_raises_clear_error(monkeypatch):
    monkeypatch.setattr(v.cv2, "aruco", None)
    with pytest.raises(RuntimeError, match="cv2.aruco"):
        v.charuco_board(SPEC)

    class OldAruco:
        DICT_5X5_100 = 0

        @staticmethod
        def getPredefinedDictionary(_id):  # noqa: N802
            return object()

    monkeypatch.setattr(v.cv2, "aruco", OldAruco)
    with pytest.raises(RuntimeError, match="CharucoDetector"):
        v.detect(np.zeros((64, 64), np.uint8), SPEC)


def test_intrinsics_focus_round_trip(tmp_path):
    intr = v.Intrinsics(K_TRUE, np.zeros(5), 0.12, (1920, 1080), 8, focus=45)
    path = tmp_path / "cam1_intrinsics.json"
    intr.save(path)
    back = v.Intrinsics.load(path)
    assert back.focus == 45
    # Legacy files without "focus" load with focus=None.
    legacy = intr.to_dict()
    legacy.pop("focus", None)
    assert v.Intrinsics.from_dict(legacy).focus is None

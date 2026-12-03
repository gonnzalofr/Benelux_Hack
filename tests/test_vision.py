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
    with pytest.raises(ValueError):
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

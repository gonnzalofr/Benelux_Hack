import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from benelux_hack import screen_camera as sc  # noqa: E402

SCREEN_W, SCREEN_H = 1280, 800
PADDED_FRAC = 0.2  # 160 px padded squares, 20 px cells
CAM_W, CAM_H = 1920, 1080

# Where the four screen corners land in the synthetic camera image (a tilted, off-centre view).
CAM_CORNERS = np.array([[420, 180], [1480, 230], [1420, 900], [350, 820]], dtype=np.float64)


def render_screen(with_markers=(0, 1, 2, 3)):
    """A fake tablet screen: gradient 'photo' with the corner markers pasted in."""
    xs = np.linspace(60, 200, SCREEN_W, dtype=np.uint8)
    img = np.tile(xs, (SCREEN_H, 1))
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    pad = round(PADDED_FRAC * min(SCREEN_W, SCREEN_H))
    origins = {0: (0, 0), 1: (SCREEN_W - pad, 0), 2: (SCREEN_W - pad, SCREEN_H - pad)}
    origins[3] = (0, SCREEN_H - pad)
    for marker_id in with_markers:
        x, y = origins[marker_id]
        tile = sc.make_marker_image(marker_id, pad)
        img[y : y + pad, x : x + pad] = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
    return img


def camera_view(screen, cam_corners=CAM_CORNERS, noise=3.0, seed=0):
    """Warp the screen into a fake camera frame; returns (frame, screen->camera homography)."""
    h_s2c = cv2.getPerspectiveTransform(
        sc.screen_corners(SCREEN_W, SCREEN_H).astype(np.float32), cam_corners.astype(np.float32)
    )
    frame = cv2.warpPerspective(screen, h_s2c, (CAM_W, CAM_H), borderValue=(40, 40, 40))
    frame = cv2.GaussianBlur(frame, (3, 3), 0)
    rng = np.random.default_rng(seed)
    frame = np.clip(frame + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
    return frame, h_s2c


@pytest.fixture
def layout():
    return sc.marker_layout(SCREEN_W, SCREEN_H, PADDED_FRAC)


def test_layout_matches_rendered_markers(layout):
    # Detect in the flat, unwarped screen: corners must equal the layout within 1 px.
    detected = sc.detect_markers(render_screen())
    assert sorted(detected) == [0, 1, 2, 3]
    for marker_id, quad in detected.items():
        assert np.abs(quad - layout[marker_id]).max() < 1.0


def test_homography_recovers_known_transform(layout):
    frame, h_s2c = camera_view(render_screen())
    fit = sc.estimate_homography(sc.detect_markers(frame), layout)
    assert fit is not None
    homography, rms, used = fit
    assert used == 4
    assert rms < 1.0

    screen_pts = np.array([[0, 0], [640, 400], [1280, 800], [100, 700], [1000, 50]], dtype=float)
    cam_pts = sc.apply_homography(h_s2c, screen_pts)
    assert np.abs(sc.camera_to_screen(homography, cam_pts) - screen_pts).max() < 2.0
    assert np.abs(sc.screen_to_camera(homography, screen_pts) - cam_pts).max() < 2.0


def test_two_markers_still_give_a_homography(layout):
    frame, h_s2c = camera_view(render_screen(with_markers=(0, 2)))
    fit = sc.estimate_homography(sc.detect_markers(frame), layout)
    assert fit is not None and fit[2] == 2
    screen_pts = np.array([[640, 400], [200, 200]], dtype=float)
    cam_pts = sc.apply_homography(h_s2c, screen_pts)
    assert np.abs(sc.camera_to_screen(fit[0], cam_pts) - screen_pts).max() < 3.0


def test_too_few_markers_returns_none(layout):
    frame, _ = camera_view(render_screen(with_markers=(1,)))
    assert sc.estimate_homography(sc.detect_markers(frame), layout) is None


def test_rectify_screen_gives_top_down_view(layout):
    screen = render_screen()
    frame, _ = camera_view(screen)
    homography, _, _ = sc.estimate_homography(sc.detect_markers(frame), layout)
    rect = sc.rectify_screen(frame, homography, SCREEN_W, SCREEN_H, scale=0.5)
    assert rect.shape[:2] == (SCREEN_H // 2, SCREEN_W // 2)
    # The rectified view of the gradient should be close to the original (centre region).
    ref = cv2.resize(screen, (SCREEN_W // 2, SCREEN_H // 2))
    diff = np.abs(rect[150:250, 200:440].astype(int) - ref[150:250, 200:440].astype(int))
    assert diff.mean() < 8


def test_moved_detection(layout):
    frame_a, _ = camera_view(render_screen(), seed=1)
    frame_b, _ = camera_view(render_screen(), seed=2)  # same pose, different noise
    shifted = CAM_CORNERS + np.array([12.0, -6.0])
    frame_c, _ = camera_view(render_screen(), shifted, seed=3)
    h_a, h_b, h_c = (
        sc.estimate_homography(sc.detect_markers(f), layout)[0] for f in (frame_a, frame_b, frame_c)
    )
    assert not sc.has_moved(h_a, h_b, SCREEN_W, SCREEN_H)
    assert sc.has_moved(h_a, h_c, SCREEN_W, SCREEN_H)
    assert sc.homography_shift(h_a, h_c, SCREEN_W, SCREEN_H) == pytest.approx(13.4, abs=2.0)


def test_camera_source_prefers_argument_then_env(tmp_path, monkeypatch):
    monkeypatch.delenv("CAMERA_INDEX", raising=False)
    monkeypatch.setattr(sc.config, "ENV_FILE", tmp_path / "missing.env")
    assert sc.camera_source("2") == 2
    assert sc.camera_source("/dev/video0") == "/dev/video0"
    monkeypatch.setenv("CAMERA_INDEX", "1")
    assert sc.camera_source() == 1
    monkeypatch.delenv("CAMERA_INDEX")
    with pytest.raises(RuntimeError, match="CAMERA_INDEX"):
        sc.camera_source()

"""Corner-marker screen detection (src/benelux_hack/screen_camera.py) on synthetic frames."""

import importlib.util
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from benelux_hack import screen_camera as sc  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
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


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_make_markers_writes_detectable_pngs(tmp_path):
    load_script("make_markers").main(tmp_path)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["m0.png", "m1.png", "m2.png", "m3.png"]
    for marker_id in sc.CORNER_IDS:
        tile = cv2.imread(str(tmp_path / f"m{marker_id}.png"), cv2.IMREAD_GRAYSCALE)
        assert tile.shape[0] == tile.shape[1]
        framed = cv2.copyMakeBorder(tile, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        assert sorted(sc.detect_markers(framed)) == [marker_id]


def test_camera_check_on_a_saved_frame(tmp_path, capsys):
    camera_check = load_script("camera_check")
    frame, _ = camera_view(render_screen())
    image, out = tmp_path / "frame.png", tmp_path / "out.png"
    cv2.imwrite(str(image), frame)
    args = ["--image", str(image), "--save", str(out), "--screen", str(SCREEN_W), str(SCREEN_H)]
    assert camera_check.main(args) == 0
    assert "markers found: [0, 1, 2, 3]" in capsys.readouterr().out
    assert cv2.imread(str(out)) is not None

    blank = tmp_path / "blank.png"
    cv2.imwrite(str(blank), np.full((CAM_H, CAM_W, 3), 40, dtype=np.uint8))
    assert camera_check.main(["--image", str(blank)]) == 2  # fewer than 2 markers
    assert camera_check.main(["--image", str(tmp_path / "missing.png")]) == 1
    bad_save = str(tmp_path / "no-such-folder" / "out.png")
    assert camera_check.main(["--image", str(image), "--save", bad_save]) == 1

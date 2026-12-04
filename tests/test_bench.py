import csv
import math
import random

import pytest

from benelux_hack.bench import (
    CALIBRATION_INSET_MM,
    IPAD_11,
    LOG_COLUMNS,
    Affine,
    AffineCorrector,
    MapCorrector,
    MeanOffsetCorrector,
    NoCorrection,
    ResidualMap,
    TrialLog,
    calibrate,
    distance,
    real_tablet,
    run_trial,
)
from benelux_hack.bench_sim import CENTRE_MM, SimTablet, nominal_frame
from benelux_hack.dobot import Workspace, WorkspaceError

RECOVERY_TAPS = 5  # the affine corrector is back under 1 mm this many taps after a bump


def tap_errors(tablet, corrector, trials, bump_at=None, seed=1):
    """Tap random targets on `tablet` (nominal frame); returns the error of every tap in mm."""
    frame = nominal_frame()
    targets = random.Random(seed)
    w, h = frame.size_px
    errors = []
    for trial in range(trials):
        if trial == bump_at:
            tablet.bump()
        target = frame.to_mm((targets.uniform(100, w - 100), targets.uniform(100, h - 100)))
        tap = lambda command: frame.to_mm(tablet.tap(command))  # noqa: E731
        errors.append(run_trial(trial, target, corrector, tap))
    return errors


def mean(values):
    return sum(values) / len(values)


def test_affine_fit_round_trips_corners():
    truth = Affine(0.0, -0.1135, 288.1, -0.1135, 0.0, 108.9)  # screen axes flipped onto the arm
    corners = nominal_frame().corners_px()
    fitted = Affine.fit(corners, [truth(p) for p in corners])
    for p in [*corners, (321.0, 987.0)]:
        assert fitted(p) == pytest.approx(truth(p), abs=1e-9)
        assert fitted.inverse()(fitted(p)) == pytest.approx(p, abs=1e-9)


def test_fit_rejects_collinear_points():
    with pytest.raises(ValueError):
        Affine.fit([(0, 0), (1, 1), (2, 2)], [(0, 0), (1, 1), (2, 2)])


def test_calibration_absorbs_mounting_error():
    tablet = SimTablet(offset_mm=(4.0, -3.0), rotation_deg=2.0, nonlinearity_mm=0.0, noise_mm=0.0)
    frame = calibrate(tablet.tap, nominal_frame())
    for command in [(200.0, 30.0), (250.0, -60.0)]:
        assert frame.to_mm(tablet.tap(command)) == pytest.approx(command, abs=1e-6)


def test_affine_command_lands_on_target_under_its_own_model():
    corrector = AffineCorrector(centre=CENTRE_MM)
    corrector.theta_x[:] = [1.0, -2.0, 3.0]
    corrector.theta_y[:] = [2.5, 0.5, -1.0]
    target = (240.0, 40.0)
    assert corrector.predict(corrector.command(target)) == pytest.approx(target)


def test_affine_corrector_converges_on_offset_and_rotation():
    def tablet():
        return SimTablet(offset_mm=(4.0, -3.0), rotation_deg=2.0, scale=1.0, nonlinearity_mm=0.0)

    assert mean(tap_errors(tablet(), NoCorrection(), 60)[-20:]) > 4.0
    errors = tap_errors(tablet(), AffineCorrector(centre=CENTRE_MM), 60)
    assert mean(errors[-20:]) < 1.0


def test_affine_corrector_recovers_after_bump():
    errors = tap_errors(SimTablet(), AffineCorrector(centre=CENTRE_MM), 160, bump_at=100)
    assert max(errors[100:103]) > 2.0  # the bump is visible
    assert mean(errors[100 + RECOVERY_TAPS : 130]) < 1.0


def test_mean_offset_corrector_removes_a_pure_offset():
    tablet = SimTablet(offset_mm=(4.0, -3.0), rotation_deg=0.0, scale=1.0, nonlinearity_mm=0.0)
    assert mean(tap_errors(tablet, MeanOffsetCorrector(), 40)[-20:]) < 1.0


def map_corrector():
    grid = ResidualMap(*nominal_frame().bounds_mm())
    return MapCorrector(AffineCorrector(centre=CENTRE_MM), grid)


def test_residual_map_is_bilinear_between_centres_and_flat_outside():
    grid = ResidualMap((0.0, 0.0), (20.0, 10.0), cells=(2, 1))  # centres at x = 5 and x = 15
    grid.values = [[1.0, 0.0], [3.0, 2.0]]
    assert grid.value((10.0, 5.0)) == pytest.approx((2.0, 1.0))  # halfway
    assert grid.value((-50.0, 5.0)) == pytest.approx((1.0, 0.0))  # held at the edge value
    assert grid.value((99.0, 99.0)) == pytest.approx((3.0, 2.0))


def test_residual_map_learns_a_constant_error():
    grid = ResidualMap((0.0, 0.0), (100.0, 100.0), cells=(4, 4))
    points = random.Random(0)
    for _ in range(400):
        grid.update((points.uniform(0, 100), points.uniform(0, 100)), (0.8, -0.5))
    assert grid.value((50.0, 50.0)) == pytest.approx((0.8, -0.5), abs=0.01)


def test_residual_map_rejects_bad_shapes():
    with pytest.raises(ValueError):
        ResidualMap((0.0, 0.0), (0.0, 10.0))
    with pytest.raises(ValueError):
        ResidualMap((0.0, 0.0), (10.0, 10.0), cells=(0, 3))


def test_map_corrector_beats_affine_on_the_arm_error_field():
    def tablet():
        return SimTablet(nonlinearity_mm=1.0)

    affine = tap_errors(tablet(), AffineCorrector(centre=CENTRE_MM), 400)
    mapped = tap_errors(tablet(), map_corrector(), 400)
    assert mean(mapped[-100:]) < mean(affine[-100:]) - 0.1


def test_map_corrector_recovers_after_bump_and_keeps_the_map():
    corrector = map_corrector()
    errors = tap_errors(SimTablet(), corrector, 360, bump_at=300)
    learned = [list(v) for v in corrector.map.values]
    assert max(errors[300:303]) > 2.0  # the bump is visible
    assert mean(errors[300 + RECOVERY_TAPS : 340]) < 1.0
    assert any(abs(v) > 0.1 for cell in learned for v in cell)  # the map survived the bump


def test_trial_log_writes_plan_columns(tmp_path):
    path = tmp_path / "results" / "trials.csv"
    with TrialLog(path) as log:
        error = log.write(7, (100.0, 50.0), (99.0, 51.0), (103.0, 54.0), at=12.5)
    assert error == pytest.approx(5.0)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert tuple(rows[0]) == LOG_COLUMNS
    assert rows[0]["trial_id"] == "7"
    assert float(rows[0]["command_x_mm"]) == 99.0
    assert float(rows[0]["error_mm"]) == pytest.approx(distance((103.0, 54.0), (100.0, 50.0)))
    assert rows[0]["time"] == "12.500"


def test_trial_log_refuses_existing_non_default_csv_but_keeps_default_rerun_behavior(
    tmp_path, monkeypatch
):
    from benelux_hack import bench as bench_mod

    # Non-default timestamped CSV from a printed plan must fail cleanly instead of truncating or
    # silently diverging from printed live_chart.py / bench_fit commands.
    planned = tmp_path / "trials_affine_20261204_0910.csv"
    with TrialLog(planned) as first:
        first.write(1, (220.0, 0.0), (220.0, 0.0), (221.0, 0.0), at=1.0)
    first_bytes = planned.read_bytes()

    with pytest.raises(FileExistsError, match="already exists and will not be overwritten"):
        TrialLog(planned)

    assert planned.read_bytes() == first_bytes
    assert sorted(p.name for p in tmp_path.iterdir()) == ["trials_affine_20261204_0910.csv"]

    # Reruns of the default log (DEFAULT_LOG) still overwrite as before.
    default_log = tmp_path / "default_trials.csv"
    monkeypatch.setattr(bench_mod, "DEFAULT_LOG", default_log)
    with TrialLog(default_log) as run1:
        run1.write(1, (220.0, 0.0), (220.0, 0.0), (221.0, 0.0), at=1.0)
    with TrialLog(default_log) as run2:
        assert run2.path == default_log
        run2.write(2, (220.0, 0.0), (220.0, 0.0), (220.2, 0.0), at=2.0)
    rows = list(csv.DictReader(default_log.open(encoding="utf-8")))
    assert [r["trial_id"] for r in rows] == ["2"]


def test_residual_map_rejects_a_memory_shorter_than_one_tap():
    with pytest.raises(ValueError, match="memory"):
        ResidualMap((0.0, 0.0), (10.0, 10.0), cells=(1, 1), memory=0.5)
    grid = ResidualMap((0.0, 0.0), (10.0, 10.0), cells=(1, 1), memory=1.0)
    grid.update((5.0, 5.0), (1.0, 0.0))
    assert grid.value((5.0, 5.0)) == pytest.approx((1.0, 0.0))  # no overshoot


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), float("inf"), float("-inf")])
def test_affine_corrector_rejects_invalid_guard_limits(bad):
    with pytest.raises(ValueError, match="max_correction_mm"):
        AffineCorrector(centre=CENTRE_MM, max_correction_mm=bad)
    with pytest.raises(ValueError, match="max_outlier_mm"):
        AffineCorrector(centre=CENTRE_MM, max_outlier_mm=bad)


def test_affine_corrector_ignores_outlier_touch():
    corrector = AffineCorrector(centre=CENTRE_MM)
    tablet = SimTablet(offset_mm=(3.0, -2.0), rotation_deg=1.0, nonlinearity_mm=0.0, noise_mm=0.0)
    tap_errors(tablet, corrector, 15)
    theta_x = list(corrector.theta_x)
    theta_y = list(corrector.theta_y)
    cov = [list(row) for row in corrector.cov]
    taps = corrector.taps_since_reset

    corrector.update((220.0, 0.0), (260.0, 10.0))  # > 25 mm away (e.g. stray palm touch)

    assert corrector.theta_x == theta_x
    assert corrector.theta_y == theta_y
    assert corrector.cov == cov
    assert corrector.taps_since_reset == taps

    unbounded = AffineCorrector(centre=CENTRE_MM, max_outlier_mm=None)
    unbounded.update((220.0, 0.0), (260.0, 10.0))
    assert unbounded.taps_since_reset == 1
    assert unbounded.theta_x[2] > 0.0


def test_map_corrector_ignores_outlier_touch():
    corrector = map_corrector()
    tap_errors(SimTablet(), corrector, 30)
    assert corrector.base.taps_since_reset > corrector.settle_taps

    theta_x = list(corrector.base.theta_x)
    theta_y = list(corrector.base.theta_y)
    cov = [list(row) for row in corrector.base.cov]
    taps = corrector.base.taps_since_reset
    values = [list(v) for v in corrector.map.values]
    weights = list(corrector.map.weights)

    corrector.update((220.0, 0.0), (260.0, 0.0))  # > 25 mm outlier

    assert corrector.base.theta_x == theta_x
    assert corrector.base.theta_y == theta_y
    assert corrector.base.cov == cov
    assert corrector.base.taps_since_reset == taps
    assert corrector.map.values == values
    assert corrector.map.weights == weights

    # Boundary case: raw distance <= limit, but the map's prediction puts innovation over limit.
    corrector.map.values = [[-5.0, 0.0] for _ in corrector.map.values]
    values = [list(v) for v in corrector.map.values]
    corrector.update((220.0, 0.0), (244.0, 0.0))  # raw 24 mm, innovation ~26 mm > 25 mm
    assert corrector.base.taps_since_reset == taps
    assert corrector.map.values == values
    assert corrector.map.weights == weights


def test_affine_corrector_clamps_runaway_correction():
    target = (220.0, 10.0)
    corrector = AffineCorrector(centre=CENTRE_MM, max_correction_mm=15.0)
    corrector.theta_x[:] = [0.0, 0.0, -30.0]
    corrector.theta_y[:] = [0.0, 0.0, -40.0]  # unclamped correction is (+30, +40), length 50 mm
    cmd = corrector.command(target)
    assert distance(cmd, target) == pytest.approx(15.0)
    assert cmd == pytest.approx((229.0, 22.0))  # direction (3/5, 4/5) preserved

    unclamped = AffineCorrector(centre=CENTRE_MM, max_correction_mm=None)
    unclamped.theta_x[:] = [0.0, 0.0, -30.0]
    unclamped.theta_y[:] = [0.0, 0.0, -40.0]
    assert unclamped.command(target) == pytest.approx((250.0, 50.0))


def test_map_corrector_clamps_combined_correction():
    grid = ResidualMap(*nominal_frame().bounds_mm())
    grid.values = [[-10.0, 0.0] for _ in grid.values]
    base = AffineCorrector(centre=CENTRE_MM, max_correction_mm=15.0)
    base.theta_x[:] = [0.0, 0.0, -10.0]  # combined with map would request +20 mm
    corrector = MapCorrector(base, grid)
    target = (220.0, 0.0)
    cmd = corrector.command(target)
    assert distance(cmd, target) == pytest.approx(15.0)
    assert cmd == pytest.approx((235.0, 0.0))


def test_affine_corrector_singular_matrix_falls_back_to_target():
    target = (240.0, 20.0)
    corrector = AffineCorrector(centre=CENTRE_MM)
    corrector.theta_x[:] = [-corrector.scale, 0.0, 5.0]  # det == 0
    assert corrector.command(target) == target

    corrector.theta_x[:] = [-corrector.scale * (1.0 - 1e-7), 0.0, 5.0]  # |det| < 1e-6
    assert corrector.command(target) == target


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), float("inf"), float("-inf")])
def test_mean_offset_corrector_rejects_invalid_guard_limits(bad):
    with pytest.raises(ValueError, match="max_correction_mm"):
        MeanOffsetCorrector(max_correction_mm=bad)
    with pytest.raises(ValueError, match="max_outlier_mm"):
        MeanOffsetCorrector(max_outlier_mm=bad)


def test_mean_offset_corrector_clamps_and_skips_outliers():
    target = (220.0, 0.0)
    corrector = MeanOffsetCorrector(max_correction_mm=1.0, max_outlier_mm=5.0)

    # Touch 10 mm away exceeds max_outlier_mm=5: skipped, offset unchanged, counter incremented.
    corrector.update(target, (230.0, 0.0))
    assert corrector.offset == (0.0, 0.0)
    assert corrector.skipped_outliers == 1

    # Non-finite touch is also skipped.
    corrector.update(target, (float("nan"), 0.0))
    assert corrector.offset == (0.0, 0.0)
    assert corrector.skipped_outliers == 2

    # Valid touch updates offset without incrementing skipped_outliers.
    corrector.update(target, (222.0, 0.0))
    assert corrector.offset == pytest.approx((0.6, 0.0))
    assert corrector.skipped_outliers == 2

    # Command is clamped to max_correction_mm=1.0 while preserving direction.
    corrector.offset = (-3.0, -4.0)
    cmd = corrector.command(target)
    assert distance(cmd, target) == pytest.approx(1.0)
    assert cmd == pytest.approx((220.6, 0.8))

    # Unbounded mode allows large finite touches/corrections, but still skips NaN touches/state.
    unbounded = MeanOffsetCorrector(max_correction_mm=None, max_outlier_mm=None)
    unbounded.update(target, (float("nan"), 0.0))
    assert unbounded.offset == (0.0, 0.0)
    assert unbounded.skipped_outliers == 1
    unbounded.update(target, (230.0, 0.0))
    assert unbounded.offset == pytest.approx((3.0, 0.0))
    unbounded.offset = (-30.0, -40.0)
    assert unbounded.command(target) == pytest.approx((250.0, 40.0))
    unbounded.offset = (float("nan"), 0.0)
    assert unbounded.command(target) == target


@pytest.mark.parametrize("bad", [0.0, -2.0, float("nan"), float("inf"), float("-inf")])
def test_affine_corrector_rejects_invalid_jump_mm(bad):
    with pytest.raises(ValueError, match="jump_mm"):
        AffineCorrector(centre=CENTRE_MM, jump_mm=bad)


def test_affine_corrector_non_finite_theta_falls_back_even_when_unclamped():
    target = (240.0, 20.0)
    corrector = AffineCorrector(centre=CENTRE_MM, max_correction_mm=None)
    corrector.theta_x[2] = float("nan")
    assert corrector.command(target) == target
    corrector.theta_x[2] = float("inf")
    assert corrector.command(target) == target


def test_affine_and_map_skip_nan_touch_and_count_skipped_outliers():
    affine = AffineCorrector(centre=CENTRE_MM)
    affine.update((220.0, 0.0), (260.0, 0.0))
    affine.update((220.0, 0.0), (float("nan"), 0.0))
    assert affine.skipped_outliers == 2
    assert affine.taps_since_reset == 0
    assert affine.theta_x == [0.0, 0.0, 0.0]

    unbounded_affine = AffineCorrector(centre=CENTRE_MM, max_outlier_mm=None)
    unbounded_affine.update((220.0, 0.0), (float("nan"), 0.0))
    assert unbounded_affine.skipped_outliers == 1
    assert unbounded_affine.taps_since_reset == 0
    assert unbounded_affine.theta_x == [0.0, 0.0, 0.0]

    mapped = map_corrector()
    mapped.update((220.0, 0.0), (260.0, 0.0))
    mapped.update((220.0, 0.0), (float("nan"), 0.0))
    assert mapped.skipped_outliers == 2
    assert mapped.base.taps_since_reset == 0
    assert all(w == 0.0 for w in mapped.map.weights)

    unbounded_mapped = MapCorrector(
        AffineCorrector(centre=CENTRE_MM, max_outlier_mm=None),
        ResidualMap(*nominal_frame().bounds_mm()),
    )
    unbounded_mapped.update((220.0, 0.0), (float("nan"), 0.0))
    assert unbounded_mapped.skipped_outliers == 1
    assert unbounded_mapped.base.taps_since_reset == 0


def test_ipad_geometry():
    assert IPAD_11.mm_per_px == pytest.approx(25.4 / 264)
    assert IPAD_11.size_mm == pytest.approx((227.1, 157.8), abs=0.05)
    frame = IPAD_11.frame()
    w, h = frame.size_px
    assert frame.to_mm((w / 2, h / 2)) == pytest.approx((220.0, 0.0))
    # Screen top (y px = 0) is away from the arm, screen right is arm -y.
    assert frame.to_mm((0.0, 0.0)) == pytest.approx((220.0 + 157.8 / 2, 227.1 / 2), abs=0.05)


def test_ipad_calibration_corners_are_inside_the_dobot_workspace():
    frame = IPAD_11.frame()
    workspace = Workspace()
    corners = [frame.to_mm(p) for p in frame.corners_px(IPAD_11.px(CALIBRATION_INSET_MM))]
    for x, y in corners:
        workspace.check(x, y, 0.0, z_floor=-80.0)
    # Without the inset, both the far corners (reach 320 > 310 mm) and the near corners
    # (x = 141 < 150 mm) fall outside the workspace: the inset is load-bearing for both.
    raw_corners = [frame.to_mm(p) for p in frame.corners_px()]
    for x, y in raw_corners[:2]:  # top-left and top-right (far corners)
        with pytest.raises(WorkspaceError, match="reach"):
            workspace.check(x, y, 0.0, z_floor=-80.0)
    for x, y in raw_corners[2:]:  # bottom-right and bottom-left (near corners)
        with pytest.raises(WorkspaceError, match="x="):
            workspace.check(x, y, 0.0, z_floor=-80.0)


def test_ipad_calibration_fits_offset_rotation_and_scale():
    guess = IPAD_11.frame()
    # Real tablet shifted by (8, -6) mm, rotated 3 deg, 1.5% scale error.
    angle = math.radians(3.0)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    scale = 1.015
    cx, cy = CENTRE_MM

    def real_touch_px(cmd_mm):
        dx, dy = cmd_mm[0] - cx - 8.0, cmd_mm[1] - cy + 6.0
        local = (cx + (cos_a * dx + sin_a * dy) / scale, cy + (-sin_a * dx + cos_a * dy) / scale)
        return guess.to_px(local)

    fitted = calibrate(real_touch_px, guess, inset_px=IPAD_11.px(CALIBRATION_INSET_MM))
    for test_cmd in ((180.0, -50.0), (220.0, 0.0), (265.0, 60.0)):
        assert fitted.to_mm(real_touch_px(test_cmd)) == pytest.approx(test_cmd, abs=1e-6)


def test_corners_px_and_tablet_geometry_reject_invalid_values():
    frame = IPAD_11.frame()
    with pytest.raises(ValueError, match="inset"):
        frame.corners_px(-1.0)
    with pytest.raises(ValueError, match="inset"):
        frame.corners_px(frame.size_px[1] / 2)  # collapses opposite edges
    with pytest.raises(ValueError, match="inset"):
        frame.corners_px(float("nan"))

    from benelux_hack.bench import TabletGeometry

    with pytest.raises(ValueError, match="size"):
        TabletGeometry((0, 100), 0.1)
    with pytest.raises(ValueError, match="pitch"):
        TabletGeometry((100, 100), 0.0)
    with pytest.raises(ValueError, match="pitch"):
        TabletGeometry((100, 100), float("inf"))


def test_real_tablet_reads_tablet_ppi(monkeypatch, tmp_path):
    from benelux_hack import config

    # Point config at a missing .env so this laptop's .env never leaks into the test.
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.delenv("TABLET_PPI", raising=False)
    assert real_tablet() == IPAD_11
    monkeypatch.setenv("TABLET_PPI", "132")
    tablet = real_tablet()
    assert tablet.size_px == IPAD_11.size_px
    assert tablet.mm_per_px == pytest.approx(25.4 / 132)
    for bad, pattern in (
        ("lots", "TABLET_PPI"),
        ("-1", "ppi"),
        ("0", "ppi"),
        ("nan", "ppi"),
        ("inf", "ppi"),
    ):
        monkeypatch.setenv("TABLET_PPI", bad)
        with pytest.raises(ValueError, match=pattern):
            real_tablet()


@pytest.mark.parametrize(
    "affine",
    [
        Affine(1.0, 2.0, 0.0, 2.0, 4.0, 0.0),  # det == 0
        Affine(0.0, 0.0, 1.0, 0.0, 0.0, 2.0),  # zero matrix
        Affine(float("nan"), 0.0, 0.0, 0.0, 1.0, 0.0),
        Affine(float("inf"), 0.0, 0.0, 0.0, 1.0, 0.0),
    ],
)
def test_affine_inverse_rejects_singular_or_non_finite_transform(affine):
    with pytest.raises(ValueError, match="singular|finite"):
        affine.inverse()


def test_tablet_frame_from_dict_and_save_validate_and_write_atomically(tmp_path):
    from benelux_hack.bench import TabletFrame

    valid = IPAD_11.frame()
    saved = valid.save(tmp_path / "tablet_frame.json")
    loaded = TabletFrame.load(saved)
    assert loaded == valid

    # Non-finite coefficients refuse to serialize (allow_nan=False).
    bad_frame = TabletFrame(Affine(float("nan"), 0.0, 0.0, 0.0, 1.0, 0.0), (100, 100))
    with pytest.raises(ValueError):
        bad_frame.save(tmp_path / "bad_frame.json")
    assert not (tmp_path / "bad_frame.json").exists()

    # Corrupt dicts are rejected cleanly with ValueError.
    good_d = valid.to_dict()
    bad_dicts = [
        {"px_to_mm": {**good_d["px_to_mm"], "a": float("nan")}, "size_px": [2360, 1640]},
        {"px_to_mm": {**good_d["px_to_mm"], "b": True}, "size_px": [2360, 1640]},
        {"px_to_mm": good_d["px_to_mm"], "size_px": [0, 1640]},
        {"px_to_mm": good_d["px_to_mm"], "size_px": [2360, -10]},
        {"px_to_mm": good_d["px_to_mm"], "size_px": [True, 1640]},
        {"px_to_mm": good_d["px_to_mm"], "size_px": [2360]},
    ]
    for bad in bad_dicts:
        with pytest.raises(ValueError):
            TabletFrame.from_dict(bad)


@pytest.mark.parametrize("bad_alpha", [0.0, -0.1, 1.5, float("nan"), float("inf"), True, False])
def test_mean_offset_corrector_rejects_invalid_alpha(bad_alpha):
    with pytest.raises(ValueError, match="alpha"):
        MeanOffsetCorrector(alpha=bad_alpha)


@pytest.mark.parametrize(
    ("kwargs", "pattern"),
    [
        ({"centre": (float("nan"), 0.0)}, "centre"),
        ({"centre": (True, 0.0)}, "centre"),
        ({"scale_mm": 0.0}, "scale_mm"),
        ({"scale_mm": -10.0}, "scale_mm"),
        ({"scale_mm": float("nan")}, "scale_mm"),
        ({"scale_mm": True}, "scale_mm"),
        ({"forgetting": 0.0}, "forgetting"),
        ({"forgetting": 1.05}, "forgetting"),
        ({"forgetting": float("nan")}, "forgetting"),
        ({"forgetting": True}, "forgetting"),
        ({"prior": 0.0}, "prior"),
        ({"prior": -5.0}, "prior"),
        ({"prior": float("inf")}, "prior"),
        ({"prior": True}, "prior"),
        ({"jump_mm": True}, "jump_mm"),
        ({"max_correction_mm": True}, "max_correction_mm"),
        ({"max_outlier_mm": False}, "max_outlier_mm"),
    ],
)
def test_affine_corrector_rejects_invalid_hyperparameters(kwargs, pattern):
    params = {"centre": CENTRE_MM, **kwargs}
    with pytest.raises(ValueError, match=pattern):
        AffineCorrector(**params)


def test_bench_huge_int_overflow_raises_value_error():
    huge = 10**400
    with pytest.raises(ValueError, match="scale_mm"):
        AffineCorrector(centre=CENTRE_MM, scale_mm=huge)
    with pytest.raises(ValueError, match="alpha"):
        MeanOffsetCorrector(alpha=huge)
    with pytest.raises(ValueError, match="max_correction_mm"):
        AffineCorrector(centre=CENTRE_MM, max_correction_mm=huge)


def test_tablet_frame_save_overwrites_retries_permission_error_and_cleans_up_tmp(
    tmp_path, monkeypatch
):
    import os

    from benelux_hack.bench import TabletFrame

    target = tmp_path / "tablet_frame.json"
    first = IPAD_11.frame(centre_mm=(210.0, -5.0))
    second = IPAD_11.frame(centre_mm=(225.0, 10.0))

    # Overwrite existing file cleanly with no leftover temp files.
    first.save(target)
    second.save(target)
    assert TabletFrame.load(target) == second
    assert [p.name for p in tmp_path.iterdir()] == ["tablet_frame.json"]

    # Transient Windows PermissionError on os.replace retries and succeeds.
    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src, dst):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("file briefly held by reader")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    first.save(target)
    assert calls["n"] == 3
    assert TabletFrame.load(target) == first
    assert [p.name for p in tmp_path.iterdir()] == ["tablet_frame.json"]

    # Persistent failure preserves the existing file and unlinks temp file.
    def always_fail(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", always_fail)
    with pytest.raises(OSError, match="replace failed"):
        second.save(target)
    assert TabletFrame.load(target) == first
    assert [p.name for p in tmp_path.iterdir()] == ["tablet_frame.json"]


def test_trial_log_appends_timing_columns_after_the_plan_columns(tmp_path):
    from benelux_hack import bench as bench_mod

    path = tmp_path / "trials.csv"
    assert LOG_COLUMNS[: len(bench_mod.BASE_LOG_COLUMNS)] == bench_mod.BASE_LOG_COLUMNS
    assert bench_mod.BASE_LOG_COLUMNS[-1] == "time"  # the old columns, unchanged and first
    with TrialLog(path) as log:
        log.write(1, (0.0, 0.0), (0.0, 0.0), (1.0, 0.0))  # no timing: all empty but cycle
        assert log.last_timing == {}
        timing = {"next": 0.05, "arm": 4.0, "press": float("nan"), "touch": -1.0, "bogus": 3}
        log.write(2, (0.0, 0.0), (0.0, 0.0), (1.0, 0.0), timing=timing)
        assert log.last_timing["arm"] == 4.0 and "press" not in log.last_timing
        log.write(3, (0.0, 0.0), (0.0, 0.0), (1.0, 0.0), timing={"next": "x"})  # never raises
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert all(len(r) == len(LOG_COLUMNS) for r in rows)  # every row has every column
    assert [rows[0][c] for c in bench_mod.TIMING_COLUMNS] == [""] * len(bench_mod.TIMING_COLUMNS)
    assert rows[1]["t_next_s"] == "0.050" and rows[1]["t_arm_s"] == "4.000"
    assert rows[1]["t_press_s"] == rows[1]["t_touch_s"] == ""  # NaN and negative are dropped
    assert float(rows[1]["t_cycle_s"]) >= 0.0 and rows[2]["t_next_s"] == ""


def test_run_trial_hands_the_timing_to_the_log_and_old_logs_still_work(tmp_path):
    from benelux_hack import bench as bench_mod

    timing: dict[str, float] = {}

    def tap(command):
        timing["arm"] = 1.25  # filled during the tap, read when the row is written
        return command

    path = tmp_path / "trials.csv"
    with TrialLog(path) as log:
        run_trial(1, (10.0, 0.0), NoCorrection(), tap, log, timing=timing)
    assert next(csv.DictReader(path.open(encoding="utf-8")))["t_arm_s"] == "1.250"

    class OldLog:  # a duck-typed log without the timing parameter
        def write(self, trial_id, target, command, touch):
            return 0.5

    assert run_trial(2, (10.0, 0.0), NoCorrection(), tap, OldLog()) == 0.5
    line = bench_mod.timing_summary([{"arm": 1.0, "next": 0.1}, {"arm": 3.0}])
    assert "arm 2.00" in line and "next 0.10" in line and "2 trials" in line
    assert "unavailable" in bench_mod.timing_summary(None)  # type: ignore[arg-type]


def test_run_trial_scores_against_truth_but_aims_at_target():
    """Camera targets: the arm aims at the camera point, the log scores the app's own target."""
    from benelux_hack.bench import MeanOffsetCorrector, run_trial

    aimed: list = []

    def tap(command):
        aimed.append(command)
        return command  # a perfect arm lands exactly where it was sent

    error = run_trial(1, (10.0, 0.0), MeanOffsetCorrector(), tap, truth=(13.0, 4.0))
    assert aimed == [(10.0, 0.0)]  # aimed at the camera point
    assert error == 5.0  # scored against the app's target: the 3-4-5 camera error shows

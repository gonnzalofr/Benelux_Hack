import csv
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


def test_residual_map_rejects_a_memory_shorter_than_one_tap():
    with pytest.raises(ValueError, match="memory"):
        ResidualMap((0.0, 0.0), (10.0, 10.0), cells=(1, 1), memory=0.5)
    grid = ResidualMap((0.0, 0.0), (10.0, 10.0), cells=(1, 1), memory=1.0)
    grid.update((5.0, 5.0), (1.0, 0.0))
    assert grid.value((5.0, 5.0)) == pytest.approx((1.0, 0.0))  # no overshoot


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
    # Without the inset the near edge (x = 141 mm) is outside the box: the inset is load-bearing.
    with pytest.raises(WorkspaceError):
        for x, y in (frame.to_mm(p) for p in frame.corners_px()):
            workspace.check(x, y, 0.0, z_floor=-80.0)


def test_real_tablet_reads_tablet_ppi(monkeypatch):
    monkeypatch.setenv("TABLET_PPI", "132")
    tablet = real_tablet()
    assert tablet.size_px == IPAD_11.size_px
    assert tablet.mm_per_px == pytest.approx(25.4 / 132)
    monkeypatch.setenv("TABLET_PPI", "lots")
    with pytest.raises(ValueError, match="TABLET_PPI"):
        real_tablet()
    monkeypatch.setenv("TABLET_PPI", "-1")
    with pytest.raises(ValueError, match="ppi"):
        real_tablet()

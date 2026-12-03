import csv
import random

import pytest

from benelux_hack.bench import (
    LOG_COLUMNS,
    Affine,
    AffineCorrector,
    MeanOffsetCorrector,
    NoCorrection,
    TrialLog,
    calibrate,
    distance,
    run_trial,
)
from benelux_hack.bench_sim import CENTRE_MM, SimTablet, nominal_frame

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

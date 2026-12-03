import csv

import pytest

from benelux_hack.bench import AffineCorrector, TrialLog, run_trial
from benelux_hack.bench_live import live_tap
from benelux_hack.bench_sim import SimTablet, nominal_frame


class FakeAppClient:
    def __init__(self, screen_px):
        self.screen_px = screen_px
        self.current_trial = None
        self._touches = {}

    def next_trial(self, target=None):
        trial_id = 1 if self.current_trial is None else self.current_trial["trial_id"] + 1
        targets = ((0.5, 0.4), (0.42, 0.58), (0.63, 0.51))
        target_x, target_y = targets[(trial_id - 1) % len(targets)]
        self.current_trial = {
            "trial_id": trial_id,
            "target": target or {"x": target_x, "y": target_y},
        }
        return self.current_trial

    def post_touch(self, trial_id, touch_px, screen_px):
        self.screen_px = screen_px
        self._touches[trial_id] = touch_px

    def wait_for_touch(self, trial_id, timeout_s):
        try:
            return self._touches.pop(trial_id)
        except KeyError as error:
            raise TimeoutError(f"missing touch for trial {trial_id}") from error


def test_simulated_trials_log_real_error_values(tmp_path):
    frame = nominal_frame()
    tablet = SimTablet(seed=17)
    app = FakeAppClient(frame.size_px)
    corrector = AffineCorrector(centre=frame.to_mm((frame.size_px[0] / 2, frame.size_px[1] / 2)))
    tap = live_tap(tablet, app, frame, simulated=True)
    log_path = tmp_path / "trials.csv"

    with TrialLog(log_path) as log:
        errors = []
        for _ in range(3):
            trial = app.next_trial()
            x, y = trial["target"]["x"], trial["target"]["y"]
            target_mm = frame.to_mm((x * frame.size_px[0], y * frame.size_px[1]))
            errors.append(run_trial(trial["trial_id"], target_mm, corrector, tap, log))

    with log_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 3
    assert [int(row["trial_id"]) for row in rows] == [1, 2, 3]
    assert all(float(row["error_mm"]) > 0 for row in rows)
    assert all(error > 0 for error in errors)


def test_missing_touch_raises_without_logging_a_fake_trial(tmp_path):
    frame = nominal_frame()
    app = FakeAppClient(frame.size_px)
    trial = app.next_trial()

    class Arm:
        def tap(self, x, y):
            return None

    def wait_for_touch(trial_id, timeout_s):
        raise TimeoutError(f"no tablet touch received for trial {trial_id}")

    app.wait_for_touch = wait_for_touch
    tap = live_tap(Arm(), app, frame, timeout_s=0.01)
    log_path = tmp_path / "trials.csv"
    target_mm = frame.to_mm((frame.size_px[0] / 2, frame.size_px[1] / 2))

    with TrialLog(log_path) as log:
        with pytest.raises(TimeoutError, match="no tablet touch received"):
            run_trial(trial["trial_id"], target_mm, AffineCorrector(target_mm), tap, log)

    with log_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert rows == []

import builtins
import csv
import importlib.util
import sys
from pathlib import Path

import pytest
from test_dobot import TABLET, FakeDevice, make_arm

from benelux_hack import config
from benelux_hack.dobot import Workspace

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dobot_grid_test.py"


def load():
    spec = importlib.util.spec_from_file_location("dobot_grid_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["dobot_grid_test"] = module
    spec.loader.exec_module(module)
    return module


grid = load()


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch):
    """Ignore this laptop's .env: each test sets the tablet height it needs."""
    monkeypatch.setattr(config, "load_env", lambda *args, **kwargs: None)
    for name in ("DOBOT_TABLET_Z", "DOBOT_PRESS_MM", "DOBOT_HOVER_MM"):
        monkeypatch.delenv(name, raising=False)


def run(device, tmp_path, *argv):
    out = tmp_path / "grid.csv"
    status = grid.main([*argv, "--out", str(out)], open_arm=lambda **kw: make_arm(device, **kw))
    rows = list(csv.DictReader(out.open(encoding="utf-8"))) if out.exists() else None
    return status, rows


def test_refuses_to_move_without_yes(tmp_path, capsys):
    device = FakeDevice()
    status, rows = run(device, tmp_path)
    assert status == 0 and rows is None
    assert "Nothing moved" in capsys.readouterr().out
    assert device.moves == [] and device.calls == []  # never connected, not even a speed set


def test_default_grid_stays_inside_the_workspace_at_hover_height(tmp_path):
    points = grid.grid_points((180.0, 260.0), (-60.0, 60.0), 4, 3)
    assert len(points) == 12 and points[0] == (180.0, -60.0) and points[-1] == (260.0, 60.0)
    device = FakeDevice()
    status, _ = run(device, tmp_path, "--yes")
    assert status == 0
    assert len(device.moves) == 12 * 3
    for x, y, z in device.moves:
        Workspace().check(x, y, z, z_floor=0.0)
        assert z == 30.0


def test_grid_outside_the_workspace_is_refused_before_connecting(tmp_path, capsys):
    device = FakeDevice()
    status, rows = run(device, tmp_path, "--x", "100", "260", "--yes")
    assert status == 1 and rows is None
    assert "Refusing" in capsys.readouterr().out
    assert device.moves == [] and device.calls == []  # never connected
    status, _ = run(device, tmp_path, "--z", "-5", "--yes")  # below the uncalibrated floor
    assert status == 1 and device.moves == []


def test_every_move_is_logged_to_csv_with_a_summary(tmp_path, capsys):
    status, rows = run(FakeDevice(), tmp_path, "--yes", "--rounds", "2")
    assert status == 0
    assert len(rows) == 24 and list(rows[0]) == grid.FIELDS
    assert sorted(r["point"] for r in rows) == sorted(f"P{i}" for i in range(1, 13) for _ in "ab")
    assert {r["round"] for r in rows} == {"1", "2"}
    assert all(float(r["err_mm"]) == 0.0 and r["error"] == "" for r in rows)  # fake is exact
    out = capsys.readouterr().out
    assert "24 moves logged, 0 failed" in out
    assert "NOT real accuracy" in out


def test_rounds_are_shuffled_but_reproducible():
    order = grid.visit_order(12, 3, seed=0)
    assert order == grid.visit_order(12, 3, seed=0)
    assert [i for _, i in order[:12]] != list(range(12))
    assert all(sorted(i for r, i in order if r == rnd) == list(range(12)) for rnd in (1, 2, 3))


def test_unhomed_arm_is_not_moved_and_points_to_homing(tmp_path, capsys):
    device = FakeDevice(start=(12.3, 0.0, -11.4, 0.0))  # a fresh, un-homed Magician
    status, _ = run(device, tmp_path, "--yes")
    assert status == 1
    assert "dobot_check.py --home --yes" in capsys.readouterr().out
    assert device.moves == [] and device.closed


def test_a_timeout_is_logged_then_the_arm_halts_and_closes(tmp_path, capsys):
    class StuckDevice(FakeDevice):
        def move_to(self, x, y, z, r):
            self.moves.append((x, y, z))  # alarm: accepted but never executed

    device = StuckDevice()
    status, rows = run(device, tmp_path, "--yes")
    assert status == 1
    assert len(rows) == 1 and "did not reach" in rows[0]["error"]
    assert "halt" in device.calls and device.closed
    assert "1 failed" in capsys.readouterr().out


def test_draw_refuses_without_the_paper_height(tmp_path, capsys):
    device = FakeDevice()
    status, rows = run(device, tmp_path, "--draw", "--yes")
    assert status == 1 and rows is None
    assert "DOBOT_TABLET_Z" in capsys.readouterr().out
    assert device.moves == []


def test_draw_asks_first_then_dots_every_point_and_draws_the_cross(tmp_path, monkeypatch):
    monkeypatch.setenv("DOBOT_TABLET_Z", str(TABLET.surface_z))
    monkeypatch.setattr(builtins, "input", lambda prompt: "y")
    device = FakeDevice()
    status, rows = run(device, tmp_path, "--draw", "--yes", "--nx", "2", "--ny", "2")
    assert status == 0 and len(rows) == 4
    assert min(z for _, _, z in device.moves) == TABLET.tap_z  # never deeper than the press
    pen_down = [(x, y) for x, y, z in device.moves if z == TABLET.tap_z]
    for x, y in grid.grid_points((180.0, 260.0), (-60.0, 60.0), 2, 2):
        assert (x, y) in pen_down
    assert (180.0 + grid.CROSS_LONG_ARM_MM, -60.0) in pen_down  # the long +x arm of the cross
    assert device.moves[-1][2] == TABLET.hover_z


def test_draw_stops_above_the_paper_when_the_answer_is_not_yes(tmp_path, monkeypatch):
    monkeypatch.setenv("DOBOT_TABLET_Z", str(TABLET.surface_z))
    monkeypatch.setattr(builtins, "input", lambda prompt: "n")
    device = FakeDevice()
    status, _ = run(device, tmp_path, "--draw", "--yes")
    assert status == 1
    assert min(z for _, _, z in device.moves) > TABLET.surface_z

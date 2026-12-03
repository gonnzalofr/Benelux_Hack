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
    for name in ("DOBOT_TABLET_Z", "DOBOT_PRESS_MM", "DOBOT_HOVER_MM", "DOBOT_Z_MIN"):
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
    device = FakeDevice()  # starts at (200, 0, 0), below z=30
    status, _ = run(device, tmp_path, "--yes")
    assert status == 0
    # First move lifts straight up from z=0 to z=30 before any horizontal move.
    assert device.moves[0] == (200.0, 0.0, 30.0)
    assert len(device.moves) == 1 + 12 * 3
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

    device = StuckDevice(start=(200.0, 0.0, 30.0, 0.0))  # already at hover height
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
    assert device.moves[-1][2] == TABLET.hover_z


def test_hover_refuses_z_below_tablet_hover_height(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DOBOT_TABLET_Z", str(TABLET.surface_z))  # surface -50, hover -35
    for bad_z in (str(TABLET.tap_z), str(TABLET.surface_z), str(TABLET.hover_z - 1.0)):
        device = FakeDevice()
        status, rows = run(device, tmp_path, "--z", bad_z, "--yes")
        assert status == 1 and rows is None
        assert "Refusing" in capsys.readouterr().out
        assert device.moves == [] and device.calls == []  # never connected

    # Default --z 30 is also refused if DOBOT_TABLET_Z + DOBOT_HOVER_MM puts hover above 30.
    monkeypatch.setenv("DOBOT_TABLET_Z", "0")
    monkeypatch.setenv("DOBOT_HOVER_MM", "60")
    device = FakeDevice()
    status, rows = run(device, tmp_path, "--yes")
    assert status == 1 and rows is None and device.calls == []

    # Exactly at hover_z is allowed.
    monkeypatch.setenv("DOBOT_TABLET_Z", str(TABLET.surface_z))
    monkeypatch.setenv("DOBOT_HOVER_MM", str(TABLET.hover_mm))
    device = FakeDevice(start=(200.0, 0.0, TABLET.hover_z, 0.0))
    status, rows = run(
        device,
        tmp_path,
        "--z",
        str(TABLET.hover_z),
        "--nx",
        "1",
        "--ny",
        "1",
        "--rounds",
        "1",
        "--yes",
    )
    assert status == 0 and len(rows) == 1


def test_hover_lifts_vertically_from_surface_before_moving_sideways(tmp_path, monkeypatch):
    monkeypatch.setenv("DOBOT_TABLET_Z", str(TABLET.surface_z))
    device = FakeDevice(start=(200.0, 0.0, TABLET.surface_z, 0.0))
    status, _ = run(device, tmp_path, "--nx", "1", "--ny", "1", "--rounds", "1", "--yes")
    assert status == 0
    assert device.moves[0] == (200.0, 0.0, 30.0)


def test_draw_lifts_straight_up_from_approach_and_never_drags_between_marks(tmp_path, monkeypatch):
    monkeypatch.setenv("DOBOT_TABLET_Z", str(TABLET.surface_z))
    monkeypatch.setattr(builtins, "input", lambda prompt: "y")
    device = FakeDevice()
    status, _ = run(device, tmp_path, "--draw", "--yes", "--nx", "2", "--ny", "2")
    assert status == 0
    # After approach stops 3 mm above P1, the very next move lifts straight up to hover_z.
    approach_pos = (180.0, -60.0, TABLET.surface_z + grid.APPROACH_GAP_MM)
    idx = device.moves.index(approach_pos)
    assert device.moves[idx + 1] == (180.0, -60.0, TABLET.hover_z)

    # Every lateral move must be either at hover_z or one of the four planned cross strokes.
    allowed_strokes = set(grid.cross_strokes(180.0, -60.0))
    for (x0, y0, z0), (x1, y1, z1) in zip(device.moves, device.moves[1:], strict=False):
        if (x0, y0) != (x1, y1):
            is_hover = z0 == TABLET.hover_z and z1 == TABLET.hover_z
            is_cross = (
                z0 == TABLET.tap_z
                and z1 == TABLET.tap_z
                and ((x0, y0), (x1, y1)) in allowed_strokes
            )
            assert is_hover or is_cross, f"unexpected lateral move {(x0, y0, z0)} -> {(x1, y1, z1)}"


def test_unusable_tablet_tap_z_below_workspace_is_handled_cleanly(tmp_path, monkeypatch):
    # TabletSetup accepts surface_z=-78, press_mm=3, but DobotArm rejects tap_z=-81 < -80.
    monkeypatch.setenv("DOBOT_TABLET_Z", "-78")
    monkeypatch.setenv("DOBOT_PRESS_MM", "3")
    device = FakeDevice()
    status, rows = run(device, tmp_path, "--draw", "--yes")
    assert status == 1 and rows is None and device.calls == []
    # Hover mode ignores the bad tablet settings and falls back to the 0 mm floor.
    status, rows = run(device, tmp_path, "--nx", "1", "--ny", "1", "--rounds", "1", "--yes")
    assert status == 0 and len(rows) == 1


def test_aborted_run_does_not_overwrite_existing_csv(tmp_path, monkeypatch):
    out = tmp_path / "grid.csv"
    out.write_text("keep-me\n", encoding="utf-8")
    # Un-homed start pose must not clobber existing CSV.
    unhomed = FakeDevice(start=(12.3, 0.0, -11.4, 0.0))
    status = grid.main(["--yes", "--out", str(out)], open_arm=lambda **kw: make_arm(unhomed, **kw))
    assert status == 1 and out.read_text(encoding="utf-8") == "keep-me\n"
    # Declined draw confirmation (and EOFError) must not clobber existing CSV.
    monkeypatch.setenv("DOBOT_TABLET_Z", str(TABLET.surface_z))
    monkeypatch.setattr(builtins, "input", lambda prompt: (_ for _ in ()).throw(EOFError))
    device = FakeDevice()
    status = grid.main(
        ["--draw", "--yes", "--out", str(out)], open_arm=lambda **kw: make_arm(device, **kw)
    )
    assert status == 1 and out.read_text(encoding="utf-8") == "keep-me\n"
    assert device.moves[-1][2] == TABLET.hover_z


def test_ctrl_c_halts_lifts_and_keeps_logged_rows(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DOBOT_TABLET_Z", str(TABLET.surface_z))
    monkeypatch.setattr(builtins, "input", lambda prompt: "y")
    # Interrupt mid-tap on the 2nd dot (approach + lift + 16 cross moves + 1st dot + 1 move).
    device = FakeDevice(fail_on_move=2 + 1 + 16 + 3 + 1)
    status, rows = run(device, tmp_path, "--draw", "--yes", "--nx", "2", "--ny", "2")
    assert status == 130
    assert len(rows) == 1
    assert "halt" in device.calls and device.closed
    assert device.moves[-1][2] == TABLET.hover_z
    out = capsys.readouterr().out
    assert "Stopped by Ctrl+C" in out


def test_cli_rejects_inverted_or_non_finite_args():
    for bad in (
        ["--x", "260", "180"],
        ["--y", "60", "-60"],
        ["--settle", "nan"],
        ["--settle", "inf"],
        ["--z", "nan"],
    ):
        with pytest.raises(SystemExit):
            grid.parse_args(bad)


def test_radial_reach_and_cross_bounds_are_refused_before_connecting(tmp_path, monkeypatch):
    # (300, 100) is inside the box [150,300]x[-150,150] but reach is 316.2 > 310 mm.
    device = FakeDevice()
    status, _ = run(
        device, tmp_path, "--x", "280", "300", "--y", "0", "100", "--nx", "2", "--ny", "2", "--yes"
    )
    assert status == 1 and device.calls == []
    # Draw cross extends 8 mm below P1.x: --x 150 200 pushes the -x cross arm to 142 < 150.
    monkeypatch.setenv("DOBOT_TABLET_Z", str(TABLET.surface_z))
    device = FakeDevice()
    status, _ = run(
        device, tmp_path, "--draw", "--x", "150", "200", "--nx", "2", "--ny", "2", "--yes"
    )
    assert status == 1 and device.calls == []


def test_summarize_reports_nonzero_error_and_spread():
    rows = [
        {
            "point": "P1",
            "cmd_x": 180.0,
            "cmd_y": 0.0,
            "cmd_z": 30.0,
            "rep_x": 180.2,
            "rep_y": 0.0,
            "rep_z": 30.0,
            "err_mm": 0.2,
            "move_s": 0.5,
            "error": "",
        },
        {
            "point": "P1",
            "cmd_x": 180.0,
            "cmd_y": 0.0,
            "cmd_z": 30.0,
            "rep_x": 180.6,
            "rep_y": 0.0,
            "rep_z": 30.0,
            "err_mm": 0.6,
            "move_s": 0.7,
            "error": "",
        },
    ]
    text = "\n".join(grid.summarize(rows))
    assert "worst per-point spread 0.20 mm" in text
    assert "|reported - commanded|: mean 0.40 mm, max 0.60 mm" in text


def test_hover_fallback_ignores_invalid_dobot_z_min_while_draw_refuses(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("DOBOT_PORT", "FAKE")
    monkeypatch.setenv("DOBOT_Z_MIN", "-500")
    out = tmp_path / "grid.csv"
    # Hover plan (uses default DobotArm.from_config, no --yes) must not crash on fallback.
    status = grid.main(["--out", str(out)])
    assert status == 0
    captured = capsys.readouterr().out
    assert "Ignoring them for hover mode" in captured
    assert "Nothing moved" in captured
    # Draw mode still refuses invalid DOBOT_Z_MIN.
    assert grid.main(["--draw", "--out", str(out)]) == 1

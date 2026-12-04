"""scripts/demo.py: the camera switch only adds the camera flags; old runs are archived."""

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "demo_launcher", Path(__file__).resolve().parent.parent / "scripts" / "demo.py"
)
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


def test_camera_switch_only_adds_the_camera_flags():
    safe = demo.build_command(False, [])
    camera = demo.build_command(True, [])
    assert "--camera-targets" not in safe
    assert [a for a in camera if a not in safe] == ["--camera-targets", "--camera-miss", "fallback"]
    assert "--detect-delay" in safe and "--detect-jitter" in safe


def test_extra_args_are_passed_through():
    assert demo.build_command(False, ["--trials", "5"])[-2:] == ["--trials", "5"]


def test_previous_run_is_archived_not_overwritten(tmp_path):
    live, archive = tmp_path / "demo_live.csv", tmp_path / "runs"
    assert demo.archive_previous(live, archive) is None
    live.write_text("a")
    first = demo.archive_previous(live, archive)
    live.write_text("b")
    second = demo.archive_previous(live, archive)
    assert not live.exists() and first != second
    assert first.read_text() == "a" and second.read_text() == "b"


class _FakeChild:
    """A bench run that gets one Ctrl+C, then stops the arm by itself and exits 0."""

    def __init__(self, interrupts=1):
        self.interrupts = interrupts
        self.waits = 0
        self.killed = False

    def wait(self, timeout=None):
        self.waits += 1
        if self.interrupts:
            self.interrupts -= 1
            raise KeyboardInterrupt
        return 0

    def kill(self):
        self.killed = True

    terminate = kill


def test_ctrl_c_waits_for_the_bench_to_lift_the_stylus_instead_of_killing_it():
    child = _FakeChild(interrupts=2)
    started = []

    def popen(cmd, cwd):
        started.append((cmd, cwd))
        return child

    assert demo.run_child(["bench"], cwd=Path("."), popen=popen) == 0
    assert started == [(["bench"], Path("."))]
    assert child.waits == 3 and not child.killed  # its own stop path halts and lifts the arm

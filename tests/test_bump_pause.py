import _thread
import csv
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_bench_app import FakeApp, _load_run_tap_bench
from test_live_chart import load

from benelux_hack import bump_pause
from benelux_hack.bench import NoCorrection
from benelux_hack.bench_app import AppClient
from benelux_hack.bench_sim import SimTablet, nominal_frame
from benelux_hack.bump_pause import (
    IDLE,
    PAUSE_REQUESTED,
    PAUSED_SAFE,
    PAUSED_UNVERIFIED,
    RUNNING,
    PauseControl,
    PauseLockError,
    read_status,
    verify_parked,
    write_status,
)
from benelux_hack.dobot import DobotError, TabletSetup


class ParkedArm:
    """A Dobot stand-in that only answers pose(); any motion fails the test."""

    def __init__(self, z, tablet=..., pose_error=None):
        self.tablet = TabletSetup(surface_z=-50.0) if tablet is ... else tablet
        self.tolerance_mm = 1.0
        self.z = z
        self.pose_error = pose_error
        self.pose_reads = 0

    def pose(self):
        self.pose_reads += 1
        if self.pose_error is not None:
            raise self.pose_error
        return SimpleNamespace(x=220.0, y=0.0, z=self.z, r=0.0)

    def tap(self, *args):
        raise AssertionError("the arm moved while pausing")

    move_to = recover = tap


def control(path, on_sleep=None, logs=None):
    """A PauseControl whose sleeps run `on_sleep(path)`: the operator's next click."""

    def sleep(seconds):
        assert seconds == bump_pause.POLL_S
        if on_sleep is not None:
            on_sleep(path)

    return PauseControl(path, sleep=sleep, log=(logs if logs is not None else []).append)


def test_states_go_running_pause_requested_paused_safe_running(tmp_path):
    path = tmp_path / ".bench_pause.json"
    seen = []

    def operator(p):
        seen.append(read_status(p).state)
        bump_pause.request(p, "resume")

    logs = []
    arm = ParkedArm(z=-35.0)  # hover = -50 + 15
    with control(path, operator, logs) as pause:
        assert read_status(path).state == RUNNING
        assert pause.wait_if_paused(arm) is False  # not asked: returns at once, no pose read
        assert arm.pose_reads == 0
        assert bump_pause.request(path, "pause").state == PAUSE_REQUESTED
        assert pause.wait_if_paused(arm) is True
        assert read_status(path).state == RUNNING
    assert seen == [PAUSED_SAFE]
    assert arm.pose_reads == 1
    assert pause.pauses == 1
    assert any("PAUSED AT HOVER" in line for line in logs)
    assert logs[-1] == "Resumed: tapping again."
    assert read_status(path).state == IDLE  # removed on exit


@pytest.mark.parametrize(
    ("arm", "reason"),
    [
        (ParkedArm(z=-40.0), "below hover"),  # 5 mm under hover (-35), past the 1 mm tolerance
        (ParkedArm(z=-35.0, pose_error=OSError("port closed")), "could not read"),
        (ParkedArm(z=-35.0, tablet=None), "hover height unknown"),  # e.g. RemoteDobotArm
        (None, "no arm"),
    ],
)
def test_refuses_to_declare_safe_when_the_stylus_is_not_verified_up(tmp_path, arm, reason):
    path = tmp_path / ".bench_pause.json"
    seen = []

    def operator(p):
        seen.append(read_status(p))
        bump_pause.request(p, "resume")

    logs = []
    with control(path, operator, logs) as pause:
        bump_pause.request(path, "pause")
        assert pause.wait_if_paused(arm) is True
    assert seen[0].state == PAUSED_UNVERIFIED
    assert reason in seen[0].message
    assert any("NOT VERIFIED SAFE" in line and "Do not touch" in line for line in logs)


def test_hover_check_uses_the_arms_tolerance_and_simulator_is_safe():
    assert verify_parked(ParkedArm(z=-35.9))[0] is True  # within the 1 mm arrival tolerance
    assert verify_parked(ParkedArm(z=-36.1))[0] is False
    assert verify_parked(None, simulated=True) == (True, "simulator: no real arm")


def test_stale_file_from_a_crashed_run_is_reset_on_start_and_removed_on_exit(tmp_path):
    path = tmp_path / ".bench_pause.json"
    write_status(path, PAUSED_SAFE, "left by a crashed run")
    with control(path) as pause:
        assert read_status(path).state == RUNNING
        assert pause.wait_if_paused(None, simulated=True) is False
    assert not path.exists()
    with pytest.raises(KeyboardInterrupt), control(path):
        raise KeyboardInterrupt  # Ctrl+C or any error still removes it
    assert not path.exists()


def test_writes_are_atomic_json_and_leave_no_temp_files(tmp_path):
    path = tmp_path / "sub" / ".bench_pause.json"
    status = write_status(path, PAUSE_REQUESTED, "x" * 1000)
    assert json.loads(path.read_text(encoding="utf-8")) == status.to_json()
    assert len(status.message) == bump_pause.MAX_MESSAGE_CHARS
    assert [p.name for p in path.parent.iterdir()] == [path.name]
    with pytest.raises(ValueError, match="unknown pause state"):
        write_status(path, "idle")
    assert read_status(path).state == PAUSE_REQUESTED  # a refused write leaves the old file


@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        b"\xff\xfe",
        b"[]",
        b'{"state": "paused_safe "}',
        b'{"state": "idle"}',
        b'{"state": "running", "pad": "' + b"x" * bump_pause.MAX_FILE_BYTES + b'"}',
    ],
)
def test_malformed_or_oversized_files_are_rejected_and_pause_fail_safe(tmp_path, content):
    path = tmp_path / ".bench_pause.json"
    path.write_bytes(content)
    with pytest.raises(ValueError):
        read_status(path)
    seen = []

    def operator(p):
        seen.append(read_status(p).state)
        bump_pause.request(p, "resume")  # resume overwrites the bad file

    logs = []
    pause = control(path, operator, logs)
    path.write_bytes(content)  # as if it got corrupted mid-run
    assert pause.wait_if_paused(ParkedArm(z=-35.0)) is True
    assert seen == [PAUSED_SAFE]
    assert "pause file unreadable" in logs[0]


def test_odd_but_valid_fields_are_sanitised(tmp_path):
    path = tmp_path / ".bench_pause.json"
    path.write_text('{"state": "running", "message": 5, "updated": true}', encoding="utf-8")
    assert read_status(path) == bump_pause.PauseStatus(RUNNING, "", None)


def test_page_requests_need_a_running_bench_and_cannot_claim_safe(tmp_path):
    path = tmp_path / ".bench_pause.json"
    with pytest.raises(LookupError, match="no tap bench is running"):
        bump_pause.request(path, "pause")
    assert not path.exists()
    write_status(path, RUNNING)
    with pytest.raises(ValueError):
        bump_pause.request(path, "paused_safe")
    assert bump_pause.request(path, "pause").state == PAUSE_REQUESTED
    write_status(path, PAUSED_UNVERIFIED, "below hover")
    assert bump_pause.request(path, "pause").message == "below hover"  # a 2nd click changes nothing
    assert bump_pause.request(path, "resume").state == RUNNING


def test_a_paused_state_the_bench_did_not_check_itself_is_rechecked(tmp_path):
    path = tmp_path / ".bench_pause.json"
    seen = []

    def operator(p):
        seen.append(read_status(p).state)
        bump_pause.request(p, "resume")

    pause = control(path, operator)
    write_status(path, PAUSED_SAFE, "forged by another process")
    assert pause.wait_if_paused(ParkedArm(z=-45.0)) is True  # stylus below hover
    assert seen == [PAUSED_UNVERIFIED]


def test_removing_the_file_while_paused_keeps_the_bench_paused(tmp_path):
    path = tmp_path / ".bench_pause.json"
    steps = []

    def operator(p):
        steps.append(read_status(p).state)
        if len(steps) == 1:
            p.unlink()
        else:
            bump_pause.request(p, "resume")

    with control(path, operator) as pause:
        bump_pause.request(path, "pause")
        assert pause.wait_if_paused(None, simulated=True) is True
        assert steps == [PAUSED_SAFE, PAUSED_SAFE]
        path.unlink()  # removed while running: put back as running, no pause
        assert pause.wait_if_paused(None, simulated=True) is False
        assert read_status(path).state == RUNNING


def test_ctrl_c_while_paused_stops_within_a_poll(tmp_path):
    path = tmp_path / ".bench_pause.json"
    pause = PauseControl(path, log=lambda line: None)  # the real time.sleep(0.1)
    timer = threading.Timer(0.3, _thread.interrupt_main)
    with pause:
        bump_pause.request(path, "pause")
        start = time.monotonic()
        timer.start()
        with pytest.raises(KeyboardInterrupt):
            pause.wait_if_paused(None, simulated=True)
        waited = time.monotonic() - start
    timer.join()
    assert 0.25 < waited < 1.5
    assert not path.exists()


# -- end to end: the sim bench, the live chart's /api/pause and a bump while paused ---------------


def _get(base):
    with urllib.request.urlopen(f"{base}/api/pause") as res:
        return json.load(res)


def _post(base, action):
    req = urllib.request.Request(
        f"{base}/api/pause",
        data=json.dumps({"action": action}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as res:
        return json.load(res)


def test_sim_run_pauses_mid_run_takes_a_bump_while_paused_resumes_and_finishes(
    tmp_path, monkeypatch, capsys
):
    out = tmp_path / "trials.csv"
    server = load("live_chart").make_server("127.0.0.1", 0, out)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    app = FakeApp()
    client = AppClient("http://fake", sleep=lambda s: None)
    client._call = app.handle
    script = _load_run_tap_bench()
    tablets = []
    clicks = []

    def quiet_tablet(seed):
        tablets.append(SimTablet(seed=seed, nonlinearity_mm=0.0, noise_mm=0.0))
        return tablets[-1]

    class ClickingTapper(script.SimTapper):
        def tap(self, trial_id, command_mm):
            super().tap(trial_id, command_mm)
            if trial_id == 15:  # the operator clicks "Pause for Bump" during tap 15
                clicks.append(_post(base, "pause")["state"])

    def operator_while_paused(seconds):
        state = _get(base)["state"]
        clicks.append(state)
        if state == PAUSED_SAFE:
            tablets[0].bump(shift_mm=4.0, rotation_deg=1.0)  # the judge moves the iPad
            clicks.append(_post(base, "resume")["state"])

    monkeypatch.setattr(script, "AppClient", lambda url: client)
    monkeypatch.setattr(script, "SimTablet", quiet_tablet)
    monkeypatch.setattr(script, "SimTapper", ClickingTapper)
    monkeypatch.setattr(
        script, "PauseControl", lambda path: PauseControl(path, sleep=operator_while_paused)
    )
    try:
        rc = script.main(
            ["--tapper", "sim", "--trials", "40", "--corrector", "affine", "--out", str(out)]
        )
        idle = _get(base)
    finally:
        server.shutdown()
        server.server_close()

    assert rc == 0
    assert clicks == [PAUSE_REQUESTED, PAUSED_SAFE, RUNNING]  # paused after tap 15, resumed once
    with out.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [int(r["trial_id"]) for r in rows] == list(range(1, 41))  # one log, no lost trials
    errors = [float(r["error_mm"]) for r in rows]
    assert max(errors[:15][-5:]) < 1.0  # learned before the pause
    assert errors[15] > 2.0  # the bump shows on the very next tap, on the same chart
    assert sum(errors[-5:]) / 5 < 1.0  # and the same corrector recovers
    output = capsys.readouterr().out
    assert "PAUSED AT HOVER (simulator: no real arm)" in output
    assert "Resumed: tapping again." in output
    assert idle["state"] == IDLE  # the run removed its pause file
    assert not bump_pause.default_path(out).exists()


def test_no_pause_control_ignores_the_file(tmp_path, monkeypatch):
    out = tmp_path / "trials.csv"
    app = FakeApp()
    client = AppClient("http://fake", sleep=lambda s: None)
    client._call = app.handle
    script = _load_run_tap_bench()
    monkeypatch.setattr(script, "AppClient", lambda url: client)
    pause_file = tmp_path / "custom.json"
    write_status(pause_file, PAUSE_REQUESTED)
    argv = ["--tapper", "sim", "--trials", "3", "--out", str(out), "--pause-file", str(pause_file)]
    assert script.main([*argv, "--no-pause-control"]) == 0
    assert read_status(pause_file).state == PAUSE_REQUESTED  # untouched: never read or reset


def test_second_controller_is_rejected_without_clobbering_paused_bench(tmp_path):
    path = tmp_path / ".bench_pause.json"
    with control(path) as first:
        write_status(path, PAUSED_SAFE, "judge moving iPad")
        with pytest.raises(PauseLockError, match="already owns"), control(path):
            pass
        with pytest.raises(PauseLockError, match="already active"), first:
            pass
        assert read_status(path).state == PAUSED_SAFE
        assert read_status(path).message == "judge moving iPad"
    assert not path.exists()
    with control(path):
        assert read_status(path).state == RUNNING


def test_cross_process_lock_blocks_second_bench_and_recovers_after_crash(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / ".bench_pause.json"
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    child_code = (
        "import sys; from pathlib import Path; "
        "from benelux_hack.bump_pause import PAUSED_SAFE, PauseControl, write_status; "
        "p = Path(sys.argv[1]); "
        "c = PauseControl(p); c.__enter__(); "
        "write_status(p, PAUSED_SAFE, 'real bench paused'); "
        "print('READY', flush=True); sys.stdin.read()"
    )
    env = {**os.environ, "PYTHONPATH": src_dir}
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "READY"
        assert read_status(path).state == PAUSED_SAFE

        # Another PauseControl in a different process is rejected without resetting PAUSED_SAFE.
        with pytest.raises(PauseLockError, match="already owns"), control(path):
            pass
        assert read_status(path).state == PAUSED_SAFE

        # A second bench CLI pointing at a sibling CSV shares .bench_pause.json and is refused
        # cleanly without writing its CSV or clobbering the paused bench.
        sim_out = tmp_path / "sim.csv"
        app = FakeApp()
        client = AppClient("http://fake", sleep=lambda s: None)
        client._call = app.handle
        script = _load_run_tap_bench()
        monkeypatch.setattr(script, "AppClient", lambda url: client)
        rc = script.main(["--tapper", "sim", "--trials", "1", "--out", str(sim_out)])
        assert rc == 1
        assert "already owns" in capsys.readouterr().out
        assert not sim_out.exists()
        assert read_status(path).state == PAUSED_SAFE
    finally:
        # Simulate an abrupt crash: __exit__ never runs, leaving the stale PAUSED_SAFE file.
        proc.kill()
        proc.communicate(timeout=5)

    assert read_status(path).state == PAUSED_SAFE
    with control(path) as recovered:
        assert read_status(path).state == RUNNING
        assert recovered.wait_if_paused(None, simulated=True) is False
    assert not path.exists()


def test_pause_lock_failure_on_dobot_never_opens_or_stops_arm(tmp_path, monkeypatch, capsys):
    pause_file = tmp_path / ".bench_pause.json"
    out = tmp_path / "dobot.csv"
    app = FakeApp()
    client = AppClient("http://fake", sleep=lambda s: None)
    client._call = app.handle
    script = _load_run_tap_bench()

    class UntouchedArm:
        def __enter__(self):
            raise AssertionError("arm must not be opened while another bench holds the pause lock")

        def __exit__(self, *exc):
            raise AssertionError("arm must not be stopped while another bench holds the pause lock")

    monkeypatch.setattr(script, "AppClient", lambda url: client)
    monkeypatch.setattr(script, "open_dobot", lambda tablet=None: UntouchedArm())
    with control(pause_file):
        write_status(pause_file, PAUSED_SAFE, "first bench paused")
        rc = script.main(
            [
                "--tapper",
                "dobot",
                "--yes",
                "--trials",
                "1",
                "--out",
                str(out),
                "--pause-file",
                str(pause_file),
            ]
        )
        assert rc == 1
        assert "already owns" in capsys.readouterr().out
        assert read_status(pause_file).state == PAUSED_SAFE


def _run_args(out: Path, *, tapper: str = "sim", trials: int = 1, tap_retries: int = 1):
    return SimpleNamespace(
        tapper=tapper,
        trials=trials,
        corrector="none",
        jump_mm=2.0,
        max_correction_mm=20.0,
        max_outlier_mm=40.0,
        calibrate=False,
        bump_at=None,
        delay=0.0,
        timeout=0.1,
        tap_retries=tap_retries,
        out=out,
        weights=None,
    )


def test_pause_requested_during_timed_out_tap_pauses_before_retry(tmp_path):
    path = tmp_path / ".bench_pause.json"
    out = tmp_path / "trials.csv"
    app = FakeApp()
    now = [0.0]
    client = AppClient(
        "http://fake",
        poll_s=0.05,
        sleep=lambda s: now.__setitem__(0, now[0] + s),
        clock=lambda: now[0],
    )
    client._call = app.handle
    tablet = SimTablet(seed=0, nonlinearity_mm=0.0, noise_mm=0.0)
    script = _load_run_tap_bench()
    events = []

    class DroppingFirstTapper(script.SimTapper):
        def __init__(self):
            super().__init__(client, tablet)
            self.calls = 0

        def tap(self, trial_id, command_mm):
            self.calls += 1
            if self.calls == 1:
                # Operator clicks Pause during a tap whose touch response is lost.
                bump_pause.request(path, "pause")
                events.append("tap1_timeout")
                return
            events.append("tap2_ok")
            super().tap(trial_id, command_mm)

    def operator(p):
        events.append(read_status(p).state)
        bump_pause.request(p, "resume")
        events.append("resume")

    stats = {}
    pause = control(path, operator)
    errors = script.run(
        _run_args(out, tapper="sim", trials=1, tap_retries=1),
        client,
        DroppingFirstTapper(),
        tablet,
        frame=nominal_frame(),
        inset_px=100.0,
        retry_delay_s=0.0,
        stats=stats,
        corrector=NoCorrection(),
        pause=pause,
    )
    assert len(errors) == 1
    assert stats["retries"] == 1
    assert pause.pauses == 1
    assert events == ["tap1_timeout", PAUSED_SAFE, "resume", "tap2_ok"]


def test_pause_before_dobot_retry_runs_after_recovery_motion(tmp_path):
    path = tmp_path / ".bench_pause.json"
    out = tmp_path / "trials.csv"
    app = FakeApp()
    client = AppClient("http://fake", sleep=lambda s: None)
    client._call = app.handle
    tablet = SimTablet(seed=0, nonlinearity_mm=0.0, noise_mm=0.0)
    sim_tapper = _load_run_tap_bench().SimTapper(client, tablet)
    script = _load_run_tap_bench()
    events = []

    class RecoveringArm:
        def __init__(self):
            self.tablet = TabletSetup(surface_z=-50.0)
            self.tolerance_mm = 1.0
            self.z = -45.0  # below hover (-35.0) until recover() lifts the stylus

        def pose(self):
            return SimpleNamespace(x=220.0, y=0.0, z=self.z, r=0.0)

        def recover(self):
            events.append("recover")
            self.z = -35.0

    class FlakyDobotTapper:
        def __init__(self):
            self.arm = RecoveringArm()
            self.calls = 0

        @property
        def recover(self):
            return self.arm.recover

        def tap(self, trial_id, command_mm):
            self.calls += 1
            if self.calls == 1:
                bump_pause.request(path, "pause")
                events.append("tap1_error")
                raise DobotError("move timed out")
            events.append("tap2_ok")
            sim_tapper.tap(trial_id, command_mm)

    def operator(p):
        events.append(read_status(p).state)
        bump_pause.request(p, "resume")
        events.append("resume")

    stats = {}
    pause = control(path, operator)
    errors = script.run(
        _run_args(out, tapper="dobot", trials=1, tap_retries=1),
        client,
        FlakyDobotTapper(),
        None,
        frame=nominal_frame(),
        inset_px=100.0,
        retry_delay_s=0.0,
        stats=stats,
        corrector=NoCorrection(),
        pause=pause,
    )
    assert len(errors) == 1
    assert stats["retries"] == 1
    assert pause.pauses == 1
    assert events == ["tap1_error", "recover", PAUSED_SAFE, "resume", "tap2_ok"]

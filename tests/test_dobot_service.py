"""The Jetson Dobot service (jetson/dobot_service/app.py) and its laptop client, on a fake arm."""

import importlib.util
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from test_dobot import TABLET, FakeDevice

from benelux_hack.dobot import DobotArm, DobotError, WorkspaceError, tap_waypoints
from benelux_hack.remote_dobot import RemoteDobotArm

APP = Path(__file__).resolve().parents[1] / "jetson" / "dobot_service" / "app.py"
spec = importlib.util.spec_from_file_location("dobot_service_app", APP)
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


class StuckDevice(FakeDevice):
    """Accepts moves but never executes them (an alarm), so a motion polls until stopped."""

    def move_to(self, x, y, z, r):
        self.moves.append((x, y, z))


def fake_arm(device, real_time=False):
    timing = {}
    if not real_time:
        clock = iter(range(1_000_000))
        timing = {"sleep": lambda s: None, "clock": lambda: float(next(clock))}
    return DobotArm(port="FAKE", tablet=TABLET, open_device=lambda port: device, **timing)


@pytest.fixture
def serve():
    servers = []

    def start(device, real_time=False, **service_kwargs):
        service = app.DobotService(fake_arm(device, real_time), **service_kwargs)
        server = app.make_server(service, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return service, f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def post(url, path, body):
    request = urllib.request.Request(
        url + path, data=json.dumps(body).encode(), method="POST"
    )  # raw request, to see the status code the client turns into an exception
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_remote_tap_runs_hover_press_lift_and_exit_stops_the_arm(serve):
    device = FakeDevice()
    service, url = serve(device)
    with RemoteDobotArm(url) as arm:
        assert not service.health()["connected"]  # entering only checks /health
        arm.tap(220.0, 10.0)
        assert arm.pose().z == TABLET.hover_z
    assert device.moves == tap_waypoints(220.0, 10.0, TABLET)
    assert "halt" in device.calls
    assert device.closed
    assert not service.health()["connected"]


def test_target_outside_the_workspace_raises_workspace_error_and_nothing_moves(serve):
    device = FakeDevice()
    service, url = serve(device)
    with RemoteDobotArm(url) as arm:
        with pytest.raises(WorkspaceError, match="x=100"):
            arm.tap(100.0, 0.0)
        with pytest.raises(WorkspaceError):
            arm.move_to(200.0, 0.0, TABLET.tap_z - 5.0)
        assert service.health()["connected"]  # a refused target does not need the stop path
        assert post(url, "/tap", {"x": 100.0, "y": 0.0})[0] == 422
    assert device.moves == []


def test_error_inside_the_with_block_still_sends_stop(serve):
    device = FakeDevice()
    _, url = serve(device)
    with pytest.raises(RuntimeError), RemoteDobotArm(url) as arm:
        arm.move_to(220.0, 10.0, TABLET.hover_z - 5.0)
        device.position = [220.0, 10.0, TABLET.tap_z, 0.0]  # pretend it stuck on the glass
        raise RuntimeError
    assert device.moves[-1] == (220.0, 10.0, TABLET.hover_z)  # lifted by the stop path
    assert device.closed


def test_home_requires_confirm(serve):
    device = FakeDevice(start=(12.3, 0.0, -11.4, 0.0))  # folded, un-homed
    _, url = serve(device)
    status, body = post(url, "/home", {})
    assert status == 400 and "confirm" in body["error"]
    assert post(url, "/home", {"confirm": "yes"})[0] == 400
    assert device.index == 0  # homing never started
    with RemoteDobotArm(url) as arm:
        assert arm.home().x == 250.0
        arm.move_to(200.0, 0.0, 0.0)
    assert device.moves == [(200.0, 0.0, 0.0)]


def test_unhomed_arm_is_refused_with_409_and_the_port_reopens_on_the_next_request(serve):
    device = FakeDevice(start=(12.3, 0.0, -11.4, 0.0))
    service, url = serve(device)
    status, body = post(url, "/move", {"x": 200.0, "y": 0.0, "z": 0.0})
    assert status == 409 and "Home the arm" in body["error"]
    assert device.closed and not service.health()["connected"]
    with RemoteDobotArm(url) as arm:
        arm.pose()
        assert service.health()["connected"]
    assert device.moves == []


def test_bad_bodies_are_400_and_unknown_routes_404(serve):
    _, url = serve(FakeDevice())
    assert post(url, "/move", {"x": 200.0, "y": 0.0})[0] == 400
    assert post(url, "/tap", {"x": "200", "y": 0.0})[0] == 400
    assert post(url, "/tap", {"x": float("nan"), "y": 0.0})[0] == 400
    assert post(url, "/fly", {})[0] == 404


def test_a_second_request_while_the_arm_is_busy_gets_409(serve):
    device = FakeDevice()
    service, url = serve(device)
    with service._lock, pytest.raises(DobotError, match="busy"):
        RemoteDobotArm(url).tap(220.0, 10.0)
    assert device.moves == []


def test_stop_interrupts_a_running_motion_and_lifts(serve):
    device = StuckDevice()
    service, url = serve(device, real_time=True)  # the arm polls every 50 ms, as on hardware
    errors = []

    def tap():
        try:
            RemoteDobotArm(url).move_to(220.0, 10.0, TABLET.hover_z - 5.0)
        except DobotError as error:
            errors.append(error)

    worker = threading.Thread(target=tap)
    worker.start()
    while not service.health()["busy"]:
        time.sleep(0.01)
    started = time.monotonic()
    RemoteDobotArm(url).stop()
    worker.join(10)
    assert time.monotonic() - started < 5.0  # not the arm's 30 s move timeout
    assert len(errors) == 1 and "stopped by POST /stop" in str(errors[0])
    assert device.closed and not service.health()["connected"]
    assert not service.health()["stopping"]


def test_a_motion_past_the_server_deadline_gets_504_and_stops(serve):
    device = StuckDevice()
    _, url = serve(device, real_time=True, request_timeout_s=0.3)
    status, body = post(url, "/move", {"x": 220.0, "y": 10.0, "z": 0.0})
    assert status == 504 and "deadline" in body["error"]
    assert device.closed


def test_health_never_opens_the_port(serve):
    device = FakeDevice()
    service, url = serve(device)
    health = RemoteDobotArm(url).health()
    assert health["ok"] and not health["connected"]
    assert health["tablet"] == {"surface_z": TABLET.surface_z}
    assert device.calls == []


def test_unreachable_service_fails_on_enter():
    with pytest.raises(DobotError, match="Dobot service"), RemoteDobotArm("http://127.0.0.1:9"):
        pass

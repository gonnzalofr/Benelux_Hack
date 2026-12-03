"""The Jetson Dobot service (jetson/dobot_service/app.py) and its laptop client, on a fake arm."""

import importlib.util
import json
import socket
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

SYNC = Path(__file__).resolve().parents[1] / "jetson" / "dobot_service" / "sync_driver.py"
sync_spec = importlib.util.spec_from_file_location("dobot_service_sync", SYNC)
sync_driver = importlib.util.module_from_spec(sync_spec)
sync_spec.loader.exec_module(sync_driver)


class StuckDevice(FakeDevice):
    """Accepts moves but never executes them (an alarm), so a motion polls until stopped."""

    def move_to(self, x, y, z, r):
        self.moves.append((x, y, z))


def fake_arm(device, real_time=False, tablet=TABLET):
    timing = {}
    if not real_time:
        clock = iter(range(1_000_000))
        timing = {"sleep": lambda s: None, "clock": lambda: float(next(clock))}
    return DobotArm(port="FAKE", tablet=tablet, open_device=lambda port: device, **timing)


@pytest.fixture
def serve():
    servers = []

    def start(device, real_time=False, tablet=TABLET, auth_token=None, **service_kwargs):
        service = app.DobotService(fake_arm(device, real_time, tablet=tablet), **service_kwargs)
        server_kwargs = {"auth_token": auth_token} if auth_token is not None else {}
        server = app.make_server(service, "127.0.0.1", 0, **server_kwargs)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return service, f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def post(url, path, body, headers=None):
    request = urllib.request.Request(
        url + path,
        data=json.dumps(body).encode(),
        method="POST",
        headers=headers or {},
    )  # raw request, to see the status code the client turns into an exception
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def raw_http(port, raw_request: bytes, timeout: float = 2.0) -> tuple[int, dict]:
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(raw_request)
        chunks = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
            if b"\r\n\r\n" in b"".join(chunks):
                raw = b"".join(chunks)
                head, _, body = raw.partition(b"\r\n\r\n")
                for line in head.split(b"\r\n")[1:]:
                    if line.lower().startswith(b"content-length:"):
                        expected = int(line.split(b":", 1)[1].strip())
                        if len(body) >= expected:
                            status = int(head.split(b"\r\n", 1)[0].split()[1])
                            return status, json.loads(body[:expected])
    raw = b"".join(chunks)
    head, _, body = raw.partition(b"\r\n\r\n")
    status = int(head.split(b"\r\n", 1)[0].split()[1])
    return status, json.loads(body)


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


def test_negative_and_malformed_content_length_rejected_before_reading(serve):
    device = FakeDevice()
    _, url = serve(device)
    port = int(url.rsplit(":", 1)[1])

    # Negative Content-Length must be rejected immediately without waiting for EOF.
    status, _ = raw_http(
        port,
        b"POST /tap HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: -1\r\n\r\n"
        b'{"x": 220.0, "y": 0.0}',
    )
    assert status == 400

    # Non-integer Content-Length must return 400 (not 503).
    status, _ = raw_http(
        port,
        b"POST /tap HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: abc\r\n\r\n",
    )
    assert status == 400

    # Duplicate Content-Length headers must return 400.
    status, _ = raw_http(
        port,
        b"POST /tap HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}",
    )
    assert status == 400

    # Transfer-Encoding without bounded Content-Length must return 400.
    status, _ = raw_http(
        port,
        b"POST /tap HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
    )
    assert status == 400

    # Oversized Content-Length must be rejected before reading the body.
    status, _ = raw_http(
        port,
        b"POST /tap HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 9999999\r\n\r\n",
    )
    assert status == 413
    assert device.moves == []


def test_default_host_is_loopback_and_non_loopback_requires_auth_and_tls():
    assert app.DEFAULT_HOST == "127.0.0.1"
    service = app.DobotService(fake_arm(FakeDevice()))
    with pytest.raises(ValueError, match="DOBOT_API_TOKEN"):
        app.make_server(service, "0.0.0.0", 0)
    with pytest.raises(ValueError, match="DOBOT_API_TOKEN"):
        app.make_server(service, "169.254.1.2", 0)
    with pytest.raises(ValueError, match="TLS"):
        app.make_server(service, "0.0.0.0", 0, auth_token="bench-token")
    with pytest.raises(ValueError, match="tls_cert"):
        app.make_server(service, "127.0.0.1", 0, tls_cert="only-cert.pem")


def test_bearer_auth_protects_all_endpoints_and_allows_authenticated_client(serve):
    device = FakeDevice()
    _, url = serve(device, auth_token="bench-token")

    # Missing, wrong, and non-ASCII tokens must all return 401 without touching the arm.
    assert post(url, "/home", {"confirm": True})[0] == 401
    assert post(url, "/home", {"confirm": True}, {"Authorization": "Bearer wrong"})[0] == 401
    assert post(url, "/move", {"x": 200.0, "y": 0.0, "z": 0.0})[0] == 401
    assert post(url, "/stop", {})[0] == 401
    assert (
        post(url, "/tap", {"x": 220.0, "y": 0.0}, {"Authorization": "Bearer wrong-\u00e9"})[0]
        == 401
    )
    with pytest.raises(DobotError, match="401"):
        with RemoteDobotArm(url):
            pass
    assert device.moves == [] and device.index == 0 and device.calls == []

    # Authenticated client succeeds end-to-end.
    with RemoteDobotArm(url, token="bench-token") as arm:
        arm.tap(220.0, 10.0)
    assert device.moves == tap_waypoints(220.0, 10.0, TABLET)
    assert device.closed


def test_abandoned_move_cannot_start_after_stop_completes(serve, monkeypatch):
    device = FakeDevice()
    service, url = serve(device)
    real_urlopen = urllib.request.urlopen
    move_dispatched = threading.Event()
    release_move = threading.Event()
    move_outcome = {}

    def delayed_urlopen(req, *args, **kwargs):
        if req.full_url.endswith("/move"):
            move_dispatched.set()
            release_move.wait(5.0)
            try:
                resp = real_urlopen(req, *args, **kwargs)
                move_outcome["status"] = resp.status
                return resp
            except urllib.error.HTTPError as err:
                move_outcome["status"] = err.code
                raise
        return real_urlopen(req, *args, **kwargs)

    real_join = threading.Thread.join
    interrupted = [False]

    def interrupting_join(self_thread, timeout=None):
        if move_dispatched.is_set() and not interrupted[0]:
            interrupted[0] = True
            raise KeyboardInterrupt
        return real_join(self_thread, timeout)

    monkeypatch.setattr(urllib.request, "urlopen", delayed_urlopen)
    monkeypatch.setattr(threading.Thread, "join", interrupting_join)

    with pytest.raises(KeyboardInterrupt), RemoteDobotArm(url) as arm:
        arm.move_to(220.0, 10.0, TABLET.hover_z - 5.0)

    # /stop has now completed; let the abandoned /move finally reach the server.
    release_move.set()
    deadline = time.monotonic() + 5.0
    while "status" not in move_outcome and time.monotonic() < deadline:
        time.sleep(0.01)

    assert move_outcome.get("status") == 409
    assert device.moves == []
    assert not service.health()["connected"]

    # A new session after the stop can still move normally.
    monkeypatch.undo()
    with RemoteDobotArm(url) as fresh:
        fresh.tap(220.0, 10.0)
    assert device.moves == tap_waypoints(220.0, 10.0, TABLET)


def test_third_party_stop_fences_delayed_move_via_epoch(serve, monkeypatch):
    device = FakeDevice()
    _, url = serve(device)
    real_urlopen = urllib.request.urlopen
    move_dispatched = threading.Event()
    release_move = threading.Event()

    def delayed_urlopen(req, *args, **kwargs):
        if req.full_url.endswith("/move"):
            move_dispatched.set()
            release_move.wait(5.0)
        return real_urlopen(req, *args, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", delayed_urlopen)
    errors = []

    with RemoteDobotArm(url) as arm:
        worker = threading.Thread(
            target=lambda: _capture_error(
                lambda: arm.move_to(220.0, 10.0, TABLET.hover_z - 5.0), errors
            )
        )
        worker.start()
        assert move_dispatched.wait(5.0)
        # An independent caller stops the service while arm's /move is still in flight.
        status, body = post(url, "/stop", {})
        assert status == 200 and body["stopped"]
        release_move.set()
        worker.join(5.0)

    assert len(errors) == 1 and isinstance(errors[0], DobotError)
    assert device.moves == []


def _capture_error(fn, bucket):
    try:
        fn()
    except Exception as exc:
        bucket.append(exc)


def test_failed_stop_lift_latches_fault_and_requires_explicit_reset(serve):
    # Stylus is pressed onto the glass and alarmed (StuckDevice never reaches hover_z).
    device = StuckDevice(start=(220.0, 10.0, TABLET.tap_z, 0.0))
    service, url = serve(device)
    # Trigger a move that "arrives" immediately at tap_z so _sent_motion is True.
    status, _ = post(url, "/move", {"x": 220.0, "y": 10.0, "z": TABLET.tap_z})
    assert status == 200

    # Stop tries to lift from tap_z to hover_z, times out, clears queue, closes port,
    # and MUST report a faulted/incomplete stop instead of 200 {"stopped": true}.
    status, body = post(url, "/stop", {})
    assert status == 503 and "incomplete" in body["error"].lower()
    health = service.health()
    assert health["ok"] is False and health["fault"]

    # Plain /stop and new motions are refused while the fault is latched.
    assert post(url, "/stop", {})[0] == 503
    assert post(url, "/move", {"x": 220.0, "y": 10.0, "z": TABLET.hover_z})[0] == 409
    assert post(url, "/home", {"confirm": True})[0] == 409
    with pytest.raises(DobotError, match="fault"):
        with RemoteDobotArm(url):
            pass

    # Explicit reconciliation clears the fault once closed cleanly.
    status, body = post(url, "/stop", {"reset_fault": True})
    assert status == 200 and body["stopped"] and body["fault_cleared"]
    assert service.health()["ok"] is True and service.health()["fault"] is None


def test_cleanup_exception_during_error_recovery_latches_fault(serve):
    class FailingStopDevice(FakeDevice):
        def halt(self):
            raise OSError("USB cable unplugged")

    device = FailingStopDevice(start=(12.3, 0.0, -11.4, 0.0))  # un-homed -> triggers error recovery
    service, url = serve(device)
    status, _ = post(url, "/move", {"x": 200.0, "y": 0.0, "z": 0.0})
    assert status == 409
    health = service.health()
    assert health["ok"] is False and "USB cable unplugged" in health["fault"]
    assert post(url, "/stop", {})[0] == 503
    assert post(url, "/move", {"x": 200.0, "y": 0.0, "z": 0.0})[0] == 409


def test_remote_client_rejects_bad_urls_and_non_finite_coords_locally(serve):
    with pytest.raises(ValueError, match="http://"):
        RemoteDobotArm("file:///etc/passwd")
    with pytest.raises(ValueError, match="query"):
        RemoteDobotArm("http://127.0.0.1:8070?x=1")

    device = FakeDevice()
    _, url = serve(device)
    with RemoteDobotArm(url) as arm:
        for bad in (float("nan"), float("inf"), float("-inf"), True):
            with pytest.raises(WorkspaceError):
                arm.move_to(bad, 0.0, 0.0)
            with pytest.raises(WorkspaceError):
                arm.tap(bad, 0.0)
    assert device.calls == [] and device.moves == []


def test_check_endpoint_validates_workspace_and_tablet_without_opening_port(serve):
    device = FakeDevice()
    service, url = serve(device)
    arm = RemoteDobotArm(url)
    arm.check(220.0, 10.0, TABLET.hover_z)
    arm.check_tap(220.0, 10.0)
    with pytest.raises(WorkspaceError):
        arm.check_tap(100.0, 0.0)
    assert device.calls == [] and not service.health()["connected"]

    no_tablet_device = FakeDevice()
    _, no_tablet_url = serve(no_tablet_device, tablet=None)
    with pytest.raises(DobotError, match="DOBOT_TABLET_Z"):
        RemoteDobotArm(no_tablet_url).check_tap(220.0, 10.0)
    assert no_tablet_device.calls == []


def test_service_rejects_invalid_timeouts():
    arm = fake_arm(FakeDevice())
    for bad in (0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            app.DobotService(arm, request_timeout_s=bad)
        with pytest.raises(ValueError):
            app.DobotService(arm, home_timeout_s=bad)


def test_sync_driver_copies_exact_files_and_checks_parity(tmp_path):
    target = tmp_path / "benelux_hack"
    sync_driver.sync(target=target)
    assert sync_driver.check_parity(target=target) == []
    for name in sync_driver.FILES:
        assert (target / name).read_bytes() == (sync_driver.SOURCE / name).read_bytes()
    (target / "dobot.py").write_text("# drifted\n", encoding="utf-8")
    assert sync_driver.check_parity(target=target) == ["dobot.py"]


def test_wendy_manifest_forwards_dobot_z_min():
    manifest_path = Path(__file__).resolve().parents[1] / "jetson" / "dobot_service" / "wendy.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["env"]["DOBOT_Z_MIN"] == "${DOBOT_Z_MIN}"

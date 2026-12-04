"""VLM grab-point targets, transient tap retries and --level-file wiring for the tap bench."""

import importlib.util
import itertools
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from test_bench_app import GRABS, FakeApp, _load_run_tap_bench

from benelux_hack import config
from benelux_hack.bench import NoCorrection, TrialLog, real_tablet
from benelux_hack.bench_app import (
    PHOTO_ASPECT,
    AppClient,
    SimTapper,
    TouchTimeout,
    Trial,
    VLMTargetResolver,
    norm_to_mm,
    rotate_norm_point,
    run_app_trial_with_retries,
)
from benelux_hack.bench_sim import SimTablet, nominal_frame
from benelux_hack.dobot import DobotError, WorkspaceError
from benelux_hack.vlm_grab import (
    GrabPrediction,
    VLMError,
    VLMGrabClient,
    prepare_image_bytes,
)

REPO = Path(__file__).resolve().parents[1]
SERVER = REPO / "app" / "server.py"
STATIC = REPO / "app" / "static"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ImageApp(FakeApp):
    """FakeApp whose trials show a turned picture, like app/server.py on a known screen shape."""

    def __init__(self, angle: float = 25.0, aspect: float = 1.44, image: str | None = None):
        super().__init__()
        self.angle, self.aspect = angle, aspect
        self.image = image or "/static/images/mug.svg"

    def handle(self, method, path, body=None):
        reply = super().handle(method, path, body)
        if path == "/api/next":
            return {**reply, "image": self.image, "angle": self.angle, "aspect": self.aspect}
        return reply


def _client_for(app) -> AppClient:
    ticks = itertools.count()  # fake clock: 1 s per read, so a touch wait expires at once
    client = AppClient("http://fake", sleep=lambda s: None, clock=lambda: float(next(ticks)))
    client._call = app.handle
    return client


class FakeVLM:
    """Stands in for VLMGrabClient: a fixed grab point, or an exception, per call."""

    def __init__(self, point=(0.6, 0.4), error: BaseException | None = None):
        self.point, self.error = point, error
        self.calls: list[tuple[str, str]] = []

    def predict_image_bytes(self, image_bytes, object_name="object", prompt=None, mime=""):
        self.calls.append((object_name, mime))
        if self.error is not None:
            raise self.error
        return GrabPrediction(*self.point, object_name, "fake", 12.0, "fake-model")


def _trial(**kw) -> Trial:
    defaults = dict(
        trial_id=1,
        target=(0.5, 0.5),
        object="mug",
        image="/static/images/mug.svg",
        angle=30.0,
        aspect=1.44,
    )
    return Trial(**{**defaults, **kw})


# -- rotation parity -------------------------------------------------------------------------


def test_rotate_norm_point_matches_app_server_rotate_point():
    pytest.importorskip("flask")
    server = _load("rotation_parity_server", SERVER)
    assert server.PHOTO_ASPECT == PHOTO_ASPECT
    for point in [(0.5, 0.5), (0.625, 0.5), (0.2, 0.8), (0.0, 1.0), (0.4434, 0.5423)]:
        for angle in [-45.0, -12.5, 0.0, 7.0, 30.0, 90.0, 180.0]:
            for aspect in [0.69, 1.0, 1.44, 1.6, 2.1]:
                expected = server.rotate_point(*point, angle, aspect)
                assert rotate_norm_point(point, angle, aspect) == (expected["x"], expected["y"])
    # aspect None: the server falls back to PHOTO_ASPECT (`aspect or PHOTO_ASPECT`).
    expected = server.rotate_point(0.3, 0.7, 15.0, PHOTO_ASPECT)
    assert rotate_norm_point((0.3, 0.7), 15.0, None) == (expected["x"], expected["y"])


@pytest.mark.parametrize(
    ("point", "angle", "aspect"),
    [((float("nan"), 0.5), 0.0, 1.6), ((0.5, 0.5), float("inf"), 1.6), ((0.5, 0.5), 0.0, 0.0)],
)
def test_rotate_norm_point_rejects_non_finite_inputs(point, angle, aspect):
    with pytest.raises(ValueError):
        rotate_norm_point(point, angle, aspect)


def test_next_trial_reads_image_angle_and_aspect_and_ignores_bad_values():
    app = ImageApp(angle=12.5, aspect=1.44)
    trial = _client_for(app).next_trial()
    assert (trial.image, trial.angle, trial.aspect) == ("/static/images/mug.svg", 12.5, 1.44)

    for bad in [{"angle": "x", "aspect": -1}, {"angle": True, "aspect": float("nan")}]:
        client = AppClient("http://fake", sleep=lambda s: None)
        client._call = lambda m, p, b=None, bad=bad: (
            {"trial_id": 1, "object": "mug", "target": {"x": 0.5, "y": 0.5}, "image": "", **bad}
            if p == "/api/next"
            else []
        )
        trial = client.next_trial()
        assert (trial.image, trial.angle, trial.aspect) == (None, 0.0, None)


# -- resolver --------------------------------------------------------------------------------


def test_resolver_rotates_caches_per_object_and_rasterizes_repo_svgs():
    vlm = FakeVLM(point=(0.6, 0.4))
    resolver = VLMTargetResolver(vlm, static_dir=STATIC)
    first = resolver.resolve(_trial(angle=30.0))
    second = resolver.resolve(_trial(trial_id=2, angle=-20.0))
    assert first.used_vlm and not first.cached
    assert second.used_vlm and second.cached
    assert first.target == rotate_norm_point((0.6, 0.4), 30.0, 1.44)
    assert second.target == rotate_norm_point((0.6, 0.4), -20.0, 1.44)
    assert len(vlm.calls) == 1  # one query for the mug, the second trial is a cache hit
    resolver.resolve(_trial(trial_id=3, object="key", image="/static/images/key.svg"))
    assert len(vlm.calls) == 2
    # Pillow (or cairosvg) turns the SVG into a PNG a GPU backend can decode.
    pytest.importorskip("PIL")
    assert vlm.calls[0] == ("mug", "image/png")
    assert (resolver.queries, resolver.cache_hits, resolver.fallbacks) == (2, 1, 0)


def test_resolver_without_cache_queries_every_trial():
    vlm = FakeVLM()
    resolver = VLMTargetResolver(vlm, static_dir=STATIC, cache=False)
    for k in range(3):
        assert resolver.resolve(_trial(trial_id=k + 1)).used_vlm
    assert len(vlm.calls) == 3 and resolver.cache_hits == 0


@pytest.mark.parametrize(
    ("vlm", "trial", "reason"),
    [
        (FakeVLM(error=VLMError("Cannot reach VLM server")), _trial(), "Cannot reach"),
        (FakeVLM(error=TimeoutError("timed out")), _trial(), "timed out"),
        (FakeVLM(error=RuntimeError("backend bug")), _trial(), "backend bug"),
        (FakeVLM(point=(0.98, 0.02)), _trial(angle=45.0, aspect=0.7), "outside"),
        (FakeVLM(), _trial(image=None), "no image"),
        (FakeVLM(), _trial(image="/static/images/missing.svg"), "not found"),
        (FakeVLM(), _trial(image="/static/../server.py"), "not found"),  # no path escape
    ],
)
def test_resolver_falls_back_to_the_app_target(vlm, trial, reason):
    resolver = VLMTargetResolver(vlm, static_dir=STATIC)
    res = resolver.resolve(trial)
    assert res.target == trial.target and not res.used_vlm
    assert reason in res.fallback_reason
    assert resolver.fallbacks == 1 and resolver.vlm_used == 0


def test_resolver_on_the_tablet_needs_the_screen_shape_but_sim_assumes_16_10():
    vlm = FakeVLM(point=(0.6, 0.4))
    tablet = VLMTargetResolver(vlm, static_dir=STATIC, require_aspect=True)
    res = tablet.resolve(_trial(aspect=None))
    assert not res.used_vlm and "screen shape" in res.fallback_reason and vlm.calls == []
    assert tablet.resolve(_trial(aspect=1.44)).used_vlm

    sim = VLMTargetResolver(vlm, static_dir=STATIC)
    res = sim.resolve(_trial(aspect=None, angle=0.0))
    assert res.used_vlm and res.target == rotate_norm_point((0.6, 0.4), 0.0, PHOTO_ASPECT)


def test_resolver_counts_requests_and_cache_hits_even_when_the_trial_falls_back():
    failing = VLMTargetResolver(FakeVLM(error=TimeoutError("timed out")), static_dir=STATIC)
    failing.resolve(_trial())
    assert (failing.queries, failing.latencies_ms, failing.fallbacks) == (1, [], 1)

    # Cached, but this trial's rotation pushes it off screen: a cache hit and a fallback.
    resolver = VLMTargetResolver(FakeVLM(point=(0.98, 0.02)), static_dir=STATIC)
    assert resolver.resolve(_trial(angle=0.0)).used_vlm
    assert not resolver.resolve(_trial(trial_id=2, angle=45.0, aspect=0.7)).used_vlm
    assert (resolver.queries, resolver.cache_hits, resolver.fallbacks) == (1, 1, 1)


def test_resolver_does_not_swallow_ctrl_c():
    resolver = VLMTargetResolver(FakeVLM(error=KeyboardInterrupt()), static_dir=STATIC)
    with pytest.raises(KeyboardInterrupt):
        resolver.resolve(_trial())


class _ImageHandler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path != "/static/images/remote.png":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.end_headers()
        self.wfile.write(b"\x89PNG fake")

    def log_message(self, *args):
        pass


def _serve(handler) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_resolver_fetches_images_missing_locally_from_the_app(tmp_path):
    server = _serve(_ImageHandler)
    try:
        vlm = FakeVLM()
        resolver = VLMTargetResolver(
            vlm, app_url=f"http://127.0.0.1:{server.server_port}/", static_dir=tmp_path
        )
        assert resolver.resolve(_trial(image="/static/images/remote.png")).used_vlm
        assert vlm.calls == [("mug", "image/png")]
        assert not resolver.resolve(_trial(image="/static/images/gone.png")).used_vlm
    finally:
        server.shutdown()
        server.server_close()


class _StallingVLM(BaseHTTPRequestHandler):
    """Accepts the request, then never answers in time."""

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        time.sleep(1.0)

    def log_message(self, *args):
        pass


def test_real_vlm_client_timeout_falls_back_quickly():
    server = _serve(_StallingVLM)
    try:
        client = VLMGrabClient(url=f"http://127.0.0.1:{server.server_port}", timeout_s=0.2)
        resolver = VLMTargetResolver(client, static_dir=STATIC)
        started = time.monotonic()
        res = resolver.resolve(_trial())
        assert time.monotonic() - started < 0.9
        assert not res.used_vlm and res.target == (0.5, 0.5)
        assert "VLMError" in res.fallback_reason
    finally:
        server.shutdown()
        server.server_close()


# -- transient retries -----------------------------------------------------------------------


LOST = object()  # a tap that finishes but the screen never registers


class FlakyTapper:
    """Fails the first taps (an exception, or LOST: no touch posted), then taps like the sim."""

    def __init__(self, client, errors):
        self.inner = SimTapper(client, SimTablet(nonlinearity_mm=0.0, noise_mm=0.0))
        self.errors = list(errors)
        self.taps = 0

    def tap(self, trial_id, command_mm):
        self.taps += 1
        if self.errors:
            error = self.errors.pop(0)
            if error is LOST:
                return  # wait_for_tap then times out for this trial
            raise error
        self.inner.tap(trial_id, command_mm)


def _retry(client, tapper, **kw):
    kw.setdefault("sleep", lambda s: None)
    return run_app_trial_with_retries(
        client, nominal_frame(), NoCorrection(), tapper, timeout=0.1, **kw
    )


def test_retry_re_taps_the_same_trial_after_a_lost_touch(tmp_path):
    app = FakeApp()
    client = _client_for(app)
    tapper = FlakyTapper(client, [LOST])
    seen = []
    with TrialLog(tmp_path / "trials.csv") as log:
        trial, error, retries = _retry(
            client, tapper, log=log, max_retries=2, on_retry=lambda *a: seen.append(a)
        )
    # The picture only changes after a registered tap: same trial 1, one /api/next in all.
    assert retries == 1 and trial.trial_id == 1 and app.trial_id == 1
    assert tapper.taps == 2
    assert error < 5.0
    assert seen[0][:2] == (1, 2) and isinstance(seen[0][2], TouchTimeout)
    assert "no tap for trial 1" in str(seen[0][2])
    rows = (tmp_path / "trials.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 2  # header + the one trial that finished


def test_retry_is_off_by_default_and_gives_up_after_the_limit():
    app = FakeApp()
    client = _client_for(app)
    with pytest.raises(TouchTimeout):
        _retry(client, FlakyTapper(client, [LOST]))
    assert app.trial_id == 1
    tapper = FlakyTapper(client, [LOST, LOST, LOST])
    with pytest.raises(TouchTimeout):
        _retry(client, tapper, max_retries=2)
    assert tapper.taps == 3
    assert app.trial_id == 2  # one new picture per call: giving up never shows another one


def _count_nexts(app):
    """Wrap `app.handle` so the returned list grows by one per POST /api/next."""
    nexts, real = [], app.handle

    def handle(method, path, body=None):
        if (method, path.split("?")[0]) == ("POST", "/api/next"):
            nexts.append(path)
        return real(method, path, body)

    app.handle = handle
    return nexts


def test_a_late_touch_is_scored_instead_of_tapping_again(tmp_path):
    app = FakeApp()
    nexts = _count_nexts(app)
    client = _client_for(app)
    client._call = app.handle
    inner = SimTapper(client, SimTablet(nonlinearity_mm=0.0, noise_mm=0.0))
    late = []

    class LateTapper:
        """The first tap's touch reaches the app only after the wait timed out."""

        def __init__(self):
            self.taps = 0

        def tap(self, trial_id, command_mm):
            self.taps += 1
            late.append((trial_id, command_mm))

    tapper = LateTapper()

    def deliver_late_touch():  # runs after the timeout, before the re-tap
        inner.tap(*late[0])

    with TrialLog(tmp_path / "trials.csv") as log:
        trial, error, retries = _retry(
            client, tapper, log=log, max_retries=2, before_retry=deliver_late_touch
        )
    assert retries == 1 and trial.trial_id == 1
    assert tapper.taps == 1  # scored the late touch: no second tap
    assert len(nexts) == 1  # and no new picture between the attempts
    assert error < 5.0
    rows = (tmp_path / "trials.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 2 and rows[1].startswith("1,")


def test_a_re_tap_stops_if_the_tablet_moved_on_to_another_trial():
    from benelux_hack.bench_app import AppError

    app = FakeApp()
    client = _client_for(app)
    tapper = FlakyTapper(client, [LOST])

    def someone_else_calls_next():
        app.handle("POST", "/api/next", {})

    with pytest.raises(AppError, match="shows trial 2, not trial 1"):
        _retry(client, tapper, max_retries=2, before_retry=someone_else_calls_next)
    assert tapper.taps == 1


def test_retry_does_not_repeat_a_finished_tap_on_other_timeouts(tmp_path):
    """Only a missing touch is retried: a timeout writing the log must not tap again."""

    class SlowLog:
        def write(self, *args):
            raise TimeoutError("results share timed out")

    client = _client_for(FakeApp())
    tapper = FlakyTapper(client, [])
    with pytest.raises(TimeoutError, match="results share"):
        _retry(client, tapper, log=SlowLog(), max_retries=3)
    assert tapper.taps == 1
    tapper = FlakyTapper(client, [TimeoutError("plain timeout from the arm service")])
    with pytest.raises(TimeoutError):
        _retry(client, tapper, max_retries=3)
    assert tapper.taps == 1


@pytest.mark.parametrize(
    "error", [WorkspaceError("z below floor"), KeyboardInterrupt(), ValueError("bad")]
)
def test_retry_never_retries_safety_errors_or_ctrl_c(error):
    client = _client_for(FakeApp())
    tapper = FlakyTapper(client, [error])
    recovered = []
    with pytest.raises(type(error)):
        _retry(client, tapper, max_retries=5, recover=lambda: recovered.append(1))
    assert tapper.taps == 1 and recovered == []


def test_dobot_error_is_retried_only_after_the_arm_recovers():
    client = _client_for(FakeApp())
    # Without a recover hook (e.g. the Jetson service) a DobotError is not retried.
    tapper = FlakyTapper(client, [DobotError("arm did not reach")])
    with pytest.raises(DobotError):
        _retry(client, tapper, max_retries=3)
    assert tapper.taps == 1

    recovered = []
    tapper = FlakyTapper(client, [DobotError("arm did not reach")])
    _, _, retries = _retry(client, tapper, max_retries=3, recover=lambda: recovered.append(1))
    assert retries == 1 and recovered == [1] and tapper.taps == 2

    # If the arm cannot recover, that error ends the run.
    def broken_recover():
        raise DobotError("arm did not come to rest")

    tapper = FlakyTapper(client, [DobotError("arm did not reach")])
    with pytest.raises(DobotError, match="come to rest"):
        _retry(client, tapper, max_retries=3, recover=broken_recover)
    assert tapper.taps == 1


@pytest.mark.parametrize(
    "kw", [{"max_retries": -1}, {"max_retries": True}, {"retry_delay_s": float("nan")}]
)
def test_retry_rejects_bad_settings(kw):
    client = _client_for(FakeApp())
    with pytest.raises(ValueError):
        _retry(client, FlakyTapper(client, []), **kw)


# -- the CLI ---------------------------------------------------------------------------------


@pytest.fixture
def mock_vlm_url():
    server_mod = _load("vlm_server_for_bench", REPO / "scripts" / "vlm_server.py")
    server = server_mod.make_server("127.0.0.1", 0, server_mod.create_backend("mock"), quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def _bench_args(tmp_path, *extra):
    out = ["--tapper", "sim", "--server", "http://fake", "--out", str(tmp_path / "trials.csv")]
    return [*out, *extra]


def test_cli_sim_with_mock_vlm_end_to_end(tmp_path, monkeypatch, capsys, mock_vlm_url):
    app = ImageApp(angle=20.0, aspect=1.44)
    script = _load_run_tap_bench()
    monkeypatch.setattr(script, "AppClient", lambda url: _client_for(app))
    args = ["--trials", "12", "--bump-at", "6", "--vlm-url", mock_vlm_url, "--vlm-timeout", "5"]
    assert script.main(_bench_args(tmp_path, *args)) == 0
    out = capsys.readouterr().out
    assert "backend=mock" in out
    assert "VLM targets: 12/12 used (1 queries, 11 cached, 0 fallbacks" in out
    assert "VLM fallback" not in out
    rows = (tmp_path / "trials.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 13
    # The logged target is the mock VLM's point for the mug, turned like the picture (20 deg on
    # a 1.44 screen): not the app's grab point, and not the unrotated VLM point.
    image, mime = prepare_image_bytes((STATIC / "images" / "mug.svg").read_bytes(), "image/svg+xml")
    pred = VLMGrabClient(url=mock_vlm_url).predict_image_bytes(image, "mug", mime=mime)
    frame = nominal_frame()
    expected = norm_to_mm(frame, rotate_norm_point((pred.x, pred.y), 20.0, 1.44))
    unrotated = norm_to_mm(frame, (pred.x, pred.y))
    assert math.dist(expected, unrotated) > 5.0  # the check below can tell them apart
    assert math.dist(expected, norm_to_mm(frame, GRABS[1])) > 5.0
    for row in rows[1:]:
        logged = dict(zip(rows[0].split(","), row.split(","), strict=True))
        assert (float(logged["target_x_mm"]), float(logged["target_y_mm"])) == pytest.approx(
            expected, abs=2e-3
        )


def test_cli_vlm_unreachable_falls_back_to_app_targets(tmp_path, monkeypatch, capsys):
    app = ImageApp()
    script = _load_run_tap_bench()
    monkeypatch.setattr(script, "AppClient", lambda url: _client_for(app))
    server = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    dead_url = f"http://127.0.0.1:{server.server_port}"
    server.server_close()  # nothing listens there any more
    args = ["--trials", "3", "--vlm", "--vlm-url", dead_url, "--vlm-timeout", "0.5"]
    assert script.main(_bench_args(tmp_path, *args)) == 0
    out = capsys.readouterr().out
    assert "unreachable" in out
    assert out.count("VLM fallback") == 3
    assert "VLM targets: 0/3 used (3 queries, 0 cached, 3 fallbacks)" in out  # 3 sent, all failed


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--tap-retries", "-1"], "--tap-retries"),
        (["--level-file", "x.json"], "--level-file is for --tapper dobot"),
        (["--vlm-timeout", "0"], "--vlm-timeout"),
    ],
)
def test_cli_rejects_bad_vlm_retry_and_level_flags(tmp_path, capsys, extra, message):
    script = _load_run_tap_bench()
    with pytest.raises(SystemExit):
        script.main(_bench_args(tmp_path, *extra))
    assert message in capsys.readouterr().err


def _level_file(tmp_path, centre=(230.0, 10.0)) -> Path:
    a, b, c = -50.0, 0.004, -0.01
    record = {
        "plane": {"a": a, "b": b, "c": c},
        "centre": {"x": centre[0], "y": centre[1], "z": a + b * centre[0] + c * centre[1]},
        "recommended": {"DOBOT_PRESS_MM": 0.5},
    }
    path = tmp_path / "tablet_level.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_cli_level_file_reaches_the_local_arm_and_the_frame(tmp_path, monkeypatch, capsys):
    import benelux_hack.dobot as dobot_mod

    script = _load_run_tap_bench()
    opened = []

    class FakeArm:
        @classmethod
        def from_config(cls, **kw):
            opened.append(kw)
            return cls()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def tap(self, x, y):
            raise WorkspaceError("stop after the first tap")

    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    # config.get's default path was bound at import: keep this laptop's .env (e.g. its
    # DOBOT_PRESS_MM) from coming back after the delenv calls below.
    monkeypatch.setattr(config, "load_env", lambda *args, **kwargs: None)
    monkeypatch.delenv("DOBOT_URL", raising=False)
    monkeypatch.delenv("DOBOT_PRESS_MM", raising=False)
    monkeypatch.delenv("DOBOT_HOVER_MM", raising=False)
    monkeypatch.setenv("TABLET_PPI", "264")
    monkeypatch.setattr(script, "AppClient", lambda url: _client_for(FakeApp()))
    monkeypatch.setattr(dobot_mod, "DobotArm", FakeArm)
    level = _level_file(tmp_path)
    out_csv = str(tmp_path / "trials.csv")
    rc = script.main(
        ["--tapper", "dobot", "--yes", "--trials", "1", "--level-file", str(level)]
        + ["--server", "http://fake", "--out", out_csv]
    )
    assert rc == 1  # the fake arm's WorkspaceError stops the run cleanly
    tablet = opened[0]["tablet"]
    assert tablet.plane == pytest.approx((-50.0, 0.004, -0.01))
    assert tablet.centre_mm == (230.0, 10.0) and tablet.press_mm == 0.5
    out = capsys.readouterr().out
    assert "centre=(230.0, 10.0) mm" in out and "Stopped: stop after the first tap" in out
    frame, _ = script.frame_guess("dobot", centre_mm=(230.0, 10.0))
    assert frame == real_tablet().frame((230.0, 10.0))


def test_cli_level_file_is_refused_for_the_jetson_service_and_when_malformed(
    tmp_path, monkeypatch, capsys
):
    script = _load_run_tap_bench()
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.setattr(script, "AppClient", lambda url: _client_for(FakeApp()))
    level = _level_file(tmp_path)
    monkeypatch.setenv("DOBOT_URL", "http://jetson.invalid:8000")
    rc = script.main(
        ["--tapper", "dobot", "--yes", "--level-file", str(level), "--server", "http://fake"]
    )
    assert rc == 1 and "requires a local DobotArm" in capsys.readouterr().out

    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    rc = script.main(["--tapper", "dobot", "--yes", "--level-file", str(bad)])
    assert rc == 1 and "Bad level file" in capsys.readouterr().out


@pytest.mark.parametrize("bad_retries", [float("inf"), float("nan"), 1.5])
def test_retry_rejects_non_integer_and_infinite_max_retries(bad_retries):
    client = _client_for(FakeApp())
    with pytest.raises(ValueError, match="max_retries"):
        _retry(client, FlakyTapper(client, []), max_retries=bad_retries)


def test_retry_aborts_immediately_when_arm_is_unhomed_above_hover():
    from test_dobot import FakeDevice, make_arm

    app = FakeApp()
    client = _client_for(app)
    script = _load_run_tap_bench()
    device = FakeDevice(start=(12.3, 0.0, -11.4, 0.0))  # unhomed folded pose above hover_z
    with make_arm(device) as arm:
        tapper = script.DobotTapper(arm)
        with pytest.raises(DobotError, match="outside"):
            _retry(client, tapper, max_retries=3, recover=tapper.recover)
    assert app.trial_id == 1  # did not burn fresh trials retrying an unhomed arm
    assert device.moves == []


class _RedirectImageHandler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(302)
        self.send_header("Location", "http://127.0.0.1:1/secret.png")
        self.end_headers()

    def log_message(self, *args):
        pass


def test_resolver_rejects_external_image_urls_redirects_and_out_of_range_predictions(tmp_path):
    vlm = FakeVLM(point=(0.6, 0.4))
    resolver = VLMTargetResolver(vlm, static_dir=STATIC)
    for bad_ref in (
        "http://evil.invalid/static/images/mug.svg",
        "//evil.invalid/static/images/mug.svg",
    ):
        res = resolver.resolve(_trial(image=bad_ref))
        assert not res.used_vlm and res.target == (0.5, 0.5)
    assert vlm.calls == []

    # HTTP redirect from app_url must not be followed.
    server = _serve(_RedirectImageHandler)
    try:
        redirect_resolver = VLMTargetResolver(
            vlm, app_url=f"http://127.0.0.1:{server.server_port}", static_dir=tmp_path
        )
        res = redirect_resolver.resolve(_trial(image="/static/images/redirect.png"))
        assert not res.used_vlm and "redirect" in res.fallback_reason.lower()
    finally:
        server.shutdown()
        server.server_close()

    # Out-of-bounds raw prediction must not slip through when narrow aspect scales y into [0, 1].
    oob_resolver = VLMTargetResolver(FakeVLM(point=(0.5, 1.5)), static_dir=STATIC)
    res = oob_resolver.resolve(_trial(angle=0.0, aspect=0.5))
    assert not res.used_vlm and "outside" in res.fallback_reason


def test_cli_sim_combines_neural_corrector_with_vlm(tmp_path, monkeypatch, capsys, mock_vlm_url):
    pytest.importorskip("numpy")
    from benelux_hack.neural_corrector import NumpyTransformerWeights

    weights = NumpyTransformerWeights.random_init(
        d_model=16, nhead=2, num_layers=1, d_ff=32, context_len=4, seed=5
    )
    npz_path = tmp_path / "model.npz"
    weights.save_npz(npz_path)

    app = ImageApp(angle=15.0, aspect=1.44)
    script = _load_run_tap_bench()
    monkeypatch.setattr(script, "AppClient", lambda url: _client_for(app))
    rc = script.main(
        _bench_args(
            tmp_path,
            "--corrector",
            "neural",
            "--weights",
            str(npz_path),
            "--trials",
            "4",
            "--vlm-url",
            mock_vlm_url,
            "--tap-retries",
            "1",
        )
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "VLM targets: 4/4 used (1 queries, 3 cached, 0 fallbacks" in out
    rows = (tmp_path / "trials.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 5


def test_a_lost_position_model_is_never_retried():
    from benelux_hack.dobot import ArmPositionError

    client = _client_for(FakeApp())
    recovered = []
    tapper = FlakyTapper(client, [ArmPositionError("blocked")])
    with pytest.raises(ArmPositionError):
        _retry(client, tapper, max_retries=3, recover=lambda: recovered.append(1))
    assert tapper.taps == 1 and not recovered  # stop: no recovery motion, no second tap


def test_a_dobot_error_is_retried_once_until_a_trial_succeeds():
    from benelux_hack.bench_app import DobotRetryGate

    client = _client_for(FakeApp())
    gate = DobotRetryGate()
    recover = lambda: None  # noqa: E731
    # Two arm failures in a row: the second is not retried, even with retries left.
    tapper = FlakyTapper(client, [DobotError("no reply"), DobotError("no reply")])
    with pytest.raises(DobotError):
        _retry(client, tapper, max_retries=3, recover=recover, dobot_retry_gate=gate)
    assert tapper.taps == 2
    # The gate is per run: still used up for the next trial, until one succeeds.
    gate = DobotRetryGate()
    tapper = FlakyTapper(client, [DobotError("no reply")])
    assert _retry(client, tapper, max_retries=3, recover=recover, dobot_retry_gate=gate)[2] == 1
    assert gate.open  # the good trial reopened it
    tapper = FlakyTapper(client, [DobotError("no reply")])
    assert _retry(client, tapper, max_retries=3, recover=recover, dobot_retry_gate=gate)[2] == 1
    # Lost touches are not arm failures: they keep their own retry budget.
    tapper = FlakyTapper(client, [LOST, LOST])
    assert _retry(client, tapper, max_retries=3, dobot_retry_gate=gate)[2] == 2


def test_resolver_validates_app_url_and_bypasses_ambient_proxy_on_loopback(tmp_path, monkeypatch):
    import urllib.request

    vlm = FakeVLM()
    for bad_url in (
        "file:///etc/passwd",
        "http://user:pass@127.0.0.1:5000",
        "http://127.0.0.1:70000",
    ):
        with pytest.raises(ValueError):
            VLMTargetResolver(vlm, app_url=bad_url, static_dir=tmp_path)

    server = _serve(_ImageHandler)
    try:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.setenv("https_proxy", "http://127.0.0.1:1")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _host: False)

        resolver = VLMTargetResolver(
            vlm, app_url=f"http://127.0.0.1:{server.server_port}/", static_dir=tmp_path
        )
        res = resolver.resolve(_trial(image="/static/images/remote.png"))
        assert res.used_vlm is True
        assert vlm.calls == [("mug", "image/png")]
    finally:
        server.shutdown()
        server.server_close()

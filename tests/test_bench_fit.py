"""Tests for real-to-sim calibration (`bench_fit.py`) and visual simulator HTTP API."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from benelux_hack.bench import TrialLog
from benelux_hack.bench_fit import (
    SimConfig,
    fit_sim_config,
    fit_sim_tablet,
    in_workspace,
    load_trial_pairs,
    recommend_jump_mm,
    tap_in_bounds,
)
from benelux_hack.bench_sim import CENTRE_MM, SIZE_PX, SimTablet, nominal_frame

VIEW_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sim_bench_view.py"


def _load_view_module():
    spec = importlib.util.spec_from_file_location("sim_bench_view", VIEW_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_sim_csv(path: Path, tablet: SimTablet, n_trials: int, seed: int = 11) -> None:
    frame = nominal_frame()
    w, h = frame.size_px
    rng = random.Random(seed)
    with TrialLog(path) as log:
        for trial_id in range(n_trials):
            target_px = (rng.uniform(120, w - 120), rng.uniform(120, h - 120))
            target_mm = frame.to_mm(target_px)
            command_mm = target_mm
            touch_mm = frame.to_mm(tablet.tap(command_mm))
            log.write(trial_id, target_mm, command_mm, touch_mm, at=1000.0 + trial_id)


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


# -- bench_fit: real-to-sim calibration -------------------------------------------------------


def test_fit_sim_tablet_recovers_exact_noiseless_params(tmp_path):
    truth = SimTablet(
        seed=0,
        offset_mm=(4.5, -2.5),
        rotation_deg=2.2,
        scale=1.015,
        nonlinearity_mm=0.0,
        noise_mm=0.0,
    )
    csv_path = tmp_path / "trials.csv"
    _write_sim_csv(csv_path, truth, n_trials=24)

    cfg, fitted = fit_sim_tablet(csv_path, seed=7)
    assert isinstance(cfg, SimConfig)
    assert cfg.n_trials == 24
    assert cfg.offset_mm == pytest.approx((4.5, -2.5), abs=1e-3)
    assert cfg.rotation_deg == pytest.approx(2.2, abs=1e-3)
    assert cfg.scale == pytest.approx(1.015, abs=1e-5)
    assert cfg.noise_mm == pytest.approx(0.0, abs=2e-3)
    assert cfg.residual_rms_mm == pytest.approx(0.0, abs=2e-3)

    # Returned SimTablet reproduces the true landing positions tightly.
    for cmd in [(190.0, 40.0), (220.0, 0.0), (260.0, -70.0)]:
        assert fitted.landing_mm(cmd) == pytest.approx(truth.landing_mm(cmd), abs=2e-3)


def test_fit_sim_tablet_recovers_noisy_params_within_tight_tolerance(tmp_path):
    truth = SimTablet(
        seed=42,
        offset_mm=(-3.2, 5.1),
        rotation_deg=-1.8,
        scale=0.985,
        nonlinearity_mm=0.0,
        noise_mm=0.45,
    )
    csv_path = tmp_path / "noisy_trials.csv"
    _write_sim_csv(csv_path, truth, n_trials=120, seed=99)

    cfg, fitted = fit_sim_tablet(csv_path, seed=3)
    assert cfg.n_trials == 120
    assert cfg.offset_mm == pytest.approx((-3.2, 5.1), abs=0.2)
    assert cfg.rotation_deg == pytest.approx(-1.8, abs=0.2)
    assert cfg.scale == pytest.approx(0.985, abs=0.004)
    assert cfg.noise_mm == pytest.approx(0.45, abs=0.08)
    assert cfg.residual_rms_mm == pytest.approx(0.45 * math.sqrt(2.0), abs=0.12)
    assert fitted.noise_mm == pytest.approx(cfg.noise_mm)
    assert fitted.offset == pytest.approx(cfg.offset_mm)


def test_load_and_fit_validation_errors(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("trial_id,foo,bar\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_trial_pairs(bad_csv)

    with pytest.raises(ValueError, match="at least 3"):
        fit_sim_config([((200.0, 0.0), (201.0, 0.0)), ((220.0, 0.0), (221.0, 0.0))])

    with pytest.raises(ValueError, match="collinear"):
        fit_sim_config(
            [
                ((200.0, 0.0), (201.0, 0.0)),
                ((220.0, 0.0), (221.0, 0.0)),
                ((240.0, 0.0), (241.0, 0.0)),
            ]
        )


def test_recommend_jump_mm_floors_and_scales():
    assert recommend_jump_mm(0.0) == 2.0
    assert recommend_jump_mm(0.25) == 2.0
    assert recommend_jump_mm(0.3) == 2.0
    assert recommend_jump_mm(0.5) == pytest.approx(round(6.5 * 0.5, 1))
    assert recommend_jump_mm(1.0) == 6.5
    with pytest.raises(ValueError):
        recommend_jump_mm(-0.1)
    with pytest.raises(ValueError):
        recommend_jump_mm(float("nan"))


# -- bench_fit: workspace & off-glass rejection -----------------------------------------------


def test_tap_in_bounds_accepts_valid_and_rejects_workspace_or_off_glass():
    tablet = SimTablet(
        seed=0,
        offset_mm=(0.0, 0.0),
        rotation_deg=0.0,
        scale=1.0,
        nonlinearity_mm=0.0,
        noise_mm=0.0,
    )
    w, h = SIZE_PX

    hit = tap_in_bounds(tablet, CENTRE_MM)
    assert hit is not None
    assert 0.0 <= hit[0] <= w and 0.0 <= hit[1] <= h
    assert hit == pytest.approx((w / 2.0, h / 2.0))

    # Outside Dobot workspace box (x in [150, 300], y in [-150, 150])
    assert not in_workspace((149.9, 0.0))
    assert not in_workspace((300.1, 0.0))
    assert not in_workspace((220.0, -150.1))
    assert not in_workspace((220.0, 150.1))
    assert not in_workspace((float("nan"), 0.0))
    for bad_cmd in [(140.0, 0.0), (305.0, 0.0), (220.0, 160.0), (220.0, -160.0)]:
        assert tap_in_bounds(tablet, bad_cmd) is None

    # Inside x/y box, but beyond Dobot's 310 mm reach radius: hypot(290, 120) = 313.8 > 310
    assert not in_workspace((290.0, 120.0))
    assert tap_in_bounds(tablet, (290.0, 120.0)) is None

    # Inside Dobot workspace (x=295 <= 300, reach=295 <= 310), but off-glass (> 288.1 mm)
    assert in_workspace((295.0, 0.0))
    assert tap_in_bounds(tablet, (295.0, 0.0)) is None

    # Shifted tablet causes an otherwise near-edge command to fall off glass
    shifted = SimTablet(
        seed=0,
        offset_mm=(10.0, 0.0),
        rotation_deg=0.0,
        scale=1.0,
        nonlinearity_mm=0.0,
        noise_mm=0.0,
    )
    assert in_workspace((285.0, 0.0))
    assert tap_in_bounds(shifted, (285.0, 0.0)) is None


# -- sim_bench_view: local HTTP server API tests ----------------------------------------------


def test_visual_simulator_http_api_step_bump_reset(tmp_path):
    view = _load_view_module()

    # Also exercise --from-csv parameterization end-to-end.
    truth = SimTablet(
        seed=5,
        offset_mm=(3.5, -1.5),
        rotation_deg=1.4,
        scale=1.01,
        nonlinearity_mm=0.0,
        noise_mm=0.4,
    )
    csv_path = tmp_path / "real_run.csv"
    _write_sim_csv(csv_path, truth, n_trials=40, seed=5)
    session = view.SimBenchSession.from_csv(csv_path, corrector="affine", seed=0)

    server = view.make_server("127.0.0.1", 0, session)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        # 1. Self-contained HTML page
        with urllib.request.urlopen(f"{base}/", timeout=5.0) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "text/html" in resp.headers.get("Content-Type", "")
            assert "<canvas" in html and "/api/step" in html and "/api/bump" in html

        # 2. Initial GET /api/state
        status, state = _http_json(f"{base}/api/state")
        assert status == 200
        assert state["trial_count"] == 0
        assert state["corrector"] == "affine"
        assert state["fitted_config"] is not None
        assert state["fitted_config"]["n_trials"] == 40
        assert state["jump_mm"] == pytest.approx(recommend_jump_mm(session.sim_config.noise_mm))

        # 3. POST /api/step (random target)
        status, stepped = _http_json(f"{base}/api/step", "POST", {})
        assert status == 200
        assert stepped["trial_count"] == 1
        assert stepped["last_step"]["missed"] is False
        assert stepped["last_step"]["error_mm"] >= 0.0
        assert stepped["rolling_mean_mm"] == pytest.approx(stepped["last_step"]["error_mm"])

        # 4. POST /api/step (custom click-on-tablet target)
        status, custom = _http_json(f"{base}/api/step", "POST", {"target_mm": [225.0, -20.0]})
        assert status == 200
        assert custom["trial_count"] == 2
        assert custom["last_step"]["target_mm"] == pytest.approx([225.0, -20.0])

        # 5. POST /api/bump triggers real SimTablet.bump()
        before_offset = custom["tablet"]["offset_mm"]
        before_rot = custom["tablet"]["rotation_deg"]
        status, bumped = _http_json(
            f"{base}/api/bump", "POST", {"shift_mm": 5.0, "rotation_deg": 1.5}
        )
        assert status == 200
        assert bumped["bump_count"] == 1
        assert bumped["bump_trials"] == [2]
        assert bumped["tablet"]["offset_mm"] != before_offset
        assert bumped["tablet"]["rotation_deg"] != before_rot

        # Step right after bump records bumped_before=True
        status, after_bump = _http_json(f"{base}/api/step", "POST", {})
        assert status == 200
        assert after_bump["trial_count"] == 3
        assert after_bump["last_step"]["bumped_before"] is True

        # 6. POST /api/reset switches corrector and clears history
        status, reset = _http_json(f"{base}/api/reset", "POST", {"corrector": "none", "seed": 2})
        assert status == 200
        assert reset["trial_count"] == 0
        assert reset["bump_count"] == 0
        assert reset["history"] == []
        assert reset["corrector"] == "none"
        assert reset["seed"] == 2

        # 7. Out-of-workspace custom target records a clean miss without crashing
        status, missed = _http_json(f"{base}/api/step", "POST", {"target_mm": [80.0, 0.0]})
        assert status == 200
        assert missed["missed_count"] == 1
        assert missed["last_step"]["missed"] is True
        assert missed["last_step"]["miss_reason"] == "workspace"
        assert missed["last_step"]["touch_mm"] is None

        # 8. Invalid corrector returns 400; unknown route returns 404
        status, err = _http_json(f"{base}/api/reset", "POST", {"corrector": "bogus"})
        assert status == 400
        assert "unknown corrector" in err["error"]

        status, err = _http_json(f"{base}/api/step", "POST", {"target_mm": [220.0]})
        assert status == 400
        assert "target_mm" in err["error"]

        status, err = _http_json(f"{base}/api/does-not-exist")
        assert status == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_sim_view_default_port_reads_env(monkeypatch):
    view = _load_view_module()
    monkeypatch.setenv("SIM_VIEW_PORT", "8075")
    assert view.default_port() == 8075
    monkeypatch.setenv("SIM_VIEW_PORT", "not-a-port")
    with pytest.raises(ValueError, match="SIM_VIEW_PORT"):
        view.default_port()


def test_fit_uses_the_pose_after_a_bump_and_noise_from_within_each_pose():
    # The Codex review case: 120 taps, 0.45 mm noise, the tablet knocked 5 mm / 1.5 deg at tap 60.
    tablet = SimTablet(
        seed=4, offset_mm=(4.5, -2.5), rotation_deg=2.2, scale=1.015,
        nonlinearity_mm=0.0, noise_mm=0.45,
    )  # fmt: skip
    frame = nominal_frame()
    w, h = frame.size_px
    rng = random.Random(8)
    pairs = []
    for i in range(120):
        if i == 60:
            tablet.offset = (4.893, -7.485)
            tablet.rotation = math.radians(0.7)
        command = frame.to_mm((rng.uniform(120, w - 120), rng.uniform(120, h - 120)))
        pairs.append((command, frame.to_mm(tablet.tap(command))))

    cfg = fit_sim_config(pairs)
    assert cfg.bumps == (60,)
    assert cfg.pose_trials == 60
    assert cfg.offset_mm == pytest.approx((4.893, -7.485), abs=0.3)
    assert cfg.rotation_deg == pytest.approx(0.7, abs=0.3)
    assert cfg.scale == pytest.approx(1.015, abs=0.005)
    assert cfg.noise_mm == pytest.approx(0.45, abs=0.1)  # not inflated by the bump
    assert recommend_jump_mm(cfg.noise_mm) < 4.0


def test_one_noisy_tap_does_not_split_the_log():
    tablet = SimTablet(seed=1, nonlinearity_mm=0.0, noise_mm=0.3)
    frame = nominal_frame()
    pairs = [
        (c, frame.to_mm(tablet.tap(c)))
        for c in (frame.to_mm((x, 300.0 + (x * 7) % 600)) for x in range(200, 1800, 50))
    ]
    command, touch = pairs[15]
    pairs[15] = (command, (touch[0] + 5.0, touch[1]))  # a single outlier
    assert fit_sim_config(pairs).bumps == ()


def test_bench_fit_cli_prints_fit_and_fails_cleanly(tmp_path, capsys):
    from benelux_hack import bench_fit

    csv_path = tmp_path / "trials_affine_20261204_0915.csv"
    _write_sim_csv(csv_path, SimTablet(seed=4, noise_mm=0.1), n_trials=30)

    assert bench_fit.main([str(csv_path)]) == 0
    fit = json.loads(capsys.readouterr().out)
    assert fit["n_trials"] == 30 and fit["recommended_jump_mm"] >= 2.0

    assert bench_fit.main([str(tmp_path / "missing.csv")]) == 1
    assert "error:" in capsys.readouterr().err

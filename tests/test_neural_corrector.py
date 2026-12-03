"""Tests for the In-Context Neural Corrector, domain-randomized sim, and training script.

Pure-Python tests run unconditionally (including bare CI without NumPy or PyTorch).
NumPy-only and PyTorch tests skip cleanly via `pytest.importorskip` when those packages are absent.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import random
import statistics
import sys
from pathlib import Path

import pytest

from benelux_hack.bench import TrialLog, distance, run_trial
from benelux_hack.bench_sim import CENTRE_MM, SimTablet, nominal_frame
from benelux_hack.neural_corrector import (
    DEFAULT_CONTEXT_LEN,
    DEFAULT_D_FF,
    DEFAULT_D_MODEL,
    DEFAULT_NHEAD,
    DEFAULT_NUM_LAYERS,
    BumpEvent,
    EpisodeConfig,
    NeuralCorrector,
    NumpyTransformerWeights,
    RandomizedBench,
    benchmark_numpy_latency,
    build_history_rows,
    build_query_row,
    export_weights_npz,
    load_weights_npz,
)

TRAIN_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_neural_corrector.py"


def _load_train_module():
    spec = importlib.util.spec_from_file_location("train_neural_corrector", TRAIN_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# -- Pure-Python tests (always run, zero third-party deps) ------------------------------------


def test_randomized_bench_produces_finite_episodes_with_bumps_backlash_and_outliers():
    rng = random.Random(42)
    cfg = EpisodeConfig.sample(rng, n_steps=80)
    assert 1 <= len(cfg.bumps) <= 3
    assert -10.0 <= cfg.offset_mm[0] <= 10.0
    assert -10.0 <= cfg.offset_mm[1] <= 10.0
    assert -5.0 <= cfg.rotation_deg <= 5.0
    assert 0.96 <= cfg.scale <= 1.04
    assert 0.0 <= cfg.nonlinearity_mm <= 2.0
    assert 0.0 <= cfg.backlash_mm <= 0.8
    assert 0.0 <= cfg.outlier_prob <= 0.03

    # Deterministic explicit episode verifying bumps, directional backlash, and stray outliers.
    explicit_cfg = EpisodeConfig(
        offset_mm=(3.5, -2.5),
        rotation_deg=2.0,
        scale=1.01,
        nonlinearity_mm=1.2,
        phases=(0.3, 1.1, 2.4),
        backlash_mm=0.6,
        noise_mm=(0.2, 0.3),
        bumps=(BumpEvent(step=25, shift_mm=(5.0, -4.0), rotation_deg=2.0),),
        outlier_prob=0.15,
        outlier_range_mm=(35.0, 65.0),
    )
    bench = RandomizedBench(explicit_cfg, seed=7)

    # Backlash opposes approach direction.
    b_pos = bench.backlash_error_mm((240.0, 0.0), (200.0, 0.0))
    b_neg = bench.backlash_error_mm((200.0, 0.0), (240.0, 0.0))
    assert b_pos == pytest.approx((-0.6, 0.0), abs=1e-9)
    assert b_neg == pytest.approx((0.6, 0.0), abs=1e-9)

    # Fixed-point optimal_command inverts landing_mm tightly even with nonlinearity + backlash.
    target = (245.0, -35.0)
    prev = (195.0, 40.0)
    opt = bench.optimal_command(target, prev)
    assert bench.landing_mm(opt, prev) == pytest.approx(target, abs=1e-4)

    steps = bench.rollout(n_steps=60, target_seed=9)
    assert len(steps) == 60
    assert sum(s.bumped for s in steps) == 1
    assert steps[25].bumped is True
    assert any(s.is_outlier for s in steps)
    for s in steps:
        vals = (
            *s.target,
            *s.command,
            *s.touch,
            *s.true_landing,
            *s.stylus_touch,
            *s.optimal_command,
            s.error_mm,
            s.raw_error_mm,
        )
        assert all(math.isfinite(v) for v in vals)
        if s.is_outlier:
            assert distance(s.touch, s.stylus_touch) >= 35.0 - 1e-6


def test_randomized_bench_matches_sim_tablet_when_backlash_zero():
    tablet = SimTablet(
        seed=5,
        offset_mm=(3.0, -2.0),
        rotation_deg=1.5,
        scale=1.01,
        nonlinearity_mm=0.8,
        noise_mm=0.0,
    )
    cfg = EpisodeConfig(
        offset_mm=(3.0, -2.0),
        rotation_deg=1.5,
        scale=1.01,
        nonlinearity_mm=0.8,
        phases=(tablet.phases[0], tablet.phases[1], tablet.phases[2]),
        backlash_mm=0.0,
        noise_mm=(0.0, 0.0),
    )
    bench = RandomizedBench(cfg, seed=5)
    for cmd in ((180.0, -50.0), (220.0, 0.0), (265.0, 70.0)):
        assert bench.landing_mm(cmd, prev_command=(200.0, 10.0)) == pytest.approx(
            tablet.landing_mm(cmd), abs=1e-9
        )


def test_randomized_bench_from_csv_empirical_augmentation(tmp_path):
    csv_path = tmp_path / "trials.csv"
    tablet = SimTablet(
        seed=3,
        offset_mm=(4.0, -3.0),
        rotation_deg=1.2,
        scale=1.01,
        nonlinearity_mm=0.0,
        noise_mm=0.25,
    )
    frame = nominal_frame()
    w, h = frame.size_px
    rng = random.Random(11)
    with TrialLog(csv_path) as log:
        for idx in range(30):
            target = frame.to_mm((rng.uniform(120, w - 120), rng.uniform(120, h - 120)))
            touch = frame.to_mm(tablet.tap(target))
            log.write(idx, target, target, touch, at=1000.0 + idx)

    bench = RandomizedBench.from_csv(csv_path, seed=17, n_steps=40, empirical_mix=1.0)
    steps = bench.rollout(n_steps=40, target_seed=19)
    assert len(steps) == 40
    assert -10.0 <= bench.config.offset_mm[0] <= 10.0
    assert 0.1 <= bench.config.noise_mm[0] <= 0.7


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), float("inf")])
def test_neural_corrector_rejects_invalid_guard_limits(bad):
    def zero_pred(_h, _q):
        return (0.0, 0.0), 0.0

    with pytest.raises(ValueError, match="max_correction_mm"):
        NeuralCorrector(zero_pred, max_correction_mm=bad)
    with pytest.raises(ValueError, match="max_outlier_mm"):
        NeuralCorrector(zero_pred, max_outlier_mm=bad)


def test_neural_corrector_protocol_guards_and_outlier_skip_pure_python():
    # Predictor returning huge correction (30, 40) mm -> norm 50 mm, must clamp to 15 mm.
    def huge_pred(_h, _q):
        return (30.0, 40.0), 1.5

    corrector = NeuralCorrector(huge_pred, max_correction_mm=15.0, max_outlier_mm=25.0)
    target = (220.0, 10.0)
    cmd = corrector.command(target)
    assert distance(cmd, target) == pytest.approx(15.0)
    assert cmd == pytest.approx((229.0, 22.0))
    assert 0.5 < corrector.last_bump_prob < 1.0

    # Stray outlier touch (> 25 mm) and NaN touch must be skipped without entering history.
    corrector.update((220.0, 0.0), (260.0, 0.0))
    corrector.update((220.0, 0.0), (float("nan"), 0.0))
    assert corrector.skipped_outliers == 2
    assert corrector.history_len == 0

    # Valid tap enters history and works cleanly with bench.run_trial.
    bench = RandomizedBench(EpisodeConfig(offset_mm=(2.0, -1.0), noise_mm=(0.0, 0.0)), seed=0)
    err = run_trial(0, (220.0, 0.0), corrector, lambda c: bench.tap_mm(c)[0])
    assert math.isfinite(err)
    assert corrector.history_len == 1

    # Non-finite predictor output falls back cleanly to target.
    nan_corrector = NeuralCorrector(lambda _h, _q: ((float("nan"), 0.0), 0.0))
    assert nan_corrector.command(target) == target


def test_history_and_query_token_formatting():
    rows = build_history_rows(
        [((230.0, 10.0), (235.0, 8.0), (20.0, -10.0))],
        centre=(220.0, 0.0),
        context_len=4,
    )
    assert len(rows) == 4
    assert rows[0] == [0.0] * 7
    assert rows[2] == [0.0] * 7
    assert rows[3] == pytest.approx([0.1, 0.1, 0.5, -0.2, 0.2, -0.1, 1.0])
    assert build_query_row((270.0, -50.0), centre=(220.0, 0.0)) == pytest.approx([0.5, -0.5])


# -- Pure-NumPy tests (no PyTorch required) ---------------------------------------------------


def test_neural_corrector_numpy_weights_protocol_and_guards(tmp_path):
    pytest.importorskip("numpy")
    weights = NumpyTransformerWeights.random_init(
        d_model=DEFAULT_D_MODEL,
        nhead=DEFAULT_NHEAD,
        num_layers=DEFAULT_NUM_LAYERS,
        d_ff=DEFAULT_D_FF,
        context_len=DEFAULT_CONTEXT_LEN,
        seed=123,
    )
    npz_path = tmp_path / "synthetic.npz"
    weights.save_npz(npz_path)

    corrector = NeuralCorrector.from_npz(npz_path, max_correction_mm=15.0, max_outlier_mm=25.0)
    bench = RandomizedBench(
        EpisodeConfig(offset_mm=(3.0, -2.0), backlash_mm=0.4, noise_mm=(0.2, 0.2)), seed=4
    )

    # Warm up and verify full closed-loop run + outlier rejection + max_correction clamp.
    for _ in range(20):
        target = bench.sample_target()
        cmd = corrector.command(target)
        assert distance(cmd, target) <= 15.0 + 1e-6
        touch, _, _, _, _ = bench.tap_mm(cmd)
        corrector.update(cmd, touch)
    assert corrector.history_len == DEFAULT_CONTEXT_LEN

    before_len = corrector.history_len
    corrector.update((220.0, 0.0), (275.0, 0.0))
    assert corrector.skipped_outliers == 1
    assert corrector.history_len == before_len

    # Smoke-check the standalone benchmark helper returns finite stats (no wall-clock limit here).
    stats = benchmark_numpy_latency(runs=3, warmup=1, npz_path=npz_path)
    assert stats["runs"] == 3
    assert math.isfinite(stats["median_ms"]) and stats["median_ms"] >= 0.0
    assert math.isfinite(stats["p95_ms"]) and stats["p95_ms"] >= stats["median_ms"]


def test_npz_loader_rejects_corrupted_weights(tmp_path):
    np = pytest.importorskip("numpy")
    bad_path = tmp_path / "bad.npz"
    np.savez(bad_path, meta_format_version=np.array(999, dtype=np.int32))
    with pytest.raises(ValueError, match="unsupported npz format version"):
        load_weights_npz(bad_path)

    weights = NumpyTransformerWeights.random_init(
        d_model=16, nhead=2, num_layers=1, d_ff=32, context_len=4, seed=0
    )
    weights.params["pos_emb"][0, 0] = float("nan")
    weights.save_npz(tmp_path / "nan.npz")
    with pytest.raises(ValueError, match="non-finite"):
        load_weights_npz(tmp_path / "nan.npz")


# -- PyTorch equivalence and smoke training tests ---------------------------------------------


def test_pytorch_and_numpy_forward_equivalence(tmp_path):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from benelux_hack.neural_corrector import InContextCorrectorNet

    torch.manual_seed(7)
    model = InContextCorrectorNet(
        d_model=64, nhead=4, num_layers=3, d_ff=128, context_len=DEFAULT_CONTEXT_LEN
    )
    model.eval()
    npz_path = tmp_path / "exported.npz"
    export_weights_npz(model, npz_path, centre_mm=CENTRE_MM)
    np_weights = load_weights_npz(npz_path)

    rng = np.random.default_rng(99)
    # Test batch mixing empty history (0 valid), partial history (5 valid), and full history (16).
    batch_size = 6
    history_np = np.zeros((batch_size, DEFAULT_CONTEXT_LEN, 7), dtype=np.float32)
    valid_counts = (0, 1, 5, 10, 15, DEFAULT_CONTEXT_LEN)
    for b_idx, count in enumerate(valid_counts):
        if count > 0:
            history_np[b_idx, -count:, :6] = rng.normal(0.0, 0.5, size=(count, 6)).astype(
                np.float32
            )
            history_np[b_idx, -count:, 6] = 1.0
    query_np = rng.normal(0.0, 0.6, size=(batch_size, 2)).astype(np.float32)

    with torch.inference_mode():
        corr_pt, bump_pt = model(torch.from_numpy(history_np), torch.from_numpy(query_np))
    corr_np, bump_np = np_weights.forward(history_np, query_np)

    assert np.allclose(corr_pt.numpy(), corr_np, atol=1e-4)
    assert np.allclose(bump_pt.numpy(), bump_np, atol=1e-4)

    # Also verify closed-loop wrapper equivalence between from_torch_model and from_npz.
    pt_corr = NeuralCorrector.from_torch_model(model, centre=CENTRE_MM)
    np_corr = NeuralCorrector.from_npz(npz_path, centre=CENTRE_MM)
    for step in range(8):
        target = (200.0 + step * 5.0, -40.0 + step * 10.0)
        c_pt = pt_corr.command(target)
        c_np = np_corr.command(target)
        assert c_pt == pytest.approx(c_np, abs=1e-4)
        touch = (c_pt[0] + 2.5, c_pt[1] - 1.5)
        pt_corr.update(c_pt, touch)
        np_corr.update(c_np, touch)


def test_vectorized_landing_matches_randomized_bench():
    pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    train_mod = _load_train_module()

    cfg = EpisodeConfig(
        offset_mm=(4.2, -3.1),
        rotation_deg=-2.7,
        scale=1.025,
        nonlinearity_mm=1.35,
        phases=(0.7, 2.2, 4.9),
        radial_period_mm=132.0,
        base_harmonic=5.5,
        backlash_mm=0.65,
        noise_mm=(0.0, 0.0),
    )
    bench = RandomizedBench(cfg, seed=0)
    cmds = [(195.0, -40.0), (240.0, 35.0), (210.0, 70.0), (255.0, -60.0)]
    prevs = [(0.0, 0.0), cmds[0], cmds[1], cmds[2]]
    has_prev = [0.0, 1.0, 1.0, 1.0]

    vec = train_mod._vectorized_landing(
        cmd=torch.tensor([cmds], dtype=torch.float32),
        prev_cmd=torch.tensor([prevs], dtype=torch.float32),
        has_prev=torch.tensor([has_prev], dtype=torch.float32),
        offset=torch.tensor([[cfg.offset_mm] * 4], dtype=torch.float32),
        rotation=torch.full((1, 4), math.radians(cfg.rotation_deg), dtype=torch.float32),
        scale=torch.tensor([[cfg.scale]], dtype=torch.float32),
        nonlinearity_mm=torch.tensor([[cfg.nonlinearity_mm]], dtype=torch.float32),
        phases=torch.tensor([[cfg.phases]], dtype=torch.float32),
        radial_period_mm=torch.tensor([[cfg.radial_period_mm]], dtype=torch.float32),
        base_harmonic=torch.tensor([[cfg.base_harmonic]], dtype=torch.float32),
        backlash_mm=torch.tensor([[cfg.backlash_mm]], dtype=torch.float32),
        centre=torch.tensor(cfg.centre_mm, dtype=torch.float32),
    )
    for idx, cmd in enumerate(cmds):
        expected = bench.landing_mm(cmd, prev_command=None if idx == 0 else cmds[idx - 1])
        actual = (float(vec[0, idx, 0].item()), float(vec[0, idx, 1].item()))
        assert actual == pytest.approx(expected, abs=1e-4)


def test_batched_neural_eval_matches_serial_numpy_eval():
    pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from benelux_hack.neural_corrector import InContextCorrectorNet, to_numpy_weights

    train_mod = _load_train_module()
    torch.manual_seed(11)
    model = InContextCorrectorNet(d_model=32, nhead=4, num_layers=2, d_ff=64, context_len=8)
    np_weights = to_numpy_weights(model, centre_mm=CENTRE_MM)
    seeds = (10_000, 10_001)

    batched = train_mod.evaluate_neural_batched(model, seeds, torch.device("cpu"))
    serial = train_mod.evaluate_corrector_factory(
        lambda: NeuralCorrector.from_numpy_weights(np_weights), seeds
    )
    for suite in train_mod.SUITES:
        assert batched[suite].mean_mm == pytest.approx(serial[suite].mean_mm, abs=1e-3)
        assert batched[suite].final == pytest.approx(serial[suite].final, abs=1e-3)


def test_smoke_training_decreases_loss_and_writes_artifacts(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    train_mod = _load_train_module()

    out_dir = tmp_path / "neural_run"
    args = train_mod.build_parser().parse_args(
        [
            "--max-steps",
            "12",
            "--batch-size",
            "16",
            "--episode-steps",
            "24",
            "--d-model",
            "32",
            "--layers",
            "2",
            "--heads",
            "4",
            "--context-len",
            "8",
            "--lr",
            "3e-3",
            "--eval-every",
            "12",
            "--eval-episodes",
            "2",
            "--threads",
            "2",
            "--device",
            "cpu",
            "--seed",
            "0",
            "--out",
            str(out_dir),
        ]
    )
    result = train_mod.train(args)
    losses = result["loss_history"]
    assert len(losses) == 12
    assert statistics.fmean(losses[-3:]) < statistics.fmean(losses[:3])

    best_pt = out_dir / "best.pt"
    best_npz = out_dir / "best.npz"
    latest_pt = out_dir / "latest.pt"
    eval_csv = out_dir / "eval_log.csv"
    summary_json = out_dir / "best_summary.json"
    for path in (best_pt, best_npz, latest_pt, eval_csv, summary_json):
        assert path.exists() and path.stat().st_size > 0

    # Check eval_log.csv columns & row.
    with eval_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert tuple(rows[0].keys()) == train_mod.EVAL_LOG_COLUMNS
    assert int(rows[0]["step"]) == 12

    # Check best_summary.json contains all 3 suites and all 5 correctors.
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert set(summary["suites"].keys()) == set(train_mod.SUITES)
    for suite in train_mod.SUITES:
        assert set(summary["suites"][suite].keys()) == {"none", "offset", "affine", "map", "neural"}

    # Both .pt and .npz checkpoints load and agree tightly.
    c_pt = NeuralCorrector.from_pt(best_pt, device="cpu")
    c_npz = NeuralCorrector.from_npz(best_npz)
    c_pt.update((220.0, 0.0), (223.0, -2.0))
    c_npz.update((220.0, 0.0), (223.0, -2.0))
    assert c_pt.command((235.0, 15.0)) == pytest.approx(c_npz.command((235.0, 15.0)), abs=1e-4)

    # Verify --resume continues cleanly from latest.pt.
    resume_args = train_mod.build_parser().parse_args(
        [
            "--max-steps",
            "14",
            "--batch-size",
            "16",
            "--episode-steps",
            "24",
            "--d-model",
            "32",
            "--layers",
            "2",
            "--heads",
            "4",
            "--context-len",
            "8",
            "--eval-every",
            "2",
            "--eval-episodes",
            "2",
            "--threads",
            "2",
            "--device",
            "cpu",
            "--resume",
            "--out",
            str(out_dir),
        ]
    )
    resumed = train_mod.train(resume_args)
    assert resumed["steps"] == 14
    with eval_csv.open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 2


# -- Regression tests (pure Python, NumPy, and PyTorch trainer safety/resume) -----------------


def test_optimal_command_raises_when_fixed_point_does_not_converge():
    # scale=2.0 makes cmd_{k+1} alternate between target and centre without converging.
    bench = RandomizedBench(
        EpisodeConfig(scale=2.0, nonlinearity_mm=0.0, noise_mm=(0.0, 0.0)), seed=0
    )
    with pytest.raises(ValueError, match="converge"):
        bench.optimal_command((230.0, 0.0), None)

    ok_bench = RandomizedBench(EpisodeConfig(nonlinearity_mm=0.0, noise_mm=(0.0, 0.0)), seed=0)
    with pytest.raises(ValueError, match="iterations"):
        ok_bench.optimal_command((220.0, 0.0), None, iterations=0)


def test_build_history_rows_rejects_non_positive_context_len():
    with pytest.raises(ValueError, match="context_len"):
        build_history_rows([((220.0, 0.0), (221.0, 0.0), (0.0, 0.0))], context_len=0)


def test_to_numpy_weights_snapshot_is_independent_of_pytorch_model():
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from benelux_hack.neural_corrector import InContextCorrectorNet, to_numpy_weights

    torch.manual_seed(3)
    model = InContextCorrectorNet(d_model=16, nhead=2, num_layers=1, d_ff=32, context_len=4)
    snap = to_numpy_weights(model, centre_mm=CENTRE_MM)
    pos_before = snap.params["pos_emb"].copy()
    history = np.zeros((4, 7), dtype=np.float32)
    history[-1] = [0.1, -0.1, 0.2, -0.2, 0.0, 0.0, 1.0]
    query = np.array([0.2, 0.1], dtype=np.float32)
    corr_before, bump_before = snap.forward(history, query)

    # Simulate an in-place CPU optimizer update on the PyTorch model.
    with torch.no_grad():
        for param in model.parameters():
            param.add_(1.0)

    corr_after, bump_after = snap.forward(history, query)
    assert np.array_equal(snap.params["pos_emb"], pos_before)
    assert np.allclose(corr_after, corr_before, atol=0.0)
    assert np.allclose(bump_after, bump_before, atol=0.0)


def test_from_pt_rejects_non_finite_weights(tmp_path):
    torch = pytest.importorskip("torch")
    from benelux_hack.neural_corrector import InContextCorrectorNet

    model = InContextCorrectorNet(d_model=16, nhead=2, num_layers=1, d_ff=32, context_len=4)
    with torch.no_grad():
        model.pos_emb[0, 0] = float("nan")
    bad_pt = tmp_path / "nan.pt"
    torch.save(
        {
            "model_config": model.model_config(),
            "model_state_dict": model.state_dict(),
            "centre_mm": list(CENTRE_MM),
        },
        bad_pt,
    )
    with pytest.raises(ValueError, match="non-finite"):
        NeuralCorrector.from_pt(bad_pt, device="cpu")


@pytest.mark.parametrize(
    ("bad_argv", "match"),
    [
        (["--max-steps", "2", "--eval-every", "0"], "--eval-every"),
        (["--max-steps", "2", "--eval-episodes", "0"], "--eval-episodes"),
        (["--max-steps", "2", "--batch-size", "0"], "--batch-size"),
        (["--max-steps", "2", "--episode-steps", "0"], "--episode-steps"),
        (["--max-steps", "0"], "--max-steps"),
        (["--max-steps", "2", "--lr", "0"], "--lr"),
        (["--max-steps", "2", "--empirical-mix", "1.5"], "--empirical-mix"),
        (["--max-steps", "2", "--push-hf"], "--push-hf"),
        (["--hours", "nan", "--max-steps", "2"], "--hours"),
    ],
)
def test_train_rejects_invalid_cli_args(tmp_path, bad_argv, match):
    pytest.importorskip("torch")
    train_mod = _load_train_module()
    args = train_mod.build_parser().parse_args(
        [*bad_argv, "--device", "cpu", "--out", str(tmp_path)]
    )
    with pytest.raises(ValueError, match=match):
        train_mod.train(args)


def test_train_raises_on_non_finite_loss(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    train_mod = _load_train_module()

    def nan_loss(model, batch, pos_weight):
        dummy = next(model.parameters()).sum() * float("nan")
        return dummy, float("nan"), 0.0

    monkeypatch.setattr(train_mod, "_compute_loss", nan_loss)
    args = train_mod.build_parser().parse_args(
        [
            "--max-steps",
            "2",
            "--batch-size",
            "4",
            "--episode-steps",
            "8",
            "--d-model",
            "16",
            "--layers",
            "1",
            "--heads",
            "2",
            "--context-len",
            "4",
            "--eval-every",
            "2",
            "--eval-episodes",
            "1",
            "--device",
            "cpu",
            "--out",
            str(tmp_path / "nan_loss"),
        ]
    )
    with pytest.raises(FloatingPointError, match="non-finite"):
        train_mod.train(args)


def _tiny_train_argv(out_dir: Path, *extra: str) -> list[str]:
    return [
        "--batch-size",
        "4",
        "--episode-steps",
        "8",
        "--d-model",
        "32",
        "--layers",
        "1",
        "--heads",
        "4",
        "--context-len",
        "4",
        "--eval-episodes",
        "1",
        "--threads",
        "1",
        "--device",
        "cpu",
        "--seed",
        "0",
        "--out",
        str(out_dir),
        *extra,
    ]


def test_resume_validates_saved_model_config(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    train_mod = _load_train_module()

    out_dir = tmp_path / "arch_mismatch"
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--max-steps", "2", "--eval-every", "2")
        )
    )
    # Same d_model=32, different heads=8: tensor shapes match, but attention layout differs!
    bad_resume = train_mod.build_parser().parse_args(
        [
            "--batch-size",
            "4",
            "--episode-steps",
            "8",
            "--d-model",
            "32",
            "--layers",
            "1",
            "--heads",
            "8",
            "--context-len",
            "4",
            "--eval-episodes",
            "1",
            "--threads",
            "1",
            "--device",
            "cpu",
            "--max-steps",
            "4",
            "--eval-every",
            "2",
            "--resume",
            "--out",
            str(out_dir),
        ]
    )
    with pytest.raises(ValueError, match="model_config"):
        train_mod.train(bad_resume)


def test_resume_without_checkpoint_starts_fresh_eval_log(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    train_mod = _load_train_module()

    out_dir = tmp_path / "resume_no_ckpt"
    out_dir.mkdir(parents=True)
    eval_csv = out_dir / "eval_log.csv"
    with eval_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(train_mod.EVAL_LOG_COLUMNS)
        writer.writerow(
            [500, "99.0", "1.0", "3e-4", "2.0", "2", "2", "", "2", "2", "", "2", "2", "", 1]
        )

    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "2", "--eval-every", "2")
        )
    )
    with eval_csv.open(newline="", encoding="utf-8") as handle:
        steps = [int(row["step"]) for row in csv.DictReader(handle)]
    assert steps == [2]


def test_resume_with_no_new_steps_skips_final_eval(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    train_mod = _load_train_module()

    out_dir = tmp_path / "resume_noop"
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--max-steps", "3", "--eval-every", "10")
        )
    )
    resumed = train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "3", "--eval-every", "10")
        )
    )
    assert resumed["steps"] == 3
    assert resumed["loss_history"] == []
    with (out_dir / "eval_log.csv").open(newline="", encoding="utf-8") as handle:
        steps = [int(row["step"]) for row in csv.DictReader(handle)]
    assert steps == [3]


def test_resume_prunes_eval_log_rows_ahead_of_checkpoint(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    train_mod = _load_train_module()

    out_dir = tmp_path / "resume_prune"
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--max-steps", "2", "--eval-every", "2")
        )
    )
    eval_csv = out_dir / "eval_log.csv"
    with eval_csv.open("a", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(
            [4, "5.0", "1.0", "3e-4", "9.9", "9", "9", "", "9", "9", "", "9", "9", "", 0]
        )

    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "4", "--eval-every", "2")
        )
    )
    with eval_csv.open(newline="", encoding="utf-8") as handle:
        steps = [int(row["step"]) for row in csv.DictReader(handle)]
    assert steps == [2, 4]


def test_interrupt_checkpoints_only_completed_steps_and_cancels_hf_push(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    train_mod = _load_train_module()

    # Case A: KeyboardInterrupt during batch sampling for step 3 -> must save step 2 & skip HF push.
    out_a = tmp_path / "interrupt_batch"
    real_sample = train_mod.sample_training_batch
    calls = {"n": 0}

    def sample_then_interrupt(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return real_sample(*args, **kwargs)

    push_calls: list[tuple[Path, str]] = []
    monkeypatch.setattr(train_mod, "sample_training_batch", sample_then_interrupt)
    monkeypatch.setattr(train_mod, "push_artifacts_to_hf", lambda d, r: push_calls.append((d, r)))
    rc = train_mod.main(
        _tiny_train_argv(
            out_a,
            "--max-steps",
            "5",
            "--eval-every",
            "2",
            "--hf-repo",
            "your-org/your-model",
            "--push-hf",
        )
    )
    assert rc == 130
    assert push_calls == []
    ckpt_a = torch.load(out_a / "latest.pt", map_location="cpu", weights_only=True)
    assert ckpt_a["step"] == 2

    # Case B: KeyboardInterrupt inside optimizer.step() on step 3 -> retain step-2 checkpoint!
    monkeypatch.setattr(train_mod, "sample_training_batch", real_sample)
    out_b = tmp_path / "interrupt_opt"
    real_opt_step = torch.optim.AdamW.step
    opt_calls = {"n": 0}

    def opt_step_then_interrupt(self, *args, **kwargs):
        opt_calls["n"] += 1
        if opt_calls["n"] == 3:
            raise KeyboardInterrupt
        return real_opt_step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", opt_step_then_interrupt)
    res_b = train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_b, "--max-steps", "5", "--eval-every", "2")
        )
    )
    assert res_b["interrupted"] is True
    ckpt_b = torch.load(out_b / "latest.pt", map_location="cpu", weights_only=True)
    assert ckpt_b["step"] == 2


def test_failed_best_export_preserves_previous_generation_and_resume_repairs(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    train_mod = _load_train_module()

    out_dir = tmp_path / "atomic_best"
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--max-steps", "2", "--eval-every", "2")
        )
    )
    gen1_summary = json.loads((out_dir / "best_summary.json").read_text(encoding="utf-8"))
    gen1_pt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True)
    gen1_score = gen1_pt["best_score"]
    assert gen1_summary["step"] == 2
    assert gen1_pt["step"] == 2

    # Force a better score on step 4, but interrupt during NumPy export.
    perfect = {
        suite: train_mod.SuiteSummary(0.01, 0.01, 0.01, 0.01, 1.0, 1.0, 0.01)
        for suite in train_mod.SUITES
    }
    monkeypatch.setattr(train_mod, "evaluate_neural_batched", lambda *a, **kw: perfect)

    def fail_save_npz(self, path):
        raise KeyboardInterrupt

    monkeypatch.setattr(NumpyTransformerWeights, "save_npz", fail_save_npz)
    res_fail = train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "4", "--eval-every", "2")
        )
    )
    assert res_fail["interrupted"] is True
    # Previous generation and persisted best_score must remain completely intact at step 2!
    assert torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True)["step"] == 2
    assert json.loads((out_dir / "best_summary.json").read_text(encoding="utf-8"))["step"] == 2
    latest = torch.load(out_dir / "latest.pt", map_location="cpu", weights_only=True)
    assert latest["step"] == 2
    assert latest["best_score"] == pytest.approx(gen1_score)

    # Now delete the committed generation's best.npz and verify resume detects and repairs it.
    monkeypatch.undo()
    ptr = json.loads((out_dir / "best_pointer.json").read_text(encoding="utf-8"))
    (out_dir / ptr["generation_dir"] / "best.npz").unlink()
    (out_dir / "best.npz").unlink()
    worse = {
        suite: train_mod.SuiteSummary(99.0, 99.0, 99.0, 99.0, None, 0.0, 99.0)
        for suite in train_mod.SUITES
    }
    monkeypatch.setattr(train_mod, "evaluate_neural_batched", lambda *a, **kw: worse)
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "4", "--eval-every", "2")
        )
    )
    assert (out_dir / "best.npz").exists()
    assert train_mod.resolve_best_generation(out_dir, expected_step=4).step == 4
    assert torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True)["step"] == 4
    assert json.loads((out_dir / "best_summary.json").read_text(encoding="utf-8"))["step"] == 4


def test_push_artifacts_to_hf_validates_generation_and_commits_atomically(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    import types

    train_mod = _load_train_module()

    commits: list[dict[str, object]] = []
    upload_file_calls: list[object] = []

    class FakeCommitOpAdd:
        def __init__(self, path_in_repo: str, path_or_fileobj: str) -> None:
            self.path_in_repo = path_in_repo
            self.path_or_fileobj = path_or_fileobj

    class FakeHfApi:
        def create_repo(self, **kwargs):
            return None

        def upload_file(self, **kwargs):
            upload_file_calls.append(kwargs)

        def create_commit(self, **kwargs):
            commits.append(kwargs)

    fake_mod = types.ModuleType("huggingface_hub")
    fake_mod.HfApi = FakeHfApi  # type: ignore[attr-defined]
    fake_mod.CommitOperationAdd = FakeCommitOpAdd  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        train_mod.push_artifacts_to_hf(empty_dir, "your-org/your-model")

    out_dir = tmp_path / "ready"
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--max-steps", "2", "--eval-every", "2")
        )
    )

    train_mod.push_artifacts_to_hf(out_dir, "your-org/your-model")
    assert upload_file_calls == []
    assert len(commits) == 1
    paths_in_repo = {op.path_in_repo for op in commits[0]["operations"]}  # type: ignore[attr-defined]
    assert paths_in_repo == {"best.npz", "best.pt", "best_summary.json", "eval_log.csv"}


# -- scripts/run_tap_bench.py --corrector neural --weights integration -----------------------


def _load_run_tap_bench_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_tap_bench.py"
    spec = importlib.util.spec_from_file_location("run_tap_bench_neural_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_tap_bench_make_corrector_neural_enforces_safety_guards(tmp_path):
    np = pytest.importorskip("numpy")
    from benelux_hack.bench import DEFAULT_MAX_CORRECTION_MM, DEFAULT_MAX_OUTLIER_MM, distance
    from benelux_hack.bench_sim import nominal_frame

    script = _load_run_tap_bench_module()
    frame = nominal_frame()

    # Build a valid .npz whose final layer outputs a huge delta (> 50 mm) to verify clamping.
    weights = NumpyTransformerWeights.random_init(
        d_model=16, nhead=2, num_layers=1, d_ff=32, context_len=4, seed=7
    )
    weights.params["correction_head.2.bias"] = np.array([10.0, -10.0], dtype=np.float32)
    npz_path = tmp_path / "huge.npz"
    weights.save_npz(npz_path)

    default_corr = script.make_corrector("neural", frame, weights=npz_path)
    assert isinstance(default_corr, NeuralCorrector)
    assert default_corr.max_correction_mm == DEFAULT_MAX_CORRECTION_MM
    assert default_corr.max_outlier_mm == DEFAULT_MAX_OUTLIER_MM

    target = (220.0, 0.0)
    cmd = default_corr.command(target)
    assert all(math.isfinite(v) for v in cmd)
    assert distance(target, cmd) == pytest.approx(DEFAULT_MAX_CORRECTION_MM, rel=1e-4)

    # Custom tighter bounds and isfinite() guards on out-of-distribution inputs/touches.
    tight = script.make_corrector(
        "neural", frame, max_correction_mm=3.5, max_outlier_mm=10.0, weights=npz_path
    )
    assert distance(target, tight.command(target)) == pytest.approx(3.5, rel=1e-4)
    tight.update(target, (target[0] + 15.0, target[1]))  # > 10 mm outlier
    tight.update(target, (float("nan"), 0.0))  # non-finite touch
    tight.update((float("inf"), 0.0), target)  # non-finite command
    assert tight.skipped_outliers == 3
    assert tight.history_len == 0
    nan_target = (float("nan"), 0.0)
    assert math.isnan(tight.command(nan_target)[0])


def test_run_tap_bench_make_corrector_neural_validation_and_pt(tmp_path):
    from benelux_hack.bench_sim import nominal_frame

    script = _load_run_tap_bench_module()
    frame = nominal_frame()

    with pytest.raises(ValueError, match="--weights is required"):
        script.make_corrector("neural", frame)
    with pytest.raises(FileNotFoundError, match="not found"):
        script.make_corrector("neural", frame, weights=tmp_path / "missing.npz")
    bad_ext = tmp_path / "model.txt"
    bad_ext.write_text("not weights", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported neural weights format"):
        script.make_corrector("neural", frame, weights=bad_ext)

    pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from benelux_hack.neural_corrector import InContextCorrectorNet

    model = InContextCorrectorNet(d_model=16, nhead=2, num_layers=1, d_ff=32, context_len=4)
    pt_path = tmp_path / "tiny.pt"
    torch.save(
        {
            "model_config": model.model_config(),
            "model_state_dict": model.state_dict(),
            "centre_mm": [220.0, 0.0],
        },
        pt_path,
    )
    corr = script.make_corrector(
        "neural", frame, max_correction_mm=5.0, max_outlier_mm=12.0, weights=pt_path
    )
    assert isinstance(corr, NeuralCorrector)
    assert corr.max_correction_mm == 5.0
    assert corr.max_outlier_mm == 12.0
    cmd = corr.command((220.0, 0.0))
    assert all(math.isfinite(v) for v in cmd)


def test_run_tap_bench_cli_neural_validation_and_dobot_preflight(tmp_path, monkeypatch, capsys):
    script = _load_run_tap_bench_module()

    with pytest.raises(SystemExit) as missing_w:
        script.main(["--tapper", "sim", "--corrector", "neural"])
    assert missing_w.value.code == 2

    with pytest.raises(SystemExit) as wrong_c:
        script.main(["--tapper", "sim", "--corrector", "map", "--weights", str(tmp_path / "a.npz")])
    assert wrong_c.value.code == 2

    def fail_open():
        raise AssertionError("open_dobot() must not run when neural weights fail preflight")

    monkeypatch.setattr(script, "open_dobot", fail_open)
    rc = script.main(
        [
            "--tapper",
            "dobot",
            "--yes",
            "--corrector",
            "neural",
            "--weights",
            str(tmp_path / "missing.npz"),
            "--server",
            "http://unused",
        ]
    )
    assert rc == 1
    assert "Bad neural weights" in capsys.readouterr().out


def test_run_tap_bench_cli_sim_with_neural_npz(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    from urllib.parse import parse_qs, urlparse

    from benelux_hack.bench_app import AppClient

    script = _load_run_tap_bench_module()
    weights = NumpyTransformerWeights.random_init(
        d_model=16, nhead=2, num_layers=1, d_ff=32, context_len=4, seed=11
    )
    npz_path = tmp_path / "best.npz"
    weights.save_npz(npz_path)

    grabs = [(0.30, 0.45), (0.65, 0.35), (0.50, 0.70)]
    state: dict[str, object] = {"trial_id": 0, "target": None, "rows": []}

    def handle(method: str, path: str, body: dict | None = None):
        url = urlparse(path)
        if (method, url.path) == ("POST", "/api/next"):
            tid = int(state["trial_id"]) + 1  # type: ignore[arg-type]
            state["trial_id"] = tid
            target = dict(zip("xy", grabs[tid % len(grabs)], strict=True))
            state["target"] = target
            return {"trial_id": tid, "object": "mug", "target": target}
        if (method, url.path) == ("GET", "/api/current"):
            return {"trial_id": state["trial_id"], "target": state["target"]}
        if (method, url.path) == ("POST", "/api/tap"):
            assert body is not None
            touch = body["touch"]
            rows: list[dict[str, str]] = state["rows"]  # type: ignore[assignment]
            rows.append(
                {
                    "trial_id": str(body["trial_id"]),
                    "touch_x": str(touch["x"]),
                    "touch_y": str(touch["y"]),
                }
            )
            return {"ok": True}
        if (method, url.path) == ("GET", "/api/taps"):
            since = int(parse_qs(url.query).get("since", ["0"])[0])
            rows = state["rows"]  # type: ignore[assignment]
            return [r for r in rows if int(r["trial_id"]) > since]
        raise AssertionError(f"unexpected {method} {path}")

    fake_client = AppClient("http://fake", sleep=lambda _s: None)
    fake_client._call = handle
    monkeypatch.setattr(script, "AppClient", lambda _url: fake_client)

    out_csv = tmp_path / "trials.csv"
    rc = script.main(
        [
            "--tapper",
            "sim",
            "--corrector",
            "neural",
            "--weights",
            str(npz_path),
            "--max-correction-mm",
            "15.0",
            "--max-outlier-mm",
            "25.0",
            "--trials",
            "10",
            "--bump-at",
            "5",
            "--out",
            str(out_csv),
        ]
    )
    assert rc == 0
    lines = out_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 11  # header + 10 trials


@pytest.mark.parametrize("bad_budget", ["nan", "inf", "-1.0", "0.0"])
def test_benchmark_cli_rejects_invalid_max_median_ms(monkeypatch, bad_budget):
    from benelux_hack import neural_corrector

    def should_not_run(**_kwargs):
        raise AssertionError("benchmark should not run when --max-median-ms is invalid")

    monkeypatch.setattr(neural_corrector, "benchmark_numpy_latency", should_not_run)
    with pytest.raises(SystemExit) as exc_info:
        neural_corrector._benchmark_main(["--max-median-ms", bad_budget])
    assert exc_info.value.code != 0


def test_save_npz_uses_unique_temp_file_and_cleans_only_its_own(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    import os

    weights = NumpyTransformerWeights.random_init(
        d_model=16, nhead=2, num_layers=1, d_ff=32, context_len=4, seed=0
    )
    target = tmp_path / "weights.npz"
    sentinel = tmp_path / "weights.npz.tmp"
    sentinel.write_bytes(b"other-writer-staging")

    weights.save_npz(target)
    assert target.is_file()
    assert sentinel.read_bytes() == b"other-writer-staging"

    # Also verify a failed replace removes only its own temp file, leaving the sentinel intact.
    def fail_replace(_src, _dst):
        raise RuntimeError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(RuntimeError, match="simulated replace failure"):
        weights.save_npz(target)
    assert sentinel.read_bytes() == b"other-writer-staging"
    leftover_tmps = [p.name for p in tmp_path.glob("*.tmp")]
    assert leftover_tmps == ["weights.npz.tmp"]


def test_commit_boundary_interrupt_preserves_previous_generation_pointer(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    import os

    train_mod = _load_train_module()
    out_dir = tmp_path / "ptr_atomic"
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--max-steps", "2", "--eval-every", "2")
        )
    )
    pointer_path = out_dir / "best_pointer.json"
    assert pointer_path.is_file()
    gen1_pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    assert gen1_pointer["step"] == 2
    gen1_dir = out_dir / gen1_pointer["generation_dir"]
    assert gen1_dir.is_dir()

    # Force a better score at step 4, then interrupt right at the atomic pointer swap.
    perfect = {
        suite: train_mod.SuiteSummary(0.01, 0.01, 0.01, 0.01, 1.0, 1.0, 0.01)
        for suite in train_mod.SUITES
    }
    monkeypatch.setattr(train_mod, "evaluate_neural_batched", lambda *a, **kw: perfect)
    real_replace = os.replace

    def interrupt_pointer_swap(src, dst):
        if Path(dst) == pointer_path:
            raise KeyboardInterrupt
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", interrupt_pointer_swap)
    res = train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "4", "--eval-every", "2")
        )
    )
    assert res["interrupted"] is True
    assert json.loads(pointer_path.read_text(encoding="utf-8")) == gen1_pointer
    assert [p.name for p in (out_dir / "generations").iterdir()] == [gen1_dir.name]
    assert torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True)["step"] == 2
    assert torch.load(out_dir / "latest.pt", map_location="cpu", weights_only=True)["step"] == 2


def test_validation_and_upload_reject_readable_npz_from_different_generation(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    import shutil
    import types

    train_mod = _load_train_module()
    out_dir = tmp_path / "npz_digest"
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--max-steps", "2", "--eval-every", "2")
        )
    )
    step2_npz_copy = tmp_path / "step2_best.npz"
    shutil.copy2(out_dir / "best.npz", step2_npz_copy)

    # Advance to step 4 with an improved score so step 4 becomes the active best generation.
    better = {
        suite: train_mod.SuiteSummary(0.05, 0.05, 0.05, 0.05, 1.0, 1.0, 0.05)
        for suite in train_mod.SUITES
    }
    monkeypatch.setattr(train_mod, "evaluate_neural_batched", lambda *a, **kw: better)
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "4", "--eval-every", "2")
        )
    )

    # Swap step 4's NPZ with step 2's readable NPZ (both top-level and active generation dir).
    ptr = json.loads((out_dir / "best_pointer.json").read_text(encoding="utf-8"))
    gen4_npz = out_dir / ptr["generation_dir"] / "best.npz"
    shutil.copy2(step2_npz_copy, gen4_npz)
    shutil.copy2(step2_npz_copy, out_dir / "best.npz")
    # Confirm the swapped NPZ is still a perfectly readable archive.
    load_weights_npz(gen4_npz)

    assert train_mod._validate_best_generation(out_dir, expected_best_step=4) is False

    # Stub huggingface_hub so we verify upload fails before touching the network.
    fake_mod = types.ModuleType("huggingface_hub")
    fake_mod.HfApi = lambda: (_ for _ in ()).throw(AssertionError("should not contact HF"))  # type: ignore[attr-defined]
    fake_mod.CommitOperationAdd = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)
    with pytest.raises(ValueError, match="digest|corrupted|disagree"):
        train_mod.push_artifacts_to_hf(out_dir, "your-org/your-model")


def test_interrupt_during_eval_retains_previous_checkpoint(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    train_mod = _load_train_module()

    out_dir = tmp_path / "interrupt_eval"
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--max-steps", "2", "--eval-every", "2")
        )
    )

    # Interrupt inside run_eval at step 4 before the eval CSV row is written.
    def fail_eval(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(train_mod, "evaluate_neural_batched", fail_eval)
    res = train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "4", "--eval-every", "2")
        )
    )
    assert res["interrupted"] is True
    # latest.pt must stay at step 2 so resuming re-runs and logs step 4 without a permanent gap.
    assert torch.load(out_dir / "latest.pt", map_location="cpu", weights_only=True)["step"] == 2

    monkeypatch.undo()
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "4", "--eval-every", "2")
        )
    )
    with (out_dir / "eval_log.csv").open(newline="", encoding="utf-8") as handle:
        steps = [int(row["step"]) for row in csv.DictReader(handle)]
    assert steps == [2, 4]


def test_resume_blocks_hf_upload_when_best_generation_rejected_and_unrepaired(
    tmp_path, monkeypatch
):
    pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    train_mod = _load_train_module()

    out_dir = tmp_path / "rejected_upload"
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--max-steps", "2", "--eval-every", "2")
        )
    )
    # Tamper latest.pt so it expects a step-4 best set while disk only holds step 2.
    ckpt = torch.load(out_dir / "latest.pt", map_location="cpu", weights_only=True)
    ckpt["step"] = 4
    ckpt["best_step"] = 4
    ckpt["best_score"] = 0.5
    torch.save(ckpt, out_dir / "latest.pt")

    push_calls: list[object] = []
    monkeypatch.setattr(
        train_mod, "push_artifacts_to_hf", lambda *a, **kw: push_calls.append((a, kw))
    )
    with pytest.raises(ValueError, match="best generation"):
        train_mod.train(
            train_mod.build_parser().parse_args(
                _tiny_train_argv(
                    out_dir,
                    "--resume",
                    "--max-steps",
                    "4",
                    "--eval-every",
                    "2",
                    "--hf-repo",
                    "your-org/your-model",
                    "--push-hf",
                )
            )
        )
    assert push_calls == []


def test_upload_only_validates_and_commits_single_generation_and_hint_uses_it(
    tmp_path, monkeypatch, capsys
):
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    import types

    train_mod = _load_train_module()
    out_dir = tmp_path / "upload_only"
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(
                out_dir,
                "--max-steps",
                "2",
                "--eval-every",
                "2",
                "--hf-repo",
                "your-org/your-model",
            )
        )
    )
    stdout = capsys.readouterr().out
    assert "--upload-only" in stdout
    assert "hf upload " not in stdout

    # --upload-only without --hf-repo must fail fast.
    with pytest.raises(ValueError, match="--upload-only"):
        train_mod.main(["--upload-only", "--out", str(out_dir)])

    commits: list[dict[str, object]] = []

    class FakeCommitOpAdd:
        def __init__(self, path_in_repo: str, path_or_fileobj: str) -> None:
            self.path_in_repo = path_in_repo
            self.path_or_fileobj = path_or_fileobj

    class FakeHfApi:
        def create_repo(self, **kwargs):
            return None

        def create_commit(self, **kwargs):
            commits.append(kwargs)

    fake_mod = types.ModuleType("huggingface_hub")
    fake_mod.HfApi = FakeHfApi  # type: ignore[attr-defined]
    fake_mod.CommitOperationAdd = FakeCommitOpAdd  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

    rc = train_mod.main(
        ["--upload-only", "--out", str(out_dir), "--hf-repo", "your-org/your-model"]
    )
    assert rc == 0
    assert len(commits) == 1
    paths_in_repo = {op.path_in_repo for op in commits[0]["operations"]}  # type: ignore[attr-defined]
    assert paths_in_repo == {"best.npz", "best.pt", "best_summary.json", "eval_log.csv"}


def test_interrupt_after_pointer_swap_retains_referenced_generation(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    import os

    train_mod = _load_train_module()
    out_dir = tmp_path / "ptr_post_swap"
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--max-steps", "2", "--eval-every", "2")
        )
    )
    pointer_path = out_dir / "best_pointer.json"
    perfect = {
        suite: train_mod.SuiteSummary(0.01, 0.01, 0.01, 0.01, 1.0, 1.0, 0.01)
        for suite in train_mod.SUITES
    }
    monkeypatch.setattr(train_mod, "evaluate_neural_batched", lambda *a, **kw: perfect)
    real_replace = os.replace

    def replace_then_interrupt(src, dst):
        real_replace(src, dst)
        if Path(dst) == pointer_path:
            raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", replace_then_interrupt)
    res = train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "4", "--eval-every", "2")
        )
    )
    assert res["interrupted"] is True
    # Because os.replace already committed best_pointer.json to step 4, cleanup must NOT delete it!
    gen = train_mod.resolve_best_generation(out_dir, expected_step=4)
    assert gen.step == 4
    assert gen.npz_path.is_file()


def test_resume_preserves_verified_newer_best_generation_when_latest_lags(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    train_mod = _load_train_module()

    out_dir = tmp_path / "lagging_latest"
    score_5 = {
        suite: train_mod.SuiteSummary(5.0, 5.0, 5.0, 5.0, None, 0.0, 5.0)
        for suite in train_mod.SUITES
    }
    monkeypatch.setattr(train_mod, "evaluate_neural_batched", lambda *a, **kw: score_5)
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--max-steps", "2", "--eval-every", "2")
        )
    )

    # Step 4 scores 1.0 mm, commits best_pointer.json, then interrupts before saving latest.pt.
    score_1 = {
        suite: train_mod.SuiteSummary(1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0)
        for suite in train_mod.SUITES
    }
    monkeypatch.setattr(train_mod, "evaluate_neural_batched", lambda *a, **kw: score_1)
    real_sync = train_mod._sync_top_level_best

    def interrupt_on_step4_sync(out_path, gen):
        if gen.step == 4:
            raise KeyboardInterrupt
        return real_sync(out_path, gen)

    monkeypatch.setattr(train_mod, "_sync_top_level_best", interrupt_on_step4_sync)
    res_int = train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "4", "--eval-every", "2")
        )
    )
    assert res_int["interrupted"] is True
    assert torch.load(out_dir / "latest.pt", map_location="cpu", weights_only=True)["step"] == 2
    step4_gen = train_mod.resolve_best_generation(out_dir, expected_step=4)

    # Resume and replay steps 3..4 with a worse 3.0 mm score: must keep the verified 1.0 mm best!
    monkeypatch.undo()
    score_3 = {
        suite: train_mod.SuiteSummary(3.0, 3.0, 3.0, 3.0, None, 0.0, 3.0)
        for suite in train_mod.SUITES
    }
    monkeypatch.setattr(train_mod, "evaluate_neural_batched", lambda *a, **kw: score_3)
    res_rec = train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "4", "--eval-every", "2")
        )
    )
    assert res_rec["best_score"] == pytest.approx(1.0)
    recovered = train_mod.resolve_best_generation(out_dir, expected_step=4)
    assert recovered.generation_dir == step4_gen.generation_dir


def test_resume_runs_pending_final_evaluation_at_step_cap(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    train_mod = _load_train_module()

    out_dir = tmp_path / "pending_final_eval"
    real_sample = train_mod.sample_training_batch
    calls = {"n": 0}

    def interrupt_on_step_4(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 4:
            raise KeyboardInterrupt
        return real_sample(*args, **kwargs)

    # Run with eval_every=2, interrupt during batch sampling for step 4 -> saves latest.pt at
    # step 3 while last evaluated step is 2.
    monkeypatch.setattr(train_mod, "sample_training_batch", interrupt_on_step_4)
    res1 = train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--max-steps", "5", "--eval-every", "2")
        )
    )
    assert res1["interrupted"] is True
    assert torch.load(out_dir / "latest.pt", map_location="cpu", weights_only=True)["step"] == 3

    # Resume at step cap --max-steps 3: must finish pending eval at step 3 without a 4th step,
    # and log step 3's committed learning rate (not step 4's rate assigned before interrupt).
    monkeypatch.undo()
    res2 = train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "3", "--eval-every", "2")
        )
    )
    assert res2["steps"] == 3
    assert res2["loss_history"] == []
    with (out_dir / "eval_log.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["step"]) for row in rows] == [2, 3]
    expected_step3_lr = train_mod._lr_for_progress(3e-4, 3 / 5, 3, 1)
    assert float(rows[-1]["lr"]) == pytest.approx(expected_step3_lr, rel=1e-5)

    # A second resume at --max-steps 3 must now be a clean no-op (no duplicate row).
    res3 = train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "3", "--eval-every", "2")
        )
    )
    assert res3["steps"] == 3
    with (out_dir / "eval_log.csv").open(newline="", encoding="utf-8") as handle:
        steps_after = [int(row["step"]) for row in csv.DictReader(handle)]
    assert steps_after == [2, 3]


def test_printed_upload_hint_quotes_paths_with_spaces(tmp_path, capsys):
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    import shlex

    train_mod = _load_train_module()
    out_dir = tmp_path / "my run dir"
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(
                out_dir,
                "--max-steps",
                "2",
                "--eval-every",
                "2",
                "--hf-repo",
                "your-org/your-model",
            )
        )
    )
    stdout = capsys.readouterr().out
    cmd_lines = [line.strip() for line in stdout.splitlines() if "--upload-only" in line]
    assert len(cmd_lines) == 1
    tokens = shlex.split(cmd_lines[0])
    out_idx = tokens.index("--out")
    assert tokens[out_idx + 1] == str(out_dir)


def test_resume_adopts_better_same_run_generation_at_same_best_step(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    train_mod = _load_train_module()

    out_dir = tmp_path / "same_step_better"
    score_1 = {
        suite: train_mod.SuiteSummary(1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0)
        for suite in train_mod.SUITES
    }
    monkeypatch.setattr(train_mod, "evaluate_neural_batched", lambda *a, **kw: score_1)
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--max-steps", "4", "--eval-every", "4")
        )
    )
    # Simulate an interrupt during replay that saved step 3 while best_step is already 4 (1.0 mm).
    ckpt = torch.load(out_dir / "latest.pt", map_location="cpu", weights_only=True)
    ckpt["step"] = 3
    ckpt["last_eval_step"] = 2
    torch.save(ckpt, out_dir / "latest.pt")

    # Next replay commits a strictly better 0.5 mm generation at step 4, then interrupts before
    # latest.pt is updated.
    score_05 = {
        suite: train_mod.SuiteSummary(0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 0.5)
        for suite in train_mod.SUITES
    }
    monkeypatch.setattr(train_mod, "evaluate_neural_batched", lambda *a, **kw: score_05)
    real_sync = train_mod._sync_top_level_best

    def interrupt_after_05_commit(path, gen):
        if gen.best_score < 0.75:
            raise KeyboardInterrupt
        return real_sync(path, gen)

    monkeypatch.setattr(train_mod, "_sync_top_level_best", interrupt_after_05_commit)
    res_int = train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "4", "--eval-every", "4")
        )
    )
    assert res_int["interrupted"] is True
    best_05 = train_mod.resolve_best_generation(out_dir, expected_step=4)

    # Resuming with a 0.8 mm replay must adopt the verified 0.5 mm threshold and keep best_05!
    monkeypatch.undo()
    score_08 = {
        suite: train_mod.SuiteSummary(0.8, 0.8, 0.8, 0.8, 2.0, 1.0, 0.8)
        for suite in train_mod.SUITES
    }
    monkeypatch.setattr(train_mod, "evaluate_neural_batched", lambda *a, **kw: score_08)
    res_final = train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "4", "--eval-every", "4")
        )
    )
    assert res_final["best_score"] == pytest.approx(0.5)
    assert train_mod.resolve_best_generation(out_dir, expected_step=4).generation_dir == (
        best_05.generation_dir
    )


def test_resume_prunes_uncommitted_pending_eval_csv_row(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    train_mod = _load_train_module()

    out_dir = tmp_path / "prune_pending_row"
    real_sample = train_mod.sample_training_batch
    calls = {"n": 0}

    def interrupt_on_step_4(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 4:
            raise KeyboardInterrupt
        return real_sample(*args, **kwargs)

    monkeypatch.setattr(train_mod, "sample_training_batch", interrupt_on_step_4)
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--max-steps", "5", "--eval-every", "2")
        )
    )
    # Simulate Ctrl+C right after flushing step 3's CSV row before replacing latest.pt.
    eval_csv = out_dir / "eval_log.csv"
    with eval_csv.open("a", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(
            [3, "1.0", "5.0", "1e-4", "5.0", "5", "5", "", "5", "5", "", "5", "5", "", 0]
        )

    monkeypatch.undo()
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "3", "--eval-every", "2")
        )
    )
    with eval_csv.open(newline="", encoding="utf-8") as handle:
        steps = [int(row["step"]) for row in csv.DictReader(handle)]
    assert steps == [2, 3]


def test_upload_only_publishes_verified_newer_same_run_generation_when_latest_lags(
    tmp_path, monkeypatch
):
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    import types

    train_mod = _load_train_module()
    out_dir = tmp_path / "upload_lagging"
    score_5 = {
        suite: train_mod.SuiteSummary(5.0, 5.0, 5.0, 5.0, None, 0.0, 5.0)
        for suite in train_mod.SUITES
    }
    monkeypatch.setattr(train_mod, "evaluate_neural_batched", lambda *a, **kw: score_5)
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--max-steps", "2", "--eval-every", "2")
        )
    )

    score_1 = {
        suite: train_mod.SuiteSummary(1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0)
        for suite in train_mod.SUITES
    }
    monkeypatch.setattr(train_mod, "evaluate_neural_batched", lambda *a, **kw: score_1)
    real_sync = train_mod._sync_top_level_best

    def interrupt_step4(path, gen):
        if gen.step == 4:
            raise KeyboardInterrupt
        return real_sync(path, gen)

    monkeypatch.setattr(train_mod, "_sync_top_level_best", interrupt_step4)
    train_mod.train(
        train_mod.build_parser().parse_args(
            _tiny_train_argv(out_dir, "--resume", "--max-steps", "4", "--eval-every", "2")
        )
    )

    monkeypatch.undo()
    commits: list[dict[str, object]] = []

    class FakeCommitOpAdd:
        def __init__(self, path_in_repo: str, path_or_fileobj: str) -> None:
            self.path_in_repo = path_in_repo
            self.path_or_fileobj = path_or_fileobj

    class FakeHfApi:
        def create_repo(self, **kwargs):
            return None

        def create_commit(self, **kwargs):
            commits.append(kwargs)

    fake_mod = types.ModuleType("huggingface_hub")
    fake_mod.HfApi = FakeHfApi  # type: ignore[attr-defined]
    fake_mod.CommitOperationAdd = FakeCommitOpAdd  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

    rc = train_mod.main(
        ["--upload-only", "--out", str(out_dir), "--hf-repo", "your-org/your-model"]
    )
    assert rc == 0
    assert len(commits) == 1
    assert "step 4" in str(commits[0]["commit_message"])

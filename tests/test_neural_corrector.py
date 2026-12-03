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
import time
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


def test_neural_corrector_numpy_weights_protocol_guards_and_latency(tmp_path):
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

    # Latency check: single-tap pure-NumPy inference must be < 5 ms/call on CPU.
    times_ms: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        corrector.command((235.0, -25.0))
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    assert statistics.median(times_ms) < 5.0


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

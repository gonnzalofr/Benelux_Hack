"""Tests for the shared innovation-based OutlierGate with 2-tap debounce.

Covers `OutlierGate`, `AffineCorrector`, `MapCorrector`, and `NeuralCorrector` (pure-Python tests
run unconditionally on CI without NumPy; NumPy-backed tests use `pytest.importorskip("numpy")`).
"""

from __future__ import annotations

import math
import random

import pytest

from benelux_hack.bench import (
    DEFAULT_MAX_CORRECTION_MM,
    DEFAULT_MAX_OUTLIER_MM,
    HARD_RAW_OUTLIER_MM,
    STEP_CONSISTENCY_MM,
    AffineCorrector,
    MapCorrector,
    OutlierGate,
    ResidualMap,
    distance,
    run_trial,
)
from benelux_hack.bench_sim import CENTRE_MM, SimTablet, nominal_frame
from benelux_hack.neural_corrector import (
    BumpEvent,
    EpisodeConfig,
    NeuralCorrector,
    NumpyTransformerWeights,
    RandomizedBench,
)


def _make_map(
    *,
    max_correction_mm: float | None = DEFAULT_MAX_CORRECTION_MM,
    max_outlier_mm: float | None = DEFAULT_MAX_OUTLIER_MM,
) -> MapCorrector:
    return MapCorrector(
        AffineCorrector(
            centre=CENTRE_MM,
            max_correction_mm=max_correction_mm,
            max_outlier_mm=max_outlier_mm,
        ),
        ResidualMap(*nominal_frame().bounds_mm()),
    )


def _mean_recent_predictor(history_rows: list[list[float]], _query_row: list[float]):
    """Pure-Python predictor mirroring a converged in-context model (averages post-bump taps)."""
    valid = [row for row in history_rows if row[6] > 0.5]
    if not valid:
        return (0.0, 0.0), 0.0
    # Slice history to the most recent regime after any > 3 mm jump, mirroring in-context reset.
    start = 0
    for idx in range(1, len(valid)):
        prev = (valid[idx - 1][2] * 10.0, valid[idx - 1][3] * 10.0)
        curr = (valid[idx][2] * 10.0, valid[idx][3] * 10.0)
        if distance(curr, prev) > 3.0:
            start = idx
    regime = valid[start:][-4:]
    dx = -sum(row[2] * 10.0 for row in regime) / len(regime)
    dy = -sum(row[3] * 10.0 for row in regime) / len(regime)
    bump_logit = 2.0 if start == len(valid) - 1 and len(valid) > 1 else 0.0
    return (dx, dy), bump_logit


def _make_neural(
    *,
    max_correction_mm: float | None = DEFAULT_MAX_CORRECTION_MM,
    max_outlier_mm: float | None = DEFAULT_MAX_OUTLIER_MM,
) -> NeuralCorrector:
    return NeuralCorrector(
        _mean_recent_predictor,
        centre=CENTRE_MM,
        max_correction_mm=max_correction_mm,
        max_outlier_mm=max_outlier_mm,
    )


def _run_targets(
    tablet: SimTablet,
    corrector: AffineCorrector | MapCorrector | NeuralCorrector,
    n_taps: int,
    *,
    seed: int = 1,
) -> list[float]:
    frame = nominal_frame()
    rng = random.Random(seed)
    w, h = frame.size_px
    errors: list[float] = []
    for idx in range(n_taps):
        target = frame.to_mm((rng.uniform(100, w - 100), rng.uniform(100, h - 100)))
        errors.append(run_trial(idx, target, corrector, lambda c: frame.to_mm(tablet.tap(c))))
    return errors


# -- 1. Cumulative >25 mm offset + bump AND 30 mm cold offset ---------------------------------


def test_default_and_gate_constants_unchanged():
    assert DEFAULT_MAX_CORRECTION_MM == 15.0
    assert DEFAULT_MAX_OUTLIER_MM == 25.0
    assert HARD_RAW_OUTLIER_MM == 60.0
    assert STEP_CONSISTENCY_MM == 4.0


@pytest.mark.parametrize("kind", ["affine", "map", "neural"])
def test_cumulative_over_25mm_mount_plus_bump_recovers_without_lockout_unclamped(kind):
    """12 mm mount + 14 mm bump = 26 mm (>25 mm) recovers within <= 4 taps (no lockout)."""
    tablet = SimTablet(
        seed=0,
        offset_mm=(12.0, 0.0),
        rotation_deg=0.0,
        scale=1.0,
        nonlinearity_mm=0.0,
        noise_mm=0.0,
    )
    if kind == "affine":
        corrector = AffineCorrector(centre=CENTRE_MM, max_correction_mm=30.0)
    elif kind == "map":
        corrector = _make_map(max_correction_mm=30.0)
    else:
        corrector = _make_neural(max_correction_mm=30.0)

    pre = _run_targets(tablet, corrector, 15, seed=10)
    assert pre[-1] < 0.5

    # Add a +14 mm bump so cumulative physical offset is 26 mm (> 25 mm DEFAULT_MAX_OUTLIER_MM).
    tablet.offset = (26.0, 0.0)
    skipped_before = corrector.skipped_outliers
    post = _run_targets(tablet, corrector, 6, seed=11)

    # Innovation is ~14 mm <= 25 mm so the bump is accepted immediately without locking out.
    assert corrector.skipped_outliers == skipped_before
    assert post[0] > 10.0  # bump is visible on the first tap after it happens
    assert min(post[1:4]) < 1.0  # recovers within <= 4 taps
    assert post[3] < 1.0


@pytest.mark.parametrize("kind", ["affine", "map"])
def test_cumulative_over_25mm_with_default_15mm_clamp_adapts_instead_of_locking_out(kind):
    """Even under default max_correction_mm=15, 12 mm + 14 mm = 26 mm learns theta (~26 mm)."""
    tablet = SimTablet(
        seed=0,
        offset_mm=(12.0, 0.0),
        rotation_deg=0.0,
        scale=1.0,
        nonlinearity_mm=0.0,
        noise_mm=0.0,
    )
    corrector = AffineCorrector(centre=CENTRE_MM) if kind == "affine" else _make_map()
    base = corrector if isinstance(corrector, AffineCorrector) else corrector.base

    _run_targets(tablet, corrector, 15, seed=20)
    assert base.theta_x[2] == pytest.approx(12.0, abs=0.5)

    # Bump to 26 mm total: previously locked out forever because raw=26 > 25.
    tablet.offset = (26.0, 0.0)
    post = _run_targets(tablet, corrector, 4, seed=21)

    # Innovation is 14 mm <= 25 mm -> accepted, theta learns 26 mm, error drops from 14 -> 11 mm
    # (26 mm true offset minus 15 mm safety clamp).
    assert corrector.skipped_outliers == 0
    assert base.theta_x[2] == pytest.approx(26.0, abs=0.5)
    assert post[0] == pytest.approx(14.0, abs=0.5)
    assert post[1] == pytest.approx(11.0, abs=0.5)
    assert post[3] < post[0] - 2.0


@pytest.mark.parametrize("kind", ["affine", "map", "neural"])
def test_cold_30mm_offset_skips_tap_0_and_accepts_consistent_tap_1(kind):
    """30 mm cold offset: tap 0 is debounced/skipped, tap 1 confirms the step and adapts."""
    tablet = SimTablet(
        seed=0,
        offset_mm=(30.0, 0.0),
        rotation_deg=0.0,
        scale=1.0,
        nonlinearity_mm=0.0,
        noise_mm=0.0,
    )
    if kind == "affine":
        corrector = AffineCorrector(centre=CENTRE_MM, max_correction_mm=35.0)
    elif kind == "map":
        corrector = _make_map(max_correction_mm=35.0)
    else:
        corrector = _make_neural(max_correction_mm=35.0)

    frame = nominal_frame()
    targets = [
        (220.0, 0.0),
        (235.0, 15.0),
        (205.0, -20.0),
        (225.0, -15.0),
        (210.0, 20.0),
        (230.0, 5.0),
    ]
    errors: list[float] = []

    # Tap 0: raw=30 <= 60, innov=30 > 25 -> rejected, pending_offset recorded.
    errors.append(run_trial(0, targets[0], corrector, lambda c: frame.to_mm(tablet.tap(c))))
    assert corrector.skipped_outliers == 1
    assert corrector._outlier_gate.pending_offset == pytest.approx((30.0, 0.0), abs=1e-6)
    if isinstance(corrector, AffineCorrector):
        assert corrector.taps_since_reset == 0
    elif isinstance(corrector, MapCorrector):
        assert corrector.base.taps_since_reset == 0
    else:
        assert corrector.history_len == 0

    # Tap 1: consistent 2D offset (30, 0) -> confirmed large bump, accepted, pending cleared!
    errors.append(run_trial(1, targets[1], corrector, lambda c: frame.to_mm(tablet.tap(c))))
    assert corrector.skipped_outliers == 1
    assert corrector._outlier_gate.pending_offset is None
    if isinstance(corrector, AffineCorrector):
        assert corrector.taps_since_reset == 1
        assert corrector.theta_x[2] > 20.0
    elif isinstance(corrector, MapCorrector):
        assert corrector.base.taps_since_reset == 1
        assert corrector.base.theta_x[2] > 20.0
        # Map must NOT be updated on the forced-reset tap (taps_since_reset == 1 <= settle_taps).
        assert all(w == 0.0 for w in corrector.map.weights)
    else:
        assert corrector.history_len == 1

    # Taps 2..5: model adapts across non-collinear targets and recovers below 1 mm within <= 4
    # taps after confirmation on tap 1.
    for idx in (2, 3, 4, 5):
        errors.append(run_trial(idx, targets[idx], corrector, lambda c: frame.to_mm(tablet.tap(c))))
    assert corrector.skipped_outliers == 1
    assert errors[2] < 6.0  # already dropped from 30 mm after a single accepted tap
    assert errors[5] < 1.0  # fully recovered within <= 4 taps after tap 1 confirmation


def test_debounced_step_forces_cov_reset_even_with_large_jump_mm():
    """A debounced large bump forces a covariance reset even if jump_mm > innov."""
    affine = AffineCorrector(centre=CENTRE_MM, jump_mm=100.0, max_correction_mm=40.0)
    for _ in range(12):
        affine.update((220.0, 0.0), (220.0, 0.0))
    assert affine.taps_since_reset == 12

    # Two consistent 30 mm taps (> 25 mm max_outlier_mm, <= 100 mm jump_mm).
    affine.update((220.0, 0.0), (250.0, 0.0))
    assert affine.skipped_outliers == 1
    assert affine.taps_since_reset == 12

    affine.update((230.0, 10.0), (260.0, 10.0))
    assert affine.skipped_outliers == 1
    assert affine.taps_since_reset == 1  # forced reset occurred before incrementing to 1


# -- 2. Single 40 mm palm glitch on converged Affine / Map / Neural ---------------------------


@pytest.mark.parametrize("kind", ["affine", "map", "neural"])
def test_single_40mm_palm_glitch_rejected_without_cov_reset_and_cleared_by_normal_tap(kind):
    tablet = SimTablet(
        seed=3, offset_mm=(3.0, -2.0), rotation_deg=1.0, nonlinearity_mm=0.5, noise_mm=0.1
    )
    if kind == "affine":
        corrector = AffineCorrector(centre=CENTRE_MM)
    elif kind == "map":
        corrector = _make_map()
    else:
        corrector = _make_neural()

    _run_targets(tablet, corrector, 25, seed=30)
    assert corrector.skipped_outliers == 0

    if isinstance(corrector, AffineCorrector):
        taps_before = corrector.taps_since_reset
        theta_x_before = list(corrector.theta_x)
        theta_y_before = list(corrector.theta_y)
        cov_before = [list(row) for row in corrector.cov]
    elif isinstance(corrector, MapCorrector):
        taps_before = corrector.base.taps_since_reset
        assert taps_before > corrector.settle_taps
        theta_x_before = list(corrector.base.theta_x)
        theta_y_before = list(corrector.base.theta_y)
        cov_before = [list(row) for row in corrector.base.cov]
        map_vals_before = [list(v) for v in corrector.map.values]
        map_weights_before = list(corrector.map.weights)
    else:
        hist_before = list(corrector._history)

    # Inject a single 40 mm palm glitch.
    target = (220.0, 0.0)
    cmd = corrector.command(target)
    corrector.update(cmd, (cmd[0] + 40.0, cmd[1]))

    assert corrector.skipped_outliers == 1
    assert corrector._outlier_gate.pending_offset == pytest.approx((40.0, 0.0), abs=1e-6)
    if isinstance(corrector, AffineCorrector):
        assert corrector.taps_since_reset == taps_before
        assert corrector.theta_x == theta_x_before
        assert corrector.theta_y == theta_y_before
        assert corrector.cov == cov_before
    elif isinstance(corrector, MapCorrector):
        assert corrector.base.taps_since_reset == taps_before
        assert corrector.base.theta_x == theta_x_before
        assert corrector.base.theta_y == theta_y_before
        assert corrector.base.cov == cov_before
        assert corrector.map.values == map_vals_before
        assert corrector.map.weights == map_weights_before
    else:
        assert list(corrector._history) == hist_before

    # Next normal tap is accepted cleanly (no cov reset) and clears pending_offset.
    frame = nominal_frame()
    err = run_trial(99, (225.0, -5.0), corrector, lambda c: frame.to_mm(tablet.tap(c)))
    assert err < 2.0
    assert corrector.skipped_outliers == 1
    assert corrector._outlier_gate.pending_offset is None
    if isinstance(corrector, AffineCorrector):
        assert corrector.taps_since_reset == taps_before + 1
    elif isinstance(corrector, MapCorrector):
        assert corrector.base.taps_since_reset == taps_before + 1

    # Another isolated 40 mm glitch at the exact same offset later is STILL rejected
    # (proves the normal tap cleared pending_offset).
    cmd2 = corrector.command((215.0, 10.0))
    corrector.update(cmd2, (cmd2[0] + 40.0, cmd2[1]))
    assert corrector.skipped_outliers == 2


# -- 3. Two inconsistent large glitches (> 4 mm vector diff) ----------------------------------


@pytest.mark.parametrize("kind", ["affine", "map", "neural"])
def test_two_inconsistent_large_glitches_both_rejected_zero_cov_resets(kind):
    tablet = SimTablet(
        seed=4, offset_mm=(3.0, -2.0), rotation_deg=0.5, nonlinearity_mm=0.0, noise_mm=0.0
    )
    if kind == "affine":
        corrector = AffineCorrector(centre=CENTRE_MM)
    elif kind == "map":
        corrector = _make_map()
    else:
        corrector = _make_neural()

    _run_targets(tablet, corrector, 20, seed=40)

    if isinstance(corrector, AffineCorrector):
        taps_before = corrector.taps_since_reset
        theta_x_before = list(corrector.theta_x)
        cov_before = [list(row) for row in corrector.cov]
    elif isinstance(corrector, MapCorrector):
        taps_before = corrector.base.taps_since_reset
        theta_x_before = list(corrector.base.theta_x)
        cov_before = [list(row) for row in corrector.base.cov]
        map_vals_before = [list(v) for v in corrector.map.values]
    else:
        hist_before = list(corrector._history)

    # Glitch 1: +35 mm in X; Glitch 2: -35 mm in Y (same scalar magnitude, ~49.5 mm vector diff!).
    cmd1 = corrector.command((220.0, 0.0))
    corrector.update(cmd1, (cmd1[0] + 35.0, cmd1[1]))
    cmd2 = corrector.command((225.0, 5.0))
    corrector.update(cmd2, (cmd2[0], cmd2[1] - 35.0))

    assert corrector.skipped_outliers == 2
    if isinstance(corrector, AffineCorrector):
        assert corrector.taps_since_reset == taps_before
        assert corrector.theta_x == theta_x_before
        assert corrector.cov == cov_before
    elif isinstance(corrector, MapCorrector):
        assert corrector.base.taps_since_reset == taps_before
        assert corrector.base.theta_x == theta_x_before
        assert corrector.base.cov == cov_before
        assert corrector.map.values == map_vals_before
    else:
        assert list(corrector._history) == hist_before


def test_vector_debounce_rejects_opposite_direction_same_magnitude():
    """(+30, 0) followed by (-30, 0) has equal scalar magnitude (30 mm) but 60 mm vector diff."""
    gate = OutlierGate()
    d1 = gate.evaluate((220.0, 0.0), (250.0, 0.0), (220.0, 0.0))
    d2 = gate.evaluate((220.0, 0.0), (190.0, 0.0), (220.0, 0.0))
    assert not d1.accepted
    assert not d2.accepted

    # A tap within STEP_CONSISTENCY_MM (4.0 mm) of the latest candidate (-30, 0) confirms it.
    d3 = gate.evaluate((220.0, 0.0), (193.0, 2.0), (220.0, 0.0))  # vector diff = hypot(3, 2) = 3.6
    assert d3.accepted and d3.debounced_step
    assert gate.pending_offset is None


# -- 4. Hard cap > 60 mm ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["affine", "map", "neural"])
def test_hard_cap_over_60mm_rejects_even_two_identical_70mm_touches(kind):
    if kind == "affine":
        corrector = AffineCorrector(centre=CENTRE_MM)
    elif kind == "map":
        corrector = _make_map()
    else:
        corrector = _make_neural()

    for _ in range(2):
        cmd = corrector.command((220.0, 0.0))
        corrector.update(cmd, (cmd[0] + 70.0, cmd[1]))

    assert corrector.skipped_outliers == 2
    assert corrector._outlier_gate.pending_offset is None
    if isinstance(corrector, AffineCorrector):
        assert corrector.taps_since_reset == 0
        assert corrector.theta_x == [0.0, 0.0, 0.0]
    elif isinstance(corrector, MapCorrector):
        assert corrector.base.taps_since_reset == 0
        assert corrector.base.theta_x == [0.0, 0.0, 0.0]
        assert all(w == 0.0 for w in corrector.map.weights)
    else:
        assert corrector.history_len == 0


def test_hard_cap_touch_never_pairs_with_pending_candidate():
    gate = OutlierGate()
    assert not gate.evaluate((220.0, 0.0), (255.0, 0.0), (220.0, 0.0)).accepted
    assert gate.pending_offset == pytest.approx((35.0, 0.0))
    # >60 mm touch is rejected immediately and never sets or pairs with pending_offset.
    assert not gate.evaluate((220.0, 0.0), (290.0, 0.0), (220.0, 0.0)).accepted
    assert gate.pending_offset == pytest.approx((35.0, 0.0))


# -- 5. Non-finite (NaN / inf) command or touch -----------------------------------------------


@pytest.mark.parametrize("kind", ["affine", "map", "neural"])
@pytest.mark.parametrize(
    ("command", "touch"),
    [
        ((220.0, 0.0), (float("nan"), 0.0)),
        ((220.0, 0.0), (0.0, float("inf"))),
        ((220.0, 0.0), (float("-inf"), 0.0)),
        ((float("nan"), 0.0), (220.0, 0.0)),
        ((float("inf"), 0.0), (220.0, 0.0)),
        ((220.0, float("-inf")), (220.0, 0.0)),
        ((float("inf"), 0.0), (float("inf"), 0.0)),
    ],
)
def test_non_finite_command_or_touch_rejected_safely(kind, command, touch):
    if kind == "affine":
        corrector = AffineCorrector(centre=CENTRE_MM)
    elif kind == "map":
        corrector = _make_map()
    else:
        corrector = _make_neural()

    corrector.update(command, touch)
    assert corrector.skipped_outliers == 1
    assert corrector._outlier_gate.pending_offset is None
    if isinstance(corrector, AffineCorrector):
        assert corrector.taps_since_reset == 0
        assert all(math.isfinite(v) for v in (*corrector.theta_x, *corrector.theta_y))
    elif isinstance(corrector, MapCorrector):
        assert corrector.base.taps_since_reset == 0
        assert all(w == 0.0 for w in corrector.map.weights)
    else:
        assert corrector.history_len == 0


def test_neural_reset_clears_pending_gate_and_last_delta():
    corrector = _make_neural()
    cmd = corrector.command((220.0, 0.0))
    corrector.update(cmd, (cmd[0] + 35.0, cmd[1]))
    assert corrector.skipped_outliers == 1
    assert corrector._outlier_gate.pending_offset == pytest.approx((35.0, 0.0))

    corrector.reset()
    assert corrector.skipped_outliers == 0
    assert corrector._last_delta is None
    assert corrector._outlier_gate.pending_offset is None

    # After reset, an identical +35 mm touch must NOT pair with the pre-reset candidate.
    cmd2 = corrector.command((220.0, 0.0))
    corrector.update(cmd2, (cmd2[0] + 35.0, cmd2[1]))
    assert corrector.skipped_outliers == 1
    assert corrector.history_len == 0


def test_neural_clamped_large_offset_accepts_every_consecutive_touch_pure_python():
    """When delta=-45 mm is clamped to -15 mm, command - delta predicts target + 30 mm cleanly."""
    # Offset = +45 mm (> 15 + 25 = 40 mm), so using target alone as predicted would give
    # innov = 30 mm > 25 mm and drop every second ordinary tap!
    corrector = NeuralCorrector(
        lambda _h, _q: ((-45.0, 0.0), 0.0),
        centre=CENTRE_MM,
        max_correction_mm=15.0,
        max_outlier_mm=25.0,
    )
    # Seed history with one valid warm-up tap so the corrector has episode context.
    corrector.update((220.0, 0.0), (222.0, 0.0))
    assert corrector.history_len == 1
    assert corrector.skipped_outliers == 0

    for idx in range(6):
        target = (220.0 + idx * 2.0, -5.0 + idx)
        cmd = corrector.command(target)
        assert distance(cmd, target) == pytest.approx(15.0)
        assert cmd == pytest.approx((target[0] - 15.0, target[1]))
        # True touch lands at cmd + 45 mm = target + 30 mm; command - (-45) predicts exact landing.
        touch = (cmd[0] + 45.0, cmd[1])
        corrector.update(cmd, touch)

    assert corrector.skipped_outliers == 0
    assert corrector.history_len == 7


def test_neural_clamped_large_offset_accepts_every_consecutive_touch_numpy():
    """NumPy NeuralCorrector with delta=-45 mm clamped to -15 mm accepts consecutive taps."""
    np = pytest.importorskip("numpy")
    weights = NumpyTransformerWeights.random_init(
        d_model=16, nhead=2, num_layers=1, d_ff=32, context_len=8, seed=11
    )
    # Zero out final projection weight and set bias so forward() outputs exact (-45.0, 0.0) mm
    # (output is scaled by ERR_SCALE_MM = 10.0).
    weights.params["correction_head.2.weight"] = np.zeros((2, 8), dtype=np.float32)
    weights._wt["correction_head.2.weight"] = np.zeros((8, 2), dtype=np.float32)
    weights.params["correction_head.2.bias"] = np.array([-4.5, 0.0], dtype=np.float32)

    corrector = NeuralCorrector.from_numpy_weights(
        weights, max_correction_mm=15.0, max_outlier_mm=25.0
    )
    # Seed history so the model has in-context observations.
    corrector.update((220.0, 0.0), (221.0, 0.0))
    assert corrector.history_len == 1

    for idx in range(6):
        target = (215.0 + idx * 3.0, 10.0 - idx * 2.0)
        cmd = corrector.command(target)
        assert distance(cmd, target) == pytest.approx(15.0, rel=1e-4)
        touch = (cmd[0] + 45.0, cmd[1])
        corrector.update(cmd, touch)

    assert corrector.skipped_outliers == 0
    assert corrector.history_len == 7


def test_neural_corrector_with_numpy_weights_applies_shared_outlier_gate():
    pytest.importorskip("numpy")
    weights = NumpyTransformerWeights.random_init(
        d_model=16, nhead=2, num_layers=1, d_ff=32, context_len=8, seed=5
    )
    corrector = NeuralCorrector.from_numpy_weights(weights)

    # Single 40 mm palm glitch rejected.
    cmd = corrector.command((220.0, 0.0))
    corrector.update(cmd, (cmd[0] + 40.0, cmd[1]))
    assert corrector.skipped_outliers == 1
    assert corrector.history_len == 0

    # Two identical 70 mm touches both rejected by hard 60 mm cap.
    for _ in range(2):
        c_big = corrector.command((220.0, 0.0))
        corrector.update(c_big, (c_big[0] + 70.0, c_big[1]))
    assert corrector.skipped_outliers == 3
    assert corrector.history_len == 0

    # Consistent 30 mm cold offset: tap 1 rejected, tap 2 accepted via 2-tap debounce.
    corrector.reset()
    c1 = corrector.command((220.0, 0.0))
    corrector.update(c1, (c1[0] + 30.0, c1[1]))
    assert corrector.skipped_outliers == 1
    assert corrector.history_len == 0
    c2 = corrector.command((230.0, 10.0))
    corrector.update(c2, (c2[0] + 30.0, c2[1]))
    assert corrector.skipped_outliers == 1
    assert corrector.history_len == 1


# -- 6. Bit-for-bit regression equivalence on normal demo / standard sim runs -----------------


@pytest.mark.parametrize("kind", ["affine", "map"])
def test_normal_sim_with_bumps_up_to_8mm_is_bit_for_bit_identical(kind):
    """Default innovation gate produces bit-for-bit identical trajectories on normal runs."""

    def rollout(max_outlier_mm: float | None):
        frame = nominal_frame()
        tablet = SimTablet(seed=0)
        rng = random.Random(1)
        w, h = frame.size_px
        if kind == "affine":
            corr = AffineCorrector(centre=CENTRE_MM, max_outlier_mm=max_outlier_mm)
        else:
            corr = _make_map(max_outlier_mm=max_outlier_mm)
        seq: list[tuple[float, float, float, float, float]] = []
        for trial in range(60):
            if trial == 15:
                tablet.bump(shift_mm=4.0, rotation_deg=1.0)
            elif trial == 35:
                tablet.bump(shift_mm=8.0, rotation_deg=2.0)
            target = frame.to_mm((rng.uniform(100, w - 100), rng.uniform(100, h - 100)))
            cmd = corr.command(target)
            touch = frame.to_mm(tablet.tap(cmd))
            corr.update(cmd, touch)
            seq.append((cmd[0], cmd[1], touch[0], touch[1], distance(touch, target)))
        return corr, seq

    gated, seq_gated = rollout(DEFAULT_MAX_OUTLIER_MM)
    ungated, seq_ungated = rollout(None)

    assert gated.skipped_outliers == 0
    assert seq_gated == seq_ungated
    if isinstance(gated, AffineCorrector) and isinstance(ungated, AffineCorrector):
        assert gated.theta_x == ungated.theta_x
        assert gated.theta_y == ungated.theta_y
        assert gated.cov == ungated.cov
    elif isinstance(gated, MapCorrector) and isinstance(ungated, MapCorrector):
        assert gated.base.theta_x == ungated.base.theta_x
        assert gated.base.theta_y == ungated.base.theta_y
        assert gated.map.values == ungated.map.values


def test_neural_normal_sim_with_bumps_up_to_8mm_is_bit_for_bit_identical():
    """NeuralCorrector with default gate matches ungated trajectory bit-for-bit on normal bumps."""
    cfg = EpisodeConfig(
        offset_mm=(3.0, -2.0),
        rotation_deg=1.5,
        scale=1.01,
        nonlinearity_mm=0.8,
        backlash_mm=0.3,
        noise_mm=(0.3, 0.3),
        bumps=(
            BumpEvent(step=15, shift_mm=(4.0, -2.0), rotation_deg=1.0),
            BumpEvent(step=35, shift_mm=(-6.0, 5.0), rotation_deg=-1.5),
        ),
    )

    def rollout(max_outlier_mm: float | None):
        bench = RandomizedBench(cfg, seed=0)
        corr = _make_neural(max_outlier_mm=max_outlier_mm)
        steps = bench.rollout(n_steps=50, corrector=corr, target_seed=1)
        seq = [(s.command[0], s.command[1], s.touch[0], s.touch[1], s.error_mm) for s in steps]
        return corr, seq

    gated, seq_gated = rollout(DEFAULT_MAX_OUTLIER_MM)
    ungated, seq_ungated = rollout(None)

    assert gated.skipped_outliers == 0
    assert seq_gated == seq_ungated
    assert list(gated._history) == list(ungated._history)

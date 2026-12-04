"""Run the tap bench through the tablet app (app/server.py must be running).

    python scripts/run_tap_bench.py --tapper sim --trials 60 --bump-at 30   # no hardware
    python scripts/run_tap_bench.py --tapper dobot --trials 40 --calibrate --yes
    python scripts/run_tap_bench.py --tapper sim --vlm --trials 12 --bump-at 6  # VLM grab points

The live chart's "Pause for Bump" button pauses the run between trials, with the stylus at hover,
so the iPad can be moved by hand; Resume carries on with the same log and corrector
(benelux_hack.bump_pause, docs/DEMO_SCRIPT.md step 4).

Each trial: POST /api/next -> target (normalised) -> mm -> corrector -> tap -> touch from the app
-> mm -> corrector learns -> one row in results/trials.csv (same trial_id as results/taps.csv).
`sim`: SimTablet decides where the tap lands and POSTs it to /api/tap as the page would.
`dobot`: the real arm taps the tablet and the page POSTs the touch. See docs/TAP_BENCH.md.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402
from benelux_hack.bench import (  # noqa: E402
    CALIBRATION_INSET_MM,
    DEFAULT_LOG,
    DEFAULT_MAX_CORRECTION_MM,
    DEFAULT_MAX_OUTLIER_MM,
    AffineCorrector,
    Corrector,
    MapCorrector,
    MeanOffsetCorrector,
    NoCorrection,
    ResidualMap,
    TabletFrame,
    TrialLog,
    real_tablet,
    timing_summary,
)
from benelux_hack.bench_app import (  # noqa: E402
    DEFAULT_RETRY_DELAY_S,
    AppClient,
    AppError,
    DobotRetryGate,
    SimTapper,
    Tapper,
    TouchTimeout,
    VLMTargetResolver,
    default_url,
    run_app_trial_with_retries,
    run_calibration_via_app,
)
from benelux_hack.bench_sim import SimTablet, nominal_frame  # noqa: E402
from benelux_hack.bump_pause import (  # noqa: E402
    PauseControl,
    PauseLockError,
    default_path,
    lock_path,
)
from benelux_hack.dobot import DobotError, TabletSetup, WorkspaceError  # noqa: E402
from benelux_hack.preflight import validate_http_url  # noqa: E402
from benelux_hack.screen import show_probe_screen, try_set_screen  # noqa: E402
from benelux_hack.vlm_grab import (  # noqa: E402
    DEFAULT_TIMEOUT_S as DEFAULT_VLM_TIMEOUT_S,
)
from benelux_hack.vlm_grab import (  # noqa: E402
    VLMError,
    VLMGrabClient,
)

try:  # the camera target finder needs OpenCV; without it only --camera-targets is unavailable
    from benelux_hack.camera_target import (
        DEFAULT_CAMERA_VIEW_URL,
        CameraTargetClient,
        CameraTargetMiss,
        CameraTargetResolver,
    )

    CAMERA_IMPORT_ERROR: ImportError | None = None
except ImportError as _error:  # e.g. CI, which installs no opencv-python
    CAMERA_IMPORT_ERROR = _error
    DEFAULT_CAMERA_VIEW_URL = "http://127.0.0.1:8092"
    CameraTargetClient = None

    class CameraTargetMiss(RuntimeError):  # noqa: N818 (same name as the real one)
        """Stand-in: never raised without OpenCV."""

    class CameraTargetResolver:
        """Stand-in: never created without OpenCV, so isinstance() checks are simply False."""


DOBOT_WARNING = """\
--tapper dobot MOVES A REAL ARM. Before adding --yes, check:
  - DOBOT_PORT and the measured DOBOT_TABLET_Z are in .env (docs/DOBOT.md), or, for the arm on
    the Jetson, DOBOT_URL is set and the service runs with them (docs/DOBOT_ON_JETSON.md),
  - since DOBOT_TABLET_Z last changed, `python scripts/dobot_check.py --tap 220 0 --yes`
    has stopped the stylus just above the glass (not touching) and its test tap registered,
  - the tablet sits where the frame guess puts it (an iPad 11", 264 ppi or TABLET_PPI, landscape,
    centred ~220 mm in front of the base, screen top away from the arm), then --calibrate,
  - the area is clear of hands and cables,
  - the page is open full screen on the tablet with 'finger mode' OFF.
Ctrl+C stops the arm and lifts the stylus."""


def open_dobot(tablet: TabletSetup | None = None):
    """The arm on the Jetson's Dobot service if DOBOT_URL is set, else the one on this laptop."""
    if config.get("DOBOT_URL"):
        if tablet is not None:
            raise DobotError(
                "--level-file tilted-plane compensation requires a local DobotArm "
                "(unset DOBOT_URL, or configure DOBOT_TABLET_Z on the Jetson service)"
            )
        from benelux_hack.remote_dobot import RemoteDobotArm

        arm = RemoteDobotArm.from_config()
        print(f"Dobot service at {arm.url}")
        return arm
    from benelux_hack.dobot import DobotArm  # pydobot only needed here

    return DobotArm.from_config(tablet=tablet) if tablet is not None else DobotArm.from_config()


class DobotTapper:
    """The real arm taps; the page on the tablet POSTs the touch."""

    def __init__(self, arm) -> None:  # a DobotArm or RemoteDobotArm, already opened
        self.arm = arm

    def tap(self, trial_id: int, command_mm: tuple[float, float]) -> None:
        self.arm.tap(*command_mm)

    @property
    def recover(self):
        """`arm.recover` on the local arm (halt, settle, lift); None on the Jetson service."""
        return getattr(self.arm, "recover", None)


PENCIL_CHECK_TIMEOUT_S = 8.0  # the tap has finished by then; a live touch arrives in < 1 s
PENCIL_CHECK_TAPS = 2  # the first may only wake a sleeping Apple Pencil


class PencilCheckFailed(RuntimeError):
    """The check tap at the screen centre produced no touch: the stylus is not registering."""


def pencil_check(
    client: AppClient,
    tapper: Tapper,
    frame: TabletFrame,
    timeout: float = PENCIL_CHECK_TIMEOUT_S,
) -> None:
    """One tap at the screen centre, on its own app trial, before any calibration or trial.

    A flat or unpaired Apple Pencil taps the glass without the iPad feeling it, which otherwise
    shows up only as a 30 s timeout on the first corner, after the run has started. The centre is
    the point the height probe measured, so a miss here is the stylus, not the height or reach.
    The trial is not logged and does not feed the corrector. A second tap stays on the SAME
    trial (the picture only changes after a registered tap), unless a late touch already came in.
    """
    from benelux_hack.bench_app import registered_touch, tap_and_read

    w, h = frame.size_px
    centre_mm = frame.to_mm((w / 2, h / 2))
    trial = client.next_trial()
    for attempt in range(1, PENCIL_CHECK_TAPS + 1):
        try:
            if attempt > 1 and registered_touch(client, trial) is not None:
                print("Pencil check: the first tap's touch arrived late; it registered.")
                return
            tap_and_read(client, tapper, trial, centre_mm, timeout)
        except TouchTimeout as error:
            if attempt < PENCIL_CHECK_TAPS:
                # An idle Apple Pencil sleeps, and the touch that wakes it can be lost (seen on
                # the bench: every first tap after a long idle missed, the next ones landed).
                print("Pencil check: no touch on the first tap (pencil asleep?); tapping again.")
                continue
            raise PencilCheckFailed(
                f"pencil check: the arm tapped the screen centre {centre_mm[0]:.1f}, "
                f"{centre_mm[1]:.1f} mm {PENCIL_CHECK_TAPS} times and the iPad felt nothing "
                f"({timeout:g} s each). Is the Apple Pencil charged and paired (battery widget; "
                "plug it into the iPad's USB-C port to re-pair)? Is the page open full screen? "
                "(--no-pencil-check skips this tap.)"
            ) from error
        print(f"Pencil check: the centre tap registered (tap {attempt}).")
        return


def frame_guess(
    tapper: str, centre_mm: tuple[float, float] | None = None
) -> tuple[TabletFrame, float]:
    """Where the tablet is meant to be, and the calibration corner inset (px) for it.

    `sim` keeps the simulator's 10.1" tablet; `dobot` uses the real iPad (`bench.real_tablet`),
    optionally shifted to a probed `centre_mm` from `--level-file`.
    """
    if tapper == "sim":
        return nominal_frame(), 100.0
    tablet = real_tablet()
    frame = tablet.frame(centre_mm) if centre_mm is not None else tablet.frame()
    return frame, tablet.px(CALIBRATION_INSET_MM)


def _load_neural_corrector(
    weights: Path | str,
    *,
    centre: tuple[float, float] | None = None,
    max_correction_mm: float | None = DEFAULT_MAX_CORRECTION_MM,
    max_outlier_mm: float | None = DEFAULT_MAX_OUTLIER_MM,
) -> Corrector:
    """Load `.npz` or `.pt` weights into a safety-guarded `NeuralCorrector`."""
    from benelux_hack.neural_corrector import NeuralCorrector

    weights_path = Path(weights)
    if not weights_path.is_file():
        raise FileNotFoundError(f"neural weights file not found: {weights_path}")
    suffix = weights_path.suffix.lower()
    if suffix == ".npz":
        return NeuralCorrector.from_npz(
            weights_path,
            centre=centre,
            max_correction_mm=max_correction_mm,
            max_outlier_mm=max_outlier_mm,
        )
    if suffix == ".pt":
        return NeuralCorrector.from_pt(
            weights_path,
            centre=centre,
            max_correction_mm=max_correction_mm,
            max_outlier_mm=max_outlier_mm,
        )
    raise ValueError(
        f"unsupported neural weights format {weights_path.suffix!r} (expected .npz or .pt)"
    )


def make_corrector(
    name: str,
    frame: TabletFrame,
    jump_mm: float = 2.0,
    max_correction_mm: float | None = DEFAULT_MAX_CORRECTION_MM,
    max_outlier_mm: float | None = DEFAULT_MAX_OUTLIER_MM,
    weights: Path | None = None,
) -> Corrector:
    w, h = frame.size_px
    centre = frame.to_mm((w / 2, h / 2))
    if name == "neural":
        if weights is None:
            raise ValueError("--weights is required when --corrector neural is used")
        return _load_neural_corrector(
            weights,
            centre=centre,
            max_correction_mm=max_correction_mm,
            max_outlier_mm=max_outlier_mm,
        )
    if name in ("map", "affine"):
        base = AffineCorrector(
            centre=centre,
            jump_mm=jump_mm,
            max_correction_mm=max_correction_mm,
            max_outlier_mm=max_outlier_mm,
        )
        return MapCorrector(base, ResidualMap(*frame.bounds_mm())) if name == "map" else base
    if name == "offset":
        return MeanOffsetCorrector(
            max_correction_mm=max_correction_mm,
            max_outlier_mm=max_outlier_mm,
        )
    return NoCorrection()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def check_calibration_plan(frame: TabletFrame, inset_px: float, arm) -> None:
    """Check all 4 calibration corners against the arm's workspace before any tap."""
    from benelux_hack.dobot import tap_waypoints

    corners = [frame.to_mm(corner_px) for corner_px in frame.corners_px(inset_px)]
    if hasattr(arm, "check_tap"):
        for x, y in corners:
            arm.check_tap(x, y)
        return
    if arm.tablet is None:
        raise DobotError("no tablet height: measure it and set DOBOT_TABLET_Z (docs/DOBOT.md)")
    for x, y in corners:
        for point in tap_waypoints(x, y, arm.tablet):
            arm.check(*point)


def _check_pause_log_collision(out_path: Path, pause_path: Path) -> None:
    """Reject a pause file (or its sidecar lock) that resolves to the same file as `--out`."""
    resolved_out = os.path.normcase(os.path.realpath(out_path))
    resolved_pause = os.path.normcase(os.path.realpath(pause_path))
    resolved_lock = os.path.normcase(os.path.realpath(lock_path(pause_path)))
    if resolved_out in (resolved_pause, resolved_lock):
        raise ValueError(
            f"pause file {pause_path} (or its lock) cannot be the same file as --out {out_path}"
        )


def _run_trial_with_retries(
    client: AppClient,
    frame: TabletFrame,
    corrector: Corrector,
    tapper: Tapper,
    log: TrialLog,
    timeout: float,
    *,
    max_retries: int,
    retry_delay_s: float,
    target_resolver: VLMTargetResolver | None,
    recover,
    on_retry,
    before_retry,
    dobot_retry_gate: DobotRetryGate | None = None,
    detect_delay_s: float = 0.0,
    detect_jitter_s: float = 0.0,
    expected_screen_px: tuple[float, float] | None = None,
) -> tuple:
    """Run one trial with retries, calling `before_retry()` after any recovery motion completes.

    Same rules as `run_app_trial_with_retries` (which this now just calls): a retry re-taps the
    SAME trial (no `/api/next` until the picture was tapped), an ArmPositionError or
    WorkspaceError is never retried, a DobotError at most once until a trial succeeds again
    (`dobot_retry_gate`), and a viewport change (`expected_screen_px`) ends the run.
    """
    return run_app_trial_with_retries(
        client,
        frame,
        corrector,
        tapper,
        log,
        timeout,
        max_retries=max_retries,
        retry_delay_s=retry_delay_s,
        target_resolver=target_resolver,
        recover=recover,
        on_retry=on_retry,
        dobot_retry_gate=dobot_retry_gate,
        detect_delay_s=detect_delay_s,
        detect_jitter_s=detect_jitter_s,
        before_retry=before_retry,
        expected_screen_px=expected_screen_px,
    )


def run(
    args: argparse.Namespace,
    client: AppClient,
    tapper: Tapper,
    tablet: SimTablet | None,
    frame: TabletFrame | None = None,
    inset_px: float | None = None,
    vlm_resolver: VLMTargetResolver | None = None,
    retry_delay_s: float = DEFAULT_RETRY_DELAY_S,
    stats: dict[str, int] | None = None,
    corrector: Corrector | None = None,
    pause: PauseControl | None = None,
    frame_path: Path | None = None,
) -> list[float]:
    """Calibrate if asked, then run the trials; returns the error (mm) of every trial.

    With `pause`, a pause request from the live chart is honoured between trials and before retry
    attempts (no motion); pause control is published once calibration finishes (if requested),
    reset when the trials start, and removed when they end, also on Ctrl+C or errors.
    """
    if pause is not None:
        _check_pause_log_collision(args.out, pause.path)
    pause_cm = (
        contextlib.nullcontext()
        if (pause is None or pause.active)
        else (pause.hold_lock() if args.calibrate else pause)
    )
    with pause_cm:
        if frame is None or inset_px is None:
            frame, inset_px = frame_guess(args.tapper)  # the guess: where the tablet is meant to be
        expected_screen_px: tuple[float, float] | None = None
        if args.calibrate:
            # The real tablet shows the calm calibration screen for the 4 corner taps (the
            # app's calibration mode records them the same way under it, app/API.md).
            app_url = getattr(client, "url", None)
            want_calm = tablet is None and isinstance(app_url, str)
            try:
                # Inside the try: Ctrl+C while the switch is waiting for the page still restores.
                if want_calm:
                    show_probe_screen(app_url)
                cal = run_calibration_via_app(client, tapper, frame, args.timeout, inset_px)
            finally:
                if want_calm:
                    try_set_screen("app", wait=2.0, server=app_url)
            frame = cal.frame
            expected_screen_px = cal.screen_px
            viewport_note = (
                f", viewport {cal.screen_px[0]:g}x{cal.screen_px[1]:g} px"
                if cal.screen_px is not None
                else ""
            )
            print(
                f"Calibrated the tablet frame from 4 corner taps "
                f"(id {cal.calibration_id}{viewport_note})."
            )
            if tablet is None:  # the real arm: keep the fit for the cameras (docs/CAMERAS.md)
                saved = frame.save() if frame_path is None else frame.save(frame_path)
                print(f"Saved it to {saved}")
            if corrector is not None and hasattr(corrector, "centre"):
                w, h = frame.size_px
                calibrated_centre = frame.to_mm((w / 2, h / 2))
                if not all(math.isfinite(v) for v in calibrated_centre):
                    raise ValueError(f"calibrated centre must be finite, got {calibrated_centre!r}")
                corrector.centre = (float(calibrated_centre[0]), float(calibrated_centre[1]))
        if pause is not None and not pause.published:
            pause.publish_running()
        if corrector is None:
            corrector = make_corrector(
                args.corrector,
                frame,
                jump_mm=args.jump_mm,
                max_correction_mm=args.max_correction_mm,
                max_outlier_mm=args.max_outlier_mm,
                weights=getattr(args, "weights", None),
            )
        max_retries = getattr(args, "tap_retries", 0)
        errors: list[float] = []
        last_id = None
        total_retries = 0
        check_pause = (
            (
                lambda: pause.wait_if_paused(
                    getattr(tapper, "arm", None), simulated=tablet is not None
                )
            )
            if pause is not None
            else None
        )
        timings: list[dict[str, float]] = []  # per trial, for the summary every 10 trials
        dobot_retry_gate = DobotRetryGate()  # one DobotError retry until a trial succeeds
        with TrialLog(args.out) as log:
            if isinstance(vlm_resolver, CameraTargetResolver):
                log.target_source = lambda: vlm_resolver.last_source  # CSV target_source
            for k in range(args.trials):
                if check_pause is not None:
                    check_pause()
                if tablet is not None and k == args.bump_at:
                    tablet.bump()
                    print("-- bump --")
                skipped_before = getattr(corrector, "skipped_outliers", 0)

                def _warn_retry(
                    attempt: int, limit: int, err: Exception, step: int = k + 1
                ) -> None:
                    print(
                        f"warning: step {step} transient {type(err).__name__} ({err}); "
                        f"retry {attempt}/{limit}: re-tapping the same trial"
                    )

                trial, error, retries_used = _run_trial_with_retries(
                    client,
                    frame,
                    corrector,
                    tapper,
                    log,
                    args.timeout,
                    max_retries=max_retries,
                    retry_delay_s=retry_delay_s,
                    target_resolver=vlm_resolver,
                    recover=getattr(tapper, "recover", None),
                    on_retry=_warn_retry,
                    before_retry=check_pause,
                    expected_screen_px=expected_screen_px,
                    dobot_retry_gate=dobot_retry_gate,
                    detect_delay_s=getattr(args, "detect_delay", 0.0) or 0.0,
                    detect_jitter_s=getattr(args, "detect_jitter", 0.0) or 0.0,
                )
                total_retries += retries_used
                expected_id = None if last_id is None else last_id + 1  # retries keep the id
                if expected_id is not None and trial.trial_id != expected_id:
                    print(
                        f"warning: trial ids jumped {last_id} -> {trial.trial_id}: is 'finger mode'"
                    )
                    print("         on in the page, or another client calling /api/next?")
                last_id = trial.trial_id
                errors.append(error)
                vlm_note = ""
                if (
                    isinstance(vlm_resolver, CameraTargetResolver)
                    and vlm_resolver.last_source == "app_fallback"
                ):
                    reason = (vlm_resolver.last_error or "").splitlines()[0][:140]
                    vlm_note = f"  [camera miss -> app target: {reason}]"
                elif isinstance(vlm_resolver, CameraTargetResolver) and vlm_resolver.last:
                    cam = vlm_resolver.last
                    gap = vlm_resolver.last_distance_mm
                    gap_str = "?" if gap is None else f"{gap:.1f} mm"
                    vlm_note = (
                        f"  [camera ({cam.point_norm[0]:.3f}, {cam.point_norm[1]:.3f}) "
                        f"vs app target {gap_str}, fit {cam.score:.2f}]"
                    )
                elif getattr(vlm_resolver, "last_resolution", None) is not None:
                    res = vlm_resolver.last_resolution
                    if res.used_vlm and res.prediction is not None:
                        tx, ty = res.target
                        tag = "cached" if res.cached else f"{res.prediction.latency_ms:.0f} ms"
                        vlm_note = f"  [vlm ({tx:.3f}, {ty:.3f}) {tag}]"
                    else:
                        reason = (res.fallback_reason or "unknown error").splitlines()[0][:140]
                        print(
                            f"warning: trial {trial.trial_id} VLM fallback "
                            f"({trial.object or 'unknown'}): {reason}; using app target"
                        )
                        vlm_note = "  [vlm fallback]"
                name = trial.object or ""
                print(f"trial {trial.trial_id:4d}  {name:<8} error {error:6.2f} mm{vlm_note}")
                timings.append(dict(getattr(log, "last_timing", None) or {}))
                if len(timings) % 10 == 0:
                    print(timing_summary(timings[-10:]))
                if getattr(corrector, "skipped_outliers", 0) > skipped_before:
                    print(
                        f"warning: trial {trial.trial_id} touch skipped as outlier "
                        f"(>{args.max_outlier_mm:g} mm); learning unchanged "
                        "(re-calibrate or raise --max-outlier-mm if the tablet moved)"
                    )
                if args.delay:
                    time.sleep(args.delay)
    if stats is not None:
        stats["retries"] = total_retries
    return errors


def summarize(
    errors: list[float],
    bump_at: int | None,
    *,
    vlm_resolver: VLMTargetResolver | None = None,
    retries: int = 0,
    tap_retries: int = 0,
) -> None:
    split = bump_at if bump_at is not None else len(errors)
    before, after = errors[:split], errors[split:]
    print(
        f"Mean error (mm): first 10 {mean(errors[:10]):.2f}, before bump {mean(before[-10:]):.2f}"
    )
    if after:
        print(f"  bump peak {max(after[:5]):.2f}, last 10 {mean(errors[-10:]):.2f}")
    if isinstance(vlm_resolver, CameraTargetResolver):
        print(vlm_resolver.summary())
    elif vlm_resolver is not None:
        lat_str = (
            f", mean latency {mean(vlm_resolver.latencies_ms):.1f} ms"
            if vlm_resolver.latencies_ms
            else ""
        )
        print(
            f"VLM targets: {vlm_resolver.vlm_used}/{vlm_resolver.total} used "
            f"({vlm_resolver.queries} queries, {vlm_resolver.cache_hits} cached, "
            f"{vlm_resolver.fallbacks} fallbacks{lat_str})"
        )
    if retries > 0 or tap_retries > 0:
        print(f"Transient tap retries: {retries} (limit {tap_retries}/trial)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tapper", choices=("sim", "dobot"), required=True)
    parser.add_argument(
        "--server", default=None, help="app URL (env APP_URL or 127.0.0.1:APP_PORT)"
    )
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument(
        "--corrector", choices=("map", "affine", "offset", "neural", "none"), default="map"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="path to .npz or .pt weights file (required for --corrector neural)",
    )
    parser.add_argument(
        "--jump-mm",
        type=float,
        default=2.0,
        help="bump-reset threshold in mm for affine/map correctors",
    )
    parser.add_argument(
        "--max-correction-mm",
        type=float,
        default=DEFAULT_MAX_CORRECTION_MM,
        help=(
            "clamp |command - target| to this many mm for map/affine/offset/neural (unused by none)"
        ),
    )
    parser.add_argument(
        "--max-outlier-mm",
        type=float,
        default=DEFAULT_MAX_OUTLIER_MM,
        help=(
            "ignore touches farther than this many mm from the command "
            "for map/affine/offset/neural (unused by none)"
        ),
    )
    parser.add_argument("--calibrate", action="store_true", help="4-corner frame fit first")
    parser.add_argument("--bump-at", type=int, help="sim only: knock the tablet before this trial")
    parser.add_argument("--seed", type=int, default=0, help="sim only")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds between trials")
    parser.add_argument(
        "--detect-delay",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "demo: after each new picture, wait this long with the arm still at hover before "
            "moving (simulated camera detection; demo value 3). Not part of the touch timeout. "
            "Default: env DEMO_DETECT_DELAY_S, else 0"
        ),
    )
    parser.add_argument(
        "--detect-jitter",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "demo: random +- jitter (uniform) on each --detect-delay wait, clamped at 0 "
            "(demo value 0.5). Default: env DEMO_DETECT_JITTER_S, else 0"
        ),
    )
    parser.add_argument("--timeout", type=float, default=30.0, help="seconds to wait for a touch")
    parser.add_argument(
        "--tap-retries",
        type=int,
        default=0,
        help=(
            "retries per trial, each re-tapping the same trial (never a new picture before a "
            "registered tap): a lost touch (no touch in time), or a "
            "DobotError on the local arm after it halts and lifts (default: 0; a workspace "
            "error or Ctrl+C is never retried)"
        ),
    )
    parser.add_argument(
        "--camera-targets",
        action="store_true",
        help=(
            "aim where the CAMERAS find the object (camera panel, GET only), not at the app's "
            "target; the app still scores the tap against its own target. If the object is not "
            "found on fresh frames of the same picture, the run stops (no fallback)"
        ),
    )
    parser.add_argument(
        "--camera-url",
        default=None,
        help=f"camera panel URL (default: CAMERA_VIEW_URL or {DEFAULT_CAMERA_VIEW_URL})",
    )
    parser.add_argument(
        "--camera-timeout",
        type=float,
        default=2.0,
        help="seconds of re-detecting on fresh frames before giving up (default: 2)",
    )
    parser.add_argument(
        "--camera-miss",
        choices=("stop", "fallback"),
        default="stop",
        help=(
            "when the cameras cannot find the object: stop the run (default), or tap the app's "
            "target for that trial, labelled [camera miss -> app target] and "
            "target_source=app_fallback in the CSV"
        ),
    )
    parser.add_argument(
        "--vlm",
        action="store_true",
        help="predict object grab points via VLMGrabClient (falls back to app target on error)",
    )
    parser.add_argument(
        "--vlm-url",
        default=None,
        help="VLM server URL, implies --vlm (default: VLM_URL or http://127.0.0.1:<VLM_PORT|8090>)",
    )
    parser.add_argument(
        "--vlm-timeout",
        type=float,
        default=DEFAULT_VLM_TIMEOUT_S,
        help=f"HTTP timeout in seconds for VLM requests (default: {DEFAULT_VLM_TIMEOUT_S})",
    )
    parser.add_argument(
        "--vlm-no-cache",
        action="store_true",
        help="query the VLM on every trial instead of caching per object",
    )
    parser.add_argument(
        "--level-file",
        type=Path,
        default=None,
        help="dobot: tablet_level.json from tablet_probe.py (tilted z plane + probed centre)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_LOG)
    parser.add_argument(
        "--pause-file",
        type=Path,
        default=None,
        help="pause state shared with the live chart's Pause button (default: next to --out)",
    )
    parser.add_argument(
        "--no-pause-control", action="store_true", help="ignore the live chart's Pause button"
    )
    parser.add_argument(
        "--no-pencil-check",
        action="store_true",
        help="dobot: skip the first tap at the screen centre that checks the stylus registers",
    )
    parser.add_argument("--yes", action="store_true", help="dobot: I checked, move the arm")
    args = parser.parse_args(argv)
    if args.trials < 1:
        parser.error("--trials must be >= 1")
    if not math.isfinite(args.delay) or args.delay < 0:
        parser.error("--delay must be a finite number >= 0")
    for flag, value in (
        ("--jump-mm", args.jump_mm),
        ("--max-correction-mm", args.max_correction_mm),
        ("--max-outlier-mm", args.max_outlier_mm),
        ("--timeout", args.timeout),
        ("--vlm-timeout", args.vlm_timeout),
    ):
        if not math.isfinite(value) or value <= 0:
            parser.error(f"{flag} must be a finite number > 0")
    if args.tap_retries < 0:
        parser.error("--tap-retries must be >= 0")
    for attr, flag, env in (
        ("detect_delay", "--detect-delay", "DEMO_DETECT_DELAY_S"),
        ("detect_jitter", "--detect-jitter", "DEMO_DETECT_JITTER_S"),
    ):
        if getattr(args, attr) is None:
            env_value = config.get(env)
            try:
                setattr(args, attr, float(env_value) if env_value is not None else 0.0)
            except ValueError:
                parser.error(f"{env} must be a number of seconds, got {env_value!r}")
        if not math.isfinite(getattr(args, attr)) or getattr(args, attr) < 0:
            parser.error(f"{flag} must be a finite number >= 0")
    if args.corrector == "neural" and args.weights is None:
        parser.error("--weights is required when --corrector neural is used")
    if args.weights is not None and args.corrector != "neural":
        parser.error("--weights is only valid with --corrector neural")
    if args.tapper == "dobot" and args.bump_at is not None:
        parser.error("--bump-at is for --tapper sim (bump the real table by hand)")
    if args.tapper == "sim" and args.level_file is not None:
        parser.error("--level-file is for --tapper dobot")
    if args.bump_at is not None and not 0 < args.bump_at < args.trials:
        parser.error("--bump-at must be between 1 and --trials - 1")
    if args.tapper == "dobot" and not args.yes:
        print(DOBOT_WARNING)
        print("Not moving: re-run with --yes.")
        return 2

    pause_path: Path | None = None
    if not args.no_pause_control:
        pause_path = args.pause_file or default_path(args.out)
        try:
            _check_pause_log_collision(args.out, pause_path)
        except ValueError as error:
            print(f"Bad pause file settings: {error}")
            return 1

    if args.out.resolve() != DEFAULT_LOG.resolve() and args.out.exists():
        print(
            f"Refusing: trial CSV already exists and will not be overwritten: {args.out} "
            "(re-run morning_setup.py --plan-data-run or pass a fresh --out path)"
        )
        return 1

    args.vlm = args.vlm or args.vlm_url is not None
    if args.camera_targets and args.vlm:
        parser.error("--camera-targets and --vlm both choose the target: pick one")
    if not math.isfinite(args.camera_timeout) or args.camera_timeout <= 0:
        parser.error("--camera-timeout must be a finite number > 0")
    vlm_client: VLMGrabClient | None = None
    if args.vlm:
        try:
            vlm_client = VLMGrabClient(url=args.vlm_url, timeout_s=args.vlm_timeout)
        except ValueError as error:
            print(f"Bad VLM settings: {error}")
            return 1

    level_tablet: TabletSetup | None = None
    if args.level_file is not None:
        try:
            level_tablet = TabletSetup.from_level_file(args.level_file)
        except (OSError, ValueError) as error:
            print(f"Bad level file: {error}")
            return 1

    try:
        centre_mm = level_tablet.centre_mm if level_tablet is not None else None
        frame, inset_px = frame_guess(args.tapper, centre_mm=centre_mm)
        if args.calibrate:
            frame.corners_px(inset_px)
    except ValueError as error:
        print(f"Bad tablet frame settings: {error}")
        return 1

    preloaded_corrector: Corrector | None = None
    if args.corrector == "neural":
        try:
            preloaded_corrector = make_corrector(
                args.corrector,
                frame,
                jump_mm=args.jump_mm,
                max_correction_mm=args.max_correction_mm,
                max_outlier_mm=args.max_outlier_mm,
                weights=args.weights,
            )
        except (FileNotFoundError, ImportError, RuntimeError, ValueError) as error:
            print(f"Bad neural weights: {error}")
            return 1

    try:
        server_url = (
            validate_http_url("--server", args.server) if args.server is not None else default_url()
        )
        client = AppClient(server_url)
    except ValueError as error:
        print(f"Bad server URL: {error}")
        return 1
    try:
        client.current()  # fail fast, before anything moves
    except AppError as error:
        print(error)
        return 1
    print(f"Tablet app at {client.url}; logging to {args.out}")
    if args.detect_delay > 0 or args.detect_jitter > 0:
        spread = f" ± {args.detect_jitter:.1f}" if args.detect_jitter > 0 else ""
        print(
            f"Detect delay: {args.detect_delay:.1f}{spread} s per target "
            "(simulated camera detection)"
        )

    if level_tablet is not None:
        centre_str = (
            f"({level_tablet.centre_mm[0]:.1f}, {level_tablet.centre_mm[1]:.1f}) mm"
            if level_tablet.centre_mm is not None
            else "default"
        )
        print(
            f"Tablet level from {args.level_file}: centre={centre_str}, "
            f"surface_z={level_tablet.surface_z:.2f} mm, tilt={level_tablet.tilt_deg:.2f} deg, "
            f"press={level_tablet.press_mm:g} mm"
        )

    vlm_resolver: VLMTargetResolver | CameraTargetResolver | None = None
    if args.camera_targets:
        if CAMERA_IMPORT_ERROR is not None:
            print(f"Refusing --camera-targets: OpenCV is not installed ({CAMERA_IMPORT_ERROR})")
            return 1
        camera_url = args.camera_url or config.get("CAMERA_VIEW_URL") or DEFAULT_CAMERA_VIEW_URL
        # New pictures reach the cameras after ~0.4-0.6 s and exposure settles by ~1.6 s: look
        # from 1.5 s after the trial on (the detect delay, if any, already covers part of it).
        settle = max(0.0, 1.5 - (getattr(args, "detect_delay", 0.0) or 0.0))
        vlm_resolver = CameraTargetResolver(
            CameraTargetClient(camera_url),
            settle_s=settle,
            timeout_s=args.camera_timeout,
            on_miss=args.camera_miss,
        )
        try:
            vlm_resolver.start()  # poses read fresh from the panel now, never from a file
        except (OSError, ValueError, CameraTargetMiss) as error:
            print(f"Refusing --camera-targets: camera panel at {camera_url}: {error}")
            return 1
        print(f"Camera targets from {camera_url} (the arm aims at the camera point)")
    elif vlm_client is not None:
        vlm_resolver = VLMTargetResolver(
            vlm_client,
            app_url=client.url,
            cache=not args.vlm_no_cache,
            require_aspect=args.tapper == "dobot",
        )
        try:
            health = vlm_client.health()
            cache_state = "off" if args.vlm_no_cache else "on"
            print(
                f"VLM grab-point server at {vlm_client.url} "
                f"(backend={health.get('backend', '?')}, model={health.get('model', '?')}, "
                f"cache={cache_state})"
            )
        except VLMError as error:
            print(
                f"warning: VLM server at {vlm_client.url} unreachable ({error}); "
                "will retry per trial and fall back to app targets."
            )

    run_stats: dict[str, int] = {}
    pause: PauseControl | None = None
    if pause_path is not None:
        pause = PauseControl(pause_path)
        print(f"Pause for Bump: the live chart's button pauses between trials ({pause.path})")
    try:
        if args.tapper == "sim":
            tablet = SimTablet(seed=args.seed)
            errors = run(
                args,
                client,
                SimTapper(client, tablet),
                tablet,
                frame=frame,
                inset_px=inset_px,
                vlm_resolver=vlm_resolver,
                stats=run_stats,
                corrector=preloaded_corrector,
                pause=pause,
            )
        else:
            try:
                arm = open_dobot(tablet=level_tablet)
                if args.calibrate:
                    check_calibration_plan(frame, inset_px, arm)
            except (DobotError, RuntimeError, ValueError) as error:
                print(f"Refusing: {error}")
                return 1
            # Acquire exclusive pause ownership before opening the arm (leaving arm stops it).
            # When calibrating, defer publishing RUNNING until calibration finishes so the chart
            # does not offer Pause while calibration taps cannot be paused.
            pause_cm = (
                contextlib.nullcontext()
                if pause is None
                else (pause.hold_lock() if args.calibrate else pause)
            )
            with pause_cm, arm:
                if not args.no_pencil_check:
                    pencil_check(client, DobotTapper(arm), frame)
                errors = run(
                    args,
                    client,
                    DobotTapper(arm),
                    None,
                    frame=frame,
                    inset_px=inset_px,
                    vlm_resolver=vlm_resolver,
                    stats=run_stats,
                    corrector=preloaded_corrector,
                    pause=pause,
                )
    except KeyboardInterrupt:
        print("Stopped (Ctrl+C).")
        return 130
    except (
        AppError,
        DobotError,
        FileExistsError,
        PauseLockError,
        PencilCheckFailed,
        TimeoutError,
        ValueError,
        WorkspaceError,
        CameraTargetMiss,
    ) as error:
        print(f"Stopped: {error}")
        if isinstance(vlm_resolver, CameraTargetResolver):
            print(vlm_resolver.summary())
        return 1
    summarize(
        errors,
        args.bump_at,
        vlm_resolver=vlm_resolver,
        retries=run_stats.get("retries", 0),
        tap_retries=args.tap_retries,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

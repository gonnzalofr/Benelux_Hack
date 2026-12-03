"""Overnight sweep of the rendered virtual bench (src/benelux_hack/virtual_bench.py).

Runs scenario after scenario until --hours is up: each run calibrates both cameras on rendered
board views, then places objects, locates them by stereo, taps them through the correction loop
and bumps the tablet every N trials. See docs/OVERNIGHT_SIM.md.

    python scripts/overnight_sim.py --hours 8 --trials-per-run 80
    MUJOCO_GL=egl python scripts/overnight_sim.py --hours 10 --upload gs://BUCKET/overnight
    python scripts/overnight_sim.py --hours 1 --from-csv results/trials.csv   # real error model

Writes <out>/runs/run_NNNN_<scenario>.csv (one row per trial), <out>/summary.csv (one row per
run, flushed after each), <out>/overnight.log, and camera snapshots of the first run of each
scenario in <out>/frames/. A run that fails is logged and the sweep goes on.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benelux_hack import virtual_bench as vb  # noqa: E402
from benelux_hack.bench_sim import SimTablet  # noqa: E402

PRESETS: dict[str, dict] = {
    "baseline": {},
    "noisy": {"pixel_noise": 6.0},
    "blurry": {"blur_px": 1.2},
    "dim": {"light": 0.15, "ambient": 0.1, "screen_brightness": 0.5},
    "glare": {"light": 1.0, "specular": 1.0, "light_dir": (-0.8, 0.1, -0.5)},
    "mount": {"cam_mount_mm": 15.0, "cam_mount_deg": 2.0},
    "big_bump": {"bump_mm": 10.0, "bump_deg": 3.0},
    "tall_objects": {"object_height_mm": 60.0},
    "no_reframe": {"reframe_on_bump": False},
    "random": {},  # everything drawn at random below
}


def random_overrides(rng: np.random.Generator) -> dict:
    d = rng.normal(size=3)
    d[2] = -abs(d[2]) - 0.3
    return {
        "pixel_noise": float(rng.uniform(0.0, 6.0)),
        "blur_px": float(rng.uniform(0.0, 1.5)),
        "light": float(rng.uniform(0.1, 1.0)),
        "light_dir": tuple(float(x) for x in d),
        "ambient": float(rng.uniform(0.05, 0.4)),
        "specular": float(rng.uniform(0.0, 1.0)),
        "screen_brightness": float(rng.uniform(0.4, 1.0)),
        "cam_mount_mm": float(rng.uniform(0.0, 20.0)),
        "cam_mount_deg": float(rng.uniform(0.0, 3.0)),
        "object_height_mm": float(rng.uniform(10.0, 60.0)),
        "bump_mm": float(rng.uniform(1.0, 10.0)),
        "bump_deg": float(rng.uniform(0.0, 3.0)),
        "reframe_on_bump": bool(rng.random() < 0.5),
    }


SUMMARY_FIELDS = [
    "run",
    "scenario",
    "seed",
    "status",
    "error_model",
    "trials",
    "locate_fail",
    "missed",
    "locate_mean_mm",
    "locate_p95_mm",
    "tap_first5_mm",
    "tap_settled_mm",
    "end_to_end_settled_mm",
    "bumps",
    "bump_peak_mm",
    "recover_mm",
    "recovery_taps",
    "recovered_all",
    "seconds",
    "seconds_per_trial",
    *(
        f"cam{i}_{k}"
        for i in (0, 1)
        for k in (
            "rms_px",
            "f_err_pct",
            "c_err_px",
            "pose_rms_px",
            "centre_err_mm",
            "rot_err_deg",
        )
    ),
    *(f.name for f in dataclasses.fields(vb.Scenario) if f.name != "name"),
    "error",
]


class Uploader:
    """Copies the results folder to gs:// after each run. Uses the machine's own credentials."""

    def __init__(self, dest: str | None, log) -> None:
        self.dest, self.log = dest, log
        self.gsutil = shutil.which("gsutil")
        self.client = None
        if dest and not self.gsutil:
            try:
                from google.cloud import storage  # type: ignore

                self.client = storage.Client()
            except Exception as e:  # noqa: BLE001
                log(f"upload disabled: no gsutil and no google-cloud-storage ({e})")
                self.dest = None

    def __call__(self, out: Path) -> None:
        if not self.dest:
            return
        try:
            if self.gsutil:
                subprocess.run(
                    [self.gsutil, "-m", "-q", "cp", "-r", str(out), self.dest.rstrip("/") + "/"],
                    check=True,
                    timeout=600,
                )
            else:
                bucket_name, _, prefix = self.dest.removeprefix("gs://").partition("/")
                bucket = self.client.bucket(bucket_name)
                for f in out.rglob("*"):
                    if f.is_file():
                        name = "/".join(
                            p for p in (prefix, out.name, *f.relative_to(out).parts) if p
                        )
                        bucket.blob(name).upload_from_filename(str(f))
        except Exception as e:  # noqa: BLE001
            self.log(f"upload failed (continuing): {e}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--trials-per-run", type=int, default=80)
    ap.add_argument("--out", type=Path, default=Path("results/overnight"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-runs", type=int, default=0, help="stop after this many runs (0: none)")
    ap.add_argument("--scenarios", default=",".join(PRESETS), help="comma list, cycled in order")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--supersample", type=int, default=2)
    ap.add_argument("--bump-every", type=int, default=20)
    ap.add_argument("--upload", help="gs://BUCKET/prefix: copy results after every run")
    ap.add_argument(
        "--from-csv",
        type=Path,
        help="fit the tap error model from a real trials.csv (needs benelux_hack.bench_fit)",
    )
    args = ap.parse_args()

    names = [n.strip() for n in args.scenarios.split(",") if n.strip()]
    unknown = [n for n in names if n not in PRESETS]
    if unknown:
        ap.error(f"unknown scenarios {unknown}; choose from {list(PRESETS)}")

    fitted = None  # bench_fit.SimConfig fitted from a real trials.csv
    error_model_name = "default model"
    if args.from_csv:
        try:
            from benelux_hack.bench_fit import fit_sim_tablet
        except ImportError:
            ap.error("--from-csv needs benelux_hack.bench_fit (PR #34), not on this branch yet")
        try:
            fitted, _ = fit_sim_tablet(args.from_csv)
        except (OSError, ValueError) as e:
            ap.error(f"cannot fit an error model from {args.from_csv}: {e}")
        error_model_name = f"fitted from {args.from_csv.as_posix()}"

    out: Path = args.out
    (out / "runs").mkdir(parents=True, exist_ok=True)
    log_file = (out / "overnight.log").open("a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    summary_path = out / "summary.csv"
    new_file = not summary_path.exists()
    summary_file = summary_path.open("a", newline="", encoding="utf-8")
    summary = csv.DictWriter(summary_file, SUMMARY_FIELDS, restval="", extrasaction="ignore")
    if new_file:
        summary.writeheader()
        summary_file.flush()
    upload = Uploader(args.upload, log)

    log(f"start: {args.hours} h, {args.trials_per_run} trials/run, error model: {error_model_name}")
    if fitted is not None:
        log(f"fitted error model: {fitted.to_dict()}")
    deadline = time.monotonic() + args.hours * 3600
    rng = np.random.default_rng(args.seed)
    seen: set[str] = set()
    run_id = 0
    try:
        while time.monotonic() < deadline and (not args.max_runs or run_id < args.max_runs):
            name = names[run_id % len(names)]
            seed = args.seed * 100_000 + run_id
            overrides = random_overrides(rng) if name == "random" else dict(PRESETS[name])
            sc = vb.Scenario(
                name=name,
                width=args.width,
                height=args.height,
                supersample=args.supersample,
                bump_every=args.bump_every,
                **overrides,
            )
            row: dict = {"run": run_id, "scenario": name, "seed": seed}
            row["error_model"] = error_model_name
            row.update({k: v for k, v in sc.to_dict().items() if k != "name"})
            try:
                if fitted is not None:
                    tablet = fitted.to_tablet(seed=seed)
                    jump_mm = float(fitted.to_dict().get("recommended_jump_mm", 2.0))
                else:
                    tablet, jump_mm = SimTablet(seed=seed), 2.0
                res = vb.run(
                    sc,
                    args.trials_per_run,
                    out / "runs" / f"run_{run_id:04d}_{name}.csv",
                    seed=seed,
                    error_model=vb.sim_tablet_error(tablet),
                    jump_mm=jump_mm,
                    snapshot_dir=None if name in seen else out / "frames" / name,
                )
                seen.add(name)
                recover_mm = max(1.0, 2 * fitted.noise_mm) if fitted is not None else 1.0
                s = vb.summarize(res, sc.bump_every, recover_mm)
                s["recover_mm"] = recover_mm
                row.update(s, status="ok")
                log(
                    f"run {run_id} {name}: locate {s['locate_mean_mm']:.2f} mm "
                    f"(p95 {s['locate_p95_mm']:.2f}), tap first5 {s['tap_first5_mm']:.2f} -> "
                    f"settled {s['tap_settled_mm']:.2f} mm, bump peak {s['bump_peak_mm']:.2f}, "
                    f"recovery {s['recovery_taps']} taps, {s['seconds_per_trial']:.2f} s/trial"
                )
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001 - one bad run must not end the sweep
                row.update(status="error", error=f"{type(e).__name__}: {e}")
                log(f"run {run_id} {name} FAILED: {e}\n{traceback.format_exc()}")
            summary.writerow({k: _fmt(v) for k, v in row.items()})
            summary_file.flush()
            upload(out)
            run_id += 1
    except KeyboardInterrupt:
        log("interrupted")
    finally:
        log(f"done: {run_id} runs")
        summary_file.close()
        log_file.close()
    return 0


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, tuple):
        return " ".join(f"{x:.3g}" for x in v)
    return v


if __name__ == "__main__":
    raise SystemExit(main())

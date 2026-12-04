"""Measure the camera target finder on a captured set (offline, no hardware).

The set (results/camtarget_set by default) holds scene.json (GET /api/scene of the camera panel),
and per trial tNN.json (the app's trial: object, target = ground truth) plus tNN_cam0.jpg /
tNN_cam1.jpg (the panel's /cam/0.jpg and /cam/1.jpg previews). The locator only gets the images,
the poses and the object name; the trial's target is used for scoring only.

A ring set (the plain page: trials with object "target" and no image, e.g.
results/camtarget_ring) is evaluated in ring mode automatically, per trial: the tap point is the
ring centre, and the table shows the fitted diameter and how far apart the two cameras' own
centres are.

    PYTHONPATH=src .venv/Scripts/python.exe scripts/camera_target_eval.py
    ... --outline      # correct the pose homography with the screen outline (old poses)
    ... --cams 1       # only /cam/1
    ... --set results/camtarget_ring   # a ring capture set
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from benelux_hack.camera_target import (  # noqa: E402
    RING_OBJECT,
    SHAPES,
    TargetLocator,
    debug_image,
    views_from_scene,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", type=Path, default=REPO_ROOT / "results" / "camtarget_set")
    parser.add_argument(
        "--poses-from", type=Path, default=None, help="scene.json whose camera poses to use"
    )
    parser.add_argument("--outline", action="store_true", help="apply the outline correction")
    parser.add_argument("--cams", default="", help="comma list of camera indices (default all)")
    parser.add_argument("--debug-all", action="store_true", help="debug image for every trial")
    args = parser.parse_args(argv)

    scene = json.loads((args.set / "scene.json").read_text(encoding="utf-8"))
    if args.poses_from is not None:
        # Same cameras, better poses (e.g. re-locked later): take R, t by camera name.
        other = json.loads(args.poses_from.read_text(encoding="utf-8"))
        poses = {c["name"]: c["pose"] for c in other["cameras"] if c.get("pose")}
        for cam in scene["cameras"]:
            if cam["name"] in poses:
                cam["pose"] = poses[cam["name"]]
    W, H = scene["screen_mm"]
    locator = TargetLocator((W, H), refine_outline=args.outline)
    keep = {int(c) for c in args.cams.split(",") if c.strip()}
    debug_dir = args.set / "debug"
    debug_dir.mkdir(exist_ok=True)

    errors, times, misses = [], [], 0
    trials = sorted(args.set.glob("t[0-9][0-9].json"))
    print(
        f"{'trial':6} {'object':6} {'bg':9} {'err mm':>7} {'angle':>13} {'score':>5} "
        f"{'IoU':>5} {'cams':>11} {'ms':>6}  outline"
    )
    for k, path in enumerate(trials):
        trial = json.loads(path.read_text(encoding="utf-8"))
        stem = path.stem
        images = []
        for i in range(len(scene.get("camera_order", []))):
            img = cv2.imread(str(args.set / f"{stem}_cam{i}.jpg"))
            images.append(img if (not keep or i in keep) else None)
        views = views_from_scene(scene, images)
        name = trial.get("object")
        if name == RING_OBJECT or (not trial.get("image") and name not in SHAPES):
            name = RING_OBJECT  # the plain page: same rule as CameraTargetResolver
        res = locator.locate(views, name, debug=True)
        true_mm = (trial["target"]["x"] * W, trial["target"]["y"] * H)
        times.append(res.ms)
        if res.point_mm is None:
            misses += 1
            print(f"{stem:6} {str(trial.get('object')):6} miss: {res.message}")
            continue
        err = float(np.hypot(res.point_mm[0] - true_mm[0], res.point_mm[1] - true_mm[1]))
        if res.ok:
            errors.append(err)
        else:
            misses += 1
        cams = ",".join(f"{s:.2f}" for s in res.camera_scores)
        refused = "" if res.ok else "  REFUSED: " + res.message
        if name == RING_OBJECT:
            pts = [p for p in res.camera_points_mm if p is not None]
            per_cam = " ".join(
                f"cam{i} {np.hypot(p[0] - true_mm[0], p[1] - true_mm[1]):.2f}"
                for i, p in enumerate(res.camera_points_mm)
                if p is not None
            )
            print(
                f"{stem:6} {'ring':6} {'-':9} {err:7.2f} "
                f"{'d ' + format(res.diameter_mm or 0, '.1f'):>13} {res.score:5.2f} "
                f"{res.iou:5.2f} {cams:>11} {res.ms:6.0f}  "
                f"spread {res.debug.get('spread_mm', float('nan')):.2f} ({per_cam}; "
                f"{len(pts)} cams){refused}"
            )
        else:
            da = (res.angle_deg - trial["angle"] + 180) % 360 - 180
            outline = "; ".join(
                f"{n[-4:]}:{'ok' if r else 'raw'}" for n, r, _ in res.debug["outline"]
            )
            print(
                f"{stem:6} {trial['object']:6} {trial['scene']['bg']:9} {err:7.2f} "
                f"{res.angle_deg:6.1f}({da:+5.1f}) {res.score:5.2f} {res.iou:5.2f} {cams:>11} "
                f"{res.ms:6.0f}  {outline}{refused}"
            )
        if args.debug_all or k < 3:
            cv2.imwrite(str(debug_dir / f"{stem}_debug.jpg"), debug_image(res, (W, H), true_mm))
    if errors:
        e = np.array(errors)
        print(
            f"\n{len(e)}/{len(trials)} found, {misses} refused/missed. "
            f"error mean {e.mean():.2f} mm, median {np.median(e):.2f} mm, max {e.max():.2f} mm"
        )
    # The first call builds the template cache; report the warm time as well.
    t = np.array(times)
    print(
        f"time per detection: first {t[0]:.0f} ms, then mean {t[1:].mean():.0f} ms "
        f"(max {t[1:].max():.0f} ms)"
        if len(t) > 1
        else f"time {t[0]:.0f} ms"
    )
    print(f"debug images in {debug_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

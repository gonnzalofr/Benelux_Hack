"""Compare layouts of two Logitech C920 cameras for locating objects in the Dobot's workspace.

Frame: Dobot base at the origin, metres, x forward, y left, z up (table at z = 0).
For every layout: project workspace points into each camera, add detection noise and a residual
calibration error, reconstruct the 3D point, and measure the error. Also: field-of-view coverage,
mm per pixel, and how often the arm blocks a camera while it is over the target.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

# Logitech C920 at 1920 x 1080: 78 deg diagonal FOV -> ~70.4 deg horizontal.
W, H = 1920, 1080
HFOV = np.radians(70.42)
F = (W / 2) / np.tan(HFOV / 2)  # focal length in pixels, ~1360
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])

PIXEL_NOISE = 0.5  # px, detector centroid jitter
CAL_ROT_DEG = 0.2  # residual extrinsic rotation error after calibration (per axis, 1 sigma)
CAL_POS_M = 0.001  # residual extrinsic position error (per axis, 1 sigma)
TRIALS = 150

# Workspace: the Dobot's tapping area (driver's box: x 150-300 mm, |y| <= 150 mm), objects up to
# 6 cm tall.
XS = np.linspace(0.15, 0.30, 7)
YS = np.linspace(-0.15, 0.15, 9)
ZS = [0.0, 0.03, 0.06]
CENTRE = np.array([0.225, 0.0, 0.0])


def look_at(position, target, up=(0, 0, 1)):
    """Camera pose: rotation world->camera (OpenCV: z forward, x right, y down) and position."""
    position, target = np.asarray(position, float), np.asarray(target, float)
    z = target - position
    z /= np.linalg.norm(z)
    up = np.asarray(up, float)
    if abs(np.dot(z, up)) > 0.99:  # looking straight down: pick a different up
        up = np.array([1.0, 0, 0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z]), position


@dataclass
class Camera:
    R: np.ndarray  # world -> camera
    t: np.ndarray  # camera position in world

    def project(self, p):
        pc = self.R @ (p - self.t)
        if pc[2] <= 0:
            return None
        uv = K @ (pc / pc[2])
        return uv[:2]

    def P(self):
        return K @ np.hstack([self.R, -(self.R @ self.t)[:, None]])

    def perturbed(self, rng):
        a = np.radians(CAL_ROT_DEG) * rng.standard_normal(3)
        ax, ay, az = a
        rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
        ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
        rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
        return Camera(rx @ ry @ rz @ self.R, self.t + CAL_POS_M * rng.standard_normal(3))


def cam(position, target=CENTRE):
    return Camera(*look_at(position, target))


def in_view(c, p):
    uv = c.project(p)
    return uv is not None and 0 <= uv[0] < W and 0 <= uv[1] < H


def seg_dist(p, q, a, b):
    """Shortest distance between segments pq and ab."""
    d1, d2, r = q - p, b - a, p - a
    aa, ee, f = d1 @ d1, d2 @ d2, d2 @ r
    c, bb = d1 @ r, d1 @ d2
    den = aa * ee - bb * bb
    s = np.clip((bb * f - c * ee) / den, 0, 1) if den > 1e-12 else 0.0
    t = np.clip((bb * s + f) / ee, 0, 1)
    s = np.clip((bb * t - c) / aa, 0, 1)
    return np.linalg.norm((p + d1 * s) - (a + d2 * t))


WORK_AT = np.array([0.24, 0.06, 0.0])  # where the arm is working while the cameras watch


def arm_blocks(c, p, work=WORK_AT):
    """Is point p hidden from camera c while the Dobot hovers 2 cm over `work`?

    Arm as capsules: shoulder -> elbow -> wrist above `work`, then the stylus down.
    """
    shoulder = np.array([0.0, 0.0, 0.14])
    elbow = np.array([0.5 * work[0], 0.5 * work[1], 0.22])
    above = work + np.array([0.0, 0.0, 0.10])
    tip = work + np.array([0.0, 0.0, 0.02])
    end = p + (c.t - p) * 0.01  # stop just short of the point itself
    parts = [(shoulder, elbow, 0.035), (elbow, above, 0.03), (above, tip, 0.012)]
    return any(seg_dist(c.t, end, a, b) < rad for a, b, rad in parts)


def triangulate(cams, uvs):
    rows = []
    for c, (u, v) in zip(cams, uvs, strict=True):
        P = c.P()
        rows += [u * P[2] - P[0], v * P[2] - P[1]]
    _, _, vt = np.linalg.svd(np.array(rows))
    X = vt[-1]
    return X[:3] / X[3]


def ray_to_plane(c, uv, z=0.0):
    d = c.R.T @ np.linalg.solve(K, np.array([uv[0], uv[1], 1.0]))
    s = (z - c.t[2]) / d[2]
    return c.t + s * d


def evaluate(name, cams, mono=False, seed=0):
    rng = np.random.default_rng(seed)
    errors, z_errors, covered, blocked, checked, total = [], [], 0, 0, 0, 0
    for x in XS:
        for y in YS:
            for z in ZS:
                p = np.array([x, y, z])
                total += 1
                if not all(in_view(c, p) for c in cams):
                    continue
                covered += 1
                if np.linalg.norm(p[:2] - WORK_AT[:2]) > 0.04:  # other points than the arm's own
                    checked += 1
                    blocked += any(arm_blocks(c, p) for c in cams)
                for _ in range(TRIALS):
                    true = [c.perturbed(rng) for c in cams]  # where the cameras really are
                    uvs = [t.project(p) + PIXEL_NOISE * rng.standard_normal(2) for t in true]
                    if mono:  # one camera, object assumed to lie on the table (z = 0)
                        est = ray_to_plane(cams[0], uvs[0])
                    else:
                        est = triangulate(cams, uvs)
                    errors.append(np.linalg.norm(est - p) * 1000)
                    z_errors.append(abs(est[2] - p[2]) * 1000)
    c0 = cams[0]
    mm_per_px = np.linalg.norm(c0.t - CENTRE) / F * 1000
    e = np.array(errors) if errors else np.array([np.nan])
    return {
        "setup": name,
        "coverage %": 100 * covered / total,
        "mean mm": float(np.mean(e)),
        "p95 mm": float(np.percentile(e, 95)),
        "height err mm": float(np.mean(z_errors)) if z_errors else np.nan,
        "arm blocks %": 100 * blocked / max(checked, 1),
        "mm/px": mm_per_px,
    }


SETUPS = {
    "A  1 cam overhead (table plane only)": ([cam((0.225, 0.0, 0.60))], True),
    "B  stereo overhead, 15 cm apart": (
        [cam((0.225, 0.075, 0.60), (0.225, 0.0, 0.0)), cam((0.225, -0.075, 0.60))],
        False,
    ),
    "C  stereo in front, 40 cm apart, 45 deg": (
        [cam((0.60, 0.20, 0.40)), cam((0.60, -0.20, 0.40))],
        False,
    ),
    "D  overhead + side (90 deg)": (
        [cam((0.225, 0.0, 0.60)), cam((0.225, 0.55, 0.30))],
        False,
    ),
    "E  left + right, opposite sides": (
        [cam((0.225, 0.50, 0.40)), cam((0.225, -0.50, 0.40))],
        False,
    ),
}


def main():
    rows = [evaluate(name, cams, mono) for name, (cams, mono) in SETUPS.items()]
    keys = list(rows[0])
    print(f"{keys[0]:<42}" + "".join(f"{k:>15}" for k in keys[1:]))
    for r in rows:
        print(f"{r['setup']:<42}" + "".join(f"{r[k]:>15.2f}" for k in keys[1:]))
    if len(sys.argv) > 1:
        plot(rows, sys.argv[1])


def plot(rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 9), facecolor="#0b0f14")
    names = list(SETUPS)
    colours = ["#5ab0ff", "#ffc857", "#3ddc97", "#ff6b6b", "#c792ea"]
    # Left: the layouts from above and from the side.
    for k, (view, title) in enumerate(
        [((0, 1), "Top view (x forward, y left)"), ((0, 2), "Side view (x forward, z up)")]
    ):
        ax = fig.add_subplot(2, 2, 1 + 2 * k, facecolor="#121821")
        ax.add_patch(
            plt.Rectangle(
                (0.15, -0.15) if view == (0, 1) else (0.15, 0),
                0.15,
                0.30 if view == (0, 1) else 0.06,
                color="#233041",
            )
        )
        ax.plot(0, 0, "s", color="#e8eef5", ms=12)
        ax.annotate("Dobot", (0, 0), (8, 8), textcoords="offset points", color="#e8eef5")
        for name, colour in zip(names, colours, strict=True):
            for c in SETUPS[name][0]:
                a, b = c.t[view[0]], c.t[view[1]]
                d = c.R[2]
                ax.plot(a, b, "o", color=colour, ms=9)
                ax.arrow(
                    a,
                    b,
                    0.08 * d[view[0]],
                    0.08 * d[view[1]],
                    color=colour,
                    head_width=0.015,
                    length_includes_head=True,
                )
            ax.plot([], [], "o", color=colour, label=name.split("  ")[1][:34])
        ax.set_title(title, color="#e8eef5")
        ax.set_aspect("equal")
        ax.tick_params(colors="#8a98a8")
        for s in ax.spines.values():
            s.set_color("#233041")
        if k == 0:
            ax.legend(fontsize=8, facecolor="#121821", labelcolor="#e8eef5", loc="lower left")
    # Right: the metrics.
    labels = [r["setup"].split("  ")[0] for r in rows]
    for k, (key, title) in enumerate(
        [
            ("p95 mm", "Position error, 95th percentile (mm, lower is better)"),
            ("arm blocks %", "Table points hidden while the arm works at one spot (%)"),
        ]
    ):
        ax = fig.add_subplot(2, 2, 2 + 2 * k, facecolor="#121821")
        vals = [r[key] for r in rows]
        bars = ax.bar(labels, vals, color=colours)
        for b, v in zip(bars, vals, strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                color="#e8eef5",
            )
        ax.set_title(title, color="#e8eef5")
        ax.tick_params(colors="#8a98a8")
        for s in ax.spines.values():
            s.set_color("#233041")
    fig.tight_layout()
    fig.savefig(out, dpi=110, facecolor=fig.get_facecolor())
    print("saved", out)


if __name__ == "__main__":
    main()

"""Rendered virtual bench: the tap bench and its two cameras in MuJoCo, end to end.

What is in the scene (all sizes are the real hardware's):

* an iPad (A16) 11-inch lying flat, screen up, landscape, centred `CENTRE_MM` in front of the arm
  base with its top edge away from the arm: body 248.6 x 179.5 x 7 mm, display 2360 x 1640 px at
  264 ppi (`IPAD`). The display is an emissive textured quad that shows one of the registered
  screen images (`"board"`: the ChArUco `board_image`, `"target"`: a plain app-like page);
* two Logitech C920-like pinhole cameras (70.4 deg horizontal FOV) in layout C: beyond the
  tablet's top edge (the far side from the arm), 40 cm apart, ~45 deg down, ~0.5 m from it;
* small blocks (30 x 30 x 20 mm by default) with an ArUco marker (DICT_5X5_100, ids 90-99) on top;
* a Dobot-sized base, a forearm and a stylus that moves to the commanded point (only what the
  cameras see: the arm's kinematics are not modelled).

Frames. WORLD = arm frame in metres for MuJoCo, millimetres everywhere in this module's API:
origin at the arm base on the table, x forward (towards the tablet), y left, z up. The SCREEN
frame is `board.py`'s (origin top-left pixel corner, x right, y down, z into the glass, mm).
With the tablet at its nominal pose, screen x = arm -y and screen y = arm -x, matching
`bench_sim.nominal_frame`.

Where a tap lands is decided by an error model with `SimTablet`'s interface (default: `SimTablet`
itself, or one fitted from a real trials.csv), applied in the arm frame; the touchscreen then
reports that point in the tablet's TRUE pose, which a bump changes and the cameras can see.

The renderer honours MUJOCO_GL. On Linux without a display it defaults to EGL (set before mujoco
is imported); on Windows/macOS MuJoCo's default (an offscreen GLFW/WGL context) is used.
"""

from __future__ import annotations

import csv
import math
import os
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ:
    if not os.environ.get("DISPLAY"):
        os.environ["MUJOCO_GL"] = "egl"

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from benelux_hack import vision  # noqa: E402
from benelux_hack.bench import LOG_COLUMNS, Affine, AffineCorrector, Point, TabletFrame  # noqa: E402
from benelux_hack.bench_sim import CENTRE_MM, SimTablet  # noqa: E402
from benelux_hack.board import BoardSpec  # noqa: E402

IPAD = BoardSpec((2360, 1640), 25.4 / 264)  # iPad (A16) 11-inch: 2360 x 1640 px at 264 ppi
TABLET_BODY_MM = (248.6, 179.5, 7.0)  # long side, short side, thickness
SCREEN_LIFT_MM = 0.05  # display quad above the body's top face (avoids z-fighting)
GLASS_Z_MM = TABLET_BODY_MM[2] + SCREEN_LIFT_MM  # height of the screen plane, tablet flat
MARKER_LIFT_MM = 0.05
STYLUS_LEN_MM = 120.0
SHOULDER_MM = (0.0, 0.0, 140.0)  # where the drawn forearm starts (top of the Dobot base)

LOG_EXTRA_COLUMNS = (
    "marker_id",
    "true_x_mm",  # object marker centre, screen frame
    "true_y_mm",
    "located_x_mm",  # triangulated by the cameras, screen frame
    "located_y_mm",
    "located_z_mm",
    "locate_error_mm",  # 3D distance located vs true
    "end_to_end_mm",  # touch vs the true object position, in the screen plane
    "bumped",  # 1 on the first trial after a bump
    "missed",  # 1 if the touch fell off the glass (no touch reported)
)
VIRTUAL_LOG_COLUMNS = LOG_COLUMNS + LOG_EXTRA_COLUMNS


# ---------------------------------------------------------------------------------------------
# Geometry helpers (mm, numpy)


def rot_xyz(roll_deg: float = 0.0, pitch_deg: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    """Rotation Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r, p, y = np.radians([roll_deg, pitch_deg, yaw_deg])
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).ravel())
    return q


def look_at_world(center_mm, target_mm) -> np.ndarray:
    """OpenCV camera axes (columns x right, y down, z forward) in the world, looking at target."""
    c, t = np.asarray(center_mm, float), np.asarray(target_mm, float)
    z = (t - c) / np.linalg.norm(t - c)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


# Screen axes in the tablet's own frame (tablet flat at its nominal pose = world axes):
# screen x = -y, screen y = -x, screen z = -z.
_SCREEN_IN_TABLET = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def _screen_size_mm(spec: BoardSpec) -> tuple[float, float]:
    return spec.screen_px[0] * spec.mm_per_px, spec.screen_px[1] * spec.mm_per_px


@dataclass(frozen=True)
class TabletPose:
    """Tablet body pose in the world: centre of its bottom face (mm) and rotation (deg)."""

    x_mm: float = CENTRE_MM[0]
    y_mm: float = CENTRE_MM[1]
    z_mm: float = 0.0
    yaw_deg: float = 0.0
    roll_deg: float = 0.0
    pitch_deg: float = 0.0

    @property
    def R(self) -> np.ndarray:
        return rot_xyz(self.roll_deg, self.pitch_deg, self.yaw_deg)

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x_mm, self.y_mm, self.z_mm])


def nominal_frame(spec: BoardSpec = IPAD) -> TabletFrame:
    """Where the iPad was meant to be (like `bench_sim.nominal_frame`, but the iPad's size)."""
    w, h = spec.screen_px
    p = spec.mm_per_px
    px_to_mm = Affine(0.0, -p, CENTRE_MM[0] + p * h / 2, -p, 0.0, CENTRE_MM[1] + p * w / 2)
    return TabletFrame(px_to_mm, spec.screen_px)


# ---------------------------------------------------------------------------------------------
# Scenario and scene


@dataclass
class Scenario:
    """Everything one run varies. Defaults: the real hardware, clean conditions."""

    name: str = "baseline"
    width: int = 1280  # render size (the C920 is 1920 x 1080; K scales with it)
    height: int = 720
    hfov_deg: float = 70.4
    cam_back_mm: float = 330.0  # cameras this far beyond the tablet centre (arm +x)
    cam_half_baseline_mm: float = 200.0  # +/- y: 40 cm apart
    cam_height_mm: float = 330.0  # above the glass: ~45 deg down, ~0.5 m away
    cam_mount_mm: float = 0.0  # sigma of a random camera mounting error (position)
    cam_mount_deg: float = 0.0  # ... and rotation
    pixel_noise: float = 1.5  # Gaussian sensor noise, grey levels (0-255)
    blur_px: float = 0.0  # Gaussian blur sigma (focus / motion), px
    light: float = 0.6  # directional light intensity
    light_dir: tuple[float, float, float] = (0.3, 0.2, -1.0)
    ambient: float = 0.3
    specular: float = 0.3  # screen glass reflection
    screen_brightness: float = 0.85  # emission of the display
    object_size_mm: float = 30.0
    object_height_mm: float = 20.0
    bump_every: int = 20  # trials between bumps (0: never)
    bump_mm: float = 4.0
    bump_deg: float = 1.0
    reframe_on_bump: bool = True  # use the cameras' new poses to update the tablet frame
    calib_views: int = 10  # tilted tablet poses for the intrinsics
    supersample: int = 2  # render at k x size and area-average down (anti-aliasing)

    def to_dict(self) -> dict:
        return asdict(self)


def target_image(spec: BoardSpec = IPAD) -> np.ndarray:
    """A plain app-like page: light grey with a faint grid (what the screen shows in trials)."""
    w, h = spec.screen_px
    img = np.full((h, w, 3), 235, np.uint8)
    for x in range(0, w, 200):
        img[:, x : x + 2] = 200
    for y in range(0, h, 200):
        img[y : y + 2, :] = 200
    return img


def marker_texture(marker_id: int, side_px: int = 300, marker_frac: float = 0.8) -> np.ndarray:
    """Top face of an object: the ArUco marker centred on white."""
    m = int(side_px * marker_frac)
    marker = cv2.aruco.generateImageMarker(vision._dictionary(), marker_id, m)
    img = np.full((side_px, side_px), 255, np.uint8)
    o = (side_px - m) // 2
    img[o : o + m, o : o + m] = marker
    return img


def _png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def _quad_mesh(name: str, corners_m: np.ndarray, uv: np.ndarray) -> str:
    """Two-triangle mesh, upward facing; corners in order TL, TR, BR, BL of the image."""
    v = " ".join(f"{c:.6f}" for c in corners_m.ravel())
    t = " ".join(f"{c:.6f}" for c in uv.ravel())
    return f'<mesh name="{name}" vertex="{v}" texcoord="{t}" face="0 2 1 0 3 2" inertia="shell"/>'


# image corners TL, TR, BR, BL -> texture coordinates (MuJoCo's v runs from the image top)
_UV = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)


def build_mjcf(
    sc: Scenario,
    cameras: list[tuple[np.ndarray, np.ndarray]],
    marker_ids: list[int],
    screens: dict[str, np.ndarray],
    spec: BoardSpec = IPAD,
) -> tuple[str, dict[str, bytes]]:
    """MJCF string and its in-memory assets (PNG textures)."""
    sw, sh = _screen_size_mm(spec)
    L, W, T = TABLET_BODY_MM
    o = np.array([sh / 2, sw / 2, T + SCREEN_LIFT_MM])  # screen top-left, tablet frame (mm)
    ex, ey = _SCREEN_IN_TABLET[:, 0], _SCREEN_IN_TABLET[:, 1]
    screen = np.array([o, o + sw * ex, o + sw * ex + sh * ey, o + sh * ey]) / 1000
    s, hgt = sc.object_size_mm / 2, sc.object_height_mm
    # Marker top face, corners TL TR BR BL of the image: image x runs along screen x (tablet -y)
    # and image y along screen y (tablet -x), so an unrotated object's marker reads upright.
    zt = hgt + MARKER_LIFT_MM
    top = np.array([[s, s, zt], [s, -s, zt], [-s, -s, zt], [-s, s, zt]]) / 1000

    assets: dict[str, bytes] = {}
    textures, materials = [], []
    for name, img in screens.items():
        assets[f"screen_{name}.png"] = _png(img)
        textures.append(f'<texture name="tex_{name}" type="2d" file="screen_{name}.png"/>')
        materials.append(
            f'<material name="screen_{name}" texture="tex_{name}" rgba="1 1 1 1" '
            f'emission="{sc.screen_brightness}" specular="{sc.specular}" shininess="0.9"/>'
        )
    for mid in marker_ids:
        assets[f"marker_{mid}.png"] = _png(marker_texture(mid))
        textures.append(f'<texture name="tex_m{mid}" type="2d" file="marker_{mid}.png"/>')
        materials.append(
            f'<material name="marker_{mid}" texture="tex_m{mid}" rgba="1 1 1 1" specular="0.1"/>'
        )

    cams = []
    fovy = math.degrees(
        2 * math.atan(sc.height / sc.width * math.tan(math.radians(sc.hfov_deg) / 2))
    )
    for i, (Rc, c) in enumerate(cameras):
        xa, ya = Rc[:, 0], -Rc[:, 1]  # MuJoCo camera: x right, y up, looks along -z
        cams.append(
            f'<camera name="cam{i}" pos="{c[0] / 1000:.6f} {c[1] / 1000:.6f} {c[2] / 1000:.6f}" '
            f'xyaxes="{" ".join(f"{v:.9f}" for v in (*xa, *ya))}" fovy="{fovy:.9f}"/>'
        )

    objects = []
    for mid in marker_ids:
        objects.append(
            f'<body name="obj{mid}" mocap="true" pos="0 0 -1">'
            f'<geom type="box" size="{s / 1000} {s / 1000} {hgt / 2000}" pos="0 0 {hgt / 2000}" '
            f'rgba="0.85 0.85 0.8 1" contype="0" conaffinity="0"/>'
            f'<geom type="mesh" mesh="top{mid}" material="marker_{mid}" contype="0" '
            f'conaffinity="0"/></body>'
        )
    meshes = [_quad_mesh("screen", screen, _UV)]
    meshes += [_quad_mesh(f"top{mid}", top, _UV) for mid in marker_ids]
    ld = np.asarray(sc.light_dir, float)
    ld /= np.linalg.norm(ld)
    li, am = sc.light, sc.ambient
    first = next(iter(screens))
    xml = f"""
<mujoco model="virtual_bench">
  <visual>
    <global offwidth="{sc.width * sc.supersample}" offheight="{sc.height * sc.supersample}"/>
    <headlight ambient="{am} {am} {am}" diffuse="0.15 0.15 0.15" specular="0.05 0.05 0.05"/>
    <quality shadowsize="2048"/>
    <map znear="0.01" zfar="20"/>
  </visual>
  <asset>
    {"".join(textures)}
    {"".join(materials)}
    {"".join(meshes)}
    <material name="table" rgba="0.55 0.45 0.35 1" specular="0.05"/>
    <material name="ipad" rgba="0.15 0.15 0.17 1" specular="0.4"/>
  </asset>
  <worldbody>
    <light name="sun" directional="true" castshadow="true" pos="0 0 2"
           dir="{ld[0]} {ld[1]} {ld[2]}" diffuse="{li} {li} {li}" specular="0.2 0.2 0.2"/>
    <geom name="table" type="plane" size="1 1 0.01" material="table"/>
    <geom name="dobot_base" type="cylinder" size="0.079 0.06" pos="0 0 0.06"
          rgba="0.1 0.1 0.12 1"/>
    {"".join(cams)}
    <body name="tablet" mocap="true" pos="{CENTRE_MM[0] / 1000} {CENTRE_MM[1] / 1000} 0">
      <geom type="box" size="{W / 2000} {L / 2000} {T / 2000}" pos="0 0 {T / 2000}"
            material="ipad" contype="0" conaffinity="0"/>
      <geom name="screen" type="mesh" mesh="screen" material="screen_{first}"
            contype="0" conaffinity="0"/>
    </body>
    {"".join(objects)}
    <body name="stylus" mocap="true" pos="{CENTRE_MM[0] / 1000} 0 0.1">
      <geom type="cylinder" size="0.004 {STYLUS_LEN_MM / 2000}" pos="0 0 {STYLUS_LEN_MM / 2000}"
            rgba="0.9 0.9 0.9 1" contype="0" conaffinity="0"/>
    </body>
    <body name="forearm" mocap="true" pos="0.1 0 0.15">
      <geom name="forearm" type="capsule" size="0.018 0.05" euler="0 90 0"
            rgba="0.2 0.3 0.6 1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>"""
    return xml, assets


@dataclass
class CameraTruth:
    R: np.ndarray  # OpenCV axes in the world (columns)
    c: np.ndarray  # centre in the world, mm


class VirtualBench:
    """The rendered scene. Positions in mm; `render(i)` returns a BGR uint8 image."""

    def __init__(
        self,
        scenario: Scenario | None = None,
        seed: int = 0,
        marker_ids: list[int] | None = None,
        screens: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.sc = scenario or Scenario()
        self.spec = IPAD
        self.rng = np.random.default_rng(seed)
        self.marker_ids = list(marker_ids if marker_ids is not None else (90, 91))
        screens = screens or {"board": vision.board_image(IPAD), "target": target_image()}
        centre = np.array([*CENTRE_MM, GLASS_Z_MM])
        self.cameras: list[CameraTruth] = []
        for side in (1.0, -1.0):
            c = centre + [self.sc.cam_back_mm, side * self.sc.cam_half_baseline_mm, 0.0]
            c[2] = GLASS_Z_MM + self.sc.cam_height_mm
            R = look_at_world(c, centre)
            if self.sc.cam_mount_mm or self.sc.cam_mount_deg:
                c = c + self.rng.normal(0.0, self.sc.cam_mount_mm, 3)
                axis = self.rng.normal(size=3)
                angle = self.rng.normal(0.0, self.sc.cam_mount_deg)
                rv = axis / np.linalg.norm(axis) * math.radians(angle)
                R = cv2.Rodrigues(rv)[0] @ R
            self.cameras.append(CameraTruth(R, c))
        xml, assets = build_mjcf(
            self.sc, [(c.R, c.c) for c in self.cameras], self.marker_ids, screens
        )
        self.model = mujoco.MjModel.from_xml_string(xml, assets)
        self.data = mujoco.MjData(self.model)
        ss = self.sc.supersample
        self.renderer = mujoco.Renderer(self.model, self.sc.height * ss, self.sc.width * ss)
        self._screen_geom = self.model.geom("screen").id
        self._forearm_geom = self.model.geom("forearm").id
        self._mocap = {
            name: self.model.body(name).mocapid[0]
            for name in ["tablet", "stylus", "forearm"] + [f"obj{m}" for m in self.marker_ids]
        }
        self.screen_names = list(screens)
        self.tablet = TabletPose()
        self.objects: dict[int, np.ndarray] = {}  # marker id -> true marker centre, world mm
        self.set_tablet(self.tablet)
        self.park_arm()

    def close(self) -> None:
        self.renderer.close()

    def __enter__(self) -> VirtualBench:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --- truth ---------------------------------------------------------------------------------

    @property
    def intrinsics(self) -> vision.Intrinsics:
        """The rendering cameras' true intrinsics (pinhole, no distortion)."""
        w, h = self.sc.width, self.sc.height
        f = (w / 2) / math.tan(math.radians(self.sc.hfov_deg) / 2)
        K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
        return vision.Intrinsics(K, np.zeros(5), 0.0, (w, h))

    def screen_frame(self) -> tuple[np.ndarray, np.ndarray]:
        """(Rs, o): screen axes in the world (columns) and the screen origin in the world, mm."""
        sw, sh = _screen_size_mm(self.spec)
        R = self.tablet.R
        o_local = np.array([sh / 2, sw / 2, GLASS_Z_MM])
        return R @ _SCREEN_IN_TABLET, self.tablet.pos + R @ o_local

    def world_to_screen(self, p_world) -> np.ndarray:
        Rs, o = self.screen_frame()
        return Rs.T @ (np.asarray(p_world, float) - o)

    def screen_to_world(self, p_screen) -> np.ndarray:
        Rs, o = self.screen_frame()
        return o + Rs @ np.asarray(p_screen, float)

    def true_pose(self, cam: int) -> vision.CameraPose:
        """Camera `cam`'s true pose in the current screen frame."""
        Rs, o = self.screen_frame()
        c = self.cameras[cam]
        return vision.CameraPose(c.R.T @ Rs, c.R.T @ (o - c.c))

    def true_marker(self, marker_id: int) -> np.ndarray:
        """True marker centre (top of the object) in the screen frame, mm."""
        return self.world_to_screen(self.objects[marker_id])

    # --- scene control -------------------------------------------------------------------------

    def set_screen(self, name: str) -> None:
        """Show a registered screen image ("board", "target", ...)."""
        self.model.geom_matid[self._screen_geom] = self.model.material(f"screen_{name}").id

    def set_tablet(self, pose: TabletPose) -> None:
        self.tablet = pose
        i = self._mocap["tablet"]
        self.data.mocap_pos[i] = pose.pos / 1000
        self.data.mocap_quat[i] = _quat(pose.R)

    def bump(self, shift_mm: float, rotation_deg: float) -> TabletPose:
        """Knock the tablet: shift in a random direction and turn about its centre (in-plane)."""
        a = self.rng.uniform(0.0, 2 * math.pi)
        t = self.tablet
        new = TabletPose(
            t.x_mm + shift_mm * math.cos(a),
            t.y_mm + shift_mm * math.sin(a),
            t.z_mm,
            t.yaw_deg + rotation_deg * self.rng.choice((-1.0, 1.0)),
            t.roll_deg,
            t.pitch_deg,
        )
        self.set_tablet(new)
        return new

    def place_object(self, marker_id: int, x_mm: float, y_mm: float, yaw_deg: float = 0.0):
        """Put object `marker_id` on the glass at screen (x, y) mm; returns its true marker centre
        in the screen frame."""
        base = self.screen_to_world([x_mm, y_mm, 0.0])
        R = self.tablet.R @ rot_xyz(yaw_deg=yaw_deg)
        i = self._mocap[f"obj{marker_id}"]
        self.data.mocap_pos[i] = base / 1000
        self.data.mocap_quat[i] = _quat(R)
        top = base + R @ np.array([0.0, 0.0, self.sc.object_height_mm + MARKER_LIFT_MM])
        self.objects[marker_id] = top
        return self.world_to_screen(top)

    def hide_object(self, marker_id: int) -> None:
        self.data.mocap_pos[self._mocap[f"obj{marker_id}"]] = (0.0, 0.0, -1.0)
        self.objects.pop(marker_id, None)

    def hide_objects(self) -> None:
        for mid in self.marker_ids:
            self.hide_object(mid)

    def set_stylus(self, xy_mm: Point, height_mm: float = 0.0) -> None:
        """Stylus tip at arm (x, y) mm, `height_mm` above the glass; the forearm follows."""
        tip = np.array([xy_mm[0], xy_mm[1], GLASS_Z_MM + height_mm])
        self.data.mocap_pos[self._mocap["stylus"]] = tip / 1000
        wrist = tip + [0.0, 0.0, STYLUS_LEN_MM]
        shoulder = np.array(SHOULDER_MM)
        d = wrist - shoulder
        length = float(np.linalg.norm(d))
        x = d / length
        y = np.cross([0.0, 0.0, 1.0], x)
        y = y / np.linalg.norm(y) if np.linalg.norm(y) > 1e-9 else np.array([0.0, 1.0, 0.0])
        R = np.column_stack([x, y, np.cross(x, y)])
        i = self._mocap["forearm"]
        self.data.mocap_pos[i] = (shoulder + d / 2) / 1000
        self.data.mocap_quat[i] = _quat(R @ rot_xyz(pitch_deg=-90.0))  # capsule axis along x
        self.model.geom_size[self._forearm_geom][1] = length / 2000

    def park_arm(self) -> None:
        """Arm pulled back over its base, out of the cameras' way."""
        self.set_stylus((110.0, 0.0), 60.0)

    def touch_px(self, landing_mm: Point) -> Point | None:
        """Screen pixel the touchscreen reports for a stylus landing at arm (x, y), or None if it
        lands off the display."""
        Rs, o = self.screen_frame()
        p = np.array([landing_mm[0], landing_mm[1], o[2]])
        # the stylus comes straight down: intersect the vertical line with the screen plane
        n = Rs[:, 2]
        p[2] = o[2] - (n[0] * (p[0] - o[0]) + n[1] * (p[1] - o[1])) / n[2]
        s = Rs.T @ (p - o)
        px = vision.screen_mm_to_px(self.spec, s[0], s[1])
        w, h = self.spec.screen_px
        return px if (0.0 <= px[0] <= w and 0.0 <= px[1] <= h) else None

    # --- rendering -----------------------------------------------------------------------------

    def render(self, cam: int, clean: bool = False) -> np.ndarray:
        """BGR image from camera `cam` with the scenario's blur and sensor noise (unless clean)."""
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=f"cam{cam}")
        rgb = self.renderer.render()
        ss = self.sc.supersample
        if ss > 1:
            rgb = cv2.resize(rgb, (self.sc.width, self.sc.height), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if clean:
            return img
        if self.sc.blur_px > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.sc.blur_px)
        if self.sc.pixel_noise > 0:
            noise = self.rng.normal(0.0, self.sc.pixel_noise, img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return img


# ---------------------------------------------------------------------------------------------
# Calibration, locating, the loop


def rot_err_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra @ Rb.T)[0])))


def _euler(R: np.ndarray) -> tuple[float, float, float]:
    """(roll, pitch, yaw) in degrees with R = Rz(yaw) Ry(pitch) Rx(roll)."""
    pitch = math.asin(-max(-1.0, min(1.0, R[2, 0])))
    return (
        math.degrees(math.atan2(R[2, 1], R[2, 2])),
        math.degrees(pitch),
        math.degrees(math.atan2(R[1, 0], R[0, 0])),
    )


def calibration_poses(
    cam: CameraTruth, intr: vision.Intrinsics, n: int, rng: np.random.Generator
) -> list[TabletPose]:
    """Tablet held up in front of one camera, as for a real intrinsics calibration.

    The board centre is put on a ray through a spread of image positions (corners included),
    0.28-0.42 m away, facing the camera and tilted 20-45 deg about a random in-plane axis.
    """
    w, h = intr.image_size
    spots = [(u, v) for v in (0.25, 0.5, 0.75) for u in (0.2, 0.5, 0.8)]
    rng.shuffle(spots)
    poses = []
    for k in range(n):
        u, v = spots[k % len(spots)]
        ray = np.linalg.solve(intr.K, [u * w, v * h, 1.0])
        centre = cam.c + cam.R @ (ray / np.linalg.norm(ray)) * rng.uniform(280.0, 420.0)
        axis = rng.normal(size=2)
        axis = np.array([*axis / np.linalg.norm(axis), 0.0])
        tilt = cv2.Rodrigues(axis * math.radians(rng.uniform(20.0, 45.0)))[0]
        spin = rot_xyz(yaw_deg=rng.uniform(-20.0, 20.0))
        Rs = cam.R @ tilt @ spin  # screen axes: facing the camera, then tilted
        R = Rs @ _SCREEN_IN_TABLET.T
        pos = centre - R @ np.array([0.0, 0.0, GLASS_Z_MM])
        roll, pitch, yaw = _euler(R)
        poses.append(TabletPose(*pos, yaw, roll, pitch))
    return poses


def calibrate_cameras(vb: VirtualBench, rng: np.random.Generator) -> dict:
    """Intrinsics from tilted-tablet renders, then each camera's pose with the tablet flat.

    Returns {"intrinsics": [...], "poses": [...], "report": {...}} with errors against the truth.
    """
    home = vb.tablet
    vb.hide_objects()
    vb.park_arm()
    vb.set_screen("board")
    truth = vb.intrinsics
    views: list[list[np.ndarray]] = [[] for _ in vb.cameras]
    for i, cam in enumerate(vb.cameras):
        for pose in calibration_poses(cam, truth, vb.sc.calib_views, rng):
            vb.set_tablet(pose)
            views[i].append(vb.render(i))
    vb.set_tablet(home)
    intr, report = [], {}
    for i, imgs in enumerate(views):
        k = vision.calibrate_intrinsics(imgs, vb.spec)
        intr.append(k)
        report[f"cam{i}_rms_px"] = k.rms
        report[f"cam{i}_f_err_pct"] = 100 * (k.K[0, 0] / truth.K[0, 0] - 1)
        report[f"cam{i}_c_err_px"] = float(np.hypot(*(k.K[:2, 2] - truth.K[:2, 2])))
    poses = pose_cameras(vb, intr)
    for i, p in enumerate(poses):
        t = vb.true_pose(i)
        report[f"cam{i}_pose_rms_px"] = p.rms
        report[f"cam{i}_centre_err_mm"] = float(np.linalg.norm(p.center - t.center))
        report[f"cam{i}_rot_err_deg"] = rot_err_deg(p.R, t.R)
    return {"intrinsics": intr, "poses": poses, "report": report}


def pose_cameras(vb: VirtualBench, intr: list[vision.Intrinsics]) -> list[vision.CameraPose]:
    """Show the board on the flat tablet and solve each camera's pose (the re-calibration)."""
    vb.set_screen("board")
    return [vision.camera_pose(vb.render(i), k, vb.spec) for i, k in enumerate(intr)]


def locate(
    vb: VirtualBench,
    intr: list[vision.Intrinsics],
    poses: list[vision.CameraPose],
    marker_id: int,
) -> np.ndarray | None:
    """Triangulate marker `marker_id` from both cameras' renders (screen frame, mm)."""
    obs = []
    for i, (k, p) in enumerate(zip(intr, poses, strict=True)):
        px = vision.detect_marker(vb.render(i), marker_id)
        if px is not None:
            obs.append((k, p, px))
    return vision.triangulate(obs) if len(obs) >= 2 else None


def screen_motion_frame(
    frame: TabletFrame,
    old: list[vision.CameraPose],
    new: list[vision.CameraPose],
    spec: BoardSpec = IPAD,
) -> TabletFrame:
    """Update the tablet frame after the tablet moved, from the cameras' poses before and after.

    The cameras did not move, so X_cam = R0 X_s0 + t0 = R1 X_s1 + t1 gives the old-screen
    position of every new-screen point; averaged over the cameras and fitted as an affine map.
    """
    w, h = spec.screen_px
    p = spec.mm_per_px
    grid = [(x, y) for x in (0.1 * w, 0.5 * w, 0.9 * w) for y in (0.1 * h, 0.5 * h, 0.9 * h)]
    src, dst = [], []
    for u, v in grid:
        s1 = np.array([u * p, v * p, 0.0])
        s0 = np.mean(
            [p0.R.T @ (p1.R @ s1 + p1.t - p0.t) for p0, p1 in zip(old, new, strict=True)], 0
        )
        src.append((u, v))
        dst.append(frame.to_mm((s0[0] / p, s0[1] / p)))
    return TabletFrame(Affine.fit(src, dst), frame.size_px)


ErrorModel = Callable[[Point], Point]  # arm command (mm) -> where the stylus lands (arm mm)


def sim_tablet_error(tablet: SimTablet) -> ErrorModel:
    """Use any `SimTablet` (default or fitted) as the arm's landing model, noise included."""
    return lambda command: tablet.frame.to_mm(tablet.tap(command))


@dataclass
class RunResult:
    rows: list[dict] = field(default_factory=list)
    calibration: dict = field(default_factory=dict)
    bumps: list[dict] = field(default_factory=list)
    seconds: float = 0.0


def random_target(rng: np.random.Generator, spec: BoardSpec = IPAD, margin_mm: float = 25.0):
    sw, sh = _screen_size_mm(spec)
    return rng.uniform(margin_mm, sw - margin_mm), rng.uniform(margin_mm, sh - margin_mm)


def run(
    scenario: Scenario,
    trials: int,
    out_csv: Path | None = None,
    seed: int = 0,
    error_model: ErrorModel | None = None,
    log: Callable[[str], None] = lambda s: None,
    jump_mm: float = 2.0,
    snapshot_dir: Path | None = None,
) -> RunResult:
    """Calibrate, then `trials` x (place object, locate, tap, correct), bumping every N trials.

    `error_model` decides where a commanded tap lands (default: `SimTablet(seed)`); `jump_mm` is
    the corrector's bump threshold; `snapshot_dir` gets one PNG per camera of the first trial.
    """
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)
    tap = error_model or sim_tablet_error(SimTablet(seed=seed))
    res = RunResult()
    with VirtualBench(scenario, seed=seed) as vb:
        cal = calibrate_cameras(vb, rng)
        res.calibration = cal["report"]
        intr, poses = cal["intrinsics"], cal["poses"]
        log("calibrated: " + ", ".join(f"{k}={v:.3g}" for k, v in res.calibration.items()))
        if snapshot_dir is not None:
            snapshot(vb, snapshot_dir)
        frame = nominal_frame()
        corrector = AffineCorrector(centre=CENTRE_MM, jump_mm=jump_mm)
        writer = file = None
        if out_csv is not None:
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            file = out_csv.open("w", newline="", encoding="utf-8")
            writer = csv.writer(file)
            writer.writerow(VIRTUAL_LOG_COLUMNS)
        try:
            bumped = False
            for trial in range(trials):
                if scenario.bump_every and trial and trial % scenario.bump_every == 0:
                    vb.hide_objects()
                    vb.park_arm()
                    vb.bump(scenario.bump_mm, scenario.bump_deg)
                    new = pose_cameras(vb, intr)
                    info = {"trial": trial, "pose_rms_px": max(p.rms for p in new)}
                    info["camera_shift_mm"] = float(
                        np.mean(
                            [
                                np.linalg.norm(a.center - b.center)
                                for a, b in zip(poses, new, strict=True)
                            ]
                        )
                    )
                    if scenario.reframe_on_bump:
                        frame = screen_motion_frame(frame, poses, new)
                    poses = new
                    res.bumps.append(info)
                    bumped = True
                res.rows.append(
                    _trial(vb, intr, poses, frame, corrector, tap, rng, trial, bumped, writer)
                )
                bumped = False
                if file:
                    file.flush()
        finally:
            if file:
                file.close()
    res.seconds = time.perf_counter() - t_start
    return res


def snapshot(vb: VirtualBench, out_dir: Path) -> list[Path]:
    """Save what each camera sees with the board shown and with an object on the target page."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    vb.hide_objects()
    vb.park_arm()
    for screen in ("board", "target"):
        vb.set_screen(screen)
        if screen == "target":
            sw, sh = _screen_size_mm(vb.spec)
            vb.place_object(vb.marker_ids[0], sw / 2, sh / 2, 30.0)
        for i in range(len(vb.cameras)):
            path = out_dir / f"cam{i}_{screen}.png"
            cv2.imwrite(str(path), vb.render(i))
            paths.append(path)
    vb.hide_objects()
    return paths


def _trial(vb, intr, poses, frame, corrector, tap, rng, trial, bumped, writer) -> dict:
    vb.hide_objects()
    vb.park_arm()
    vb.set_screen("target")
    mid = int(rng.choice(vb.marker_ids))
    truth = vb.place_object(mid, *random_target(rng), yaw_deg=float(rng.uniform(-180, 180)))
    located = locate(vb, intr, poses, mid)
    row = {"trial_id": trial, "marker_id": mid, "bumped": int(bumped), "time": time.time()}
    row.update(true_x_mm=truth[0], true_y_mm=truth[1])
    nan = float("nan")
    if located is None:  # not seen by both cameras: no tap
        row.update(locate_error_mm=nan, missed=1)
    else:
        row.update(
            located_x_mm=located[0],
            located_y_mm=located[1],
            located_z_mm=located[2],
            locate_error_mm=float(np.linalg.norm(located - truth)),
        )
        vb.hide_object(mid)  # the object is lifted away; the stylus taps where it was
        target = frame.to_mm(vision.screen_mm_to_px(vb.spec, located[0], located[1]))
        command = corrector.command(target)
        landing = tap(command)
        vb.set_stylus(command, 0.0)
        px = vb.touch_px(landing)
        row.update(target_x_mm=target[0], target_y_mm=target[1])
        row.update(command_x_mm=command[0], command_y_mm=command[1])
        if px is None:
            row["missed"] = 1
        else:
            touch = frame.to_mm(px)
            corrector.update(command, touch)
            touch_s = np.array(px) * vb.spec.mm_per_px
            row.update(
                touch_x_mm=touch[0],
                touch_y_mm=touch[1],
                error_mm=math.dist(touch, target),
                end_to_end_mm=float(np.linalg.norm(touch_s - truth[:2])),
                missed=0,
            )
    if writer is not None:
        writer.writerow([_fmt(row.get(c, nan)) for c in VIRTUAL_LOG_COLUMNS])
    return row


def _fmt(v) -> str:
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return "" if v != v else f"{float(v):.3f}"


# ---------------------------------------------------------------------------------------------
# Summary


def summarize(res: RunResult, bump_every: int, recover_mm: float = 1.0) -> dict:
    """Mean/p95 locate error, tap error before/after correction, recovery taps after bumps."""
    rows = res.rows
    loc = np.array([r["locate_error_mm"] for r in rows], float)
    loc = loc[np.isfinite(loc)]
    err = np.array([r.get("error_mm", np.nan) for r in rows], float)
    e2e = np.array([r.get("end_to_end_mm", np.nan) for r in rows], float)
    out = {
        "trials": len(rows),
        "locate_fail": int(sum(1 for r in rows if not np.isfinite(r["locate_error_mm"]))),
        "missed": int(sum(r.get("missed", 0) for r in rows)),
        "locate_mean_mm": float(np.mean(loc)) if loc.size else np.nan,
        "locate_p95_mm": float(np.percentile(loc, 95)) if loc.size else np.nan,
        "tap_first5_mm": float(np.nanmean(err[:5])) if len(err) else np.nan,
    }
    # "after correction": the last 5 taps before each bump (or before the end)
    ends = [b["trial"] for b in res.bumps] + [len(rows)]
    settled = np.concatenate([err[max(0, e - 5) : e] for e in ends]) if len(err) else err
    out["tap_settled_mm"] = float(np.nanmean(settled)) if settled.size else np.nan
    out["end_to_end_settled_mm"] = float(
        np.nanmean(np.concatenate([e2e[max(0, e - 5) : e] for e in ends]))
    )
    peaks, recov = [], []
    for b in res.bumps:
        s = b["trial"]
        after = err[s:]
        peaks.append(float(np.nanmax(after[:3])) if np.isfinite(after[:3]).any() else np.nan)
        n = next(
            (k for k in range(len(after) - 2) if np.nanmean(after[k : k + 3]) < recover_mm), None
        )
        recov.append(np.nan if n is None else n)
    out["bumps"] = len(res.bumps)
    out["bump_peak_mm"] = float(np.nanmean(peaks)) if peaks else np.nan
    out["recovery_taps"] = (
        float(np.nanmean(recov)) if recov and np.isfinite(recov).any() else np.nan
    )
    out["recovered_all"] = int(all(np.isfinite(recov))) if recov else 1
    out["seconds"] = res.seconds
    out["seconds_per_trial"] = res.seconds / max(1, len(rows))
    out.update({k: float(v) for k, v in res.calibration.items()})
    return out

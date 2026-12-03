import { mkdirSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const SKILL_DIR = process.env.ANATOMY_SKILL_DIR || join(homedir(), ".agents", "skills", "anatomy");
const load = (rel) => import(pathToFileURL(join(SKILL_DIR, rel)).href);

const k = await load("kit/iso-kit.mjs");
const G = await load("kit/lathe.mjs");
const { tubePieces, tubeSvg, crossingsOf } = await load("kit/tube.mjs");
const A = await load("kit/audit.mjs");
const { kitScript } = await load("scripts/inline-kit.mjs");

const THEME = process.argv.includes("--light") ? "light" : "dark";
const DEG = Math.PI / 180;

// ---------------------------------------------------------------------------
// World layout (1 world unit ~= 1.75 mm; x right, y toward front, z up)
// Hero centerpiece: flat 11" iPad A16 (264 ppi = 0.096 mm/px) on bench mat
// ---------------------------------------------------------------------------
const WIDTH = 720;
const HEIGHT = 445;
const AZIMUTH = 52;
const ELEVATION = 37;

// Machined optical bench base plate (top surface at z = 0)
const PLATE = { x: -134, y: -88, w: 268, d: 168, r: 8 };
const PLATE_H = 10;
const FOOT_H = 4.5;

// Recessed matte bench mat holding the iPad flat & stationary
const MAT = { x: -78, y: -42, w: 164, d: 110, r: 5 };
const MAT_H = 1.2;

// Hero subject: 11" iPad A16 in landscape orientation (2360 x 1640 physical px)
const IPAD = { x: -64, y: -33, w: 136, d: 92, r: 6.5 }; // x: -64..+72, y: -33..+59
const IPAD_C = [IPAD.x + IPAD.w / 2, IPAD.y + IPAD.d / 2]; // [4, 13]
const IPAD_PAD_H = 0.6;
const IPAD_H = 5.4;
const IPAD_Z0 = MAT_H + IPAD_PAD_H; // 1.8
const IPAD_TOP = IPAD_Z0 + IPAD_H; // 7.2
const GLASS = { x: IPAD.x + 8.0, y: IPAD.y + 7.0, w: IPAD.w - 16.0, d: IPAD.d - 14.0, r: 2.0 }; // 120 x 78

// Back-edge Mode Selector / Laptop Controller Rail (controls screen.py /api/screen)
const CTRL = { x: -56, y: -79, w: 120, d: 20, r: 2.6 }; // x: -56..+64, y: -79..-59
const CTRL_H = 11.0;
const CTRL_MODES = [
  { id: "app", tag: "APP", x: -40 },
  { id: "probe", tag: "PROBE", x: -16 },
  { id: "board", tag: "BOARD", x: 8 },
  { id: "latency", tag: "CLOCK", x: 32 },
];
const DIAL_C = [53, -69];

// Twin Logitech C920 cameras on slender dual-post rail brackets (symmetric around IPAD_C.x = 4)
const CAM_L = [-88, -58];
const CAM_R = [96, -58];
const CAM_Z = 58.0;
const CAM_TOP = 67.0;

// Left side: Dobot Magician shoulder tower & end-effector holding lit capacitive stylus
const DOBOT_BASE = { x: -124, y: -4, w: 38, d: 38, r: 5 }; // centre [-105, 15]
const DOBOT_FLANGE = k.insetPlan(DOBOT_BASE, -3.0); // x: -127..-83, y: -7..+37
const DOBOT_Z0 = 5.0; // tall enough for z=3.2 USB-serial port boss
const DOBOT_H = 14.0;
const DOBOT_TOP = DOBOT_Z0 + DOBOT_H; // 19.0
const TURN_C = [-105, 15];
const TURN_R = 13.2;
const TURN_TOP = 28.5;
const SHOULDER = [TURN_C[0], TURN_C[1], 40.0];
const ARM_L1 = 65;
const ARM_L2 = 75;
const WRIST_BACK = 10;
const WRIST_DZ = 20;

const TAP_Z = IPAD_TOP; // 7.2
const HOVER_Z = IPAD_TOP + 10.8; // 18.0
const PROBE_START_Z = IPAD_TOP + 11.2; // 18.4
// Parked safe clearance position cleanly left-front of the iPad bezel so C920 frustums stay 100% unobstructed
const PARK_TIP = [-64, 74, 24.0];

// Mode 1 mug handle grab target (local glass u=75, v=43 -> world [19, 17])
const MUG_GRAB_LOCAL = [75, 43];
const MUG_GRAB_WORLD = [GLASS.x + MUG_GRAB_LOCAL[0], GLASS.y + MUG_GRAB_LOCAL[1]];
const REST_TIP = [MUG_GRAB_WORLD[0], MUG_GRAB_WORLD[1], HOVER_Z];

// Mode 2 five-point capacitive Z-bed probe grid (inset corners + centre, tablet_probe.py)
const PROBE_PTS_LOCAL = [
  { u: 60, v: 39, zMm: -54.12, label: "C" },
  { u: 22, v: 15, zMm: -54.08, label: "1" },
  { u: 96, v: 15, zMm: -54.18, label: "2" },
  { u: 96, v: 63, zMm: -54.21, label: "3" },
  { u: 22, v: 63, zMm: -54.05, label: "4" },
];

// Right side: low-profile USB-C Sync & Grounding Junction Dock
const DOCK = { x: 96, y: 1, w: 24, d: 24, r: 3.5 }; // x: 96..120, y: 1..25
const DOCK_H = 8.2;

// Cable planes & radii (coplanar routes -> zero cusps, zero intersections)
const CABLE_Z = 3.2;
const USBC_Z = 4.5;
const CABLE_R = 0.68;
const CABLE_BEND = 4.2;

// 2-link Dobot Magician IK in vertical radial plane
function solveArmIK(tip) {
  const [tx, ty, tz] = tip;
  const wrist = [tx - WRIST_BACK, ty, tz + WRIST_DZ];
  const dx = wrist[0] - SHOULDER[0];
  const dy = wrist[1] - SHOULDER[1];
  const rw = Math.hypot(dx, dy) || 1;
  const ux = dx / rw;
  const uy = dy / rw;
  const dz = wrist[2] - SHOULDER[2];
  const d = Math.min(ARM_L1 + ARM_L2 - 1, Math.max(Math.abs(ARM_L1 - ARM_L2) + 1, Math.hypot(rw, dz)));
  const cosA = Math.min(1, Math.max(-1, (ARM_L1 * ARM_L1 + d * d - ARM_L2 * ARM_L2) / (2 * ARM_L1 * d)));
  const alpha = Math.atan2(dz, rw) + Math.acos(cosA);
  const er = ARM_L1 * Math.cos(alpha);
  const ez = SHOULDER[2] + ARM_L1 * Math.sin(alpha);
  const elbow = [SHOULDER[0] + ux * er, SHOULDER[1] + uy * er, ez];
  return { ux, uy, shoulder: SHOULDER, elbow, wrist, tip };
}

const REST_IK = solveArmIK(REST_TIP);
const PARK_IK = solveArmIK(PARK_TIP);

// Camera projection fitted to full apparatus including highest elbow & camera tops
const P = k.fitProjection(
  [
    ...k.boxCorners(PLATE, -PLATE_H - FOOT_H, 0),
    [REST_IK.elbow[0], REST_IK.elbow[1], REST_IK.elbow[2] + 6],
    [PARK_IK.elbow[0], PARK_IK.elbow[1], PARK_IK.elbow[2] + 5],
    [CAM_L[0], CAM_L[1], CAM_TOP + 4],
    [CAM_R[0], CAM_R[1], CAM_TOP + 4],
  ],
  WIDTH,
  HEIGHT,
  { pad: 22, headroom: 10, azimuth: AZIMUTH, elevation: ELEVATION },
);

const at = (pt) => k.iso(pt, P);
const S = (paths, style) => k.solidSvg(paths, style);
const L = (d, style) => k.lineSvg(d, style);
const D = (pts, style) => k.dotsSvg(pts, style);
const byDepth = (pts) => [...pts].sort((a, b) => k.depthOf([a[0], a[1], 0], P) - k.depthOf([b[0], b[1], 0], P));

// Audit recorder (every solid & cable recorded with its true geometry)
const R = A.recorder(P);
const { nameFor } = R;
const rec = R.solid;

function put(piece, ref, svg, { bias = 0, shapes = [], name, route, chunk, group } = {}) {
  const id = name ?? nameFor(`${piece}.item`);
  const wrapped = group ? `<g data-group="${group}">${svg}</g>` : svg;
  R.put({ piece, at: ref, bias, svg: wrapped, shapes, name: id, route, chunk });
  return id;
}

function addSlab(piece, plan, z, h, style = {}, { steps = 6, bevel = 0, name, owner, ground, extra = "", inner = "", group, bias = 0 } = {}) {
  const id = nameFor(name ?? `${piece}.slab`);
  const paths = k.slabOf(plan, z, h, P, steps, bevel);
  const shape = rec(A.slab(plan, z, h, { name: id, owner, ground }, steps));
  const mid = [plan.x + plan.w / 2, plan.y + plan.d / 2, z + h / 2];
  put(piece, mid, S(paths, { tone: "mid", ...style, inner }) + extra, { name: id, shapes: [shape], group, bias });
  return shape;
}

function addExtruded(piece, ring, z, h, style = {}, { bevel = 0, name, owner, ground, extra = "", inner = "", group, bias = 0 } = {}) {
  const id = nameFor(name ?? `${piece}.poly`);
  const paths = k.extrude(ring, z, h, P, { convex: true, bevel });
  const shape = rec(A.extruded(ring, z, h, { name: id, owner, ground }));
  const cx = ring.reduce((a, p) => a + p[0], 0) / ring.length;
  const cy = ring.reduce((a, p) => a + p[1], 0) / ring.length;
  put(piece, [cx, cy, z + h / 2], S(paths, { tone: "mid", ...style, inner }) + extra, { name: id, shapes: [shape], group, bias });
  return shape;
}

function addCyl(piece, cx, cy, r, z, h, style = {}, { steps, bevel = 0, name, owner, ground, extra = "", inner = "", group, bias = 0 } = {}) {
  const id = nameFor(name ?? `${piece}.cyl`);
  const useSteps = steps ?? (r <= 3.0 ? 16 : r <= 8 ? 24 : 38);
  const paths = k.cylinder(cx, cy, r, z, h, P, useSteps, bevel);
  const shape = rec(A.cylinder(cx, cy, r, z, h, { name: id, owner, ground }));
  put(piece, [cx, cy, z + h / 2], S(paths, { tone: "mid", ...style, inner }) + extra, { name: id, shapes: [shape], group, bias });
  return shape;
}

function addDisc(piece, F, s0, s1, r, style = {}, { name, owner, extra = "", inner = "", group, bias = 0, steps } = {}) {
  const id = nameFor(name ?? `${piece}.disc`);
  const useSteps = steps ?? (r <= 3.0 ? 16 : r <= 6.5 ? 24 : 32);
  const paths = G.disc(s0, s1, r, F, P, { steps: useSteps });
  const shape = rec(A.disc(F, s0, s1, r, { name: id, owner }));
  const mid = G.add3(F.o, G.mul3(F.a, (s0 + s1) / 2));
  put(piece, mid, S(paths, { tone: "mid", ...style, inner }) + extra, { name: id, shapes: [shape], group, bias });
  return shape;
}

function addPrism(piece, F, poly, s0, s1, style = {}, { name, owner, extra = "", group, bias = 0 } = {}) {
  const id = nameFor(name ?? `${piece}.prism`);
  const paths = G.prismOf(F, poly, s0, s1, P);
  const shape = rec(A.prism(F, poly, s0, s1, { name: id, owner }));
  const mid = G.add3(F.o, G.mul3(F.a, (s0 + s1) / 2));
  put(piece, mid, S(paths, { tone: "mid", ...style }) + extra, { name: id, shapes: [shape], group, bias });
  return shape;
}

function rectPoly(u0, u1, v0, v1, r = 0, steps = 3) {
  if (r <= 0) return [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
  return k.roundedPlan({ x: u0, y: v0, w: u1 - u0, d: v1 - v0, r }, steps);
}

// ---------------------------------------------------------------------------
// 1. Machined Bench Base Plate, Matte Mat, Front Pitch Ruler & Spec Plate
// ---------------------------------------------------------------------------
function buildBenchBase() {
  const halo = `<path class="iso-halo" d="${k.haloOf(PLATE, -PLATE_H - FOOT_H, PLATE_H, P)}"/>`;
  const feet = byDepth(k.corners(PLATE, 20));
  feet.forEach(([fx, fy], idx) => {
    const fl = addCyl("stand", fx, fy, 7.2, -PLATE_H - FOOT_H, 1.7, { tone: "lo" }, {
      name: `stand.footFlange${idx}`,
      ground: true,
    });
    if (idx === 0) R.items[R.items.length - 1].svg = halo + R.items[R.items.length - 1].svg;
    addCyl("stand", fx, fy, 5.2, -PLATE_H - FOOT_H + 1.7, FOOT_H - 1.7, { tone: "mid" }, {
      name: `stand.footStem${idx}`,
      owner: fl.owner,
    });
  });

  // Main machined aluminum bench slab
  const groove = L(k.planOutline(k.insetPlan(PLATE, 4.5), 0, P, 8), { tone: "lo" });
  const screws = k.corners(PLATE, 10);
  const screwRings = L(screws.map(([x, y]) => k.ring(x, y, 2.2, 0, P, 16)).join(""), { tone: "lo" });
  const screwDots = D(screws.map(([x, y]) => at([x, y, 0])), { size: 0.48, tone: "mid" });
  addSlab("stand", PLATE, -PLATE_H, PLATE_H, { tone: "lo" }, {
    steps: 8,
    bevel: 1.4,
    name: "stand.plate",
    inner: L(k.sideSeam(PLATE, -PLATE_H * 0.5, P, 8), { tone: "faint" }),
    extra: groove + screwRings + screwDots,
  });

  // Recessed dark matte bench mat under the iPad
  const matInner = L(k.planOutline(k.insetPlan(MAT, 3.0), MAT_H, P, 6), { tone: "faint" });
  const matDots = D(k.corners(MAT, 6.2).map(([x, y]) => at([x, y, MAT_H])), { size: 0.4, tone: "lo" });
  addSlab("stand", MAT, 0, MAT_H, { tone: "lo", className: "fi-mat" }, {
    steps: 6,
    bevel: 0.3,
    name: "stand.mat",
    extra: matInner + matDots,
  });

  // Front precision pixel-pitch ruler strip (rooted on strip edge)
  const strip = { x: -56, y: 71.5, w: 120, d: 5.8, r: 0.9 };
  const ticks = k.topTicks(strip.x + 5, strip.x + strip.w - 5, 3, 5, strip.y, 0.85, [1.7, 3.3], P);
  const stripExtra =
    L(ticks.minor, { tone: "lo" }) +
    L(ticks.major, { tone: "mid" }) +
    D([at([strip.x + 2.2, strip.y + strip.d / 2, 0.85]), at([strip.x + strip.w - 2.2, strip.y + strip.d / 2, 0.85])], { size: 0.42 });
  addSlab("stand", strip, 0, 0.85, { tone: "lo", crease: "none" }, { steps: 3, name: "stand.ruler", extra: stripExtra });

  // Front-left riveted spec plate ("IPAD A16 · 11\""), strictly clear of MAT (x = -78)
  const spec = { x: -126, y: 64.5, w: 44, d: 11.4, r: 1.2 };
  const specExtra =
    L(k.planOutline(k.insetPlan(spec, 1.4), 0.9, P, 3), { tone: "faint" }) +
    k.faceTextSvg(k.topMatrix([spec.x + 4.8, spec.y + 4.9], 0.9, P, "x"), 'IPAD A16 · 11"', { size: 2.7, tone: "mid" }) +
    L(k.lineOnTop([spec.x + 4.8, spec.y + 7.9], [spec.x + 33, spec.y + 7.9], 0.9, P), { tone: "lo", free: true }) +
    L(k.lineOnTop([spec.x + 4.8, spec.y + 9.6], [spec.x + 23, spec.y + 9.6], 0.9, P), { tone: "lo", free: true }) +
    D(
      [
        at([spec.x + 2.3, spec.y + 2.4, 0.9]),
        at([spec.x + spec.w - 2.3, spec.y + 2.4, 0.9]),
        at([spec.x + 2.3, spec.y + spec.d - 2.4, 0.9]),
        at([spec.x + spec.w - 2.3, spec.y + spec.d - 2.4, 0.9]),
      ],
      { size: 0.42 },
    );
  addSlab("stand", spec, 0, 0.9, { tone: "lo", crease: "none" }, { steps: 3, name: "stand.spec", extra: specExtra });
}

// ---------------------------------------------------------------------------
// 2. Hero 11" iPad A16 + 4 Corner Registration Tape Tabs + 4 Screen Modes
// ---------------------------------------------------------------------------
function glassMatrix() {
  const p0 = at([GLASS.x, GLASS.y, IPAD_TOP]);
  const pu = at([GLASS.x + 1, GLASS.y, IPAD_TOP]);
  const pv = at([GLASS.x, GLASS.y + 1, IPAD_TOP]);
  return `matrix(${(pu[0] - p0[0]).toFixed(4)} ${(pu[1] - p0[1]).toFixed(4)} ${(pv[0] - p0[0]).toFixed(4)} ${(pv[1] - p0[1]).toFixed(4)} ${p0[0].toFixed(2)} ${p0[1].toFixed(2)})`;
}

// Deterministic 5x5 ArUco-like bit matrix per board tile (authentic DICT_5X5 look)
function aruco5x5Bits(seed) {
  const rows = [];
  let s = (seed * 2654435761 + 0x9e3779b9) >>> 0;
  for (let r = 0; r < 5; r++) {
    const row = [];
    for (let c = 0; c < 5; c++) {
      s = (Math.imul(s ^ (s >>> 13), 1597334677) + r * 31 + c * 17) >>> 0;
      row.push((s >>> 28) & 1);
    }
    rows.push(row);
  }
  // Ensure visually balanced density (not all black or all white)
  rows[2][2] = seed & 1;
  rows[0][4] = (seed + 1) & 1;
  rows[4][0] = seed & 1;
  return rows;
}

// Deterministic 4x4 ArUco bit matrix for Optical Latency Clock (50 frames)
const CLOCK_PATTERNS = Array.from({ length: 50 }, (_, id) => {
  const grid = [];
  let s = ((id + 7) * 2246822519 + 3266489917) >>> 0;
  for (let r = 0; r < 4; r++) {
    const row = [];
    for (let c = 0; c < 4; c++) {
      s = (Math.imul(s ^ (s >>> 15), 668265263) + (id + 1) * (r * 7 + c + 3)) >>> 0;
      row.push((s >>> 27) & 1);
    }
    grid.push(row);
  }
  // Embed binary ID bits in middle two rows for visual authenticity
  grid[1][0] = (id >> 5) & 1;
  grid[1][1] = (id >> 4) & 1;
  grid[1][2] = (id >> 3) & 1;
  grid[2][1] = (id >> 2) & 1;
  grid[2][2] = (id >> 1) & 1;
  grid[2][3] = id & 1;
  return grid;
});

// ChArUco board geometry in local glass coordinates (9 x 6 squares, matching board.py)
const BOARD_COLS = 9;
const BOARD_ROWS = 6;
const BOARD_SQ = 10.2;
const BOARD_W = BOARD_COLS * BOARD_SQ; // 91.8
const BOARD_H = BOARD_ROWS * BOARD_SQ; // 61.2
const BOARD_X0 = (GLASS.w - BOARD_W) / 2; // 14.1
const BOARD_Y0 = 7.2;

// World coordinates of the 4 outer ChArUco board corners (for C920 optical frustums!)
const BOARD_CORNERS_WORLD = [
  [GLASS.x + BOARD_X0, GLASS.y + BOARD_Y0, IPAD_TOP],
  [GLASS.x + BOARD_X0 + BOARD_W, GLASS.y + BOARD_Y0, IPAD_TOP],
  [GLASS.x + BOARD_X0 + BOARD_W, GLASS.y + BOARD_Y0 + BOARD_H, IPAD_TOP],
  [GLASS.x + BOARD_X0, GLASS.y + BOARD_Y0 + BOARD_H, IPAD_TOP],
];

function buildScreenMode0App() {
  const [gu, gv] = MUG_GRAB_LOCAL;
  const lu = gu + 3.4;
  const lv = gv + 2.6;
  // Rotated overhead mug (objects.json: mug.svg, handle aligned at grab point [75, 43])
  // Plus subtle rotated pen silhouette resting on the left half
  return [
    `<g data-screen="0" class="fi-scr-layer">`,
    `<rect class="fi-scr-frame" x="2.2" y="2.2" width="${(GLASS.w - 4.4).toFixed(1)}" height="${(GLASS.d - 4.4).toFixed(1)}" rx="1.2"/>`,
    `<text data-part="app-err-hud" class="fi-hud-green" x="${(GLASS.w - 5.2).toFixed(1)}" y="7.6" font-size="3.4" text-anchor="end">Δ = 0.42 MM</text>`,
    `<text class="fi-hud-sub" x="${(GLASS.w - 5.2).toFixed(1)}" y="12.0" font-size="2.5" text-anchor="end">QWEN2.5-VL GRAB · 0.096 MM/PX</text>`,
    // Subtle pen silhouette on left side (secondary objects.json item)
    `<g transform="translate(24 47) rotate(-32)">`,
    `<path class="fi-obj-dim" d="M-16 -2.1 H11 L17 0 L11 2.1 H-16 A2.1 2.1 0 0 1 -16 -2.1 Z"/>`,
    `<line class="fi-obj-detail" x1="11" y1="-2.1" x2="11" y2="2.1"/>`,
    `<line class="fi-obj-detail" x1="-11" y1="-2.1" x2="-11" y2="2.1"/>`,
    `<rect class="fi-obj-detail" x="-9" y="-3.0" width="9" height="1.1" rx="0.4"/>`,
    `</g>`,
    // Hero rotated ceramic mug (mug.svg: rim + coffee + protruding hollow handle centered on grab point)
    `<g transform="translate(55 41) rotate(10)">`,
    `<path class="fi-mug-handle" fill-rule="evenodd" d="M12 -5.2 H21.6 A4.6 4.6 0 0 1 26.2 -0.6 V0.6 A4.6 4.6 0 0 1 21.6 5.2 H12 A4.6 4.6 0 0 1 7.4 0.6 V-0.6 A4.6 4.6 0 0 1 12 -5.2 Z M14.8 -2.3 H20.4 A2.1 2.1 0 0 1 22.5 -0.2 V0.2 A2.1 2.1 0 0 1 20.4 2.3 H14.8 A2.1 2.1 0 0 1 12.7 0.2 V-0.2 A2.1 2.1 0 0 1 14.8 -2.3 Z"/>`,
    `<circle class="fi-mug-rim" cx="0" cy="0" r="15.8"/>`,
    `<circle class="fi-mug-coffee" cx="0" cy="0" r="12.6"/>`,
    `<ellipse class="fi-mug-sheen" cx="-4.2" cy="-4.0" rx="4.8" ry="1.8" transform="rotate(-32 -4.2 -4.0)"/>`,
    `</g>`,
    // Green Qwen2.5-VL grab-point crosshair (all ticks span outer ring <-> inner ring -> 0 floating ends)
    `<g data-part="app-grab">`,
    `<circle class="fi-green-ring" cx="${gu}" cy="${gv}" r="6.4"/>`,
    `<circle class="fi-green-ring-sm" cx="${gu}" cy="${gv}" r="2.0"/>`,
    `<line class="fi-green-cross" x1="${gu - 6.4}" y1="${gv}" x2="${gu - 2.0}" y2="${gv}"/>`,
    `<line class="fi-green-cross" x1="${gu + 2.0}" y1="${gv}" x2="${gu + 6.4}" y2="${gv}"/>`,
    `<line class="fi-green-cross" x1="${gu}" y1="${gv - 6.4}" x2="${gu}" y2="${gv - 2.0}"/>`,
    `<line class="fi-green-cross" x1="${gu}" y1="${gv + 2.0}" x2="${gu}" y2="${gv + 6.4}"/>`,
    `<circle class="fi-green-dot" cx="${gu}" cy="${gv}" r="1.15"/>`,
    `</g>`,
    // Error vector line connecting green grab dot <-> red landing dot
    `<line data-part="app-err-vec" class="fi-err-vec" x1="${gu}" y1="${gv}" x2="${lu}" y2="${lv}"/>`,
    `<circle data-part="app-ripple" class="fi-red-ripple" cx="${lu}" cy="${lv}" r="3.4"/>`,
    `<circle data-part="app-touch" class="fi-red-dot" cx="${lu}" cy="${lv}" r="1.65"/>`,
    // Compact callout labels tucked cleanly in unobstructed bottom & right zones
    `<text class="fi-hud-title" x="5.2" y="${(GLASS.d - 4.4).toFixed(1)}" font-size="2.85">APP · 264 PPI · CAPACITIVE TOUCH GROUND TRUTH</text>`,
    `<text class="fi-hud-green" x="${(gu + 8.5).toFixed(1)}" y="${(gv - 4.0).toFixed(1)}" font-size="2.6">GRAB</text>`,
    `<text data-part="app-vec-lbl" class="fi-hud-red" x="${(lu + 4.4).toFixed(1)}" y="${(lv + 4.4).toFixed(1)}" font-size="2.7">Δ 0.42 mm</text>`,
    `</g>`,
  ].join("");
}

function buildScreenMode1Probe() {
  const x0 = 22;
  const x1 = 96;
  const y0 = 15;
  const y1 = 63;
  const xm = 60;
  const ym = 39;

  // 3D fitted plane contours spanning strictly edge-to-edge of the 5-pt probe frame
  const gridLines = [
    `<rect class="fi-probe-plane" x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}"/>`,
    `<line class="fi-probe-grid" x1="${xm}" y1="${y0}" x2="${xm}" y2="${y1}"/>`,
    `<line class="fi-probe-grid" x1="${x0}" y1="${ym}" x2="${x1}" y2="${ym}"/>`,
    `<line class="fi-probe-diag" x1="${x0}" y1="${y0}" x2="${x1}" y2="${y1}"/>`,
    `<line class="fi-probe-diag" x1="${x1}" y1="${y0}" x2="${x0}" y2="${y1}"/>`,
    // Subtle tilted elevation iso-contours across the fitted bed plane (anchored on outer box edges!)
    `<line class="fi-probe-contour" x1="${x0}" y1="${y0 + 14}" x2="${x0 + 26}" y2="${y0}"/>`,
    `<line class="fi-probe-contour" x1="${x0}" y1="${y0 + 33}" x2="${x0 + 56}" y2="${y0}"/>`,
    `<line class="fi-probe-contour" x1="${x0 + 18}" y1="${y1}" x2="${x1}" y2="${y0 + 16}"/>`,
    `<line class="fi-probe-contour" x1="${x0 + 48}" y1="${y1}" x2="${x1}" y2="${y0 + 34}"/>`,
  ].join("");

  const ptsSvg = PROBE_PTS_LOCAL.map(
    (pt, i) => `
    <g data-probe-pt="${i}" class="fi-probe-pt">
      <circle class="fi-probe-ring" cx="${pt.u}" cy="${pt.v}" r="4.8"/>
      <circle class="fi-probe-core" cx="${pt.u}" cy="${pt.v}" r="1.45"/>
      <text class="fi-probe-z" x="${pt.u + (pt.u > 80 ? -6.2 : 6.2)}" y="${pt.v + (pt.v > 50 ? -4.8 : 6.4)}" font-size="2.6" text-anchor="${pt.u > 80 ? "end" : "start"}">${pt.zMm.toFixed(2)} mm</text>
    </g>`,
  ).join("");

  // Vertical Z-step descent ladder along right edge of glass (0.5 mm coarse -> 0.1 mm fine ticks rooted on rail!)
  const gx = 107.5;
  const gy0 = 15;
  const gy1 = 63;
  const stepTicks = [];
  // Coarse 0.5 mm ticks (upper 28 units)
  for (let i = 0; i <= 7; i++) {
    const ty = gy0 + i * 4.0;
    stepTicks.push(`<line class="fi-step-tick" x1="${gx}" y1="${ty.toFixed(1)}" x2="${(gx + (i % 2 === 0 ? 4.2 : 2.6)).toFixed(1)}" y2="${ty.toFixed(1)}"/>`);
  }
  // Fine 0.1 mm ticks (lower 20 units down to glass contact)
  for (let i = 1; i <= 10; i++) {
    const ty = gy0 + 28 + i * 2.0;
    stepTicks.push(`<line class="fi-step-tick-fine" x1="${gx}" y1="${ty.toFixed(1)}" x2="${(gx + (i === 10 ? 5.0 : 2.8)).toFixed(1)}" y2="${ty.toFixed(1)}"/>`);
  }

  return [
    `<g data-screen="1" class="fi-scr-layer" style="opacity:0">`,
    `<rect class="fi-scr-frame" x="2.2" y="2.2" width="${(GLASS.w - 4.4).toFixed(1)}" height="${(GLASS.d - 4.4).toFixed(1)}" rx="1.2"/>`,
    `<text class="fi-hud-green" x="${(GLASS.w - 5.2).toFixed(1)}" y="7.4" font-size="3.1" text-anchor="end">TILT 0.2° · RES 0.12 MM</text>`,
    gridLines,
    ptsSvg,
    `<circle data-part="probe-pulse" class="fi-green-ring" cx="${xm}" cy="${ym}" r="5.5" style="opacity:0"/>`,
    // Stepped Z-descent ruler on right margin
    `<line class="fi-step-rail" x1="${gx}" y1="${gy0}" x2="${gx}" y2="${gy1}"/>`,
    stepTicks.join(""),
    `<rect data-part="probe-z-bar" class="fi-step-cursor" x="${gx - 2.6}" y="${gy0}" width="2.2" height="2.4" rx="0.5"/>`,
    `<text class="fi-hud-sub" x="${gx - 0.5}" y="${gy0 - 2.2}" font-size="2.2" text-anchor="middle">Z STEP</text>`,
    `<text data-part="probe-step-lbl" class="fi-hud-title" x="5.2" y="${(GLASS.d - 4.4).toFixed(1)}" font-size="2.65">STEP 0.5 MM COARSE → 0.1 MM FINE · GLASS = CONTACT SENSOR</text>`,
    `</g>`,
  ].join("");
}

function buildScreenMode2Board() {
  const squares = [];
  const markers = [];
  const corners = [];
  let markerId = 0;

  for (let r = 0; r < BOARD_ROWS; r++) {
    for (let c = 0; c < BOARD_COLS; c++) {
      const sx = BOARD_X0 + c * BOARD_SQ;
      const sy = BOARD_Y0 + r * BOARD_SQ;
      if ((r + c) % 2 === 0) {
        squares.push(`<rect class="fi-ch-dark" x="${sx.toFixed(2)}" y="${sy.toFixed(2)}" width="${BOARD_SQ.toFixed(2)}" height="${BOARD_SQ.toFixed(2)}"/>`);
      } else {
        // White square containing a crisp 5x5 ArUco fiducial marker (marker_ratio = 0.75)
        const mSize = BOARD_SQ * 0.74;
        const mOff = (BOARD_SQ - mSize) / 2;
        const mx = sx + mOff;
        const my = sy + mOff;
        const cell = mSize / 7; // 1-cell black border + 5x5 data cells
        markers.push(`<rect class="fi-ch-dark" x="${mx.toFixed(2)}" y="${my.toFixed(2)}" width="${mSize.toFixed(2)}" height="${mSize.toFixed(2)}"/>`);
        const bits = aruco5x5Bits(markerId++);
        for (let br = 0; br < 5; br++) {
          for (let bc = 0; bc < 5; bc++) {
            if (bits[br][bc]) {
              const bx = mx + (bc + 1) * cell;
              const by = my + (br + 1) * cell;
              markers.push(`<rect class="fi-ch-light" x="${bx.toFixed(2)}" y="${by.toFixed(2)}" width="${(cell + 0.08).toFixed(2)}" height="${(cell + 0.08).toFixed(2)}"/>`);
            }
          }
        }
      }
    }
  }

  // Detected interior ChArUco saddle corners (blue precision calibration lock dots)
  for (let r = 1; r < BOARD_ROWS; r++) {
    for (let c = 1; c < BOARD_COLS; c++) {
      const cx = BOARD_X0 + c * BOARD_SQ;
      const cy = BOARD_Y0 + r * BOARD_SQ;
      corners.push(`<circle class="fi-ch-corner" cx="${cx.toFixed(2)}" cy="${cy.toFixed(2)}" r="0.95"/>`);
    }
  }

  // Outer 4 corner lock rings where dual C920 optical frustums land
  const outerLock = [
    [BOARD_X0, BOARD_Y0],
    [BOARD_X0 + BOARD_W, BOARD_Y0],
    [BOARD_X0 + BOARD_W, BOARD_Y0 + BOARD_H],
    [BOARD_X0, BOARD_Y0 + BOARD_H],
  ]
    .map(
      ([cx, cy]) =>
        `<circle class="fi-ch-lock" cx="${cx.toFixed(2)}" cy="${cy.toFixed(2)}" r="2.2"/><circle class="fi-blue-dot" cx="${cx.toFixed(2)}" cy="${cy.toFixed(2)}" r="0.95"/>`,
    )
    .join("");

  return [
    `<g data-screen="2" class="fi-scr-layer" style="opacity:0">`,
    `<rect class="fi-ch-paper" x="2.2" y="2.2" width="${(GLASS.w - 4.4).toFixed(1)}" height="${(GLASS.d - 4.4).toFixed(1)}" rx="1.2"/>`,
    `<rect class="fi-ch-border" x="${BOARD_X0.toFixed(2)}" y="${BOARD_Y0.toFixed(2)}" width="${BOARD_W.toFixed(2)}" height="${BOARD_H.toFixed(2)}"/>`,
    squares.join(""),
    markers.join(""),
    `<g data-part="board-corners">${corners.join("")}${outerLock}</g>`,
    `<text class="fi-ch-caption" x="${(GLASS.w / 2).toFixed(1)}" y="${(GLASS.d - 3.6).toFixed(1)}" font-size="2.75" text-anchor="middle">CHARUCO 9×6 (ILLUSTRATIVE) · &lt;0.5 PX REPROJ · LOCKED VIEWPORT</text>`,
    `</g>`,
  ].join("");
}

function buildScreenMode3Latency() {
  const cx = GLASS.w / 2; // 60
  const cy = 40.5;
  const rOut = 24.5;
  const rIn = 20.6;
  const mSize = 23.4; // 6x6 cells (1-cell border + 4x4 data bits)
  const cell = mSize / 6;
  const mx0 = cx - mSize / 2;
  const my0 = cy - mSize / 2;

  // 50 radial millisecond clock ticks (50 * 100 ms = 5,000 ms period), every tick rooted on rOut!
  const ticks = [];
  for (let i = 0; i < 50; i++) {
    const ang = -Math.PI / 2 + (i / 50) * Math.PI * 2;
    const major = i % 5 === 0;
    const r0 = major ? rIn : rOut - 2.1;
    const x1 = cx + Math.cos(ang) * r0;
    const y1 = cy + Math.sin(ang) * r0;
    const x2 = cx + Math.cos(ang) * rOut;
    const y2 = cy + Math.sin(ang) * rOut;
    ticks.push(`<line class="${major ? "fi-clk-tick-maj" : "fi-clk-tick"}" x1="${x1.toFixed(2)}" y1="${y1.toFixed(2)}" x2="${x2.toFixed(2)}" y2="${y2.toFixed(2)}"/>`);
  }

  // Dynamic 4x4 bit cells inside the central 6x6 ArUco marker (updated live in JS)
  const bitCells = [];
  const initBits = CLOCK_PATTERNS[24];
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const bx = mx0 + (c + 1) * cell;
      const by = my0 + (r + 1) * cell;
      bitCells.push(
        `<rect data-clk-cell="${r * 4 + c}" class="fi-ch-light" x="${bx.toFixed(2)}" y="${by.toFixed(2)}" width="${(cell + 0.08).toFixed(2)}" height="${(cell + 0.08).toFixed(2)}" style="opacity:${initBits[r][c] ? 1 : 0}"/>`,
      );
    }
  }

  return [
    `<g data-screen="3" class="fi-scr-layer" style="opacity:0">`,
    `<rect class="fi-scr-frame" x="2.2" y="2.2" width="${(GLASS.w - 4.4).toFixed(1)}" height="${(GLASS.d - 4.4).toFixed(1)}" rx="1.2"/>`,
    `<text class="fi-hud-title" x="5.2" y="7.4" font-size="3.0">OPTICAL CLOCK · ILLUSTRATIVE 4×4 CODE</text>`,
    `<text data-part="clk-id-hud" class="fi-hud-blue" x="${(GLASS.w - 5.2).toFixed(1)}" y="7.4" font-size="3.2" text-anchor="end">SLOT 24 · 246 MS</text>`,
    // Outer & inner precision millisecond clock rings
    `<circle class="fi-clk-ring" cx="${cx}" cy="${cy}" r="${rOut}"/>`,
    `<circle class="fi-clk-ring-in" cx="${cx}" cy="${cy}" r="${rIn}"/>`,
    ticks.join(""),
    `<path data-part="clk-arc" class="fi-clk-arc" d=""/>`,
    `<circle data-part="clk-hand-dot" class="fi-blue-dot" cx="${cx}" cy="${(cy - rOut).toFixed(2)}" r="1.5"/>`,
    // High-contrast central white quiet-zone tile + illustrative 4x4 marker graphic
    `<rect class="fi-ch-paper" x="${(mx0 - 2.0).toFixed(2)}" y="${(my0 - 2.0).toFixed(2)}" width="${(mSize + 4.0).toFixed(2)}" height="${(mSize + 4.0).toFixed(2)}" rx="0.9"/>`,
    `<rect class="fi-ch-dark" x="${mx0.toFixed(2)}" y="${my0.toFixed(2)}" width="${mSize.toFixed(2)}" height="${mSize.toFixed(2)}"/>`,
    bitCells.join(""),
    // Left side: real Jetson latency debugging breakthrough callout (measured separately)
    `<rect class="fi-clk-card" x="5.2" y="22.0" width="26.5" height="35.5" rx="1.2"/>`,
    `<text class="fi-hud-sub" x="7.6" y="28.0" font-size="2.3">MEASURED BEFORE</text>`,
    `<text class="fi-hud-red" x="7.6" y="34.2" font-size="3.5">&gt;5,000 ms</text>`,
    `<line class="fi-clk-div" x1="5.2" y1="39.5" x2="31.7" y2="39.5"/>`,
    `<text class="fi-hud-sub" x="7.6" y="45.2" font-size="2.3">MEASURED JETSON</text>`,
    `<text class="fi-hud-green" x="7.6" y="52.4" font-size="4.3">246 ms</text>`,
    // Right side: slot timing stats
    `<rect class="fi-clk-card" x="88.3" y="22.0" width="26.5" height="35.5" rx="1.2"/>`,
    `<text class="fi-hud-sub" x="90.7" y="28.0" font-size="2.4">SLOT WIDTH</text>`,
    `<text class="fi-hud-title" x="90.7" y="34.2" font-size="3.4">100 ms</text>`,
    `<line class="fi-clk-div" x1="88.3" y1="39.5" x2="114.8" y2="39.5"/>`,
    `<text class="fi-hud-sub" x="90.7" y="45.2" font-size="2.4">FRAME ID</text>`,
    `<text data-part="clk-slot-txt" class="fi-hud-blue" x="90.7" y="52.4" font-size="4.2">24 / 50</text>`,
    `<text class="fi-hud-sub" x="${cx}" y="${(GLASS.d - 4.0).toFixed(1)}" font-size="2.65" text-anchor="middle">OPTICAL GENLOCK · SYNCED TO /TIME · 5.0 S PERIOD</text>`,
    `</g>`,
  ].join("");
}

function buildIpadInstrument() {
  const IOWN = "ipad.body";

  // 4 diagonal gaffer-tape corner registration tabs pressed onto the bench mat
  // Positioned 0.45u outside the IPAD rounded corner arcs so zero overlap / sunk pair!
  const cornerDefs = [
    { cx: IPAD.x + IPAD.r, cy: IPAD.y + IPAD.r, nx: -Math.SQRT1_2, ny: -Math.SQRT1_2 },
    { cx: IPAD.x + IPAD.w - IPAD.r, cy: IPAD.y + IPAD.r, nx: Math.SQRT1_2, ny: -Math.SQRT1_2 },
    { cx: IPAD.x + IPAD.w - IPAD.r, cy: IPAD.y + IPAD.d - IPAD.r, nx: Math.SQRT1_2, ny: Math.SQRT1_2 },
    { cx: IPAD.x + IPAD.r, cy: IPAD.y + IPAD.d - IPAD.r, nx: -Math.SQRT1_2, ny: Math.SQRT1_2 },
  ];
  cornerDefs.forEach((c, idx) => {
    const tx = -c.ny;
    const ty = c.nx;
    const n0 = IPAD.r + 0.55;
    const n1 = IPAD.r + 4.35;
    const hl = 6.2;
    const pt = (n, t) => [c.cx + c.nx * n + tx * t, c.cy + c.ny * n + ty * t];
    const poly = [pt(n0, -hl), pt(n1, -hl), pt(n1, hl), pt(n0, hl)];
    const tabDots = D([at([...pt((n0 + n1) / 2, -hl + 1.8), MAT_H + 0.85]), at([...pt((n0 + n1) / 2, hl - 1.8), MAT_H + 0.85])], {
      size: 0.36,
      tone: "mid",
    });
    addExtruded("ipadTape", poly, MAT_H, 0.85, { tone: "mid", crease: "faint", className: "fi-tape" }, {
      name: `ipad.tape${idx}`,
      owner: `ipad.tape${idx}`,
      extra: tabDots,
    });
  });

  // Soft shadow halo + 4 anti-slip silicone pads under the iPad
  const ipadHalo = `<path class="iso-halo" d="${k.haloOf(IPAD, MAT_H, 2.8, P)}" style="filter:blur(5px)"/>`;
  byDepth(k.corners(IPAD, 10)).forEach(([px, py], idx) => {
    addCyl("ipad", px, py, 2.8, MAT_H, IPAD_PAD_H, { tone: "lo" }, { steps: 14, name: `ipad.pad${idx}`, owner: IOWN });
    if (idx === 0) R.items[R.items.length - 1].svg = ipadHalo + R.items[R.items.length - 1].svg;
  });

  // Hardware buttons on aluminum rim (volume rockers on -y edge, Touch ID power key on -x edge)
  addSlab("ipad", { x: IPAD.x + 12, y: IPAD.y - 1.1, w: 7.5, d: 1.1, r: 0.35 }, IPAD_Z0 + 1.6, 2.0, { tone: "mid" }, {
    steps: 2,
    name: "ipad.volUp",
    owner: IOWN,
  });
  addSlab("ipad", { x: IPAD.x + 22, y: IPAD.y - 1.1, w: 7.5, d: 1.1, r: 0.35 }, IPAD_Z0 + 1.6, 2.0, { tone: "mid" }, {
    steps: 2,
    name: "ipad.volDn",
    owner: IOWN,
  });
  addSlab("ipad", { x: IPAD.x - 1.1, y: IPAD.y + 11, w: 1.1, d: 9.0, r: 0.35 }, IPAD_Z0 + 1.6, 2.0, { tone: "mid" }, {
    steps: 2,
    name: "ipad.pwrBtn",
    owner: IOWN,
  });

  // Bezel & locked full-screen Safari viewport on top glass face (z = IPAD_TOP)
  const bezelPlan = k.insetPlan(IPAD, 2.0);
  const bezelFill = k.pathOf(k.roundedPlan(bezelPlan, 6).map(([x, y]) => at([x, y, IPAD_TOP])), true);
  const glassFill = k.pathOf(k.roundedPlan(GLASS, 4).map(([x, y]) => at([x, y, IPAD_TOP])), true);

  // Landscape FaceTime camera dot + ambient sensor on back -y bezel, Home indicator pill on front +y bezel
  const bezelDetails = [
    `<path class="fi-bezel" d="${bezelFill}"/>`,
    L(k.planOutline(bezelPlan, IPAD_TOP, P, 6), { tone: "lo" }),
    `<path class="fi-glass-bg" d="${glassFill}"/>`,
    D([at([IPAD_C[0], IPAD.y + 4.3, IPAD_TOP])], { size: 0.85, tone: "mid" }),
    D([at([IPAD_C[0] + 4.2, IPAD.y + 4.3, IPAD_TOP])], { size: 0.45, tone: "lo" }),
    L(k.planOutline({ x: IPAD_C[0] - 13, y: IPAD.y + IPAD.d - 4.4, w: 26, d: 1.4, r: 0.7 }, IPAD_TOP, P, 3), { tone: "mid" }),
  ].join("");

  // Interactive screen plane with all 4 modes clipped cleanly to GLASS
  const screenSvg = [
    `<clipPath id="fi-glass-clip"><rect x="0" y="0" width="${GLASS.w}" height="${GLASS.d}" rx="${GLASS.r}"/></clipPath>`,
    `<g data-part="ipad-hit" class="fi-ipad-hit">`,
    bezelDetails,
    `<g transform="${glassMatrix()}" clip-path="url(#fi-glass-clip)">`,
    buildScreenMode0App(),
    buildScreenMode1Probe(),
    buildScreenMode2Board(),
    buildScreenMode3Latency(),
    `</g>`,
    // Crisp viewport lock outline drawn over clipped screen layers
    L(k.planOutline(GLASS, IPAD_TOP, P, 4), { tone: "mid" }),
    // Dynamic stylus shadow projected onto glass plane
    `<path data-part="stylus-shadow" class="fi-shadow-dot" d="${k.ring(MUG_GRAB_WORLD[0], MUG_GRAB_WORLD[1], 2.0, IPAD_TOP, P, 16)}"/>`,
    `</g>`,
  ].join("");

  // Chamfered aluminum iPad A16 unibody chassis
  addSlab("ipad", IPAD, IPAD_Z0, IPAD_H, { tone: "hi", crease: "lo" }, {
    steps: 6,
    bevel: 0.9,
    name: "ipad.chassis",
    owner: IOWN,
    inner: L(k.sideSeam(IPAD, IPAD_Z0 + IPAD_H * 0.52, P, 6), { tone: "faint" }),
    extra: screenSvg,
  });

  // Right-edge (+x) USB-C port collar boss (connects to Sync Dock at z = USBC_Z = 4.5)
  const usbcF = G.frameAlong([IPAD.x + IPAD.w, IPAD_C[1], USBC_Z], [1, 0, 0]);
  addDisc("ipad", usbcF, 0, 1.8, 1.45, { tone: "mid" }, { name: "ipad.usbcPort", owner: IOWN });

  // Back-centre (-y) Wi-Fi / HTTP /api/screen telemetry terminal stud on chassis wall
  const rfF = G.frameAlong([IPAD_C[0], IPAD.y, IPAD_Z0 + IPAD_H * 0.6], [0, -1, 0]);
  addDisc("ipad", rfF, 0, 1.4, 1.15, { tone: "mid" }, { name: "ipad.rfPort", owner: IOWN });
}

// ---------------------------------------------------------------------------
// 3. Back-Edge Mode Selector / Laptop Controller Rail (APP / PROBE / BOARD / CLOCK)
// ---------------------------------------------------------------------------
function buildControllerRail() {
  const COWN = "ctrl.rail";

  // Main brushed aluminum controller rail housing (sits squarely on bench plate z = 0..11)
  const topGroove = L(k.planOutline(k.insetPlan(CTRL, 2.2), CTRL_H, P, 4), { tone: "faint" });
  const cornerDots = D(k.corners(CTRL, 3.8).map(([x, y]) => at([x, y, CTRL_H])), { size: 0.42, tone: "mid" });
  addSlab("ctrl", CTRL, 0, CTRL_H, { tone: "mid" }, {
    steps: 5,
    bevel: 0.65,
    name: "ctrl.housing",
    owner: COWN,
    inner: L(k.sideSeam(CTRL, 3.2, P, 5), { tone: "faint" }) + L(k.sideSeam(CTRL, 7.8, P, 5), { tone: "faint" }),
    extra: topGroove + cornerDots,
  });

  // 4 tactile illuminated mode selector buttons (APP, PROBE, BOARD, CLOCK)
  CTRL_MODES.forEach((m, idx) => {
    const bezel = { x: m.x - 10.2, y: -74.6, w: 20.4, d: 11.4, r: 1.8 };
    const cap = k.insetPlan(bezel, 1.3);
    addSlab("ctrl", bezel, CTRL_H, 1.3, { tone: "lo" }, { steps: 3, name: `ctrl.btnBezel${idx}`, owner: COWN });

    const ledPos = at([cap.x + 2.5, cap.y + 2.4, CTRL_H + 2.6]);
    const lblMat = k.topMatrix([cap.x + cap.w * 0.52, cap.y + cap.d * 0.68], CTRL_H + 2.6, P, "x");
    const capExtra =
      `<circle class="fi-ctrl-led" cx="${ledPos[0].toFixed(1)}" cy="${ledPos[1].toFixed(1)}" r="1.15"/>` +
      k.faceTextSvg(lblMat, m.tag, { size: 2.55, tone: "hi", anchor: "middle" });
    const id = nameFor(`ctrl.btnCap${idx}`);
    const paths = k.slabOf(cap, CTRL_H + 1.3, 1.3, P, 3, 0.25);
    const shape = rec(A.slab(cap, CTRL_H + 1.3, 1.3, { name: id, owner: COWN }, 3));
    const capSvg = `<g class="fi-ctrl-btn" data-mode-btn="${idx}" data-active="${idx === 0 ? "true" : "false"}">${S(paths, { tone: "hi", crease: "lo" })}${capExtra}</g>`;
    put("ctrl", [m.x, -68.9, CTRL_H + 1.95], capSvg, { name: id, shapes: [shape] });
  });

  // 4-detent knurled rotary mode selector dial on right end of Controller Rail
  const dialR = 5.0;
  const dialZ = CTRL_H;
  const dialH = 3.8;
  const detents = k.radialTicks(DIAL_C[0], DIAL_C[1], dialR - 0.6, 16, 4, dialZ + dialH, [0.9, 1.8], P);
  const dialHub = L(k.ring(DIAL_C[0], DIAL_C[1], 1.25, dialZ + dialH, P, 14), { tone: "mid" });
  const initAng = -Math.PI * 0.75;
  const ptrTip = [DIAL_C[0] + Math.cos(initAng) * (dialR - 1.2), DIAL_C[1] + Math.sin(initAng) * (dialR - 1.2)];
  const ptrStart = [DIAL_C[0] + Math.cos(initAng) * 1.25, DIAL_C[1] + Math.sin(initAng) * 1.25];
  const dialExtra =
    L(k.knurl(DIAL_C[0], DIAL_C[1], dialR, dialZ + 0.5, dialZ + dialH - 0.4, 28, P, 0.3), { tone: "lo" }) +
    L(detents.minor, { tone: "lo" }) +
    L(detents.major, { tone: "mid" }) +
    dialHub +
    `<path data-part="dial-ptr" class="iso-line fi-dial-ptr" data-tone="lit" data-free="end" d="${k.lineOnTop(ptrStart, ptrTip, dialZ + dialH, P)}"/>`;
  addCyl("ctrl", DIAL_C[0], DIAL_C[1], dialR, dialZ, dialH, { tone: "hi", crease: "lo" }, {
    steps: 28,
    bevel: 0.4,
    name: "ctrl.dial",
    owner: COWN,
    extra: dialExtra,
  });

  // Port bosses on Controller Rail vertical faces
  const ports = [
    { name: "ctrl.portCamL", o: [CTRL.x, -74.5, CABLE_Z], d: [-1, 0, 0] },
    { name: "ctrl.portCamR", o: [CTRL.x + CTRL.w, -74.5, CABLE_Z], d: [1, 0, 0] },
    { name: "ctrl.portDobot", o: [-40, CTRL.y + CTRL.d, CABLE_Z], d: [0, 1, 0] },
    { name: "ctrl.portDock", o: [48, CTRL.y + CTRL.d, CABLE_Z], d: [0, 1, 0] },
    { name: "ctrl.portRf", o: [IPAD_C[0], CTRL.y + CTRL.d, 8.2], d: [0, 1, 0], r: 1.25, len: 1.8 },
  ];
  for (const p of ports) {
    const pf = G.frameAlong(p.o, p.d);
    addDisc("ctrl", pf, 0, p.len ?? 2.2, p.r ?? 1.5, { tone: "mid" }, { name: p.name, owner: COWN });
  }
}

// ---------------------------------------------------------------------------
// 4. Twin Logitech C920 Cameras on Slender Dual-Post Rail Brackets
// ---------------------------------------------------------------------------
const CAM_LENS_WORLD = {};

function buildDualPostCamera(tag, pos) {
  const [cx, cy] = pos;
  const OWNER = `cam.${tag}`;
  const postDx = 5.2;
  const postR = 1.65;

  // Machined twin-post base flange slab (z = 0..2.2) with 4 hex corner dots
  const basePlan = { x: cx - 9.5, y: cy - 5.2, w: 19.0, d: 10.4, r: 2.8 };
  const boltPts = k.corners(basePlan, 2.4).map(([x, y]) => at([x, y, 2.2]));
  addSlab("vision", basePlan, 0, 2.2, { tone: "lo" }, {
    steps: 4,
    bevel: 0.3,
    name: `cam.${tag}.flange`,
    owner: OWNER,
    extra: D(boltPts, { size: 0.42 }),
  });

  // Central cable junction block sitting between the two posts (z = 2.2..5.4) + rear USB port at z = CABLE_Z
  const junc = { x: cx - 3.0, y: cy - 4.2, w: 6.0, d: 8.4, r: 1.1 };
  addSlab("vision", junc, 2.2, 3.2, { tone: "mid" }, { steps: 3, name: `cam.${tag}.junc`, owner: OWNER });
  const usbF = G.frameAlong([cx, cy - 4.2, CABLE_Z], [0, -1, 0]);
  addDisc("vision", usbF, 0, 2.0, 1.45, { tone: "mid" }, { name: `cam.${tag}.usbPort`, owner: OWNER });

  // Mid-height stiffening tie-bar & top elevation carriage clamp
  const tieZ0 = 26.0;
  const tieH = 3.6;
  const clampZ0 = CAM_Z - 4.0; // 54.0
  const clampH = 8.0; // 54..62

  // Two slender parallel stainless posts (split cleanly around tie-bar and clamp block)
  for (const [sideIdx, sx] of [
    ["A", cx - postDx],
    ["B", cx + postDx],
  ]) {
    addCyl("vision", sx, cy, postR, 2.2, tieZ0 - 2.2, { tone: "mid", crease: "none" }, {
      steps: 18,
      name: `cam.${tag}.post${sideIdx}Lo`,
      owner: OWNER,
      inner: L(k.sideArc(sx, cy, postR, 14.0, P, 14), { tone: "faint" }),
    });
    addCyl("vision", sx, cy, postR, tieZ0 + tieH, clampZ0 - (tieZ0 + tieH), { tone: "mid", crease: "none" }, {
      steps: 18,
      name: `cam.${tag}.post${sideIdx}Mid`,
      owner: OWNER,
      inner: L(k.sideArc(sx, cy, postR, 42.0, P, 14), { tone: "faint" }),
    });
    addCyl("vision", sx, cy, postR, clampZ0 + clampH, CAM_TOP - 1.6 - (clampZ0 + clampH), { tone: "mid", crease: "none" }, {
      steps: 18,
      name: `cam.${tag}.post${sideIdx}Hi`,
      owner: OWNER,
    });
    addCyl("vision", sx, cy, postR + 0.55, CAM_TOP - 1.6, 1.6, { tone: "mid" }, {
      steps: 18,
      name: `cam.${tag}.cap${sideIdx}`,
      owner: OWNER,
    });
  }

  // Mid-span rail tie-bar collar
  const tiePlan = { x: cx - 7.8, y: cy - 3.2, w: 15.6, d: 6.4, r: 1.5 };
  addSlab("vision", tiePlan, tieZ0, tieH, { tone: "mid" }, {
    steps: 3,
    bevel: 0.25,
    name: `cam.${tag}.tieBar`,
    owner: OWNER,
    extra: D([at([cx - 2.4, cy + 3.2, tieZ0 + tieH / 2]), at([cx + 2.4, cy + 3.2, tieZ0 + tieH / 2])], { size: 0.38 }),
  });

  // Top elevation clamp block + outward knurled thumb screw
  const clampPlan = { x: cx - 8.4, y: cy - 4.4, w: 16.8, d: 8.8, r: 2.0 };
  addSlab("vision", clampPlan, clampZ0, clampH, { tone: "mid" }, {
    steps: 4,
    bevel: 0.4,
    name: `cam.${tag}.clamp`,
    owner: OWNER,
    extra: D([at([cx - 5.2, cy, clampZ0 + clampH]), at([cx + 5.2, cy, clampZ0 + clampH])], { size: 0.42 }),
  });

  const tsDir = tag === "L" ? [-1, 0, 0] : [1, 0, 0];
  const tsF = G.frameAlong([cx + tsDir[0] * 8.4, cy, CAM_Z], tsDir);
  addDisc("vision", tsF, 0, 2.0, 1.25, { tone: "mid", crease: "none" }, { name: `cam.${tag}.tsNeck`, owner: OWNER });
  const tsKnurl = k.fadedSvg(G.ribsOf(tsF, 2.0, 5.2, 2.4, 16, P, { fade: [0.08, 0.48], seams: true }), { tone: "lo" });
  addDisc("vision", tsF, 2.0, 5.2, 2.4, { tone: "mid" }, { name: `cam.${tag}.tsHead`, owner: OWNER, extra: tsKnurl });

  // Forward mount bracket arm + swivel ball joint
  const armPlan = { x: cx - 2.4, y: cy + 4.4, w: 4.8, d: 7.4, r: 1.2 };
  addSlab("vision", armPlan, CAM_Z - 2.1, 4.2, { tone: "mid" }, { steps: 3, name: `cam.${tag}.arm`, owner: OWNER });

  const ballC = [cx, cy + 13.2, CAM_Z];
  const ballPaths = G.sphereOf(ballC, 2.5, P, { steps: 20 });
  const ballShape = rec(A.ball(ballC, 2.5, { name: `cam.${tag}.ball`, owner: OWNER }));
  put("vision", ballC, S(ballPaths, { tone: "mid" }), { name: `cam.${tag}.ball`, shapes: [ballShape] });

  // Logitech C920 camera module aimed directly at iPad glass centre [4, 13, 7.2]
  const camPivot = G.add3(ballC, [0, 1.9, -1.5]);
  const aim = G.unit3(G.sub3([IPAD_C[0], IPAD_C[1], IPAD_TOP], camPivot));
  const camRight = G.unit3(G.cross3(aim, [0, 0, 1]));
  const camUp = G.unit3(G.cross3(camRight, aim));
  const camF = G.frameOf(camPivot, aim, camRight, camUp);

  const bodyPoly = rectPoly(-8.6, 8.6, -2.9, 2.9, 2.0, 3);
  const ledL = at(G.pointOf(camF, 5.5, -5.8, 0));
  const ledR = at(G.pointOf(camF, 5.5, 5.8, 0));
  const camLeds =
    `<circle data-cam-led="" class="fi-cam-led" cx="${ledL[0].toFixed(1)}" cy="${ledL[1].toFixed(1)}" r="1.05"/>` +
    `<circle data-cam-led="" class="fi-cam-led" cx="${ledR[0].toFixed(1)}" cy="${ledR[1].toFixed(1)}" r="1.05"/>`;
  addPrism("vision", camF, bodyPoly, 0, 5.4, { tone: "hi", crease: "lo" }, { name: `cam.${tag}.body`, owner: OWNER, extra: camLeds });

  // Stepped optical lens barrel + blue optical glass ring
  const lensProf = [
    [5.4, 2.85],
    [7.4, 2.85],
    [7.4, 2.2],
    [9.4, 2.2],
  ];
  const lensPaths = G.solidOf(lensProf, camF, P, { steps: 20 });
  const lensShape = rec(A.solid(camF, lensProf, { name: `cam.${tag}.lens`, owner: OWNER }));
  const lensGlass = L(G.circleOf(camF, 9.4, 1.5, P, 24), { tone: "blue" });
  put("vision", G.add3(camPivot, G.mul3(aim, 7.4)), S(lensPaths, { tone: "hi", crease: "lo" }) + lensGlass, {
    name: `cam.${tag}.lens`,
    shapes: [lensShape],
  });

  CAM_LENS_WORLD[tag] = G.add3(camPivot, G.mul3(aim, 9.4));
}

// ---------------------------------------------------------------------------
// 5. Dobot Magician End-Effector Arm & Lit Grounded Capacitive Stylus
// ---------------------------------------------------------------------------
function linkFrame(a, b) {
  const axis = G.unit3(G.sub3(b, a));
  const side = G.unit3(G.cross3([0, 0, 1], axis));
  const up = G.unit3(G.cross3(axis, side));
  return { F: G.frameOf(a, axis, side, up), len: G.len3(G.sub3(b, a)), axis, side, up };
}

function buildDobotTowerAndArm() {
  const OWNER = "dobot.base";

  // Front bench hold-down clamp securing Dobot mounting flange
  const clampFront = { x: -112, y: DOBOT_FLANGE.y + DOBOT_FLANGE.d, w: 14, d: 5.0, r: 1.3 };
  addSlab("dobot", clampFront, 0, DOBOT_Z0, { tone: "mid" }, { steps: 3, bevel: 0.3, name: "dobot.clampF", owner: OWNER });
  addSlab("dobot", { x: -111, y: DOBOT_BASE.y + DOBOT_BASE.d + 0.2, w: 12, d: 7.4, r: 1.1 }, DOBOT_Z0, 2.2, { tone: "mid" }, {
    steps: 3,
    name: "dobot.clampFTab",
    owner: OWNER,
    extra: D([at([-105, DOBOT_FLANGE.y + DOBOT_FLANGE.d + 2.4, DOBOT_Z0 + 2.2])], { size: 0.45 }),
  });

  // Mounting flange + main Dobot housing
  addSlab("dobot", DOBOT_FLANGE, 0, DOBOT_Z0, { tone: "lo" }, { steps: 5, bevel: 0.45, name: "dobot.plinth", owner: OWNER });
  const baseTopDetail =
    L(k.planOutline(k.insetPlan(DOBOT_BASE, 3.0), DOBOT_TOP, P, 5), { tone: "faint" }) +
    D(k.corners(DOBOT_BASE, 5.2).map(([x, y]) => at([x, y, DOBOT_TOP])), { size: 0.42 });
  addSlab("dobot", DOBOT_BASE, DOBOT_Z0, DOBOT_H, { tone: "mid" }, {
    steps: 5,
    bevel: 0.85,
    name: "dobot.housing",
    owner: OWNER,
    inner: L(k.sideSeam(DOBOT_BASE, DOBOT_Z0 + DOBOT_H * 0.5, P, 5), { tone: "faint" }),
    extra: baseTopDetail,
  });

  // Status LED bezel on front-left corner of Dobot deck
  const ledPos = [DOBOT_BASE.x + 5.8, DOBOT_BASE.y + DOBOT_BASE.d - 5.8];
  addCyl("dobot", ledPos[0], ledPos[1], 1.9, DOBOT_TOP, 1.2, { tone: "mid" }, {
    steps: 14,
    name: "dobot.led",
    owner: OWNER,
    extra: `<circle class="fi-led-green" cx="${at([ledPos[0], ledPos[1], DOBOT_TOP + 1.2])[0].toFixed(1)}" cy="${at([ledPos[0], ledPos[1], DOBOT_TOP + 1.2])[1].toFixed(1)}" r="1.2"/>`,
  });

  // Rear USB-serial port boss on -y face of DOBOT_FLANGE at z = CABLE_Z
  const comF = G.frameAlong([TURN_C[0], DOBOT_FLANGE.y, CABLE_Z], [0, -1, 0]);
  addDisc("dobot", comF, 0, 2.2, 1.45, { tone: "mid" }, { name: "dobot.comPort", owner: OWNER });

  // Turntable collar + rotating waist cylinder with degree ticks
  addCyl("dobot", TURN_C[0], TURN_C[1], TURN_R + 1.5, DOBOT_TOP, 2.0, { tone: "lo" }, { steps: 32, name: "dobot.turnCollar", owner: OWNER });
  const waistTicks = k.radialTicks(TURN_C[0], TURN_C[1], TURN_R - 0.7, 32, 4, TURN_TOP, [1.1, 2.1], P);
  addCyl("dobot", TURN_C[0], TURN_C[1], TURN_R, DOBOT_TOP + 2.0, TURN_TOP - (DOBOT_TOP + 2.0), { tone: "mid" }, {
    steps: 32,
    bevel: 0.6,
    name: "dobot.turntable",
    owner: OWNER,
    inner: L(k.sideArc(TURN_C[0], TURN_C[1], TURN_R, DOBOT_TOP + 5.5, P, 24), { tone: "faint" }),
    extra: L(waistTicks.minor, { tone: "lo" }) + L(waistTicks.major, { tone: "mid" }),
  });

  // Shoulder pedestal + twin yoke cheeks + servo motor drum
  const ped = { x: TURN_C[0] - 8.2, y: TURN_C[1] - 8.5, w: 16.4, d: 17.0, r: 2.6 };
  addSlab("dobot", ped, TURN_TOP, 6.0, { tone: "mid" }, { steps: 4, bevel: 0.45, name: "dobot.pedestal", owner: OWNER });
  const shF = G.frameAlong(SHOULDER, [0, 1, 0]);
  addDisc("dobot", shF, -10.5, -8.5, 4.4, { tone: "mid" }, { name: "dobot.shCapBack", owner: OWNER });
  addSlab("dobot", { x: TURN_C[0] - 6.4, y: TURN_C[1] - 8.5, w: 12.8, d: 5.2, r: 2.0 }, TURN_TOP + 6.0, 11.2, { tone: "mid" }, {
    steps: 4,
    bevel: 0.35,
    name: "dobot.cheekBack",
    owner: OWNER,
  });
  addDisc("dobot", shF, -3.3, 3.3, 4.5, { tone: "hi", crease: "lo" }, { name: "dobot.shAxle", owner: "dobot.arm" });
  addSlab("dobot", { x: TURN_C[0] - 6.4, y: TURN_C[1] + 3.3, w: 12.8, d: 5.2, r: 2.0 }, TURN_TOP + 6.0, 11.2, { tone: "mid" }, {
    steps: 4,
    bevel: 0.35,
    name: "dobot.cheekFront",
    owner: OWNER,
    extra: D([at([TURN_C[0] - 3.0, TURN_C[1] + 5.9, TURN_TOP + 17.2]), at([TURN_C[0] + 3.0, TURN_C[1] + 5.9, TURN_TOP + 17.2])], { size: 0.4 }),
  });
  addDisc("dobot", shF, 8.5, 11.0, 4.9, { tone: "hi", crease: "lo" }, {
    name: "dobot.shDrumFront",
    owner: OWNER,
    extra: D(G.dotsOf(shF, 11.0, 3.2, 6, P, { all: true }), { size: 0.4 }),
  });

  // Articulated arm & end-effector at rest pose (rebuilt smoothly per frame in live JS)
  const AOWN = "dobot.arm";
  const { shoulder, elbow, wrist, tip, ux, uy } = REST_IK;

  const upL = linkFrame(shoulder, elbow);
  const upPoly = rectPoly(-2.5, 2.5, -2.9, 2.9, 0.95, 3);
  const upPaths = G.prismOf(upL.F, upPoly, 4.5, upL.len - 4.6, P);
  const upShape = rec(A.prism(upL.F, upPoly, 4.5, upL.len - 4.6, { name: "dobot.upperArm", owner: AOWN }));
  put("dobot", G.lerp3(shoulder, elbow, 0.5), `<g data-arm="upper">${S(upPaths, { tone: "hi", crease: "lo" })}</g>`, {
    name: "dobot.upperArm",
    shapes: [upShape],
  });

  // Parallel linkage tie-rod behind upper arm
  const parOff = G.mul3(upL.up, 5.65);
  const pA = G.add3(shoulder, parOff);
  const pB = G.add3(elbow, parOff);
  const parL = linkFrame(pA, pB);
  const parPaths = G.disc(0, parL.len, 1.05, parL.F, P, { steps: 14 });
  const parShape = rec(A.disc(parL.F, 0, parL.len, 1.05, { name: "dobot.tieRod", owner: AOWN }));
  put("dobot", G.lerp3(pA, pB, 0.5), `<g data-arm="tie">${S(parPaths, { tone: "mid", crease: "none" })}</g>`, {
    name: "dobot.tieRod",
    shapes: [parShape],
  });

  // Elbow servo drum
  const elF = G.frameAlong(elbow, [-uy, ux, 0]);
  const elPaths = G.disc(-5.6, 5.6, 4.6, elF, P, { steps: 22 });
  const elDots = D(G.dotsOf(elF, 5.6, 2.9, 6, P, { all: true }), { size: 0.4 });
  const elShape = rec(A.disc(elF, -5.6, 5.6, 4.6, { name: "dobot.elbowDrum", owner: AOWN }));
  put("dobot", elbow, `<g data-arm="elbow">${S(elPaths, { tone: "hi", crease: "lo" })}${elDots}</g>`, {
    name: "dobot.elbowDrum",
    shapes: [elShape],
  });

  // Forearm beam
  const foreL = linkFrame(elbow, wrist);
  const forePoly = rectPoly(-2.2, 2.2, -2.3, 2.3, 0.8, 2);
  const forePaths = G.prismOf(foreL.F, forePoly, 4.6, foreL.len - 3.4, P);
  const foreShape = rec(A.prism(foreL.F, forePoly, 4.6, foreL.len - 3.4, { name: "dobot.forearm", owner: AOWN }));
  put("dobot", G.lerp3(elbow, wrist, 0.5), `<g data-arm="forearm">${S(forePaths, { tone: "hi", crease: "lo" })}</g>`, {
    name: "dobot.forearm",
    shapes: [foreShape],
  });

  // Rigid vertical end-effector head group (translates with translateAlong)
  const [tx, ty, tz] = tip;
  const wrF = G.frameAlong(wrist, [0, 1, 0]);
  addDisc("dobot", wrF, -4.1, 4.1, 3.4, { tone: "mid" }, {
    name: "dobot.wrist",
    owner: AOWN,
    group: "head",
    steps: 20,
    extra: D(G.dotsOf(wrF, 4.1, 2.0, 4, P, { all: true }), { size: 0.38 }),
  });

  const holderL = linkFrame([wrist[0], wrist[1], tz + WRIST_DZ], [tx, ty, tz + WRIST_DZ]);
  addPrism("dobot", holderL.F, rectPoly(-2.2, 2.2, -2.1, 2.1, 0.75, 2), 3.4, holderL.len - 4.2, { tone: "mid" }, {
    name: "dobot.penArm",
    owner: AOWN,
    group: "head",
  });

  // End-effector pen clamp block + front knurled thumb screw
  const clampPlan = { x: tx - 4.2, y: ty - 4.2, w: 8.4, d: 8.4, r: 2.2 };
  addSlab("dobot", clampPlan, tz + 15.8, 8.4, { tone: "mid" }, {
    steps: 4,
    bevel: 0.4,
    name: "dobot.penClamp",
    owner: AOWN,
    group: "head",
  });

  const thumbF = G.frameAlong([tx, ty + 4.2, tz + WRIST_DZ], [0, 1, 0]);
  addDisc("dobot", thumbF, 0, 2.2, 1.3, { tone: "mid", crease: "none" }, { name: "dobot.thumbNeck", owner: AOWN, group: "head" });
  const knurlRibs = k.fadedSvg(G.ribsOf(thumbF, 2.2, 5.8, 2.55, 16, P, { fade: [0.08, 0.48], seams: true }), { tone: "lo" });
  addDisc("dobot", thumbF, 2.2, 5.8, 2.55, { tone: "mid" }, {
    name: "dobot.thumbHead",
    owner: AOWN,
    group: "head",
    extra: knurlRibs,
  });

  // THE ONE LIT ACCENT (lit: true): Grounded capacitive stylus (nib + lower barrel, foil collar, upper shaft)
  const nibF = G.frameOf([tx, ty, tz], [0, 0, 1], [1, 0, 0], [0, 1, 0]);
  const lowerProf = [
    [0, 0.75],
    [0.55, 1.4, 1],
    [2.4, 1.72, 1],
    [2.8, 2.0],
    [15.8, 2.0],
  ];
  const lowerPaths = G.solidOf(lowerProf, nibF, P, { steps: 20, smooth: { rows: 3 } });
  const lowerShape = rec(A.solid(nibF, lowerProf, { name: "dobot.stylusLower", owner: AOWN }));
  put("dobot", [tx, ty, tz + 7.9], S(lowerPaths, { tone: "hi", lit: true, crease: "lo", inner: L(k.sideArc(tx, ty, 2.0, tz + 5.2, P, 16), { tone: "lo" }) }), {
    name: "dobot.stylusLower",
    shapes: [lowerShape],
    group: "head",
  });

  addCyl("dobot", tx, ty, 2.4, tz + 24.2, 2.3, { tone: "hi", lit: true }, {
    steps: 22,
    name: "dobot.stylusCollar",
    owner: AOWN,
    group: "head",
  });
  addCyl("dobot", tx, ty, 1.8, tz + 26.5, 9.0, { tone: "hi", lit: true }, {
    steps: 22,
    bevel: 0.32,
    name: "dobot.stylusUpper",
    owner: AOWN,
    group: "head",
  });
}

// ---------------------------------------------------------------------------
// 6. Right-Side Compact USB-C / Grounding Sync Dock
// ---------------------------------------------------------------------------
function buildSyncDock() {
  const DOWN = "dock.hub";
  const topGroove = L(k.planOutline(k.insetPlan(DOCK, 2.4), DOCK_H, P, 4), { tone: "faint" });
  const screws = D(k.corners(DOCK, 4.0).map(([x, y]) => at([x, y, DOCK_H])), { size: 0.42, tone: "mid" });
  addSlab("dock", DOCK, 0, DOCK_H, { tone: "mid" }, {
    steps: 4,
    bevel: 0.55,
    name: "dock.body",
    owner: DOWN,
    inner: L(k.sideSeam(DOCK, DOCK_H * 0.5, P, 4), { tone: "faint" }),
    extra: topGroove + screws,
  });

  // Knurled capacitive grounding binding post on right half of dock
  const gp = [DOCK.x + 15.8, DOCK.y + 14.5];
  addCyl("dock", gp[0], gp[1], 3.4, DOCK_H, 1.2, { tone: "lo" }, { steps: 20, name: "dock.gndBase", owner: DOWN });
  const gndKnurl = L(k.knurl(gp[0], gp[1], 2.5, DOCK_H + 1.2, DOCK_H + 4.4, 18, P, 0.25), { tone: "lo" });
  addCyl("dock", gp[0], gp[1], 2.5, DOCK_H + 1.2, 3.2, { tone: "hi", crease: "lo" }, {
    steps: 20,
    bevel: 0.25,
    name: "dock.gndNut",
    owner: DOWN,
    extra: gndKnurl + L(k.ring(gp[0], gp[1], 1.1, DOCK_H + 4.4, P, 14), { tone: "mid" }),
  });

  // Illuminated HTTP /api/screen sync LED bezel on front-left corner of dock
  const led = [DOCK.x + 7.2, DOCK.y + 9.2];
  addCyl("dock", led[0], led[1], 2.0, DOCK_H, 1.1, { tone: "mid" }, {
    steps: 16,
    name: "dock.syncLed",
    owner: DOWN,
    extra: `<circle data-part="dock-led" class="fi-led-blue" cx="${at([led[0], led[1], DOCK_H + 1.1])[0].toFixed(1)}" cy="${at([led[0], led[1], DOCK_H + 1.1])[1].toFixed(1)}" r="1.25"/>`,
  });

  // USB-C port boss on -x face facing iPad (z = USBC_Z = 4.5)
  const usbcF = G.frameAlong([DOCK.x, IPAD_C[1], USBC_Z], [-1, 0, 0]);
  addDisc("dock", usbcF, 0, 1.8, 1.45, { tone: "mid" }, { name: "dock.usbcPort", owner: DOWN });

  // Sync cable port boss on -y rear face (z = CABLE_Z = 3.2)
  const rearF = G.frameAlong([DOCK.x + DOCK.w / 2, DOCK.y, CABLE_Z], [0, -1, 0]);
  addDisc("dock", rearF, 0, 2.0, 1.45, { tone: "mid" }, { name: "dock.rearPort", owner: DOWN });
}

// ---------------------------------------------------------------------------
// 7. Routed Bench Cables (kit/tube.mjs) + Cable Clamps + HTTP Control Wire
// ---------------------------------------------------------------------------
function buildCablesAndTelemetry() {
  // Two low-profile bench cable clamps along the clean y = -47.0 mid-bench channel
  const clampXs = [-68, 72];
  const clampThick = 3.8;
  clampXs.forEach((cx, i) => {
    const plan = { x: cx - clampThick / 2, y: -50.2, w: clampThick, d: 6.4, r: 0.85 };
    addSlab("cables", plan, 0, 4.8, { tone: "mid" }, {
      steps: 3,
      bevel: 0.25,
      name: `cables.clamp${i}`,
      owner: `cables.clamp${i}`,
      extra: D([at([cx, -48.8, 4.8]), at([cx, -45.2, 4.8])], { size: 0.36 }),
    });
  });

  function addCable(name, control, { clamps = [], zPlane = CABLE_Z } = {}) {
    const route = control.length === 2 ? G.resample(control, 2.5) : G.fillet(control, CABLE_BEND, 12, { P, tube: CABLE_R });
    const total = G.pathLength(route);
    const gaps = [];
    const touch = [];
    for (const cx of clamps) {
      const hits = crossingsOf(route, [cx, -47.0, zPlane], [1, 0, 0], 5.0);
      for (const s of hits) {
        gaps.push([Math.max(0, s - clampThick / 2), Math.min(total, s + clampThick / 2)]);
      }
      touch.push(`cables.clamp${clampXs.indexOf(cx)}`);
    }
    const id = nameFor(name);
    R.route(id, route, CABLE_R, { owner: id, limp: true, gaps, touch, bundle: "bench.harness", ends: [true, true] });
    tubePieces(route, CABLE_R, P, { maxLength: 28, spacing: 2.8, gaps, caps: true }).forEach((part, idx) => {
      put("cables", part.mid, tubeSvg(part, { tone: "mid" }), {
        name: `${id}:${idx}`,
        route: id,
        chunk: idx,
        shapes: [A.tube(part.points, part.radii)],
      });
    });
  }

  // Cable 1: Left C920 USB -> Controller Rail -x port
  addCable("cable.camLeft", [
    [CAM_L[0], CAM_L[1] - 6.2, CABLE_Z],
    [CAM_L[0], -74.5, CABLE_Z],
    [CTRL.x - 2.2, -74.5, CABLE_Z],
  ]);

  // Cable 2: Right C920 USB -> Controller Rail +x port
  addCable("cable.camRight", [
    [CAM_R[0], CAM_R[1] - 6.2, CABLE_Z],
    [CAM_R[0], -74.5, CABLE_Z],
    [CTRL.x + CTRL.w + 2.2, -74.5, CABLE_Z],
  ]);

  // Cable 3: Dobot Magician USB-Serial -> clean y=-47 channel -> Controller Rail front-left port
  addCable(
    "cable.dobotSerial",
    [
      [TURN_C[0], DOBOT_FLANGE.y - 2.2, CABLE_Z],
      [TURN_C[0], -47.0, CABLE_Z],
      [-40, -47.0, CABLE_Z],
      [-40, CTRL.y + CTRL.d + 2.2, CABLE_Z],
    ],
    { clamps: [-68] },
  );

  // Cable 4: Right Sync Dock -> clean y=-47 channel (45-deg gentle turns avoid foreshortened ellipse cusp) -> Controller Rail
  addCable(
    "cable.dockSync",
    [
      [DOCK.x + DOCK.w / 2, DOCK.y - 2.0, CABLE_Z],
      [DOCK.x + DOCK.w / 2, -35.0, CABLE_Z],
      [96.0, -47.0, CABLE_Z],
      [56.0, -47.0, CABLE_Z],
      [48.0, -52.0, CABLE_Z],
      [48.0, CTRL.y + CTRL.d + 2.2, CABLE_Z],
    ],
    { clamps: [72] },
  );

  // Cable 5: iPad USB-C -> Right Sync Dock USB-C (clean horizontal link at z = 4.5)
  addCable(
    "cable.ipadUsbc",
    [
      [IPAD.x + IPAD.w + 1.8, IPAD_C[1], USBC_Z],
      [DOCK.x - 1.8, IPAD_C[1], USBC_Z],
    ],
    { zPlane: USBC_Z },
  );

  // Animated HTTP /api/screen wireless control wire arching from Controller Rail RF port -> iPad RF port
  const rfFrom = [IPAD_C[0], CTRL.y + CTRL.d + 1.8, 8.2];
  const rfTo = [IPAD_C[0], IPAD.y - 1.4, IPAD_Z0 + IPAD_H * 0.6];
  const rfVia = [
    [IPAD_C[0], -51.5, 13.8],
    [IPAD_C[0], -40.5, 13.2],
  ];
  const rfWire = k.wireSvg(at(rfFrom), at(rfTo), {
    via: rfVia.map(at),
    tone: "blue",
    dashed: true,
    flow: true,
    ends: "both",
    size: 1.35,
  });
  put("telemetry", [IPAD_C[0], -46, 15], `<g data-part="rf-wire" class="fi-rf-wire">${rfWire}</g>`, {
    name: "telemetry.httpScreen",
    bias: 5,
    shapes: [A.tube([rfFrom, ...rfVia, rfTo], 0.45)],
  });
}

// ---------------------------------------------------------------------------
// 8. Optical Sightline Frustums Overlay (illuminates in Modes 3 & 4)
// ---------------------------------------------------------------------------
function buildOpticalOverlay() {
  const lLens = at(CAM_LENS_WORLD.L);
  const rLens = at(CAM_LENS_WORLD.R);
  const cPts = BOARD_CORNERS_WORLD.map(at);
  const clkPt = at([GLASS.x + GLASS.w / 2, GLASS.y + 40.5, IPAD_TOP]);

  const frustumFor = (lens) => {
    const rays = cPts
      .map((pt) => `<line class="fi-frustum-ray" x1="${lens[0].toFixed(1)}" y1="${lens[1].toFixed(1)}" x2="${pt[0].toFixed(1)}" y2="${pt[1].toFixed(1)}"/>`)
      .join("");
    // True convex hull of lens + 4 board corners -> single non-self-intersecting light cone!
    const poly = k.pathOf(G.hullOf([lens, ...cPts]), true);
    return `<path class="fi-frustum-fill" d="${poly}"/>${rays}`;
  };

  // Mode 4 latency optical clock sightlines (from both C920 lenses to central ArUco clock + data pulse to rail!)
  const camLBase = at([CAM_L[0], CAM_L[1] - 6.2, CABLE_Z]);
  const camLMid = at([CAM_L[0], -74.5, CABLE_Z]);
  const railPortL = at([CTRL.x - 2.2, -74.5, CABLE_Z]);
  const camRBase = at([CAM_R[0], CAM_R[1] - 6.2, CABLE_Z]);
  const camRMid = at([CAM_R[0], -74.5, CABLE_Z]);
  const railPortR = at([CTRL.x + CTRL.w + 2.2, -74.5, CABLE_Z]);

  const boardOptics = [
    `<g data-part="optics-board" class="fi-optics" style="opacity:0">`,
    frustumFor(lLens),
    frustumFor(rLens),
    `<circle class="fi-blue-dot" cx="${lLens[0].toFixed(1)}" cy="${lLens[1].toFixed(1)}" r="1.4"/>`,
    `<circle class="fi-blue-dot" cx="${rLens[0].toFixed(1)}" cy="${rLens[1].toFixed(1)}" r="1.4"/>`,
    `</g>`,
  ].join("");

  const latencyOptics = [
    `<g data-part="optics-latency" class="fi-optics" style="opacity:0">`,
    `<path class="fi-clk-beam" d="${k.pathOf([clkPt, lLens])}"/>`,
    `<path class="fi-clk-beam" d="${k.pathOf([clkPt, rLens])}"/>`,
    `<path class="fi-clk-pulse-wire" d="${k.pathOf([camLBase, camLMid, railPortL])}"/>`,
    `<path class="fi-clk-pulse-wire" d="${k.pathOf([camRBase, camRMid, railPortR])}"/>`,
    `<circle class="fi-blue-dot" cx="${clkPt[0].toFixed(1)}" cy="${clkPt[1].toFixed(1)}" r="1.5"/>`,
    `<circle class="fi-blue-dot" cx="${lLens[0].toFixed(1)}" cy="${lLens[1].toFixed(1)}" r="1.4"/>`,
    `<circle class="fi-blue-dot" cx="${rLens[0].toFixed(1)}" cy="${rLens[1].toFixed(1)}" r="1.4"/>`,
    `</g>`,
  ].join("");

  return boardOptics + latencyOptics;
}

// ---------------------------------------------------------------------------
// Assemble scene, settle true depth keys, and audit!
// ---------------------------------------------------------------------------
buildBenchBase();
buildControllerRail();
buildDualPostCamera("L", CAM_L);
buildDualPostCamera("R", CAM_R);
buildDobotTowerAndArm();
buildIpadInstrument();
buildSyncDock();
buildCablesAndTelemetry();

A.settle(R, P);
R.items.sort((a, b) => a.key - b.key);

// Audit when --audit flag is passed
A.auditOrExit(R, P);

const svgBody = [...R.items.map((item) => item.svg), buildOpticalOverlay()];

const svg = k.figureSvg({
  width: WIDTH,
  height: HEIGHT,
  label:
    "Isometric figure showing one consumer 11-inch iPad A16 mounted on a bench mat replacing four lab instruments inside one locked full-screen Safari viewport: Touch Metrology, Capacitive Z-Bed Probe, ChArUco Calibration Board, and Optical Latency Clock, surrounded by a Dobot Magician stylus arm, twin Logitech C920 stereo cameras on dual-post rail brackets, a back-edge mode selector rail, and a USB-C sync dock.",
  body: svgBody,
});

// ---------------------------------------------------------------------------
// Live Interactive Controller & Calm Eased Motion
// ---------------------------------------------------------------------------
const DATA = {
  P,
  SHOULDER,
  ARM_L1,
  ARM_L2,
  WRIST_BACK,
  WRIST_DZ,
  TAP_Z,
  HOVER_Z,
  PROBE_START_Z,
  REST_TIP,
  PARK_TIP,
  IPAD_TOP,
  GLASS,
  DIAL_C,
  CTRL_H,
  MUG_GRAB_LOCAL,
  MUG_GRAB_WORLD,
  PROBE_PTS_LOCAL,
  CLOCK_PATTERNS,
};

const live = `
const DATA = ${JSON.stringify(DATA)};
const P = DATA.P;
const isoRoot = document.querySelector(".iso");
const demoRoot = document.querySelector(".iso-figure");
const stage = document.querySelector(".iso-stage");
const svg = stage.querySelector("svg");
const readoutEl = document.querySelector("[data-readout]");
const statusEl = document.querySelector("[data-status]");
const screenLayers = [0, 1, 2, 3].map((i) => svg.querySelector('[data-screen="' + i + '"]'));
const ctrlBtns = [0, 1, 2, 3].map((i) => svg.querySelector('[data-mode-btn="' + i + '"]'));
const keyCards = [0, 1, 2, 3].map((i) => document.querySelector('[data-mode-card="' + i + '"]'));
const camLeds = [...svg.querySelectorAll('[data-cam-led]')];
const headNodes = [...svg.querySelectorAll('[data-group="head"]')];
const armUpperEl = svg.querySelector('[data-arm="upper"]');
const armTieEl = svg.querySelector('[data-arm="tie"]');
const armElbowEl = svg.querySelector('[data-arm="elbow"]');
const armForeEl = svg.querySelector('[data-arm="forearm"]');
const stylusShadow = svg.querySelector('[data-part="stylus-shadow"]');
const dialPtr = svg.querySelector('[data-part="dial-ptr"]');
const rfWire = svg.querySelector('[data-part="rf-wire"]');
const dockLed = svg.querySelector('[data-part="dock-led"]');
const opticsBoard = svg.querySelector('[data-part="optics-board"]');
const opticsLatency = svg.querySelector('[data-part="optics-latency"]');
const ipadHit = svg.querySelector('[data-part="ipad-hit"]');

// Mode-specific dynamic screen elements
const appTouch = svg.querySelector('[data-part="app-touch"]');
const appRipple = svg.querySelector('[data-part="app-ripple"]');
const appErrVec = svg.querySelector('[data-part="app-err-vec"]');
const appErrHud = svg.querySelector('[data-part="app-err-hud"]');
const appVecLbl = svg.querySelector('[data-part="app-vec-lbl"]');
const probePtsEls = DATA.PROBE_PTS_LOCAL.map((_, i) => svg.querySelector('[data-probe-pt="' + i + '"]'));
const probePulse = svg.querySelector('[data-part="probe-pulse"]');
const probeZBar = svg.querySelector('[data-part="probe-z-bar"]');
const probeStepLbl = svg.querySelector('[data-part="probe-step-lbl"]');
const clkIdHud = svg.querySelector('[data-part="clk-id-hud"]');
const clkSlotTxt = svg.querySelector('[data-part="clk-slot-txt"]');
const clkArc = svg.querySelector('[data-part="clk-arc"]');
const clkHandDot = svg.querySelector('[data-part="clk-hand-dot"]');
const clkCells = Array.from({ length: 16 }, (_, i) => svg.querySelector('[data-clk-cell="' + i + '"]'));

const btnNext = document.querySelector('[data-act="next"]');
const btnPause = document.querySelector('[data-act="pause"]');
const btnTheme = document.querySelector('[data-act="theme"]');
const still = matchMedia("(prefers-reduced-motion: reduce)");

const MODES = [
  {
    key: "app",
    name: "1 · Touch Metrology (app)",
    readout: "REPLACES €20K MOCAP RIG · 0.096 MM/PX · ZERO HUMAN IN LOOP",
    dialAngle: -Math.PI * 0.75,
  },
  {
    key: "probe",
    name: "2 · Capacitive Z-Bed Probe (probe)",
    readout: "REPLACES FORCE/TOUCH SENSOR · 5-PT PLANE FIT · 0.1 MM FINE STEP",
    dialAngle: -Math.PI * 0.25,
  },
  {
    key: "board",
    name: "3 · ChArUco Calibration Board (board)",
    readout: "REPLACES PRINTED TARGET · SAME VIEWPORT · DUAL C920 3D POSE",
    dialAngle: Math.PI * 0.25,
  },
  {
    key: "latency",
    name: "4 · Optical Latency Clock (latency)",
    readout: "REPLACES HARDWARE GENLOCK · MEASURED >5S -> 246 MS ON JETSON",
    dialAngle: Math.PI * 0.75,
  },
];

// --- Inline 3D prism / cylinder builder for smooth Dobot Magician IK ---
const CAM = cameraOf(P);
const VIEW = [CAM.cosA * CAM.cosE, CAM.sinA * CAM.cosE, CAM.sinE];
const LIGHT = (() => {
  const a = (P.azimuth - 36) * Math.PI / 180;
  const e = 46 * Math.PI / 180;
  return [Math.cos(a) * Math.cos(e), Math.sin(a) * Math.cos(e), Math.sin(e)];
})();
const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul3 = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit3 = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const hull2 = (pts) => {
  const s = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], hi = [];
  for (const p of s) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
  for (let i = s.length - 1; i >= 0; i--) { const p = s[i]; while (hi.length >= 2 && cross(hi[hi.length - 2], hi[hi.length - 1], p) <= 0) hi.pop(); hi.push(p); }
  return [...lo.slice(0, -1), ...hi.slice(0, -1)];
};

function prismLivePaths(a, b, hw, hh, inset0, inset1) {
  const dv = sub3(b, a);
  const len = Math.hypot(dv[0], dv[1], dv[2]) || 1;
  const ax = mul3(dv, 1 / len);
  const side = unit3(cross3([0, 0, 1], ax));
  const up = unit3(cross3(ax, side));
  const o0 = add3(a, mul3(ax, inset0));
  const o1 = add3(a, mul3(ax, Math.max(inset0 + 1, len - inset1)));
  const corners = [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]];
  const ring0 = corners.map(([u, v]) => add3(o0, add3(mul3(side, u), mul3(up, v))));
  const ring1 = corners.map(([u, v]) => add3(o1, add3(mul3(side, u), mul3(up, v))));
  const s0 = ring0.map((p) => iso(p, P));
  const s1 = ring1.map((p) => iso(p, P));
  const fill = pathOf(hull2([...s0, ...s1]), true);
  const shades = [[], [], [], []];
  let top = "", crease = "";
  const faceNormals = [mul3(up, -1), side, up, mul3(side, -1)];
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4;
    const n = faceNormals[i];
    if (dot3(n, VIEW) <= 0) continue;
    const q = pathOf([s0[i], s0[j], s1[j], s1[i]], true);
    if (n[2] > 0.55) top += q;
    else {
      const sh = Math.min(3, Math.max(0, Math.floor(((dot3(n, LIGHT) + 1) / 2) * 4)));
      shades[sh].push(q);
    }
    crease += pathOf([s0[i], s1[i]]);
  }
  for (const [sign, ring] of [[-1, s0], [1, s1]]) {
    const n = mul3(ax, sign);
    if (dot3(n, VIEW) <= 0.02) continue;
    const sh = Math.min(3, Math.max(0, Math.floor(((dot3(n, LIGHT) + 1) / 2) * 4)));
    shades[sh].push(pathOf(ring, true));
  }
  return { fill, outline: fill, top, crease, shades: shades.map((arr) => arr.join("")) };
}

function cylLivePaths(centre, axis, halfL, r, steps = 16) {
  const ax = unit3(axis);
  const ref = Math.abs(ax[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
  const u = unit3(cross3(ref, ax));
  const v = unit3(cross3(ax, u));
  const c0 = add3(centre, mul3(ax, -halfL));
  const c1 = add3(centre, mul3(ax, halfL));
  const r0 = [], r1 = [];
  for (let i = 0; i < steps; i++) {
    const ang = (i / steps) * Math.PI * 2;
    const off = add3(mul3(u, Math.cos(ang) * r), mul3(v, Math.sin(ang) * r));
    r0.push(iso(add3(c0, off), P));
    r1.push(iso(add3(c1, off), P));
  }
  const fill = pathOf(hull2([...r0, ...r1]), true);
  const shades = [[], [], [], []];
  for (let i = 0; i < steps; i++) {
    const j = (i + 1) % steps;
    const ang = ((i + 0.5) / steps) * Math.PI * 2;
    const n = add3(mul3(u, Math.cos(ang)), mul3(v, Math.sin(ang)));
    if (dot3(n, VIEW) <= 0) continue;
    const sh = Math.min(3, Math.max(0, Math.floor(((dot3(n, LIGHT) + 1) / 2) * 4)));
    shades[sh].push(pathOf([r0[i], r0[j], r1[j], r1[i]], true));
  }
  const capDir = dot3(ax, VIEW) >= 0 ? 1 : -1;
  const capRing = capDir > 0 ? r1 : r0;
  const top = pathOf(capRing, true);
  const capC = capDir > 0 ? c1 : c0;
  const dots = [];
  for (let i = 0; i < 6; i++) {
    const ang = (i / 6) * Math.PI * 2;
    const pt = add3(capC, add3(mul3(u, Math.cos(ang) * r * 0.62), mul3(v, Math.sin(ang) * r * 0.62)));
    dots.push(iso(pt, P));
  }
  return { fill, outline: fill, top, crease: top, shades: shades.map((a) => a.join("")), dots };
}

function updateSolidDom(wrap, paths, dots) {
  const solid = wrap.querySelector(".iso-solid");
  if (!solid) return;
  const fillEl = solid.querySelector(".iso-fill");
  const topEl = solid.querySelector(".iso-top");
  const edgeEl = solid.querySelector(".iso-edge");
  const creaseEl = solid.querySelector(".iso-crease");
  if (fillEl) fillEl.setAttribute("d", paths.fill);
  if (topEl) topEl.setAttribute("d", paths.top);
  if (edgeEl) edgeEl.setAttribute("d", paths.outline);
  if (creaseEl) creaseEl.setAttribute("d", paths.crease || "");
  for (let s = 0; s < 4; s++) {
    let sh = solid.querySelector('.iso-shade[data-shade="' + s + '"]');
    if (paths.shades[s]) {
      if (!sh) {
        sh = document.createElementNS("http://www.w3.org/2000/svg", "path");
        sh.setAttribute("class", "iso-shade");
        sh.setAttribute("data-shade", String(s));
        solid.insertBefore(sh, topEl || edgeEl);
      }
      sh.setAttribute("d", paths.shades[s]);
    } else if (sh) {
      sh.setAttribute("d", "");
    }
  }
  if (dots) {
    const circs = wrap.querySelectorAll(".iso-dots circle");
    dots.forEach(([x, y], idx) => {
      if (circs[idx]) { circs[idx].setAttribute("cx", x.toFixed(1)); circs[idx].setAttribute("cy", y.toFixed(1)); }
    });
  }
}

function solveArm(tip) {
  const [tx, ty, tz] = tip;
  const sh = DATA.SHOULDER;
  const wrist = [tx - DATA.WRIST_BACK, ty, tz + DATA.WRIST_DZ];
  const dx = wrist[0] - sh[0], dy = wrist[1] - sh[1];
  const rw = Math.hypot(dx, dy) || 1;
  const ux = dx / rw, uy = dy / rw;
  const dz = wrist[2] - sh[2];
  const d = Math.min(DATA.ARM_L1 + DATA.ARM_L2 - 1, Math.max(Math.abs(DATA.ARM_L1 - DATA.ARM_L2) + 1, Math.hypot(rw, dz)));
  const cosA = Math.min(1, Math.max(-1, (DATA.ARM_L1 ** 2 + d * d - DATA.ARM_L2 ** 2) / (2 * DATA.ARM_L1 * d)));
  const alpha = Math.atan2(dz, rw) + Math.acos(cosA);
  const er = DATA.ARM_L1 * Math.cos(alpha);
  const elbow = [sh[0] + ux * er, sh[1] + uy * er, sh[2] + DATA.ARM_L1 * Math.sin(alpha)];
  return { ux, uy, shoulder: sh, elbow, wrist };
}

// --- Live state ---
// Probe mode needs 5 * 2.05 = 10.25 s for all 5 contacts; give it 10.5 s in the auto-tour.
const TOUR_PERIODS_S = [4.5, 10.5, 4.5, 4.5];
let mode = 0;
let modeClock = 0;
let clockElapsed = 0;
let tourClock = 0;
let motionPaused = false;
let tourManuallyStopped = false;
let touring = !still.matches;
let visible = true;
let frame = 0;
let lastTs = 0;

// Smooth eased visual channels
let tipNow = [...DATA.REST_TIP];
let dialAngle = MODES[0].dialAngle;
let screenAlpha = [1, 0, 0, 0];
let boardOpticsA = 0;
let latencyOpticsA = 0;
let rfPulse = 0.7;
let probeVisited = [true, false, false, false, false];
let lastClkId = -1;

// Representative sub-mm tap offsets for Mode 1 Touch Metrology
const APP_SAMPLES = [
  { du: 3.4, dv: 2.6, mm: 0.42 },
  { du: -2.8, dv: 2.4, mm: 0.36 },
  { du: 2.6, dv: -2.9, mm: 0.39 },
];

function applyAppSample(sampleIdx, ripple) {
  const samp = APP_SAMPLES[sampleIdx % APP_SAMPLES.length];
  const lu = DATA.MUG_GRAB_LOCAL[0] + samp.du;
  const lv = DATA.MUG_GRAB_LOCAL[1] + samp.dv;
  if (appTouch) { appTouch.setAttribute("cx", lu.toFixed(1)); appTouch.setAttribute("cy", lv.toFixed(1)); }
  if (appErrVec) { appErrVec.setAttribute("x2", lu.toFixed(1)); appErrVec.setAttribute("y2", lv.toFixed(1)); }
  if (appRipple) {
    appRipple.setAttribute("cx", lu.toFixed(1));
    appRipple.setAttribute("cy", lv.toFixed(1));
    appRipple.setAttribute("r", (2.0 + ripple * 4.4).toFixed(2));
    appRipple.style.opacity = (ripple > 0.01 && ripple < 0.98 ? (1 - ripple) * 0.95 : 0).toFixed(2);
  }
  const mmStr = samp.mm.toFixed(2);
  if (appErrHud) appErrHud.textContent = "Δ = " + mmStr + " MM";
  if (appVecLbl) {
    appVecLbl.textContent = "Δ " + mmStr + " mm";
    appVecLbl.setAttribute("x", (lu + 4.2).toFixed(1));
    appVecLbl.setAttribute("y", (lv + 4.4).toFixed(1));
  }
  return samp;
}

function updateClockVisual(id) {
  if (id === lastClkId) return;
  lastClkId = id;
  const bits = DATA.CLOCK_PATTERNS[id % 50];
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const el = clkCells[r * 4 + c];
      if (el) el.style.opacity = bits[r][c] ? "1" : "0";
    }
  }
  const padId = String(id).padStart(2, "0");
  if (clkIdHud) clkIdHud.textContent = "SLOT " + padId + " · 246 MS";
  if (clkSlotTxt) clkSlotTxt.textContent = padId + " / 50";
  const cx = DATA.GLASS.w / 2, cy = 40.5, rOut = 24.5;
  const ang = -Math.PI / 2 + (id / 50) * Math.PI * 2;
  const hx = cx + Math.cos(ang) * rOut;
  const hy = cy + Math.sin(ang) * rOut;
  if (clkHandDot) {
    clkHandDot.setAttribute("cx", hx.toFixed(2));
    clkHandDot.setAttribute("cy", hy.toFixed(2));
  }
  // Smooth trailing optical sweep arc (10 slots = 1.0 s tail)
  if (clkArc) {
    const a0 = ang - (10 / 50) * Math.PI * 2;
    const x0 = cx + Math.cos(a0) * rOut;
    const y0 = cy + Math.sin(a0) * rOut;
    clkArc.setAttribute("d", "M" + x0.toFixed(2) + " " + y0.toFixed(2) + " A" + rOut + " " + rOut + " 0 0 1 " + hx.toFixed(2) + " " + hy.toFixed(2));
  }
}

function updateProbeMarkers(activeIdx, contactFlash) {
  probePtsEls.forEach((el, i) => {
    if (!el) return;
    el.setAttribute("data-state", i === activeIdx ? "active" : probeVisited[i] ? "done" : "idle");
  });
  if (probePulse) {
    const pt = DATA.PROBE_PTS_LOCAL[activeIdx];
    probePulse.setAttribute("cx", String(pt.u));
    probePulse.setAttribute("cy", String(pt.v));
    probePulse.setAttribute("r", (4.8 + contactFlash * 4.2).toFixed(2));
    probePulse.style.opacity = (contactFlash > 0.02 ? (1 - contactFlash) * 0.9 : 0).toFixed(2);
  }
}

function setMode(nextMode, { user = false, instant = false } = {}) {
  mode = ((nextMode % 4) + 4) % 4;
  modeClock = 0;
  clockElapsed = 0;
  tourClock = 0;
  rfPulse = 1.0;
  if (mode === 1) probeVisited = [false, false, false, false, false];
  if (user) {
    touring = false;
    tourManuallyStopped = true;
    updatePauseUi();
  }
  const m = MODES[mode];
  if (readoutEl) readoutEl.textContent = m.readout;
  if (user && statusEl) statusEl.textContent = m.name + ". " + m.readout + ".";
  ctrlBtns.forEach((el, i) => el && el.setAttribute("data-active", String(i === mode)));
  keyCards.forEach((el, i) => {
    if (!el) return;
    el.setAttribute("aria-pressed", String(i === mode));
    el.setAttribute("data-active", String(i === mode));
  });
  camLeds.forEach((el) => el.setAttribute("data-on", String(mode === 2 || mode === 3)));

  if (instant || still.matches || motionPaused) {
    screenAlpha = [0, 0, 0, 0];
    screenAlpha[mode] = 1;
    boardOpticsA = mode === 2 ? 1 : 0;
    latencyOpticsA = mode === 3 ? 1 : 0;
    dialAngle = m.dialAngle;
    if (mode === 0) {
      // Apply the same sample (index 0) to both the tip pose and all screen indicators.
      const s0 = applyAppSample(0, 0);
      tipNow = [DATA.MUG_GRAB_WORLD[0] + s0.du, DATA.MUG_GRAB_WORLD[1] + s0.dv, DATA.TAP_Z + 1.2];
    } else if (mode === 1) {
      probeVisited = [true, true, true, true, true];
      const p0 = DATA.PROBE_PTS_LOCAL[0];
      tipNow = [DATA.GLASS.x + p0.u, DATA.GLASS.y + p0.v, DATA.TAP_Z];
      updateProbeMarkers(0, 0);
      if (probeStepLbl) probeStepLbl.textContent = "CAPACITIVE CONTACT · Z = " + p0.zMm.toFixed(2) + " MM · PLANE FIT OK";
      if (probeZBar) probeZBar.setAttribute("y", (15 + 45.6).toFixed(1));
    } else {
      tipNow = [...DATA.PARK_TIP];
    }
    updateClockVisual(24);
    renderFrame();
  } else {
    run();
  }
}

function computeModeTargets(t, clkT) {
  if (mode === 0) {
    // Calm tap cycle on the rotated mug handle (2.2 s per tap)
    const cycle = 2.2;
    const sampleIdx = Math.floor(t / cycle) % APP_SAMPLES.length;
    const samp = APP_SAMPLES[sampleIdx];
    const phase = (t % cycle) / cycle;
    const tx = DATA.MUG_GRAB_WORLD[0] + samp.du;
    const ty = DATA.MUG_GRAB_WORLD[1] + samp.dv;
    let tz = DATA.HOVER_Z;
    let ripple = 0;
    if (phase < 0.25) {
      const k = phase / 0.25;
      const e = k * k * (3 - 2 * k);
      tz = DATA.HOVER_Z + (DATA.TAP_Z - DATA.HOVER_Z) * e;
    } else if (phase < 0.42) {
      tz = DATA.TAP_Z;
      ripple = (phase - 0.25) / 0.17;
      rfPulse = Math.max(rfPulse, 1 - ripple * 0.4);
    } else if (phase < 0.65) {
      const k = (phase - 0.42) / 0.23;
      const e = 1 - Math.pow(1 - k, 3);
      tz = DATA.TAP_Z + (DATA.HOVER_Z - DATA.TAP_Z) * e;
      ripple = Math.min(1, 0.55 + k * 0.6);
    }
    applyAppSample(sampleIdx, ripple);
    return { tip: [tx, ty, tz], probe: null };
  }

  if (mode === 1) {
    // 5-point capacitive Z-bed probing with visible discrete coarse (0.5 mm) -> fine (0.1 mm) steps!
    const perPt = 2.05;
    const idx = Math.floor(t / perPt) % DATA.PROBE_PTS_LOCAL.length;
    const pt = DATA.PROBE_PTS_LOCAL[idx];
    const p = (t % perPt) / perPt;
    const wx = DATA.GLASS.x + pt.u;
    const wy = DATA.GLASS.y + pt.v;
    let wz = DATA.PROBE_START_Z;
    let contactPhase = false;
    let retractPhase = false;
    let stepText = "STEP 0.5 MM COARSE → 0.1 MM FINE · GLASS = CONTACT SENSOR";
    if (p < 0.18) {
      wz = DATA.PROBE_START_Z;
    } else if (p < 0.52) {
      // 4 discrete coarse 0.5 mm steps downward
      const step = Math.floor(((p - 0.18) / 0.34) * 4);
      wz = DATA.PROBE_START_Z - (step + 1) * 2.15;
      stepText = "COARSE PASS · 0.5 MM STEP · PT " + (idx + 1) + "/5";
    } else if (p < 0.62) {
      // Lift 1.0 mm above coarse contact before fine pass (REFINE_FROM_MM)
      wz = DATA.TAP_Z + 3.4;
      stepText = "FINE PASS ARMED · +1.0 MM CLEARANCE · PT " + (idx + 1) + "/5";
    } else if (p < 0.84) {
      // 4 discrete fine 0.1 mm steps down to glass contact
      const fStep = Math.floor(((p - 0.62) / 0.22) * 4);
      wz = DATA.TAP_Z + Math.max(0, 3.0 - fStep * 1.0);
      if (fStep >= 3) {
        wz = DATA.TAP_Z;
        contactPhase = true;
      } else {
        stepText = "FINE PASS · 0.1 MM STEP · PT " + (idx + 1) + "/5";
      }
    } else {
      // Retract to clearance height before moving to next probe point
      const k = (p - 0.84) / 0.16;
      wz = DATA.TAP_Z + (DATA.PROBE_START_Z - DATA.TAP_Z) * (1 - Math.pow(1 - k, 3));
      retractPhase = true;
    }
    return {
      tip: [wx, wy, wz],
      probe: { idx, pt, p, contactPhase, retractPhase, stepText },
    };
  }

  if (mode === 3) {
    // Optical Latency Clock ticking at true 100 ms per slot from unclamped elapsed playback time
    const liveId = (24 + Math.floor(clkT * 10)) % 50;
    updateClockVisual(liveId);
    rfPulse = 0.65 + 0.35 * Math.sin(t * 6.2);
  }

  // Modes 3 (ChArUco) & 4 (Optical Clock): stylus parked cleanly off-screen to the left
  return { tip: [...DATA.PARK_TIP], probe: null };
}

function renderFrame() {
  // 1. Crossfade the 4 locked-viewport screen instrument layers
  for (let i = 0; i < 4; i++) {
    if (screenLayers[i]) screenLayers[i].style.opacity = screenAlpha[i].toFixed(3);
  }

  // 2. Optical frustums & latency sightline envelopes
  if (opticsBoard) opticsBoard.style.opacity = boardOpticsA.toFixed(3);
  if (opticsLatency) opticsLatency.style.opacity = latencyOpticsA.toFixed(3);
  if (rfWire) rfWire.style.opacity = (0.45 + 0.55 * rfPulse).toFixed(2);
  if (dockLed) dockLed.style.opacity = (0.55 + 0.45 * rfPulse).toFixed(2);

  // 3. Rotary mode selector dial pointer
  if (dialPtr) {
    const [cx, cy] = DATA.DIAL_C;
    const zTop = DATA.CTRL_H + 3.8;
    const a0 = [cx + Math.cos(dialAngle) * 1.25, cy + Math.sin(dialAngle) * 1.25];
    const a1 = [cx + Math.cos(dialAngle) * 3.85, cy + Math.sin(dialAngle) * 3.85];
    dialPtr.setAttribute("d", lineOnTop(a0, a1, zTop, P));
  }

  // 4. Dobot end-effector rigid head translation
  const dx = tipNow[0] - DATA.REST_TIP[0];
  const dy = tipNow[1] - DATA.REST_TIP[1];
  const dz = tipNow[2] - DATA.REST_TIP[2];
  const hTr = translateAlong(P, [dx, dy, dz]);
  for (const el of headNodes) el.setAttribute("transform", hTr);

  // 5. Articulated 2-link arm geometry
  const ik = solveArm(tipNow);
  updateSolidDom(armUpperEl, prismLivePaths(ik.shoulder, ik.elbow, 2.5, 2.9, 4.5, 4.6));
  const upAx = unit3(sub3(ik.elbow, ik.shoulder));
  const upSide = unit3(cross3([0, 0, 1], upAx));
  const upDir = unit3(cross3(upAx, upSide));
  const parOff = mul3(upDir, 5.65);
  const pA = add3(ik.shoulder, parOff), pB = add3(ik.elbow, parOff);
  const pMid = mul3(add3(pA, pB), 0.5);
  const pLen = Math.hypot(pB[0] - pA[0], pB[1] - pA[1], pB[2] - pA[2]) / 2;
  updateSolidDom(armTieEl, cylLivePaths(pMid, sub3(pB, pA), pLen, 1.05, 10));
  const elCyl = cylLivePaths(ik.elbow, [-ik.uy, ik.ux, 0], 5.6, 4.6, 16);
  updateSolidDom(armElbowEl, elCyl, elCyl.dots);
  updateSolidDom(armForeEl, prismLivePaths(ik.elbow, ik.wrist, 2.2, 2.3, 4.6, 3.4));

  // 6. Stylus shadow projected onto iPad glass (only visible when stylus is over the glass)
  if (stylusShadow) {
    const overGlass =
      tipNow[0] >= DATA.GLASS.x + 1 &&
      tipNow[0] <= DATA.GLASS.x + DATA.GLASS.w - 1 &&
      tipNow[1] >= DATA.GLASS.y + 1 &&
      tipNow[1] <= DATA.GLASS.y + DATA.GLASS.d - 1;
    if (overGlass) {
      const hAbove = Math.max(0, tipNow[2] - DATA.IPAD_TOP);
      const sr = 1.3 + Math.min(2.1, hAbove * 0.11);
      stylusShadow.setAttribute("d", ring(tipNow[0], tipNow[1], sr, DATA.IPAD_TOP, P, 16));
      stylusShadow.style.opacity = (0.55 - Math.min(0.36, hAbove * 0.02)).toFixed(2);
    } else {
      stylusShadow.style.opacity = "0";
    }
  }
}

function tick(now) {
  const rawDt = lastTs ? Math.max(0, (now - lastTs) / 1000) : 1 / 60;
  const dt = Math.min(rawDt, 1 / 30);
  lastTs = now;
  const calm = still.matches || motionPaused;

  modeClock += dt;
  clockElapsed += rawDt;
  if (touring && !calm) {
    tourClock += dt;
    if (tourClock >= TOUR_PERIODS_S[mode]) {
      setMode((mode + 1) % 4, { user: false });
    }
  }

  const targetState = computeModeTargets(modeClock, clockElapsed);
  const goalTip = targetState.tip;
  const armRate = 1 - Math.exp(-dt / (mode === 1 ? 0.06 : 0.15));
  tipNow[0] += (goalTip[0] - tipNow[0]) * armRate;
  tipNow[1] += (goalTip[1] - tipNow[1]) * armRate;
  tipNow[2] += (goalTip[2] - tipNow[2]) * armRate;

  // Synchronize probe contact UI and Z cursor with the rendered stylus reaching the glass.
  if (targetState.probe) {
    const pr = targetState.probe;
    if (pr.contactPhase) {
      tipNow[0] = goalTip[0];
      tipNow[1] = goalTip[1];
      tipNow[2] = DATA.TAP_Z;
    }
    const atGlass = tipNow[2] <= DATA.TAP_Z + 0.15;
    let flash = 0;
    let stepText = pr.stepText;
    if (pr.contactPhase && atGlass) {
      probeVisited[pr.idx] = true;
      flash = Math.min(1, Math.max(0, (pr.p - 0.78) / 0.12));
      rfPulse = Math.max(rfPulse, 0.95);
      stepText = "CAPACITIVE CONTACT · Z = " + pr.pt.zMm.toFixed(2) + " MM · PLANE FIT OK";
    } else if (pr.retractPhase) {
      const k = (pr.p - 0.84) / 0.16;
      flash = Math.min(1, 0.5 + k * 0.5);
    }
    updateProbeMarkers(pr.idx, flash);
    if (probeStepLbl) probeStepLbl.textContent = stepText;
    if (probeZBar) {
      const norm = 1 - Math.max(0, Math.min(1, (tipNow[2] - DATA.TAP_Z) / (DATA.PROBE_START_Z - DATA.TAP_Z)));
      probeZBar.setAttribute("y", (15 + norm * 45.6).toFixed(1));
    }
  }

  const fadeRate = 1 - Math.exp(-dt / 0.14);
  for (let i = 0; i < 4; i++) {
    const g = i === mode ? 1 : 0;
    screenAlpha[i] += (g - screenAlpha[i]) * fadeRate;
    if (Math.abs(g - screenAlpha[i]) < 0.002) screenAlpha[i] = g;
  }
  const bGoal = mode === 2 ? 1 : 0;
  const lGoal = mode === 3 ? 1 : 0;
  boardOpticsA += (bGoal - boardOpticsA) * fadeRate;
  latencyOpticsA += (lGoal - latencyOpticsA) * fadeRate;
  dialAngle += (MODES[mode].dialAngle - dialAngle) * fadeRate;
  rfPulse = Math.max(0.32, rfPulse - dt * 0.85);

  renderFrame();
  frame = visible && !calm ? requestAnimationFrame(tick) : 0;
}

function run() {
  if (!frame && visible && !still.matches && !motionPaused) {
    lastTs = 0;
    frame = requestAnimationFrame(tick);
  }
}

function updatePauseUi() {
  if (isoRoot) isoRoot.dataset.motionPaused = String(motionPaused || still.matches);
  if (!btnPause) return;
  const isStopped = motionPaused || still.matches;
  btnPause.setAttribute("aria-pressed", String(isStopped));
  btnPause.textContent = still.matches ? "Motion off" : isStopped ? "Resume · P" : "Pause · P";
  btnPause.disabled = still.matches;
}

function togglePause() {
  if (still.matches) return;
  motionPaused = !motionPaused;
  touring = !motionPaused && !tourManuallyStopped;
  tourClock = 0;
  if (motionPaused) {
    if (frame) { cancelAnimationFrame(frame); frame = 0; }
  } else {
    tourManuallyStopped = false;
    touring = true;
    run();
  }
  updatePauseUi();
  if (statusEl) statusEl.textContent = motionPaused ? "Animation paused." : "Animation resumed.";
}

function updateThemeUi() {
  const isLight = document.body.dataset.theme === "light";
  if (btnTheme) {
    btnTheme.textContent = isLight ? "Dark · T" : "Light · T";
    btnTheme.setAttribute("aria-pressed", String(isLight));
  }
}

function toggleTheme() {
  const next = document.body.dataset.theme === "light" ? "dark" : "light";
  document.body.dataset.theme = next;
  updateThemeUi();
  if (statusEl) statusEl.textContent = "Switched to " + next + " theme.";
}

new IntersectionObserver((entries) => {
  visible = entries[entries.length - 1].isIntersecting;
  if (!visible && frame) { cancelAnimationFrame(frame); frame = 0; }
  else if (visible && !still.matches) run();
}, { rootMargin: "120px 0px" }).observe(stage);

if (still.addEventListener) {
  still.addEventListener("change", () => {
    if (still.matches) {
      touring = false;
      if (frame) { cancelAnimationFrame(frame); frame = 0; }
      setMode(mode, { instant: true });
    } else if (!motionPaused) {
      touring = !tourManuallyStopped;
      run();
    }
    updatePauseUi();
  });
}

// Click physical mode buttons on Controller Rail
ctrlBtns.forEach((btn, idx) => {
  if (!btn) return;
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    setMode(idx, { user: true });
    stage.focus({ preventScroll: true });
  });
});

// Click directly on iPad (or stage background) cycles to next mode
if (ipadHit) {
  ipadHit.addEventListener("click", (e) => {
    e.stopPropagation();
    setMode((mode + 1) % 4, { user: true });
    stage.focus({ preventScroll: true });
  });
}
stage.addEventListener("click", () => {
  setMode((mode + 1) % 4, { user: true });
  stage.focus({ preventScroll: true });
});

// Interactive 4-item key strip cards
keyCards.forEach((card, idx) => {
  if (!card) return;
  card.addEventListener("click", (e) => {
    e.stopPropagation();
    setMode(idx, { user: true });
  });
});

if (btnNext) btnNext.addEventListener("click", (e) => { e.stopPropagation(); setMode((mode + 1) % 4, { user: true }); });
if (btnPause) btnPause.addEventListener("click", (e) => { e.stopPropagation(); togglePause(); });
if (btnTheme) btnTheme.addEventListener("click", (e) => { e.stopPropagation(); toggleTheme(); });

window.addEventListener("keydown", (ev) => {
  if (ev.metaKey || ev.ctrlKey || ev.altKey || ev.repeat) return;
  const target = ev.target instanceof Element ? ev.target : null;
  if (!demoRoot || !target || !demoRoot.contains(target)) return;
  if (target.isContentEditable || target.closest("input, textarea, select, [contenteditable]")) return;
  if (ev.key >= "1" && ev.key <= "4") {
    ev.preventDefault();
    setMode(Number(ev.key) - 1, { user: true });
  } else if (ev.key === " " || ev.key === "ArrowRight") {
    if (ev.key === " " && target && target.closest("button, a")) return;
    ev.preventDefault();
    setMode((mode + 1) % 4, { user: true });
  } else if (ev.key === "ArrowLeft") {
    ev.preventDefault();
    setMode((mode + 3) % 4, { user: true });
  } else if (ev.key === "p" || ev.key === "P") {
    ev.preventDefault();
    togglePause();
  } else if (ev.key === "t" || ev.key === "T") {
    ev.preventDefault();
    toggleTheme();
  }
});

updatePauseUi();
updateThemeUi();
setMode(0, { instant: true });
if (!still.matches) run();
`;

// ---------------------------------------------------------------------------
// Scoped CSS (Dark + Light tokens; zero external assets; responsive 390px+)
// ---------------------------------------------------------------------------
const css = `<style>
.iso{
  --fi-mat:#0c0d0f;
  --fi-bezel:#0a0b0d;
  --fi-glass:#111317;
  --fi-ch-paper:#eaedf2;
  --fi-ch-dark:#121419;
  --fi-ch-border:#252a33;
  --fi-mug-rim:#2b2e36;
  --fi-mug-stroke:#9298a6;
  --fi-mug-coffee:#191512;
  --fi-obj-dim:#20232a;
  --fi-frustum:rgba(107,155,255,.075);
  --fi-probe-fill:rgba(107,224,160,.07);
  --fi-clk-card:#161920;
  --fi-tape-top:#25272c;
}
.iso[data-theme="light"]{
  --fi-mat:#e6e6e1;
  --fi-bezel:#222429;
  --fi-glass:#f4f4f1;
  --fi-ch-paper:#ffffff;
  --fi-ch-dark:#181a1f;
  --fi-ch-border:#a8abb2;
  --fi-mug-rim:#e5e3dc;
  --fi-mug-stroke:#585a62;
  --fi-mug-coffee:#b9aba0;
  --fi-obj-dim:#e6e6e2;
  --fi-frustum:rgba(62,99,221,.08);
  --fi-probe-fill:rgba(48,164,108,.09);
  --fi-clk-card:#ecece8;
  --fi-tape-top:#e8e6de;
}
.iso-page{margin:18px auto 26px}
.iso-figure{margin:0}
.iso-plate{padding:48px 20px 50px;transition:background-color 220ms var(--anatomy-ease)}
.iso-plate-corners{inset:16px 18px}
.iso-plate-corner{font-size:9.6px;letter-spacing:.05em}
.iso-plate-corner[data-corner="fig"]{font-weight:600;letter-spacing:.08em}
.iso-plate-corner[data-corner="readout"]{color:var(--anatomy-strong)}
.iso-stage{cursor:pointer;touch-action:pan-y}
.iso-stage:focus{outline:none}
.iso-stage:focus-visible{outline:1px solid var(--anatomy-lo);outline-offset:6px}
.fi-mat>.iso-top{fill:var(--fi-mat)}
.fi-tape>.iso-top{fill:var(--fi-tape-top)}
.fi-bezel{fill:var(--fi-bezel);stroke:none}
.fi-glass-bg{fill:var(--fi-glass);stroke:none}
.fi-ipad-hit{cursor:pointer}
.fi-scr-layer{pointer-events:none}
.fi-scr-frame{fill:none;stroke:var(--anatomy-lo);stroke-width:.55px;vector-effect:non-scaling-stroke;opacity:.75}
.fi-hud-title{fill:var(--anatomy-hi);font-family:var(--anatomy-mono);font-weight:600;letter-spacing:.04em}
.fi-hud-sub{fill:var(--anatomy-muted);font-family:var(--anatomy-mono);letter-spacing:.035em}
.fi-hud-green{fill:var(--anatomy-green);font-family:var(--anatomy-mono);font-weight:600;letter-spacing:.03em}
.fi-hud-red{fill:var(--anatomy-red);font-family:var(--anatomy-mono);font-weight:600;letter-spacing:.03em}
.fi-hud-blue{fill:var(--anatomy-blue);font-family:var(--anatomy-mono);font-weight:600;letter-spacing:.03em}
.fi-mug-rim,.fi-mug-handle{fill:var(--fi-mug-rim);stroke:var(--fi-mug-stroke);stroke-width:.75px;vector-effect:non-scaling-stroke}
.fi-mug-coffee{fill:var(--fi-mug-coffee);stroke:var(--fi-mug-stroke);stroke-width:.5px;vector-effect:non-scaling-stroke;opacity:.85}
.fi-mug-sheen{fill:var(--anatomy-hi);opacity:.16}
.fi-obj-dim{fill:var(--fi-obj-dim);stroke:var(--anatomy-mid);stroke-width:.55px;vector-effect:non-scaling-stroke}
.fi-obj-detail{fill:none;stroke:var(--anatomy-mid);stroke-width:.45px;vector-effect:non-scaling-stroke}
.fi-green-ring{fill:none;stroke:var(--anatomy-green);stroke-width:1.1px;vector-effect:non-scaling-stroke}
.fi-green-ring-sm{fill:none;stroke:var(--anatomy-green);stroke-width:.7px;vector-effect:non-scaling-stroke;opacity:.85}
.fi-green-cross{stroke:var(--anatomy-green);stroke-width:.8px;vector-effect:non-scaling-stroke}
.fi-green-dot{fill:var(--anatomy-green)}
.fi-red-dot{fill:var(--anatomy-red)}
.fi-red-ripple{fill:none;stroke:var(--anatomy-red);stroke-width:.9px;vector-effect:non-scaling-stroke}
.fi-err-vec{stroke:var(--anatomy-red);stroke-width:1.05px;vector-effect:non-scaling-stroke}
.fi-probe-plane{fill:var(--fi-probe-fill);stroke:var(--anatomy-green);stroke-width:.75px;vector-effect:non-scaling-stroke;opacity:.85}
.fi-probe-grid{stroke:var(--anatomy-green);stroke-width:.5px;vector-effect:non-scaling-stroke;opacity:.5}
.fi-probe-diag{stroke:var(--anatomy-mid);stroke-width:.45px;stroke-dasharray:2 2.2;vector-effect:non-scaling-stroke;opacity:.55}
.fi-probe-contour{stroke:var(--anatomy-blue);stroke-width:.45px;vector-effect:non-scaling-stroke;opacity:.45}
.fi-probe-ring{fill:none;stroke:var(--anatomy-mid);stroke-width:.8px;vector-effect:non-scaling-stroke;transition:stroke 180ms}
.fi-probe-core{fill:var(--anatomy-mid);transition:fill 180ms}
.fi-probe-z{fill:var(--anatomy-muted);font-family:var(--anatomy-mono);letter-spacing:.02em;transition:fill 180ms}
.fi-probe-pt[data-state="done"] .fi-probe-ring{stroke:var(--anatomy-green)}
.fi-probe-pt[data-state="done"] .fi-probe-core{fill:var(--anatomy-green)}
.fi-probe-pt[data-state="done"] .fi-probe-z{fill:var(--anatomy-green)}
.fi-probe-pt[data-state="active"] .fi-probe-ring{stroke:var(--anatomy-lit);stroke-width:1.15px}
.fi-probe-pt[data-state="active"] .fi-probe-core{fill:var(--anatomy-lit)}
.fi-probe-pt[data-state="active"] .fi-probe-z{fill:var(--anatomy-strong)}
.fi-step-rail{stroke:var(--anatomy-mid);stroke-width:.65px;vector-effect:non-scaling-stroke}
.fi-step-tick{stroke:var(--anatomy-mid);stroke-width:.55px;vector-effect:non-scaling-stroke}
.fi-step-tick-fine{stroke:var(--anatomy-green);stroke-width:.55px;vector-effect:non-scaling-stroke}
.fi-step-cursor{fill:var(--anatomy-lit)}
.fi-ch-paper{fill:var(--fi-ch-paper);stroke:none}
.fi-ch-border{fill:none;stroke:var(--fi-ch-border);stroke-width:.55px;vector-effect:non-scaling-stroke}
.fi-ch-dark{fill:var(--fi-ch-dark);stroke:none}
.fi-ch-light{fill:var(--fi-ch-paper);stroke:none}
.fi-ch-corner{fill:var(--anatomy-blue);opacity:.85}
.fi-ch-lock{fill:none;stroke:var(--anatomy-blue);stroke-width:.85px;vector-effect:non-scaling-stroke}
.fi-ch-caption{fill:#4c515c;font-family:var(--anatomy-mono);font-weight:600;letter-spacing:.035em}
.fi-clk-ring{fill:none;stroke:var(--anatomy-mid);stroke-width:.75px;vector-effect:non-scaling-stroke}
.fi-clk-ring-in{fill:none;stroke:var(--anatomy-lo);stroke-width:.45px;vector-effect:non-scaling-stroke}
.fi-clk-tick{stroke:var(--anatomy-lo);stroke-width:.45px;vector-effect:non-scaling-stroke}
.fi-clk-tick-maj{stroke:var(--anatomy-hi);stroke-width:.7px;vector-effect:non-scaling-stroke}
.fi-clk-arc{fill:none;stroke:var(--anatomy-blue);stroke-width:1.45px;stroke-linecap:round;vector-effect:non-scaling-stroke}
.fi-clk-card{fill:var(--fi-clk-card);stroke:var(--anatomy-lo);stroke-width:.5px;vector-effect:non-scaling-stroke}
.fi-clk-div{stroke:var(--anatomy-lo);stroke-width:.45px;vector-effect:non-scaling-stroke}
.fi-blue-dot{fill:var(--anatomy-blue)}
.fi-shadow-dot{fill:var(--anatomy-halo);stroke:none;opacity:.35;pointer-events:none}
.fi-led-green{fill:var(--anatomy-green)}
.fi-led-blue{fill:var(--anatomy-blue)}
.fi-cam-led{fill:var(--anatomy-mid);opacity:.45;transition:fill 200ms,opacity 200ms}
.fi-cam-led[data-on="true"]{fill:var(--anatomy-blue);opacity:1}
.fi-ctrl-btn{cursor:pointer}
.fi-ctrl-led{fill:var(--anatomy-lo);transition:fill 180ms}
.fi-ctrl-btn[data-active="true"] .iso-edge{stroke:var(--anatomy-lit)}
.fi-ctrl-btn[data-active="true"] .iso-top{fill:var(--anatomy-lit-top)}
.fi-ctrl-btn[data-active="true"][data-mode-btn="0"] .fi-ctrl-led{fill:var(--anatomy-green)}
.fi-ctrl-btn[data-active="true"][data-mode-btn="1"] .fi-ctrl-led{fill:var(--anatomy-lit)}
.fi-ctrl-btn[data-active="true"][data-mode-btn="2"] .fi-ctrl-led{fill:var(--anatomy-blue)}
.fi-ctrl-btn[data-active="true"][data-mode-btn="3"] .fi-ctrl-led{fill:var(--anatomy-red)}
.fi-dial-ptr{stroke-width:1.05px}
.fi-rf-wire .iso-line{stroke-width:1.0px}
.fi-rf-wire .iso-wire-end{stroke:var(--anatomy-blue);fill:var(--anatomy-blue)}
.fi-optics{pointer-events:none}
.fi-frustum-fill{fill:var(--fi-frustum);stroke:none}
.fi-frustum-ray{stroke:var(--anatomy-blue);stroke-width:.8px;stroke-dasharray:3 2.6;vector-effect:non-scaling-stroke;opacity:.72}
.fi-clk-beam{fill:none;stroke:var(--anatomy-blue);stroke-width:1.05px;stroke-dasharray:2.4 5;vector-effect:non-scaling-stroke;animation:iso-flow 1200ms linear infinite}
.fi-clk-pulse-wire{fill:none;stroke:var(--anatomy-blue);stroke-width:1.25px;stroke-dasharray:3 5;vector-effect:non-scaling-stroke;animation:iso-flow 900ms linear infinite}
.fi-strip{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin-top:10px}
.fi-card{appearance:none;text-align:left;background:var(--anatomy-card);color:var(--anatomy-text);border:1px solid var(--anatomy-lo);padding:8px 10px;cursor:pointer;display:grid;gap:3px;font-family:var(--anatomy-mono);transition:border-color 180ms var(--anatomy-ease),background-color 180ms var(--anatomy-ease)}
.fi-card:hover{border-color:var(--anatomy-hi)}
.fi-card:focus-visible{border-color:var(--anatomy-hi);outline:2px solid var(--anatomy-hi);outline-offset:2px}
.fi-card[data-active="true"]{border-color:var(--anatomy-lit);color:var(--anatomy-strong)}
.fi-card[data-active="true"][data-mode-card="0"]{border-color:var(--anatomy-green)}
.fi-card[data-active="true"][data-mode-card="2"]{border-color:var(--anatomy-blue)}
.fi-card[data-active="true"][data-mode-card="3"]{border-color:var(--anatomy-red)}
.fi-card-top{display:flex;align-items:center;gap:6px;font-size:10px;letter-spacing:.05em;text-transform:uppercase;color:var(--anatomy-strong)}
.fi-card-dot{width:6px;height:6px;border-radius:50%;flex:none}
.fi-card-dot[data-c="green"]{background:var(--anatomy-green)}
.fi-card-dot[data-c="lit"]{background:var(--anatomy-lit)}
.fi-card-dot[data-c="blue"]{background:var(--anatomy-blue)}
.fi-card-dot[data-c="red"]{background:var(--anatomy-red)}
.fi-card-sub{font-size:10px;line-height:1.35;color:var(--anatomy-muted);letter-spacing:.01em}
.fi-card[data-active="true"] .fi-card-sub{color:var(--anatomy-text)}
.fi-utils{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;margin-top:8px}
.fi-util-group{display:flex;flex-wrap:wrap;gap:6px}
.fi-btn{appearance:none;background:var(--anatomy-card);color:var(--anatomy-text);border:1px solid var(--anatomy-lo);padding:4px 10px;font-family:var(--anatomy-mono);font-size:10px;letter-spacing:.06em;text-transform:uppercase;cursor:pointer;transition:border-color 180ms var(--anatomy-ease),color 180ms var(--anatomy-ease)}
.fi-btn:hover{border-color:var(--anatomy-hi);color:var(--anatomy-strong)}
.fi-btn:focus-visible{border-color:var(--anatomy-hi);color:var(--anatomy-strong);outline:2px solid var(--anatomy-hi);outline-offset:2px}
.fi-btn[aria-pressed="true"]{border-color:var(--anatomy-blue);color:var(--anatomy-blue)}
.fi-btn:disabled{opacity:.45;cursor:default}
.fi-price-tag{font-family:var(--anatomy-mono);font-size:10px;letter-spacing:.05em;color:var(--anatomy-muted);text-transform:uppercase}
.fi-sr{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap}
@media (max-width:740px){
  .fi-strip{grid-template-columns:repeat(2,minmax(0,1fr))}
  .iso-plate{padding:48px 14px 66px}
  .iso-plate-corner[data-corner="hint"]{bottom:18px}
  .iso-plate-corner[data-corner="readout"]{left:0;right:0;text-align:right;font-size:9px;overflow:hidden;text-overflow:ellipsis}
}
@media (max-width:440px){
  .fi-strip{grid-template-columns:1fr}
}
.iso[data-motion-paused="true"] .fi-clk-beam,.iso[data-motion-paused="true"] .fi-clk-pulse-wire{animation-play-state:paused}
@media (prefers-reduced-motion:reduce){
  .fi-clk-beam,.fi-clk-pulse-wire{animation:none}
}
</style>`;

const modeStripHtml = `<div class="fi-strip" role="group" aria-label="Four iPad lab instrument modes">
  <button type="button" class="fi-card" data-mode-card="0" data-active="true" aria-pressed="true">
    <span class="fi-card-top"><span class="fi-card-dot" data-c="green"></span>1 · Touch Metrology (app)</span>
    <span class="fi-card-sub">Replaces €20k MoCap rig · 0.096 mm/px</span>
  </button>
  <button type="button" class="fi-card" data-mode-card="1" data-active="false" aria-pressed="false">
    <span class="fi-card-top"><span class="fi-card-dot" data-c="lit"></span>2 · Capacitive Z-Probe</span>
    <span class="fi-card-sub">Replaces force/touch sensor · 0.1 mm step</span>
  </button>
  <button type="button" class="fi-card" data-mode-card="2" data-active="false" aria-pressed="false">
    <span class="fi-card-top"><span class="fi-card-dot" data-c="blue"></span>3 · ChArUco Board (board)</span>
    <span class="fi-card-sub">Replaces printed target · locked viewport</span>
  </button>
  <button type="button" class="fi-card" data-mode-card="3" data-active="false" aria-pressed="false">
    <span class="fi-card-top"><span class="fi-card-dot" data-c="red"></span>4 · Optical Clock (latency)</span>
    <span class="fi-card-sub">Replaces hardware genlock · &gt;5s → 246 ms</span>
  </button>
</div>
<div class="fi-utils">
  <div class="fi-util-group" role="group" aria-label="Playback and display controls">
    <button type="button" class="fi-btn" data-act="next">Next · Space</button>
    <button type="button" class="fi-btn" data-act="pause" aria-pressed="false">Pause · P</button>
    <button type="button" class="fi-btn" data-act="theme" aria-pressed="${THEME === "light"}">${THEME === "light" ? "Dark · T" : "Light · T"}</button>
  </div>
  <span class="fi-price-tag">One €200 iPad A16 · scripts/ipad_screen.py</span>
</div>`;

const plate = k.plateHtml({
  fig: "FIG. 02 — CREATIVITY",
  title: "ONE IPAD · FOUR INSTRUMENTS",
  hint: "1–4 MODES · SPACE NEXT · P PAUSE · T THEME",
  readout: "REPLACES €20K MOCAP RIG · 0.096 MM/PX · ZERO HUMAN IN LOOP",
  caption:
    "One locked full-screen Safari viewport on a flat 11-inch consumer iPad A16 (264 ppi = 0.096 mm/px) switches programmatically via screen.py without ever moving the tablet: capacitive touch metrology replaces a €20k motion-capture rig, 5-point stepped glass contact replaces a Z-probe force sensor, a pixel-exact 9×6 ChArUco board replaces a printed calibration target in the same coordinate frame, and a 100 ms ArUco optical clock replaces hardware genlock.",
  body: `<div class="iso-stage" tabindex="0" role="group" aria-label="One iPad, four lab instruments: press 1 through 4 to pick a mode, click or Space to cycle, P to pause or resume auto-tour, T to toggle theme.">${svg}<span class="fi-sr" role="status" aria-live="polite" data-status></span></div>`,
});

const body = css + plate.replace("<figcaption", modeStripHtml + "<figcaption");

// Runtime kit subset (strips static HTML/CSS string builders to keep offline HTML lean)
const runtimeKit = kitScript().split("function solidSvg(")[0];

const outName = THEME === "light" ? "ipad-four-instruments-light.html" : "ipad-four-instruments.html";
mkdirSync(HERE, { recursive: true });
const outPath = join(HERE, outName);
writeFileSync(
  outPath,
  k.pageHtml({
    title: "One €200 iPad, Four Lab Instruments — Benelux Robotics Hackathon",
    theme: THEME,
    body,
    script: runtimeKit + live,
    width: 820,
  }),
);
console.log(`wrote ${outName} (${R.solids.length} solids, ${R.items.length} items)`);

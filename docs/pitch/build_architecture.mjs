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
// World layout (1 world unit ~= 2.15 mm; x right, y toward front, z up)
// ---------------------------------------------------------------------------
const WIDTH = 680;
const HEIGHT = 430;
const AZIMUTH = 50;
const ELEVATION = 35;

// Machined optical bench plate (top surface at z = 0)
const PLATE = { x: -146, y: -78, w: 304, d: 152, r: 8 };
const PLATE_H = 11;
const FOOT_H = 5;

// Role A: Dobot Magician (left side of bench)
const DOBOT_BASE = { x: -126, y: -22, w: 50, d: 50, r: 6 }; // x: -126..-76, y: -22..+28
const DOBOT_FLANGE = k.insetPlan(DOBOT_BASE, -3.5); // outer base mounting rim x: -129.5..-72.5, y: -25.5..+31.5
const DOBOT_Z0 = 5.0; // lower mounting flange height
const DOBOT_H = 19.0; // base top at z = 24
const DOBOT_TOP = DOBOT_Z0 + DOBOT_H;
const TURN_C = [-96, 3]; // turntable centre (leaves rear deck x = -126..-114)
const TURN_R = 16.5;
const TURN_TOP = 35.5;
const SHOULDER = [TURN_C[0], TURN_C[1], 52];
const ARM_L1 = 62; // upper arm (135 mm real)
const ARM_L2 = 72; // forearm (147 mm real)
const WRIST_BACK = 10; // horizontal offset from stylus axis back to wrist pin
const HOVER_Z = 18.0; // stylus tip hover height above bench
const TAP_Z = 5.4; // stylus tip contact height on iPad glass

// Role B: Flat iPad cradle & screen (centre of bench)
const IPAD = { x: -30, y: -34, w: 64, d: 82, r: 5 }; // centre [2, 7]
const IPAD_C = [IPAD.x + IPAD.w / 2, IPAD.y + IPAD.d / 2];
const IPAD_PAD_H = 0.8;
const IPAD_H = 4.6; // top glass at z = 5.4
const IPAD_TOP = IPAD_PAD_H + IPAD_H;
const GLASS = { x: IPAD.x + 4.5, y: IPAD.y + 5.5, w: IPAD.w - 9, d: IPAD.d - 11, r: 2.2 };

// Vision PR #32: Twin Logitech C920 stereo camera posts (back flanking iPad)
const CAM_L = [-54, -48];
const CAM_R = [38, -48];
const CAM_Z = 60.5;
const CAM_TOP = 72.5;

// Roles C & D: Host laptop / live-chart station (right side of bench)
const LAPTOP = { x: 64, y: -32, w: 78, d: 66, r: 4.5 }; // x: 64..142, y: -32..+34
const LAPTOP_FOOT_H = 1.2;
const LAPTOP_BASE_H = 5.4;
const LAPTOP_TOP = LAPTOP_FOOT_H + LAPTOP_BASE_H; // 6.6
const LID_TILT = 14 * DEG; // tilted slightly back toward -y
const LID_W = 78;
const LID_H = 54;
const LID_THICK = 3.4;
const LID_Y0 = LAPTOP.y + 2.4; // hinge axis y = -29.6
const LID_Z0 = LAPTOP_TOP + 1.4; // hinge axis z = 8.0

// Jetson Orin Nano (WendyOS): cased module between the right camera post and the laptop. It reads
// both C920s (wendy:N) and can optionally host the Dobot service. All 3 ports face back (-y).
const JETSON = { x: 47, y: -36, w: 16, d: 20, r: 1.6 }; // x: 47..63, y: -36..-16
const JETSON_H = 6.6;
const JETSON_PORTS = { camR: 51, camL: 56, link: 61 }; // port x on the back face
const JETSON_PORT_END = JETSON.y - 2.5; // cable ends at the port collar tip
const LINK_LANE_Y = -44; // Jetson -> laptop link runs behind both, into laptop USB port x = 76

// Cable lane height & radius (all 4 USB cables stay in z = 3.2 -> zero cusps)
const CABLE_Z = 3.2;
const CABLE_R = 0.72;
const CABLE_BEND = 5.5;

// Initial rest stylus target (centre-front of iPad glass)
const REST_TIP = [IPAD_C[0] + 4, IPAD_C[1] - 4, HOVER_Z];

// 2-link Dobot Magician IK in vertical radial plane (wrist fixed at -WRIST_BACK along -x for rigid vertical head)
function solveArmIK(tip) {
  const [tx, ty, tz] = tip;
  const wrist = [tx - WRIST_BACK, ty, tz + 21];
  const dx = wrist[0] - SHOULDER[0];
  const dy = wrist[1] - SHOULDER[1];
  const rw = Math.hypot(dx, dy) || 1;
  const ux = dx / rw;
  const uy = dy / rw;
  const dz = wrist[2] - SHOULDER[2];
  const d = Math.min(ARM_L1 + ARM_L2 - 1, Math.max(Math.abs(ARM_L1 - ARM_L2) + 1, Math.hypot(rw, dz)));
  const cosA = Math.min(1, Math.max(-1, (ARM_L1 * ARM_L1 + d * d - ARM_L2 * ARM_L2) / (2 * ARM_L1 * d)));
  const alpha = Math.atan2(dz, rw) + Math.acos(cosA); // high elbow
  const er = ARM_L1 * Math.cos(alpha);
  const ez = SHOULDER[2] + ARM_L1 * Math.sin(alpha);
  const elbow = [SHOULDER[0] + ux * er, SHOULDER[1] + uy * er, ez];
  return { ux, uy, shoulder: SHOULDER, elbow, wrist, tip };
}

const REST_IK = solveArmIK(REST_TIP);

// Camera projection
const P = k.fitProjection(
  [
    ...k.boxCorners(PLATE, -PLATE_H - FOOT_H, 0),
    [REST_IK.elbow[0], REST_IK.elbow[1], REST_IK.elbow[2] + 8],
    [CAM_L[0], CAM_L[1], CAM_TOP + 4],
    [CAM_R[0], CAM_R[1], CAM_TOP + 4],
    [LAPTOP.x + LAPTOP.w, LID_Y0 - Math.sin(LID_TILT) * LID_H, LID_Z0 + Math.cos(LID_TILT) * LID_H + 2],
    [LAPTOP.x, LID_Y0 - Math.sin(LID_TILT) * LID_H, LID_Z0 + Math.cos(LID_TILT) * LID_H + 2],
  ],
  WIDTH,
  HEIGHT,
  { pad: 24, headroom: 12, azimuth: AZIMUTH, elevation: ELEVATION },
);

const at = (pt) => k.iso(pt, P);
const S = (paths, style) => k.solidSvg(paths, style);
const L = (d, style) => k.lineSvg(d, style);
const D = (pts, style) => k.dotsSvg(pts, style);
const byDepth = (pts) => [...pts].sort((a, b) => k.depthOf([a[0], a[1], 0], P) - k.depthOf([b[0], b[1], 0], P));

// Audit recorder (every solid & tube is recorded with its true geometry)
const R = A.recorder(P);
const { nameFor } = R;
const rec = R.solid;

function put(piece, ref, svg, { bias = 0, shapes = [], name, route, chunk, group } = {}) {
  const id = name ?? nameFor(`${piece}.item`);
  const wrapped = group ? `<g data-group="${group}">${svg}</g>` : svg;
  R.put({ piece, at: ref, bias, svg: wrapped, shapes, name: id, route, chunk });
  return id;
}

function addSlab(piece, plan, z, h, style = {}, { steps = 6, bevel = 0, name, owner, ground, extra = "", inner = "", group, bias = 0, seat } = {}) {
  const id = nameFor(name ?? `${piece}.slab`);
  const paths = k.slabOf(plan, z, h, P, steps, bevel);
  const shape = rec(A.slab(plan, z, h, { name: id, owner, ground, seated: seat ? true : undefined, cut: seat }, steps));
  const mid = [plan.x + plan.w / 2, plan.y + plan.d / 2, z + h / 2];
  put(piece, mid, S(paths, { tone: "mid", ...style, inner }) + extra, { name: id, shapes: [shape], group, bias });
  return shape;
}

function addCyl(piece, cx, cy, r, z, h, style = {}, { steps, bevel = 0, name, owner, ground, extra = "", inner = "", group, bias = 0 } = {}) {
  const id = nameFor(name ?? `${piece}.cyl`);
  const useSteps = steps ?? (r <= 3.5 ? 16 : r <= 8 ? 22 : 40);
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
// 1. Machined Bench Base Plate (feet, slab, groove, screws, mm ruler, spec plate)
// ---------------------------------------------------------------------------
function buildBenchPlate() {
  const halo = `<path class="iso-halo" d="${k.haloOf(PLATE, -PLATE_H - FOOT_H, PLATE_H, P)}"/>`;
  // 4 flanged rubber feet (ground: true so audit support graph roots here)
  const feet = byDepth(k.corners(PLATE, 20));
  feet.forEach(([fx, fy], idx) => {
    const fl = addCyl("stand", fx, fy, 7.6, -PLATE_H - FOOT_H, 1.8, { tone: "lo" }, {
      name: `stand.footFlange${idx}`,
      ground: true,
    });
    // Put bench halo on the very first (furthest back) foot item
    if (idx === 0) R.items[R.items.length - 1].svg = halo + R.items[R.items.length - 1].svg;
    addCyl("stand", fx, fy, 5.6, -PLATE_H - FOOT_H + 1.8, FOOT_H - 1.8, { tone: "mid" }, {
      name: `stand.footStem${idx}`,
      owner: fl.owner,
    });
  });

  // Main bench slab with inset perimeter groove & 4 corner socket screws
  const groove = L(k.planOutline(k.insetPlan(PLATE, 4.5), 0, P, 8), { tone: "lo" });
  const screws = k.corners(PLATE, 10);
  const screwRings = L(screws.map(([x, y]) => k.ring(x, y, 2.3, 0, P, 16)).join(""), { tone: "lo" });
  const screwDots = D(screws.map(([x, y]) => at([x, y, 0])), { size: 0.5, tone: "mid" });
  addSlab("stand", PLATE, -PLATE_H, PLATE_H, { tone: "lo" }, {
    steps: 8,
    bevel: 1.5,
    name: "stand.plate",
    inner: L(k.sideSeam(PLATE, -PLATE_H / 2, P, 8), { tone: "faint" }),
    extra: groove + screwRings + screwDots,
  });

  // Front mm ruler strip (Dobot 150..300 mm workspace ticks, rooted on strip edge)
  const strip = { x: -42, y: PLATE.y + PLATE.d - 14.5, w: 92, d: 6.8, r: 0.9 };
  const ticks = k.topTicks(strip.x + 5, strip.x + strip.w - 5, 3, 5, strip.y, 0.8, [1.8, 3.4], P);
  const stripExtra =
    L(ticks.minor, { tone: "lo" }) +
    L(ticks.major, { tone: "mid" }) +
    D([at([strip.x + 2.2, strip.y + strip.d / 2, 0.8]), at([strip.x + strip.w - 2.2, strip.y + strip.d / 2, 0.8])], { size: 0.45 });
  addSlab("stand", strip, 0, 0.8, { tone: "lo", crease: "none" }, { steps: 3, name: "stand.ruler", extra: stripExtra });

  // Small riveted spec plate ("TAP BENCH" + rule lines free: true)
  const spec = { x: -134, y: PLATE.y + PLATE.d - 20, w: 46, d: 12.5, r: 1.2 };
  const specExtra =
    L(k.planOutline(k.insetPlan(spec, 1.5), 0.9, P, 3), { tone: "faint" }) +
    k.faceTextSvg(k.topMatrix([spec.x + 5.5, spec.y + 5.4], 0.9, P, "x"), "TAP BENCH", { size: 3.0, tone: "mid" }) +
    L(k.lineOnTop([spec.x + 5.5, spec.y + 8.6], [spec.x + 34, spec.y + 8.6], 0.9, P), { tone: "lo", free: true }) +
    L(k.lineOnTop([spec.x + 5.5, spec.y + 10.4], [spec.x + 24, spec.y + 10.4], 0.9, P), { tone: "lo", free: true }) +
    D(
      [
        at([spec.x + 2.4, spec.y + 2.6, 0.9]),
        at([spec.x + spec.w - 2.4, spec.y + 2.6, 0.9]),
        at([spec.x + 2.4, spec.y + spec.d - 2.6, 0.9]),
        at([spec.x + spec.w - 2.4, spec.y + spec.d - 2.6, 0.9]),
      ],
      { size: 0.42 },
    );
  addSlab("stand", spec, 0, 0.9, { tone: "lo", crease: "none" }, { steps: 3, name: "stand.spec", extra: specExtra });
}

// ---------------------------------------------------------------------------
// 2. Role A: Dobot Magician Arm (clamped base, turntable, shoulder, articulated arm, lit stylus)
// ---------------------------------------------------------------------------
function buildDobotStatic() {
  const OWNER = "dobot.base";

  // Two bench hold-down clamps (front + left) pressing cleanly onto DOBOT_FLANGE rim — never hand-holding!
  const clampFront = { x: -104, y: DOBOT_FLANGE.y + DOBOT_FLANGE.d, w: 14, d: 5.5, r: 1.4 };
  addSlab("dobot", clampFront, 0, DOBOT_Z0, { tone: "mid" }, { steps: 3, bevel: 0.35, name: "dobot.clampF", owner: OWNER });
  addSlab("dobot", { x: -103, y: DOBOT_BASE.y + DOBOT_BASE.d + 0.2, w: 12, d: 8.2, r: 1.2 }, DOBOT_Z0, 2.4, { tone: "mid" }, {
    steps: 3,
    name: "dobot.clampFTab",
    owner: OWNER,
    extra: D([at([-97, DOBOT_FLANGE.y + DOBOT_FLANGE.d + 2.6, DOBOT_Z0 + 2.4])], { size: 0.5 }),
  });

  const clampLeft = { x: DOBOT_FLANGE.x - 5.5, y: -5, w: 5.5, d: 14, r: 1.4 };
  addSlab("dobot", clampLeft, 0, DOBOT_Z0, { tone: "mid" }, { steps: 3, bevel: 0.35, name: "dobot.clampL", owner: OWNER });
  addSlab("dobot", { x: DOBOT_FLANGE.x - 4.9, y: -4, w: 8.2, d: 12, r: 1.2 }, DOBOT_Z0, 2.4, { tone: "mid" }, {
    steps: 3,
    name: "dobot.clampLTab",
    owner: OWNER,
    extra: D([at([DOBOT_FLANGE.x - 2.6, 2, DOBOT_Z0 + 2.4])], { size: 0.5 }),
  });

  // Lower mounting flange + main Dobot housing
  addSlab("dobot", DOBOT_FLANGE, 0, DOBOT_Z0, { tone: "lo" }, { steps: 6, bevel: 0.5, name: "dobot.plinth", owner: OWNER });
  const baseTopDetail =
    L(k.planOutline(k.insetPlan(DOBOT_BASE, 3.5), DOBOT_TOP, P, 6), { tone: "faint" }) +
    D(k.corners(DOBOT_BASE, 6.5).map(([x, y]) => at([x, y, DOBOT_TOP])), { size: 0.45 });
  addSlab("dobot", DOBOT_BASE, DOBOT_Z0, DOBOT_H, { tone: "mid" }, {
    steps: 6,
    bevel: 1.0,
    name: "dobot.housing",
    owner: OWNER,
    inner: L(k.sideSeam(DOBOT_BASE, 13.5, P, 6), { tone: "faint" }),
    extra: baseTopDetail,
  });

  // Visible rear-side power control cluster on left-front deck: red power toggle switch & green status LED
  const swHousing = { x: -123.2, y: 12.0, w: 8.2, d: 11.5, r: 1.2 };
  addSlab("dobot", swHousing, DOBOT_TOP, 2.2, { tone: "mid" }, { steps: 2, name: "dobot.swBox", owner: OWNER });
  // Red power rocker toggle switch
  addSlab("dobot", { x: -121.3, y: 13.8, w: 4.4, d: 7.9, r: 0.7 }, DOBOT_TOP + 2.2, 2.2, { tone: "red", className: "tb-red-switch" }, {
    steps: 2,
    name: "dobot.pwrSwitch",
    owner: OWNER,
    extra: L(k.lineOnTop([-121.3, 17.8], [-116.9, 17.8], DOBOT_TOP + 4.4, P), { tone: "red" }),
  });
  // Green status LED bezel & dot right beside the switch
  const ledAt = [-119.0, 5.5];
  addCyl("dobot", ledAt[0], ledAt[1], 2.2, DOBOT_TOP, 1.4, { tone: "mid" }, {
    steps: 14,
    name: "dobot.ledBezel",
    owner: OWNER,
    extra: `<circle class="tb-led-green" cx="${at([ledAt[0], ledAt[1], DOBOT_TOP + 1.4])[0].toFixed(1)}" cy="${at([ledAt[0], ledAt[1], DOBOT_TOP + 1.4])[1].toFixed(1)}" r="1.45"/>`,
  });

  // Rear USB-serial port boss on the -y face of DOBOT_FLANGE at z = CABLE_Z
  const comPortF = G.frameAlong([-114, DOBOT_FLANGE.y, CABLE_Z], [0, -1, 0]);
  addDisc("dobot", comPortF, 0, 2.3, 1.5, { tone: "mid" }, { name: "dobot.comPort", owner: OWNER });

  // Turntable collar + rotating waist cylinder with radial ticks
  addCyl("dobot", TURN_C[0], TURN_C[1], TURN_R + 1.8, DOBOT_TOP, 2.5, { tone: "lo" }, { steps: 36, name: "dobot.turnCollar", owner: OWNER });
  const waistTicks = k.radialTicks(TURN_C[0], TURN_C[1], TURN_R - 0.8, 36, 6, TURN_TOP, [1.2, 2.4], P);
  addCyl("dobot", TURN_C[0], TURN_C[1], TURN_R, DOBOT_TOP + 2.5, TURN_TOP - (DOBOT_TOP + 2.5), { tone: "mid" }, {
    steps: 36,
    bevel: 0.7,
    name: "dobot.turntable",
    owner: OWNER,
    inner: L(k.sideArc(TURN_C[0], TURN_C[1], TURN_R, DOBOT_TOP + 6.5, P, 28), { tone: "faint" }),
    extra: L(waistTicks.minor, { tone: "lo" }) + L(waistTicks.major, { tone: "mid" }),
  });

  // Vertical shoulder pedestal + twin yoke cheeks + flush split shoulder servo drum
  const ped = { x: TURN_C[0] - 9, y: TURN_C[1] - 9.5, w: 18, d: 19, r: 3 };
  addSlab("dobot", ped, TURN_TOP, 8.5, { tone: "mid" }, { steps: 4, bevel: 0.5, name: "dobot.pedestal", owner: OWNER });
  // Back servo end-cap flush on outer -y face of cheekBack
  const shDrumF = G.frameAlong(SHOULDER, [0, 1, 0]);
  addDisc("dobot", shDrumF, -11.8, -9.5, 5.1, { tone: "mid" }, { name: "dobot.shCapBack", owner: OWNER });
  // Back cheek (y: -9.5..-3.5)
  addSlab("dobot", { x: TURN_C[0] - 7, y: TURN_C[1] - 9.5, w: 14, d: 6, r: 2.2 }, TURN_TOP + 8.5, 14.5, { tone: "mid" }, {
    steps: 4,
    bevel: 0.4,
    name: "dobot.cheekBack",
    owner: OWNER,
  });
  // Inner axle hub flush between cheekBack (-3.5) and cheekFront (+3.5)
  addDisc("dobot", shDrumF, -3.5, 3.5, 5.0, { tone: "hi", crease: "lo" }, { name: "dobot.shAxle", owner: "dobot.arm" });
  // Front cheek (y: +3.5..+9.5)
  addSlab("dobot", { x: TURN_C[0] - 7, y: TURN_C[1] + 3.5, w: 14, d: 6, r: 2.2 }, TURN_TOP + 8.5, 14.5, { tone: "mid" }, {
    steps: 4,
    bevel: 0.4,
    name: "dobot.cheekFront",
    owner: OWNER,
    extra: D([at([TURN_C[0] - 3.5, TURN_C[1] + 6.5, TURN_TOP + 23]), at([TURN_C[0] + 3.5, TURN_C[1] + 6.5, TURN_TOP + 23])], { size: 0.42 }),
  });
  // Front servo motor drum flush on outer +y face of cheekFront (+9.5..+12.2)
  addDisc("dobot", shDrumF, 9.5, 12.2, 5.5, { tone: "hi", crease: "lo" }, {
    name: "dobot.shDrumFront",
    owner: OWNER,
    extra: D(G.dotsOf(shDrumF, 12.2, 3.6, 6, P, { all: true }), { size: 0.42 }),
  });
}

// Articulated linkage helper (built at rest pose for audit, and rebuilt per frame in live JS)
function linkFrame(a, b) {
  const axis = G.unit3(G.sub3(b, a));
  const side = G.unit3(G.cross3([0, 0, 1], axis));
  const up = G.unit3(G.cross3(axis, side));
  return { F: G.frameOf(a, axis, side, up), len: G.len3(G.sub3(b, a)), axis, side, up };
}

function buildDobotArmRest() {
  const OWNER = "dobot.arm";
  const { shoulder, elbow, wrist, tip, ux, uy } = REST_IK;

  // 1. Upper arm main beam (shoulder axle r=5.0 -> elbow drum r=5.0, strictly flush!)
  const upL = linkFrame(shoulder, elbow);
  const upPaths = G.prismOf(upL.F, rectPoly(-2.8, 2.8, -3.2, 3.2, 1.1, 3), 5.0, upL.len - 5.0, P);
  const upShape = rec(A.prism(upL.F, rectPoly(-2.8, 2.8, -3.2, 3.2, 1.1, 3), 5.0, upL.len - 5.0, { name: "dobot.upperArm", owner: OWNER }));
  put("dobot", G.lerp3(shoulder, elbow, 0.5), `<g data-arm="upper">${S(upPaths, { tone: "hi", crease: "lo" })}</g>`, {
    name: "dobot.upperArm",
    shapes: [upShape],
  });

  // 2. Parallel linkage tie-rod behind upper arm (tangent to shAxle & elbowDrum r=5.0)
  const parOff = G.mul3(upL.up, 6.12);
  const pA = G.add3(shoulder, parOff);
  const pB = G.add3(elbow, parOff);
  const parL = linkFrame(pA, pB);
  const parPaths = G.disc(0, parL.len, 1.15, parL.F, P, { steps: 14 });
  const parShape = rec(A.disc(parL.F, 0, parL.len, 1.15, { name: "dobot.tieRod", owner: OWNER }));
  put("dobot", G.lerp3(pA, pB, 0.5), `<g data-arm="tie">${S(parPaths, { tone: "mid", crease: "none" })}</g>`, {
    name: "dobot.tieRod",
    shapes: [parShape],
  });

  // 3. Elbow servo joint drum
  const elAxis = [-uy, ux, 0];
  const elF = G.frameAlong(elbow, elAxis);
  const elPaths = G.disc(-6.2, 6.2, 5.0, elF, P, { steps: 24 });
  const elDots = D(G.dotsOf(elF, 6.2, 3.1, 6, P, { all: true }), { size: 0.42 });
  const elShape = rec(A.disc(elF, -6.2, 6.2, 5.0, { name: "dobot.elbowDrum", owner: OWNER }));
  put("dobot", elbow, `<g data-arm="elbow">${S(elPaths, { tone: "hi", crease: "lo" })}${elDots}</g>`, {
    name: "dobot.elbowDrum",
    shapes: [elShape],
  });

  // 4. Forearm beam (elbow drum r=5.0 -> wrist knuckle drum r=3.5, strictly flush!)
  const foreL = linkFrame(elbow, wrist);
  const forePaths = G.prismOf(foreL.F, rectPoly(-2.4, 2.4, -2.5, 2.5, 0.85, 2), 5.0, foreL.len - 3.5, P);
  const foreShape = rec(A.prism(foreL.F, rectPoly(-2.4, 2.4, -2.5, 2.5, 0.85, 2), 5.0, foreL.len - 3.5, { name: "dobot.forearm", owner: OWNER }));
  put("dobot", G.lerp3(elbow, wrist, 0.5), `<g data-arm="forearm">${S(forePaths, { tone: "hi", crease: "lo" })}</g>`, {
    name: "dobot.forearm",
    shapes: [foreShape],
  });

  // 5. Rigid vertical end-effector group (translates with translateAlong(P, [dx, dy, dz])!)
  // Cylindrical wrist knuckle drum (axis [0, 1, 0]) -> horizontal pen-holder arm -> pen clamp -> thumb screw -> LIT stylus
  const [tx, ty, tz] = tip;
  const wrF = G.frameAlong(wrist, [0, 1, 0]);
  addDisc("dobot", wrF, -4.4, 4.4, 3.5, { tone: "mid" }, {
    name: "dobot.wrist",
    owner: OWNER,
    group: "head",
    steps: 20,
    extra: D(G.dotsOf(wrF, 4.4, 2.1, 4, P, { all: true }), { size: 0.4 }),
  });

  // Horizontal pen-holder arm bridging wrist knuckle (r=3.5) to pen clamp (-x face 4.4)
  const holderL = linkFrame([wrist[0], wrist[1], tz + 21], [tx, ty, tz + 21]);
  addPrism("dobot", holderL.F, rectPoly(-2.4, 2.4, -2.3, 2.3, 0.8, 2), 3.5, holderL.len - 4.4, { tone: "mid" }, {
    name: "dobot.penArm",
    owner: OWNER,
    group: "head",
  });

  // Pen clamp collar split into lower + upper collars wrapping stylus barrel
  const clampPlan = { x: tx - 4.4, y: ty - 4.4, w: 8.8, d: 8.8, r: 2.4 };
  addSlab("dobot", clampPlan, tz + 16.5, 9.0, { tone: "mid" }, {
    steps: 4,
    bevel: 0.45,
    name: "dobot.penClamp",
    owner: OWNER,
    group: "head",
  });

  // Knurled thumb screw on the +y front side of the pen clamp
  const thumbF = G.frameAlong([tx, ty + 4.4, tz + 21], [0, 1, 0]);
  addDisc("dobot", thumbF, 0, 2.4, 1.35, { tone: "mid", crease: "none" }, { name: "dobot.thumbNeck", owner: OWNER, group: "head" });
  const knurlRibs = k.fadedSvg(G.ribsOf(thumbF, 2.4, 6.2, 2.7, 16, P, { fade: [0.08, 0.48], seams: true }), { tone: "lo" });
  addDisc("dobot", thumbF, 2.4, 6.2, 2.7, { tone: "mid" }, {
    name: "dobot.thumbHead",
    owner: OWNER,
    group: "head",
    extra: knurlRibs,
  });

  // THE ONE LIT ACCENT (lit: true): Capacitive stylus (lower nib + barrel below clamp, upper shaft above clamp)
  // Built in two clean flush segments below & above the pen clamp so painter's order is exact!
  const nibF = G.frameOf([tx, ty, tz], [0, 0, 1], [1, 0, 0], [0, 1, 0]);
  const lowerStyPaths = G.solidOf(
    [
      [0, 0.8],
      [0.6, 1.45, 1],
      [2.6, 1.75, 1],
      [3.0, 2.05],
      [16.5, 2.05],
    ],
    nibF,
    P,
    { steps: 20, smooth: { rows: 3 } },
  );
  const lowerStyShape = rec(
    A.solid(
      nibF,
      [
        [0, 0.8],
        [0.6, 1.45, 1],
        [2.6, 1.75, 1],
        [3.0, 2.05],
        [16.5, 2.05],
      ],
      { name: "dobot.stylusLower", owner: OWNER },
    ),
  );
  put("dobot", [tx, ty, tz + 8], S(lowerStyPaths, { tone: "hi", lit: true, crease: "lo", inner: L(k.sideArc(tx, ty, 2.05, tz + 5.5, P, 16), { tone: "lo" }) }), {
    name: "dobot.stylusLower",
    shapes: [lowerStyShape],
    group: "head",
  });

  // Upper lit stylus shaft + foil grounding collar above the pen clamp
  addCyl("dobot", tx, ty, 2.45, tz + 25.5, 2.4, { tone: "hi", lit: true }, {
    steps: 24,
    name: "dobot.stylusCollar",
    owner: OWNER,
    group: "head",
  });
  addCyl("dobot", tx, ty, 1.85, tz + 27.9, 9.6, { tone: "hi", lit: true }, {
    steps: 24,
    bevel: 0.35,
    name: "dobot.stylusUpper",
    owner: OWNER,
    group: "head",
  });
}

// ---------------------------------------------------------------------------
// 3. Role B: Flat iPad Cradle & Touchscreen (fixed alignment bumpers + bumpable iPad group)
// ---------------------------------------------------------------------------
function buildIpadStation() {
  // 4 fixed bench alignment bumper pads framing the iPad (wide open centre gap for Wi-Fi telemetry port)
  const gap = 4.2;
  const bumpers = [
    { x: IPAD.x - gap - 5, y: IPAD.y + 6, w: 5, d: 16, r: 1.2 }, // left-back
    { x: IPAD.x - gap - 5, y: IPAD.y + IPAD.d - 22, w: 5, d: 16, r: 1.2 }, // left-front
    { x: IPAD.x + IPAD.w + gap, y: IPAD.y + 6, w: 5, d: 16, r: 1.2 }, // right-back
    { x: IPAD.x + IPAD.w + gap, y: IPAD.y + IPAD.d - 22, w: 5, d: 16, r: 1.2 }, // right-front
  ];
  bumpers.forEach((b, i) => {
    addSlab("ipadBase", b, 0, 2.8, { tone: "lo" }, {
      steps: 3,
      bevel: 0.3,
      name: `ipad.bumper${i}`,
      extra: D([at([b.x + b.w / 2, b.y + 3.5, 2.8]), at([b.x + b.w / 2, b.y + b.d - 3.5, 2.8])], { size: 0.4 }),
    });
  });

  // Low-profile taped alignment reference strips on bench at front & back
  addSlab("ipadBase", { x: IPAD.x + 16, y: IPAD.y + IPAD.d + gap, w: 32, d: 3.4, r: 0.8 }, 0, 1.0, { tone: "lo", crease: "none" }, {
    steps: 2,
    name: "ipad.tapeFront",
  });
  addSlab("ipadBase", { x: IPAD.x + 16, y: IPAD.y - gap - 3.4, w: 32, d: 3.4, r: 0.8 }, 0, 1.0, { tone: "lo", crease: "none" }, {
    steps: 2,
    name: "ipad.tapeBack",
  });

  // Movable iPad assembly (data-group="ipad" shifts cleanly on Bump!)
  const IOWN = "ipad.body";
  const ipadHalo = `<path class="iso-halo" d="${k.haloOf(IPAD, 0, 2.5, P)}" style="filter:blur(5px)"/>`;
  byDepth(k.corners(IPAD, 9)).forEach(([px, py], idx) => {
    addCyl("ipad", px, py, 2.8, 0, IPAD_PAD_H, { tone: "lo" }, {
      steps: 14,
      name: `ipad.pad${idx}`,
      owner: IOWN,
      group: "ipad",
    });
    if (idx === 0) {
      // Prepend halo inside the first pad's group wrapper
      const item = R.items[R.items.length - 1];
      item.svg = item.svg.replace('<g data-group="ipad">', `<g data-group="ipad">${ipadHalo}`);
    }
  });

  // Glass display inlay drawn true in the z = IPAD_TOP horizontal plane
  const glassOutline = k.planOutline(GLASS, IPAD_TOP, P, 6);
  const glassInner = k.planOutline(k.insetPlan(GLASS, 3.2), IPAD_TOP, P, 4);
  const glassFill = k.pathOf(k.roundedPlan(GLASS, 6).map(([x, y]) => at([x, y, IPAD_TOP])), true);
  // Subtle 4-corner optical calibration marks (closed rings + dots -> zero open line ends!)
  const calPts = k.corners(GLASS, 6.2);
  const calRings = L(calPts.map(([x, y]) => k.ring(x, y, 1.6, IPAD_TOP, P, 14)).join(""), { tone: "lo" });
  const calDots = D(calPts.map(([x, y]) => at([x, y, IPAD_TOP])), { size: 0.45, tone: "mid" });

  // Bezel camera dot + home bar pill (closed outline)
  const camDot = D([at([IPAD.x + 2.2, IPAD_C[1], IPAD_TOP])], { size: 0.55, tone: "lo" });
  const homePill = L(k.planOutline({ x: IPAD.x + IPAD.w - 3.0, y: IPAD_C[1] - 6, w: 1.2, d: 12, r: 0.6 }, IPAD_TOP, P, 3), { tone: "lo" });

  // Initial green target ring + red touch dot + history + stylus shadow on glass
  const initTgt = [IPAD_C[0] + 4, IPAD_C[1] - 4];
  const initTouch = [IPAD_C[0] + 5.6, IPAD_C[1] - 2.9];
  const screenMarkup = [
    `<path class="tb-glass" d="${glassFill}"/>`,
    L(glassOutline, { tone: "lo" }),
    L(glassInner, { tone: "faint" }),
    calRings,
    calDots,
    camDot,
    homePill,
    `<g data-part="touch-trail"></g>`,
    `<path data-part="stylus-shadow" class="tb-shadow-dot" d="${k.ring(initTgt[0], initTgt[1], 2.2, IPAD_TOP, P, 16)}"/>`,
    `<path data-part="target-ring" class="iso-line tb-target" data-tone="green" d="${k.ring(initTgt[0], initTgt[1], 4.2, IPAD_TOP, P, 24)}"/>`,
    `<circle data-part="target-dot" class="tb-target-dot" cx="${at([initTgt[0], initTgt[1], IPAD_TOP])[0].toFixed(1)}" cy="${at([initTgt[0], initTgt[1], IPAD_TOP])[1].toFixed(1)}" r="1.0"/>`,
    `<path data-part="touch-ripple" class="iso-line tb-ripple" data-tone="red" d="${k.ring(initTouch[0], initTouch[1], 2.4, IPAD_TOP, P, 18)}"/>`,
    `<circle data-part="touch-dot" class="tb-touch-dot" cx="${at([initTouch[0], initTouch[1], IPAD_TOP])[0].toFixed(1)}" cy="${at([initTouch[0], initTouch[1], IPAD_TOP])[1].toFixed(1)}" r="1.8"/>`,
  ].join("");

  addSlab("ipad", IPAD, IPAD_PAD_H, IPAD_H, { tone: "hi", crease: "lo" }, {
    steps: 6,
    bevel: 0.7,
    name: "ipad.chassis",
    owner: IOWN,
    group: "ipad",
    inner: L(k.sideSeam(IPAD, IPAD_PAD_H + IPAD_H * 0.5, P, 6), { tone: "faint" }),
    extra: screenMarkup,
  });

  // Right-side wireless / USB-C telemetry port boss on iPad chassis (+x edge)
  const rfBossF = G.frameAlong([IPAD.x + IPAD.w, IPAD_C[1], IPAD_PAD_H + IPAD_H * 0.55], [1, 0, 0]);
  addDisc("ipad", rfBossF, 0, 1.8, 1.45, { tone: "mid" }, { name: "ipad.rfPort", owner: IOWN, group: "ipad" });
}

// ---------------------------------------------------------------------------
// 4. Vision PR #32: Twin Logitech C920 Stereo Camera Posts
// ---------------------------------------------------------------------------
function buildCameraPost(tag, pos, portDir) {
  const [cx, cy] = pos;
  const OWNER = `cam.${tag}`;

  // Base flange (z = 0..1.5, clear below usbPort z = 3.2 +- 1.55) with 3 mounting bolts + collar
  const boltPts = [0, 120, 240].map((deg) => at([cx + 4.8 * Math.cos(deg * DEG), cy + 4.8 * Math.sin(deg * DEG), 1.5]));
  addCyl("vision", cx, cy, 6.5, 0, 1.5, { tone: "lo" }, {
    steps: 28,
    name: `cam.${tag}.flange`,
    owner: OWNER,
    extra: D(boltPts, { size: 0.42 }),
  });
  addCyl("vision", cx, cy, 4.4, 1.5, 4.7, { tone: "mid" }, { steps: 24, name: `cam.${tag}.collar`, owner: OWNER });

  // USB cable exit port boss on base collar at z = CABLE_Z (sits cleanly above flange z = 1.5!)
  const portOrigin = [cx + portDir[0] * 4.4, cy + portDir[1] * 4.4, CABLE_Z];
  const portF = G.frameAlong(portOrigin, portDir);
  addDisc("vision", portF, 0, 2.2, 1.55, { tone: "mid" }, { name: `cam.${tag}.usbPort`, owner: OWNER });

  // Lower vertical post (split cleanly below & above clamp block)
  const seamArcs = [22, 38].map((z) => k.sideArc(cx, cy, 2.4, z, P, 16)).join("");
  addCyl("vision", cx, cy, 2.4, 6.2, CAM_Z - 4.5 - 6.2, { tone: "mid", crease: "none" }, {
    steps: 24,
    name: `cam.${tag}.postLo`,
    owner: OWNER,
    inner: L(seamArcs, { tone: "faint" }),
  });

  // Clamp block + side knurled thumb screw
  const clamp = { x: cx - 5.2, y: cy - 5.2, w: 10.4, d: 10.4, r: 2.0 };
  addSlab("vision", clamp, CAM_Z - 4.5, 9.0, { tone: "mid" }, { steps: 4, bevel: 0.45, name: `cam.${tag}.clamp`, owner: OWNER });
  const tsDir = tag === "L" ? [-1, 0, 0] : [1, 0, 0];
  const tsF = G.frameAlong([cx + tsDir[0] * 5.2, cy, CAM_Z], tsDir);
  addDisc("vision", tsF, 0, 2.2, 1.3, { tone: "mid", crease: "none" }, { name: `cam.${tag}.tsNeck`, owner: OWNER });
  const tsKnurl = k.fadedSvg(G.ribsOf(tsF, 2.2, 5.6, 2.5, 16, P, { fade: [0.08, 0.48], seams: true }), { tone: "lo" });
  addDisc("vision", tsF, 2.2, 5.6, 2.5, { tone: "mid" }, { name: `cam.${tag}.tsHead`, owner: OWNER, extra: tsKnurl });

  // Upper post + cap
  addCyl("vision", cx, cy, 2.4, CAM_Z + 4.5, CAM_TOP - 1.8 - (CAM_Z + 4.5), { tone: "mid", crease: "none" }, {
    steps: 24,
    name: `cam.${tag}.postHi`,
    owner: OWNER,
  });
  addCyl("vision", cx, cy, 3.0, CAM_TOP - 1.8, 1.8, { tone: "mid" }, { steps: 24, name: `cam.${tag}.cap`, owner: OWNER });

  // Forward mount bracket arm + swivel ball joint
  const armPlan = { x: cx - 2.4, y: cy + 5.2, w: 4.8, d: 7.0, r: 1.2 };
  addSlab("vision", armPlan, CAM_Z - 2.2, 4.4, { tone: "mid" }, { steps: 3, name: `cam.${tag}.arm`, owner: OWNER });

  const ballC = [cx, cy + 13.8, CAM_Z];
  const ballPaths = G.sphereOf(ballC, 2.6, P, { steps: 20 });
  const ballShape = rec(A.ball(ballC, 2.6, { name: `cam.${tag}.ball`, owner: OWNER }));
  put("vision", ballC, S(ballPaths, { tone: "mid" }), { name: `cam.${tag}.ball`, shapes: [ballShape] });

  // Logitech C920 camera head aimed down at the iPad centre [IPAD_C[0], IPAD_C[1], IPAD_TOP]
  const camPivot = G.add3(ballC, [0, 2.0, -1.6]);
  const aim = G.unit3(G.sub3([IPAD_C[0], IPAD_C[1], IPAD_TOP], camPivot));
  const camRight = G.unit3(G.cross3(aim, [0, 0, 1]));
  const camUp = G.unit3(G.cross3(camRight, aim));
  const camF = G.frameOf(camPivot, aim, camRight, camUp);

  // C920 pill-shaped rectangular housing (width 17, height 6, depth 5.5)
  const bodyPoly = rectPoly(-8.5, 8.5, -3.0, 3.0, 2.0, 3);
  addPrism("vision", camF, bodyPoly, 0, 5.4, { tone: "hi", crease: "lo" }, { name: `cam.${tag}.body`, owner: OWNER });

  // Stepped cylindrical lens barrel protruding forward along aim toward iPad
  const lensProf = [
    [5.4, 2.9],
    [7.4, 2.9],
    [7.4, 2.25],
    [9.4, 2.25],
  ];
  const lensPaths = G.solidOf(lensProf, camF, P, { steps: 20 });
  const lensShape = rec(A.solid(camF, lensProf, { name: `cam.${tag}.lens`, owner: OWNER }));
  const lensGlass = L(G.circleOf(camF, 9.4, 1.55, P, 24), { tone: "blue" });
  const lensLed = D([at(G.pointOf(camF, 5.5, 5.5, 0))], { size: 0.55, tone: "hi" });
  put("vision", G.add3(camPivot, G.mul3(aim, 7.4)), S(lensPaths, { tone: "hi", crease: "lo" }) + lensGlass + lensLed, {
    name: `cam.${tag}.lens`,
    shapes: [lensShape],
  });
}

// ---------------------------------------------------------------------------
// 5. Roles C & D: Host Laptop / Live-Chart Station
// ---------------------------------------------------------------------------
function screenMatrix() {
  // Local 2D coordinates on tilted laptop display face:
  // u in [0..LID_W] along +x, v in [0..LID_H] from top edge downward toward hinge!
  const topOrigin = [
    LAPTOP.x,
    LID_Y0 + LID_THICK / 2 - Math.sin(LID_TILT) * LID_H,
    LID_Z0 + Math.cos(LID_TILT) * LID_H,
  ];
  const p0 = at(topOrigin);
  const pu = at([topOrigin[0] + 1, topOrigin[1], topOrigin[2]]);
  const pv = at([topOrigin[0], topOrigin[1] + Math.sin(LID_TILT), topOrigin[2] - Math.cos(LID_TILT)]);
  const a = pu[0] - p0[0];
  const b = pu[1] - p0[1];
  const c = pv[0] - p0[0];
  const d = pv[1] - p0[1];
  return `matrix(${a.toFixed(4)} ${b.toFixed(4)} ${c.toFixed(4)} ${d.toFixed(4)} ${p0[0].toFixed(2)} ${p0[1].toFixed(2)})`;
}

function buildLaptopStation() {
  const LOWN = "laptop.body";
  const lapHalo = `<path class="iso-halo" d="${k.haloOf(LAPTOP, 0, 4, P)}" style="filter:blur(6px)"/>`;

  // 4 rubber feet under laptop base
  byDepth(k.corners(LAPTOP, 9)).forEach(([fx, fy], idx) => {
    addCyl("laptop", fx, fy, 3.0, 0, LAPTOP_FOOT_H, { tone: "lo" }, { steps: 14, name: `laptop.foot${idx}`, owner: LOWN });
    if (idx === 0) R.items[R.items.length - 1].svg = lapHalo + R.items[R.items.length - 1].svg;
  });

  // Machined laptop base deck with keyboard well, trackpad, palm-rest notch
  const kbWell = { x: LAPTOP.x + 6, y: LAPTOP.y + 11, w: LAPTOP.w - 12, d: 30, r: 1.8 };
  const trackpad = { x: LAPTOP.x + 25, y: LAPTOP.y + 45, w: 28, d: 16, r: 1.8 };
  const deckExtra =
    L(k.planOutline(kbWell, LAPTOP_TOP, P, 4), { tone: "lo" }) +
    L(k.planOutline(trackpad, LAPTOP_TOP, P, 4), { tone: "lo" }) +
    L(k.planOutline(k.insetPlan(trackpad, 1.2), LAPTOP_TOP, P, 3), { tone: "faint" }) +
    D([at([LAPTOP.x + LAPTOP.w - 6, LAPTOP.y + 6.5, LAPTOP_TOP])], { size: 0.6, tone: "hi" }) +
    L(k.planOutline({ x: LAPTOP.x + 31, y: LAPTOP.y + LAPTOP.d - 2.2, w: 16, d: 1.4, r: 0.7 }, LAPTOP_TOP, P, 3), { tone: "lo" });

  addSlab("laptop", LAPTOP, LAPTOP_FOOT_H, LAPTOP_BASE_H, { tone: "mid" }, {
    steps: 6,
    bevel: 0.85,
    name: "laptop.base",
    owner: LOWN,
    inner: L(k.sideSeam(LAPTOP, LAPTOP_FOOT_H + LAPTOP_BASE_H * 0.5, P, 6), { tone: "faint" }),
    extra: deckExtra,
  });

  // Compact tactile keycap grid (4 rows x 9 cols inside keyboard well, single compound item for clean audit!)
  const keySvgs = [];
  const kCols = 9;
  const kRows = 4;
  const padX = 2.0;
  const padY = 2.0;
  const cellW = (kbWell.w - padX * 2) / kCols;
  const cellD = (kbWell.d - padY * 2) / kRows;
  for (let r = 0; r < kRows; r++) {
    for (let c = 0; c < kCols; c++) {
      // Bottom row merges middle 3 keys into a spacebar
      if (r === kRows - 1 && (c === 3 || c === 4)) continue;
      const span = r === kRows - 1 && c === 2 ? 3 : 1;
      const kp = {
        x: kbWell.x + padX + c * cellW + 0.65,
        y: kbWell.y + padY + r * cellD + 0.65,
        w: span * cellW - 1.3,
        d: cellD - 1.3,
        r: 0.9,
      };
      keySvgs.push(S(k.slabOf(kp, LAPTOP_TOP, 1.0, P, 1), { tone: "mid", crease: "faint" }));
    }
  }
  const keyDeckShape = rec(A.slab(k.insetPlan(kbWell, 1.8), LAPTOP_TOP, 1.0, { name: "laptop.keys", owner: LOWN }, 4));
  put("laptop", [kbWell.x + kbWell.w / 2, kbWell.y + kbWell.d / 2, LAPTOP_TOP + 0.5], keySvgs.join(""), {
    name: "laptop.keys",
    shapes: [keyDeckShape],
  });

  // 3 rear USB port collars on laptop -y edge at z = CABLE_Z (x = 76, 88, 100)
  [76, 88, 100].forEach((px, idx) => {
    const pf = G.frameAlong([px, LAPTOP.y, CABLE_Z], [0, -1, 0]);
    addDisc("laptop", pf, 0, 2.5, 1.75, { tone: "mid" }, { name: `laptop.usbPort${idx}`, owner: LOWN });
  });

  // Top-left wireless telemetry receiver puck on laptop deck (clearly visible & unobstructed!)
  const rxPuckAt = [LAPTOP.x + 3.2, IPAD_C[1] + 6];
  addCyl("laptop", rxPuckAt[0], rxPuckAt[1], 2.1, LAPTOP_TOP, 1.8, { tone: "mid" }, {
    steps: 16,
    name: "laptop.rfPort",
    owner: LOWN,
  });

  // Twin cylindrical display hinge barrels along +x
  const hingeF = G.frameOf([LAPTOP.x, LID_Y0, LID_Z0], [1, 0, 0], [0, 1, 0], [0, 0, 1]);
  addDisc("laptop", hingeF, 8, 22, 1.7, { tone: "mid" }, { name: "laptop.hingeL", owner: LOWN });
  addDisc("laptop", hingeF, LID_W - 22, LID_W - 8, 1.7, { tone: "mid" }, { name: "laptop.hingeR", owner: LOWN });

  // Tilted machined laptop lid (prism extruded along +x, tilted back by LID_TILT!)
  // Frame: origin [LAPTOP.x, LID_Y0, LID_Z0], axis +x, u along lid thickness (outward +y tilted), v along lid height (upward tilted back)
  const lidU = [0, Math.cos(LID_TILT), Math.sin(LID_TILT)];
  const lidV = [0, -Math.sin(LID_TILT), Math.cos(LID_TILT)];
  const lidF = G.frameOf([LAPTOP.x, LID_Y0, LID_Z0], [1, 0, 0], lidU, lidV);
  const lidProfile = rectPoly(-LID_THICK / 2, LID_THICK / 2, 0, LID_H, 1.2, 3);

  // Live error-vs-tap chart drawn strictly in the tilted screen plane!
  // Screen local box: u in [4.2..73.8] (width 69.6), v in [3.8..49.2] (height 45.4)
  const scrX = 4.2;
  const scrY = 3.8;
  const scrW = LID_W - 8.4;
  const scrH = LID_H - 8.6;
  const plotX = scrX + 5.5;
  const plotY = scrY + 11.5;
  const plotW = scrW - 9.0;
  const plotH = scrH - 17.5;
  // y-mapping for error in [0..6 mm]: y(err) = plotY + plotH * (1 - min(err, 6) / 6)
  const y1mm = (plotY + plotH * (1 - 1 / 6)).toFixed(2);
  const y3mm = (plotY + plotH * (1 - 3 / 6)).toFixed(2);
  const y5mm = (plotY + plotH * (1 - 5 / 6)).toFixed(2);

  const screenSvg = [
    `<clipPath id="tb-scr-clip"><rect x="${scrX}" y="${scrY}" width="${scrW}" height="${scrH}" rx="2.0"/></clipPath>`,
    `<g transform="${screenMatrix()}">`,
    `<rect class="tb-scr-bg" x="${scrX}" y="${scrY}" width="${scrW}" height="${scrH}" rx="2.0"/>`,
    `<g clip-path="url(#tb-scr-clip)">`,
    // Plot frame box (closed rect -> 0 floating ends, anchors all internal grid lines!)
    `<rect class="tb-plot-frame" x="${plotX}" y="${plotY}" width="${plotW}" height="${plotH}"/>`,
    // Grid lines edge-to-edge of plot frame (using tb-grid class, anchored cleanly on frame left & right)
    `<line class="tb-grid" x1="${plotX}" y1="${y5mm}" x2="${plotX + plotW}" y2="${y5mm}"/>`,
    `<line class="tb-grid" x1="${plotX}" y1="${y3mm}" x2="${plotX + plotW}" y2="${y3mm}"/>`,
    // 1 mm green accuracy target line (edge-to-edge of plot frame)
    `<line class="tb-goal-line" x1="${plotX}" y1="${y1mm}" x2="${plotX + plotW}" y2="${y1mm}"/>`,
    // Red vertical bump marker line (hidden until bump occurs, spans plot top-to-bottom)
    `<line data-part="bump-line" class="tb-bump-line" x1="${plotX}" y1="${plotY}" x2="${plotX}" y2="${plotY + plotH}" style="opacity:0"/>`,
    // Live error polyline + rolling mean polyline + latest dot
    `<path data-part="err-curve" class="tb-err-curve" d=""/>`,
    `<path data-part="mean-curve" class="tb-mean-curve" d=""/>`,
    `<g data-part="chart-dots"></g>`,
    // Crisp in-screen telemetry header & axis labels (text the machine displays!)
    `<text class="tb-scr-title" x="${plotX}" y="${scrY + 6.8}" font-size="3.9">ERROR (mm)</text>`,
    `<text data-part="scr-val" class="tb-scr-val" x="${plotX + plotW}" y="${scrY + 6.8}" font-size="4.1" text-anchor="end">3.7 mm</text>`,
    `<text class="tb-scr-sub" x="${plotX - 1.2}" y="${Number(y1mm) + 1.1}" font-size="2.8" text-anchor="end">1</text>`,
    `<text class="tb-scr-sub" x="${plotX - 1.2}" y="${Number(y5mm) + 1.1}" font-size="2.8" text-anchor="end">5</text>`,
    `<text class="tb-scr-sub" x="${plotX}" y="${plotY + plotH + 4.1}" font-size="2.7">1 mm GOAL</text>`,
    `<text data-part="scr-mode" class="tb-scr-sub" x="${plotX + plotW}" y="${plotY + plotH + 4.1}" font-size="2.7" text-anchor="end">RLS 0.95</text>`,
    `</g>`,
    `<rect class="iso-line" data-tone="lo" x="${scrX}" y="${scrY}" width="${scrW}" height="${scrH}" rx="2.0" style="fill:none"/>`,
    `</g>`,
  ].join("");

  addPrism("laptop", lidF, lidProfile, 0, LID_W, { tone: "hi", crease: "lo" }, {
    name: "laptop.lid",
    owner: LOWN,
    extra: screenSvg,
  });
}

// ---------------------------------------------------------------------------
// 5b. Jetson Orin Nano (WendyOS): cased module, finned heatsink top, fan, status LED, 3 USB ports
// ---------------------------------------------------------------------------
function buildJetsonStation() {
  const OWNER = "jetson.body";
  const top = JETSON_H;
  const seg = (a, b) => {
    const [ax, ay] = at(a);
    const [bx, by] = at(b);
    return `M${ax.toFixed(1)},${ay.toFixed(1)}L${bx.toFixed(1)},${by.toFixed(1)}`;
  };

  // Heatsink fins run along x across the top, with the fan ring in the middle
  const finPlan = k.insetPlan(JETSON, 2.2);
  const fins = [];
  for (let i = 1; i < 6; i++) {
    const fy = finPlan.y + (finPlan.d * i) / 6;
    fins.push(seg([finPlan.x, fy, top], [finPlan.x + finPlan.w, fy, top]));
  }
  const fan = L(k.planOutline({ x: JETSON.x + JETSON.w / 2 - 5, y: JETSON.y + JETSON.d / 2 - 5, w: 10, d: 10, r: 5 }, top, P, 6), {
    tone: "mid",
  });
  const ledPt = at([JETSON.x + JETSON.w - 2.0, JETSON.y + JETSON.d - 1.8, top]);
  const led = `<circle class="tb-led-green" cx="${ledPt[0].toFixed(1)}" cy="${ledPt[1].toFixed(1)}" r="0.85"/>`;
  addSlab("jetson", JETSON, 0, top, { tone: "mid" }, {
    steps: 4,
    bevel: 0.5,
    name: "jetson.body",
    owner: OWNER,
    extra: L(fins.join(""), { tone: "faint" }) + fan + led,
  });

  // USB ports on the back face at z = CABLE_Z: right C920, left C920, laptop link
  Object.entries(JETSON_PORTS).forEach(([tag, px]) => {
    const pf = G.frameAlong([px, JETSON.y, CABLE_Z], [0, -1, 0]);
    addDisc("jetson", pf, 0, 2.5, 1.55, { tone: "mid" }, { name: `jetson.port.${tag}`, owner: OWNER });
  });
}

// ---------------------------------------------------------------------------
// 6. Routed USB Cables (kit/tube.mjs) + Bench Cable Clamps + Wi-Fi Telemetry Pulse
// ---------------------------------------------------------------------------
function buildCablesAndTelemetry() {
  // Bench cable-lane comb clamps holding the parallel rear USB harness (x = -12 and x = 62)
  const clampXs = [-12, 62];
  const clampThick = 4.0;
  clampXs.forEach((cx, i) => {
    const plan = { x: cx - clampThick / 2, y: -75.5, w: clampThick, d: 11.0, r: 0.9 };
    addSlab("cables", plan, 0, 4.9, { tone: "mid" }, {
      steps: 3,
      bevel: 0.3,
      name: `cables.clamp${i}`,
      owner: `cables.clamp${i}`,
      extra: D([at([cx, -74.0, 4.9]), at([cx, -66.0, 4.9])], { size: 0.4 }),
    });
  });

  function addCable(name, control, { clamps = [] } = {}) {
    const route = G.fillet(control, CABLE_BEND, 12, { P, tube: CABLE_R });
    const total = G.pathLength(route);
    const gaps = [];
    const touch = [];
    for (const cx of clamps) {
      const hits = crossingsOf(route, [cx, -70, CABLE_Z], [1, 0, 0], 6.5);
      for (const s of hits) {
        gaps.push([Math.max(0, s - clampThick / 2), Math.min(total, s + clampThick / 2)]);
      }
      touch.push(`cables.clamp${clampXs.indexOf(cx)}`);
    }
    const id = nameFor(name);
    R.route(id, route, CABLE_R, { owner: id, limp: true, gaps, touch, bundle: "usb.harness", ends: [true, true] });
    tubePieces(route, CABLE_R, P, { maxLength: 30, spacing: 3.0, gaps, caps: true }).forEach((part, idx) => {
      put("cables", part.mid, tubeSvg(part, { tone: "mid" }), {
        name: `${id}:${idx}`,
        route: id,
        chunk: idx,
        shapes: [A.tube(part.points, part.radii)],
      });
    });
  }

  // Cable 1 (Dobot USB-Serial): rear Dobot flange port -> outer lane y = -73 -> Laptop USB port 3 (x = 100)
  addCable(
    "cable.dobotSerial",
    [
      [-114, DOBOT_FLANGE.y - 2.3, CABLE_Z],
      [-114, -73, CABLE_Z],
      [100, -73, CABLE_Z],
      [100, LAPTOP.y - 2.5, CABLE_Z],
    ],
    { clamps: [-12, 62] },
  );

  // Cable 2 (Left C920 USB): rear Left C920 collar port -> middle lane y = -67 -> Jetson back port
  addCable(
    "cable.camLeft",
    [
      [CAM_L[0], CAM_L[1] - 6.6, CABLE_Z],
      [CAM_L[0], -67, CABLE_Z],
      [JETSON_PORTS.camL, -67, CABLE_Z],
      [JETSON_PORTS.camL, JETSON_PORT_END, CABLE_Z],
    ],
    { clamps: [-12] },
  );

  // Cable 3 (Right C920 USB): right side of Right C920 collar -> turns forward into the Jetson back port
  addCable("cable.camRight", [
    [CAM_R[0] + 6.6, CAM_R[1], CABLE_Z],
    [JETSON_PORTS.camR, CAM_R[1], CABLE_Z],
    [JETSON_PORTS.camR, JETSON_PORT_END, CABLE_Z],
  ]);

  // Cable 4 (Jetson <-> laptop USB network link, 169.254.x.x): Jetson back port -> laptop USB port x = 76
  addCable("cable.jetsonLink", [
    [JETSON_PORTS.link, JETSON_PORT_END, CABLE_Z],
    [JETSON_PORTS.link, LINK_LANE_Y, CABLE_Z],
    [76, LINK_LANE_Y, CABLE_Z],
    [76, LAPTOP.y - 2.5, CABLE_Z],
  ]);

  // Animated Wi-Fi telemetry pulse between iPad RF port & Laptop RF receiver puck (POST /api/tap -> /api/taps -> RLS)
  const wFrom = [IPAD.x + IPAD.w + 1.8, IPAD_C[1], IPAD_PAD_H + IPAD_H * 0.55];
  const wTo = [LAPTOP.x + 3.2, IPAD_C[1] + 6, LAPTOP_TOP + 1.8];
  const wVia = [
    [IPAD.x + IPAD.w + 10.5, IPAD_C[1] + 2, 16.5],
    [LAPTOP.x - 8.5, IPAD_C[1] + 4, 17.5],
  ];
  const wifiSvg = k.wireSvg(at(wFrom), at(wTo), {
    via: wVia.map(at),
    tone: "blue",
    dashed: true,
    flow: true,
    ends: "both",
    size: 1.5,
  });
  const wifiShape = A.tube([wFrom, ...wVia, wTo], 0.5);
  put("telemetry", [52, IPAD_C[1] + 6, 30], `<g data-part="wifi" class="tb-wifi">${wifiSvg}</g>`, {
    name: "telemetry.wifi",
    bias: 6,
    shapes: [wifiShape],
  });
}

// ---------------------------------------------------------------------------
// Assemble scene, settle depth keys, and audit!
// ---------------------------------------------------------------------------
buildBenchPlate();
buildCameraPost("L", CAM_L, [0, -1, 0]);
buildCameraPost("R", CAM_R, [1, 0, 0]);
buildDobotStatic();
buildIpadStation();
buildDobotArmRest();
buildLaptopStation();
buildJetsonStation();
buildCablesAndTelemetry();

A.settle(R, P);
R.items.sort((a, b) => a.key - b.key);

// Audit when --audit flag is passed
A.auditOrExit(R, P);

const svgBody = R.items.map((item) => item.svg);

const svg = k.figureSvg({
  width: WIDTH,
  height: HEIGHT,
  label:
    "Isometric architectural figure of the Benelux Robotics Hackathon self-testing tap-bench on one machined bench plate: a clamped Dobot Magician arm with a lit capacitive stylus on the left, a flat 11-inch iPad kiosk touchscreen with alignment bumpers in the centre, twin Logitech C920 cameras on back posts cabled into a Jetson Orin Nano running WendyOS, and a host laptop on the right, linked to the Jetson over USB, running the online adaptive corrector and plotting the offline live error-vs-tap chart from a simulated run.",
  body: svgBody,
});

// ---------------------------------------------------------------------------
// Live simulation & animation (exact AffineCorrector + SimTablet math from bench.py & bench_sim.py)
// ---------------------------------------------------------------------------
const DATA = {
  P,
  SHOULDER,
  ARM_L1,
  ARM_L2,
  WRIST_BACK,
  HOVER_Z,
  TAP_Z,
  REST_TIP,
  IPAD,
  IPAD_C,
  IPAD_TOP,
  GLASS,
  LAPTOP,
  LAPTOP_TOP,
  IPAD_PAD_H,
  IPAD_H,
  LID_H,
  LID_W,
  PLOT: { x: 4.2 + 5.5, y: 3.8 + 11.5, w: LID_W - 8.4 - 9.0, h: LID_H - 8.6 - 17.5 },
};

const live = `
const DATA = ${JSON.stringify(DATA)};
const P = DATA.P;
const stage = document.querySelector(".iso-stage");
const svg = stage.querySelector("svg");
const readout = document.querySelector("[data-readout]");
const statusEl = document.querySelector("[data-status]");
const scrVal = svg.querySelector('[data-part="scr-val"]');
const scrMode = svg.querySelector('[data-part="scr-mode"]');
const errCurve = svg.querySelector('[data-part="err-curve"]');
const meanCurve = svg.querySelector('[data-part="mean-curve"]');
const chartDots = svg.querySelector('[data-part="chart-dots"]');
const bumpLine = svg.querySelector('[data-part="bump-line"]');
const targetRing = svg.querySelector('[data-part="target-ring"]');
const targetDot = svg.querySelector('[data-part="target-dot"]');
const touchDot = svg.querySelector('[data-part="touch-dot"]');
const touchRipple = svg.querySelector('[data-part="touch-ripple"]');
const touchTrail = svg.querySelector('[data-part="touch-trail"]');
const stylusShadow = svg.querySelector('[data-part="stylus-shadow"]');
const wifiEl = svg.querySelector('[data-part="wifi"]');
const ipadNodes = [...svg.querySelectorAll('[data-group="ipad"]')];
const headNodes = [...svg.querySelectorAll('[data-group="head"]')];
const armUpperEl = svg.querySelector('[data-arm="upper"]');
const armTieEl = svg.querySelector('[data-arm="tie"]');
const armElbowEl = svg.querySelector('[data-arm="elbow"]');
const armForeEl = svg.querySelector('[data-arm="forearm"]');
const btnTap = document.querySelector('[data-act="tap"]');
const btnBump = document.querySelector('[data-act="bump"]');
const btnPause = document.querySelector('[data-act="pause"]');
const btnReset = document.querySelector('[data-act="reset"]');
const still = matchMedia("(prefers-reduced-motion: reduce)");

// --- True math from src/benelux_hack/bench.py & bench_sim.py ---
const CENTRE_MM = [220.0, 0.0];
const SCREEN_W_MM = 217.92; // 1920 * 0.1135 (along arm y)
const SCREEN_H_MM = 136.2;  // 1200 * 0.1135 (along arm x)

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function makeGauss(rng) {
  return (sigma) => {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * sigma;
  };
}

const BASE_OFFSET = [3.0, -2.0]; // hypot = 3.61 mm nominal mounting offset
const BASE_ROT = (1.5 * Math.PI) / 180;
const BUMP_DIR = 0.72;
const BUMP_VIS_SCALE = 0.65; // world-units/mm so 4 mm jolt stays crisp inside the 4.2u bumper gap

function createSim(seed = 7) {
  const rng = mulberry32(seed);
  const gauss = makeGauss(rng);
  const state = {
    offset: [...BASE_OFFSET],
    rotation: BASE_ROT,
    scale: 1.01,
    nonlinearity: 0.4,
    noise: 0.3,
    bumped: false,
    physShift: [0, 0], // visual iPad shift in world units
  };
  return {
    state,
    landing(cmd) {
      const dx = cmd[0] - CENTRE_MM[0];
      const dy = cmd[1] - CENTRE_MM[1];
      const c = Math.cos(state.rotation), s = Math.sin(state.rotation);
      const x = CENTRE_MM[0] + state.scale * (c * dx - s * dy) + state.offset[0];
      const y = CENTRE_MM[1] + state.scale * (s * dx + c * dy) + state.offset[1];
      const u = dx / (SCREEN_H_MM / 2);
      const v = dy / (SCREEN_W_MM / 2);
      return [x + state.nonlinearity * v * v, y + state.nonlinearity * u * v];
    },
    tap(cmd) {
      const [lx, ly] = this.landing(cmd);
      return [lx + gauss(state.noise), ly + gauss(state.noise)];
    },
    bump(shiftMm = 4.0, rotDeg = 1.0) {
      state.bumped = !state.bumped;
      if (!state.bumped) {
        state.offset = [...BASE_OFFSET];
        state.rotation = BASE_ROT;
        state.physShift = [0, 0];
        return;
      }
      const dxMm = shiftMm * Math.cos(BUMP_DIR);
      const dyMm = shiftMm * Math.sin(BUMP_DIR);
      state.offset = [BASE_OFFSET[0] + dxMm, BASE_OFFSET[1] + dyMm];
      state.rotation = BASE_ROT + (rotDeg * Math.PI) / 180;
      state.physShift = [dxMm * BUMP_VIS_SCALE, -dyMm * BUMP_VIS_SCALE];
    },
  };
}

function createCorrector() {
  const scale = 100.0, forgetting = 0.95, jumpMm = 2.0, prior = 100.0;
  const diag = () => [[prior, 0, 0], [0, prior, 0], [0, 0, prior]];
  let tx = [0, 0, 0], ty = [0, 0, 0], cov = diag();
  let residuals = []; // lightweight spatial ResidualMap entries { p, e }
  let lastReset = false;

  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const feat = (p) => [(p[0] - CENTRE_MM[0]) / scale, (p[1] - CENTRE_MM[1]) / scale, 1.0];
  const resAt = (p) => {
    let rx = 0, ry = 0, wSum = 1e-6;
    for (const r of residuals) {
      const d2 = (p[0] - r.p[0]) ** 2 + (p[1] - r.p[1]) ** 2;
      const w = Math.exp(-d2 / (2 * 48 * 48));
      rx += w * r.e[0]; ry += w * r.e[1]; wSum += w;
    }
    return residuals.length >= 6 ? [0.18 * (rx / wSum), 0.18 * (ry / wSum)] : [0, 0];
  };
  const predict = (cmd) => {
    const phi = feat(cmd);
    const [rx, ry] = resAt(cmd);
    return [cmd[0] + dot(tx, phi) + rx, cmd[1] + dot(ty, phi) + ry];
  };
  return {
    didReset: () => lastReset,
    command(target) {
      const m11 = 1 + tx[0] / scale, m12 = tx[1] / scale;
      const m21 = ty[0] / scale, m22 = 1 + ty[1] / scale;
      const [erx, ery] = resAt(target);
      const rx = target[0] - CENTRE_MM[0] - tx[2] - erx;
      const ry = target[1] - CENTRE_MM[1] - ty[2] - ery;
      const det = m11 * m22 - m12 * m21;
      return [CENTRE_MM[0] + (m22 * rx - m12 * ry) / det, CENTRE_MM[1] + (m11 * ry - m21 * rx) / det];
    },
    update(cmd, touch) {
      const pred = predict(cmd);
      const miss = Math.hypot(pred[0] - touch[0], pred[1] - touch[1]);
      lastReset = miss > jumpMm;
      if (lastReset) { cov = diag(); residuals = []; }
      const phi = feat(cmd);
      const pPhi = cov.map((row) => dot(row, phi));
      const den = forgetting + dot(phi, pPhi);
      const gain = pPhi.map((v) => v / den);
      const mx = touch[0] - cmd[0], my = touch[1] - cmd[1];
      const resX = mx - dot(tx, phi), resY = my - dot(ty, phi);
      for (let i = 0; i < 3; i++) { tx[i] += gain[i] * resX; ty[i] += gain[i] * resY; }
      cov = cov.map((row, i) => row.map((v, j) => (v - gain[i] * pPhi[j]) / forgetting));
      residuals.push({ p: cmd, e: [mx - dot(tx, phi), my - dot(ty, phi)] });
      if (residuals.length > 24) residuals.shift();
    },
  };
}

// Spread targets across the iPad screen (arm mm relative to CENTRE_MM)
const TARGETS_MM = [
  [238, -56], [192, 48], [254, 42], [186, -52],
  [222, 6],   [248, -18], [196, -12], [234, 62],
  [208, -64], [252, 18], [188, 22], [226, -38],
];

// Map arm mm (around CENTRE_MM) <-> world coordinates on the iPad glass
const mmToWorld = ([mx, my]) => [
  DATA.IPAD_C[0] + ((mx - CENTRE_MM[0]) / SCREEN_H_MM) * (DATA.GLASS.w - 10),
  DATA.IPAD_C[1] - ((my - CENTRE_MM[1]) / SCREEN_W_MM) * (DATA.GLASS.d - 12),
];

// --- Lightweight inline 3D prism / cylinder builder for live 2-link Dobot arm articulation ---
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

function prismLivePaths(a, b, hw, hh, inset0 = 5.0, inset1 = 5.0) {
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
  // End caps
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
  let top = "";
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
  top = pathOf(capRing, true);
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
  const wrist = [tx - DATA.WRIST_BACK, ty, tz + 21];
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

// --- Simulation & animation state ---
const MAX_HIST = 24;
let sim, corr, history, bumpAtIdx, lastBumpTrial, trialIdx, trail;
let tipNow = [...DATA.REST_TIP];
let tipGoal = [...DATA.REST_TIP];
let ipadPos = [0, 0], ipadVel = [0, 0], ipadGoal = [0, 0];
let activeTargetMm = TARGETS_MM[0];
let activeCmdMm = TARGETS_MM[0];
let activeTapUser = false;
let activeTapPrefix = "";
let pendingBump = null;
let lastTouchWorld = mmToWorld(TARGETS_MM[0]);
let phase = "idle"; // idle | move | press | lift
let phaseClock = 0;
let pulseGlow = 0;
let rippleAge = 1.5;
let paused = still.matches;
let touring = !still.matches;
let tourWait = 0.6;
let frame = 0, lastTs = 0, visible = false, idleTimer = 0;

function resetSim(seed = 7, instant = false) {
  sim = createSim(seed);
  corr = createCorrector();
  history = [];
  trail = [];
  bumpAtIdx = -1;
  lastBumpTrial = -1;
  trialIdx = 0;
  activeTapUser = false;
  activeTapPrefix = "";
  pendingBump = null;
  ipadGoal = [0, 0];
  phase = "idle";
  phaseClock = 0;
  pulseGlow = 0;
  rippleAge = 1.5;
  tourWait = 0.5;
  activeTargetMm = TARGETS_MM[0];
  activeCmdMm = corr.command(activeTargetMm);
  const w = mmToWorld(activeTargetMm);
  tipGoal = [w[0], w[1], DATA.HOVER_Z];
  if (instant) {
    ipadPos = [0, 0];
    ipadVel = [0, 0];
    tipNow = [...tipGoal];
  }
  touchTrail.innerHTML = "";
  touchDot.style.opacity = "0";
  touchRipple.style.opacity = "0";
  updateTargetVisual();
  updateChart();
  setReadout("sim · ready · tap 0 · RLS 0.95");
  if (instant) drawGeometry();
}

function setReadout(text) {
  if (readout && readout.textContent !== text) readout.textContent = text;
}

function updateTargetVisual() {
  const w = mmToWorld(activeTargetMm);
  const sc = iso([w[0], w[1], DATA.IPAD_TOP], P);
  targetRing.setAttribute("d", ring(w[0], w[1], 4.2, DATA.IPAD_TOP, P, 24));
  targetDot.setAttribute("cx", sc[0].toFixed(1));
  targetDot.setAttribute("cy", sc[1].toFixed(1));
}

function updateTouchVisual(touchWorld) {
  const sc = iso([touchWorld[0], touchWorld[1], DATA.IPAD_TOP], P);
  touchDot.setAttribute("cx", sc[0].toFixed(1));
  touchDot.setAttribute("cy", sc[1].toFixed(1));
  touchDot.style.opacity = "1";
  touchRipple.setAttribute("d", ring(touchWorld[0], touchWorld[1], 2.2 + 2.8 * Math.min(1, rippleAge), DATA.IPAD_TOP, P, 18));
  touchRipple.style.opacity = String(Math.max(0, 1 - rippleAge * 1.1).toFixed(2));
  touchTrail.innerHTML = trail
    .slice(0, -1)
    .map((pt, i) => {
      const p = iso([pt[0], pt[1], DATA.IPAD_TOP], P);
      const op = (0.15 + 0.35 * ((i + 1) / Math.max(1, trail.length))).toFixed(2);
      return '<circle class="tb-trail-dot" cx="' + p[0].toFixed(1) + '" cy="' + p[1].toFixed(1) + '" r="1.05" opacity="' + op + '"/>';
    })
    .join("");
}

function updateChart() {
  const { x, y, w, h } = DATA.PLOT;
  const maxErr = 6.0;
  const n = Math.max(12, history.length);
  const px = (i) => x + (i / Math.max(1, n - 1)) * w;
  const py = (e) => y + h * (1 - Math.min(maxErr, Math.max(0, e)) / maxErr);

  if (!history.length) {
    errCurve.setAttribute("d", "");
    meanCurve.setAttribute("d", "");
    chartDots.innerHTML = "";
    bumpLine.style.opacity = "0";
    if (scrVal) scrVal.textContent = "— mm";
    if (scrMode) scrMode.textContent = "RLS 0.95";
    return;
  }

  const pts = history.map((d, i) => [px(i), py(d.err)]);
  errCurve.setAttribute("d", pathOf(pts));

  const mPts = history.map((_, i) => {
    const slice = history.slice(Math.max(0, i - 4), i + 1);
    const avg = slice.reduce((a, b) => a + b.err, 0) / slice.length;
    return [px(i), py(avg)];
  });
  meanCurve.setAttribute("d", pathOf(mPts));

  if (bumpAtIdx >= 0 && bumpAtIdx < history.length) {
    const bx = px(bumpAtIdx).toFixed(2);
    bumpLine.setAttribute("x1", bx);
    bumpLine.setAttribute("x2", bx);
    bumpLine.style.opacity = "0.85";
  } else {
    bumpLine.style.opacity = "0";
  }

  chartDots.innerHTML = pts
    .map(([cx, cy], i) => {
      const last = i === pts.length - 1;
      const cls = history[i].reset ? "tb-dot-red" : last ? "tb-dot-lit" : "tb-dot-dim";
      return '<circle class="' + cls + '" cx="' + cx.toFixed(1) + '" cy="' + cy.toFixed(1) + '" r="' + (last ? 1.55 : 0.85) + '"/>';
    })
    .join("");

  const latest = history[history.length - 1];
  if (scrVal) scrVal.textContent = latest.err.toFixed(2) + " mm";
  if (scrMode) scrMode.textContent = latest.reset ? "COV RESET" : "RLS 0.95";
}

function commitTap() {
  const isUserTap = activeTapUser;
  const prefix = activeTapPrefix;
  activeTapUser = false;
  activeTapPrefix = "";
  const touchMm = sim.tap(activeCmdMm);
  const err = Math.hypot(touchMm[0] - activeTargetMm[0], touchMm[1] - activeTargetMm[1]);
  corr.update(activeCmdMm, touchMm);
  const wasReset = corr.didReset();
  trialIdx++;
  history.push({ id: trialIdx, err, reset: wasReset });
  if (history.length > MAX_HIST) {
    history.shift();
    if (bumpAtIdx >= 0) bumpAtIdx--;
  }
  lastTouchWorld = mmToWorld(touchMm);
  trail.push(lastTouchWorld);
  if (trail.length > 7) trail.shift();
  rippleAge = 0;
  pulseGlow = 1;
  updateTouchVisual(lastTouchWorld);
  updateChart();
  const tag = wasReset ? "RLS reset" : err < 1.0 ? "affine RLS" : "learning";
  setReadout("sim · tap " + trialIdx + " · err " + err.toFixed(2) + " mm · " + tag);
  if (isUserTap && statusEl) {
    statusEl.textContent = (prefix ? prefix + " " : "") + "Tap " + trialIdx + ", error " + err.toFixed(2) + " mm, " + tag + ".";
  }
}

function startNextTap(instant = false, isUser = false, statusPrefix = "") {
  activeTargetMm = TARGETS_MM[trialIdx % TARGETS_MM.length];
  activeCmdMm = corr.command(activeTargetMm);
  activeTapUser = isUser;
  activeTapPrefix = statusPrefix;
  const wCmd = mmToWorld(activeCmdMm);
  const worldTap = [wCmd[0] + ipadGoal[0], wCmd[1] + ipadGoal[1]];
  updateTargetVisual();
  if (instant) {
    tipNow = [worldTap[0], worldTap[1], DATA.HOVER_Z];
    tipGoal = [...tipNow];
    commitTap();
    phase = "idle";
    drawGeometry();
    return;
  }
  tipGoal = [worldTap[0], worldTap[1], DATA.HOVER_Z];
  phase = "move";
  phaseClock = 0;
  run();
}

function applyBump(instant = false, isUser = false) {
  sim.bump(4.0, 1.0);
  bumpAtIdx = history.length;
  lastBumpTrial = trialIdx;
  ipadGoal = [...sim.state.physShift];
  const bumpMsg = "Tablet bumped 4 mm and rotated 1 degree.";
  if (instant) {
    ipadPos = [...ipadGoal];
    ipadVel = [0, 0];
    startNextTap(true, isUser, isUser ? bumpMsg : "");
    return;
  }
  if (isUser && statusEl) statusEl.textContent = bumpMsg;
  setReadout("sim · tap " + trialIdx + " · bumped 4 mm · re-aiming");
  startNextTap(false, isUser);
  run();
}

function triggerBump(instant = false, isUser = false) {
  if (instant) {
    pendingBump = null;
    applyBump(true, isUser);
    return;
  }
  if (phase !== "idle") {
    pendingBump = { isUser: Boolean(isUser || (pendingBump && pendingBump.isUser)) };
    run();
    return;
  }
  applyBump(false, isUser);
}

function drawGeometry() {
  // 1. iPad physical shift (bump)
  const ipTr = Math.hypot(ipadPos[0], ipadPos[1]) > 0.01 ? translateAlong(P, [ipadPos[0], ipadPos[1], 0]) : "";
  for (const el of ipadNodes) {
    if (ipTr) el.setAttribute("transform", ipTr);
    else el.removeAttribute("transform");
  }

  // 2. End-effector rigid translation (wrist + pen clamp + thumb screw + lit stylus)
  const dx = tipNow[0] - DATA.REST_TIP[0];
  const dy = tipNow[1] - DATA.REST_TIP[1];
  const dz = tipNow[2] - DATA.REST_TIP[2];
  const hTr = translateAlong(P, [dx, dy, dz]);
  for (const el of headNodes) el.setAttribute("transform", hTr);

  // 3. Rebuilt 2-link Dobot Magician arm linkage
  const ik = solveArm(tipNow);
  updateSolidDom(armUpperEl, prismLivePaths(ik.shoulder, ik.elbow, 2.8, 3.2, 5.0, 5.0));
  const upAx = unit3(sub3(ik.elbow, ik.shoulder));
  const upSide = unit3(cross3([0, 0, 1], upAx));
  const upDir = unit3(cross3(upAx, upSide));
  const parOff = mul3(upDir, 6.12);
  const pA = add3(ik.shoulder, parOff), pB = add3(ik.elbow, parOff);
  const pMid = mul3(add3(pA, pB), 0.5);
  const pLen = Math.hypot(pB[0] - pA[0], pB[1] - pA[1], pB[2] - pA[2]) / 2;
  updateSolidDom(armTieEl, cylLivePaths(pMid, sub3(pB, pA), pLen, 1.15, 10));
  const elCyl = cylLivePaths(ik.elbow, [-ik.uy, ik.ux, 0], 6.2, 5.0, 16);
  updateSolidDom(armElbowEl, elCyl, elCyl.dots);
  updateSolidDom(armForeEl, prismLivePaths(ik.elbow, ik.wrist, 2.4, 2.5, 5.0, 3.5));

  // 4. Stylus shadow projected onto iPad glass (in iPad local coordinates)
  const hAbove = Math.max(0, tipNow[2] - DATA.IPAD_TOP);
  const sx = tipNow[0] - ipadPos[0];
  const sy = tipNow[1] - ipadPos[1];
  const shadowR = 1.4 + Math.min(2.0, hAbove * 0.11);
  stylusShadow.setAttribute("d", ring(sx, sy, shadowR, DATA.IPAD_TOP, P, 16));
  stylusShadow.style.opacity = (0.55 - Math.min(0.35, hAbove * 0.02)).toFixed(2);

  // 5. Touch ripple & dynamic Wi-Fi telemetry arc anchored to bumped iPad port + laptop receiver puck
  if (rippleAge < 1.2) {
    touchRipple.setAttribute("d", ring(lastTouchWorld[0], lastTouchWorld[1], 1.8 + 3.4 * Math.min(1, rippleAge), DATA.IPAD_TOP, P, 18));
    touchRipple.style.opacity = String(Math.max(0, 1 - rippleAge * 1.1).toFixed(2));
  }
  if (wifiEl) {
    wifiEl.style.opacity = (0.72 + 0.28 * pulseGlow).toFixed(2);
    const wFrom = iso([DATA.IPAD.x + DATA.IPAD.w + 1.8 + ipadPos[0], DATA.IPAD_C[1] + ipadPos[1], DATA.IPAD_PAD_H + DATA.IPAD_H * 0.55], P);
    const wV1 = iso([DATA.IPAD.x + DATA.IPAD.w + 10.5 + ipadPos[0] * 0.5, DATA.IPAD_C[1] + 2 + ipadPos[1] * 0.5, 16.5], P);
    const wV2 = iso([DATA.LAPTOP.x - 8.5, DATA.IPAD_C[1] + 4, 17.5], P);
    const wTo = iso([DATA.LAPTOP.x + 3.2, DATA.IPAD_C[1] + 6, DATA.LAPTOP_TOP + 1.8], P);
    const wLine = wifiEl.querySelector(".iso-line");
    const wEnds = wifiEl.querySelectorAll(".iso-wire-end");
    if (wLine) wLine.setAttribute("d", pathOf([wFrom, wV1, wV2, wTo]));
    if (wEnds[0]) { wEnds[0].setAttribute("cx", wFrom[0].toFixed(1)); wEnds[0].setAttribute("cy", wFrom[1].toFixed(1)); }
  }
}

function tick(now) {
  const dt = lastTs ? Math.min((now - lastTs) / 1000, 1 / 30) : 1 / 60;
  lastTs = now;
  const calm = still.matches;

  // Spring physics for iPad bump jolt (sub-stepped 4x)
  for (let s = 0; s < 4; s++) {
    for (let k = 0; k < 2; k++) {
      const f = (ipadGoal[k] - ipadPos[k]) * 360 - ipadVel[k] * 24;
      ipadVel[k] += (f * dt) / 4;
      ipadPos[k] += (ipadVel[k] * dt) / 4;
    }
  }
  if (Math.hypot(ipadGoal[0] - ipadPos[0], ipadGoal[1] - ipadPos[1]) < 0.005 && Math.hypot(ipadVel[0], ipadVel[1]) < 0.005) {
    ipadPos = [...ipadGoal]; ipadVel = [0, 0];
  }

  // Tap phase state machine
  if (phase === "move") {
    const rate = 1 - Math.exp(-dt / 0.14);
    tipNow[0] += (tipGoal[0] - tipNow[0]) * rate;
    tipNow[1] += (tipGoal[1] - tipNow[1]) * rate;
    tipNow[2] += (DATA.HOVER_Z - tipNow[2]) * rate;
    phaseClock += dt;
    if (Math.hypot(tipGoal[0] - tipNow[0], tipGoal[1] - tipNow[1]) < 0.25 || phaseClock > 0.55) {
      tipNow[0] = tipGoal[0]; tipNow[1] = tipGoal[1];
      phase = "press"; phaseClock = 0;
    }
  } else if (phase === "press") {
    phaseClock += dt;
    const t = Math.min(1, phaseClock / 0.22);
    const e = t * t * (3 - 2 * t);
    tipNow[2] = DATA.HOVER_Z + (DATA.TAP_Z - DATA.HOVER_Z) * e;
    if (t >= 1) {
      commitTap();
      phase = "lift"; phaseClock = 0;
    }
  } else if (phase === "lift") {
    phaseClock += dt;
    const t = Math.min(1, phaseClock / 0.22);
    const e = 1 - Math.pow(1 - t, 3);
    tipNow[2] = DATA.TAP_Z + (DATA.HOVER_Z - DATA.TAP_Z) * e;
    if (t >= 1) {
      tipNow[2] = DATA.HOVER_Z;
      phase = "idle"; phaseClock = 0;
      if (pendingBump) {
        const queued = pendingBump;
        pendingBump = null;
        applyBump(false, queued.isUser);
      } else {
        tourWait = 0.55;
      }
    }
  } else if (touring && !calm) {
    tourWait -= dt;
    if (tourWait <= 0) {
      const minResetTrial = lastBumpTrial >= 0 ? Math.max(19, lastBumpTrial + 4) : 19;
      if (trialIdx === 9 && bumpAtIdx < 0) {
        triggerBump(false, false);
      } else if (trialIdx >= minResetTrial) {
        resetSim(7 + ((Math.floor(now / 1000) % 5) + 1));
        startNextTap(false, false);
      } else {
        startNextTap(false, false);
      }
    }
  }

  rippleAge = Math.min(1.5, rippleAge + dt * 1.4);
  pulseGlow = Math.max(0, pulseGlow - dt * 1.8);
  drawGeometry();

  const moving = !isSettled() || touring;
  frame = visible && moving && !calm ? requestAnimationFrame(tick) : 0;
}

function isSettled() {
  return (
    phase === "idle" &&
    !pendingBump &&
    pulseGlow <= 0 &&
    rippleAge >= 1.2 &&
    Math.hypot(ipadGoal[0] - ipadPos[0], ipadGoal[1] - ipadPos[1]) <= 0.005 &&
    Math.hypot(ipadVel[0], ipadVel[1]) <= 0.005
  );
}

function run() {
  if (!frame && visible && !still.matches) { lastTs = 0; frame = requestAnimationFrame(tick); }
}

function takeOver() {
  touring = false;
  clearTimeout(idleTimer);
  idleTimer = 0;
  if (paused || still.matches) return;
  idleTimer = setTimeout(() => {
    if (paused || still.matches) return;
    touring = true;
    tourWait = 0.4;
    run();
  }, 9500);
}

function updatePauseUi() {
  if (!btnPause) return;
  const isPaused = paused || still.matches;
  btnPause.setAttribute("aria-pressed", String(isPaused));
  btnPause.textContent = still.matches ? "Tour off" : isPaused ? "Resume · P" : "Pause · P";
  btnPause.disabled = still.matches;
}

function togglePause() {
  if (still.matches) return;
  paused = !paused;
  clearTimeout(idleTimer);
  idleTimer = 0;
  if (paused) {
    touring = false;
    if (frame && isSettled()) {
      cancelAnimationFrame(frame);
      frame = 0;
    }
    if (statusEl) statusEl.textContent = "Automatic tour paused.";
  } else {
    touring = true;
    tourWait = 0.25;
    if (statusEl) statusEl.textContent = "Automatic tour resumed.";
    run();
  }
  updatePauseUi();
}

function handleReset() {
  takeOver();
  resetSim(7, still.matches);
  if (statusEl) statusEl.textContent = "Simulation reset to baseline.";
  if (still.matches) return;
  if (paused) {
    tipNow = [...tipGoal];
    drawGeometry();
    if (!isSettled()) run();
  } else {
    startNextTap(false, false);
  }
}

new IntersectionObserver((entries) => {
  visible = entries[entries.length - 1].isIntersecting;
  if (!visible && frame) {
    cancelAnimationFrame(frame);
    frame = 0;
  } else if (visible && (touring || !isSettled())) {
    run();
  }
}, { rootMargin: "120px 0px" }).observe(stage);

if (still.addEventListener) {
  still.addEventListener("change", () => {
    if (still.matches) {
      touring = false;
      clearTimeout(idleTimer);
      idleTimer = 0;
      if (frame) { cancelAnimationFrame(frame); frame = 0; }
    } else if (!paused) {
      touring = true;
      tourWait = 0.4;
      run();
    }
    updatePauseUi();
  });
}

// User interaction: click / Space taps, B bumps, P pauses/resumes tour, R resets
stage.addEventListener("click", () => {
  takeOver();
  if (still.matches) startNextTap(true, true);
  else if (phase === "idle") startNextTap(false, true);
  stage.focus({ preventScroll: true });
});

window.addEventListener("keydown", (ev) => {
  if (ev.metaKey || ev.ctrlKey || ev.altKey || ev.repeat) return;
  const target = ev.target instanceof Element ? ev.target : null;
  if (target && (target.isContentEditable || target.closest("input, textarea, select, [contenteditable]"))) return;
  if (ev.key === " " || ev.key === "Enter") {
    if (target && target.closest("button, a")) return;
    ev.preventDefault();
    takeOver();
    if (still.matches) startNextTap(true, true);
    else if (phase === "idle") startNextTap(false, true);
  } else if (ev.key === "b" || ev.key === "B") {
    ev.preventDefault();
    takeOver();
    triggerBump(still.matches, true);
  } else if (ev.key === "p" || ev.key === "P") {
    ev.preventDefault();
    togglePause();
  } else if (ev.key === "r" || ev.key === "R") {
    ev.preventDefault();
    handleReset();
  }
});

if (btnTap) btnTap.addEventListener("click", (e) => { e.stopPropagation(); takeOver(); if (still.matches) startNextTap(true, true); else if (phase === "idle") startNextTap(false, true); });
if (btnBump) btnBump.addEventListener("click", (e) => { e.stopPropagation(); takeOver(); triggerBump(still.matches, true); });
if (btnPause) btnPause.addEventListener("click", (e) => { e.stopPropagation(); togglePause(); });
if (btnReset) btnReset.addEventListener("click", (e) => { e.stopPropagation(); handleReset(); });

// Seed a representative initial curve so the laptop screen is immediately informative at load!
function seedStillCurve() {
  resetSim(7, true);
  for (let i = 0; i < 9; i++) startNextTap(true, false);
  triggerBump(true, false);
  for (let i = 0; i < 6; i++) startNextTap(true, false);
}

updatePauseUi();
if (still.matches) {
  seedStillCurve();
} else {
  // Start with 5 initial converging taps already visible, then continue smoothly in tour!
  resetSim(7, true);
  for (let i = 0; i < 5; i++) startNextTap(true, false);
  tourWait = 0.7;
  drawGeometry();
}
`;

// ---------------------------------------------------------------------------
// Scoped CSS (uses Anatomy tokens; dark + light themes; no 100vh for Orca iframe)
// ---------------------------------------------------------------------------
const css = `<style>
.iso-page{margin:18px auto 24px}
.iso-figure{margin:0}
.iso-stage{cursor:pointer;touch-action:pan-y}
.iso-stage:focus{outline:none}
.iso-stage:focus-visible{outline:1px solid var(--anatomy-muted);outline-offset:6px}
.tb-glass{fill:var(--anatomy-shade-0);stroke:none}
.tb-scr-bg{fill:var(--anatomy-shade-0);stroke:none}
.tb-plot-frame{fill:none;stroke:var(--anatomy-faint);stroke-width:.55px;vector-effect:non-scaling-stroke}
.tb-grid{stroke:var(--anatomy-faint);stroke-width:.45px;vector-effect:non-scaling-stroke}
.tb-goal-line{stroke:var(--anatomy-green);stroke-width:.65px;stroke-dasharray:2.4 2.2;vector-effect:non-scaling-stroke;opacity:.85}
.tb-bump-line{stroke:var(--anatomy-red);stroke-width:.7px;stroke-dasharray:2 2;vector-effect:non-scaling-stroke}
.tb-err-curve{fill:none;stroke:var(--anatomy-hi);stroke-width:.95px;stroke-linecap:round;stroke-linejoin:round;vector-effect:non-scaling-stroke}
.tb-mean-curve{fill:none;stroke:var(--anatomy-blue);stroke-width:1.15px;stroke-linecap:round;stroke-linejoin:round;vector-effect:non-scaling-stroke;opacity:.9}
.tb-dot-lit{fill:var(--anatomy-lit)}
.tb-dot-red{fill:var(--anatomy-red)}
.tb-dot-dim{fill:var(--anatomy-mid);opacity:.75}
.tb-scr-title{fill:var(--anatomy-hi);font-family:var(--anatomy-mono);letter-spacing:.05em}
.tb-scr-val{fill:var(--anatomy-green);font-family:var(--anatomy-mono);font-weight:600;letter-spacing:.02em}
.tb-scr-sub{fill:var(--anatomy-muted);font-family:var(--anatomy-mono);letter-spacing:.04em}
.tb-target{stroke-width:1.15px}
.tb-target-dot{fill:var(--anatomy-green)}
.tb-touch-dot{fill:var(--anatomy-red)}
.tb-trail-dot{fill:var(--anatomy-red)}
.tb-ripple{stroke-width:.85px}
.tb-shadow-dot{fill:var(--anatomy-halo);stroke:none;opacity:.35}
.tb-led-green{fill:var(--anatomy-green)}
.tb-red-switch>.iso-top{fill:var(--anatomy-red);opacity:.72}
.tb-red-switch>.iso-edge{stroke:var(--anatomy-red)}
.tb-wifi .iso-line{stroke-width:1.05px}
.tb-wifi .iso-wire-end{stroke:var(--anatomy-blue);fill:var(--anatomy-blue)}
.tb-controls{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:10px}
.tb-btn{appearance:none;background:var(--anatomy-card);color:var(--anatomy-text);border:1px solid var(--anatomy-lo);padding:5px 10px;font-family:var(--anatomy-mono);font-size:10.5px;letter-spacing:.06em;text-transform:uppercase;cursor:pointer;transition:border-color 180ms var(--anatomy-ease),color 180ms var(--anatomy-ease)}
.tb-btn:hover,.tb-btn:focus-visible{border-color:var(--anatomy-hi);color:var(--anatomy-strong);outline:none}
.tb-btn[data-accent="red"]:hover,.tb-btn[data-accent="red"]:focus-visible{border-color:var(--anatomy-red);color:var(--anatomy-red)}
.tb-btn[aria-pressed="true"]{border-color:var(--anatomy-blue);color:var(--anatomy-blue)}
.tb-btn:disabled{opacity:.45;cursor:default}
.tb-sr{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap}
@media (max-width:560px){.iso-plate{padding:44px 10px 66px}}
</style>`;

const controlsHtml = `<div class="tb-controls" role="group" aria-label="Tap-bench simulation controls">
  <button type="button" class="tb-btn" data-act="tap">Tap · Space</button>
  <button type="button" class="tb-btn" data-act="bump" data-accent="red">Bump 4 mm · B</button>
  <button type="button" class="tb-btn" data-act="pause" aria-pressed="false">Pause · P</button>
  <button type="button" class="tb-btn" data-act="reset">Reset · R</button>
</div>`;

const plate = k.plateHtml({
  fig: "Fig 1",
  title: "Self-Testing Tap-Bench Architecture",
  hint: "Click to tap · B to bump · P to pause · R to reset",
  readout: "sim · tap 5 · err 0.48 mm · affine RLS",
  keys: [
    { mark: "lit", label: "Dobot Magician & stylus (dobot.py · USB to laptop, or the optional Jetson service)" },
    { mark: "green", label: "11-inch iPad kiosk: target grab point & 1 mm goal (app/server.py)" },
    { mark: "red", label: "Touch landing & 4 mm bump spike (covariance reset)" },
    { mark: "blue", label: "Wi-Fi /api/tap → online adaptive corrector → offline live chart (laptop)" },
    { mark: "raised", label: "Jetson Orin Nano · WendyOS: twin C920s (wendy:N), USB link to laptop" },
    { mark: "dim", label: "Optional, off-bench: L4 GPU VLM (Qwen2.5-VL-3B) predicts grab points over HTTP" },
  ],
  caption:
    "The Dobot Magician taps grab points shown on an 11-inch iPad kiosk; each touch returns over Wi-Fi to the laptop, where an online adaptive corrector (recursive least squares, forgetting 0.95, covariance reset above 2 mm) updates an affine and residual correction after every tap and the offline live chart plots the error. The twin C920s run on a Jetson Orin Nano (WendyOS), which can also host the Dobot service; an optional L4 GPU serves Qwen2.5-VL-3B grab-point predictions. The animation is our simulator: under 0.5 mm and 2–3 taps to recover a 4 mm bump are a simulation baseline on an error model we chose, to be replaced by the Friday hardware run.",
  body: `<div class="iso-stage" tabindex="0" role="group" aria-label="Self-testing tap bench: click or press Space to tap, B to bump the tablet 4 mm, P to pause or resume the tour, R to reset.">${svg}<span class="tb-sr" role="status" aria-live="polite" data-status></span></div>`,
});

// Insert subtle controls neatly between .iso-plate and .iso-legend inside the figure
const body = css + plate.replace("<figcaption", controlsHtml + "<figcaption");

// Runtime kit subset (omits duplicate ISO_CSS/HTML string builders from inline <script> to keep standalone HTML lean)
const runtimeKit = kitScript().split("function solidSvg(")[0];

const outName = THEME === "light" ? "tap-bench-architecture-light.html" : "tap-bench-architecture.html";
mkdirSync(HERE, { recursive: true });
const outPath = join(HERE, outName);
writeFileSync(outPath, k.pageHtml({ title: "Self-Testing Tap-Bench Architecture", theme: THEME, body, script: runtimeKit + live, width: 720 }));
console.log(`wrote ${outName} (${R.solids.length} solids, ${R.items.length} items)`);

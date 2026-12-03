"""Task B server: shows targets on the tablet and records where the tablet was touched.

Run it on the laptop (conda env "lerobot", after `pip install flask`):

    python app/server.py

Then open http://LAPTOP-IP:5000/ on the tablet (same Wi-Fi). The contract with the page is in
app/API.md: read it before changing anything here.
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
import threading
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
STATIC_DIR = APP_DIR / "static"
OBJECTS_FILE = APP_DIR / "objects.json"
TAPS_FILE = REPO_ROOT / "results" / "taps.csv"

# Column order of results/taps.csv. Keep in sync with app/API.md.
CSV_COLUMNS = [
    "trial_id",
    "object",
    "target_x",
    "target_y",
    "touch_x",
    "touch_y",
    "dx",
    "dy",
    "dist",
    "touch_px_x",
    "touch_px_y",
    "screen_w",
    "screen_h",
    "server_time",
    "angle_deg",
    "bg",
    "light_deg",
    "light",
]

# Backgrounds the page knows how to draw (CSS in index.html). Keep in sync with app/API.md.
BACKGROUNDS = ["plain", "white", "black", "green", "wood", "metal", "cloth", "concrete"]

# The scene when random scenes are off (APP_RANDOM_SCENE=0): plain table, light from the top-left.
DEFAULT_SCENE = {"bg": "plain", "light_deg": 315.0, "light": 0.6}

sys.path.insert(0, str(REPO_ROOT / "src"))
from benelux_hack import config  # noqa: E402  (needs the src/ path above)

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")

# The trial shown right now. trial_id 0 means "nothing shown yet".
# `aspect` is the screen width / height the target was turned for: the page draws the photo for
# that shape, so the grab point stays on the target even if the page is resized later.
current = {
    "trial_id": 0,
    "object": None,
    "image": None,
    "target": None,
    "angle": 0,
    "aspect": None,
    "scene": dict(DEFAULT_SCENE),
}

# Width / height of the tablet screen. The page tells us when it polls /api/current.
# We need it to rotate the grab point exactly like the page rotates the picture.
screen_aspect: float | None = None

# Trials that already got their tap. One tap per trial: a quick double tap is ignored.
tapped_trials: set[int] = set()

# The photo angle of every trial, so a late tap is saved with its own trial's angle.
trial_angles: dict[int, float] = {}

# Background and light of each trial, for the CSV (same idea as trial_angles).
trial_scenes: dict[int, dict] = {}

# Manual settings from the page's gear panel (or POST /api/settings). None = random.
# Every POST /api/next uses these, so the robot loop gets them too without changing its code.
SETTING_NAMES = ["object", "bg", "light_deg", "light", "angle"]
settings: dict = dict.fromkeys(SETTING_NAMES)

# Flask handles requests in parallel threads. This lock lets only one /api/next or /api/tap
# change the trial or the tap list at a time, so two fast requests can't mix each other up.
lock = threading.Lock()


def load_objects() -> list[dict]:
    """Read app/objects.json: the photos and their grab points."""
    return json.loads(OBJECTS_FILE.read_text(encoding="utf-8"))


def pick_scene(body: dict) -> dict:
    """Background and light for a new trial: random each time (unless APP_RANDOM_SCENE=0),
    and anything given in the POST /api/next body wins. Raises ValueError on a bad value."""
    if config.get("APP_RANDOM_SCENE") == "0":
        scene = dict(DEFAULT_SCENE)
    else:
        scene = {
            "bg": random.choice(BACKGROUNDS),
            "light_deg": round(random.uniform(0, 360), 1),  # where the light comes from
            "light": round(random.uniform(0.2, 1.0), 2),  # 0 = dim, 1 = bright sun
        }
    if "bg" in body:
        if body["bg"] not in BACKGROUNDS:
            raise ValueError(f"bg {body['bg']!r} is not one of {BACKGROUNDS}")
        scene["bg"] = body["bg"]
    for key, low, high in (("light_deg", 0, 360), ("light", 0, 1)):
        if key in body:
            try:
                value = float(body[key])
            except (TypeError, ValueError):
                value = math.nan
            if not low <= value <= high:
                raise ValueError(f"{key} {body[key]!r} must be a number from {low} to {high}")
            scene[key] = value
    return scene


def max_angle() -> float:
    """Largest random rotation in degrees (APP_MAX_ANGLE in .env, default 180; 0 turns it off)."""
    raw = config.get("APP_MAX_ANGLE") or "180"
    try:
        limit = float(raw)
    except ValueError:
        limit = math.nan
    if not math.isfinite(limit) or limit < 0:
        raise ValueError(f"APP_MAX_ANGLE={raw!r} in .env must be a number of degrees >= 0")
    return limit


def rotate_point(x: float, y: float, angle: float, aspect: float) -> dict:
    """Where the normalised point (x, y) ends up when the picture turns `angle` degrees clockwise
    around the screen centre. `aspect` = screen width / height (the screen is not square)."""
    a = math.radians(angle)
    # Distance from the centre, measured in screen heights so both axes use the same unit.
    px, py = (x - 0.5) * aspect, y - 0.5
    rx = px * math.cos(a) - py * math.sin(a)
    ry = px * math.sin(a) + py * math.cos(a)
    return {"x": round(0.5 + rx / aspect, 5), "y": round(0.5 + ry, 5)}


def save_tap(row: dict) -> None:
    """Append one tap to results/taps.csv, writing the header the first time."""
    TAPS_FILE.parent.mkdir(parents=True, exist_ok=True)
    if TAPS_FILE.exists():
        with TAPS_FILE.open(newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), None)
        if header != CSV_COLUMNS:
            # Written by an older server with other columns: appending would misalign every row.
            # Keep it under a new name and start a fresh file.
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            TAPS_FILE.rename(TAPS_FILE.with_name(f"taps-old-{stamp}.csv"))
    new_file = not TAPS_FILE.exists()
    with TAPS_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


@app.get("/")
def index():
    """The tablet page."""
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/api/current")
def get_current():
    """The trial being shown now (the page polls this, sending its screen size as ?w=..&h=..)."""
    global screen_aspect
    w, h = request.args.get("w", type=float), request.args.get("h", type=float)
    with lock:  # never half-way through /api/next: a new trial_id with the old target would stick
        if w and h and w > 0 and h > 0:
            screen_aspect = w / h
        return jsonify(current)


def check_settings(new: dict) -> dict:
    """Return the settings in `new` (None or "" = random), or raise ValueError on a bad value."""
    unknown = set(new) - set(SETTING_NAMES)
    if unknown:
        raise ValueError(f"unknown setting(s) {sorted(unknown)}; known: {SETTING_NAMES}")
    clean = {k: (None if v in (None, "") else v) for k, v in new.items()}
    names = [o["object"] for o in load_objects()]
    if clean.get("object") is not None and clean["object"] not in names:
        raise ValueError(f"object {clean['object']!r} is not one of {names}")
    # pick_scene checks bg, light_deg and light for us.
    scene_part = {k: v for k, v in clean.items() if k in ("bg", "light_deg", "light")}
    pick_scene({k: v for k, v in scene_part.items() if v is not None})
    for key in ("light_deg", "light", "angle"):
        if clean.get(key) is not None:
            try:
                clean[key] = float(clean[key])
            except (TypeError, ValueError):
                raise ValueError(f"{key} {clean[key]!r} is not a number") from None
    return clean


def settings_reply():
    """Settings plus the choices the page can offer in its dropdowns."""
    names = [o["object"] for o in load_objects()]
    with lock:
        return jsonify({"settings": settings, "objects": names, "backgrounds": BACKGROUNDS})


@app.get("/api/settings")
def get_settings():
    """The manual settings (None = random) and the possible choices."""
    return settings_reply()


@app.post("/api/settings")
def set_settings():
    """Change some settings, e.g. {"bg": "wood"}; {"bg": null} makes it random again."""
    try:
        clean = check_settings(request.get_json(silent=True) or {})
    except ValueError as error:
        return jsonify({"ok": False, "message": str(error)}), 400
    with lock:
        settings.update(clean)
    return settings_reply()


@app.post("/api/next")
def next_trial():
    """Start a new trial with a random (or chosen) object, turned by a random angle."""
    objects = load_objects()
    body = request.get_json(silent=True) or {}
    # Manual settings fill in what the body doesn't say. Whatever is still missing is random.
    with lock:
        chosen = {k: v for k, v in settings.items() if v is not None}
    body = {**chosen, **body}
    wanted = body.get("object")
    choices = [o for o in objects if o["object"] == wanted] if wanted else objects
    if not choices:
        return jsonify({"ok": False, "message": f"unknown object {wanted!r}"}), 400
    obj = random.choice(choices)
    # Turn the picture by a random angle so the grab point lands somewhere new each time.
    # Only when there is a picture and we know the screen shape (else the target would be wrong).
    with lock:
        aspect = screen_aspect
    angle = 0.0
    if obj.get("image") and aspect:
        try:
            limit = max_angle()
        except ValueError as error:
            return jsonify({"ok": False, "message": str(error)}), 500
        if "angle" in body:
            try:
                angle = float(body["angle"])
            except (TypeError, ValueError):
                angle = math.nan
            if not math.isfinite(angle):
                return jsonify(
                    {"ok": False, "message": f"angle {body['angle']!r} is not a number"}
                ), 400
        else:
            angle = round(random.uniform(-limit, limit), 1)
    target = rotate_point(obj["grab"]["x"], obj["grab"]["y"], angle, aspect or 1.0)
    # Background and light source, so we can test the arm under different looks and shadows.
    try:
        scene = pick_scene(body)
    except ValueError as error:
        return jsonify({"ok": False, "message": str(error)}), 400
    with lock:
        current.update(
            trial_id=current["trial_id"] + 1,
            object=obj["object"],
            image=f"/static/images/{obj['image']}" if obj.get("image") else None,
            target=target,
            angle=angle,
            aspect=aspect if angle else None,
            scene=scene,
        )
        trial_angles[current["trial_id"]] = angle
        trial_scenes[current["trial_id"]] = scene
        return jsonify(current)


@app.post("/api/tap")
def tap():
    """Record one touch and return how far it was from the target."""
    data = request.get_json(force=True)
    touch = data["touch"]
    trial_id = data.get("trial_id")
    # The whole check-save-mark sequence holds the lock, so two copies of one tap can't both save.
    with lock:
        if trial_id and trial_id in tapped_trials:
            # Second tap for the same trial (double tap or stylus bounce): don't save it.
            return jsonify({"ok": False, "message": f"trial {trial_id} already has a tap"}), 409
        # Read the shared trial once, so a /api/next in the middle can't change it under us.
        target = current["target"]
        object_name = current["object"]
        angle = trial_angles.get(trial_id, 0.0) if trial_id else 0.0  # trial 0: no photo shown
        scene = trial_scenes.get(trial_id, {}) if trial_id else {}
        if not trial_id or target is None:
            # trial_id 0 = the sender saw no target: save the touch, but there is no error.
            target, object_name = {"x": None, "y": None}, None
            dx = dy = dist = None
        else:
            # A tap might arrive for an old trial; it is still saved, against the current target.
            # TODO (server owner): keep a history of targets so old trial_ids use their own target.
            dx = touch["x"] - target["x"]
            dy = touch["y"] - target["y"]
            dist = math.hypot(dx, dy)
        touch_px = data.get("touch_px", {})
        screen_px = data.get("screen_px", {})
        save_tap(
            {
                "trial_id": trial_id,
                "object": object_name,
                "target_x": target["x"],
                "target_y": target["y"],
                "touch_x": touch["x"],
                "touch_y": touch["y"],
                "dx": None if dx is None else round(dx, 5),
                "dy": None if dy is None else round(dy, 5),
                "dist": None if dist is None else round(dist, 5),
                "touch_px_x": touch_px.get("x"),
                "touch_px_y": touch_px.get("y"),
                "screen_w": screen_px.get("w"),
                "screen_h": screen_px.get("h"),
                "server_time": datetime.now().astimezone().isoformat(),
                "angle_deg": angle,
                "bg": scene.get("bg"),
                "light_deg": scene.get("light_deg"),
                "light": scene.get("light"),
            }
        )
        # Only now, after the row is on disk: if saving failed, the same tap can be sent again.
        if trial_id:
            tapped_trials.add(trial_id)
    error = None if dist is None else {"dx": dx, "dy": dy, "dist": dist}
    return jsonify({"ok": True, "error": error})


@app.get("/api/taps")
def taps():
    """Saved taps of trials after ?since=TRIAL_ID (default 0, so trial-0 taps need ?since=-1)."""
    if not TAPS_FILE.exists():
        return jsonify([])
    since = request.args.get("since", type=int, default=0)
    with TAPS_FILE.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["trial_id"] or 0) > since]
    return jsonify(rows)


if __name__ == "__main__":
    port = int(config.get("APP_PORT") or 5000)
    # 0.0.0.0 lets the tablet on the same Wi-Fi reach the laptop.
    app.run(host="0.0.0.0", port=port, debug=False)

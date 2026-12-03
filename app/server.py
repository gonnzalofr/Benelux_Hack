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
]

sys.path.insert(0, str(REPO_ROOT / "src"))
from benelux_hack import config  # noqa: E402  (needs the src/ path above)

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")

# The trial shown right now. trial_id 0 means "nothing shown yet".
current = {"trial_id": 0, "object": None, "image": None, "target": None}


def load_objects() -> list[dict]:
    """Read app/objects.json: the photos and their grab points."""
    return json.loads(OBJECTS_FILE.read_text(encoding="utf-8"))


def save_tap(row: dict) -> None:
    """Append one tap to results/taps.csv, writing the header the first time."""
    TAPS_FILE.parent.mkdir(parents=True, exist_ok=True)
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
    """The trial being shown now (the page polls this)."""
    return jsonify(current)


@app.post("/api/next")
def next_trial():
    """Start a trial with a random (or chosen) object and optional normalized target."""
    objects = load_objects()
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"ok": False, "message": "request body must be an object"}), 400
    wanted = data.get("object")
    choices = [o for o in objects if o["object"] == wanted] if wanted else objects
    if not choices:
        return jsonify({"ok": False, "message": f"unknown object {wanted!r}"}), 400
    target = data.get("target")
    if target is not None:
        if not isinstance(target, dict) or "x" not in target or "y" not in target:
            return jsonify({"ok": False, "message": "target must contain x and y"}), 400
        try:
            target = {"x": float(target["x"]), "y": float(target["y"])}
        except (TypeError, ValueError):
            return jsonify({"ok": False, "message": "target x and y must be numbers"}), 400
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in target.values()):
            return jsonify(
                {"ok": False, "message": "target coordinates must be between 0 and 1"}
            ), 400
    obj = random.choice(choices)
    current.update(
        trial_id=current["trial_id"] + 1,
        object=obj["object"],
        image=f"/static/images/{obj['image']}" if obj.get("image") else None,
        target=target or {"x": obj["grab"]["x"], "y": obj["grab"]["y"]},
    )
    return jsonify(current)


@app.post("/api/tap")
def tap():
    """Record one touch and return how far it was from the target."""
    data = request.get_json(force=True)
    touch = data["touch"]
    # A tap might arrive for an old trial; it is still saved, against the current target.
    # TODO (server owner): keep a history of targets so old trial_ids use their own target.
    target = current["target"] or {"x": math.nan, "y": math.nan}
    dx = touch["x"] - target["x"]
    dy = touch["y"] - target["y"]
    dist = math.hypot(dx, dy)
    touch_px = data.get("touch_px", {})
    screen_px = data.get("screen_px", {})
    save_tap(
        {
            "trial_id": data.get("trial_id"),
            "object": current["object"],
            "target_x": target["x"],
            "target_y": target["y"],
            "touch_x": touch["x"],
            "touch_y": touch["y"],
            "dx": round(dx, 5),
            "dy": round(dy, 5),
            "dist": round(dist, 5),
            "touch_px_x": touch_px.get("x"),
            "touch_px_y": touch_px.get("y"),
            "screen_w": screen_px.get("w"),
            "screen_h": screen_px.get("h"),
            "server_time": datetime.now().astimezone().isoformat(),
        }
    )
    return jsonify({"ok": True, "error": {"dx": dx, "dy": dy, "dist": dist}})


@app.get("/api/taps")
def taps():
    """All saved taps (optionally only trials after ?since=TRIAL_ID)."""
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

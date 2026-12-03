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
]

sys.path.insert(0, str(REPO_ROOT / "src"))
from benelux_hack import config  # noqa: E402  (needs the src/ path above)

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")

# The trial shown right now. trial_id 0 means "nothing shown yet".
current = {"trial_id": 0, "object": None, "image": None, "target": None}

# Trials that already got their tap. One tap per trial: a quick double tap is ignored.
tapped_trials: set[int] = set()

# Flask handles requests in parallel threads. This lock lets only one /api/next or /api/tap
# change the trial or the tap list at a time, so two fast requests can't mix each other up.
lock = threading.Lock()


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
    with lock:  # never half-way through /api/next: a new trial_id with the old target would stick
        return jsonify(current)


@app.post("/api/next")
def next_trial():
    """Start a new trial with a random (or chosen) object."""
    objects = load_objects()
    wanted = (request.get_json(silent=True) or {}).get("object")
    choices = [o for o in objects if o["object"] == wanted] if wanted else objects
    if not choices:
        return jsonify({"ok": False, "message": f"unknown object {wanted!r}"}), 400
    obj = random.choice(choices)
    with lock:
        current.update(
            trial_id=current["trial_id"] + 1,
            object=obj["object"],
            image=f"/static/images/{obj['image']}" if obj.get("image") else None,
            target={"x": obj["grab"]["x"], "y": obj["grab"]["y"]},
        )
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

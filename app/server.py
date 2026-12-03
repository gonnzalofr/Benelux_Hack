"""Task B server: shows targets on the tablet and records where the tablet was touched.

Run it on the laptop (conda env "lerobot", after `pip install flask`):

    python app/server.py

Then open http://LAPTOP-IP:5000/ on the tablet (same Wi-Fi) and tap it once for full screen. That
one page also shows the calibration board, the latency clock or a blank screen when a script
switches the "screen mode" (`python scripts/ipad_screen.py board`, POST /api/screen), so the
tablet never needs another URL. The contract with the page is in app/API.md: read it before
changing anything here.
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
STATIC_DIR = APP_DIR / "static"
OBJECTS_FILE = APP_DIR / "objects.json"
TAPS_FILE = REPO_ROOT / "results" / "taps.csv"
BOARD_FILE = REPO_ROOT / "results" / "board.json"  # written by /board.png?save=1

# What the tablet page shows (app/API.md "Screen mode"): the tap app, the ChArUco calibration
# board, the latency clock marker, or nothing. Only "app" records taps.
SCREEN_MODES = ("app", "board", "latency", "blank")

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
    "run_id",
]

# How many past trials the server remembers, so a late tap is scored against its own trial.
TRIAL_HISTORY_SIZE = 1000

sys.path.insert(0, str(REPO_ROOT / "src"))
from benelux_hack import config  # noqa: E402  (needs the src/ path above)
from benelux_hack.board import (  # noqa: E402
    MAX_BOARD_PX,
    MIN_BOARD_PX,
    board_png,
    board_record,
    ppi_to_mm_per_px,
    save_board_record,
    validate_board_spec,
)

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")

# When this server started (ISO 8601). trial_id starts again at 1 after a restart, so the page and
# the robot loop compare run_id to notice a restart even when a trial_id repeats.
RUN_ID = datetime.now().astimezone().isoformat(timespec="seconds")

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
    "run_id": RUN_ID,
}

# Width / height of the tablet screen. The page tells us when it polls /api/current.
# We need it to rotate the grab point exactly like the page rotates the picture.
screen_aspect: float | None = None

# Trials that already got their tap, keyed by (run_id, trial_id). One tap per trial per run:
# a quick double tap is ignored, while a late tap from an earlier server run never blocks this run.
tapped_trials: set[tuple[str, int]] = set()

# The last TRIAL_HISTORY_SIZE trials: trial_id -> {"target", "object", "angle"}. A tap is scored
# against its own trial from here, so a late tap (sent after the next trial started) is still right.
trial_history: OrderedDict[int, dict] = OrderedDict()

# The screen mode. `version` goes up on every POST /api/screen, so the page re-draws even when
# the mode is the same (e.g. a fresh board). `shown` is what the page last reported showing.
screen = {"mode": "app", "version": 0, "changed_at": None, "shown": None}

# Marker bits for the latency clock, made once (needs OpenCV) on the first /api/latency_markers.
latency_markers: dict | None = None

# Flask handles requests in parallel threads. This lock lets only one /api/next or /api/tap
# change the trial or the tap list at a time, so two fast requests can't mix each other up.
lock = threading.Lock()


def load_objects() -> list[dict]:
    """Read app/objects.json: the photos and their grab points."""
    return json.loads(OBJECTS_FILE.read_text(encoding="utf-8"))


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


def archive_old_taps() -> None:
    """Rename results/taps.csv if an older server wrote it with different columns.

    Call this while holding `lock`, before starting a new trial or saving a tap, so readers like
    bench_app.py never count rows from an old file that is about to be archived.
    """
    if not TAPS_FILE.exists():
        return
    with TAPS_FILE.open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), None)
    if header != CSV_COLUMNS:
        # Written by an older server with other columns: appending would misalign every row.
        # Keep it under a new name and start a fresh file.
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        archive = TAPS_FILE.with_name(f"taps-old-{stamp}.csv")
        suffix = 1
        while archive.exists():
            archive = TAPS_FILE.with_name(f"taps-old-{stamp}-{suffix}.csv")
            suffix += 1
        TAPS_FILE.rename(archive)


def save_tap(row: dict) -> None:
    """Append one tap to results/taps.csv, writing the header the first time."""
    TAPS_FILE.parent.mkdir(parents=True, exist_ok=True)
    archive_old_taps()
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


@app.post("/api/next")
def next_trial():
    """Start a new trial with a random (or chosen) object, turned by a random angle."""
    objects = load_objects()
    body = request.get_json(silent=True) or {}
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
    with lock:
        archive_old_taps()
        current.update(
            trial_id=current["trial_id"] + 1,
            object=obj["object"],
            image=f"/static/images/{obj['image']}" if obj.get("image") else None,
            target=target,
            angle=angle,
            aspect=aspect if angle else None,
        )
        trial_history[current["trial_id"]] = {
            "target": target,
            "object": obj["object"],
            "angle": angle,
        }
        while len(trial_history) > TRIAL_HISTORY_SIZE:
            trial_history.popitem(last=False)  # forget the oldest trial
        return jsonify(current)


@app.post("/api/tap")
def tap():
    """Record one touch and return how far it was from the target."""
    data = request.get_json(force=True)
    with lock:
        mode = screen["mode"]
    if mode != "app":
        # The board, the clock or a blank screen is showing: a touch there is not a trial tap.
        message = f"screen mode is {mode!r}, not 'app': tap not recorded"
        return jsonify({"ok": False, "ignored": True, "screen": mode, "message": message}), 423
    touch = data["touch"]
    trial_id = data.get("trial_id")
    raw_run_id = data.get("run_id")
    # Omitted run_id (e.g. SimTapper) means this server run; any other value keeps its own run_id.
    sender_run = RUN_ID if raw_run_id is None else str(raw_run_id)
    note = None  # extra explanation for the reply, e.g. when the trial is unknown
    # The whole check-save-mark sequence holds the lock, so two copies of one tap can't both save.
    with lock:
        if trial_id and (sender_run, trial_id) in tapped_trials:
            # Second tap for the same trial in the same run (double tap or bounce): don't save it.
            return jsonify({"ok": False, "message": f"trial {trial_id} already has a tap"}), 409
        # Score the tap against ITS OWN trial (looked up by trial_id), not the one shown now:
        # a late tap for trial 3 that arrives after trial 4 started still uses trial 3's target.
        trial = trial_history.get(trial_id) if trial_id and sender_run == RUN_ID else None
        no_target = {"x": None, "y": None}
        if not trial_id:
            # trial_id 0 = the sender saw no target: save the touch, but there is no error.
            target, object_name, angle = no_target, None, 0.0
            dx = dy = dist = None
        elif trial is None:
            # A trial this server run doesn't know (server restarted, or too old): save the touch
            # with empty target and error columns, and say why in the reply.
            target, object_name, angle = no_target, None, None
            dx = dy = dist = None
            note = (
                f"trial {trial_id} is unknown to this server run (restarted, or more than "
                f"{TRIAL_HISTORY_SIZE} trials ago): tap saved without target or error"
            )
        else:
            target, object_name, angle = trial["target"], trial["object"], trial["angle"]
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
                "run_id": sender_run,
            }
        )
        # Only now, after the row is on disk: if saving failed, the same tap can be sent again.
        if trial_id:
            tapped_trials.add((sender_run, trial_id))
    error = None if dist is None else {"dx": dx, "dy": dy, "dist": dist}
    reply = {"ok": True, "error": error}
    if note:
        reply["note"] = note
    return jsonify(reply)


@app.get("/api/taps")
def taps():
    """Saved taps of trials after ?since=TRIAL_ID (default 0, so trial-0 taps need ?since=-1)."""
    since = request.args.get("since", type=int, default=0)
    with lock:  # never read while /api/next or /api/tap is archiving or appending to the file
        if not TAPS_FILE.exists():
            return jsonify([])
        with TAPS_FILE.open(newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if int(r["trial_id"] or 0) > since]
    return jsonify(rows)


def screen_state() -> dict:
    """GET /api/screen's reply (call while holding `lock`)."""
    return {**screen, "modes": list(SCREEN_MODES)}


@app.get("/api/screen")
def get_screen():
    """The screen mode. The page polls this ~4x a second with what it shows now:
    ?shown=VERSION&mode=MODE&display=fullscreen&w=CSS_W&h=CSS_H (all optional)."""
    args = request.args
    with lock:
        if "shown" in args:
            screen["shown"] = {
                "version": args.get("shown", type=int),
                "mode": args.get("mode"),
                "display": args.get("display"),
                "css_px": [args.get("w", type=float), args.get("h", type=float)],
                "at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            }
        return jsonify(screen_state())


@app.post("/api/screen")
def set_screen():
    """Switch what the tablet shows: body {"mode": "app" | "board" | "latency" | "blank"}."""
    body = request.get_json(silent=True) or {}
    mode = body.get("mode")
    if mode not in SCREEN_MODES:
        message = f"unknown screen mode {mode!r}: use one of {', '.join(SCREEN_MODES)}"
        return jsonify({"ok": False, "message": message}), 400
    with lock:
        screen.update(
            mode=mode,
            version=screen["version"] + 1,
            changed_at=datetime.now().astimezone().isoformat(timespec="milliseconds"),
        )
        return jsonify({"ok": True, **screen_state()})


def tablet_mm_per_px() -> float:
    """Pixel pitch of the tablet (TABLET_PPI in .env, default 264 ppi like most iPads)."""
    raw = config.get("TABLET_PPI") or "264"
    try:
        ppi = float(raw)
    except ValueError:
        ppi = math.nan
    if not math.isfinite(ppi) or ppi <= 0:
        raise ValueError(f"TABLET_PPI={raw!r} in .env must be a number of pixels per inch > 0")
    return ppi_to_mm_per_px(ppi)


@app.get("/board.png")
def board():
    """The calibration board for a w x h physical-px viewport (like scripts/board_server.py).

    With ?save=1 (the tablet page, after its full-screen tap) it also writes results/board.json
    with the viewport the page reported: css_w, css_h, dpr and display.
    """
    w, h = request.args.get("w", type=int), request.args.get("h", type=int)
    if w is None or h is None:
        return (
            jsonify(
                {"ok": False, "message": f"need ?w=<px>&h=<px>, {MIN_BOARD_PX}..{MAX_BOARD_PX}"}
            ),
            400,
        )
    try:
        validate_board_spec(w, h, 1.0)
    except ValueError as error:
        return jsonify({"ok": False, "message": str(error)}), 400
    try:
        spec = validate_board_spec(w, h, tablet_mm_per_px())
        png = board_png(spec)  # needs OpenCV
    except (ValueError, ImportError, RuntimeError) as error:
        return jsonify({"ok": False, "message": f"cannot draw the board: {error}"}), 500
    if request.args.get("save") == "1":
        record = board_record(spec, request.args.to_dict(flat=False), request.remote_addr or "")
        print(save_board_record(record, BOARD_FILE))
    return Response(
        png,
        mimetype="image/png",
        headers={"X-Square-Mm": f"{spec.square_mm:.2f}", "Cache-Control": "no-store"},
    )


@app.get("/time")
def laptop_time():
    """This laptop's clock in ms since the epoch: the latency clock page syncs to it."""
    return jsonify({"ms": time.time() * 1000})


@app.get("/api/latency_markers")
def get_latency_markers():
    """The latency clock's markers (src/benelux_hack/latency.py): slot length, count, bits."""
    global latency_markers
    if latency_markers is None:
        from benelux_hack.latency import DICTIONARY, N_IDS, SLOT_MS, marker_bits

        try:
            bits = marker_bits(DICTIONARY)
        except ImportError as error:
            return jsonify({"ok": False, "message": f"needs OpenCV: {error}"}), 500
        latency_markers = {"slot_ms": SLOT_MS, "n": N_IDS, "bits": bits}
    return jsonify(latency_markers)


if __name__ == "__main__":
    port = int(config.get("APP_PORT") or 5000)
    # 0.0.0.0 lets the tablet on the same Wi-Fi reach the laptop.
    app.run(host="0.0.0.0", port=port, debug=False)

"""Task B server: shows targets on the tablet and records where the tablet was touched.

Run it on the laptop (conda env "lerobot", after `pip install flask`):

    python app/server.py

Then open http://LAPTOP-IP:5000/ on the tablet (same Wi-Fi) and tap it once for full screen. That
one page also shows the calibration board, the latency clock, a blank screen, the centre dot or
the calm height-calibration ("probe") screen when a script switches the "screen mode"
(`python scripts/ipad_screen.py board`, POST /api/screen), so the tablet never needs another URL.
The contract with the page is in app/API.md: read it before changing anything here.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import random
import sys
import threading
import time
from collections import OrderedDict, deque
from datetime import UTC, datetime, timedelta
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
STATIC_DIR = APP_DIR / "static"
OBJECTS_FILE = APP_DIR / "objects.json"
TAPS_FILE = REPO_ROOT / "results" / "taps.csv"
CALIBRATION_FILE = REPO_ROOT / "results" / "calibration.csv"
BOARD_FILE = REPO_ROOT / "results" / "board.json"  # written by /board.png?save=1

# What the tablet page shows (app/API.md "Screen mode"): the tap app, the ChArUco calibration
# board, the latency clock marker, nothing, the centre alignment dot, or the calm "probe" screen
# of the height calibration (scripts/tablet_probe.py).
SCREEN_MODES = ("app", "board", "latency", "blank", "centre", "probe")
# The modes whose touches are saved as trial taps. "probe" looks different from "app" (no object
# picture, no target ring, always the same screen) but records touches in exactly the same way.
TAP_MODES = ("app", "probe")

# What the "probe" screen can say about the calibration running on it (app/API.md "Calibration
# steps on the probe screen"): which kind, which step, and where the arm is about to touch.
CALIB_KINDS = ("height", "corners")
CALIB_MAX_STEPS = 20
CALIB_MAX_TARGETS = 10  # the whole plan of spots, drawn as numbered targets
CALIB_TEXT_LIMITS = {"title": 60, "label": 60, "hint": 140}  # longest text, in characters
CALIB_KEYS = {"kind", "step", "steps", "targets", "approx", "marker", *CALIB_TEXT_LIMITS}
DISPLAY_MODES = ("fullscreen", "standalone", "browser")
DEFAULT_PORT = 5000
MAX_JSON_BODY_BYTES = 65_536
MAX_ID_LEN = 128
MAX_TRIAL_ID = 1_000_000_000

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
    "bg",
    "light_deg",
    "light",
]

# Column order of results/calibration.csv. Keep in sync with app/API.md.
CALIBRATION_CSV_COLUMNS = [
    "calibration_id",
    "trial_id",
    "corner",
    "target_x",
    "target_y",
    "touch_x",
    "touch_y",
    "touch_px_x",
    "touch_px_y",
    "screen_w",
    "screen_h",
    "server_time",
]

# Calibration targets: 4 corners (0 top-left, 1 top-right, 2 bottom-right, 3 bottom-left),
# inset by ~100 CSS px of the viewport (demo iPad 11": 1180 x 820 CSS px -> 0.085, 0.122).
CALIBRATION_CORNERS = 4
DEFAULT_CALIBRATION_INSET_PX = 100.0
DEFAULT_CALIBRATION_INSET = (0.085, 0.122)

# Backgrounds the page knows how to draw (CSS in index.html). Keep in sync with app/API.md.
BACKGROUNDS = ["plain", "white", "black", "green", "wood", "metal", "cloth", "concrete"]

# The scene when random scenes are off (APP_RANDOM_SCENE=0): plain table, light from the top-left.
DEFAULT_SCENE = {"bg": "plain", "light_deg": 315.0, "light": 0.6}

# How the tap app looks (the "style" setting, app/API.md "Style"):
#   "plain"   (default) pure black, one white ring target, red touch dots: only the tapping counts
#   "objects" the old look: an object photo turned by a random angle on a random background
STYLES = ["plain", "objects"]
DEFAULT_STYLE = "plain"
# The plain style never changes the look: black, no light. Saved in taps.csv like any scene.
PLAIN_SCENE = {"bg": "black", "light_deg": 0.0, "light": 0.0}
# The iPad's screen in millimetres (iPad A16 11-inch, landscape, full screen). Only used to keep
# plain-style targets away from the edges and away from the previous target.
SCREEN_W_MM = 227.06
SCREEN_H_MM = 145.28
# Plain-style targets stay at least this far from every screen edge, so the arm never has to reach
# the very edge: x from 30/227.06 = 0.132 to 0.868, y from 30/145.28 = 0.207 to 0.793.
PLAIN_INSET_MM = 30.0
# Each new plain-style target is at least this far from the previous one, so every move is easy
# to see on the camera.
PLAIN_MIN_MOVE_MM = 25.0

# How many past trials the server remembers, so a late tap is scored against its own trial.
TRIAL_HISTORY_SIZE = 1000
# Bounds for in-memory calibration cache, evicted calibration-trial memory, and disk tail scans.
CALIBRATION_HISTORY_SIZE = 256
CALIBRATION_TRIAL_MEMORY = 10_000
MAX_CALIBRATION_SCAN_BYTES = 1_048_576
MAX_CALIBRATION_SCAN_ROWS = 4000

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
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
app.config["MAX_CONTENT_LENGTH"] = MAX_JSON_BODY_BYTES


@app.errorhandler(413)
def payload_too_large(_error):
    return jsonify(
        {"ok": False, "message": f"request body exceeds {MAX_JSON_BODY_BYTES} bytes"}
    ), 413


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
    "scene": dict(PLAIN_SCENE),
    "style": DEFAULT_STYLE,  # "plain" or "objects": how the page draws this trial
    "calibration": False,
}

# Width / height of the tablet screen, plus its viewport size in CSS px. The page tells us when
# it polls /api/current. We need the aspect to rotate the grab point and the CSS size to inset
# default calibration targets by ~100 CSS px.
screen_aspect: float | None = None
screen_size: tuple[float, float] | None = None

# Active 4-corner calibration session: set when corner 0 is requested, reused by corners 1-3,
# and cleared once a normal trial starts. `calibration_sessions` caches recent sessions in memory
# so GET /api/calibration avoids disk scans under `lock`, while `calibration_trial_ids` remembers
# calibration trial IDs of this run even after `trial_history` evicts them.
active_calibration_id: str | None = None
calibration_ids: list[str] = []
known_calibration_ids: OrderedDict[str, None] = OrderedDict()
calibration_sessions: OrderedDict[str, list[dict]] = OrderedDict()
calibration_trial_ids: OrderedDict[int, None] = OrderedDict()

# Trials that already got their tap, keyed by (run_id, trial_id). One tap per trial per run:
# a quick double tap is ignored, while a late tap from an earlier server run never blocks this run.
tapped_trials: set[tuple[str, int]] = set()

# The last TRIAL_HISTORY_SIZE trials: trial_id -> {"target", "object", "angle", "scene"}. A tap is
# scored against its own trial from here, so a late tap is still scored and tagged with its scene.
trial_history: OrderedDict[int, dict] = OrderedDict()

# The screen mode. `version` goes up on every POST /api/screen, so the page re-draws even when
# the mode is the same (e.g. a fresh board). `shown` is what the page last reported showing.
# `calib` is the calibration step the probe screen shows (None = just the calm screen), with the
# touches of that calibration so far in calib["points"]. `calib_version` goes up whenever `calib`
# changes, so the page redraws it without the whole screen switch that `version` means.
screen = {
    "mode": "app",
    "version": 0,
    "changed_at": None,
    "shown": None,
    "calib": None,
    "calib_version": 0,
}

# Marker bits for the latency clock, made once (needs OpenCV) on the first /api/latency_markers.
latency_markers: dict | None = None

# Manual settings from the page's gear panel (or POST /api/settings). None = random, except
# "style", which is always "plain" or "objects" (None resets it to "plain").
# Every POST /api/next uses these, so the robot loop gets them too without changing its code.
SETTING_NAMES = ["object", "bg", "light_deg", "light", "angle", "style"]
settings: dict = {**dict.fromkeys(SETTING_NAMES), "style": DEFAULT_STYLE}

# Flask handles requests in parallel threads. `lock` serializes shared trial/tap state updates;
# `calibration_file_lock` serializes calibration.csv file I/O/archiving independently so disk scans
# in GET /api/calibration never block ordinary trial/tap requests; `latency_markers_lock` guards
# one-time OpenCV marker generation. Never acquire `lock` while holding either secondary lock.
lock = threading.Lock()
calibration_file_lock = threading.Lock()
latency_markers_lock = threading.Lock()
_disk_cal_stat: tuple[Path, int, int] | None = None
_disk_cal_ids: set[str] = set()


def load_objects() -> list[dict]:
    """Read app/objects.json: the photos and their grab points."""
    return json.loads(OBJECTS_FILE.read_text(encoding="utf-8"))


def parse_number(
    name: str, value: object, low: float | None = None, high: float | None = None
) -> float:
    """Turn a JSON value into a finite float (rejecting booleans), or raise ValueError."""
    if isinstance(value, bool):
        number = math.nan
    else:
        try:
            number = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError):
            number = math.nan
    if low is not None and high is not None:
        if not low <= number <= high:
            raise ValueError(f"{name} {value!r} must be a number from {low} to {high}")
    elif not math.isfinite(number):
        raise ValueError(f"{name} {value!r} is not a number")
    return number


def parse_json_number(
    name: str,
    value: object,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    positive: bool = False,
) -> int | float:
    """Turn a strict JSON number (int/float, never bool or str) into a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    if positive and number <= 0:
        raise ValueError(f"{name} must be > 0")
    if min_value is not None and number < min_value:
        raise ValueError(f"{name} must be >= {min_value}")
    if max_value is not None and number > max_value:
        raise ValueError(f"{name} must be <= {max_value}")
    return value if isinstance(value, int) else number


def parse_json_object(label: str) -> dict:
    """Read an optional JSON object body. Empty counts as {}; malformed JSON raises ValueError."""
    if not request.get_data().strip():
        return {}
    raw = request.get_json(force=True, silent=True)
    if not isinstance(raw, dict):
        raise ValueError(f"{label} body must be a JSON object")
    return raw


def _parse_bounded_str(name: str, value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > MAX_ID_LEN or "\r" in value or "\n" in value:
        raise ValueError(f"{name} must be a single-line string of at most {MAX_ID_LEN} characters")
    return value


def _parse_tap_payload(data: dict) -> dict:
    """Validate and normalize a POST /api/tap JSON object before acquiring `lock`."""
    raw_touch = data.get("touch")
    if not isinstance(raw_touch, dict) or "x" not in raw_touch or "y" not in raw_touch:
        raise ValueError("touch must be an object with numeric x and y")
    touch = {
        "x": parse_json_number("touch.x", raw_touch["x"], min_value=0.0, max_value=1.0),
        "y": parse_json_number("touch.y", raw_touch["y"], min_value=0.0, max_value=1.0),
    }

    raw_tid = data.get("trial_id")
    if raw_tid is None:
        trial_id = 0
    elif (
        isinstance(raw_tid, bool)
        or not isinstance(raw_tid, int)
        or not 0 <= raw_tid <= MAX_TRIAL_ID
    ):
        raise ValueError(f"trial_id must be an integer from 0 to {MAX_TRIAL_ID}")
    else:
        trial_id = raw_tid

    raw_run_id = _parse_bounded_str("run_id", data.get("run_id"))
    if "calibration" in data and not isinstance(data["calibration"], bool):
        raise ValueError("calibration must be true or false")
    claimed_cal_id = _parse_bounded_str("calibration_id", data.get("calibration_id"))

    raw_corner = data.get("corner")
    if raw_corner is not None and (
        isinstance(raw_corner, bool)
        or not isinstance(raw_corner, int)
        or not 0 <= raw_corner < CALIBRATION_CORNERS
    ):
        raise ValueError("corner must be an integer 0, 1, 2 or 3")

    raw_touch_px = data.get("touch_px")
    touch_px: dict[str, float | int | None] = {}
    if raw_touch_px is not None:
        if not isinstance(raw_touch_px, dict):
            raise ValueError("touch_px must be an object")
        for axis in ("x", "y"):
            if axis in raw_touch_px and raw_touch_px[axis] is not None:
                touch_px[axis] = parse_json_number(f"touch_px.{axis}", raw_touch_px[axis])

    raw_screen_px = data.get("screen_px")
    screen_px: dict[str, float | int | None] = {}
    if raw_screen_px is not None:
        if not isinstance(raw_screen_px, dict):
            raise ValueError("screen_px must be an object")
        for dim in ("w", "h"):
            if dim in raw_screen_px and raw_screen_px[dim] is not None:
                screen_px[dim] = parse_json_number(
                    f"screen_px.{dim}", raw_screen_px[dim], positive=True
                )

    raw_client_ms = data.get("client_time_ms")
    if raw_client_ms is not None:
        parse_json_number("client_time_ms", raw_client_ms, min_value=0.0)

    return {
        "touch": touch,
        "trial_id": trial_id,
        "raw_run_id": raw_run_id,
        "claimed_calibration": (data.get("calibration") is True) or bool(claimed_cal_id),
        "touch_px": touch_px,
        "screen_px": screen_px,
    }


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
            scene[key] = parse_number(key, body[key], low, high)
    return scene


def pick_plain_target(previous: dict | None, aspect: float | None) -> dict:
    """A random plain-style target: inside the PLAIN_INSET_MM border and, when there was a previous
    target, at least PLAIN_MIN_MOVE_MM away from it. Normalised {"x", "y"} like every target."""
    # The safe region in normalised units (the same on every trial: from the iPad's size in mm).
    x_low = PLAIN_INSET_MM / SCREEN_W_MM
    y_low = PLAIN_INSET_MM / SCREEN_H_MM
    # Distances in mm: the screen is SCREEN_W_MM wide; its height follows the page's shape
    # (width / height) once the page has reported it, else the iPad's nominal height.
    height_mm = SCREEN_W_MM / aspect if aspect else SCREEN_H_MM

    def mm_from_previous(point: dict) -> float:
        if not previous or previous.get("x") is None or previous.get("y") is None:
            return math.inf
        dx = (point["x"] - previous["x"]) * SCREEN_W_MM
        dy = (point["y"] - previous["y"]) * height_mm
        return math.hypot(dx, dy)

    best = None
    for _ in range(200):  # far more tries than ever needed: the region is ~167 x 85 mm
        point = {
            "x": round(random.uniform(x_low, 1 - x_low), 5),
            "y": round(random.uniform(y_low, 1 - y_low), 5),
        }
        if mm_from_previous(point) >= PLAIN_MIN_MOVE_MM:
            return point
        if best is None or mm_from_previous(point) > mm_from_previous(best):
            best = point
    return best  # (practically never reached) the try farthest from the previous target


def check_style(value: object) -> str:
    """The style name ("plain" or "objects"); None or "" means the default. Raises ValueError."""
    if value in (None, ""):
        return DEFAULT_STYLE
    if value not in STYLES:
        raise ValueError(f"style {value!r} is not one of {STYLES}")
    return str(value)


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


# All object SVGs use viewBox="0 0 1600 1000" (16:10), fitted uniformly (object-fit: contain).
PHOTO_ASPECT = 1.6


def rotate_point(x: float, y: float, angle: float, aspect: float) -> dict:
    """Where the normalised SVG point (x, y) ends up on a screen of shape `aspect` (= w / h)
    when the 16:10 picture is fitted uniformly (`object-fit: contain`) and turned `angle` degrees
    clockwise around the screen centre."""
    a = math.radians(angle)
    # Uniformly fit the 16:10 SVG inside the screen: in screen-height units, the fitted picture is
    # (PHOTO_ASPECT * scale) wide by (1.0 * scale) tall.
    scale = min(aspect / PHOTO_ASPECT, 1.0)
    px, py = (x - 0.5) * PHOTO_ASPECT * scale, (y - 0.5) * scale
    rx = px * math.cos(a) - py * math.sin(a)
    ry = px * math.sin(a) + py * math.cos(a)
    return {"x": round(0.5 + rx / aspect, 5), "y": round(0.5 + ry, 5)}


def archive_old_csv(path: Path, columns: list[str], old_prefix: str) -> None:
    """Rename a CSV if an older server wrote it with different columns (caller holds `lock`)."""
    if not path.exists():
        return
    with path.open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), None)
    if header != columns:
        # Written by an older server with other columns: appending would misalign every row.
        # Keep it under a new name and start a fresh file.
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        archive = path.with_name(f"{old_prefix}-{stamp}.csv")
        suffix = 1
        while archive.exists():
            archive = path.with_name(f"{old_prefix}-{stamp}-{suffix}.csv")
            suffix += 1
        path.rename(archive)


def archive_old_taps() -> None:
    """Rename results/taps.csv if an older server wrote it with different columns.

    Call this while holding `lock`, before starting a new trial or saving a tap, so readers like
    bench_app.py never count rows from an old file that is about to be archived.
    """
    archive_old_csv(TAPS_FILE, CSV_COLUMNS, "taps-old")


def archive_old_calibration() -> None:
    """Rename results/calibration.csv if an older server wrote it with different columns."""
    archive_old_csv(CALIBRATION_FILE, CALIBRATION_CSV_COLUMNS, "calibration-old")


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


def save_calibration_tap(row: dict) -> None:
    """Append one corner tap to results/calibration.csv, writing the header the first time."""
    global _disk_cal_stat
    with calibration_file_lock:
        CALIBRATION_FILE.parent.mkdir(parents=True, exist_ok=True)
        archive_old_calibration()
        new_file = not CALIBRATION_FILE.exists()
        with CALIBRATION_FILE.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CALIBRATION_CSV_COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        cid = row.get("calibration_id")
        if new_file:
            _disk_cal_ids.clear()
            if cid:
                _disk_cal_ids.add(str(cid))
            st = CALIBRATION_FILE.stat()
            _disk_cal_stat = (CALIBRATION_FILE, st.st_size, st.st_mtime_ns)
        elif _disk_cal_stat is not None and _disk_cal_stat[0] == CALIBRATION_FILE:
            if cid:
                _disk_cal_ids.add(str(cid))
            st = CALIBRATION_FILE.stat()
            _disk_cal_stat = (CALIBRATION_FILE, st.st_size, st.st_mtime_ns)
        else:
            _disk_cal_stat = None


def read_calibration_rows() -> list[dict]:
    """Read a bounded tail of rows from results/calibration.csv without holding `lock`."""
    with calibration_file_lock:
        archive_old_calibration()
        if not CALIBRATION_FILE.exists():
            return []
        with CALIBRATION_FILE.open("rb") as f:
            header_line = f.readline()
            if not header_line:
                return []
            header_end = f.tell()
            f.seek(0, os.SEEK_END)
            file_size = f.tell()
            max_bytes = max(1, int(MAX_CALIBRATION_SCAN_BYTES))
            max_rows = max(1, int(MAX_CALIBRATION_SCAN_ROWS))
            if file_size - header_end > max_bytes:
                f.seek(file_size - max_bytes)
                f.readline()  # discard partial row after seeking into the middle of the file
            else:
                f.seek(header_end)
            tail = f.read().decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(tail), fieldnames=CALIBRATION_CSV_COLUMNS)
    return list(deque(reader, maxlen=max_rows))


def _sync_disk_calibration_ids() -> set[str]:
    """Return calibration_ids from the bounded tail of calibration.csv without holding `lock`."""
    global _disk_cal_stat, _disk_cal_ids
    with calibration_file_lock:
        archive_old_calibration()
        if not CALIBRATION_FILE.exists():
            _disk_cal_stat = None
            _disk_cal_ids = set()
            return set()
        st = CALIBRATION_FILE.stat()
        stat_key = (CALIBRATION_FILE, st.st_size, st.st_mtime_ns)
        if _disk_cal_stat == stat_key:
            return set(_disk_cal_ids)
    rows = read_calibration_rows()
    ids = {cid for row in rows if (cid := row.get("calibration_id"))}
    with calibration_file_lock:
        if CALIBRATION_FILE.exists():
            st = CALIBRATION_FILE.stat()
            _disk_cal_stat = (CALIBRATION_FILE, st.st_size, st.st_mtime_ns)
            _disk_cal_ids = set(ids)
    return ids


def _format_utc_iso_ms(stamp: datetime) -> str:
    """Format a datetime as UTC ISO 8601 with milliseconds and trailing 'Z' (no '+')."""
    utc = stamp.astimezone(UTC) if stamp.tzinfo is not None else stamp.replace(tzinfo=UTC)
    return utc.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def new_calibration_id(extra_existing: set[str] | None = None) -> str:
    """Unique UTC ISO 8601 ('...Z') id for a new 4-corner calibration (caller holds `lock`)."""
    existing = set(known_calibration_ids)
    existing.update(calibration_ids)
    if extra_existing:
        existing.update(extra_existing)
    stamp = datetime.now(UTC)
    cid = _format_utc_iso_ms(stamp)
    while cid in existing:
        stamp += timedelta(milliseconds=1)
        cid = _format_utc_iso_ms(stamp)
    known_calibration_ids[cid] = None
    while len(known_calibration_ids) > MAX_CALIBRATION_SCAN_ROWS:
        known_calibration_ids.popitem(last=False)
    return cid


def parse_calibration_corner(body: dict) -> tuple[int, dict]:
    """Validate calibration corner (0..3) and optional inset; return `(corner, target)`."""
    corner = body.get("corner")
    if (
        isinstance(corner, bool)
        or not isinstance(corner, int)
        or not 0 <= corner < CALIBRATION_CORNERS
    ):
        raise ValueError("corner must be an integer 0, 1, 2 or 3")
    if "inset" in body and body["inset"] is not None:
        raw_inset = body["inset"]
        if not isinstance(raw_inset, dict) or "x" not in raw_inset or "y" not in raw_inset:
            raise ValueError("inset must be an object with normalised x and y")
        ix = parse_number("inset.x", raw_inset["x"])
        iy = parse_number("inset.y", raw_inset["y"])
        if not (0.0 <= ix < 0.5 and 0.0 <= iy < 0.5):
            raise ValueError("inset x and y must be in [0, 0.5)")
    elif screen_size is not None:
        w, h = screen_size
        ix = min(DEFAULT_CALIBRATION_INSET_PX / w, 0.25)
        iy = min(DEFAULT_CALIBRATION_INSET_PX / h, 0.25)
    else:
        ix, iy = DEFAULT_CALIBRATION_INSET
    corners = [
        (ix, iy),  # 0: top-left
        (1.0 - ix, iy),  # 1: top-right
        (1.0 - ix, 1.0 - iy),  # 2: bottom-right
        (ix, 1.0 - iy),  # 3: bottom-left
    ]
    tx, ty = corners[corner]
    return corner, {"x": round(tx, 5), "y": round(ty, 5)}


def _csv_number(raw: str | None) -> int | float | None:
    """Turn a CSV numeric cell into an int or float (None when empty)."""
    if raw is None or raw == "":
        return None
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"non-finite CSV number: {raw!r}")
    return int(val) if val.is_integer() else val


def format_calibration_tap(row: dict) -> dict:
    """Format one calibration.csv row for GET /api/calibration (numbers as numbers)."""
    target_x = float(row["target_x"])
    target_y = float(row["target_y"])
    touch_x = float(row["touch_x"])
    touch_y = float(row["touch_y"])
    if not all(math.isfinite(v) for v in (target_x, target_y, touch_x, touch_y)):
        raise ValueError("non-finite calibration coordinate")
    return {
        "trial_id": int(row["trial_id"]),
        "corner": int(row["corner"]),
        "target": {"x": target_x, "y": target_y},
        "touch": {"x": touch_x, "y": touch_y},
        "screen_px": {
            "w": _csv_number(row.get("screen_w")),
            "h": _csv_number(row.get("screen_h")),
        },
    }


def _safe_format_calibration_tap(row: dict) -> dict | None:
    """Format a calibration row, returning None for truncated/malformed CSV rows."""
    try:
        return format_calibration_tap(row)
    except (KeyError, TypeError, ValueError):
        return None


@app.get("/")
def index():
    """The tablet page."""
    res = send_from_directory(STATIC_DIR, "index.html", max_age=0)
    res.headers["Cache-Control"] = "no-store"
    return res


@app.get("/api/current")
def get_current():
    """The trial being shown now (the page polls this, sending its screen size as ?w=..&h=..)."""
    global screen_aspect, screen_size
    w, h = request.args.get("w", type=float), request.args.get("h", type=float)
    with lock:  # never half-way through /api/next: a new trial_id with the old target would stick
        if w and h and math.isfinite(w) and math.isfinite(h) and w > 0 and h > 0:
            screen_aspect = w / h
            screen_size = (w, h)
        return jsonify(current)


def check_settings(new: dict, names: list[str] | None = None) -> dict:
    """Return the settings in `new` (None or "" = random), or raise ValueError on a bad value."""
    unknown = set(new) - set(SETTING_NAMES)
    if unknown:
        raise ValueError(f"unknown setting(s) {sorted(unknown)}; known: {SETTING_NAMES}")
    clean = {k: (None if v in (None, "") else v) for k, v in new.items()}
    if "style" in clean:
        clean["style"] = check_style(clean["style"])  # never None: "plain" is the default
    if names is None:
        names = [o["object"] for o in load_objects()]
    if clean.get("object") is not None and clean["object"] not in names:
        raise ValueError(f"object {clean['object']!r} is not one of {names}")
    # pick_scene checks bg, light_deg and light for us.
    scene_part = {k: v for k, v in clean.items() if k in ("bg", "light_deg", "light")}
    parsed_scene = pick_scene({k: v for k, v in scene_part.items() if v is not None})
    for key in ("light_deg", "light"):
        if clean.get(key) is not None:
            clean[key] = parsed_scene[key]
    if clean.get("angle") is not None:
        clean["angle"] = parse_number("angle", clean["angle"])
    return clean


@app.get("/api/settings")
def get_settings():
    """The manual settings (None = random) and the possible choices."""
    names = [o["object"] for o in load_objects()]
    with lock:
        snapshot = dict(settings)
    return jsonify(
        {"settings": snapshot, "objects": names, "backgrounds": BACKGROUNDS, "styles": STYLES}
    )


@app.post("/api/settings")
def set_settings():
    """Change some settings, e.g. {"bg": "wood"}; {"bg": null} makes it random again;
    {"style": "objects"} brings back the object photos ({"style": null}: "plain" again)."""
    try:
        raw = parse_json_object("settings")
        names = [o["object"] for o in load_objects()]
        clean = check_settings(raw, names)
    except ValueError as error:
        return jsonify({"ok": False, "message": str(error)}), 400
    with lock:
        settings.update(clean)
        snapshot = dict(settings)
    return jsonify(
        {"settings": snapshot, "objects": names, "backgrounds": BACKGROUNDS, "styles": STYLES}
    )


@app.post("/api/next")
def next_trial():
    """Start a new trial: in the "plain" style a white ring at a random spot on black; in the
    "objects" style a random (or chosen) object, turned by a random angle; or one corner of a
    4-corner calibration."""
    global active_calibration_id
    try:
        raw = parse_json_object("request")
    except ValueError as error:
        return jsonify({"ok": False, "message": str(error)}), 400
    if "calibration" in raw and not isinstance(raw["calibration"], bool):
        return jsonify({"ok": False, "message": "calibration must be true or false"}), 400
    is_calibration = bool(raw.get("calibration", False))
    if not is_calibration and ("corner" in raw or "inset" in raw or "calibration_id" in raw):
        msg = "corner, inset and calibration_id are only valid when calibration is true"
        return jsonify({"ok": False, "message": msg}), 400
    req_cal_id = raw.get("calibration_id")
    if is_calibration and req_cal_id is not None:
        if not isinstance(req_cal_id, str) or not req_cal_id.strip():
            return (
                jsonify({"ok": False, "message": "calibration_id must be a non-empty string"}),
                400,
            )
    disk_cal_ids: set[str] | None = None
    if is_calibration and type(raw.get("corner")) is int and raw.get("corner") == 0:
        if req_cal_id is not None:
            return (
                jsonify(
                    {"ok": False, "message": "calibration_id cannot be specified for corner 0"}
                ),
                400,
            )
        disk_cal_ids = _sync_disk_calibration_ids()
    objects = [] if is_calibration else load_objects()
    # Hold `lock` across reading the previous object, picking the next one, and committing the
    # trial so overlapping requests can never pick the same random object twice in a row.
    # Nothing called inside this block (max_angle, pick_scene, rotate_point, pick_plain_target,
    # start_trial, archive_old_taps) acquires `lock` or scans calibration.csv.
    with lock:
        aspect = screen_aspect
        if is_calibration:
            try:
                corner, target = parse_calibration_corner(raw)
            except ValueError as error:
                return jsonify({"ok": False, "message": str(error)}), 400
            if corner == 0:
                cal_id = new_calibration_id(disk_cal_ids)
                active_calibration_id = cal_id
                calibration_ids.append(cal_id)
                if len(calibration_ids) > CALIBRATION_HISTORY_SIZE:
                    del calibration_ids[:-CALIBRATION_HISTORY_SIZE]
                calibration_sessions[cal_id] = []
                while len(calibration_sessions) > CALIBRATION_HISTORY_SIZE:
                    calibration_sessions.popitem(last=False)
            else:
                if req_cal_id is not None:
                    if active_calibration_id != req_cal_id:
                        return (
                            jsonify(
                                {
                                    "ok": False,
                                    "message": (
                                        f"calibration session {req_cal_id!r} is no longer active "
                                        f"(active: {active_calibration_id!r})"
                                    ),
                                }
                            ),
                            409,
                        )
                    cal_id = req_cal_id
                else:
                    if active_calibration_id is None:
                        return (
                            jsonify(
                                {
                                    "ok": False,
                                    "message": "no active calibration: request corner 0 first",
                                }
                            ),
                            400,
                        )
                    cal_id = active_calibration_id
            next_tid = current["trial_id"] + 1
            current.update(
                trial_id=next_tid,
                object=None,
                image=None,
                target=target,
                angle=0.0,
                aspect=aspect,
                scene=dict(DEFAULT_SCENE),
                calibration=True,
                corner=corner,
                calibration_id=cal_id,
            )
            trial_history[next_tid] = {
                "target": target,
                "object": None,
                "angle": 0.0,
                "scene": {},
                "calibration": True,
                "corner": corner,
                "calibration_id": cal_id,
            }
            calibration_trial_ids[next_tid] = None
            while len(calibration_trial_ids) > CALIBRATION_TRIAL_MEMORY:
                calibration_trial_ids.popitem(last=False)
            while len(trial_history) > TRIAL_HISTORY_SIZE:
                trial_history.popitem(last=False)  # forget the oldest trial
            return jsonify(dict(current))

        chosen = {k: v for k, v in settings.items() if v is not None}
        body = {**chosen, **raw}
        previous_object = current["object"]
        try:
            style = check_style(body.get("style"))
        except ValueError as error:
            return jsonify({"ok": False, "message": str(error)}), 400
        if style == "plain":
            # Plain style: no picture, no turn, always the same black look. The object, angle, bg
            # and light settings are not used: only the target's spot is random.
            target = pick_plain_target(current["target"], aspect)
            return jsonify(start_trial("target", None, target, 0.0, aspect, PLAIN_SCENE, style))
        wanted = body.get("object")
        if wanted not in (None, ""):
            choices = [o for o in objects if o["object"] == wanted]
        else:
            # Random pick: never repeat the same object twice in a row (unless only one exists).
            choices = [o for o in objects if o["object"] != previous_object] or objects
        if not choices:
            return jsonify({"ok": False, "message": f"unknown object {wanted!r}"}), 400
        obj = random.choice(choices)
        requested_angle = None
        if "angle" in body:
            try:
                requested_angle = parse_number("angle", body["angle"])
            except ValueError as error:
                return jsonify({"ok": False, "message": str(error)}), 400
        # Turn the picture by a random angle so the grab point lands somewhere new each time.
        # Only when there is a picture and we know the screen shape (else target would be wrong).
        angle = 0.0
        if obj.get("image") and aspect:
            try:
                limit = max_angle()
            except ValueError as error:
                return jsonify({"ok": False, "message": str(error)}), 500
            if requested_angle is not None:
                angle = requested_angle
            else:
                angle = round(random.uniform(-limit, limit), 1)
        target = rotate_point(obj["grab"]["x"], obj["grab"]["y"], angle, aspect or PHOTO_ASPECT)
        # Background and light source, so we can test the arm under different looks and shadows.
        try:
            scene = pick_scene(body)
        except ValueError as error:
            return jsonify({"ok": False, "message": str(error)}), 400
        image = f"/static/images/{obj['image']}" if obj.get("image") else None
        return jsonify(start_trial(obj["object"], image, target, angle, aspect, scene, style))


def start_trial(
    object_name: str,
    image: str | None,
    target: dict,
    angle: float,
    aspect: float | None,
    scene: dict,
    style: str,
) -> dict:
    """Make this the trial shown now and remember it for scoring. Call while holding `lock`.
    A normal trial ends any 4-corner calibration in progress."""
    global active_calibration_id
    archive_old_taps()
    active_calibration_id = None
    current.pop("corner", None)
    current.pop("calibration_id", None)
    current.update(
        trial_id=current["trial_id"] + 1,
        object=object_name,
        image=image,
        target=target,
        angle=angle,
        aspect=aspect,
        scene=dict(scene),
        style=style,
        calibration=False,
    )
    trial_history[current["trial_id"]] = {
        "target": target,
        "object": object_name,
        "angle": angle,
        "scene": dict(scene),
        "calibration": False,
    }
    while len(trial_history) > TRIAL_HISTORY_SIZE:
        trial_history.popitem(last=False)  # forget the oldest trial
    return dict(current)


@app.post("/api/tap")
def tap():
    """Record one touch and return how far it was from the target."""
    try:
        data = parse_json_object("tap")
        parsed = _parse_tap_payload(data)
    except ValueError as error:
        return jsonify({"ok": False, "message": str(error)}), 400
    touch = parsed["touch"]
    trial_id = parsed["trial_id"]
    raw_run_id = parsed["raw_run_id"]
    claimed_calibration = parsed["claimed_calibration"]
    touch_px = parsed["touch_px"]
    screen_px = parsed["screen_px"]
    # Omitted run_id (e.g. SimTapper) means this server run; any other value keeps its own run_id.
    sender_run = RUN_ID if raw_run_id is None else raw_run_id
    note = None  # extra explanation for the reply, e.g. when the trial is unknown
    # Single-lock check-save-mark sequence: screen mode, duplicate detection, and CSV write are
    # atomic with respect to concurrent POST /api/screen switches and duplicate taps.
    with lock:
        mode = screen["mode"]
        if mode not in TAP_MODES:
            # A screen that takes no taps (board, clock, blank or centre) is showing: not a trial
            # tap.
            message = f"screen mode is {mode!r}, not 'app' or 'probe': tap not recorded"
            return (
                jsonify({"ok": False, "ignored": True, "screen": mode, "message": message}),
                423,
            )
        if trial_id and (sender_run, trial_id) in tapped_trials:
            # Second tap for the same trial in the same run (double tap or bounce): don't save it.
            return jsonify({"ok": False, "message": f"trial {trial_id} already has a tap"}), 409
        # Score the tap against ITS OWN trial (looked up by trial_id), not the one shown now:
        # a late tap for trial 3 that arrives after trial 4 started still uses trial 3's target.
        trial = trial_history.get(trial_id) if trial_id and sender_run == RUN_ID else None
        is_calibration = bool(trial and trial.get("calibration"))
        if trial is not None and not is_calibration and claimed_calibration:
            return (
                jsonify({"ok": False, "message": f"trial {trial_id} is not a calibration trial"}),
                400,
            )
        is_orphaned_calibration = trial is None and (
            claimed_calibration
            or (bool(trial_id) and sender_run == RUN_ID and trial_id in calibration_trial_ids)
        )
        if is_orphaned_calibration:
            note = (
                f"calibration trial {trial_id} is unknown to this server run (restarted, or more "
                f"than {TRIAL_HISTORY_SIZE} trials ago): tap ignored and not saved to taps.csv"
            )
            return jsonify(
                {
                    "ok": True,
                    "calibration": True,
                    "ignored": True,
                    "error": None,
                    "note": note,
                }
            )
        if is_calibration:
            target = trial["target"]
            dx = touch["x"] - target["x"]
            dy = touch["y"] - target["y"]
            dist = math.hypot(dx, dy)
            row = {
                "calibration_id": trial["calibration_id"],
                "trial_id": trial_id,
                "corner": trial["corner"],
                "target_x": target["x"],
                "target_y": target["y"],
                "touch_x": touch["x"],
                "touch_y": touch["y"],
                "touch_px_x": touch_px.get("x"),
                "touch_px_y": touch_px.get("y"),
                "screen_w": screen_px.get("w"),
                "screen_h": screen_px.get("h"),
                "server_time": datetime.now().astimezone().isoformat(),
            }
            save_calibration_tap(row)
            cal_id = trial["calibration_id"]
            if cal_id in calibration_sessions:
                formatted = _safe_format_calibration_tap(
                    {k: ("" if v is None else str(v)) for k, v in row.items()}
                )
                if formatted is not None:
                    calibration_sessions[cal_id].append(formatted)
            tapped_trials.add((sender_run, trial_id))
        else:
            no_target = {"x": None, "y": None}
            if not trial_id:
                # trial_id 0 = the sender saw no target: save the touch, but there is no error.
                target, object_name, angle, scene = no_target, None, 0.0, {}
                dx = dy = dist = None
            elif trial is None:
                # A trial this server run doesn't know (server restarted, or too old): save the
                # touch with empty target and error columns, and say why in the reply.
                target, object_name, angle, scene = no_target, None, None, {}
                dx = dy = dist = None
                note = (
                    f"trial {trial_id} is unknown to this server run (restarted, or more than "
                    f"{TRIAL_HISTORY_SIZE} trials ago): tap saved without target or error"
                )
            else:
                target = trial["target"]
                object_name = trial["object"]
                angle = trial["angle"]
                scene = trial.get("scene", {})
                dx = touch["x"] - target["x"]
                dy = touch["y"] - target["y"]
                dist = math.hypot(dx, dy)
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
                    "bg": scene.get("bg"),
                    "light_deg": scene.get("light_deg"),
                    "light": scene.get("light"),
                }
            )
            # Only now, after the row is on disk: if saving failed, the same tap can be sent again.
            if trial_id:
                tapped_trials.add((sender_run, trial_id))
        # On the probe screen during a calibration step, the page draws this touch too.
        if screen["mode"] == "probe" and screen["calib"] is not None:
            record_calib_touch(touch)
    error = None if dist is None else {"dx": dx, "dy": dy, "dist": dist}
    reply = {"ok": True, "error": error}
    if is_calibration:
        reply["calibration"] = True
    if note:
        reply["note"] = note
    return jsonify(reply)


def _parse_csv_trial_id(raw: str | None) -> int | None:
    """Parse a trial_id cell from taps.csv, returning None for corrupted rows."""
    if raw is None or raw == "":
        return 0
    try:
        return int(raw)
    except ValueError:
        return None


@app.get("/api/taps")
def taps():
    """Saved taps of trials after ?since=TRIAL_ID (default 0, so trial-0 taps need ?since=-1)."""
    since = request.args.get("since", type=int, default=0)
    with lock:  # never read while /api/next or /api/tap is archiving or appending to the file
        if not TAPS_FILE.exists():
            return jsonify([])
        with TAPS_FILE.open(newline="", encoding="utf-8") as f:
            rows = [
                r
                for r in csv.DictReader(f)
                if (tid := _parse_csv_trial_id(r.get("trial_id"))) is not None and tid > since
            ]
    return jsonify(rows)


@app.get("/api/calibration")
def get_calibration():
    """Corner taps of one 4-corner calibration: ?id=latest (default) or an exact calibration_id."""
    wanted = request.args.get("id") or "latest"
    with lock:
        if wanted == "latest" and calibration_ids:
            cal_id = calibration_ids[-1]
            cached = calibration_sessions.get(cal_id)
            if cached is not None:
                cal_taps = list(cached)
                complete = {t["corner"] for t in cal_taps}.issuperset(range(CALIBRATION_CORNERS))
                return jsonify({"calibration_id": cal_id, "complete": complete, "taps": cal_taps})
        elif wanted != "latest" and wanted in calibration_sessions:
            cal_taps = list(calibration_sessions[wanted])
            complete = {t["corner"] for t in cal_taps}.issuperset(range(CALIBRATION_CORNERS))
            return jsonify({"calibration_id": wanted, "complete": complete, "taps": cal_taps})
        known_in_mem = wanted != "latest" and wanted in calibration_ids

    # Disk fallback (after restart, evicted from memory, or unknown ID): never hold `lock`.
    rows = read_calibration_rows()
    if wanted == "latest":
        file_ids = [r["calibration_id"] for r in rows if r.get("calibration_id")]
        if not file_ids:
            return jsonify({"calibration_id": None, "complete": False, "taps": []})
        cal_id = file_ids[-1]
    else:
        cal_id = wanted
        known_on_disk = any(r.get("calibration_id") == cal_id for r in rows)
        if not (known_in_mem or known_on_disk):
            return jsonify({"ok": False, "message": f"unknown calibration {cal_id!r}"}), 404
    cal_taps = [
        formatted
        for r in rows
        if r.get("calibration_id") == cal_id
        and (formatted := _safe_format_calibration_tap(r)) is not None
    ]
    complete = {t["corner"] for t in cal_taps}.issuperset(range(CALIBRATION_CORNERS))
    return jsonify({"calibration_id": cal_id, "complete": complete, "taps": cal_taps})


def screen_state() -> dict:
    """GET /api/screen's reply (call while holding `lock`)."""
    state = {**screen, "modes": list(SCREEN_MODES)}
    if screen["calib"] is not None:
        # A copy (the reply must not share lists with the live state), plus the pixel pitch so the
        # page can say how far a touch landed from the marker in mm (None if TABLET_PPI is bad).
        try:
            mm_per_px = round(tablet_mm_per_px(), 6)
        except ValueError:
            mm_per_px = None
        calib = screen["calib"]
        state["calib"] = {**calib, "points": [dict(p) for p in calib["points"]]}
        state["calib"]["mm_per_px"] = mm_per_px
    return state


def _calib_count(name: str, value: object, high: int) -> int:
    """A whole number from 1 to `high` (no booleans, no 2.0), or raise ValueError."""
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= high:
        raise ValueError(f"calib.{name} {value!r} must be a whole number from 1 to {high}")
    return value


def _calib_fraction(name: str, value: object) -> float:
    """A normalised coordinate: a real number from 0 to 1, or raise ValueError."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} {value!r} must be a number from 0 to 1")
    return round(parse_number(name, value, 0.0, 1.0), 5)


def _calib_point(name: str, raw: object) -> dict:
    """{"x": 0..1, "y": 0..1} exactly, or raise ValueError."""
    if not isinstance(raw, dict) or set(raw) != {"x", "y"}:
        raise ValueError(f'{name} must be {{"x": 0..1, "y": 0..1}}')
    return {k: _calib_fraction(f"{name}.{k}", raw[k]) for k in "xy"}


def parse_calib(raw: object) -> dict | None:
    """Check a POST /api/screen "calib" object strictly; None (null) means "no calibration info".

    {"kind": "height" | "corners", "step": 2, "steps": 5,
     "targets": [{"x": 0.5, "y": 0.5}, ...], "approx": false, "marker": {"x": 0.28, "y": 0.88},
     "title": "...", "label": "...", "hint": "..."}; everything after "steps" is optional.
    `targets` is the whole plan (one spot per step, at most CALIB_MAX_TARGETS); `marker` (the spot
    of this step) defaults to targets[step - 1]. Raises ValueError with a message for anything else.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("calib must be a JSON object or null")
    unknown = set(raw) - CALIB_KEYS
    if unknown:
        raise ValueError(f"unknown calib field(s) {sorted(unknown)}; known: {sorted(CALIB_KEYS)}")
    if raw.get("kind") not in CALIB_KINDS:
        raise ValueError(f"calib.kind {raw.get('kind')!r} must be one of {list(CALIB_KINDS)}")
    steps = _calib_count("steps", raw.get("steps"), CALIB_MAX_STEPS)
    calib: dict = {
        "kind": raw["kind"],
        "step": _calib_count("step", raw.get("step"), steps),
        "steps": steps,
        "targets": None,
        "approx": False,
        "marker": None,
    }
    targets = raw.get("targets")
    if targets is not None:
        if not isinstance(targets, list) or len(targets) != steps or steps > CALIB_MAX_TARGETS:
            raise ValueError(
                f"calib.targets must be a list of one {{x, y}} per step (steps = {steps}, at most "
                f"{CALIB_MAX_TARGETS}) or null"
            )
        calib["targets"] = [_calib_point(f"calib.targets[{i}]", t) for i, t in enumerate(targets)]
        calib["marker"] = calib["targets"][calib["step"] - 1]
    approx = raw.get("approx", False)
    if not isinstance(approx, bool):
        raise ValueError("calib.approx must be true or false")
    calib["approx"] = approx
    if raw.get("marker") is not None:
        calib["marker"] = _calib_point("calib.marker", raw["marker"])
    for key, limit in CALIB_TEXT_LIMITS.items():
        text = raw.get(key)
        if text is not None:
            if not isinstance(text, str):
                raise ValueError(f"calib.{key} must be text or null")
            text = text.strip()
            if len(text) > limit or not text.isprintable():
                raise ValueError(f"calib.{key} must be plain text of at most {limit} characters")
        calib[key] = text or None
    return calib


def set_calib(new: dict | None, keep_points: bool) -> None:
    """Show calibration step `new` (None: none). Call while holding `lock`.

    With `keep_points`, the touches already drawn stay when `new` is a later (or the same) step of
    the same calibration (same kind, number of steps and targets); anything else starts afresh.
    """
    old = screen["calib"]
    if new is None:
        screen["calib"] = None
    else:
        same = (
            keep_points
            and old is not None
            and (old["kind"], old["steps"], old["targets"])
            == (new["kind"], new["steps"], new["targets"])
            and new["step"] >= old["step"]
        )
        screen["calib"] = {**new, "points": old["points"] if same else []}
    screen["calib_version"] += 1


def record_calib_touch(touch: object) -> None:
    """Remember a touch on the probe screen for the step shown now (the latest touch per step).
    Call while holding `lock`. A touch without a clean 0..1 position is not drawn."""
    calib = screen["calib"]
    try:
        point = {k: _calib_fraction(f"touch.{k}", touch[k]) for k in "xy"}  # type: ignore[index]
    except (ValueError, TypeError, KeyError):
        return
    points = [p for p in calib["points"] if p["step"] != calib["step"]]
    points.append({"step": calib["step"], "marker": calib["marker"], "touch": point})
    calib["points"] = sorted(points, key=lambda p: p["step"])
    screen["calib_version"] += 1


def _parse_optional_positive_query_float(args, key: str) -> float | None:
    """Parse an optional query parameter as a finite float > 0 (or None when omitted)."""
    if key not in args:
        return None
    raw = args.get(key, "")
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{key} {raw!r} must be a finite number > 0") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key} {raw!r} must be a finite number > 0")
    return value


@app.get("/api/screen")
def get_screen():
    """The screen mode. The page polls this ~4x a second with what it shows now:
    ?shown=VERSION&mode=MODE&display=fullscreen&w=CSS_W&h=CSS_H&touch=1 (all optional)."""
    args = request.args
    shown_update: dict | None = None
    if "shown" in args:
        raw_shown = args.get("shown", "")
        try:
            shown_version = int(raw_shown)
        except ValueError:
            return jsonify({"ok": False, "message": f"shown {raw_shown!r} must be an integer"}), 400
        if not -1 <= shown_version <= MAX_TRIAL_ID:
            return (
                jsonify(
                    {"ok": False, "message": f"shown must be an integer in -1..{MAX_TRIAL_ID}"}
                ),
                400,
            )
        shown_mode = args.get("mode")
        if shown_mode is not None and shown_mode not in SCREEN_MODES:
            msg = f"unknown shown mode {shown_mode!r}: use one of {', '.join(SCREEN_MODES)}"
            return jsonify({"ok": False, "message": msg}), 400
        shown_display = args.get("display")
        if shown_display is not None and shown_display not in DISPLAY_MODES:
            msg = f"unknown display {shown_display!r}: use one of {', '.join(DISPLAY_MODES)}"
            return jsonify({"ok": False, "message": msg}), 400
        try:
            w = _parse_optional_positive_query_float(args, "w")
            h = _parse_optional_positive_query_float(args, "h")
        except ValueError as error:
            return jsonify({"ok": False, "message": str(error)}), 400
        shown_update = {
            "version": shown_version,
            "mode": shown_mode,
            "display": shown_display,
            "css_px": [w, h],
            # True when the page says it sends touches in the mode it shows ("app", "probe").
            # An old page that was not reloaded does not say so: then this is False.
            "touch": args.get("touch") == "1",
            "at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        }
    with lock:
        if shown_update is not None:
            screen["shown"] = shown_update
        return jsonify(screen_state())


@app.post("/api/screen")
def set_screen():
    """Switch what the tablet shows: body {"mode": ...} for one of SCREEN_MODES.

    "probe" may also carry {"calib": {...}} (the calibration step to show). A body with only
    "calib" (no "mode") updates the step on the probe screen without a screen switch.
    """
    try:
        body = parse_json_object("screen")
    except ValueError as error:
        return jsonify({"ok": False, "message": str(error)}), 400
    mode = body.get("mode")
    calib_only = mode is None and "calib" in body
    if not calib_only and mode not in SCREEN_MODES:
        message = f"unknown screen mode {mode!r}: use one of {', '.join(SCREEN_MODES)}"
        return jsonify({"ok": False, "message": message}), 400
    try:
        calib = parse_calib(body.get("calib"))
    except ValueError as error:
        return jsonify({"ok": False, "message": str(error)}), 400
    if calib is not None and mode not in (None, "probe"):
        message = f"calib is only shown on the probe screen, not with mode {mode!r}"
        return jsonify({"ok": False, "message": message}), 400
    with lock:
        if calib_only:
            if screen["mode"] != "probe":
                # Nothing shows it: say so, change nothing (arm scripts call this without checking).
                message = f"screen mode is {screen['mode']!r}, not 'probe': calib not shown"
                return jsonify({"ok": True, "ignored": True, "message": message, **screen_state()})
            set_calib(calib, keep_points=True)
        else:
            screen.update(
                mode=mode,
                version=screen["version"] + 1,
                changed_at=datetime.now().astimezone().isoformat(timespec="milliseconds"),
            )
            # A screen switch starts a fresh picture: no calibration info unless it came with it.
            set_calib(calib, keep_points=False)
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
    cached = latency_markers
    if cached is None:
        with latency_markers_lock:
            cached = latency_markers
            if cached is None:
                from benelux_hack.latency import DICTIONARY, N_IDS, SLOT_MS, marker_bits

                try:
                    bits = marker_bits(DICTIONARY)
                except (ImportError, RuntimeError, ValueError) as error:
                    return jsonify({"ok": False, "message": f"needs OpenCV: {error}"}), 500
                cached = {"slot_ms": SLOT_MS, "n": N_IDS, "bits": bits}
                latency_markers = cached
    return jsonify(cached)


def default_port() -> int:
    """Validated APP_PORT from env/.env (1..65535), else DEFAULT_PORT (5000)."""
    raw = config.get("APP_PORT")
    if raw is None:
        return DEFAULT_PORT
    try:
        port = int(raw)
    except ValueError:
        raise SystemExit(f"APP_PORT must be a number, got {raw!r}") from None
    if not (1 <= port <= 65535):
        raise SystemExit(f"APP_PORT must be between 1 and 65535, got {port}")
    return port


if __name__ == "__main__":
    port = default_port()
    # 0.0.0.0 lets the tablet on the same Wi-Fi reach the laptop.
    app.run(host="0.0.0.0", port=port, debug=False)

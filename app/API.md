# Task B contract: tablet test app

**This file is the single source of truth** for how the page (`app/static/index.html`) and the
server (`app/server.py`) talk. If you change an endpoint, a field or a unit, change this file in the
same PR and tell the other person.

## Coordinates

- All target and touch positions are **normalised screen coordinates**: `x` and `y` from `0.0` to
  `1.0`, measured from the **top-left** corner of the tablet screen. `x` goes right, `y` goes down.
- The page shows each photo stretched to fill the whole screen (`object-fit: fill`), so a grab point
  in the photo and a point on the screen are the same thing.
- Pixels are only sent for debugging (`touch_px`, `screen_px`). Millimetres are Task A/C's job.

## Flow

1. Someone calls `POST /api/next` (C's robot loop, or the page itself in "finger mode").
   Finger mode is **off** by default, so the robot loop is the only caller. Turn it on with the
   checkbox or by opening `/?finger=1`.
2. The page polls `GET /api/current` about 3 times a second and redraws when `trial_id` changes.
3. When the screen is touched, the page sends `POST /api/tap`.
4. A and C read results with `GET /api/taps` or straight from `results/taps.csv`.

## Endpoints (server on the laptop, port 5000 by default)

### `GET /`
Serves `app/static/index.html`. Open `http://LAPTOP-IP:5000/` on the tablet.

### `GET /api/current`
The trial being shown now. The page adds its screen size in pixels: `GET /api/current?w=1280&h=800`
(the server needs the screen shape to turn the grab point, see "Rotation" below).
```json
{"trial_id": 3, "object": "mug", "image": "/static/images/mug.svg", "target": {"x": 0.42, "y": 0.61}, "angle": 35.5, "aspect": 1.6}
```
`image` may be `null` (no photo yet): the page then shows the object name instead.
Before the first `POST /api/next`, `trial_id` is `0` and `target` is `null`.

### `POST /api/next`
Starts a new trial: picks an object from `app/objects.json` and returns it in the same shape as
`GET /api/current`. Optional body `{"object": "mug"}` to choose one, and `{"angle": 30}` to
choose the rotation instead of a random one (a number of degrees; anything else is HTTP 400).

### Rotation
The page turns the photo **clockwise by `angle` degrees around the screen centre** (CSS
`rotate`). The server turns the grab point the same way, so `target` is always where the grab point
is on screen now. The angle is random between `-APP_MAX_ANGLE` and `+APP_MAX_ANGLE` (`.env`,
default 180; set `APP_MAX_ANGLE=0` to turn rotation off; a value that is not a number >= 0 makes
`POST /api/next` answer HTTP 500 with a message). It is `0` when the object has no photo or
before the page has sent its screen size.

`aspect` is the screen width / height the target was turned for (`null` when `angle` is 0). If the
page's screen later has another shape (reloaded, resized, address bar shown), the page squeezes the
turned photo so its grab point still sits on `target`. `target` never changes during a trial, so
the robot loop and the page always agree on it.

### `POST /api/tap`
Sent by the page on every touch.
```json
{
  "trial_id": 3,
  "touch": {"x": 0.44, "y": 0.60},
  "touch_px": {"x": 563, "y": 480},
  "screen_px": {"w": 1280, "h": 800},
  "client_time_ms": 1764763200123
}
```
Reply:
```json
{"ok": true, "error": {"dx": 0.02, "dy": -0.01, "dist": 0.0224}}
```
`error` = touch minus target, in normalised units. A tap with an old `trial_id` is still saved.
A tap sent with `trial_id` 0 (the sender saw no target) is saved with empty target and error
columns, and `error` is `null`, even if a trial has started since.
**One tap per trial:** a second tap with the same `trial_id` (not 0) is not saved; the reply is
HTTP 409 `{"ok": false, "message": "..."}`. The page also ignores touches until the next target.

### `GET /api/taps`
Saved taps as a JSON list, newest last. `?since=TRIAL_ID` returns only later trials (default `0`).
Trial-0 taps (no target, empty `dx`/`dy`/`dist`) are left out unless you ask for `?since=-1`.

## `results/taps.csv` (gitignored)

One row per tap, columns in this order:

`trial_id, object, target_x, target_y, touch_x, touch_y, dx, dy, dist, touch_px_x, touch_px_y, screen_w, screen_h, server_time, angle_deg`

`angle_deg` is the photo rotation of that trial. If `taps.csv` has other columns (written by an
older server), the server renames it to `taps-old-<date>-<time>.csv` and starts a new file. `server_time` is ISO 8601 with time zone. Coordinates are normalised as above.

## `app/objects.json`

```json
[{"object": "mug", "image": "mug.svg", "grab": {"x": 0.625, "y": 0.5}}]
```
`image` is a file name inside `app/static/images/` (or `null`). `grab` is normalised and is the
grab point **before** rotation. Pictures are top-down views, 16:10, object near the middle.

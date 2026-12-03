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
The trial being shown now.
```json
{"trial_id": 3, "object": "mug", "image": "/static/images/mug.jpg", "target": {"x": 0.42, "y": 0.61}}
```
`image` may be `null` (no photo yet): the page then shows the object name instead.
Before the first `POST /api/next`, `trial_id` is `0` and `target` is `null`.

### `POST /api/next`
Starts a new trial: picks an object from `app/objects.json` and returns it in the same shape as
`GET /api/current`. Optional body `{"object": "mug"}` to choose one.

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

`trial_id, object, target_x, target_y, touch_x, touch_y, dx, dy, dist, touch_px_x, touch_px_y, screen_w, screen_h, server_time`

`server_time` is ISO 8601 with time zone. Coordinates are normalised as above.

## `app/objects.json`

```json
[{"object": "mug", "image": "mug.jpg", "grab": {"x": 0.5, "y": 0.4}}]
```
`image` is a file name inside `app/static/images/` (or `null`). `grab` is normalised.

# Task B contract: tablet test app

**This file is the single source of truth** for how the page (`app/static/index.html`) and the
server (`app/server.py`) talk. If you change an endpoint, a field or a unit, change this file in the
same PR and tell the other person.

## Coordinates

- All target and touch positions are **normalised screen coordinates**: `x` and `y` from `0.0` to
  `1.0`, measured from the **top-left** corner of the tablet screen. `x` goes right, `y` goes down.
- The page shows each 16:10 photo fitted uniformly (`object-fit: contain`), so objects keep their
  true proportions on every tablet (portrait or landscape) and circles never stretch into ovals.
  The server maps the photo's grab point to the same uniform fit and rotation.
- Pixels are only sent for debugging (`touch_px`, `screen_px`). Millimetres are Task A/C's job.
- "Screen" means the page's **viewport** (`innerWidth` x `innerHeight` CSS px). It changes when
  Safari's address bar shows or hides, so run the page **full screen**, like the calibration board
  page (`scripts/board_server.py`): see "Full screen" below.

## Full screen

- The **first tap** on the page only asks for full screen (`requestFullscreen`, or
  `webkitRequestFullscreen` on Safari). It is **not** sent as a trial tap. Every later tap is sent,
  even if full screen was refused or left. Opened from the iPad home screen (the page has
  `<meta name="apple-mobile-web-app-capable" content="yes">`) there is no address bar, and the
  first tap is sent like any other.
- So: before a robot run, tap the page once with a finger. Otherwise the robot's first tap is
  used up going full screen and the loop waits for a tap that never comes.
- A small grey line in the bottom-right corner shows the viewport in CSS px, `devicePixelRatio`
  and `fullscreen` / `standalone` / `NOT full screen`. It must match what the calibration board
  page reported for the same tablet, or camera-located targets will be offset.

## Flow

1. Someone calls `POST /api/next` (C's robot loop, or the page itself in "finger mode").
   Finger mode is **off** by default, so the robot loop is the only caller. Turn it on with the
   checkbox or by opening `/?finger=1`.
2. The page polls `GET /api/current` about 3 times a second and redraws when `trial_id` or `run_id` changes.
3. When the screen is touched, the page sends `POST /api/tap`.
4. A and C read results with `GET /api/taps` or straight from `results/taps.csv`.

## Endpoints (server on the laptop, port 5000 by default)

### `GET /`
Serves `app/static/index.html` (with `app/static/screen.js`). Open `http://LAPTOP-IP:5000/` on the
tablet: it is the only URL the tablet needs (see "Screen mode" below).

### `GET /api/current`
The trial being shown now. The page adds its screen size in pixels: `GET /api/current?w=1280&h=800`
(the server needs the screen shape to turn the grab point, see "Rotation" below).
```json
{"trial_id": 3, "object": "mug", "image": "/static/images/mug.svg", "target": {"x": 0.42, "y": 0.61}, "angle": 35.5, "aspect": 1.6, "run_id": "2026-12-03T15:02:11+01:00",
 "scene": {"bg": "wood", "light_deg": 120.5, "light": 0.74}, "style": "objects", "calibration": false}
```
In the default `plain` style (see "Style" below) it looks like
`{"trial_id": 4, "object": "target", "image": null, "target": {"x": 0.31, "y": 0.66}, "angle": 0, ..., "scene": {"bg": "black", "light_deg": 0, "light": 0}, "style": "plain", "calibration": false}`.
In the `objects` style `image` may be `null` (no photo yet): the page then shows the object name instead.
Before the first `POST /api/next`, `trial_id` is `0` and `target` is `null`. Normal trials return
`"calibration": false` and no `corner` or `calibration_id`; calibration trials set
`"calibration": true` and include `corner` and `calibration_id` (see "Calibration mode" below).

`run_id` is when this server started (ISO 8601 text). `trial_id` starts again at 1 when the
server restarts, so compare `run_id` too: a new `run_id` means a restart (the page redraws, the
robot loop should ignore rows of other runs). Treat it as an opaque string.

### `POST /api/next`
Starts a new trial and returns it in the same shape as `GET /api/current`. What it picks depends
on the **style** (below): in the default `plain` style a random spot for the white ring; in the
`objects` style a random object from `app/objects.json` (never repeating the same object twice in
a row when picking randomly). Optional body `{"style": "objects"}` to choose the style for this
trial only (anything other than `plain` / `objects` is HTTP 400). In the `objects` style also
`{"object": "mug"}` to choose one, and `{"angle": 30}` to choose the rotation instead of a random
one (a number of degrees; anything else is HTTP 400). In the `plain` style `object` and `angle`
are ignored, in the body as in the settings: to choose an object, send `{"style": "objects"}`
with it (`AppClient.next_trial("mug")` does).
Pass `{"calibration": true, "corner": 0..3}` (optional `"inset"`) for 4-corner calibration
instead of a normal trial (see "Calibration mode" below); calibration trials ignore the style.

### Style: `plain` (default) or `objects`
Every trial has a `style` field (also in `GET /api/current`, `"plain"` before the first trial):

- **`plain`** (the default): the tap app looks like the calibration (probe) screen. Focus is
  purely on tapping:
  - Pure black page (`#000`), no picture, no background texture, no light, **no text** (the
    status and viewport lines are hidden; the finger-mode / ⚙ corner is invisible, opacity 0, but can
    still be tapped in the bottom-right corner, or open `/?finger=1`). The html canvas is black too, so nothing outside the viewport shows colour.
  - The target, in white, centred exactly on `target`: a bold ring of **14 mm outer diameter,
    1.5 mm thick** (middle of the stroke at r = 6.25 mm = 32.48 CSS px, stroke 7.80 CSS px), a thin
    inner ring at r = 3.5 mm (18.19 CSS px), and a fine crosshair (0.35 mm = 1.82 CSS px lines)
    from 1.5 mm to 10 mm from the centre, so the **centre is open (3 mm across)** and the stylus
    point is the exact ring centre. Bold enough for a webcam ~0.5 m away (~0.7 mm per camera
    pixel). Sizes use this iPad's real size: 1180 CSS px across 227.06 mm (`CSS_PX_PER_MM` in
    `index.html`). The camera target finder (`src/benelux_hack/camera_target.py`) looks for the
    centre of this white ring.
  - Touches: a solid red dot (`#ff2b2b`, 9 CSS px) where the touch landed, as on the probe screen.
    The current trial's dot is full red; the dots of the previous 10 trials stay, fading (opacity
    0.50 down to 0.14); older ones go. A page reload clears them.
  - The trial: `object` is `"target"`, `image` is `null`, `angle` is `0`, and `scene` is always
    `{"bg": "black", "light_deg": 0, "light": 0}`. The `object`, `angle`, `bg` and `light`
    settings and body fields are not used.
  - Where the target goes: uniformly at random inside a **30 mm border** of the 227.06 x 145.28 mm
    screen (`PLAIN_INSET_MM`), i.e. `x` from 0.132 to 0.868 and `y` from 0.207 to 0.793, and at
    least **25 mm** (`PLAIN_MIN_MOVE_MM`) from the previous target so each move is easy to see.
    That distance is in mm: 227.06 mm across, and the height from the page's reported shape
    (`aspect`), or 145.28 mm before the page has reported it.
- **`objects`**: the old look: the object photo turned by a random angle on a random background
  with a green target ring (everything under "Scene" and "Rotation" below).

Choose it like the other settings: `POST /api/settings {"style": "objects"}` (`null` or `""` sets
it back to `plain`), `/?style=objects` in the page address, or per trial in the `POST /api/next`
body. `/?random=1` and the panel's "All random" do not change the style. A page that gets no
`style` (older server) draws `plain` when `image` is `null`.
Taps, scoring, `GET /api/taps` and the `taps.csv` columns are the same in both styles.

### Scene: background and light
Every trial also has a `scene`, so the arm can be tested on different looks and shadows (only the
`objects` style draws it; the `plain` style's scene is always black, no light):
```json
"scene": {"bg": "wood", "light_deg": 120.5, "light": 0.74}
```
- `bg`: the table top the page draws behind the object. One of `plain`, `white`, `black`, `green`,
  `wood`, `metal`, `cloth`, `concrete` (CSS in `index.html`, list in `BACKGROUNDS` in `server.py`).
- `light_deg`: where the light comes from, clockwise from the top of the screen (0 = top,
  90 = right, 180 = bottom, 270 = left), 0 to 360. The shadow falls on the opposite side.
- `light`: light strength, 0 (dim, soft shadow) to 1 (bright, dark sharp shadow).

The server picks a random scene for every `POST /api/next`. Set `APP_RANDOM_SCENE=0` in `.env`
for a fixed scene (`plain`, light from 315°, strength 0.6). The `POST /api/next` body can choose
any part: `{"bg": "metal", "light_deg": 90, "light": 1}`. A bad value answers HTTP 400 with a
message. The target is never moved by the scene: only the look changes.

### `GET /api/settings` and `POST /api/settings`: manual or random
Settings say what every new trial uses. `null` (or `""`) means **random**; a value means **fixed**.
```json
{"settings": {"object": "mug", "bg": "wood", "light_deg": null, "light": 0.8, "angle": 0, "style": "plain"},
 "objects": ["mug", "pen", "screw", "spoon", "key"], "backgrounds": ["plain", "white", "..."],
 "styles": ["plain", "objects"]}
```
`style` is never random: it is `"plain"` (default) or `"objects"` (see "Style" above).
`POST` changes only the settings it names, e.g. `{"bg": "wood"}`, or `{"bg": null}` to make it
random again; it answers like `GET`. A bad name or value answers HTTP 400 and changes nothing.
They live on the server (reset when it restarts) and every `POST /api/next` uses them, so the robot
loop needs no change. A value in the `POST /api/next` body still wins over the settings.

On the page: the ⚙ button opens a panel to set them. In the address: `/?bg=wood&object=mug&light=0.8`
sets those (others stay as it is); `/?random=1` puts everything back to random.

### Rotation
The page turns the photo **clockwise by `angle` degrees around the screen centre** (CSS
`rotate`). The server turns the grab point the same way, so `target` is always where the grab point
is on screen now. The angle is random between `-APP_MAX_ANGLE` and `+APP_MAX_ANGLE` (`.env`,
default 180; set `APP_MAX_ANGLE=0` to turn rotation off; a value that is not a number >= 0 makes
`POST /api/next` answer HTTP 500 with a message). It is `0` when the object has no photo or
before the page has sent its screen size.

`aspect` is the screen width / height the target was computed for (`null` before the page has sent
its screen size). If the page's screen later has another shape (reloaded, resized, address bar
shown), the page scales the photo around the turn so its grab point still sits on `target`. When a
trial starts before the page has sent its screen size (`aspect` is `null` and `angle` is `0`), the
page shifts the uniformly-fitted photo without stretching it so its grab point still sits on
`target`. `target` never changes during a trial, so the robot loop and the page always agree on it.

### `POST /api/tap`
Sent by the page on every touch.
```json
{
  "trial_id": 3,
  "run_id": "2026-12-03T15:02:11+01:00",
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
`error` = touch minus target, in normalised units, against **the target of the tap's own
trial** (`trial_id`), not the one shown now: a late tap for trial 3 that arrives after trial 4
started is still scored against trial 3's target, object and angle. The server remembers the last
1000 trials for this.
A tap sent with `trial_id` 0 (the sender saw no target) is saved with empty target and error
columns, and `error` is `null`, even if a trial has started since.
A tap for a trial the server doesn't know (it restarted, the trial is more than 1000 trials old,
or the optional `run_id` is not this server's) is saved with empty `object`, target, error and
`angle_deg` columns; the reply has `error: null` and a `note` saying why:
```json
{"ok": true, "error": null, "note": "trial 7 is unknown to this server run (...): tap saved without target or error"}
```
`run_id` in the tap is optional (the robot loop's simulated tapper doesn't send it); the page
sends the `run_id` of the trial it tapped.
**One tap per trial:** a second tap with the same `trial_id` (not 0) and `run_id` is not saved; the
reply is HTTP 409 `{"ok": false, "message": "..."}` (an omitted `run_id` counts as this server's).
The page also ignores touches until the next target.

**Calibration trials:** if `trial_id` is a calibration trial (started with
`POST /api/next {"calibration": true, "corner": k}`), the tap is written to
`results/calibration.csv` and **not** to `results/taps.csv`, and the reply adds
`"calibration": true` (see "Calibration mode" below).

**Not in app or probe mode:** while the screen mode (below) is `board`, `latency`, `blank` or
`centre`, every tap is refused with HTTP 423
`{"ok": false, "ignored": true, "screen": "board", "message": "..."}`
and nothing is saved or marked as tapped (the page doesn't send them either). In `probe` mode
taps are saved exactly as in `app` mode (same trial, same one-tap-per-trial rule, same CSV row).

### `GET /api/taps`
Saved taps as a JSON list, newest last. `?since=TRIAL_ID` returns only later trials (default `0`).
Trial-0 taps (no target, empty `dx`/`dy`/`dist`) are left out unless you ask for `?since=-1`.
Never returns calibration taps (use `GET /api/calibration`).

## Screen mode: one URL for everything on the tablet

The tablet opens `http://LAPTOP-IP:5000/` **once** and is tapped once for full screen. After that,
scripts switch what that same page shows, without a reload (so full screen is kept):

| mode | the page shows | taps |
|---|---|---|
| `app` (default) | the tap app above (by default the `plain` style: white ring on black) | sent as trial taps |
| `board` | the ChArUco calibration board, pixel-exact (like `scripts/board_server.py`) | ignored; a tap toggles the info line |
| `latency` | the clock marker synced to the laptop (like `scripts/latency_page.py`) | ignored |
| `blank` | black | ignored |
| `centre` | white canvas with subtle 1 px crosshairs at 50%/50% and a red centre dot (alignment) | ignored |
| `probe` | pure black, no text; touches drawn as red dots; with "Calibration steps" below also the white calibration targets; it never changes per probe pass | sent as trial taps, like `app` |

**`probe` mode** is for the calibrations: the glass-height probe (`scripts/tablet_probe.py`) and
the 4-corner screen calibration (`scripts/run_tap_bench.py --calibrate`), where the tablet is
only a contact sensor. The trials go on underneath as in `app` mode (`POST /api/next` per probe
pass, one tap per trial, `GET /api/taps`), but the page keeps showing the same screen: no object
picture, no background change, no green target ring. The scripts switch to it when they start and
back to `app` when they end (also on an abort or Ctrl+C). If the server or the page on the tablet
is older and does not know `probe`, the scripts stay on `app`.

### Calibration steps on the probe screen

While a calibration runs, the probe screen shows only its targets, on pure black with no text at
all: every target of the plan from the start, as thin white concentric rings with a fine
crosshair (upcoming: faint, ~38% white; active: full white, a little thicker, slowly breathing;
done: 60% white), and every touch of this calibration as a solid red dot (`#ff2b2b`, 9 CSS px),
kept until the calibration ends. No numbers, offsets, labels or grid. The scripts send the step
before each spot; the page draws each touch that lands while a step is shown. It changes only
then, never per probe pass. Without step info the probe screen is plain black (the page's own red
touch dots are still drawn and stay until the screen changes).

The calibration is a `calib` object (all positions normalised like everywhere else):

```json
{"kind": "corners", "step": 2, "steps": 4,
 "targets": [{"x": 0.042, "y": 0.061}, {"x": 0.958, "y": 0.061},
             {"x": 0.958, "y": 0.939}, {"x": 0.042, "y": 0.939}],
 "approx": false, "marker": {"x": 0.958, "y": 0.061},
 "title": null, "label": null, "hint": null}
```

- `kind`: `height` or `corners`. `step`: 1 to `steps`; `steps`: 1 to 20 (whole numbers).
- `targets` (optional, else `null`): the whole plan, exactly one `{x, y}` per step, at most 10.
- `approx` (optional, default `false`): the targets are only roughly placed (no trusted
  arm-to-screen map). Kept for scripts and logs; the page shows no text.
- `marker` (optional): this step's spot; defaults to `targets[step - 1]`, `null` without a plan.
- `title`, `label`, `hint` (optional): short plain-text notes (at most 60, 60 and 140
  characters; empty means none). Accepted and returned, but the page currently shows no text.
- Anything else (unknown field, wrong type, out of range, NaN, a boolean for a number) is
  HTTP 400 and changes nothing.

Ways to send it (`POST /api/screen`):

- `{"mode": "probe", "calib": {...}}`: switch to the probe screen showing that step. `calib` with
  any other mode is HTTP 400.
- `{"calib": {...}}` (no `mode`): only the step changes. `version` stays (no screen switch, nothing
  to re-confirm); `calib_version` goes up. On any screen other than `probe` it changes nothing and
  answers `{"ok": true, "ignored": true, "message": "...", ...}`, so arm scripts can always send
  it. `{"calib": null}` clears it.
- `{"mode": ...}` alone (any mode, also `probe` again) clears `calib`: a fresh screen.

`GET /api/screen` then has `calib` (or `null`) with two more fields, and `calib_version`:

```json
{"mode": "probe", "version": 5, "calib_version": 9,
 "calib": {"kind": "corners", "step": 2, "steps": 4, "targets": [...], "approx": false,
           "marker": {"x": 0.958, "y": 0.061}, "title": null, "label": null, "hint": null,
           "mm_per_px": 0.09621,
           "points": [{"step": 1, "marker": {"x": 0.042, "y": 0.061},
                       "touch": {"x": 0.045, "y": 0.058}}]}, "...": "..."}
```

- `points`: the touches of this calibration so far, the latest touch per step, with the spot it
  was aimed at. A touch saved by `POST /api/tap` while the probe screen shows a step is added for
  that step (it is still saved in `taps.csv` as usual). The points stay while later steps of the
  same calibration (same `kind`, `steps` and `targets`) are sent; a step lower than the last one,
  another plan or any screen switch starts with none.
- `mm_per_px`: millimetres per **physical** pixel from `TABLET_PPI` (`null` if it is not a valid
  number); the page only uses it for its optional 10 mm grid, which is off by default.
- `calib_version` goes up whenever `calib` or its points change; the page redraws the targets then.
  A page loaded before this existed ignores both fields and shows the plain probe screen.

From Python: `benelux_hack.screen.show_calibration_step("corners", 2, 4, targets=[...])`. It
never raises (a warning at most, once per server), so a screen problem can never stop the arm.

The page polls `GET /api/screen` 4 times a second and draws the mode whenever `version` changes.
The board, clock, blank, centre and probe views live in `app/static/screen.js`, as a
layer over the app. The 4-corner calibration mode runs inside `app` mode (see
"Calibration mode" below) so taps are accepted as usual; `probe` mode records taps the
same way, so the tap bench runs it under the calm probe screen, which then draws the 4
corner targets itself (`calib`, below).
Switch from the laptop with `python scripts/ipad_screen.py board` (or `app`, `latency`, `blank`,
`centre`, `probe`) or from Python with `benelux_hack.screen.set_screen("board")`.

### Camera corner markers: `/?markers=1` (page only, off by default)
Open the page as `/?markers=1` (it combines with the other address settings, e.g.
`/?finger=1&markers=1`) to draw four ArUco markers (`DICT_4X4_50`, ids 0..3 = top-left,
top-right, bottom-right, bottom-left), each 20% of the viewport's short side, in the screen
corners, so one camera can find the screen (`docs/CAMERA.md`, `benelux_hack.screen_camera`). Without
it, or with any other value, the page draws none. It is a page setting only: no endpoint, field or
tap changes, the server never sees it, and the screen modes other than `app` cover the markers.
The images are `app/static/markers/m0..m3.png`, generated by `scripts/make_markers.py` (gitignored).

### `GET /api/screen`
```json
{"mode": "board", "version": 3, "changed_at": "2026-12-03T15:38:20.310+01:00",
 "modes": ["app", "board", "latency", "blank", "centre", "probe"],
 "shown": {"version": 3, "mode": "board", "display": "fullscreen", "css_px": [1180, 820],
           "touch": false, "at": "..."},
 "calib": null, "calib_version": 0}
```
The page adds what it shows now: `?shown=VERSION&mode=MODE&display=fullscreen&w=CSS_W&h=CSS_H&touch=1`;
the server keeps the latest as `shown` (`null` until a page polls), so a script can check the
tablet really switched (`shown.version >= version`). The page updates `shown` only once the new
view is ready (board image loaded or first clock marker drawn). `display` is `fullscreen`,
`standalone` or `browser` as in "Full screen" above. `touch` is `true` when the page says it sends
touches as trial taps in the mode it shows (`touch=1`: `app` and `probe`), else `false`. A page
loaded before `probe` mode existed sends no `touch`, so it reads `false`: the probe script uses
this to tell that the tablet must be reloaded before the probe screen can be trusted.

### `POST /api/screen`
Body `{"mode": "board"}` (the probe screen may also carry `calib`, or `calib` comes alone: see
"Calibration steps on the probe screen"). Reply: `{"ok": true, ...}` plus the `GET /api/screen` fields.
`version` goes up by one on every POST, even for the same mode (e.g. to redraw the board). An
unknown mode is HTTP 400 `{"ok": false, "message": "..."}`. The mode is not saved: a server
restart starts in `app`.

### `GET /board.png?w=&h=`
The board image for a viewport of `w` x `h` **physical** pixels (`200..8192` per side, up to
36M pixels total, square >= 10 px), white around a board
centred on it; pixel pitch from `TABLET_PPI` (`.env`, default 264). Header `X-Square-Mm`: the
square size. With `save=1` plus `css_w`, `css_h`, `dpr` and `display` it also writes
`results/board.json` exactly like `scripts/board_server.py` (`screen_px`, `mm_per_px`, `squares`,
`margin_px`, `marker_ratio`, `square_mm`, `css_px`, `device_pixel_ratio`, `display`, `fullscreen`,
`client`, `saved_at`). The page sends `save=1` only after it was tapped (it is the tablet), so a
laptop tab showing the board saves nothing. Needs OpenCV (HTTP 500 with a message without it).

### `GET /time` and `GET /api/latency_markers`
`/time` is the laptop clock, `{"ms": 1796308701048.08}` (ms since the epoch); the clock view syncs
to it over several requests and keeps the one with the shortest round trip.
`/api/latency_markers` is `{"slot_ms": 100, "n": 50, "bits": [...]}`: each id's `DICT_4X4_50`
marker as rows of 0/1 with its border, 1 = white (`src/benelux_hack/latency.py`).

## `results/taps.csv` (gitignored)

One row per tap, columns in this order:

`trial_id, object, target_x, target_y, touch_x, touch_y, dx, dy, dist, touch_px_x, touch_px_y, screen_w, screen_h, server_time, angle_deg, run_id, bg, light_deg, light`

`angle_deg` is the photo rotation of that trial. `run_id` is the tap's server run (the `run_id`
sent with the tap, or this server's `run_id` when omitted; see `GET /api/current`), so rows with
the same `trial_id` from different runs can be told apart. `bg`, `light_deg` and `light` are its
scene (see "Scene" above; empty for trial 0 or unknown trials).
New columns are only ever added at the end. If `taps.csv` has other columns (written by an
older server), the server renames it to `taps-old-<date>-<time>.csv` (before the next trial or tap)
and starts a new file.
`GET /api/taps` returns these rows as they are in the CSV: every value is a string (empty for
"none"). `server_time` is ISO 8601 with time zone. Coordinates are normalised as above.

## `app/objects.json`

```json
[{"object": "mug", "image": "mug.svg", "grab": {"x": 0.625, "y": 0.5}}]
```
`image` is a file name inside `app/static/images/` (or `null`). `grab` is normalised and is the
grab point **before** rotation. Pictures are top-down views, 16:10, object near the middle.

---

## Calibration mode

The setup is reassembled every time, so a 4-corner calibration runs before every run
([docs/SETUP_AND_CALIBRATION.md](../docs/SETUP_AND_CALIBRATION.md)). Calibration mode shows the
4 corner targets one at a time inside `app` screen mode and keeps those taps separate from
`results/taps.csv`.

### Request a corner: `POST /api/next` with `calibration`

```json
{"calibration": true, "corner": 0}
```

- `corner`: `0` top-left, `1` top-right, `2` bottom-right, `3` bottom-left (integer `0..3`;
  anything else is HTTP 400). Passing `corner` or `inset` without `"calibration": true`, or a
  non-boolean `calibration`, is HTTP 400.
- The target is the corner inset by 100 CSS px of the reported viewport (capped at `0.25`), or
  `(0.085, 0.122)` before the page has reported its viewport. On the demo iPad (iPad A16 11-inch,
  landscape, 1180 x 820 CSS px = 2360 x 1640 physical px) that is `x` = 0.085 or 0.915 and `y` =
  0.122 or 0.878, about 19 mm from the edges, which keeps all four corners inside the Dobot's
  workspace box (docs/DOBOT.md) when the iPad is centred 220 mm in front of the base.
  Optional `"inset": {"x": 0.085, "y": 0.122}` (normalised, each in `[0, 0.5)`) overrides it.
- Manual settings from `/api/settings` are ignored for calibration trials.
- It is a normal trial: it takes the next `trial_id`, and the one-tap-per-trial rule applies.
- Reply (and `GET /api/current` while it is shown): the usual shape plus three fields.

```json
{"trial_id": 12, "object": null, "image": null, "target": {"x": 0.085, "y": 0.122},
 "angle": 0.0, "aspect": 1.439, "run_id": "2026-12-03T15:02:11+01:00",
 "scene": {"bg": "plain", "light_deg": 315.0, "light": 0.6},
 "calibration": true, "corner": 0, "calibration_id": "2026-12-03T14:02:11.123Z"}
```

`calibration_id` is a unique UTC ISO 8601 server timestamp (`...Z`, query-string safe without `+`)
created atomically under the server lock when corner 0 is requested; corners 1–3 reuse it
(requesting corners 1–3 before corner 0, or after a normal trial has cleared the active
calibration, answers HTTP 400). Callers may pass `"calibration_id"` on corners 1–3 to pin the
session: if another client replaced or cleared the active session, the server refuses with
HTTP 409 without mutating the active trial.
Normal trials return `"calibration": false` and no `corner` or `calibration_id`.

### What the page shows

- No photo, no light overlay, no table texture: a plain dark screen with a thin white crosshair and
  a small ring centred exactly on `target`, and `"Calibration: corner 1 of 4"` in small text centred
  on the screen (well away from all four corners).
- No error display and no red touch dot. Touches are ignored until the next target, as for normal
  trials.
- Finger testing: with finger mode on, a **"Calibrate"** button appears in the top-right controls
  and walks corners 0–3 itself (one `POST /api/next` after each touch), then goes back to normal
  targets. With finger mode off (the robot), the button is hidden and the page never calls
  `/api/next`.

### What the server stores

- `POST /api/tap` accepts the usual body (the page adds `"calibration": true`, `"calibration_id"`
  and `"corner"` when tapping a calibration target). If `trial_id` is a known calibration trial,
  the tap is written to `results/calibration.csv` and **not** to `results/taps.csv`; the reply
  adds `"calibration": true`. If a late calibration tap arrives after a server restart or after
  `trial_history` eviction, it is ignored (`{"ok": true, "calibration": true, "ignored": true, "error": null, "note": "..."}`)
  so calibration touches are never mixed into `results/taps.csv`.
- `results/calibration.csv` (gitignored), one row per corner tap, columns in this order:
  `calibration_id, trial_id, corner, target_x, target_y, touch_x, touch_y, touch_px_x, touch_px_y, screen_w, screen_h, server_time`.
  If an older file has different columns, it is renamed to `calibration-old-<date>-<time>.csv`
  (including on `GET /api/calibration`).
- `GET /api/taps` never returns calibration taps.
- `GET /api/calibration?id=latest` (default `latest`, or an exact `calibration_id`):
  that calibration's taps, numbers as numbers (not strings), `complete` once all 4 corners (`0..3`)
  are in (HTTP 404 for an unknown explicit `id`; `{"calibration_id": null, "complete": false, "taps": []}`
  for `id=latest` before any calibration exists). Disk fallback uses a bounded tail scan without
  holding the global trial lock:

```json
{"calibration_id": "2026-12-03T14:02:11.123Z", "complete": false,
 "taps": [{"trial_id": 12, "corner": 0, "target": {"x": 0.085, "y": 0.122},
           "touch": {"x": 0.087, "y": 0.119}, "screen_px": {"w": 1180, "h": 820}}]}
```

### How `scripts/run_tap_bench.py --calibrate` uses it

`run_calibration_via_app` / `calibrate_via_app` (`src/benelux_hack/bench_app.py`):

1. For corner `k = 0..3`: `POST /api/next {"calibration": true, "corner": k, "inset": ...}`, command
   `norm_to_mm(guess, target)` (so the arm aims at the crosshair), tap, then poll
   `GET /api/calibration?id=<calibration_id>` until corner `k`'s touch arrives.
2. Check that `screen_px` stays consistent across all 4 corners, then fit
   `TabletFrame.from_taps(touches_px, commands, size_px)`.
3. Keep `calibration_id` and `screen_px` for the run. The run uses only the calibration it just
   made, never an older one, and stops (`AppError`, not retried) if a later tap's `screen_px`
   differs from the calibration's (the viewport changed: recalibrate).

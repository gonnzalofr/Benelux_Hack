# Dobot Magician (tap bench)

Our sub-team runs the [tap bench](PROJECT_PLAN.md) on a **Dobot Magician** with a capacitive stylus
in the pen holder. `src/benelux_hack/dobot.py` gives the bench one call:

```python
from benelux_hack.dobot import DobotArm

with DobotArm.from_config() as arm:  # DOBOT_PORT and DOBOT_TABLET_Z from .env
    arm.tap(220.0, 10.0)  # hover above the point, press, lift back to hover
```

Coordinates are the Dobot's own frame in millimetres: x forward from the base, y to the left, z up.
`arm.pose()` returns `(x, y, z, r)`; `arm.move_to(x, y, z)` makes one straight-line move.

## Setup

1. **USB driver.** The Magician talks over a USB-serial chip: depending on the unit a **WCH CH340**,
   a **WCH CH9102** (ours: VID:PID `1A86:55D4`) or a **Silicon Labs CP210x**. Windows 11 usually
   installs it by itself. If the port does not appear, install WCH's CH343/CH9102 (or CH340)
   driver, or Silicon Labs' CP210x driver for that chip.
2. **Find the port.** Power the arm on, plug in USB, then look in Device Manager > Ports (COM & LPT),
   or run `python -m serial.tools.list_ports -v`. Close DobotStudio first: only one program can
   hold the port.
3. **Library**, inside your Python environment (`conda activate lerobot` or your `.venv`):
   `pip install "pyserial>=3.5"` (already installed with LeRobot, required in a Dobot-only `.venv`),
   then `pip install --no-deps pydobot`. `--no-deps` matters: pydobot
   pins `pyserial==3.4`, LeRobot needs `pyserial>=3.5`, and pydobot works with 3.5.
4. **`.env`:** set `DOBOT_PORT=COMx` (see `.env.example`). The code never guesses a port.
5. **Check it:** `python scripts/dobot_check.py` connects, prints the pose and disconnects.
   Nothing moves.

## First run on a freshly powered arm: home it

After power-on the Magician may not know where it is. Ours reported `x=12.3 y=0.0 z=-11.4` with
joints `j2=-9.4 j3=100.4`: a folded pose, far from the working area. Home it once per power-on,
before measuring the tablet or tapping:

```bash
python scripts/dobot_check.py --home         # prints what will happen; nothing moves
python scripts/dobot_check.py --home --yes   # runs the homing routine and prints the new pose
```

Homing is the firmware's own routine (Dobot protocol `SetHOMECmd`, id 31; pydobot has no method
for it, so `dobot.py` sends that packet itself). The path is **not** checked against our workspace:
lift the stylus, move the tablet out of the way and keep hands clear. Homing in DobotStudio
(the Home button) does the same thing.

The driver never assumes where the arm starts. It refuses to move while the current pose is outside
the workspace box (a straight move from there could cut through the base or the tablet) and tells
you to home the arm or move it by hand into the box.

## Safety defaults

| What | Default | Change it with |
|---|---|---|
| Speeds (real mm/s) | sideways 50, vertical in free air 30, onto the glass 8; going down, the limit falls exponentially to the approach speed over the last ~10 mm above the known glass (all the way down at 8 while no tablet height is set) | `DOBOT_TRAVEL_SPEED`, `DOBOT_Z_SPEED`, `DOBOT_APPROACH_SPEED` in `.env`, or `DobotArm(travel_speed=..., z_speed=..., approach_speed=...)`; the approach speed may not exceed the other two |
| Acceleration | 60 mm/s² | `DOBOT_ACCELERATION`, or `DobotArm(acceleration=...)` |
| Slow-down above the glass | going down, the speed limit is the approach speed within 3 mm (+ the level file's worst residual) of the estimated glass and grows as `approach * exp((h - margin) / decay)` above it, up to the vertical speed; decay 2.5 mm, i.e. it doubles every ~1.7 mm (the height probe keeps its own 5 mm) | `DOBOT_APPROACH_MARGIN_MM` (0..60), `DOBOT_APPROACH_DECAY_MM` (0.5..60), or `DobotArm(approach_margin_mm=..., approach_decay_mm=...)` |
| Approach boost | a small constant added to the whole descent limit: the slow zone and the press go at approach + boost (default 2 mm/s, so 8 -> 10), nothing faster; the height probe keeps 0 | `DOBOT_APPROACH_BOOST` (0..4 mm/s), or `DobotArm(approach_boost=...)` |
| Serial transport | our own framed request/reply (`FastSerial` in `dobot.py`): flush, write, read the checked reply, a few ms per command; a lost read is asked once more, then stops with a DobotError. pydobot's own sleeps 0.1 s before each write and 0.1 s before each read (0.2 s per pose, move or speed, about 2 s of idle arm per tap) | `DOBOT_FAST_SERIAL=0` in `.env` goes back to pydobot's transport exactly as before |
| Blocked arm / lost steps | a polled pose more than 3 mm off the straight path of the move, a move that never arrives, or a start pose outside the box raises `ArmPositionError`: never retried, the run stops and lifts straight up; until `home()` the driver refuses any sideways move. Re-home (`scripts/dobot_check.py --home`) and re-probe the height before tapping again. The Dobot reports where its steppers were told to go, so lost steps that stay on the path cannot be seen | - |
| Speed near the glass | every segment going down is checked before it is sent, independent of the planner: its vertical speed may not exceed `descent_speed` at its end height above the plane, i.e. `approach_speed` in the slow zone; a caller's faster `speed=` is a ValueError | - |
| USB link drops | a dead port (OSError / SerialException, e.g. "Access is denied") raises `LinkLost`; `recover()` (the `--tap-retries` path) and the stop path close it, wait up to 10 s for the port to come back, reopen it as at start (queue cleared, slow speed), then halt and lift straight up. A DobotError is retried at most once until a trial succeeds again. If the port does not come back: "USB link to the Dobot dropped; check the cable/hub" | `--tap-retries 1` or more to retry the trial |
| Fast opt-in | any speed or acceleration above 60 (`SAFE_MAX_SPEED`) is refused | `DOBOT_FAST=1`, or `DobotArm(fast=True)`; 100 is the hard cap either way |
| Workspace box | x 150 to 300, y -150 to 150, z -80 to 150 mm, reach (distance from the base axis) at most 310 mm | `DOBOT_Z_MIN` (allowed `[-140, -20]`, e.g. `-115` when a tall pen holder puts the tablet below `-80`), or `DobotArm(workspace=Workspace(...))` |
| z floor | the tap z (tablet surface minus press depth); `z = 0` while no tablet height is set | `DOBOT_TABLET_Z`, `DOBOT_PRESS_MM`, `DOBOT_Z_MIN` |
| Press depth | 1 mm below the measured surface (max 5) | `DOBOT_PRESS_MM` |
| Hover height | 15 mm above the surface (5 to 60) | `DOBOT_HOVER_MM` |
| Move timeout | 30 s per move, 90 s for homing, then `DobotError` | `move_timeout_s`, `home_timeout_s` |

- Every target, and all three points of a tap, are checked before anything is sent.
- The arm only moves from a pose inside the box. The z floor allows the 1 mm arrival tolerance
  (a tap presses to exactly the floor); the box sides do not.
- `DOBOT_TABLET_Z` must be between `DOBOT_Z_MIN` (default `-80`, allowed `[-140, -20]`) and `0` mm,
  which catches typos such as a lost minus sign. If a tall pen holder or stylus puts the iPad glass
  below `-80` mm (for example `-100.7` mm on our setup), set `DOBOT_Z_MIN=-115` in `.env` so both
  the workspace box and `TabletSetup` allow it while keeping a hard floor.
  A wrong but plausible value can only be caught by eye: see step 5 below.
- Each move waits until the pose arrives within 1 mm, so only one move is ever queued.
- **Stop path:** leaving the `with` block normally, on an error or on Ctrl+C force-stops the move
  in progress and clears the Dobot's command queue, waits until the arm is at rest, lifts the
  stylus straight up to hover height if it is lower, and closes the port (`try/finally`). The lift
  works even if the stylus is pressed in deeper than the floor.
  A session that sent no motion command never lifts: reading the pose with the stylus held on the
  glass leaves it there.
- The pen holder's rotation `r` is kept at whatever it was when the arm connected.
- The Magician has **no emergency-stop button**. Whoever runs it keeps a hand on the power switch
  at the back of the base.

## Measure the tablet height (tap z)

The tap z is never guessed: you measure it on the real setup, after homing. The probe
([below](#level-the-tablet-probe)) does this for you; the steps here are the manual fallback.

1. Lay the tablet flat and fix it (tape), inside the workspace box.
2. Hold the **unlock button** on the forearm, guide the stylus down by hand until it just touches
   the glass (the test app shows a touch), and release the button. The arm holds the pose.
3. Run `python scripts/dobot_check.py` and note `z`. This never moves the arm, even when
   `DOBOT_TABLET_Z` is already set. If the old tablet values in `.env` are out of range (e.g. after
   re-homing), it says so and prints the pose anyway.
4. Repeat at the four corners of the area you will tap. If the values differ by more than about
   1 mm, level the tablet. Use the **highest** z as `DOBOT_TABLET_Z` in `.env`.
5. Dry-run one tap, then run it. **Do this every time `DOBOT_TABLET_Z` changes, before any
   bench run:**

   ```bash
   python scripts/dobot_check.py --tap 220 0        # prints the waypoints; nothing moves
   python scripts/dobot_check.py --tap 220 0 --yes  # stops 3 mm above the glass and asks first
   ```

   With `--yes` the stylus first stops 3 mm above the measured surface. If it touches the glass,
   or hangs far above it, answer anything but `y`: the stylus lifts back to hover and nothing is
   pressed. Only `y` makes the one slow tap.

6. If the touch does not register, first check the stylus is grounded (see the stylus risk in
   [PROJECT_PLAN.md](PROJECT_PLAN.md)), then raise `DOBOT_PRESS_MM` by 0.5 mm at a time.

Measure again after re-homing, after the tablet or arm moves, and after changing the end-effector
settings in DobotStudio (they change what point the pose refers to).

## Level the tablet (probe)

`scripts/tablet_probe.py` finds the glass height with the arm itself, like a 3D printer's
bed-levelling probe, so you no longer guide the stylus onto the glass by hand at every corner. The
stylus (Apple Pencil or a grounded capacitive stylus) has an unknown length, so the glass height is
unknown, and `z = 0` is **not** guaranteed to be above the glass: never guess it.

**How it works.** At 5 points — either the default iPad frame guess centred at `(220, 0)` (centre
first, then the 4 corners inset `--inset` 25 mm), or an anchored 5-point cross around the tablet's
actual centre `(ax, ay)` and `(ax±span, ay±span)` (`--anchor X,Y` / `--anchor-file`, `--span`
default 50 mm; `--points X,Y ...` overrides points directly) — the stylus goes over the point at
`--start-z` + 10 mm, then steps down from `--start-z` in 0.5 mm steps, waiting 0.3 s after each.
Each pass starts a trial in the tablet app (`POST /api/next`), and the page's touch for that trial
(`POST /api/tap`) is the contact sensor. On the first touch the stylus lifts straight back to
`--start-z`, then a fine pass from 1 mm above that height steps down 0.1 mm at a time. The contact
z is the first step that registered. A least-squares plane through the 5 contacts gives the tilt,
the per-point residuals and the glass height at the centre, which is the recommended
`DOBOT_TABLET_Z`. It saves `results/tablet_level.json` (including optional `"anchor"` metadata) and
prints the `.env` lines, with `DOBOT_PRESS_MM=0.5`: the probe found the exact contact, so taps need
not press deeper. A tilt above 1 deg or a residual above 0.3 mm prints a warning: shim the tablet
flat and probe again.
`python scripts/run_tap_bench.py --tapper dobot --level-file results/tablet_level.json --yes`
then taps along the fitted plane instead of one flat height (local arm only, tilt capped at 5 deg;
[docs/TAP_BENCH.md](TAP_BENCH.md)).

**Hard limits** (`src/benelux_hack/tablet_probe.py`):

- the stylus never goes more than `--max-travel` (default 8 mm, capped at 15) below `--start-z`,
  and never below `DOBOT_Z_MIN` (default `-80` mm; `--floor` overrides it down to the hard
  mechanical floor `-140` mm). On the local arm the driver itself is given that floor and workspace
  (a `TabletSetup` whose surface is the probe floor, no press), so it refuses anything lower too;
- every point is checked against the workspace box at every height before anything moves;
- the run aborts, attempts a lift to the travel height, and stops the arm on: no touch within the
  travel; an early touch as the trial opens or already at the first height of a pass (the glass is
  higher than `--start-z` says); a touch for any other trial or server run (someone else is
  touching the screen or using the app); a touch more than 15 mm from the probe point by the iPad
  frame (centred at `(ax, ay)` when `--anchor` / `--anchor-file` is used, else `(220, 0)`;
  `--no-place-check` turns this off); any arm or app error or timeout;
- Ctrl+C requests a halt and lift to the travel height and closes the port (the driver's stop
  path); always verify visually that the stylus is clear of the glass before intervening or
  retrying, especially if any driver warning was printed;
- slow near the glass: sideways moves and lifts at the driver's defaults (50 and 30 mm/s),
  the way down at most 30 mm/s and slowing by the height left above the estimated glass,
  steps near it (or with no estimate) at most 4 mm/s; a move counts as arrived within
  0.3 mm (not 1 mm).

Before the arm moves, the script asks you to tap the page once with a finger (full screen), then
to touch it once more: that proves the app sees touches for the probe's trials. If the stylus
itself does not register (not grounded, Pencil not paired), the probe can only find out by
reaching the floor, which is why the first run uses a short travel.

**Arbitrary tablet placement (`--save-anchor`, `--anchor`, `--anchor-file`, `--span`).** If the
iPad is not centred at `(220, 0)` (for example, our real iPad sat at `(225.2, -38.9, z=-100.2)`),
record its centre first without moving the arm. The anchor is used by the probe only: the tap
bench's `--calibrate` still starts from the iPad centred at `(220, 0)` (`bench.real_tablet()`).
To record the anchor:

1. Hold the unlock button, guide the stylus right over the **centre** of the screen just above the
   glass (not touching), release, and save the anchor (read-only; nothing moves):

   ```bash
   python scripts/tablet_probe.py --save-anchor
   ```

   This writes `{x, y, z_above_glass, r, timestamp}` to `results/tablet_anchor.json` (or
   `--anchor-file PATH`) and prints the follow-up probe commands (plus a `DOBOT_Z_MIN` / `--floor`
   hint if `z_above_glass` is below `-80` mm).
2. Run the probe from the anchor file (when `--start-z` is omitted, it uses `z_above_glass + 5 mm`
   and logs it in the plan; the 5 probe points are `(ax, ay)` and `(ax±span, ay±span)` with
   `--span` default 50 mm, and the 15 mm `place_check` frame shifts its centre to `(ax, ay)`):

   ```bash
   python scripts/tablet_probe.py --anchor-file --max-travel 6         # plan only; nothing moves
   python scripts/tablet_probe.py --anchor-file --max-travel 6 --yes   # safe first run
   ```

   You can also pass a centre directly with `--anchor X,Y --start-z Z` (e.g.
   `--anchor 225.2,-38.9 --span 50 --start-z -95 --floor -115`).

**Safe first use.** Home the arm, iPad taped flat in place, `python app/server.py` running, the
page open on the iPad with finger mode off.

1. Record the tablet centre and start height by hand: hold the unlock button, lower the stylus over
   the **centre** of the screen just above the glass (not touching), release, and run
   `python scripts/tablet_probe.py --save-anchor` (read-only). Alternatively, hold the stylus
   about **5 mm above** the glass, run `python scripts/dobot_check.py` and pass `--start-z <z>`.
   Check the corners are not higher: move the stylus over each corner at the start height by hand;
   it must not touch anywhere. If `z` is below `-80` mm, set `DOBOT_Z_MIN` in `.env` (e.g.
   `DOBOT_Z_MIN=-115`, allowed `[-140, -20]`) or pass `--floor`.
2. Read the plan (nothing moves): `python scripts/tablet_probe.py --anchor-file` (or
   `--start-z <z>` for the default `(220, 0)` placement).
3. First run with a short travel, a hand on the power switch at the back of the base:
   `python scripts/tablet_probe.py --anchor-file --max-travel 6 --yes` (or
   `--start-z <z> --max-travel 6 --yes`). With the stylus ~5 mm above the glass it can press at
   most ~1 mm past the glass even if no touch ever registers. Watch the first descent; switch off
   if the stylus bends or the tablet moves.
4. Set the printed `DOBOT_TABLET_Z`, `DOBOT_PRESS_MM` (and `DOBOT_Z_MIN` if shown) in `.env` and
   check one tap at the probed centre:
   `python scripts/dobot_check.py --tap <cx> <cy> --yes`.

Later runs on the same setup can leave out `--start-z`: when `--anchor-file` has `z_above_glass`,
it starts at `z_above_glass + 5 mm`; otherwise it uses the highest saved contact in
`results/tablet_level.json` plus 5 mm. Measure again whenever the stylus moves in its holder or
the tablet is re-taped.

**Manual mode (paper test).** `--manual` steps down only when you press Enter (`f` for a 0.1 mm
step; any unrecognised answer re-prompts without moving), shows z, and records the height when you
type `t` (the pencil just touches, or the app shows the touch, which also ends the step by itself).
`q` aborts. The same floor applies. `--manual --no-app` works without the app, by eye.

**With the Dobot on the Jetson** (`DOBOT_URL`, PR #46) the same script drives `RemoteDobotArm`.
The service applies its own floor (its `DOBOT_TABLET_Z`, `DOBOT_PRESS_MM` and optional
`DOBOT_Z_MIN`): it must allow z down to the probe floor the plan prints, or the probe stops with a
workspace error. `--save-anchor` only sends `GET /pose` (read-only; no `/stop`).

## Arm-only test (no tablet)

`scripts/dobot_grid_test.py` tests the arm alone: no iPad, no app, no cameras. Home the arm first
(`python scripts/dobot_check.py --home --yes`). Like `dobot_check.py`, the script prints exactly
what will move (mode, every grid point in mm, heights, speed) and moves nothing without `--yes`. It
uses the driver's slow default speed, checks every target against the workspace before connecting,
and refuses to start if the arm's reported pose is outside the workspace box (it checks the reported
pose, not a firmware homed flag). Ctrl+C halts the arm, lifts to hover when `DOBOT_TABLET_Z` is
set, and closes the port; the CSV keeps every move logged until then.

Default grid: 4 x 3 points over x 180 to 260 mm and y -60 to 60 mm. P1 is the corner nearest the
base on the right (lowest x, lowest y); numbering runs along x, then along y. Change it with
`--x MIN MAX --y MIN MAX --nx N --ny N`. Each round visits every point once in shuffled order
(`--seed`, default 0).

### Hover mode: repeatability and timing

```bash
python scripts/dobot_grid_test.py              # prints the plan; nothing moves
python scripts/dobot_grid_test.py --yes        # 12 points x 3 rounds at z = 30 mm
python scripts/dobot_grid_test.py --yes --z 50 --rounds 5
```

Nothing touches the table: every move is at `--z` (default 30 mm, never below 0 mm — or the tablet
hover height `DOBOT_TABLET_Z + DOBOT_HOVER_MM` when `DOBOT_TABLET_Z` is set). If the arm starts
below `--z`, it lifts straight up first before moving sideways.
For each move it logs the commanded point, the pose the Dobot reports after arriving (it waits
`--settle` 0.5 s first, because `move_to` returns once within 1 mm), the difference and the move
time to `results/dobot_grid.csv` (gitignored; each run overwrites it, use `--out` to keep one).
The summary gives per-point repeatability (largest distance of a reported pose from that point's
mean), mean and max |reported - commanded|, mean and max move time, and failed moves (timeouts).

**The reported pose is the arm's own encoder estimate**, not where the tool really is. Hover mode
measures repeatability and timing, **not real accuracy**: a belt that slips or a mis-set
end-effector offset looks perfect here.

### Draw mode: real accuracy on paper

```bash
python scripts/dobot_grid_test.py --draw        # prints the plan; nothing moves
python scripts/dobot_grid_test.py --draw --yes  # cross at P1, then one dot per grid point
```

1. Put a pen in the holder and tape a sheet of paper (A4 landscape covers the default grid) flat on
   the table in front of the arm.
2. Measure the paper height like the tablet ([above](#measure-the-tablet-height-tap-z)): pen tip
   just touching the paper, `python scripts/dobot_check.py`, note `z`, and set
   `DOBOT_TABLET_Z` in `.env`. Draw mode refuses to run without it. `DOBOT_PRESS_MM` (default
   1 mm) is how far the pen is pushed into the paper.
3. With `--yes` the pen first stops 3 mm above the paper at P1 and asks. Answer `y` only if it
   hangs just above the paper. It then draws a cross around P1, with a gap in the middle so P1's
   dot stays visible and a longer arm pointing to +x (away from the base), and puts one dot per
   point (`--rounds 3` puts three dots on each point to show repeatability on paper too).
4. Measure. The arm's base is not on the paper, so measure **relative to P1** (the cross centre):
   - along each row, dot spacing in x (default 26.7 mm); along each column, spacing in y (60 mm);
   - the diagonals P1-P12 and P4-P9 (equal if the grid is square, 144.2 mm by default);
   - or photograph the sheet straight from above with a ruler in the picture and read every dot's
     (dx, dy) from P1 off the photo; the plan prints the expected (dx, dy) for every point.
   The difference between measured and expected positions is the arm's real accuracy (scale and
   squareness errors). The size of a cluster of repeated dots is its real repeatability.

## What pydobot (1.3.2) does and does not do

- `Dobot(port, verbose=False)` (which `dobot.py` does not call, see below) opens the port at
  115200 baud, starts and clears the command queue, sets its own **fast** speed defaults and reads
  the pose. It sends no motion command, though `DobotArm` bypasses it (see startup order below) so
  slow speeds are set before the queue starts.
- `move_to(x, y, z, r, wait=False)` queues a straight-line (MOVL) move. Its `wait=True` polls with
  no timeout, so an alarm would hang forever; `DobotArm` polls the pose with a timeout instead.
- `pose()` returns `(x, y, z, r, j1, j2, j3, j4)`; `speed(velocity=100., acceleration=100.)`;
  `close()`.
- **Missing:** homing and force-stop (both added in `dobot.py` as raw packets, ids 31 and 242),
  and reading and clearing alarms.
- **Startup order.** `Dobot(port)` starts the arm's command queue before clearing it, so a command
  left in the queue (e.g. from DobotStudio) could run, and it queues fast speeds. `dobot.py` opens
  the port itself and does stop, clear, slow speeds, start instead.
  If the arm's LED turns red (alarm, e.g. a target out of reach), the next move times out with a
  `DobotError`: clear the alarm in DobotStudio or power-cycle, then home again.
- Ctrl+C inside a pydobot call leaves its internal lock held; `dobot.py` releases it before the
  stop path talks to the arm again.
- Its packet checksum is wrong for 2 of the 256 possible values. The Dobot drops such a packet,
  which shows up as a move timeout; retry the tap.

## Known limits of the stop path and speed writes (need a hardware check)

Found in the review of #71 and left as they are: the fake device cannot model the arm's replies
well enough to show that a change fails safe, so each needs a test on the arm first.

- **Queue clear is not confirmed.** `halt()` sends force-stop (which also stops the move in
  progress), clear and start, without checking the arm's replies. If the clear packet is lost,
  start can resume the halted move before the lift runs. That move was checked against the
  workspace before it was sent. Refusing to start the queue after an unconfirmed clear would
  also block the stop path's lift to hover, so which way fails safer is for a test on the arm.
  On connect or reconnect, `start_quietly()` sends a plain queue stop (not force-stop), clear,
  the slow speeds and start, with the same gap: a lost clear could let a command left in the
  queue run.
- **A late speed reply can confirm a lost speed write.** A reply carries only a queue index, not
  the speed. If the reply to an earlier speed write arrives after the next write's input flush
  and that next write was lost, `_set_coordinate_speed` takes the old reply as its confirmation.
  Requiring the queue index to grow would catch it, but how the index behaves after a queue
  clear has not been checked on the arm.

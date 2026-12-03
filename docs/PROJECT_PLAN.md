# Project plan: SO-101 grasp-accuracy self-test bench

## The idea (proposal)

A robot that **tests and improves its own accuracy**.

- A tablet lies flat in front of the SO-101 and shows photos of real objects (mug, pen, screw).
  Each photo has a marked grab point.
- The arm taps the grab point with a stylus. The touchscreen records exactly where it landed, so the
  **error is measured automatically**, in millimetres, with no human in the loop.
- After every tap the arm **corrects itself**. Over hundreds of runs the error drops, and a live chart
  shows it.

> **Update, Thu 3 Dec afternoon:** the tapping arm is now the **Dobot Magician** (Gonzalo owns it;
> it holds a stylus like a pen). Daniel owns simulation and the cloud side (Google Cloud, the
> Hugging Face dataset and Space). The correction loop is developed against a simulated tablet
> first, so it works before the hardware does. Wherever this plan says SO-101 for the tapping
> arm, read Dobot.

**Why it matters:** robots in factories and labs lose accuracy (wear, a bumped mount, temperature).
Re-calibrating them needs an expert and expensive tools. This bench does it with a €200 tablet, by itself.

**Live demo (Friday):** the judges bump the table or move the tablet. The error jumps on the chart, then
the arm learns it back down in front of them.

**Judging fit:** creativity (the robot grades itself), live demo (the chart moves live), technical
execution (calibration, error model, before/after numbers), build in public (a time-lapse of the chart).

## Roles (4 people)

| Role | Owns | Done when |
|---|---|---|
| **A. Arm & calibration** | Clamp the arm, calibrate the motors, stylus mount, "move tip to (x, y)" | The arm taps any tablet point within about 1 cm |
| **B. Test app** | A web page on the tablet: shows the target, records the touch, sends both to the laptop | Every tap shows up on the laptop as one line of data |
| **C. Learning & correction** | Turns errors into a correction, run loop of hundreds of taps | Error after 100 taps is clearly lower than at the start |
| **D. Results & show** | Live accuracy chart, demo script, video, X/LinkedIn post, pitch | A 2-minute demo that works and a posted video |

## How the parts connect

Everything runs from one laptop, on the same Wi-Fi as the tablet.

1. **C picks a target** (object photo plus grab point) and sends it to the app: `{trial_id, image, target_px: [x, y]}`.
2. **B's app shows it** on the tablet.
3. **C asks A to move:** `arm.tap(x_mm, y_mm)`. It goes to the target plus the current correction, presses down, and lifts.
4. **B's app records the touch** and sends it back: `{trial_id, touch_px: [x, y], time}`.
5. **C logs the error** (touch minus target, in mm) to `results/trials.csv` and updates the correction.
6. **D's chart reads** `results/trials.csv` and plots the error per trial live.

Tablet pixels to millimetres: tap the 4 corners once at the start and fit a simple mapping (A and C together).

## Steps and timeline

### Today (Thu, until 16:00)

| Time | A. Arm | B. App | C. Learning | D. Results |
|---|---|---|---|---|
| 12:30–13:30 | Clamp the arm (no hand-holding!), calibrate, test teleop | Web page that shows an image and logs touches | Plan the data format, write `trials.csv` logger | Find object photos, mark grab points |
| 13:30–14:30 | Tape the stylus in the gripper; **check the tablet registers it** | Send touches to the laptop (small Flask server) | 4-corner calibration: tablet px ↔ arm mm | Chart script reading `trials.csv` |
| 14:30–16:00 | `tap(x, y)` function using `arm.py` + `safe_robot()` | Full screen, big photos, test on the tablet | **First full loop: target → tap → error logged** | Film the first taps, draft the post |

**Goal by 16:00:** one full loop works, even if it's inaccurate.

### Tomorrow (Fri, 08:30–12:30)

| Time | Everyone |
|---|---|
| 08:30–10:00 | Correction on: run 100+ taps, check the error goes down (C leads, A watches the arm) |
| 10:00–11:00 | "Bump test": move the tablet, check it recovers. Fix what breaks. |
| 11:00–11:45 | D: final chart and before/after numbers, post the video (tag **northstar**, **imec NL**, #beneluxroboticshackhton) |
| 11:45–12:30 | Rehearse the 2-minute demo twice. Freeze the code. |

## Risks and backups

- **Stylus not detected:** a capacitive stylus held by plastic often doesn't register. Wrap it in foil and
  run a thin wire to a metal part or someone's hand. Test this first (A, 13:30).
- **Arm wobbles:** borrow 2 G-clamps from the organisers. Never hand-hold it.
- **Correction too slow to show:** start the demo with a big fake offset, so the learning curve is obvious.
- **Wi-Fi problems:** run the app in the laptop's browser with a touchscreen, or use the venue hotspot.

## Using the repo

- Arm code goes in `src/benelux_hack/` and uses `arm.py` and `safe_robot()` (torque off on stop).
- No ports in code: put them in `.env` (see `.env.example`).
- Tap logs (`results/`) stay out of git.
- One small PR per part. Branches are named `<name>/<topic>`, e.g. `tuana/test-app`.

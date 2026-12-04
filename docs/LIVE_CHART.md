# Live accuracy chart

The demo's big screen: the error of every tap, a rolling mean, the 1 mm target line and a red
"bump" marker where the setup was knocked, plus the last error in huge digits. It reads
`results/trials.csv` (written by the tap bench, one flushed row per tap) and redraws twice a second.
No charting library and no internet needed: one HTML page and a standard-library server.

## Run it

Two terminals in the repo folder:

```bash
python scripts/live_chart.py --open                                   # http://127.0.0.1:8050/
python scripts/sim_tap_bench.py --delay 0.3 --trials 200 --bump-at 100   # or the real bench
```

- `--csv` picks another log, `--port` another port (or `CHART_PORT` in `.env`).
- It listens on this laptop only. `--host 0.0.0.0` lets a projector PC or phone on the same Wi-Fi
  open `http://LAPTOP-IP:8050/` (allow Python through the Windows firewall if asked).
- The page waits quietly until the CSV exists, and follows it when a new run restarts the file.

## The object card

With the tablet app running (`app/server.py`), a fourth card shows the object of the last tap: its
name, how far it was turned, and the picture as the tablet showed it (zoomed on the screen's middle),
with the green target ring and a red dot where the tap landed. When `taps.csv` also logs scene
columns (`bg`, `light_deg`, `light`), the card renders the same table-top background, lighting glow
and shadow. Hovering the chart shows each tap's object too.

- The chart server also serves the app's log (`results/taps.csv`, change it with `--taps`), its
  `objects.json` and the pictures in `app/static/images/`. Nothing else in `app/` is reachable.
- A row of `trials.csv` and a row of `taps.csv` are the same tap when they have the same `trial_id`
  and were logged within 30 s of each other. So a simulator run, or a tablet log from an older run,
  shows no object instead of a wrong one, and the card stays hidden.

## Reliability, screen map and speed

Three panels read the same `trials.csv`, so they work for the simulator, the real bench and a
static copy alike (no extra columns needed):

- **Reliability** (top right): the tap count, the share of taps under 1 mm and under 2 mm (last 20
  and all), taps over 5 mm, and **lost attempts**. The log has no retry or timeout column, but
  `run_tap_bench.py` uses up one `trial_id` per retried attempt, so a jump in `trial_id` between two
  rows counts as that many attempts that never logged a tap. Another client calling the app's
  `/api/next` (e.g. finger mode) also makes jumps; a new run counting from 1 again does not count.
  Skipped outliers can't be seen in the log: the gate depends on the corrector's prediction.
- **Where it lands on the screen**: the iPad's real screen outline (227.1 x 157.8 mm, landscape)
  in the arm's mm frame, drawn as seen from the arm (screen top away from it: right is arm -y, down
  is arm -x, the frame `tablet_probe.py` and the simulator measure). The log has no tablet frame,
  so the outline is centred on the middle of all targets. Each of the last 60 taps is an arrow from
  its target to its touch, the newest 10 bold and older ones faded, coloured like the chart
  (green under 1 mm, amber 1–2 mm, red 2 mm and over). Arrows are magnified (the factor is shown,
  e.g. `arrows ×20`) or millimetre errors would be invisible. The accent arrow from the screen's
  middle and the text below are the mean offset of the last 20 taps, in words and in arm x / y.
  Hover an arrow for its tap, error and x / y.
  - **Corrected / Uncorrected** switches the arrows between `touch - target` (`error_mm`) and
    `touch - command` drawn from the target: where the same taps would land without the
    correction, the same quantity as the Uncorrected bar. Both use the same magnification, so a
    judge sees a fan of long same-direction arrows shrink to short random ones. `?map=uncorrected`
    starts on that view; a log without `command_*` columns greys the button out.
- **Speed**: seconds per tap (mean gap between the last 10 logged taps, from `time`), taps per
  minute, and run time (first tap to last). A gap over 3x the run's median gap (and at least 1 s)
  counts as a pause (Pause for Bump, a retry, the operator), not a slow tap: it is left out of
  s/tap and taps/min, shown as a grey bar, and still counted in the run time. The card's tooltip
  says this with the current threshold.

On a short laptop screen (under 860 px tall, e.g. 1366 x 768 or 1920 x 1080 at 150 %) the speed
bars and note are hidden so everything stays on one screen; under 1100 px wide the map and speed go
under the chart and the page scrolls.

## For the demo

- Press F11 in the browser for full screen. The layout scales to any screen size.
- Start the run a minute before the judges arrive, so the first drop is already on screen.
- **Pause for Bump.** While `run_tap_bench.py` runs, a button in the top bar pauses it between
  taps so a judge can move the iPad by hand. It turns yellow ("Pausing after current tap…"), then
  green ("PAUSED AT HOVER — SAFE TO MOVE IPAD — Click to Resume") only once the bench has read
  the arm's pose and found the stylus at hover height; red ("NOT VERIFIED SAFE — DO NOT TOUCH")
  means it could not confirm that, so press Ctrl+C in the bench terminal instead. Resume carries on
  the same run and chart ([DEMO_SCRIPT.md](DEMO_SCRIPT.md) step 4).
  - The page calls `GET /api/pause` and `POST /api/pause` `{"action": "pause" | "resume"}`. Both
    sides use the pause file next to the tap log (`results/.bench_pause.json`), so point `--csv`
    at the bench's `--out`, or pass the same `--pause-file` to both scripts.
  - Pause and resume work only from the laptop running the chart (`localhost`, same-origin JSON).
    Other devices see the state with the button greyed out; a static copy or Space has no button.
  - `run_tap_bench.py --no-pause-control` ignores the button.
- When a judge bumps the tablet, point at the red line: the error jumps, then the rolling mean comes
  back under the green 1 mm line, and the flag above it says after how many taps.
- Hover (or touch) the chart to read any tap's error and the rolling mean at that tap.
- The rolling mean covers 5 taps and restarts after each bump, so it shows the recovery as it
  happens instead of averaging in the taps from before the bump.
- "Uncorrected" is how far the last 20 taps landed from the command sent (`touch` minus
  `command`). `command` is the corrected command in the arm's mm frame and `touch` is the measured
  touch converted to that frame through the tablet calibration, so this is the error the whole
  system would have without the correction: the arm, the tablet mounting, the calibration and the
  touch noise together, not the arm alone. "Corrected" is how far the same 20 taps landed from the
  target (`error_mm`). The improvement is `1 - mean(error_mm) / mean(|touch - command|)` over those
  20 taps (shown from the 5th tap on), so it is what the correction is worth right now. A log
  without the `command_*` and `touch_*` columns shows "–" for both.
- Bump threshold & active pills: a tap more than 2 mm above the rolling mean marks a bump. The
  2 mm was tuned on the simulator; check it after the first real run (real touch noise may be
  larger) and change it with `?bump=<mm>`, e.g. `http://127.0.0.1:8050/?bump=3`. Use `?gap=<n>`
  (default 10, clamped 1..100) to adjust the minimum number of taps before the first bump mark and
  between two marks. The chart legend always shows a `Bump ≥ <mm> mm` pill with the active
  threshold so operators and judges can see it without checking the URL bar.
- Optional Y-axis outlier cap (`?ymax=<mm>`): pass a positive finite cap such as
  `http://127.0.0.1:8050/?bump=2&ymax=10` so a single stray 40 mm spike cannot squash the sub-mm
  curve into the bottom pixels. When active, the legend shows a `Y cap ≤ <mm> mm` pill and taps
  above the cap sit on the top edge of the plot as amber upward triangles; hovering any clipped tap
  still shows its true unclipped `error_mm` (for example `42.10 mm (above 10 mm cap)`) and true
  rolling mean. Omitting `?ymax=` (or passing an invalid/non-positive value) keeps the default
  auto-scaling unchanged.

## Publish to Hugging Face (build in public)

`scripts/push_results_hf.py` uploads a run as a **public** dataset and, optionally, this chart as a
static Space that plots that dataset. It does nothing without `--yes`:

```bash
python scripts/push_results_hf.py                                         # dry run: lists the files
python scripts/push_results_hf.py --yes                                   # dataset only
python scripts/push_results_hf.py --space VitruvianHackathon/tap-bench-chart --yes
```

- Dataset: `--repo`, else `HF_RESULTS_REPO`, else `VitruvianHackathon/tap-bench-results`. It gets
  `trials.csv` and a README card with the run's numbers (the same last-20 improvement as the chart,
  and a link to the Space when `--space` is given).
- Each repo is updated in one commit, the dataset first. If the Space commit fails, the dataset is
  already current: run the same command again (it is safe to repeat).
- Space: `chart/index.html` plus `space/README.md` (static SDK). On `*.hf.space` the page reads the
  dataset's `trials.csv` by itself and refreshes every 15 s. Any copy of the page can also be
  pointed at a CSV with `?csv=<url>`.
- It uses your `hf auth login`, which needs write access to the VitruvianHackathon org (a
  fine-grained token with org write; an OAuth login can't create repos there).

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

## For the demo

- Press F11 in the browser for full screen. The layout scales to any screen size.
- Start the run a minute before the judges arrive, so the first drop is already on screen.
- When a judge bumps the tablet, point at the red line: the error jumps, then the rolling mean comes
  back under the green 1 mm line within a few taps.
- "Improvement" compares the last 20 taps with the first 10.

## Publish to Hugging Face (build in public)

`scripts/push_results_hf.py` uploads a run as a **public** dataset and, optionally, this chart as a
static Space that plots that dataset. It does nothing without `--yes`:

```bash
python scripts/push_results_hf.py                                         # dry run: lists the files
python scripts/push_results_hf.py --yes                                   # dataset only
python scripts/push_results_hf.py --space VitruvianHackathon/tap-bench-chart --yes
```

- Dataset: `--repo`, else `HF_RESULTS_REPO`, else `VitruvianHackathon/tap-bench-results`. It gets
  `trials.csv` and a README card with the run's numbers.
- Space: `chart/index.html` plus `space/README.md` (static SDK). On `*.hf.space` the page reads the
  dataset's `trials.csv` by itself and refreshes every 15 s. Any copy of the page can also be
  pointed at a CSV with `?csv=<url>`.
- It uses your `hf auth login`, which needs write access to the VitruvianHackathon org (a
  fine-grained token with org write; an OAuth login can't create repos there).

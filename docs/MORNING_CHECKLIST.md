# Friday morning checklist (connect and go)

Short, timed playbook for Friday 4 December: from walking in to the first real taps, then as many
real data points as we can collect. The long-form runbook and the pitch are in
[DEMO_SCRIPT.md](DEMO_SCRIPT.md); this page is the fast path.

## Schedule

| Time | What |
| --- | --- |
| **08:30** | Arrive. Fetch `best.npz` from `sim-l4` first: the VM stops at 07:00 and **powers off at 09:00** |
| 08:30–09:10 | Connect and go: services, Dobot, iPad, calibration (below) |
| 09:10–11:30 | Data: 100+ affine taps, fit, 100+ neural taps, bump runs, more taps |
| 11:30–12:30 | Pitch prep and rehearsal |
| **12:30** | Internal code and demo freeze ([PROJECT_PLAN.md](PROJECT_PLAN.md), [DEMO_SCRIPT.md](DEMO_SCRIPT.md)) |
| 12:30–13:45 | 75-minute buffer: final rehearsal, Build-in-Public post, submission |
| **14:00** | **Hard deadline: submit before judging starts.** Organisers' kickoff slide: *"Submit your team's project tomorrow, Friday 4 December, before judging starts at 14:00"* |

Every command below runs from the repo root. Nothing on this page moves the arm unless the
command ends in `--yes`.

## 08:30 Fetch tonight's model (5 min, before anything else)

```powershell
gcloud compute ssh sim-l4 --zone=us-central1-a --project=<PROJECT_ID> -- ls -t /home/*/neural_runs/*/best.npz
gcloud compute scp sim-l4:neural_runs/overnight/best.npz results/neural_best.npz --zone=us-central1-a --project=<PROJECT_ID>
gcloud compute scp sim-l4:neural_runs/overnight/best_summary.json results/neural_best_summary.json --zone=us-central1-a --project=<PROJECT_ID>
```

If `ls` shows a newer ablation folder (e.g. `exp2_wide_d192_l4/`) or another teammate's `/home/<user>/neural_runs/...` path, copy from that exact path instead. If the VM is already
off, use the team's backup copy (work@vitruvian). No weights? The affine baseline still runs; only
plan step (d) (the neural run) waits. `results/neural_best.npz` is the default path; set `NEURAL_WEIGHTS=` in `.env`
to use another file.

## 08:35–09:10 Connect and go

1. **Plug in** (2 min): Dobot USB + power, iPad on the venue Wi-Fi, Jetson USB-C (only if cameras
   are used today).
2. **One command for the status of everything** (2 min):

   ```powershell
   $env:PYTHONPATH = "$PWD\src"
   python scripts/morning_setup.py --launch-services
   ```

   It starts the tablet app (port 5000) and the live chart (port 8050) only if they are not
   already running, then checks the 6 subsystems: Python, Dobot & Z height, tablet app & iPad,
   calibration files, Jetson & cameras, model & VLM. It prints the iPad URL
   (`http://<LAN-IP>:5000/`). Fix every `FAIL` using the `Fix:` line under it; `WARN` can wait
   until that piece is needed.
3. **iPad** (2 min): open the printed URL in Safari, tap once for fullscreen, set Auto-Lock to
   Never. Never open that URL in a browser tab on the laptop while running: it replaces the
   screen size and state the iPad reported.
4. **Placement**: centre the iPad near arm (220, 0), within about 15 mm in y, so the 4
   `--calibrate` corners stay inside the arm's 310 mm reach (Thursday's y = -38.9 mm put one
   corner at 314.8 mm).
5. **Print the data-run plan** (1 min), then follow it top to bottom:

   ```powershell
   python scripts/morning_setup.py --plan-data-run
   ```

   Its file names are fresh and timestamped (`results/trials_affine_<YYYYMMDD_HHMM>.csv`, ...), so
   no earlier run is ever overwritten.
6. **Home, anchor, probe** (about 15 min, step (a) of the plan): `dobot_check.py --home --yes`,
   `ipad_screen.py centre`, put the stylus ~0.5–1 mm above the red dot (paper thickness, not
   touching) and run `tablet_probe.py --save-anchor`, then **`ipad_screen.py app` before probing**
   (centre mode ignores touches with HTTP 423), then `tablet_probe.py --anchor-file ...
   --max-travel 8 --yes` (the probe automatically starts 5 mm above the saved pose, so 6 mm leaves
   too little margin if the anchor sat >1 mm off the glass). Saved z minus press depth (default 1 mm)
   below -80 mm? Set `DOBOT_Z_MIN` in `.env` below `saved z - press` (down to `-140` mm; if lower
   than `-140` mm, re-measure and adjust the pen holder). Copy the printed `DOBOT_TABLET_Z=` into `.env`.
7. **Gate** (1 min): run the `python scripts/demo_preflight.py --anchor-file ... --level-file ...`
   command printed at the end of plan step (a) — it must say `PASSED`. It also prints the
   ready-to-run affine and neural commands.

## 09:10–11:30 Data

| When | Run | Notes |
| --- | --- | --- |
| 09:10 | Plan step (b): 100+ taps, `--corrector affine` | Stop the `--launch-services` chart first, then start the chart on the affine CSV (`--csv`). Re-run with `--yes` after the checklist |
| ~09:40 | Plan step (c): `python -m benelux_hack.bench_fit <affine csv>` | Read-only. Note `noise_mm`, `bumps`, `recommended_jump_mm` |
| ~09:45 | Plan step (d): 100+ taps, `--corrector neural --weights results/neural_best.npz` | Its own CSV; restart the chart on it |
| while (d) runs | Optional plan step (e): ~10 min training anchored to the real taps (`--trials-csv`) | Own folder; switch weights only if its composite beats tonight's |
| ~10:30 | Live bump runs: affine, then neural, someone bumps the table mid-run | New `--out` each run (`demo_preflight.py` prints fresh names) |
| 11:00–11:30 | More taps on whichever corrector we pitch; copy the numbers into the pitch | Only numbers from today's hardware runs |

## Troubleshooting

`morning_setup.py`, `demo_preflight.py` and `doctor.py` print these fixes too.

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `DOBOT_PORT=... is not connected` | USB cable unplugged, or Windows gave it a new COM number | Read the `detected serial ports` line; set the port marked `likely Dobot` (CH340 / CH9102 / CP210x) as `DOBOT_PORT=` in `.env`. A Bluetooth COM port is never the arm |
| `no serial ports detected` | Dobot off, cable unplugged, or driver missing | Switch the Dobot on, reseat USB, re-run |
| `DOBOT_TABLET_Z not set` | Height not measured today | Plan step (a): anchor + probe, copy the printed line |
| `DOBOT_TABLET_Z=... is below the z floor ...` | Tall pen holder: the glass (or tap depth) is lower than the active floor | Set `DOBOT_Z_MIN` in `.env` to the value printed in `Fix` (below surface z minus press, down to `-140` mm), or re-measure and adjust the pen holder if below `-140` mm |
| Probe never registers a touch | iPad left in centre mode (touches get HTTP 423), or finger mode on | `python scripts/ipad_screen.py app`; finger mode off |
| `WorkspaceError: reach ... beyond 310 mm` during `--calibrate` | iPad centre too far off the arm's x axis | Slide the iPad to centre near (220, 0), re-save the anchor |
| `tablet app not reachable` | `app/server.py` not running | `python scripts/morning_setup.py --launch-services` |
| `shown is null` | The iPad never opened the app | Open `http://<LAN-IP>:5000/` on the iPad (printed by `morning_setup.py`) |
| `tablet screen report is stale` | iPad asleep, Safari in the background, or iPad on another Wi-Fi | Wake it, Auto-Lock Never, reopen the URL, tap once |
| `shown.display='browser'` | Safari's address bar is showing (viewport about 14 mm off) | Tap the page once; a Home Screen web app (`standalone`) also counts |
| `screen mode is 'board'` / `shown.mode=...` | Left on the calibration board or centre dot | `python scripts/ipad_screen.py app` |
| Odd screen size or state after testing on the laptop | App URL opened in a laptop browser tab | Close that tab, reload the page on the iPad |
| `could not detect this laptop's LAN IPv4` | Wi-Fi off or not joined | Join the iPad's Wi-Fi; read the Wi-Fi IPv4 from `ipconfig` |
| `Jetson ... not reachable` | USB-C cable, Jetson still booting, other network | Reseat the cable, wait 1 min, `wendy device list`, update `WENDY_DEVICE` |
| Camera gives no frames | Another program holds the Jetson camera | One consumer at a time: stop `camera_view.py` before `camera_calibrate.py` / `camera_latency.py` |
| `port 8090 is taken by something that is not the VLM server` | `camera_view.py` on 8090 blocks the VLM tunnel | Restart the viewer with `--port 8080` |
| `board.json ... NOT full screen` | Board saved while Safari's bar showed | `ipad_screen.py board`, tap fullscreen, then `ipad_screen.py app` |
| `neural weights not found` | `best.npz` not fetched yet | The three `gcloud` lines above (before 09:00) |
| `neural_best.npz failed to load` | Partial copy, or an incompatible export | Fetch it again; the affine baseline is unaffected |
| `python -m benelux_hack... would import from ...` | `PYTHONPATH` points at another checkout | `$env:PYTHONPATH = "$PWD\src"` |
| A service started by `--launch-services` must stop | It runs detached from the terminal | `taskkill /PID <pid> /T /F` (the PID and log are printed) |

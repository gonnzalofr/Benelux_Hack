# Dobot on the Jetson

By default the Dobot Magician plugs into the laptop that runs the tap bench
([DOBOT.md](DOBOT.md)). This page covers the other setup: the arm plugs into the Jetson, a small
Wendy app there drives it, and the bench loop on the laptop sends it taps over HTTP.

**Status (Thu 3 Dec):** unit-tested against a fake arm, and the deploy path below works on the real
Jetson (Hackathon Device 5) with the Dobot plugged in. A full tap run through the service is the
Friday check: until then, treat the laptop-connected arm ([DOBOT.md](DOBOT.md)) as the demo default.

## Why

The arm then sits next to the Jetson and its cameras, with one USB cable from the arm to the
Jetson instead of one to the laptop. The laptop only needs the network link to the Jetson. The
safety checks don't change: the service runs the same `DobotArm` (workspace box, z floor, slow
default speed, stop path) next to the arm.

## What runs where

| Where   | What                                                                                     |
| ------- | ---------------------------------------------------------------------------------------- |
| Jetson  | `jetson/dobot_service/app.py` in a container: owns the serial port and one `DobotArm`    |
| Laptop  | `scripts/run_tap_bench.py --tapper dobot` with `DOBOT_URL` set: uses `RemoteDobotArm`    |

The service's endpoints (all JSON):

| Endpoint                              | Does                                                                                |
| ------------------------------------- | ----------------------------------------------------------------------------------- |
| `GET /health`                         | Up? Port open, busy, stop epoch, fault state, tablet height. Never touches the arm  |
| `GET /pose`                           | Current x, y, z, r. Reads only                                                      |
| `POST /check {"x","y"[,"z"]}`         | Workspace (and tablet height) preflight check. Never opens the serial port          |
| `POST /home {"confirm": true}`        | The firmware homing routine. Refused (400) without `confirm`                        |
| `POST /move {"x","y","z"}`            | Straight move, workspace-checked                                                    |
| `POST /tap {"x","y"}`                 | Hover, press, lift                                                                  |
| `POST /stop [{"reset_fault": true}]`  | Interrupt motion, fence earlier requests, halt, lift to hover, close port           |

One request at a time: a second one while the arm moves gets 409. A target outside the workspace
gets 422 and nothing moves (the client raises `WorkspaceError`). Every motion has a server-side
deadline (60 s, homing 120 s): past it the service stops the arm and answers 504. A motion that
fails for any other reason (an un-homed start pose, no reply from the arm) answers 409 or 503 and
also runs the stop path, which closes the port. The next request opens it again and checks the
start pose again.

## Deploy

The Jetson cannot build images itself, so the image is built on our cloud BuildKit VM
(`wendy-builder`) and the laptop delivers it to the Jetson.

### Why not `--build-host=wendy-builder`

With `--build-host`, the build host delivers the finished image itself: it dials the target
device's agent directly (`wendy docs clients/wendy-cli/commands/device/build-host`, "Delivery").
Our builder is a GCE VM in `us-central1-b` and the Jetson sits on the venue network and the USB
link to the laptop, so the VM cannot reach it. Wendy Net only joins devices on the local mesh, not
a cloud VM and a venue device, so the build succeeds and the delivery fails. (`--build-host` also
refuses `--wait-ready`.)

The working path keeps the build remote but the delivery local: an SSH tunnel exposes the VM's
BuildKit daemon on the laptop, `wendy run --builder buildkit` builds through it with `buildctl`,
and the laptop pushes the image to the Jetson over the link it already has.

### Steps (PowerShell, from the repo root)

1. Plug the Dobot into the Jetson and switch it on. The serial entitlement needs the port to
   exist at deploy time. If you unplug and replug the arm, deploy again. Check the port (next
   section) before deploying.
2. Set the tablet (and optional listener/auth) settings in the shell you deploy from. `wendy run`
   fills `${DOBOT_TABLET_Z}` etc. in `wendy.json` from the shell's environment, not from `.env`.
   A setting left unset is dropped: without `DOBOT_TABLET_Z` the service refuses taps; without
   `DOBOT_SERVICE_HOST` it binds `127.0.0.1` (loopback only, safe by default).

   ```powershell
   $env:DOBOT_TABLET_Z = "-52.0"   # measured, see "Measure the tablet" below
   # Optional: set $env:DOBOT_Z_MIN = "-115" if a tall stylus puts the glass below -80 mm
   ```

   If you plan to reach the service over the direct USB link-local adapter (`169.254.x.x`) instead
   of a Wendy Cloud tunnel, bind specifically to that USB IP (never `0.0.0.0` while on venue Wi-Fi)
   and set a shared bearer token:

   ```powershell
   $env:DOBOT_SERVICE_HOST = "169.254.213.32"   # the Jetson's USB link-local IP from `wendy discover`
   $env:DOBOT_API_TOKEN = (python -c "import secrets; print(secrets.token_urlsafe(24))")
   ```

   `wendy.json` does not pass `DOBOT_Z_MIN` to the service. If the tablet sits below the default
   `-80` mm floor (a tall pen holder), the service refuses that `DOBOT_TABLET_Z` until
   `DOBOT_Z_MIN` is added to its `env`; until then, run that setup from the laptop-connected arm.

3. Open the BuildKit tunnel in a second terminal and leave it running (`-N`: no remote shell, just
   the forward of the VM's `127.0.0.1:1234` to the laptop's `127.0.0.1:1234`):

   ```powershell
   gcloud compute ssh wendy-builder --zone=us-central1-b --configuration=benelux -- -N -L 1234:127.0.0.1:1234
   ```

4. Back in the first terminal, point `buildctl` at the tunnel. `wendy` calls `buildctl.exe`, so it
   must be on `PATH` (on the loaner laptop: v0.35.1, matching the VM, in
   `%LOCALAPPDATA%\buildkit\bin`; elsewhere take the Windows zip from a
   [moby/buildkit release](https://github.com/moby/buildkit/releases)).

   ```powershell
   $env:PATH += ";$env:LOCALAPPDATA\buildkit\bin"
   $env:BUILDKIT_HOST = "tcp://127.0.0.1:1234"
   buildctl debug workers   # lists the VM's arm64 worker; an error here means the tunnel is down
   ```

5. Copy the driver into the build context, then build and deploy:

   ```powershell
   python jetson/dobot_service/sync_driver.py
   cd jetson/dobot_service
   wendy run --builder buildkit --device wendyos-hackathon-device-5.local --detach --wait-ready --yes
   ```

   Wendy builds and copies only this folder: `sync_driver.py` copies
   `src/benelux_hack/{__init__,config,dobot}.py` into `vendor/` (gitignored). Run it again after
   changing `dobot.py` (or check with `python sync_driver.py --check` from this folder).
   `--wait-ready` returns once the readiness probe (TCP port 8070) passes, and fails if the app
   crashes or times out. Expect about 45 s to build and a few seconds to deliver over USB. Ignore
   the CLI's "QEMU emulation" warning: the VM's worker is native arm64.

6. Read the app's logs without following them, and remove the app when you are done with it (or
   before switching back to the laptop-connected arm):

   ```powershell
   wendy device logs dobot-service --no-follow --tail 50 --device wendyos-hackathon-device-5.local
   wendy device apps stop dobot-service --device wendyos-hackathon-device-5.local
   wendy device apps remove dobot-service --force --device wendyos-hackathon-device-5.local
   ```

   Stop first: the stop sends SIGTERM and the service runs its stop path (halt, lift to hover,
   close the port) before it exits. `--force` skips the confirmation prompt, which
   non-interactive shells need. Close the tunnel terminal (Ctrl+C) when no more builds are due.

### The serial port

`wendy.json` asks for host networking, the HTTP port 8070, and the serial port
`{ "type": "serial", "device": "ttyACM0" }`. Our arm's CH9102 chip (`1A86:55D4`, "USB Single
Serial") does show up as `ttyACM0` on the Jetson (kernel log:
`cdc_acm 1-2.4:1.0: ttyACM0: USB ACM device`). To check it before deploying, look for that line,
and no `USB disconnect` after it, in:

```powershell
wendy device os-logs --follow=false --device wendyos-hackathon-device-5.local
```

If the arm drops off and comes back (repeated `USB disconnect` lines), don't share a USB hub with
the C920 webcams: plug the Dobot straight into a Jetson port. If it ever shows up as `ttyUSB0`
instead, change both the entitlement and `DOBOT_PORT` in `env`.

## Reach it from the laptop

Pick one, then put it in `.env`:

- **Wendy Cloud tunnel (recommended default, encrypted).** Keep `DOBOT_SERVICE_HOST` unset
  (service binds `127.0.0.1:8070` only — unreachable from venue Wi-Fi), run
  `wendy cloud tunnel 8070:8070 --device wendyos-hackathon-device-5` (needs `wendy cloud login`
  and the device enrolled), then set `DOBOT_URL=http://127.0.0.1:8070` (and optionally
  `DOBOT_API_TOKEN` if you set one at deploy time). Ctrl+C still needs the tunnel to be up to
  reach the service.
- **USB cable link-local (lower latency).** The Jetson's USB network link gives it a link-local
  address (`169.254.x.x`, shown by `wendy discover`). Deploy with `DOBOT_SERVICE_HOST=169.254.x.x`
  and a generated `DOBOT_API_TOKEN`, then put `DOBOT_URL=http://169.254.x.x:8070` and the same
  `DOBOT_API_TOKEN=...` in `.env` (never commit `.env`). Check the IP on the day; it can change.

The service refuses to bind any non-loopback address without `DOBOT_API_TOKEN`, and refuses to
bind wildcard or routable addresses (`0.0.0.0`, Wi-Fi/LAN IPs) without both `DOBOT_API_TOKEN` and
TLS (`DOBOT_TLS_CERT` + `DOBOT_TLS_KEY`).

Check it without moving anything (add `-H "Authorization: Bearer $env:DOBOT_API_TOKEN"` if a token
is set):

```powershell
curl.exe http://127.0.0.1:8070/health
curl.exe http://127.0.0.1:8070/pose
```

From the repo root (`cd ../..` if still in `jetson/dobot_service`), after homing, measuring the
tablet and running the approach check in [Measure the tablet](#measure-the-tablet) below, run the
bench as before: `python scripts/run_tap_bench.py --tapper dobot --yes ...`.
With `DOBOT_URL` set it prints `Dobot service at ...`, pre-checks calibration corners via
`POST /check` when `--calibrate` is passed, and taps through the Jetson. The same `--yes` gate and
warning apply.

## Measure the tablet

`scripts/dobot_check.py` still talks to a laptop-connected arm only. With the arm on the Jetson,
run these steps in order (include `-H "Authorization: Bearer $env:DOBOT_API_TOKEN"` whenever a
token is configured):

1. **Home first** with the tablet out of the way, stylus lifted and hands clear (homing moves every
   joint without workspace checks, and re-homing shifts `z`):
   `curl.exe -X POST -H "Content-Type: application/json" -d '{\"confirm\": true}' http://<host>:8070/home`.
2. **Measure `DOBOT_TABLET_Z`:** lay the tablet flat, lower the stylus onto the glass by hand (as in
   [DOBOT.md](DOBOT.md)), and read the pose: `curl.exe http://<host>:8070/pose`. A new tablet height
   means deploying again (step 2 above) before running the approach check or tapping.
3. **Approach check before the first tap:** first lift the stylus straight up clear of the glass
   (inside the workspace box, to hover height `DOBOT_TABLET_Z + 15`, either by hand with the unlock
   button or with a vertical `POST /move` at the current `x, y`). Then move sideways at hover height
   with `POST /move` to `{"x": 220, "y": 0, "z": DOBOT_TABLET_Z + 15}`, and descend straight down
   with `POST /move` to `{"x": 220, "y": 0, "z": DOBOT_TABLET_Z + 3}` (substitute the measured
   number). The stylus should stop just above the glass, not touching. Then send `POST /stop`.

## Safety

- **Ctrl+C on the laptop** leaves the `with` block in `run_tap_bench.py`, which sends `POST /stop`
  with the client's session fence: the service interrupts the move at its next pose poll (within
  about 50 ms), halts the queue, lifts the stylus to hover height and closes the port. Any
  abandoned request from that session (or an earlier stop epoch) that arrives after `/stop`
  completes is rejected with 409 instead of moving the arm. The client waits for each request in
  0.1 s steps instead of a blocking socket read, so Ctrl+C should not have to wait for the tap to
  finish on Windows (not yet tried on hardware).
- **Fault latching on incomplete stop:** if the stop path cannot lift the stylus to hover or fails
  to halt/close cleanly, the service latches a fault: `GET /health` returns `"ok": false` with the
  reason in `"fault"`, plain `POST /stop` returns 503 instead of reporting a clean stop, and new
  motions are refused (409). Physically inspect the arm (and clear any alarm in DobotStudio), then
  reconcile with `POST /stop` sending `{"reset_fault": true}`.
- **If the laptop or the network goes away**, nobody sends `/stop`. The move in progress still
  ends at its target or at its deadline, and the arm then stays where it is. Keep a hand near the
  **power switch at the back of the Dobot's base**: it is the only stop that needs no network.
- `wendy device apps stop dobot-service` (or any container stop) sends SIGTERM, and the service
  runs a permanent shutdown stop before it exits.
- The service checks every target against the same workspace before sending it, and moves only
  from a pose inside the box. Homing is the one unchecked motion, and it needs `confirm` (plus
  authentication whenever a token is configured).

## Switch back to the laptop-connected arm

1. `wendy device apps stop dobot-service` (this frees the port and lifts the stylus).
2. Move the Dobot's USB cable to the laptop.
3. Remove or comment out `DOBOT_URL` in `.env`. Without it, `--tapper dobot` uses the local
   `DobotArm` on `DOBOT_PORT`, exactly as before.

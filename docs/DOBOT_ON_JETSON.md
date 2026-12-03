# Dobot on the Jetson

By default the Dobot Magician plugs into the laptop that runs the tap bench
([DOBOT.md](DOBOT.md)). This page covers the other setup: the arm plugs into the Jetson, a small
Wendy app there drives it, and the bench loop on the laptop sends it taps over HTTP.

**Status:** built and unit-tested against a fake arm. Not deployed yet and not tried on hardware.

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

| Endpoint                         | Does                                                                        |
| -------------------------------- | --------------------------------------------------------------------------- |
| `GET /health`                    | Up? Port open, busy, tablet height. Never touches the arm                   |
| `GET /pose`                      | Current x, y, z, r. Reads only                                              |
| `POST /home {"confirm": true}`   | The firmware homing routine. Refused (400) without `confirm`                |
| `POST /move {"x","y","z"}`       | Straight move, workspace-checked                                            |
| `POST /tap {"x","y"}`            | Hover, press, lift                                                          |
| `POST /stop`                     | Interrupt any motion, halt, lift to hover, close the port. Always allowed   |

One request at a time: a second one while the arm moves gets 409. A target outside the workspace
gets 422 and nothing moves (the client raises `WorkspaceError`). Every motion has a server-side
deadline (60 s, homing 120 s): past it the service stops the arm and answers 504. A motion that
fails for any other reason (an un-homed start pose, no reply from the arm) answers 409 or 503 and
also runs the stop path, which closes the port. The next request opens it again and checks the
start pose again.

## Deploy

Nothing can build images yet ([JETSON.md](JETSON.md#deploying-apps-needs-one-of-these-first)).
Once a build host exists:

1. Plug the Dobot into the Jetson and switch it on. The serial entitlement needs the port to
   exist at deploy time. If you unplug and replug the arm, deploy again.
2. Set the tablet settings in the shell you deploy from. `wendy run` fills `${DOBOT_TABLET_Z}`
   etc. in `wendy.json` from the shell's environment, not from `.env`. A setting left unset is
   dropped, and the service then refuses taps.

   ```powershell
   $env:DOBOT_TABLET_Z = "-52.0"   # measured, see "Measure the tablet" below
   ```

3. Copy the driver into the build context, then deploy:

   ```powershell
   python jetson/dobot_service/sync_driver.py
   cd jetson/dobot_service
   wendy run --build-host <build-host> --device wendyos-hackathon-device-5.local --detach --yes
   curl http://169.254.213.32:8070/health
   ```

   `--wait-ready` is refused together with `--build-host` (wendy CLI: "not supported for remote
   builds yet"), so check `/health` yourself after a detached deploy. Without `--detach` the run
   streams the app's logs and waits for port 8070 on its own.

   `<build-host>` is whichever device builds images for us (see JETSON.md). Wendy builds and
   copies only this folder: `sync_driver.py` copies `src/benelux_hack/{__init__,config,dobot}.py`
   into `vendor/` (gitignored). Run it again after changing `dobot.py`.

`wendy.json` asks for host networking, the HTTP port 8070, and the serial port
`{ "type": "serial", "device": "ttyACM0" }`. If the arm shows up on the Jetson as `ttyUSB0`
instead, change both that entitlement and `DOBOT_PORT` in `env`. Our arm's CH9102 chip
(`1A86:55D4`, "USB Single Serial") does show up as `ttyACM0` on the Jetson (kernel log:
`cdc_acm 1-2.4:1.0: ttyACM0: USB ACM device`). To check it is there before deploying, look for
that line, and no `USB disconnect` after it, in
`wendy device os-logs --follow=false --device wendyos-hackathon-device-5.local`.

## Reach it from the laptop

Pick one, then put it in `.env`:

- **USB cable (recommended).** The Jetson's USB network link gives it a link-local address
  (`169.254.x.x`, shown by `wendy discover`): `DOBOT_URL=http://169.254.213.32:8070`. Check that
  address on the day; it can change.
- **Wendy Cloud tunnel.** `wendy cloud tunnel 8070:8070 --device wendyos-hackathon-device-5`
  (needs `wendy cloud login` and the device enrolled), then `DOBOT_URL=http://127.0.0.1:8070`.
  This adds latency, and Ctrl+C still needs the tunnel to be up to reach the service.

Check it without moving anything:

```powershell
curl.exe http://169.254.213.32:8070/health
curl.exe http://169.254.213.32:8070/pose
```

Then run the bench exactly as before: `python scripts/run_tap_bench.py --tapper dobot --yes ...`.
With `DOBOT_URL` set it prints `Dobot service at ...` and taps through the Jetson. The same
`--yes` gate and warning apply.

## Measure the tablet

`scripts/dobot_check.py` still talks to a laptop-connected arm only. With the arm on the Jetson:

- Read the pose to measure `DOBOT_TABLET_Z` (lower the stylus onto the glass by hand, as in
  [DOBOT.md](DOBOT.md)): `curl.exe http://<jetson>:8070/pose`.
- Home: `curl.exe -X POST -H "Content-Type: application/json" -d '{\"confirm\": true}' http://<jetson>:8070/home`.
- Approach check before the first tap: `POST /move` to `{"x": 220, "y": 0, "z": DOBOT_TABLET_Z + 3}`.
  The stylus should stop just above the glass. Then `POST /stop`.

A new tablet height means deploying again (step 2 above).

## Safety

- **Ctrl+C on the laptop** leaves the `with` block in `run_tap_bench.py`, which sends `POST /stop`:
  the service interrupts the move at its next pose poll (within about 50 ms), halts the queue,
  lifts the stylus to hover height and closes the port. The client waits for each request in
  0.1 s steps instead of a blocking socket read, so Ctrl+C should not have to wait for the tap to
  finish on Windows (not yet tried on hardware).
- **If the laptop or the network goes away**, nobody sends `/stop`. The move in progress still
  ends at its target or at its deadline, and the arm then stays where it is. Keep a hand near the
  **power switch at the back of the Dobot's base**: it is the only stop that needs no network.
- `wendy device apps stop dobot-service` (or any container stop) sends SIGTERM, and the service
  runs the same stop path before it exits.
- The service checks every target against the same workspace before sending it, and moves only
  from a pose inside the box. Homing is the one unchecked motion, and it needs `confirm`.

## Switch back to the laptop-connected arm

1. `wendy device apps stop dobot-service` (this frees the port and lifts the stylus).
2. Move the Dobot's USB cable to the laptop.
3. Remove or comment out `DOBOT_URL` in `.env`. Without it, `--tapper dobot` uses the local
   `DobotArm` on `DOBOT_PORT`, exactly as before.

# Jetson Orin Nano (WendyOS)

Our team's Jetson runs WendyOS and is managed with the [Wendy CLI](https://docs.wendy.dev)
(`wendy`). Use it for on-device inference (a small VLM, a detector or the policy). The arms still
plug into a laptop. Every Wendy doc is also available offline: `wendy docs <path>`.

## Connect

1. Plug the Jetson into the laptop by USB-C. It shows up as a USB network adapter
   (a link-local `169.254.x.x` address) plus a serial console port.
2. `wendy discover` lists it. Put its hostname in `.env` as `WENDY_DEVICE=` (see
   [.env.example](../.env.example)), so every `wendy` command targets it.
3. `wendy device info` shows the OS, GPU and power mode. `python scripts/doctor.py` checks that
   the agent is reachable.

## Internet

The Jetson needs internet to pull images and models. First check that `wendy discover` shows
our device's name over the USB adapter (an unenrolled device can't prove its identity), then
join the venue's open network, which sends no password:
`wendy device wifi connect --ssid WLAN-PUB --allow-unverified-device`. Undo it with
`wendy device wifi forget`.

## Deploying apps: needs one of these first

`wendy run` builds a container image, and nothing can build one yet:

- **Docker Desktop on the laptop.** Needs an admin install with WSL2. Building arm64 images on an
  x86 laptop is emulated and slow.
- **Build on the Jetson itself** (`wendy run --build-host <device>`). Needs `wendy cloud login`
  (browser sign-in) and `wendy device build-host enable`. BuildKit isn't on the device yet.

Ask the Wendy team on site which they recommend before installing anything.

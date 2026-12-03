"""Simulated tap bench: a tablet in front of a desktop arm (Dobot Magician sized), no hardware.

`SimTablet.tap(command_mm)` returns the touch in tablet pixels, like the test app does. Where the
stylus lands is the command plus a realistic error:
- systematic mounting error: offset of a few mm, rotation and scale about the tablet centre,
- the arm's own position-dependent error, a smooth field fixed in the arm frame (link-length and
  gear errors, about 1 mm, see `arm_error_mm`), which a bump does not change,
- Gaussian noise per tap (the Dobot's repeatability is about 0.2 mm, plus touch jitter).
`bump()` moves the setup suddenly, like a judge knocking the table. Seeded, so runs repeat.
"""

from __future__ import annotations

import math
import random

from benelux_hack.bench import TABLET_CENTRE_MM, Point, TabletFrame, TabletGeometry

# A 10.1" 1920 x 1200 tablet: 0.1135 mm per pixel, so the screen is about 218 x 136 mm. The real
# bench uses the iPad instead (`bench.IPAD_11`); the sim keeps this one so its numbers stay put.
SIZE_PX = (1920, 1200)
MM_PER_PX = 0.1135
SIM_TABLET = TabletGeometry(SIZE_PX, MM_PER_PX)
# Tablet centre in the arm frame (x forward, y left, mm): inside the Dobot's reach of ~320 mm.
CENTRE_MM: Point = TABLET_CENTRE_MM
# Arm error field: the radial error repeats every RADIAL_PERIOD_MM of reach (elbow/link-length
# errors), the sideways one BASE_HARMONIC times per base turn (base gear eccentricity). Both are
# about one period across the screen: smooth, but not something an affine map can follow.
RADIAL_PERIOD_MM = 120.0
BASE_HARMONIC = 6


def nominal_frame() -> TabletFrame:
    """Where the simulated tablet was meant to be: screen right is arm -y, screen down is arm -x."""
    return SIM_TABLET.frame(CENTRE_MM)


class SimTablet:
    def __init__(
        self,
        seed: int = 0,
        offset_mm: Point = (3.0, -2.0),
        rotation_deg: float = 1.5,
        scale: float = 1.01,
        nonlinearity_mm: float = 0.8,
        noise_mm: float = 0.3,
    ) -> None:
        self.rng = random.Random(seed)
        # The arm's error field has its own seed so it does not shift the noise sequence.
        field_rng = random.Random(f"arm-field-{seed}")
        self.phases = [field_rng.uniform(0.0, 2 * math.pi) for _ in range(3)]
        self.frame = nominal_frame()
        self.offset = offset_mm
        self.rotation = math.radians(rotation_deg)
        self.scale = scale
        self.nonlinearity_mm = nonlinearity_mm
        self.noise_mm = noise_mm

    def arm_error_mm(self, command: Point) -> Point:
        """Where the arm really goes minus `command`: a smooth field in arm coordinates.

        In polar coordinates about the arm base: a radial error that varies with reach and with
        the base angle, and a sideways error from the base gear, both scaled by `nonlinearity_mm`.
        """
        r, theta = math.hypot(*command), math.atan2(command[1], command[0])
        p0, p1, p2 = self.phases
        wave = 2 * math.pi * r / RADIAL_PERIOD_MM
        radial = self.nonlinearity_mm * (0.7 * math.sin(wave + p0) + 0.5 * math.cos(3 * theta + p2))
        sideways = self.nonlinearity_mm * math.sin(BASE_HARMONIC * theta + p1)
        c, s = math.cos(theta), math.sin(theta)
        return (radial * c - sideways * s, radial * s + sideways * c)

    def landing_mm(self, command: Point) -> Point:
        """Where the stylus lands for `command`, before the per-tap noise.

        The arm goes to `command` plus its own error; the tablet's mounting error (offset,
        rotation and scale about the centre) then decides where that is on the screen.
        """
        ex, ey = self.arm_error_mm(command)
        dx, dy = command[0] + ex - CENTRE_MM[0], command[1] + ey - CENTRE_MM[1]
        c, s = math.cos(self.rotation), math.sin(self.rotation)
        x = CENTRE_MM[0] + self.scale * (c * dx - s * dy) + self.offset[0]
        y = CENTRE_MM[1] + self.scale * (s * dx + c * dy) + self.offset[1]
        return (x, y)

    def tap(self, command: Point) -> Point:
        """Tap at `command` (arm mm); returns the touch the screen reports, in pixels."""
        x, y = self.landing_mm(command)
        noisy = (x + self.rng.gauss(0.0, self.noise_mm), y + self.rng.gauss(0.0, self.noise_mm))
        return self.frame.to_px(noisy)

    def bump(self, shift_mm: float = 4.0, rotation_deg: float = 1.0) -> None:
        """Knock the setup: shift `shift_mm` in a random direction, rotate +/- `rotation_deg`."""
        angle = self.rng.uniform(0.0, 2 * math.pi)
        self.offset = (
            self.offset[0] + shift_mm * math.cos(angle),
            self.offset[1] + shift_mm * math.sin(angle),
        )
        self.rotation += math.radians(rotation_deg) * self.rng.choice((-1, 1))

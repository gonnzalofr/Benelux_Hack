"""Simulated tap bench: a tablet in front of a desktop arm (Dobot Magician sized), no hardware.

`SimTablet.tap(command_mm)` returns the touch in tablet pixels, like the test app does. Where the
stylus lands is the command plus a realistic error:
- systematic mounting error: offset of a few mm, rotation and scale about the tablet centre,
- a small smooth position-dependent nonlinearity (arm link-length errors),
- Gaussian noise per tap (the Dobot's repeatability is about 0.2 mm, plus touch jitter).
`bump()` moves the setup suddenly, like a judge knocking the table. Seeded, so runs repeat.
"""

from __future__ import annotations

import math
import random

from benelux_hack.bench import Affine, Point, TabletFrame

# A 10.1" 1920 x 1200 tablet: 0.1135 mm per pixel, so the screen is about 218 x 136 mm.
SIZE_PX = (1920, 1200)
MM_PER_PX = 0.1135
# Tablet centre in the arm frame (x forward, y left, mm): inside the Dobot's reach of ~320 mm.
CENTRE_MM: Point = (220.0, 0.0)


def nominal_frame() -> TabletFrame:
    """Where the tablet was meant to be: screen right is arm -y, screen down is arm -x."""
    cx, cy = SIZE_PX[0] / 2, SIZE_PX[1] / 2
    p = MM_PER_PX
    px_to_mm = Affine(0.0, -p, CENTRE_MM[0] + p * cy, -p, 0.0, CENTRE_MM[1] + p * cx)
    return TabletFrame(px_to_mm, SIZE_PX)


class SimTablet:
    def __init__(
        self,
        seed: int = 0,
        offset_mm: Point = (3.0, -2.0),
        rotation_deg: float = 1.5,
        scale: float = 1.01,
        nonlinearity_mm: float = 0.4,
        noise_mm: float = 0.3,
    ) -> None:
        self.rng = random.Random(seed)
        self.frame = nominal_frame()
        self.offset = offset_mm
        self.rotation = math.radians(rotation_deg)
        self.scale = scale
        self.nonlinearity_mm = nonlinearity_mm
        self.noise_mm = noise_mm

    def landing_mm(self, command: Point) -> Point:
        """Where the stylus lands for `command`, before the per-tap noise."""
        dx, dy = command[0] - CENTRE_MM[0], command[1] - CENTRE_MM[1]
        c, s = math.cos(self.rotation), math.sin(self.rotation)
        x = CENTRE_MM[0] + self.scale * (c * dx - s * dy) + self.offset[0]
        y = CENTRE_MM[1] + self.scale * (s * dx + c * dy) + self.offset[1]
        # Smooth bend, zero at the centre and about `nonlinearity_mm` at the screen edges.
        u = dx / (SIZE_PX[1] * MM_PER_PX / 2)
        v = dy / (SIZE_PX[0] * MM_PER_PX / 2)
        return (x + self.nonlinearity_mm * v * v, y + self.nonlinearity_mm * u * v)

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

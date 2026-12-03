"""The ChArUco calibration board the tablet displays, and the tablet's screen frame.

The board is drawn on the tablet screen, so its geometry is exact: squares are a whole number of
screen pixels and the screen's pixel pitch turns them into millimetres.

Screen frame (all camera results are expressed in it): origin at the screen's top-left pixel,
x to the right, y down, both in millimetres; z = x cross y points INTO the screen, so a point
above the glass has a negative z. Screen pixels map to it with `px_to_mm`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .bench import Point, TabletFrame

DICTIONARY = "DICT_5X5_100"  # cv2.aruco dictionary name for the board's markers


@dataclass(frozen=True)
class BoardSpec:
    """A ChArUco board placed on a screen of `screen_px` pixels with `mm_per_px` pixel pitch."""

    screen_px: tuple[int, int]  # (width, height) of the tablet screen in physical pixels
    mm_per_px: float  # physical pixel pitch, e.g. 25.4 / 264 for a 264 ppi iPad
    squares: tuple[int, int] = (9, 6)  # (columns, rows) of chessboard squares
    margin_px: int = 40  # white border kept clear of the screen edge on every side
    marker_ratio: float = 0.75  # marker side / square side

    @property
    def square_px(self) -> int:
        """Largest whole-pixel square that fits the screen inside the margins."""
        w, h = self.screen_px
        return min(
            (w - 2 * self.margin_px) // self.squares[0], (h - 2 * self.margin_px) // self.squares[1]
        )

    @property
    def marker_px(self) -> int:
        return int(round(self.square_px * self.marker_ratio))

    @property
    def board_px(self) -> tuple[int, int]:
        return (self.square_px * self.squares[0], self.square_px * self.squares[1])

    @property
    def origin_px(self) -> tuple[int, int]:
        """Screen pixel of the board's top-left corner (the board is centred on the screen)."""
        w, h = self.screen_px
        bw, bh = self.board_px
        return ((w - bw) // 2, (h - bh) // 2)

    @property
    def square_mm(self) -> float:
        return self.square_px * self.mm_per_px

    @property
    def marker_mm(self) -> float:
        return self.marker_px * self.mm_per_px

    def px_to_mm(self, x_px: float, y_px: float) -> tuple[float, float]:
        """Screen pixels to the screen frame (mm)."""
        return (x_px * self.mm_per_px, y_px * self.mm_per_px)

    def board_to_screen_mm(self, x_mm: float, y_mm: float) -> tuple[float, float]:
        """A point in the board's own frame (mm from its top-left corner) to the screen frame."""
        ox, oy = self.px_to_mm(*self.origin_px)
        return (ox + x_mm, oy + y_mm)


def ppi_to_mm_per_px(ppi: float) -> float:
    return 25.4 / ppi


# -- results/board.json (written by scripts/board_server.py) ---------------------------------


def spec_from_record(data: dict) -> BoardSpec:
    """The BoardSpec saved in results/board.json."""
    return BoardSpec(
        (int(data["screen_px"][0]), int(data["screen_px"][1])),
        float(data["mm_per_px"]),
        tuple(data.get("squares", (9, 6))),
        int(data.get("margin_px", 40)),
        float(data.get("marker_ratio", 0.75)),
    )


def viewport_problem(data: dict) -> str | None:
    """Why the board in results/board.json may not share the tablet app's viewport, or None.

    The app's normalised coordinates are fractions of its own viewport. If the board page was
    not full screen (Safari's address bar visible) and the app is, or the other way round, the
    two viewports differ by the bar's height and camera positions land ~14 mm off in y.
    """
    if "fullscreen" not in data:
        return (
            "results/board.json does not say whether the board was full screen (it predates "
            "this check): open the board page on the tablet again and tap it"
        )
    if not data["fullscreen"]:
        return (
            "the board page was NOT full screen when results/board.json was saved, so its "
            "viewport is not the full-screen tablet app's (~14 mm off in y). Tap the board page "
            "for full screen (or add it to the Home Screen) and let it save again"
        )
    return None


# -- camera results (screen frame, mm) -> the arm's frame (mm) -------------------------------

# The tablet app reports normalised coordinates (0..1 across its viewport); the tap bench's
# TabletFrame maps them, scaled by frame.size_px, to arm mm (fitted from 4 corner taps,
# results/tablet_frame.json). The screen frame maps to the same normalised coordinates through
# the board's spec, so the two meet there. Both viewports must be the same (viewport_problem).


def screen_mm_to_arm_mm(spec: BoardSpec, frame: TabletFrame, x_mm: float, y_mm: float) -> Point:
    """A point on the glass in the screen frame (mm) to the arm's frame (mm).

    For a point above the glass at screen z (negative), the arm's z is surface_z - z.
    """
    w, h = spec.screen_px
    u, v = x_mm / spec.mm_per_px / w, y_mm / spec.mm_per_px / h
    return frame.to_mm((u * frame.size_px[0], v * frame.size_px[1]))


def check_tablet_frame_scale(
    spec: BoardSpec, frame: TabletFrame, tol: float = 0.05
) -> tuple[float, float]:
    """Pixel pitch (mm/px along screen x and y) implied by the fitted frame; ValueError if off.

    Both frames are rigid millimetres, so the fitted pitch must match `spec.mm_per_px`
    (25.4 / TABLET_PPI) within `tol` on both axes, and the map must flip handedness (the screen
    frame's z points into the glass, the arm's up). A wrong TABLET_PPI or iPad Display Zoom
    breaks both axes; a viewport mismatch (Safari's bar) mostly breaks y.
    """
    m = frame.px_to_mm
    w, h = spec.screen_px
    pitch_x = math.hypot(m.a, m.d) * frame.size_px[0] / w
    pitch_y = math.hypot(m.b, m.e) * frame.size_px[1] / h
    if m.a * m.e - m.b * m.d >= 0:
        raise ValueError("the tablet frame is mirrored: screen and arm axes should flip")
    for axis, pitch in (("x", pitch_x), ("y", pitch_y)):
        if abs(pitch / spec.mm_per_px - 1) > tol:
            raise ValueError(
                f"the tablet frame gives {pitch:.4f} mm/px along screen {axis}, the board "
                f"{spec.mm_per_px:.4f} ({pitch / spec.mm_per_px - 1:+.1%}): check TABLET_PPI, "
                "Display Zoom and that the app and the board page are both full screen"
            )
    return pitch_x, pitch_y

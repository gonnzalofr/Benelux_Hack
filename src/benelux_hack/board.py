"""The ChArUco calibration board the tablet displays, and the tablet's screen frame.

The board is drawn on the tablet screen, so its geometry is exact: squares are a whole number of
screen pixels and the screen's pixel pitch turns them into millimetres.

Screen frame (all camera results are expressed in it): origin at the screen's top-left pixel,
x to the right, y down, both in millimetres; z = x cross y points INTO the screen, so a point
above the glass has a negative z. Screen pixels map to it with `px_to_mm`.
"""

from __future__ import annotations

from dataclasses import dataclass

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

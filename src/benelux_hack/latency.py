"""Camera latency from a clock marker: the tablet shows an ArUco id that encodes the time.

scripts/latency_page.py serves a page that shows marker `id = floor(t_ms / SLOT_MS) % N_IDS` of
DICTIONARY, with `t_ms` the laptop's clock (time.time() in ms, synced over HTTP). A camera frame
that shows id `i` was taken during a slot that started at some `k * PERIOD_MS + i * SLOT_MS`, so
the latency is `now - slot start` folded into [0, PERIOD_MS), minus half a slot (the frame was
taken somewhere inside the 100 ms slot, on average in the middle). Latencies over PERIOD_MS (5 s)
wrap around and cannot be told apart from short ones.

DICT_4X4_50 is not the calibration board's dictionary (DICT_5X5_100), so the two never mix up.
"""

from __future__ import annotations

import math

DICTIONARY = "DICT_4X4_50"
SLOT_MS = 100
N_IDS = 50
PERIOD_MS = SLOT_MS * N_IDS  # 5000: the clock wraps every 5 s


def marker_id(t_ms: float) -> int:
    """The id the page shows at laptop time `t_ms` (ms since the epoch)."""
    return int(math.floor(t_ms / SLOT_MS)) % N_IDS


def latency_ms(seen_id: int, now_ms: float) -> float:
    """Latency (ms) of a frame showing `seen_id`, read at laptop time `now_ms`.

    The slot start before `now_ms` with this id, then + half a slot; in [-SLOT_MS/2, PERIOD_MS -
    SLOT_MS/2). A small negative value means clock or display jitter, not a time machine.
    """
    if not 0 <= seen_id < N_IDS:
        raise ValueError(f"marker id {seen_id} is not a clock id (0..{N_IDS - 1})")
    since_slot_start = (now_ms - seen_id * SLOT_MS) % PERIOD_MS
    return since_slot_start - SLOT_MS / 2


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (q in 0..100) of a non-empty list."""
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def marker_bits(dictionary: str = DICTIONARY) -> list[list[list[int]]]:
    """Each id's marker as rows of 0/1 including the 1-cell black border (1 = white)."""
    import cv2

    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    n = d.markerSize + 2
    out = []
    for i in range(N_IDS):
        img = cv2.aruco.generateImageMarker(d, i, n)  # one pixel per cell
        out.append([[int(v > 127) for v in row] for row in img])
    return out

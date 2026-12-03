"""Clock marker maths (src/benelux_hack/latency.py) and the page's marker bits."""

import pytest

from benelux_hack.latency import (
    N_IDS,
    PERIOD_MS,
    SLOT_MS,
    latency_ms,
    marker_bits,
    marker_id,
    percentile,
)

T0 = 1_764_000_000_000.0  # a laptop time in ms, a multiple of PERIOD_MS
assert T0 % PERIOD_MS == 0


def test_id_steps_every_slot_and_wraps():
    assert marker_id(T0) == 0
    assert marker_id(T0 + SLOT_MS - 0.001) == 0
    assert marker_id(T0 + SLOT_MS) == 1
    assert marker_id(T0 + 49 * SLOT_MS + 99) == 49
    assert marker_id(T0 + PERIOD_MS) == 0


@pytest.mark.parametrize("delay", [0, 37, 120, 480, 1234, 4900])
def test_latency_recovers_delay(delay):
    for shown_at in (T0 + 50, T0 + 4950, T0 + 2550):  # mid-slot, incl. just before the wrap
        seen = marker_id(shown_at)
        assert latency_ms(seen, shown_at + delay) == pytest.approx(delay)


def test_latency_across_the_wrap():
    # id 49 seen just after the clock wrapped to id 0: a short delay, not ~5 s
    assert latency_ms(49, T0 + PERIOD_MS + 10) == pytest.approx(10 + 100 - 50)
    # id 0 seen while the clock shows 49: nearly a full period late
    assert latency_ms(0, T0 + 4950) == pytest.approx(4950 - 50)


def test_latency_is_within_half_slot_and_period():
    for now in range(int(T0), int(T0) + PERIOD_MS, 7):
        for seen in (0, 13, 49):
            assert -SLOT_MS / 2 <= latency_ms(seen, now) < PERIOD_MS - SLOT_MS / 2


def test_latency_rejects_foreign_ids():
    with pytest.raises(ValueError):
        latency_ms(N_IDS, T0)


def test_percentile():
    assert percentile([3, 1, 2], 50) == 2
    assert percentile([0, 10], 90) == pytest.approx(9)
    assert percentile([5], 90) == 5


def test_page_bits_are_detected_as_their_id():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from benelux_hack.latency import DICTIONARY

    det = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY)),
        cv2.aruco.DetectorParameters(),
    )
    bits = marker_bits()
    assert len(bits) == N_IDS
    for i in (0, 7, 49):
        cells = np.array(bits[i], np.uint8) * 255
        assert cells[0].max() == 0 and cells[:, -1].max() == 0  # black border
        img = cv2.resize(cells, None, fx=40, fy=40, interpolation=cv2.INTER_NEAREST)
        img = cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
        _, ids, _ = det.detectMarkers(img)
        assert ids is not None and ids.ravel().tolist() == [i]

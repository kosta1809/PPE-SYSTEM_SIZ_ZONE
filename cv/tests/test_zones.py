import pytest

from cv.zones import (
    Zone,
    ZoneError,
    ZoneMonitor,
    anchor_point,
    bbox_share_in_polygon,
    is_in_zone,
)

SQUARE = Zone(1, "z", ((0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)))


def person_at(x, y, w=100, h=200):
    """Рамка человека, у которого ноги в точке (x, y)."""
    return (x - w / 2, y - h, x + w / 2, y)


def test_feet_inside_and_outside():
    poly = SQUARE.to_pixels(1000, 1000)
    assert is_in_zone(person_at(500, 500), poly)
    assert not is_in_zone(person_at(100, 100), poly)


def test_feet_point_not_center():
    """Голова над зоной, ноги внутри: по ногам человек в зоне, по центру рамки нет."""
    bbox = (450, 100, 550, 740)  # ноги на y=740, центр рамки на y=420
    low_zone = Zone(2, "low", ((0.25, 0.60), (0.75, 0.60), (0.75, 0.80), (0.25, 0.80)))
    poly = low_zone.to_pixels(1000, 1000)  # зона на полу: y от 600 до 800
    assert is_in_zone(bbox, poly, "bottom_center")
    assert not is_in_zone(bbox, poly, "center")


def test_border_counts_as_inside():
    poly = SQUARE.to_pixels(1000, 1000)
    assert is_in_zone(person_at(250, 500), poly)  # ноги ровно на границе


def test_relative_coords_same_verdict_on_720p_and_1080p():
    p720 = SQUARE.to_pixels(1280, 720)
    p1080 = SQUARE.to_pixels(1920, 1080)
    k = 1.5
    feet720 = (640, 360)
    box720 = person_at(*feet720, w=60, h=160)
    box1080 = tuple(v * k for v in box720)
    assert is_in_zone(box720, p720) == is_in_zone(box1080, p1080)
    assert p1080.area == pytest.approx(p720.area * k * k)


def test_bbox_share():
    poly = SQUARE.to_pixels(1000, 1000)
    half_in = (200, 400, 300, 500)  # левая половина x=200..250 снаружи, 250..300 внутри
    assert bbox_share_in_polygon(half_in, poly) == pytest.approx(0.5)
    assert is_in_zone(half_in, poly, "bbox_share", 0.4)
    assert not is_in_zone(half_in, poly, "bbox_share", 0.6)


def test_anchor_point_unknown_method():
    with pytest.raises(ValueError):
        anchor_point((0, 0, 1, 1), "head")


@pytest.mark.parametrize(
    "polygon",
    [
        ((0.1, 0.1), (0.9, 0.1)),  # две точки
        ((0.1, 0.1), (1.5, 0.1), (0.5, 0.9)),  # за пределами 0..1
    ],
)
def test_invalid_zone_rejected(polygon):
    with pytest.raises(ZoneError):
        Zone(1, "bad", polygon)


def test_self_intersecting_polygon_rejected():
    bowtie = Zone(1, "bow", ((0.1, 0.1), (0.9, 0.9), (0.9, 0.1), (0.1, 0.9)))
    with pytest.raises(ZoneError):
        bowtie.to_pixels(100, 100)


def test_unknown_check_type_rejected():
    with pytest.raises(ZoneError):
        Zone(1, "z", ((0, 0), (1, 0), (1, 1)), check_type="always")


# --- задержка входа и ложные срабатывания у границы ---


def test_fast_pass_along_border_gives_no_event():
    m = ZoneMonitor(1, entry_dwell_sec=3, exit_grace_sec=2)
    events = []
    for t, inside in [(0, True), (1, True), (2, False), (3, False), (4, False)]:
        events += m.step(t, {7: inside})
    assert events == []


def test_stay_gives_single_enter_then_exit():
    m = ZoneMonitor(1, entry_dwell_sec=3, exit_grace_sec=2)
    kinds = []
    for t in range(0, 8):
        kinds += [e.kind for e in m.step(t, {7: True})]
    assert kinds == ["enter"]  # один раз, не на каждом кадре
    assert m.entered_tracks() == {7}
    for t in range(8, 12):
        kinds += [e.kind for e in m.step(t, {7: False})]
    assert kinds == ["enter", "exit"]
    assert m.entered_tracks() == set()


def test_short_flicker_does_not_reset_timer():
    m = ZoneMonitor(1, entry_dwell_sec=3, exit_grace_sec=2)
    seq = [(0, True), (1, True), (2, False), (3, True), (4, True)]
    events = []
    for t, inside in seq:
        events += m.step(t, {7: inside})
    assert [e.kind for e in events] == ["enter"]


def test_vanished_track_counts_as_exit():
    m = ZoneMonitor(1, entry_dwell_sec=1, exit_grace_sec=2)
    m.step(0, {7: True})
    assert [e.kind for e in m.step(1, {7: True})] == ["enter"]
    assert m.step(2, {}) == []
    assert [e.kind for e in m.step(4, {})] == ["exit"]

"""Проверяем режимы камеры на подставном детекторе: нейросеть и видео не нужны."""

import numpy as np
import pytest

from cv.pipeline import CameraConfig, FramePipeline
from cv.types import Detection
from cv.zones import Zone

CFG = {
    "cv": {
        "zone_point": "bottom_center",
        "bbox_share_threshold": 0.3,
        "entry_dwell_sec": 3,
        "exit_grace_sec": 2,
        "ppe_overlap_threshold": 0.5,
        "ppe_transition_confirm_sec": 0.5,
        "ppe_unknown_hold_sec": 0.8,
        "ppe_detection_hold_sec": 0.6,
        "ppe_bbox_smoothing_alpha": 0.65,
        "ppe_track_expire_sec": 3.0,
        "helmet_zone": [0.0, 0.4],
        "vest_zone": [0.15, 0.75],
        "boots_zone": [0.55, 1.0],
        "gloves_zone": [0.15, 0.9],
        "goggles_zone": [0.0, 0.4],
        "local_cooldown_sec": 30,
    }
}
FRAME = np.zeros((720, 1280, 3), np.uint8)
ZONE = Zone(5, "Под краном", ((0.4, 0.4), (0.9, 0.4), (0.9, 0.95), (0.4, 0.95)))

# человек без каски стоит в зоне: ноги в (800, 600)
IN_ZONE_NO_HELMET = [
    Detection("person", 0.9, (750, 400, 850, 600), 1),
    Detection("no_helmet", 0.8, (780, 400, 820, 440)),
    Detection("vest", 0.8, (760, 460, 840, 540)),
]
# тот же человек вне зоны: ноги в (100, 600)
OUT_ZONE_NO_HELMET = [
    Detection("person", 0.9, (50, 400, 150, 600), 2),
    Detection("no_helmet", 0.8, (80, 400, 120, 440)),
    Detection("vest", 0.8, (60, 460, 140, 540)),
]


class FakeDetector:
    def __init__(self, dets):
        self.dets = dets

    def detect(self, frame):
        return self.dets


def run(mode, dets, seconds=5, zone=ZONE):
    cam = CameraConfig(1, "cam", mode, [zone] if zone else [])
    pipe = FramePipeline(CFG, FakeDetector(dets), cam)
    events = []
    for t in range(seconds):
        events += pipe.process(FRAME, 1000.0 + t).events
    return events


def types(events):
    return [e["type"] for e in events]


def test_ppe_in_zone_flags_after_dwell_only():
    assert types(run("ppe_in_zone", IN_ZONE_NO_HELMET, seconds=3)) == []  # ещё не 3 секунды
    assert types(run("ppe_in_zone", IN_ZONE_NO_HELMET, seconds=5)) == ["no_ppe_in_zone"]


def test_ppe_in_zone_ignores_person_outside_zone():
    assert run("ppe_in_zone", OUT_ZONE_NO_HELMET, seconds=10) == []


def test_ppe_always_flags_outside_zone_too():
    assert types(run("ppe_always", OUT_ZONE_NO_HELMET, seconds=2)) == ["no_ppe"]


def test_zone_only_reports_entry_without_ppe_check():
    ok = [d for d in IN_ZONE_NO_HELMET if d.role != "no_helmet"] + [
        Detection("helmet", 0.9, (780, 400, 820, 440))
    ]
    assert types(run("zone_only", ok, seconds=5)) == ["person_in_zone"]


def test_disabled_does_nothing():
    assert run("disabled", IN_ZONE_NO_HELMET, seconds=10) == []


def test_same_violation_sent_once_within_cooldown():
    assert len(run("ppe_in_zone", IN_ZONE_NO_HELMET, seconds=20)) == 1


def test_event_contract_fields():
    (ev,) = run("ppe_in_zone", IN_ZONE_NO_HELMET, seconds=5)
    assert set(ev) == {
        "event_id", "camera_id", "zone_id", "zone_name", "type", "missing", "track_id",
        "bbox", "confidence", "ts", "employee_id", "snapshot_key",
    }  # fmt: skip
    assert ev["missing"] == ["helmet"]
    assert ev["zone_id"] == 5 and ev["camera_id"] == 1
    assert all(0.0 <= v <= 1.0 for v in ev["bbox"])  # относительные координаты
    assert ev["ts"].endswith("Z")


def test_new_missing_ppe_roles_reach_event_contract():
    dets = [
        Detection("person", 0.9, (750, 400, 850, 600), 1),
        Detection("no_vest", 0.8, (760, 460, 840, 540)),
        Detection("no_boots", 0.8, (760, 560, 840, 600)),
        Detection("no_gloves", 0.8, (760, 440, 780, 480)),
        Detection("no_goggles", 0.8, (780, 400, 820, 420)),
    ]
    (event,) = run("ppe_always", dets, seconds=2)
    assert event["missing"] == ["vest", "boots", "gloves", "goggles"]


def test_zone_disabled_check_type_skipped():
    z = Zone(5, "off", ZONE.polygon, check_type="disabled")
    assert run("ppe_in_zone", IN_ZONE_NO_HELMET, seconds=10, zone=z) == []


def test_camera_mode_validation():
    with pytest.raises(ValueError):
        CameraConfig(1, "cam", "always_on")


def test_live_reconfigure_without_restart():
    cam = CameraConfig(1, "cam", "ppe_in_zone", [ZONE])
    pipe = FramePipeline(CFG, FakeDetector(IN_ZONE_NO_HELMET), cam)
    ev = []
    for t in range(2):
        ev += pipe.process(FRAME, 1000.0 + t).events
    pipe.set_camera(CameraConfig(1, "cam", "disabled", [ZONE]))
    for t in range(2, 10):
        ev += pipe.process(FRAME, 1000.0 + t).events
    assert ev == []

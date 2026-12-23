"""Regression tests for temporal continuity and live geometry updates."""

from cv.pipeline import CameraConfig, FramePipeline
from cv.tests.test_pipeline import CFG, FRAME, IN_ZONE_NO_HELMET, ZONE, FakeDetector
from cv.zones import Zone, ZoneMonitor


def test_dwell_does_not_include_unobserved_gap():
    monitor = ZoneMonitor(1, entry_dwell_sec=3, exit_grace_sec=2)
    monitor.step(0, {1: True})
    monitor.step(1, {1: True})
    assert monitor.step(60, {1: True}) == []
    assert monitor.entered_tracks() == set()


def test_reappearing_track_after_missing_frame_restarts_pending_dwell():
    monitor = ZoneMonitor(1, entry_dwell_sec=3, exit_grace_sec=2)
    monitor.step(0, {1: True})
    monitor.step(1, {})
    assert monitor.step(3, {1: True}) == []


def test_changed_geometry_resets_dwell_and_cooldown():
    pipe = FramePipeline(
        CFG, FakeDetector(IN_ZONE_NO_HELMET), CameraConfig(1, "test", "zone_only", [ZONE])
    )
    pipe.process(FRAME, 0)
    pipe.process(FRAME, 1)
    changed = Zone(ZONE.id, ZONE.name, ((0.3, 0.3), (0.99, 0.3), (0.99, 0.99), (0.3, 0.99)))
    pipe.set_camera(CameraConfig(1, "test", "zone_only", [changed]))
    assert pipe.process(FRAME, 3).events == []
    assert pipe.process(FRAME, 4).events == []
    assert [e["type"] for e in pipe.process(FRAME, 6).events] == ["person_in_zone"]

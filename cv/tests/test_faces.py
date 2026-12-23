import numpy as np

from cv.pipeline import CameraConfig, FramePipeline
from cv.tests.test_pipeline import CFG, FRAME, IN_ZONE_NO_HELMET, FakeDetector
from cv.zones import Zone


def test_face_matcher_rejects_low_confidence_and_ambiguous_matches() -> None:
    from cv.faces import match_employee

    query = np.zeros(512, dtype=np.float32)
    query[0] = 1
    same = query.copy()
    orthogonal = np.zeros(512, dtype=np.float32)
    orthogonal[1] = 1

    match = match_employee(
        query,
        [(5, same), (6, orthogonal)],
        threshold=0.8,
        margin=0.1,
    )
    assert match is not None and match.employee_id == 5
    assert match_employee(query, [(5, orthogonal)], threshold=0.8, margin=0.1) is None
    assert match_employee(query, [(5, same), (6, same)], threshold=0.8, margin=0.1) is None


def test_recognized_employee_without_zone_access_creates_one_access_event() -> None:
    zone = Zone(
        5,
        "Restricted",
        ((0.4, 0.4), (0.9, 0.4), (0.9, 0.95), (0.4, 0.95)),
        allowed_employee_ids=(20,),
    )
    pipeline = FramePipeline(
        CFG,
        FakeDetector(IN_ZONE_NO_HELMET),
        CameraConfig(1, "cam", "ppe_always", [zone], face_recognition=True),
    )
    events = []
    for second in range(6):
        result = pipeline.process(FRAME, 1_000.0 + second)
        pipeline.add_access_events(result, {1: 21}, FRAME.shape)
        events.extend(result.events)

    access_events = [event for event in events if event["type"] == "unauthorized_in_zone"]
    assert len(access_events) == 1
    assert access_events[0]["employee_id"] == 21
    assert access_events[0]["zone_id"] == 5


def test_recognized_employee_with_zone_access_is_not_flagged() -> None:
    zone = Zone(
        5,
        "Restricted",
        ((0.4, 0.4), (0.9, 0.4), (0.9, 0.95), (0.4, 0.95)),
        allowed_employee_ids=(21,),
    )
    pipeline = FramePipeline(
        CFG,
        FakeDetector(IN_ZONE_NO_HELMET),
        CameraConfig(1, "cam", "ppe_always", [zone], face_recognition=True),
    )
    for second in range(6):
        result = pipeline.process(FRAME, 1_000.0 + second)
        pipeline.add_access_events(result, {1: 21}, FRAME.shape)

    assert not any(event["type"] == "unauthorized_in_zone" for event in result.events)

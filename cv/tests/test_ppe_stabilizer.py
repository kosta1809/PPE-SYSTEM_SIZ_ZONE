from cv.pipeline import CameraConfig, FramePipeline
from cv.tests.test_pipeline import CFG, FRAME, FakeDetector
from cv.types import Detection

PERSON = (100, 100, 200, 400)
VEST = (110, 180, 190, 300)


def frame_detections(vest_role: str | None, bbox=PERSON):
    detections = [Detection("person", 0.95, bbox, track_id=7)]
    if vest_role is not None:
        x1, y1, x2, y2 = bbox
        scale_x = (x2 - x1) / 100
        scale_y = (y2 - y1) / 300
        vest_box = (
            x1 + (VEST[0] - PERSON[0]) * scale_x,
            y1 + (VEST[1] - PERSON[1]) * scale_y,
            x1 + (VEST[2] - PERSON[0]) * scale_x,
            y1 + (VEST[3] - PERSON[1]) * scale_y,
        )
        detections.append(Detection(vest_role, 0.9, vest_box, cls_name=vest_role))
    return detections


def make_pipeline():
    return FramePipeline(
        CFG,
        FakeDetector([]),
        CameraConfig(1, "camera", "ppe_always"),
    )


def test_one_frame_missing_glitch_does_not_change_status_or_create_event():
    pipeline = make_pipeline()
    detector = pipeline.detector

    detector.dets = frame_detections("vest")
    pipeline.process(FRAME, 10.0)
    result = pipeline.process(FRAME, 10.6)
    assert result.persons[0].vest == "ok"

    detector.dets = frame_detections("no_vest")
    glitch = pipeline.process(FRAME, 10.7)
    assert glitch.persons[0].vest == "ok"
    assert glitch.events == []

    detector.dets = frame_detections("vest")
    recovered = pipeline.process(FRAME, 10.8)
    assert recovered.persons[0].vest == "ok"
    assert recovered.events == []


def test_sustained_missing_state_is_confirmed_and_emits_event():
    pipeline = make_pipeline()
    detector = pipeline.detector
    detector.dets = frame_detections("vest")
    pipeline.process(FRAME, 10.0)
    pipeline.process(FRAME, 10.6)

    detector.dets = frame_detections("no_vest")
    first = pipeline.process(FRAME, 10.7)
    confirmed = pipeline.process(FRAME, 11.3)

    assert first.persons[0].vest == "ok"
    assert confirmed.persons[0].vest == "missing"
    assert confirmed.events[0]["missing"] == ["vest"]


def test_equipment_box_survives_brief_miss_and_follows_person_track():
    pipeline = make_pipeline()
    detector = pipeline.detector
    detector.dets = frame_detections("vest")
    pipeline.process(FRAME, 10.0)
    pipeline.process(FRAME, 10.6)

    moved_person = (200, 100, 300, 400)
    detector.dets = frame_detections(None, moved_person)
    result = pipeline.process(FRAME, 10.7)

    vest = next(detection for detection in result.detections if detection.role == "vest")
    assert vest.track_id == 7
    assert vest.bbox == (210.0, 180.0, 290.0, 300.0)
    assert result.persons[0].vest == "ok"


def test_expired_unknown_detection_is_not_shown_or_treated_as_present():
    pipeline = make_pipeline()
    detector = pipeline.detector
    detector.dets = frame_detections("vest")
    pipeline.process(FRAME, 10.0)
    pipeline.process(FRAME, 10.6)

    detector.dets = frame_detections(None)
    result = pipeline.process(FRAME, 11.6)
    assert result.persons[0].vest == "unknown"
    assert not any(detection.role == "vest" for detection in result.detections)

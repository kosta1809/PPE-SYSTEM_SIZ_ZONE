import numpy as np

from cv.overlay import DETECTION_COLORS, draw_overlay
from cv.pipeline import FrameResult
from cv.types import Detection, PersonPPE


def test_overlay_draws_every_ppe_class_with_a_distinct_color() -> None:
    roles = list(DETECTION_COLORS)
    detections = [
        Detection(
            role=role,
            conf=0.9,
            bbox=(
                10 + (index % 3) * 120,
                10 + (index // 3) * 70,
                90 + (index % 3) * 120,
                50 + (index // 3) * 70,
            ),
            cls_name=role,
        )
        for index, role in enumerate(roles)
    ]
    result = FrameResult(
        ts=0,
        detections=detections,
        persons=[],
        events=[],
        in_zone={},
        violating_tracks=set(),
    )

    annotated = draw_overlay(np.zeros((300, 400, 3), dtype=np.uint8), [], result)

    for index, role in enumerate(roles):
        x2 = 90 + (index % 3) * 120
        y2 = 50 + (index // 3) * 70
        assert tuple(annotated[y2 - 1, x2 - 1]) == DETECTION_COLORS[role]
    assert len(set(DETECTION_COLORS.values())) == len(roles)


def test_overlay_only_labels_yolo_detections_without_person_ppe_summary(monkeypatch) -> None:
    labels: list[str] = []
    monkeypatch.setattr(
        "cv.overlay.cv2.putText",
        lambda _image, text, *_args: labels.append(text),
    )
    result = FrameResult(
        ts=0,
        detections=[
            Detection("person", 0.95, (10, 10, 100, 100), 7, "Person"),
            Detection("no_gloves", 0.87, (20, 50, 30, 60), None, "no_gloves"),
        ],
        persons=[
            PersonPPE(
                track_id=7,
                bbox=(10, 10, 100, 100),
                conf=0.95,
                gloves="missing",
            )
        ],
        events=[],
        in_zone={},
        violating_tracks={7},
    )

    draw_overlay(np.zeros((120, 120, 3), dtype=np.uint8), [], result)

    assert labels == ["Person 0.95", "no_gloves 0.87"]


def test_overlay_shows_recognized_employee_name_and_personnel_number(monkeypatch) -> None:
    labels: list[str] = []
    monkeypatch.setattr(
        "cv.overlay.cv2.putText",
        lambda _image, text, *_args: labels.append(text),
    )
    result = FrameResult(
        ts=0,
        detections=[Detection("person", 0.95, (10, 10, 100, 100), 7, "Person")],
        persons=[PersonPPE(track_id=7, bbox=(10, 10, 100, 100), conf=0.95)],
        events=[],
        in_zone={},
        violating_tracks=set(),
        recognized_employees={7: ("Иван Иванов", "emp-001")},
    )

    draw_overlay(np.zeros((120, 120, 3), dtype=np.uint8), [], result)

    assert labels == ["Person 0.95", "Иван Иванов · таб. № emp-001"]

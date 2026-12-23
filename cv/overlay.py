"""Оверлей на кадре: зоны, рамки людей, вердикт. Этот кадр уходит оператору и в почту."""

from __future__ import annotations

import cv2
import numpy as np

from cv.pipeline import FrameResult
from cv.zones import Zone

ZONE = (255, 140, 0)
DETECTION_COLORS = {
    "person": (40, 40, 230),
    "helmet": (230, 70, 30),
    "no_helmet": (0, 150, 255),
    "vest": (60, 210, 70),
    "no_vest": (190, 60, 190),
    "boots": (220, 200, 20),
    "no_boots": (0, 220, 220),
    "gloves": (220, 120, 20),
    "no_gloves": (180, 80, 230),
    "goggles": (140, 80, 20),
    "no_goggles": (100, 210, 210),
}


def draw_overlay(frame: np.ndarray, zones: list[Zone], result: FrameResult) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    layer = out.copy()
    for z in zones:
        pts = np.array([[int(x * w), int(y * h)] for x, y in z.polygon], np.int32)
        color = ZONE if z.check_type != "disabled" else (128, 128, 128)
        cv2.fillPoly(layer, [pts], color)
        cv2.polylines(out, [pts], True, color, 2)
        cv2.putText(out, z.name, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    out = cv2.addWeighted(layer, 0.2, out, 0.8, 0)

    for detection in result.detections:
        x1, y1, x2, y2 = (int(v) for v in detection.bbox)
        color = DETECTION_COLORS.get(detection.role, (255, 255, 255))
        class_name = detection.cls_name or detection.role.replace("_", " ")
        label = f"{class_name} {detection.conf:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label_y = y1 - 7 if y1 >= 22 else y1 + 18
        cv2.putText(out, label, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    people_by_track = {person.track_id: person for person in result.persons}
    for track_id, (full_name, uid) in result.recognized_employees.items():
        person = people_by_track.get(track_id)
        if person is None:
            continue
        x1, y1, _, _ = (int(value) for value in person.bbox)
        label = f"{full_name} · таб. № {uid}"
        label_y = y1 - 25 if y1 >= 40 else y1 + 38
        cv2.putText(
            out,
            label,
            (x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

    return out

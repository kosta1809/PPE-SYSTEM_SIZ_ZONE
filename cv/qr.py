from __future__ import annotations

import hashlib

import cv2
import numpy as np

QR_PREFIX = "ppe-employee:v1:"


def decode_person_qr(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float],
    padding_fraction: float = 0.125,
) -> str | None:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (int(value) for value in bbox)
    padding_x = max(int((x2 - x1) * padding_fraction), 2)
    padding_y = max(int((y2 - y1) * padding_fraction), 2)
    x1 = max(0, x1 - padding_x)
    y1 = max(0, y1 - padding_y)
    x2 = min(width, x2 + padding_x)
    y2 = min(height, y2 + padding_y)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    value, _, _ = cv2.QRCodeDetector().detectAndDecode(crop)
    if not value.startswith(QR_PREFIX):
        return None
    token = value[len(QR_PREFIX) :]
    if not 16 <= len(token) <= 128:
        return None
    return hashlib.sha256(token.encode("ascii", errors="ignore")).hexdigest()

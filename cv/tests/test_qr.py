import hashlib
import re

import cv2

from cv.qr import decode_person_qr


def test_decode_person_qr_returns_hash_for_supported_payload() -> None:
    token = "a" * 32
    image = cv2.QRCodeEncoder_create().encode("ppe-employee:v1:" + token)
    image = cv2.resize(image, (480, 480), interpolation=cv2.INTER_NEAREST)
    image = cv2.copyMakeBorder(image, 32, 32, 32, 32, cv2.BORDER_CONSTANT, value=255)

    decoded = decode_person_qr(image, (0, 0, image.shape[1], image.shape[0]))

    assert decoded == hashlib.sha256(token.encode("ascii")).hexdigest()
    assert re.fullmatch(r"[0-9a-f]{64}", decoded)


def test_decode_person_qr_ignores_invalid_payload() -> None:
    image = cv2.QRCodeEncoder_create().encode("other-system:employee")
    image = cv2.resize(image, (480, 480), interpolation=cv2.INTER_NEAREST)
    image = cv2.copyMakeBorder(image, 32, 32, 32, 32, cv2.BORDER_CONSTANT, value=255)

    assert decode_person_qr(image, (0, 0, image.shape[1], image.shape[0])) is None

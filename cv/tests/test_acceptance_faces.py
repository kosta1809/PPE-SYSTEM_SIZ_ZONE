"""Synthetic geometry only: no face photos/models required."""

from types import SimpleNamespace

import numpy as np

from cv.faces import InsightFaceEngine


def engine_with(*boxes):
    engine = object.__new__(InsightFaceEngine)
    vector = np.zeros(512, dtype=np.float32)
    vector[0] = 1
    faces = [SimpleNamespace(bbox=np.array(box), normed_embedding=vector) for box in boxes]
    engine.app = SimpleNamespace(get=lambda image: faces)
    return engine


def test_multiple_faces_must_not_select_largest_neighbor():
    engine = engine_with((10, 5, 30, 25), (40, 5, 80, 40))
    assert engine.embed_person(np.zeros((200, 100, 3)), (0, 0, 100, 200)) is None


def test_face_outside_upper_body_is_not_assigned():
    engine = engine_with((20, 130, 50, 160))
    assert engine.embed_person(np.zeros((200, 100, 3)), (0, 0, 100, 200)) is None


def test_overlapping_person_box_is_ambiguous_even_with_single_face():
    engine = engine_with((20, 10, 50, 40))
    assert (
        engine.embed_person(
            np.zeros((200, 100, 3)),
            (0, 0, 100, 200),
            competing_bboxes=[(10, 0, 90, 180)],
        )
        is None
    )


def test_single_head_face_without_competing_person_is_accepted():
    engine = engine_with((20, 10, 50, 40))
    result = engine.embed_person(np.zeros((200, 100, 3)), (0, 0, 100, 200))
    assert result is not None and result[0] == 1

"""Synthetic formula checks: these are NOT measured CV accuracy results."""

import pytest

from scripts.evaluate_predictions import detection_metrics, evaluate, face_threshold_sweep


def box(score=None):
    value = {"class": "person", "bbox": [0, 0, 10, 10]}
    if score is not None:
        value["score"] = score
    return value


def test_perfect_detection():
    value = detection_metrics([{"id": "clip:1", "gt": [box()], "pred": [box(0.9)]}])
    assert value["mAP50"] == 1
    assert value["per_class"]["person"]["recall"] == 1


def test_duplicate_and_empty_frame_false_positives_count():
    value = detection_metrics(
        [
            {"id": "clip:1", "gt": [box()], "pred": [box(0.8), box(0.7)]},
            {"id": "clip:2", "gt": [], "pred": [box(0.9)]},
        ]
    )["per_class"]["person"]
    assert (value["tp"], value["fp"], value["fn"]) == (1, 2, 0)
    assert value["AP50"] == 0.5
    assert value["precision"] == pytest.approx(1 / 3)


def test_no_gt_has_no_fabricated_ap_or_recall():
    value = detection_metrics([{"id": "clip:1", "gt": [], "pred": [box(0.9)]}])
    assert value["mAP50"] is None
    assert value["per_class"]["person"]["recall"] is None


def test_missing_prediction_is_false_negative():
    value = detection_metrics([{"id": "clip:1", "gt": [box()], "pred": []}])
    assert value["mAP50"] == 0
    assert value["per_class"]["person"]["fn"] == 1


def test_duplicate_frame_ids_rejected():
    with pytest.raises(ValueError):
        detection_metrics([{"id": "same", "gt": [], "pred": []}] * 2)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -1, 2, True])
def test_invalid_confidences_rejected(score):
    with pytest.raises(ValueError):
        detection_metrics([{"id": "clip:1", "gt": [], "pred": [box(score)]}])


def test_face_sweep_threshold_equality_and_missing_denominator():
    pairs = [
        {"similarity": 0.5, "same_identity": True},
        {"similarity": 0.5, "same_identity": False},
    ]
    rows = face_threshold_sweep(pairs, [0.5, 0.6])
    assert (rows[0]["FAR"], rows[0]["FRR"]) == (1, 0)
    assert (rows[1]["FAR"], rows[1]["FRR"]) == (0, 1)
    assert face_threshold_sweep(pairs[:1], [0.5])[0]["FAR"] is None


def test_non_test_split_rejected():
    with pytest.raises(ValueError):
        evaluate({"dataset_id": "synthetic", "split": "train", "frames": []})

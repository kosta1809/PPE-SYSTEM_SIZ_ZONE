"""Offline evaluator for held-out predictions; never runs or downloads a model.

JSON schema and limitations: docs/evaluation.md. AP50 uses all-point interpolated
precision, not COCO AP@[.50:.95]. Tracking/zone/event metrics are not implemented.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected a finite number")
    if not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return float(value)


def validate_box(item, prediction=False):
    if not isinstance(item["class"], str) or not item["class"]:
        raise ValueError("Class must be a nonempty string")
    box = item["bbox"]
    if len(box) != 4:
        raise ValueError("bbox must be pixel [x1,y1,x2,y2]")
    x1, y1, x2, y2 = map(finite, box)
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid bbox")
    if prediction and not 0 <= finite(item["score"]) <= 1:
        raise ValueError("score must be in [0,1]")


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (union - intersection)


def detection_metrics(frames, score_threshold=0.25):
    if not 0 <= finite(score_threshold) <= 1:
        raise ValueError("score threshold must be in [0,1]")
    seen, classes = set(), set()
    for frame in frames:
        ident = frame["id"]
        if not isinstance(ident, str) or not ident or ident in seen:
            raise ValueError("Frame IDs must be unique nonempty strings")
        seen.add(ident)
        for key in ("gt", "pred"):
            for item in frame[key]:
                validate_box(item, prediction=key == "pred")
                classes.add(item["class"])
    result = {}
    for cls in sorted(classes):
        truth = {f["id"]: [b["bbox"] for b in f["gt"] if b["class"] == cls] for f in frames}
        total = sum(map(len, truth.values()))
        predictions = sorted(
            (
                (b["score"], f["id"], b["bbox"])
                for f in frames
                for b in f["pred"]
                if b["class"] == cls
            ),
            key=lambda row: row[0],
            reverse=True,
        )
        matched, outcomes = set(), []
        for score, ident, box in predictions:
            candidates = [
                (iou(box, target), idx)
                for idx, target in enumerate(truth[ident])
                if (ident, idx) not in matched
            ]
            overlap, idx = max(candidates, default=(0, -1))
            hit = overlap >= 0.5
            if hit:
                matched.add((ident, idx))
            outcomes.append((score, int(hit)))
        tp = fp = 0
        recalls, precisions = [0.0], [0.0]
        for _, hit in outcomes:
            tp += hit
            fp += 1 - hit
            recalls.append(tp / total if total else 0)
            precisions.append(tp / (tp + fp))
        recalls.append(1.0)
        precisions.append(0.0)
        for idx in range(len(precisions) - 2, -1, -1):
            precisions[idx] = max(precisions[idx], precisions[idx + 1])
        ap = (
            sum((recalls[i] - recalls[i - 1]) * precisions[i] for i in range(1, len(recalls)))
            if total
            else None
        )
        selected = [hit for score, hit in outcomes if score >= score_threshold]
        tp, fp = sum(selected), len(selected) - sum(selected)
        result[cls] = {
            "ground_truth_count": total,
            "tp": tp,
            "fp": fp,
            "fn": total - tp,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / total if total else None,
            "AP50": ap,
        }
    aps = [row["AP50"] for row in result.values() if row["AP50"] is not None]
    return {
        "frames": len(frames),
        "score_threshold_for_precision_recall": score_threshold,
        "ap_definition": "IoU>=0.5; all submitted scores; all-point interpolated PR",
        "classes_without_gt": "AP excluded from mean; false positives still reported",
        "mAP50": sum(aps) / len(aps) if aps else None,
        "per_class": result,
    }


def face_threshold_sweep(pairs, thresholds):
    """Accept if similarity >= threshold; thresholds must be chosen on validation."""
    for pair in pairs:
        finite(pair["similarity"])
        if type(pair["same_identity"]) is not bool:
            raise ValueError("same_identity must be a boolean")
    genuine = [p["similarity"] for p in pairs if p["same_identity"]]
    impostor = [p["similarity"] for p in pairs if not p["same_identity"]]
    return [
        {
            "threshold": finite(t),
            "genuine_pairs": len(genuine),
            "impostor_pairs": len(impostor),
            "FAR": sum(s >= t for s in impostor) / len(impostor) if impostor else None,
            "FRR": sum(s < t for s in genuine) / len(genuine) if genuine else None,
        }
        for t in thresholds
    ]


def evaluate(data, score_threshold=0.25):
    if data.get("split") != "test" or not data.get("dataset_id"):
        raise ValueError("Explicit held-out test split and dataset_id are required")
    return {
        "dataset_id": data["dataset_id"],
        "split": data["split"],
        "provenance_status": "user-declared; verify lineage and consent separately",
        "detections": detection_metrics(data.get("frames", []), score_threshold),
        "face_threshold_sweep": face_threshold_sweep(
            data.get("face_pairs", []), data.get("thresholds", [])
        ),
        "MOTA": None,
        "ID_switches": None,
        "zone_boundary_accuracy": None,
        "false_alerts_per_hour": None,
        "Rank1": None,
        "limitations": "No tracking/zone/event matching; no automated consent/split verification",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--score-threshold", type=float, default=0.25)
    args = parser.parse_args()
    content = args.input.read_bytes()
    result = evaluate(json.loads(content), args.score_threshold)
    result["input_sha256"] = hashlib.sha256(content).hexdigest()
    # Exclusive creation prevents replacing a previous experiment by accident.
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print("Wrote evaluation; provenance and consent require separate review")


if __name__ == "__main__":
    main()

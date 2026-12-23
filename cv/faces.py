"""Local face embedding extraction and conservative employee matching."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

log = logging.getLogger(__name__)

EMBEDDING_DIMENSION = 512


@dataclass(frozen=True)
class FaceMatch:
    employee_id: int
    similarity: float


class InsightFaceEngine:
    def __init__(self, config: dict[str, Any], project_root: Path) -> None:
        self.config = config
        root = Path(config["model_root"])
        if not root.is_absolute():
            root = project_root / root
        self.model_dir = root / "models" / config["model_name"]
        self.app = self._load_app()

    def _load_app(self):
        required_models = (
            self.model_dir / self.config["detection_model_file"],
            self.model_dir / self.config["recognition_model_file"],
        )
        missing_models = [path.name for path in required_models if not path.is_file()]
        if missing_models:
            raise RuntimeError(
                f"InsightFace model files are missing from {self.model_dir}: "
                f"{', '.join(missing_models)}. Install the demo weights locally; "
                "the application does not download face models automatically."
            )
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise RuntimeError(
                "Face recognition dependencies are missing; install cv/requirements.txt"
            ) from exc

        analysis = FaceAnalysis(
            name=self.config["model_name"],
            root=str(self.model_dir.parents[1]),
            providers=[self.config["execution_provider"]],
        )
        size = self.config["detection_size"]
        analysis.prepare(ctx_id=-1, det_size=(size, size))
        return analysis

    @staticmethod
    def _embedding(face: Any) -> np.ndarray:
        embedding = np.asarray(face.normed_embedding, dtype=np.float32)
        if embedding.shape != (EMBEDDING_DIMENSION,) or not np.isfinite(embedding).all():
            raise ValueError("InsightFace returned an invalid face embedding")
        norm = float(np.linalg.norm(embedding))
        if norm <= 0:
            raise ValueError("InsightFace returned an empty face embedding")
        return embedding / norm

    def embed_photo(self, image_bytes: bytes) -> np.ndarray:
        encoded = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Uploaded image is not a valid JPEG or PNG")
        faces = self.app.get(image)
        if len(faces) != 1:
            raise ValueError("Reference photo must contain exactly one detectable face")
        return self._embedding(faces[0])

    def embed_person(
        self,
        frame: np.ndarray,
        bbox: tuple[float, float, float, float],
        *,
        competing_bboxes: list[tuple[float, float, float, float]] | None = None,
    ) -> np.ndarray | None:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = (int(value) for value in bbox)
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        faces = self.app.get(frame[y1:y2, x1:x2])
        # A crop is not ownership evidence: reject ambiguity, never choose the largest face.
        if len(faces) != 1:
            return None
        face = faces[0]
        coords = np.asarray(face.bbox, dtype=float)
        if coords.shape != (4,) or not np.isfinite(coords).all():
            return None
        fx1, fy1, fx2, fy2 = coords
        if not (0 <= fx1 < fx2 <= x2 - x1 and 0 <= fy1 < fy2 <= y2 - y1):
            return None
        # Conservative head-region heuristic, not a validated pose association method.
        if (fy1 + fy2) / 2 > (y2 - y1) * 0.4:
            return None
        global_face = (x1 + fx1, y1 + fy1, x1 + fx2, y1 + fy2)
        for other in competing_bboxes or []:
            ox1, oy1, ox2, oy2 = other
            if min(global_face[2], ox2) > max(global_face[0], ox1) and min(
                global_face[3], oy2
            ) > max(global_face[1], oy1):
                return None
        return self._embedding(face)


def match_employee(
    query: np.ndarray,
    profiles: list[tuple[int, np.ndarray]],
    *,
    threshold: float,
    margin: float,
) -> FaceMatch | None:
    if not profiles:
        return None
    normalized_query = np.asarray(query, dtype=np.float32)
    if normalized_query.shape != (EMBEDDING_DIMENSION,) or not np.isfinite(normalized_query).all():
        raise ValueError("Face query embedding must be a finite 512-vector")
    norm = float(np.linalg.norm(normalized_query))
    if norm <= 0:
        raise ValueError("Face query embedding must not be empty")
    normalized_query = normalized_query / norm

    best_by_employee: dict[int, float] = {}
    for employee_id, profile in profiles:
        vector = np.asarray(profile, dtype=np.float32)
        if vector.shape != (EMBEDDING_DIMENSION,) or not np.isfinite(vector).all():
            log.warning(
                "Ignoring invalid employee face embedding",
                extra={"employee_id": employee_id},
            )
            continue
        vector_norm = float(np.linalg.norm(vector))
        if vector_norm <= 0:
            continue
        similarity = float(np.dot(normalized_query, vector / vector_norm))
        best_by_employee[employee_id] = max(
            similarity,
            best_by_employee.get(employee_id, -1.0),
        )

    ranked = sorted(best_by_employee.items(), key=lambda item: item[1], reverse=True)
    if not ranked or ranked[0][1] < threshold:
        return None
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < margin:
        return None
    return FaceMatch(employee_id=ranked[0][0], similarity=ranked[0][1])

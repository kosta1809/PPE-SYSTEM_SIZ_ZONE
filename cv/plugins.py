"""CV detection module plugin contract and local registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from cv.types import Detection


@dataclass(frozen=True)
class Violation:
    type: str
    confidence: float
    bbox: tuple[float, float, float, float]
    track_id: int | None = None
    metadata: dict[str, Any] | None = None


class DetectionModule(ABC):
    name: str

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect objects in one frame."""

    @abstractmethod
    def check_violation(
        self,
        detections: list[Detection],
        config: Any,
    ) -> list[Violation]:
        """Convert detections and camera configuration into violations."""


class ModuleRegistry:
    def __init__(self) -> None:
        self._modules: dict[str, DetectionModule] = {}

    def register(self, module: DetectionModule) -> None:
        if not module.name:
            raise ValueError("Plugin name must not be empty")
        self._modules[module.name] = module

    def get(self, name: str) -> DetectionModule:
        if name not in self._modules:
            raise KeyError(f"Unknown CV module: {name}")
        return self._modules[name]

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._modules))


class PPEDetectionModule(DetectionModule):
    name = "ppe"

    def __init__(self, detector: Any) -> None:
        self.detector = detector

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return self.detector.detect(frame)

    def check_violation(
        self,
        detections: list[Detection],
        config: Any,
    ) -> list[Violation]:
        violating_roles = {
            "no_helmet",
            "no_vest",
            "no_boots",
            "no_gloves",
            "no_goggles",
        }
        return [
            Violation(
                type=detection.role,
                confidence=detection.conf,
                bbox=detection.bbox,
                track_id=detection.track_id,
            )
            for detection in detections
            if detection.role in violating_roles
        ]

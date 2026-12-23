"""Обёртка над Ultralytics: детекция людей и СИЗ + трекинг (ByteTrack/BoT-SORT)."""

from __future__ import annotations

import logging
import re
from typing import Any, Protocol

import numpy as np

from cv.types import Detection

log = logging.getLogger("cv.detector")


class DetectorLike(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...


def norm_name(name: str) -> str:
    """'No Helmet', 'no_helmet' и 'NO-HELMET' дают один и тот же ключ."""
    return re.sub(r"[\s_]+", "-", name.strip().lower())


def roles_for(names: dict[int, str], class_map: dict[str, list[str]]) -> dict[int, str]:
    """Сопоставляет id классов модели ролям из config.yaml. Неизвестные классы пропускаются."""
    lookup = {norm_name(alias): role for role, aliases in class_map.items() for alias in aliases}
    return {i: lookup[norm_name(n)] for i, n in names.items() if norm_name(n) in lookup}


class Detector:
    def __init__(self, cfg: dict[str, Any]) -> None:
        from ultralytics import YOLO  # импорт здесь: тестам остального кода ultralytics не нужен

        m = cfg["models"]
        self._m = m
        self.ppe_model = YOLO(m["ppe_detector"])
        self.ppe_roles = roles_for(self.ppe_model.names, cfg["classes"])
        skipped = sorted(n for i, n in self.ppe_model.names.items() if i not in self.ppe_roles)
        log.info(
            "модель СИЗ загружена",
            extra={"data": {"classes": self.ppe_model.names, "ignored": skipped}},
        )
        self.has_person = "person" in self.ppe_roles.values()
        self.person_model = None
        if not self.has_person:
            log.warning("в модели СИЗ нет класса person, подключаю %s", m["person_fallback"])
            self.person_model = YOLO(m["person_fallback"])

    def _kw(self) -> dict[str, Any]:
        m = self._m
        return {
            "conf": m["conf"],
            "iou": m["nms_iou"],
            "imgsz": m["imgsz"],
            "half": m["half"],
            "max_det": m["max_det"],
            "device": None if m["device"] == "auto" else m["device"],
            "verbose": False,
        }

    @staticmethod
    def _parse(result: Any, roles: dict[int, str]) -> list[Detection]:
        out: list[Detection] = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(cls)
        for b, c, s, tid in zip(xyxy, cls, conf, ids, strict=True):
            role = roles.get(int(c))
            if role is None:
                continue
            out.append(
                Detection(
                    role=role,  # type: ignore[arg-type]
                    conf=float(s),
                    bbox=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    track_id=None if tid is None else int(tid),
                    cls_name=result.names[int(c)],
                )
            )
        return out

    def detect(self, frame: np.ndarray) -> list[Detection]:
        kw = self._kw()
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if "quantize" in DEFAULT_CFG_DICT:
            kw["quantize"] = 16 if kw.pop("half") else 32
        tracker = self._m["tracker"]
        if self.has_person:
            res = self.ppe_model.track(frame, persist=True, tracker=tracker, **kw)[0]
            return self._parse(res, self.ppe_roles)
        ppe = self._parse(self.ppe_model.predict(frame, **kw)[0], self.ppe_roles)
        people = self.person_model.track(  # type: ignore[union-attr]
            frame, persist=True, tracker=tracker, classes=[0], **kw
        )[0]
        return ppe + self._parse(people, {0: "person"})

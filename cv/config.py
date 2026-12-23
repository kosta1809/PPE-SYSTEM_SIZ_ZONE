"""Загрузка config.yaml и настройка JSON-логов."""

from __future__ import annotations

import json
import logging
import math
import random
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cv_config = config.get("cv") if isinstance(config, dict) else None
    analysis_fps = cv_config.get("analysis_fps") if isinstance(cv_config, dict) else None
    if (
        isinstance(analysis_fps, bool)
        or not isinstance(analysis_fps, (int, float))
        or not math.isfinite(analysis_fps)
        or analysis_fps < 0
    ):
        raise ValueError("config.yaml 'cv.analysis_fps' must be zero or a positive number")
    return config


class JsonFormatter(logging.Formatter):
    """Одна строка JSON на запись. Поле extra={"data": {...}} кладётся в запись как есть."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        data = getattr(record, "data", None)
        if data:
            payload.update(data)
        # Preserve known diagnostic fields without serializing arbitrary extras/secrets.
        for key in ("camera_id", "worker_id", "error_type"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(level: str = "INFO", file: str | Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if file:
        Path(file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(file, encoding="utf-8"))
    for h in handlers:
        h.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=handlers, force=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass

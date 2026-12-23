"""Общие типы CV-модуля."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Role = Literal[
    "person",
    "helmet",
    "no_helmet",
    "vest",
    "no_vest",
    "boots",
    "no_boots",
    "gloves",
    "no_gloves",
    "goggles",
    "no_goggles",
]
Status = Literal["ok", "missing", "unknown"]

BBox = tuple[float, float, float, float]  # x1, y1, x2, y2 в пикселях кадра


@dataclass(frozen=True)
class Detection:
    role: Role
    conf: float
    bbox: BBox
    track_id: int | None = None
    cls_name: str = ""


@dataclass
class PersonPPE:
    """Человек и вердикт по его СИЗ."""

    track_id: int | None
    bbox: BBox
    conf: float
    helmet: Status = "unknown"
    vest: Status = "unknown"
    boots: Status = "unknown"
    gloves: Status = "unknown"
    goggles: Status = "unknown"
    equipment: dict[str, Detection | None] = field(default_factory=dict)

    @property
    def missing(self) -> list[str]:
        out = []
        if self.helmet == "missing":
            out.append("helmet")
        if self.vest == "missing":
            out.append("vest")
        if self.boots == "missing":
            out.append("boots")
        if self.gloves == "missing":
            out.append("gloves")
        if self.goggles == "missing":
            out.append("goggles")
        return out

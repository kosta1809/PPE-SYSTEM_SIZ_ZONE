"""Опасные зоны: геометрия и защита от ложных срабатываний у границы.

Координаты зон хранятся в долях кадра (0..1), поэтому одна и та же зона работает
на 720p и на 1080p. Перед проверкой полигон переводится в пиксели текущего кадра.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from shapely.geometry import Point, Polygon
from shapely.geometry import box as shapely_box

from cv.types import BBox

CHECK_TYPES = ("ppe_in_zone", "zone_only", "disabled")
ZONE_POINT_METHODS = ("bottom_center", "center", "bbox_share")


class ZoneError(ValueError):
    """Зона задана неверно."""


@dataclass(frozen=True)
class Zone:
    id: int
    name: str
    polygon: tuple[tuple[float, float], ...]  # точки в долях кадра, 0..1
    check_type: str = "ppe_in_zone"
    allowed_employee_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.check_type not in CHECK_TYPES:
            raise ZoneError(f"check_type должен быть одним из {CHECK_TYPES}")
        if len(self.polygon) < 3:
            raise ZoneError("в полигоне должно быть минимум 3 точки")
        for x, y in self.polygon:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ZoneError(
                    f"координаты зоны должны быть в диапазоне 0..1, получено ({x}, {y})"
                )

    def to_pixels(self, width: int, height: int) -> Polygon:
        poly = Polygon([(x * width, y * height) for x, y in self.polygon])
        if not poly.is_valid or poly.area <= 0:
            raise ZoneError(f"зона {self.id} ({self.name}): полигон самопересекается или вырожден")
        return poly

    @classmethod
    def from_dict(cls, d: dict) -> Zone:
        return cls(
            id=int(d["id"]),
            name=str(d.get("name", f"zone-{d['id']}")),
            polygon=tuple((float(x), float(y)) for x, y in d["polygon"]),
            check_type=str(d.get("check_type", "ppe_in_zone")),
            allowed_employee_ids=tuple(int(value) for value in d.get("allowed_employee_ids", [])),
        )


def anchor_point(bbox: BBox, method: str = "bottom_center") -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    if method == "bottom_center":
        return ((x1 + x2) / 2, y2)
    if method == "center":
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    raise ValueError(f"неизвестный метод точки: {method}")


def bbox_share_in_polygon(bbox: BBox, poly: Polygon) -> float:
    """Какая доля площади рамки лежит внутри полигона."""
    box = shapely_box(*bbox)
    if box.area <= 0:
        return 0.0
    return poly.intersection(box).area / box.area


def is_in_zone(
    bbox: BBox, poly: Polygon, method: str = "bottom_center", share_threshold: float = 0.3
) -> bool:
    """Находится ли человек в зоне. Граница полигона считается зоной."""
    if method == "bbox_share":
        return bbox_share_in_polygon(bbox, poly) >= share_threshold
    x, y = anchor_point(bbox, method)
    return bool(poly.covers(Point(x, y)))


def distance_to_border_px(bbox: BBox, poly: Polygon, method: str = "bottom_center") -> float:
    """Расстояние от точки человека до границы зоны в пикселях (для метрики «±10 px»)."""
    x, y = anchor_point(bbox, "bottom_center" if method == "bbox_share" else method)
    return float(poly.exterior.distance(Point(x, y)))


@dataclass(frozen=True)
class ZoneEvent:
    kind: str  # "enter" | "exit"
    zone_id: int
    track_id: int
    ts: float


@dataclass
class _TrackState:
    inside_since: float | None = None
    outside_since: float | None = None
    entered: bool = False
    last_observed: float | None = None


@dataclass
class ZoneMonitor:
    """Следит за людьми в одной зоне и решает, когда это настоящий вход.

    Вход засчитывается, когда человек пробыл в зоне не меньше `entry_dwell_sec`.
    Короткие выходы за границу (меньше `exit_grace_sec`) не сбрасывают таймер,
    поэтому дрожание рамки на границе не плодит события. Человек, который быстро прошёл
    вдоль границы, до порога не дотягивает и события не создаёт.
    """

    zone_id: int
    entry_dwell_sec: float = 3.0
    exit_grace_sec: float = 2.0
    max_observation_gap_sec: float = 2.5
    _states: dict[int, _TrackState] = field(default_factory=dict)

    def step(self, ts: float, inside_by_track: dict[int, bool]) -> list[ZoneEvent]:
        """Один анализируемый кадр. `inside_by_track`: track_id -> в зоне ли сейчас.

        Треки, которых нет в словаре, считаются вне зоны (человек пропал из кадра).
        """
        events: list[ZoneEvent] = []
        for tid in inside_by_track:
            self._states.setdefault(tid, _TrackState())
        for tid, st in list(self._states.items()):
            inside = inside_by_track.get(tid, False)
            if tid in inside_by_track:
                if st.last_observed is not None and (
                    ts < st.last_observed or ts - st.last_observed > self.max_observation_gap_sec
                ):
                    st = self._states[tid] = _TrackState()
                st.last_observed = ts
            elif not st.entered:
                # Missing detections are not evidence of continuous presence.
                st.inside_since = None
            if inside:
                if st.outside_since is not None and ts - st.outside_since >= self.exit_grace_sec:
                    st.inside_since = None
                    st.entered = False
                st.outside_since = None
                if st.inside_since is None:
                    st.inside_since = ts
                if not st.entered and ts - st.inside_since >= self.entry_dwell_sec:
                    st.entered = True
                    events.append(ZoneEvent("enter", self.zone_id, tid, ts))
            else:
                if st.outside_since is None:
                    st.outside_since = ts
                if ts - st.outside_since >= self.exit_grace_sec:
                    if st.entered:
                        events.append(ZoneEvent("exit", self.zone_id, tid, ts))
                    del self._states[tid]
        return events

    def entered_tracks(self) -> set[int]:
        """Треки, которые уже засчитаны как вошедшие и ещё не вышли."""
        return {tid for tid, st in self._states.items() if st.entered}

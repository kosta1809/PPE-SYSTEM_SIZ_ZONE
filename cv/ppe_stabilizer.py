"""Temporal hysteresis for PPE states and equipment boxes attached to tracked people."""

from __future__ import annotations

from dataclasses import dataclass

from cv.types import Detection, PersonPPE, Status

EQUIPMENT_ROLES = {
    "helmet": ("helmet", "no_helmet"),
    "vest": ("vest", "no_vest"),
    "boots": ("boots", "no_boots"),
    "gloves": ("gloves", "no_gloves"),
    "goggles": ("goggles", "no_goggles"),
}


@dataclass
class _ItemState:
    status: Status = "unknown"
    candidate: Status | None = None
    candidate_since: float = 0.0
    candidate_last_seen: float = 0.0
    candidate_hits: int = 0
    last_confirmed: float = 0.0
    relative_box: tuple[float, float, float, float] | None = None
    box_role: str | None = None
    box_confidence: float = 0.0
    box_class_name: str = ""
    box_last_seen: float = 0.0


class PPEStabilizer:
    def __init__(self, config: dict) -> None:
        self.transition_confirm_sec = float(config["ppe_transition_confirm_sec"])
        self.unknown_hold_sec = float(config["ppe_unknown_hold_sec"])
        self.detection_hold_sec = float(config["ppe_detection_hold_sec"])
        self.bbox_alpha = float(config["ppe_bbox_smoothing_alpha"])
        self.track_expire_sec = float(config["ppe_track_expire_sec"])
        self._tracks: dict[int, dict[str, _ItemState]] = {}
        self._last_track_seen: dict[int, float] = {}

    @staticmethod
    def _relative_box(
        detection: Detection,
        person: PersonPPE,
    ) -> tuple[float, float, float, float] | None:
        x1, y1, x2, y2 = person.bbox
        width, height = x2 - x1, y2 - y1
        if width <= 0 or height <= 0:
            return None
        dx1, dy1, dx2, dy2 = detection.bbox
        return (
            (dx1 - x1) / width,
            (dy1 - y1) / height,
            (dx2 - x1) / width,
            (dy2 - y1) / height,
        )

    def _remember_box(
        self,
        state: _ItemState,
        detection: Detection,
        person: PersonPPE,
        ts: float,
    ) -> None:
        relative = self._relative_box(detection, person)
        if relative is None:
            return
        if state.box_role == detection.role and state.relative_box is not None:
            alpha = self.bbox_alpha
            relative = tuple(
                alpha * new + (1 - alpha) * old
                for old, new in zip(state.relative_box, relative, strict=True)
            )
        state.relative_box = relative
        state.box_role = detection.role
        state.box_confidence = detection.conf
        state.box_class_name = detection.cls_name
        state.box_last_seen = ts

    def _observe(
        self,
        item: str,
        state: _ItemState,
        person: PersonPPE,
        ts: float,
    ) -> None:
        observed: Status = getattr(person, item)
        detection = person.equipment.get(item)
        if observed == "unknown":
            if (
                state.candidate is not None
                and ts - state.candidate_last_seen > self.unknown_hold_sec
            ):
                state.candidate = None
                state.candidate_hits = 0
            return

        if observed == state.status:
            state.candidate = None
            state.candidate_hits = 0
            state.last_confirmed = ts
            if detection is not None:
                self._remember_box(state, detection, person, ts)
            return

        if state.candidate != observed:
            state.candidate = observed
            state.candidate_since = ts
            state.candidate_last_seen = ts
            state.candidate_hits = 1
            return

        state.candidate_last_seen = ts
        state.candidate_hits += 1
        if state.candidate_hits >= 2 and ts - state.candidate_since >= self.transition_confirm_sec:
            state.status = observed
            state.last_confirmed = ts
            state.relative_box = None
            state.box_role = None
            state.candidate = None
            state.candidate_hits = 0
            if detection is not None:
                self._remember_box(state, detection, person, ts)

    def _display_detection(
        self,
        item: str,
        state: _ItemState,
        person: PersonPPE,
        ts: float,
    ) -> Detection | None:
        if state.status == "unknown" or state.relative_box is None:
            return None
        if ts - state.last_confirmed > self.unknown_hold_sec:
            state.status = "unknown"
            state.relative_box = None
            state.box_role = None
            return None
        if ts - state.box_last_seen > self.detection_hold_sec:
            return None

        role = EQUIPMENT_ROLES[item][0 if state.status == "ok" else 1]
        if state.box_role != role:
            return None
        x1, y1, x2, y2 = person.bbox
        width, height = x2 - x1, y2 - y1
        rx1, ry1, rx2, ry2 = state.relative_box
        return Detection(
            role=role,  # type: ignore[arg-type]
            conf=state.box_confidence,
            bbox=(
                x1 + rx1 * width,
                y1 + ry1 * height,
                x1 + rx2 * width,
                y1 + ry2 * height,
            ),
            track_id=person.track_id,
            cls_name=state.box_class_name,
        )

    def apply(self, persons: list[PersonPPE], ts: float) -> list[Detection]:
        tracked_ids = {person.track_id for person in persons if person.track_id is not None}
        for track_id in list(self._tracks):
            if (
                track_id not in tracked_ids
                and ts - self._last_track_seen[track_id] > self.track_expire_sec
            ):
                del self._tracks[track_id]
                del self._last_track_seen[track_id]

        stable_detections: list[Detection] = []
        for person in persons:
            if person.track_id is None:
                stable_detections.extend(
                    detection for detection in person.equipment.values() if detection is not None
                )
                continue

            track_id = person.track_id
            self._last_track_seen[track_id] = ts
            states = self._tracks.setdefault(
                track_id,
                {item: _ItemState() for item in EQUIPMENT_ROLES},
            )
            for item, state in states.items():
                self._observe(item, state, person, ts)
                detection = self._display_detection(item, state, person, ts)
                setattr(person, item, state.status)
                if detection is not None:
                    stable_detections.append(detection)
        return stable_detections

"""Один кадр -> события нарушений. Не знает ни про RTSP, ни про очередь: это чистая логика."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from cv.detector import DetectorLike
from cv.ppe_check import associate
from cv.ppe_stabilizer import PPEStabilizer
from cv.types import Detection, PersonPPE
from cv.zones import Zone, ZoneMonitor, is_in_zone

log = logging.getLogger("cv.pipeline")

MODES = ("ppe_always", "ppe_in_zone", "zone_only", "disabled")


@dataclass
class CameraConfig:
    camera_id: int
    name: str
    mode: str
    zones: list[Zone] = field(default_factory=list)
    face_recognition: bool = False
    qr_recognition: bool = False

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode должен быть одним из {MODES}")


@dataclass
class FrameResult:
    ts: float
    detections: list[Detection]
    persons: list[PersonPPE]
    events: list[dict[str, Any]]
    in_zone: dict[int, set[int]]  # zone_id -> track_id, засчитанные как «в зоне»
    violating_tracks: set[int | None]
    recognized_employees: dict[int, tuple[str, str]] = field(default_factory=dict)


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class FramePipeline:
    def __init__(self, cfg: dict[str, Any], detector: DetectorLike, camera: CameraConfig) -> None:
        self.cv = cfg["cv"]
        self.detector = detector
        self.camera = camera
        self._ppe_stabilizer = PPEStabilizer(self.cv)
        self._monitors: dict[int, ZoneMonitor] = {}
        self._last_sent: dict[tuple, float] = {}
        self._zone_definitions: dict[int, Zone] = {}
        self.set_camera(camera)

    def set_camera(self, camera: CameraConfig) -> None:
        """Apply configuration; retain dwell only for unchanged zone semantics."""
        previous_mode = self.camera.mode
        self.camera = camera
        definitions = {z.id: z for z in self._active_zones()}
        active = set(definitions)
        changed = {
            zid
            for zid in active
            if self._zone_definitions.get(zid) != definitions[zid] or previous_mode != camera.mode
        }
        for zid in list(self._monitors):
            if zid not in active or zid in changed:
                del self._monitors[zid]
        if changed or set(self._zone_definitions) != active or previous_mode != camera.mode:
            self._last_sent.clear()
        self._zone_definitions = definitions
        for zid in active:
            self._monitors.setdefault(
                zid,
                ZoneMonitor(
                    zone_id=zid,
                    entry_dwell_sec=self.cv["entry_dwell_sec"],
                    exit_grace_sec=self.cv["exit_grace_sec"],
                    max_observation_gap_sec=self.cv.get("max_observation_gap_sec", 2.5),
                ),
            )

    def _active_zones(self) -> list[Zone]:
        if self.camera.mode == "disabled":
            return []
        if self.camera.mode == "ppe_always" and not (
            self.camera.face_recognition or self.camera.qr_recognition
        ):
            return []
        return [z for z in self.camera.zones if z.check_type != "disabled"]

    def _zone_kind(self, zone: Zone) -> str:
        """Что проверять в зоне: режим камеры zone_only перекрывает настройку зоны."""
        return "zone_only" if self.camera.mode == "zone_only" else zone.check_type

    def _cooldown_ok(self, key: tuple, ts: float) -> bool:
        last = self._last_sent.get(key)
        if last is not None and ts - last < self.cv["local_cooldown_sec"]:
            return False
        self._last_sent[key] = ts
        return True

    def _event(
        self,
        etype: str,
        ts: float,
        frame_shape: tuple[int, ...],
        p: PersonPPE,
        zone: Zone | None,
        missing: list[str],
    ) -> dict[str, Any]:
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = p.bbox
        return {
            "event_id": str(uuid.uuid4()),
            "camera_id": self.camera.camera_id,
            "zone_id": zone.id if zone else None,
            "zone_name": zone.name if zone else None,
            "type": etype,
            "missing": missing,
            "track_id": p.track_id,
            "bbox": [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)],
            "confidence": round(p.conf, 3),
            "ts": _iso(ts),
            "employee_id": None,
            "snapshot_key": None,
        }

    def process(self, frame: np.ndarray, ts: float) -> FrameResult:
        mode = self.camera.mode
        if mode == "disabled":
            return FrameResult(ts, [], [], [], {}, set())

        dets = self.detector.detect(frame)
        persons = associate(dets, self.cv)
        ppe_detections = self._ppe_stabilizer.apply(persons, ts)
        dets = [d for d in dets if d.role == "person"] + ppe_detections
        h, w = frame.shape[:2]
        events: list[dict[str, Any]] = []
        violating: set[int | None] = set()
        in_zone: dict[int, set[int]] = {}

        if mode == "ppe_always":
            for p in persons:
                if p.missing and self._cooldown_ok(("no_ppe", None, p.track_id), ts):
                    events.append(self._event("no_ppe", ts, frame.shape, p, None, p.missing))
                if p.missing:
                    violating.add(p.track_id)

        for zone in self._active_zones():
            poly = zone.to_pixels(w, h)
            tracked = [p for p in persons if p.track_id is not None]
            inside = {
                p.track_id: is_in_zone(
                    p.bbox, poly, self.cv["zone_point"], self.cv["bbox_share_threshold"]
                )
                for p in tracked
            }
            monitor = self._monitors[zone.id]
            zone_events = monitor.step(ts, inside)  # type: ignore[arg-type]
            by_track = {p.track_id: p for p in tracked}
            in_zone[zone.id] = monitor.entered_tracks()
            kind = self._zone_kind(zone)

            for ze in zone_events:
                p = by_track.get(ze.track_id)
                if (
                    mode != "ppe_always"
                    and ze.kind == "enter"
                    and kind == "zone_only"
                    and p is not None
                ):
                    if self._cooldown_ok(("person_in_zone", zone.id, ze.track_id), ts):
                        events.append(self._event("person_in_zone", ts, frame.shape, p, zone, []))
            if kind == "ppe_in_zone" and mode != "ppe_always":
                for tid in monitor.entered_tracks():
                    p = by_track.get(tid)
                    if p is not None and p.missing:
                        violating.add(tid)
                        if self._cooldown_ok(("no_ppe_in_zone", zone.id, tid), ts):
                            events.append(
                                self._event("no_ppe_in_zone", ts, frame.shape, p, zone, p.missing)
                            )

        log.info(
            "решение по кадру",
            extra={
                "data": {
                    "camera_id": self.camera.camera_id,
                    "ts": _iso(ts),
                    "persons": [
                        {
                            "track": p.track_id,
                            "helmet": p.helmet,
                            "vest": p.vest,
                            "boots": p.boots,
                            "gloves": p.gloves,
                            "goggles": p.goggles,
                        }
                        for p in persons
                    ],
                    "in_zone": {str(k): sorted(v) for k, v in in_zone.items()},
                    "events": [e["type"] for e in events],
                }
            },
        )
        return FrameResult(ts, dets, persons, events, in_zone, violating)

    def add_access_events(
        self,
        result: FrameResult,
        recognized_by_track: dict[int, int],
        frame_shape: tuple[int, ...],
    ) -> None:
        persons = {person.track_id: person for person in result.persons}
        for zone in self._active_zones():
            permitted = set(zone.allowed_employee_ids)
            for track_id in result.in_zone.get(zone.id, set()):
                employee_id = recognized_by_track.get(track_id)
                person = persons.get(track_id)
                if employee_id is None or employee_id in permitted or person is None:
                    continue
                if not self._cooldown_ok(("unauthorized_in_zone", zone.id, track_id), result.ts):
                    continue
                event = self._event(
                    "unauthorized_in_zone",
                    result.ts,
                    frame_shape,
                    person,
                    zone,
                    [],
                )
                event["employee_id"] = employee_id
                result.events.append(event)

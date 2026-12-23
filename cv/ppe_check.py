"""Проверка СИЗ: привязка каски, жилета, обуви, перчаток и очков к человеку.

Способ из ТЗ «рамки + пересечение». Вместо IoU используем долю рамки СИЗ внутри рамки
человека: оборудование намного меньше человека, и IoU был бы близким к нулю даже
при правильном распознавании. Дополнительно СИЗ должно лежать в своей вертикальной
зоне, чтобы объект соседа или другого класса не засчитывался.
"""

from __future__ import annotations

from collections.abc import Sequence

from cv.types import BBox, Detection, PersonPPE, Role, Status


def _area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def overlap_share(inner: BBox, outer: BBox) -> float:
    """Доля площади `inner`, лежащая внутри `outer`."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    a = _area(inner)
    if a <= 0:
        return 0.0
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1) / a


def _in_band(item: BBox, person: BBox, band: Sequence[float]) -> bool:
    """Центр рамки СИЗ по высоте попадает в полосу рамки человека (доли 0..1 сверху)."""
    ph = person[3] - person[1]
    if ph <= 0:
        return False
    cy = (item[1] + item[3]) / 2
    rel = (cy - person[1]) / ph
    return band[0] <= rel <= band[1]


def _best(candidates: list[Detection]) -> Detection | None:
    return max(candidates, key=lambda d: d.conf) if candidates else None


def _status(ok: Detection | None, bad: Detection | None) -> Status:
    """Если видны и «есть», и «нет СИЗ» — верим тому, у кого выше уверенность."""
    if ok and bad:
        return "ok" if ok.conf >= bad.conf else "missing"
    if ok:
        return "ok"
    if bad:
        return "missing"
    return "unknown"


def _evidence(ok: Detection | None, bad: Detection | None) -> Detection | None:
    if ok is None:
        return bad
    if bad is None or ok.conf >= bad.conf:
        return ok
    return bad


def associate(detections: Sequence[Detection], cv_cfg: dict) -> list[PersonPPE]:
    """Для каждого человека определяет статус каждого поддерживаемого вида СИЗ.

    «unknown» значит, что модель не увидела ни СИЗ, ни его отсутствия (например,
    голова закрыта). Нарушением это не считается, чтобы не плодить ложные тревоги.
    """
    thr = cv_cfg["ppe_overlap_threshold"]
    equipment = (
        ("helmet", "helmet_zone"),
        ("vest", "vest_zone"),
        ("boots", "boots_zone"),
        ("gloves", "gloves_zone"),
        ("goggles", "goggles_zone"),
    )

    persons = [d for d in detections if d.role == "person"]
    if not persons:
        return []
    by_role: dict[Role, list[Detection]] = {}
    for d in detections:
        by_role.setdefault(d.role, []).append(d)

    # Each equipment detection may support at most one person. Equal-best overlaps
    # are ambiguous: abstain rather than crediting the same helmet to two people.
    owners: dict[int, int] = {}
    bands = {role: cv_cfg[band] for role, band in equipment}
    for role, band in equipment:
        bands[f"no_{role}"] = cv_cfg[band]
    for role, candidates in by_role.items():
        if role not in bands:
            continue
        for d in candidates:
            scores = [
                (overlap_share(d.bbox, person.bbox), index)
                for index, person in enumerate(persons)
                if _in_band(d.bbox, person.bbox, bands[role])
                and overlap_share(d.bbox, person.bbox) >= thr
            ]
            scores.sort(reverse=True)
            if scores and (len(scores) == 1 or scores[0][0] - scores[1][0] > 1e-9):
                owners[id(d)] = scores[0][1]

    def inside(person_index: int, role: Role) -> list[Detection]:
        return [d for d in by_role.get(role, []) if owners.get(id(d)) == person_index]

    result: list[PersonPPE] = []
    for person_index, p in enumerate(persons):
        statuses: dict[str, Status] = {}
        equipment_detections: dict[str, Detection | None] = {}
        for item, _band in equipment:
            present = _best(inside(person_index, item))
            missing = _best(inside(person_index, f"no_{item}"))
            statuses[item] = _status(present, missing)
            equipment_detections[item] = _evidence(present, missing)
        result.append(
            PersonPPE(
                p.track_id,
                p.bbox,
                p.conf,
                **statuses,
                equipment=equipment_detections,
            )
        )
    return result

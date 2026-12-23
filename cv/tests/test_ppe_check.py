from cv.ppe_check import associate, overlap_share
from cv.types import Detection

CFG = {
    "ppe_overlap_threshold": 0.5,
    "helmet_zone": [0.0, 0.4],
    "vest_zone": [0.15, 0.75],
    "boots_zone": [0.55, 1.0],
    "gloves_zone": [0.15, 0.9],
    "goggles_zone": [0.0, 0.4],
}

PERSON = (100, 100, 200, 400)  # высота 300
HEAD = (130, 100, 170, 140)
TORSO = (110, 170, 190, 300)


def det(role, bbox, conf=0.9, tid=None):
    return Detection(role, conf, bbox, tid)


def one(dets):
    res = associate(dets, CFG)
    assert len(res) == 1
    return res[0]


def test_helmet_and_vest_ok():
    r = one([det("person", PERSON, tid=1), det("helmet", HEAD), det("vest", TORSO)])
    assert (r.helmet, r.vest, r.missing) == ("ok", "ok", [])


def test_explicit_no_helmet_is_missing():
    r = one([det("person", PERSON), det("no_helmet", HEAD), det("vest", TORSO)])
    assert r.helmet == "missing" and r.missing == ["helmet"]


def test_all_ppe_classes_are_associated_and_missing_in_stable_order():
    r = one(
        [
            det("person", PERSON),
            det("no_helmet", HEAD),
            det("no_vest", TORSO),
            det("no_boots", (110, 350, 190, 395)),
            det("no_gloves", (110, 180, 130, 220)),
            det("no_goggles", (130, 120, 170, 140)),
        ]
    )
    assert (r.helmet, r.vest, r.boots, r.gloves, r.goggles) == (
        "missing",
        "missing",
        "missing",
        "missing",
        "missing",
    )
    assert r.missing == ["helmet", "vest", "boots", "gloves", "goggles"]


def test_all_ppe_classes_can_be_reported_as_present():
    r = one(
        [
            det("person", PERSON),
            det("helmet", HEAD),
            det("vest", TORSO),
            det("boots", (110, 350, 190, 395)),
            det("gloves", (110, 180, 130, 220)),
            det("goggles", (130, 120, 170, 140)),
        ]
    )
    assert (r.helmet, r.vest, r.boots, r.gloves, r.goggles) == (
        "ok",
        "ok",
        "ok",
        "ok",
        "ok",
    )


def test_nothing_seen_is_unknown_not_violation():
    r = one([det("person", PERSON)])
    assert (r.helmet, r.vest, r.missing) == ("unknown", "unknown", [])


def test_helmet_of_neighbour_not_counted():
    neighbour_helmet = (400, 100, 440, 140)
    r = one([det("person", PERSON), det("helmet", neighbour_helmet), det("no_vest", TORSO)])
    assert r.helmet == "unknown"
    assert r.vest == "missing"


def test_helmet_in_wrong_place_not_counted():
    helmet_at_feet = (130, 360, 170, 395)  # внутри рамки, но не на голове
    r = one([det("person", PERSON), det("helmet", helmet_at_feet)])
    assert r.helmet == "unknown"


def test_conflict_resolved_by_confidence():
    r = one(
        [
            det("person", PERSON),
            det("helmet", HEAD, conf=0.5),
            det("no_helmet", HEAD, conf=0.8),
        ]
    )
    assert r.helmet == "missing"
    r = one(
        [
            det("person", PERSON),
            det("helmet", HEAD, conf=0.9),
            det("no_helmet", HEAD, conf=0.4),
        ]
    )
    assert r.helmet == "ok"


def test_two_people_independent():
    p2 = (400, 100, 500, 400)
    h2 = (430, 100, 470, 140)
    res = associate(
        [
            det("person", PERSON, tid=1),
            det("person", p2, tid=2),
            det("helmet", HEAD),
            det("no_helmet", h2),
        ],
        CFG,
    )
    by_id = {r.track_id: r for r in res}
    assert by_id[1].helmet == "ok"
    assert by_id[2].helmet == "missing"


def test_overlap_share_math():
    assert overlap_share((0, 0, 10, 10), (0, 0, 20, 20)) == 1.0
    assert overlap_share((0, 0, 10, 10), (5, 0, 20, 20)) == 0.5
    assert overlap_share((0, 0, 0, 0), (0, 0, 1, 1)) == 0.0

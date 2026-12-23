from cv.config import load_config
from cv.detector import Detector, roles_for


def test_train_model_class_names_map_to_expected_roles():
    cfg = load_config("config.yaml")
    names = {
        0: "helmet",
        1: "gloves",
        2: "vest",
        3: "boots",
        4: "goggles",
        5: "none",
        6: "Person",
        7: "no_helmet",
        8: "no_goggle",
        9: "no_gloves",
        10: "no_boots",
    }

    assert roles_for(names, cfg["classes"]) == {
        0: "helmet",
        1: "gloves",
        2: "vest",
        3: "boots",
        4: "goggles",
        5: "no_vest",
        6: "person",
        7: "no_helmet",
        8: "no_goggles",
        9: "no_gloves",
        10: "no_boots",
    }
    assert cfg["models"]["ppe_detector"] == "train.pt"


def test_auto_device_lets_ultralytics_select_gpu_or_cpu(monkeypatch):
    import sys
    from types import SimpleNamespace

    class ModelStub:
        names = {0: "person"}

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda _path: ModelStub()))
    config = {
        "models": {
            "ppe_detector": "train.pt",
            "person_fallback": "fallback.pt",
            "conf": 0.35,
            "nms_iou": 0.45,
            "imgsz": 640,
            "half": True,
            "max_det": 100,
            "device": "auto",
            "tracker": "bytetrack.yaml",
        },
        "classes": {"person": ["person"]},
    }

    detector = Detector(config)

    assert detector._kw()["device"] is None
    assert detector._kw()["half"] is True
    assert detector._kw()["max_det"] == 100


def test_gpu_inference_configuration_uses_speed_oriented_limits():
    cfg = load_config("config.yaml")
    assert cfg["models"]["imgsz"] == 640
    assert cfg["models"]["half"] is True
    assert cfg["models"]["max_det"] == 100

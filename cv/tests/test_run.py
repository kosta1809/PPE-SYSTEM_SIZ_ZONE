"""Сквозной тест cv.run: настоящее чтение видео, подставной детектор вместо нейросети."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import cv.detector
from cv.run import main
from cv.types import Detection

ROOT = Path(__file__).resolve().parents[2]


class FakeDetector:
    def __init__(self, cfg):
        pass

    def detect(self, frame):
        # человек без каски, ноги в (320, 300): внутри зоны из zones.json ниже
        return [
            Detection("person", 0.9, (270, 150, 370, 300), 1),
            Detection("no_helmet", 0.8, (300, 150, 340, 185)),
        ]


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    if not w.isOpened():
        pytest.skip("OpenCV в этой среде не умеет писать mp4")
    for _ in range(80):  # 8 секунд
        w.write(np.zeros((360, 640, 3), np.uint8))
    w.release()
    return path


@pytest.mark.parametrize(("fps_args", "expected_frames"), [([], 80), (["--fps", "1"], 8)])
def test_video_to_events(monkeypatch, tmp_path, video, fps_args, expected_frames):
    monkeypatch.setattr(cv.detector, "Detector", FakeDetector)
    zones = tmp_path / "zones.json"
    zones.write_text(
        json.dumps(
            [{"id": 1, "name": "z", "polygon": [[0.2, 0.3], [0.8, 0.3], [0.8, 0.95], [0.2, 0.95]]}]
        )
    )
    out = tmp_path / "out"
    code = main(
        [
            "--video", str(video),
            "--config", str(ROOT / "config.yaml"),
            "--zones", str(zones),
            "--mode", "ppe_in_zone",
            "--out", str(out),
            *fps_args,
        ]
    )  # fmt: skip
    assert code == 0
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    assert [e["type"] for e in events] == ["no_ppe_in_zone"]
    assert events[0]["missing"] == ["helmet"]
    assert (out / events[0]["snapshot_key"]).exists()  # кадр с оверлеем сохранён
    assert (out / "decisions.jsonl").stat().st_size > 0  # JSON-лог решений ведётся
    assert json.loads((out / "summary.json").read_text())["frames_analyzed"] == expected_frames


def test_missing_video_returns_error(tmp_path, monkeypatch):
    monkeypatch.setattr(cv.detector, "Detector", FakeDetector)
    code = main(["--video", str(tmp_path / "nope.mp4"), "--config", str(ROOT / "config.yaml"),
                 "--out", str(tmp_path / "o")])  # fmt: skip
    assert code == 1

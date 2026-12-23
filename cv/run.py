"""Прототип: видео -> кадры с нарушениями + JSON-лог каждого решения.

Пример:
    python -m cv.run --video data/video.mp4 --zones cv/examples/zones.example.json \
        --mode ppe_in_zone --out out/run1
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from cv.config import load_config, set_seed, setup_logging
from cv.overlay import draw_overlay
from cv.pipeline import MODES, CameraConfig, FramePipeline
from cv.zones import Zone

log = logging.getLogger("cv.run")


def _write_image(path: Path, image: np.ndarray) -> None:
    encoded, data = cv2.imencode(path.suffix, image)
    if not encoded:
        raise OSError(f"Could not encode image as {path.suffix}")
    path.write_bytes(data.tobytes())


def load_zones(path: str | Path | None) -> list[Zone]:
    if not path:
        return []
    with open(path, encoding="utf-8") as f:
        return [Zone.from_dict(d) for d in json.load(f)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--zones", help="JSON со списком зон (координаты 0..1)")
    ap.add_argument("--mode", default="ppe_in_zone", choices=MODES)
    ap.add_argument("--camera-id", type=int, default=1)
    ap.add_argument("--out", default="out/run")
    ap.add_argument("--fps", type=float, help="сколько кадров в секунду анализировать")
    ap.add_argument("--max-seconds", type=float, help="остановиться после N секунд видео")
    ap.add_argument("--save-all", action="store_true", help="сохранять оверлей каждого анализа")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    setup_logging(cfg["logging"]["level"], out / "decisions.jsonl")
    set_seed(cfg["system"]["seed"])

    from cv.detector import Detector  # тяжёлый импорт только для реального запуска

    zones = load_zones(args.zones)
    camera = CameraConfig(args.camera_id, Path(args.video).stem, args.mode, zones)
    pipeline = FramePipeline(cfg, Detector(cfg), camera)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        log.error("не удалось открыть видео", extra={"data": {"video": args.video}})
        return 1
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    target_fps = cfg["cv"]["analysis_fps"] if args.fps is None else args.fps
    if target_fps < 0:
        raise ValueError("--fps must be zero (unlimited) or a positive number")
    step = 1 if target_fps == 0 else max(1, round(src_fps / target_fps))
    start_epoch = datetime.now(tz=timezone.utc).timestamp()

    events_file = open(out / "events.jsonl", "w", encoding="utf-8")
    n_frames = n_events = 0
    t_infer = 0.0
    idx = -1
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            idx += 1
            if idx % step:
                continue
            media_sec = idx / src_fps
            if args.max_seconds and media_sec > args.max_seconds:
                break
            ok, frame = cap.retrieve()
            if not ok:
                break
            t0 = time.perf_counter()
            res = pipeline.process(frame, start_epoch + media_sec)
            t_infer += time.perf_counter() - t0
            n_frames += 1
            if res.events or args.save_all:
                img = draw_overlay(frame, zones, res)
                for ev in res.events:
                    key = f"{ev['event_id']}.jpg"
                    ev["snapshot_key"] = f"frames/{key}"
                    _write_image(out / "frames" / key, img)
                    ev["video_sec"] = round(media_sec, 2)
                    events_file.write(json.dumps(ev, ensure_ascii=False) + "\n")
                    n_events += 1
                if args.save_all and not res.events:
                    _write_image(out / "frames" / f"t{media_sec:07.2f}.jpg", img)
    finally:
        events_file.close()
        cap.release()

    avg_ms = 1000 * t_infer / max(1, n_frames)
    summary = {
        "frames_analyzed": n_frames,
        "events": n_events,
        "avg_ms_per_frame": round(avg_ms, 1),
        "analysis_fps_possible": round(1000 / avg_ms, 2) if avg_ms else None,
        "out": str(out),
    }
    log.info("готово", extra={"data": summary})
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

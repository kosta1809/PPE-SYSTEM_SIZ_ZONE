"""Conservative scenario bounds from measured end-to-end throughput, not VRAM guesses."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def scenario(
    cameras: int,
    *,
    aggregate_fps: float,
    measured_cameras: int,
    target_fps: float,
    reserve: float,
    spare_workers: int = 1,
) -> dict:
    if (
        not all(math.isfinite(x) for x in (aggregate_fps, target_fps, reserve))
        or aggregate_fps <= 0
        or target_fps <= 0
        or measured_cameras < 1
        or cameras < 1
        or not 0 <= reserve < 1
        or spare_workers < 0
    ):
        raise ValueError("Require positive measured throughput/camera counts and 0<=reserve<1")
    # No extrapolation beyond the simultaneously decoded stream count that was measured.
    capacity = math.floor(min(aggregate_fps / target_fps, measured_cameras) * (1 - reserve))
    return {
        "camera_count": cameras,
        "target_analysis_fps": target_fps,
        "usable_cameras_per_measured_worker": capacity,
        "active_workers": math.ceil(cameras / capacity) if capacity else None,
        "workers_including_spares": (
            math.ceil(cameras / capacity) + spare_workers if capacity else None
        ),
        "status": "scenario bound only; validate decode, p99, CPU/RAM/VRAM and failure load",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate-analysis-fps", required=True, type=float)
    parser.add_argument("--measured-cameras", required=True, type=int)
    parser.add_argument("--reserve", type=float, default=0.25)
    parser.add_argument("--spare-workers", type=int, default=1)
    parser.add_argument("--evidence", required=True, help="Path to measured run evidence")
    parser.add_argument("--out", default="out/benchmarks/capacity.json")
    args = parser.parse_args()
    evidence = Path(args.evidence)
    if not evidence.is_file():
        parser.error("Measurement evidence file does not exist")
    try:
        scenarios = [
            scenario(
                n,
                aggregate_fps=args.aggregate_analysis_fps,
                measured_cameras=args.measured_cameras,
                target_fps=target,
                reserve=args.reserve,
                spare_workers=args.spare_workers,
            )
            for n in (50, 500)
            for target in (1.0, 5.0)
        ]
    except ValueError as exc:
        parser.error(str(exc))
    report = {
        "evidence": str(evidence),
        "measured_aggregate_analysis_fps": args.aggregate_analysis_fps,
        "measured_simultaneous_cameras": args.measured_cameras,
        "reserve": args.reserve,
        "server_scenarios": scenarios,
        "edge": {"devices": None, "reason": "No measured edge hardware throughput"},
        "price": None,
        "watts": None,
        "gpu_count": None,
        "limitations": [
            "A worker is the whole measured configuration, not automatically one GPU",
            "No validated procurement specification without successful endurance/SLA run",
            "No estimate from arbitrary GB-per-camera constants",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

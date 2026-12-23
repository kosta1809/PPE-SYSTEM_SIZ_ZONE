"""Capacity bounds are scenario math, never a measured purchase specification."""

import pytest

from scripts.calculate_capacity import scenario


def test_capacity_is_limited_by_measured_decode_concurrency():
    value = scenario(50, aggregate_fps=1000, measured_cameras=4, target_fps=5, reserve=0.25)
    assert value["usable_cameras_per_measured_worker"] == 3
    assert value["workers_including_spares"] == 18


def test_insufficient_throughput_does_not_invent_capacity():
    value = scenario(500, aggregate_fps=1, measured_cameras=4, target_fps=5, reserve=0.25)
    assert value["usable_cameras_per_measured_worker"] == 0
    assert value["active_workers"] is None


@pytest.mark.parametrize("fps", [0, -1, float("inf"), float("nan")])
def test_invalid_measurements_are_rejected(fps):
    with pytest.raises(ValueError):
        scenario(50, aggregate_fps=fps, measured_cameras=4, target_fps=5, reserve=0.25)

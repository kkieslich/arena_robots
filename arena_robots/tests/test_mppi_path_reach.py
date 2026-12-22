"""MPPI sees as much of its path as its horizon can use and its local costmap can hold."""

from __future__ import annotations

from pathlib import Path

import yaml

PKG = Path(__file__).resolve().parents[2] / "arena_robots"
NAV2 = PKG / "config" / "nav2"


def _mppi() -> dict:
    return yaml.safe_load((NAV2 / "controllers" / "mppi" / "controller_config.yaml").read_text())["controller_plugins_dict"]["FollowPath"]


def _local_costmap() -> dict:
    return yaml.safe_load((NAV2 / "nav2.yaml").read_text())["local_costmap"]["local_costmap"]["ros__parameters"]


def test_pruned_path_stays_inside_the_local_costmap():
    # the path critics count a path point outside the costmap as blocked and switch off above 5 % of such points
    costmap = _local_costmap()
    assert _mppi()["prune_distance"] <= min(costmap["width"], costmap["height"]) / 2 - 0.5


def test_pruned_path_does_not_cap_speed_below_one_metre_per_second():
    # PathFollowCritic aims at the pruned path's end: the speed it allows is prune_distance over the horizon
    mppi = _mppi()
    assert mppi["prune_distance"] / (mppi["time_steps"] * mppi["model_dt"]) >= 1.0

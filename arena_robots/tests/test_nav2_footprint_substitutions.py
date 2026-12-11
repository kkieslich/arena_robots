from __future__ import annotations

from pathlib import Path

import launch
import pytest
import yaml
from arena_rclpy_mixins.yaml_replace import YAMLReplacer
from arena_robots.bringup.mobile.drl import DrlBringup
from arena_robots.bringup.mobile.nav2 import Nav2Bringup
from arena_robots.caps import stringify_float_matrix
from arena_robots.nav2 import Nav2CollisionDerivedYAML, Nav2KinematicsDerivedYAML, SensorsDerivedYAML
from arena_robots.Robot import RobotIdentifier

NAV2 = Path(__file__).resolve().parents[2] / "arena_robots" / "config" / "nav2"


def _variables(robot: str) -> dict:
    pytest.importorskip("xacro")
    arguments = Nav2Bringup(RobotIdentifier(robot).resolve_sync(), f"/env_0/{robot}").planner_launch_arguments()
    mobile = arguments["mobile_caps"]
    context = launch.LaunchContext()
    variables = yaml.safe_load(Path(mobile).read_text())
    for derived in (Nav2CollisionDerivedYAML(mobile), Nav2KinematicsDerivedYAML(mobile), SensorsDerivedYAML(mobile, arguments["sensors_json"])):
        variables.update(yaml.safe_load(Path(derived.perform(context)).read_text()))
    return {"namespace": "/env_0/robot", **variables}


def _hateb(robot: str) -> dict:
    config = yaml.safe_load((NAV2 / "controllers" / "hateb" / "controller_config.yaml").read_text())
    plugin = YAMLReplacer(_variables(robot)).replace(config)["controller_plugins_dict"]["FollowPath"]
    return plugin


@pytest.mark.parametrize("robot", ["jackal", "tiago", "rskomnidirectional", "a1"])
def test_hateb_models_the_footprint_and_radius_of_the_robot(robot):
    caps = RobotIdentifier(robot).resolve_sync().effective_caps({})
    plugin = _hateb(robot)
    assert plugin["footprint_model"]["radius"] == pytest.approx(round(caps.mobile.radius, 3))
    assert plugin["footprint_model"]["vertices"] == stringify_float_matrix(caps.mobile.footprint)


def test_hateb_takes_the_wheelbase_of_a_four_wheel_base_from_its_urdf():
    assert _hateb("jackal")["robot"]["wheelbase"] == pytest.approx(0.262)


def test_hateb_keeps_its_default_wheelbase_for_a_base_without_a_wheel_pair_along_x():
    assert _hateb("tiago")["robot"]["wheelbase"] == pytest.approx(1.0)


def test_slam_maps_out_to_the_range_of_the_primary_lidar():
    laser = RobotIdentifier("tiago").resolve_sync().effective_caps({}).mobile.laser
    assert laser is not None
    slam = YAMLReplacer({"namespace": "ns", "scan_topic": "scan", **_variables("tiago")}).replace(yaml.safe_load((NAV2 / "slam.yaml").read_text()))
    assert slam["slam_toolbox"]["ros__parameters"]["max_laser_range"] == pytest.approx(laser.range)
    assert laser.range != pytest.approx(12.0)


def test_hateb_jackal_emits_polygon_with_four_non_degenerate_corners_and_circular_validation():
    import ast

    from arena_robots.nav2 import derive_footprint_model

    jackal_caps = RobotIdentifier("jackal").resolve_sync().effective_caps({})
    fp_from_caps = derive_footprint_model(jackal_caps)
    assert fp_from_caps["type"] == "polygon"
    verts = fp_from_caps["vertices"]
    assert len(verts) == 4
    xs = [pt[0] for pt in verts]
    ys = [pt[1] for pt in verts]
    assert (max(xs) - min(xs)) > 0.4
    assert (max(ys) - min(ys)) > 0.3

    plugin = _hateb("jackal")
    assert plugin["footprint_model"]["type"] == "polygon"
    parsed_vertices = ast.literal_eval(plugin["footprint_model"]["vertices"])
    assert len(parsed_vertices) == 4
    for got, exp in zip(parsed_vertices, verts, strict=True):
        assert got == pytest.approx(exp, abs=1e-3)

    # Duplicate cohan/controller_config.yaml is consolidated into hateb single source of truth
    cohan_cfg_path = NAV2.parents[4] / "arena_bringup/configs/nav2/controllers/cohan/controller_config.yaml"
    assert not cohan_cfg_path.exists()

    # Circular robot spec without polygon vertices -> type == "circular"
    circ = derive_footprint_model({"radius": 0.28})
    assert circ == {"type": "circular", "radius": pytest.approx(0.28)}

    # Circular robot spec with non-positive or missing radius -> raises ValueError
    with pytest.raises(ValueError, match="positive radius"):
        derive_footprint_model({"radius": 0.0})
    with pytest.raises(ValueError, match="positive radius"):
        derive_footprint_model({"radius": -0.15})
    with pytest.raises(ValueError, match="positive radius"):
        derive_footprint_model({})


def test_hateb_footprint_radius_respects_millimeter_step_and_cohan_alias():
    from launch.actions import IncludeLaunchDescription

    for robot in ("jackal", "tiago", "rskomnidirectional", "a1"):
        plugin = _hateb(robot)
        rad = float(plugin["footprint_model"]["radius"])
        assert rad == pytest.approx(round(rad, 3), abs=1e-12)

    assert _hateb("jackal")["footprint_model"]["radius"] == pytest.approx(0.334)

    bringup = Nav2Bringup(RobotIdentifier("jackal").resolve_sync(), "/env_0/jackal")
    actions = bringup._launch_actions(local_planner="cohan", global_planner="cflow/directional")
    inc = next(a for a in actions if isinstance(a, IncludeLaunchDescription))
    args = dict(inc.launch_arguments)
    ctx = launch.LaunchContext()
    assert launch.utilities.perform_substitutions(ctx, launch.utilities.normalize_to_list_of_substitutions(args["local_planner"])) == "hateb"
    assert launch.utilities.perform_substitutions(ctx, launch.utilities.normalize_to_list_of_substitutions(args["global_planner"])) == "cflow"


@pytest.mark.parametrize("bringup_cls", [Nav2Bringup, DrlBringup])
def test_flow_map_reaches_a_cflow_planner_and_is_refused_elsewhere(bringup_cls, tmp_path):
    flow_map = tmp_path / "edit.npz"
    flow_map.write_bytes(b"")
    bringup = bringup_cls(RobotIdentifier("jackal").resolve_sync(), "/env_0/jackal")

    assert bringup.flow_map_arguments("cflow/directional", str(flow_map), "p_old") == {"flow_map": str(flow_map), "flow_key": "p_old"}
    assert bringup.flow_map_arguments("cflow", "", "") == {}
    assert bringup.flow_map_arguments("navfn", "", "") == {}
    with pytest.raises(ValueError, match="cflow global planner"):
        bringup.flow_map_arguments("nav2/navfn", str(flow_map), "p_old")
    with pytest.raises(ValueError, match="without a flow_map"):
        bringup.flow_map_arguments("cflow", "", "p_old")
    with pytest.raises(FileNotFoundError, match="missing.npz"):
        bringup.flow_map_arguments("cflow", str(tmp_path / "missing.npz"), "p_old")

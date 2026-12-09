"""Tests for GoalToPlanBridge sim-time timer and superseded-goal retry."""

from __future__ import annotations

from types import SimpleNamespace

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import ComputePathToPose
from rclpy.clock import ClockType
from rclpy.task import Future


def _goal_msg(x: float, y: float = 0.0) -> PoseStamped:
    msg = PoseStamped()
    msg.header.frame_id = "map"
    msg.pose.position.x = x
    msg.pose.position.y = y
    msg.pose.orientation.w = 1.0
    return msg


def test_goal_to_plan_bridge_timer_uses_ros_clock_under_sim_time() -> None:
    from arena_robots.goal_to_plan_bridge import GoalToPlanBridge

    node = GoalToPlanBridge()
    try:
        timers = list(node.timers)
        assert len(timers) == 1
        assert timers[0].clock.clock_type == ClockType.ROS_TIME
    finally:
        node.destroy_node()


def test_goal_to_plan_bridge_resends_superseded_goal_when_inflight_finishes() -> None:
    from arena_robots.goal_to_plan_bridge import GoalToPlanBridge

    node = GoalToPlanBridge()
    try:
        sent_goals: list[float] = []
        send_futures: list[Future] = []
        result_futures: list[Future] = []

        node._client.wait_for_server = lambda timeout_sec=0.0: True  # type: ignore[method-assign]

        def _fake_send(goal: ComputePathToPose.Goal) -> Future:
            sent_goals.append(goal.goal.pose.position.x)
            fut = Future()
            send_futures.append(fut)
            return fut

        node._client.send_goal_async = _fake_send  # type: ignore[method-assign]

        node._on_goal(_goal_msg(1.0))
        assert sent_goals == [1.0]

        res_fut_1 = Future()
        result_futures.append(res_fut_1)
        send_futures[0].set_result(SimpleNamespace(accepted=True, get_result_async=lambda: res_fut_1))

        # New goal arrives while Goal 1 is still in flight
        node._on_goal(_goal_msg(9.5))
        assert sent_goals == [1.0]

        # Completing Goal 1 immediately dispatches Goal 2 without waiting for the timer
        res_fut_1.set_result(
            SimpleNamespace(
                status=GoalStatus.STATUS_SUCCEEDED,
                result=SimpleNamespace(path=SimpleNamespace(poses=[_goal_msg(1.0)])),
            )
        )
        assert sent_goals == [1.0, 9.5]
        assert node._sent_seq == node._goal_seq
    finally:
        node.destroy_node()


def test_goal_to_plan_bridge_retries_superseded_goal_after_rejection() -> None:
    from arena_robots.goal_to_plan_bridge import GoalToPlanBridge

    node = GoalToPlanBridge()
    try:
        sent_goals: list[float] = []
        send_futures: list[Future] = []

        node._client.wait_for_server = lambda timeout_sec=0.0: True  # type: ignore[method-assign]

        def _fake_send(goal: ComputePathToPose.Goal) -> Future:
            sent_goals.append(goal.goal.pose.position.x)
            fut = Future()
            send_futures.append(fut)
            return fut

        node._client.send_goal_async = _fake_send  # type: ignore[method-assign]

        node._on_goal(_goal_msg(2.0))
        node._on_goal(_goal_msg(4.0))
        assert sent_goals == [2.0]

        send_futures[0].set_result(SimpleNamespace(accepted=False))
        assert sent_goals == [2.0, 4.0]
    finally:
        node.destroy_node()

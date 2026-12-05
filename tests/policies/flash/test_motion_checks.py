"""Execution policy at the IK result, measured-joint and motor-write boundaries."""

import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.spatial.transform import Rotation

from lerobot.policies.flash.demo_execution import plan_demo_range
from lerobot.policies.flash.demo_live_worker import ExecutionLoop
from lerobot.policies.flash.motion_checks import CheckedRobot, MotionCheckError, MotionChecks
from tests.policies.flash.test_demo_execution import motor_robot, plan_for, ready_state, robot  # noqa: F401


@pytest.mark.parametrize("mode", ["off", "best_effort", "stop"])
def test_real_ik_reachable_target_and_impossible_target(robot, mode):  # noqa: F811
    model = robot.cartesian_model()
    plan = plan_for(robot, reference="world")
    state = ready_state(model)
    checks = MotionChecks(mode=mode)
    result = plan_demo_range(plan, model, 0, state, {}, 0, motion_checks=checks)
    assert result.motion_checks["approximate"] == 0
    target = np.asarray(plan["keyframes"][0]["reference_from_tool"])
    target[0, 3] += 2  # Beyond this SO-107's entire arm length.
    plan["keyframes"][0]["reference_from_tool"] = target.tolist()
    if mode == "stop":
        with pytest.raises(MotionCheckError, match="Frame 0: no acceptable IK solution"):
            plan_demo_range(plan, model, 0, state, {}, 0, motion_checks=checks)
    else:
        result = plan_demo_range(plan, model, 0, state, {}, 0, motion_checks=checks)
        final = model.degrees(result.actions[-1].action)
        assert np.all(final >= model.lower_deg) and np.all(final <= model.upper_deg)
        if mode == "best_effort":
            assert result.motion_checks["approximate"] > 0
        else:
            assert result.motion_checks["solutions"] == 0


@pytest.mark.parametrize("angle", [0, 9.9, 10.1, 179.9, 180])
def test_orientation_is_checked_even_when_position_is_exact(angle):
    actual = np.eye(4)
    actual[:3, :3] = Rotation.from_euler("x", angle, degrees=True).as_matrix()
    model = SimpleNamespace(forward=lambda _: actual)
    if angle > 10:
        with pytest.raises(MotionCheckError, match="no acceptable IK solution"):
            MotionChecks().check_ik(model, {}, np.eye(4), frame=17)
    else:
        assert not MotionChecks().check_ik(model, {}, np.eye(4), frame=17)["approximate"]
    assert MotionChecks(mode="best_effort").check_ik(model, {}, np.eye(4), frame=17)[
        "orientation_error_deg"
    ] == pytest.approx(angle)


@pytest.mark.parametrize(
    "field,value",
    [
        ("mode", "halt"),
        ("position_tolerance_m", 0),
        ("orientation_tolerance_deg", 181),
        ("position_tolerance_m", float("nan")),
        ("position_tolerance_m", float("inf")),
    ],
)
def test_invalid_check_configuration_is_rejected(field, value):
    with pytest.raises(ValidationError):
        MotionChecks.model_validate({field: value})


def checked_robot(mode, relative=None):
    # Two action units per degree catches accidental degree/action-unit mixing.
    model = SimpleNamespace(
        joint_names=("joint.pos",),
        gripper="gripper.pos",
        lower_deg=(-10,),
        upper_deg=(10,),
        units_per_degree=(2,),
    )
    state = {"joint.pos": 4.0, "gripper.pos": 50.0}
    io = SimpleNamespace(
        action_features=dict.fromkeys(state, float),
        get_state_observation=Mock(side_effect=lambda: dict(state)),
        get_observation=Mock(side_effect=lambda: dict(state)),
        send_action=Mock(side_effect=lambda a: a),
    )
    return CheckedRobot(io, model, MotionChecks(mode=mode), relative), state


@pytest.mark.parametrize("mode", ["off", "best_effort", "stop"])
def test_limits_use_latest_measured_position_and_robot_action_units(mode):
    checked, state = checked_robot(mode, {"joint": 3.0, "gripper": 10.0})
    checked.get_state_observation()
    goal = {"joint.pos": 25.0, "gripper.pos": 20.0}
    if mode == "stop":
        with pytest.raises(MotionCheckError, match="configured limits"):
            checked.send_action(goal)
        checked.robot.send_action.assert_not_called()
    else:
        result = checked.send_action(goal)
        assert result == (goal if mode == "off" else {"joint.pos": 7.0, "gripper.pos": 40.0})
        assert checked.clipped_commands == (mode == "best_effort")
        # Next command without a MotorLoop read (rest move) must refresh.
        state["joint.pos"] = -2.0
        result = checked.send_action(goal)
        assert result["joint.pos"] == (25 if mode == "off" else 1)
    assert goal == {"joint.pos": 25.0, "gripper.pos": 20.0}


def test_absolute_joint_bounds_and_zero_relative_limit():
    checked, _ = checked_robot("best_effort")
    assert checked.send_action({"joint.pos": 25.0}) == {"joint.pos": 20.0}
    checked, _ = checked_robot("best_effort", 0.0)
    assert checked.send_action({"joint.pos": 15.0}) == {"joint.pos": 4.0}


@pytest.mark.parametrize("mode", ["off", "best_effort", "stop"])
def test_nonfinite_commands_never_reach_driver_even_with_checks_off(mode):
    checked, _ = checked_robot(mode)
    with pytest.raises(MotionCheckError, match="Nonfinite"):
        checked.send_action({"joint.pos": float("nan")})
    checked.robot.send_action.assert_not_called()


def test_invalid_measured_position_and_empty_allowed_interval_fail_closed():
    checked, state = checked_robot("best_effort", 3.0)
    for value, error in [(float("nan"), "measured joint"), (30.0, "No allowed goal")]:
        state["joint.pos"] = value
        with pytest.raises(MotionCheckError, match=error):
            checked.send_action({"joint.pos": 10.0})
    checked.robot.send_action.assert_not_called()


def test_hold_replaces_goal_using_fresh_measurement_once():
    checked, state = checked_robot("stop")
    checked.get_state_observation()
    state["joint.pos"] = 6.0
    checked.hold()
    checked.robot.send_action.assert_called_once_with(state)
    assert checked.hold_result == "requested"


def test_rejected_ik_stops_before_demo_dispatch_and_holds_after_rest(motor_robot, tmp_path, monkeypatch):  # noqa: F811
    plan = plan_for(motor_robot, reference="world")
    plan["keyframes"][0]["reference_from_tool"][0][3] += 2
    stop = Event()
    monkeypatch.setattr(stop, "wait", lambda _: stop.is_set())
    loop = ExecutionLoop(
        plan,
        motor_robot,
        tmp_path,
        stop,
        simulate=False,
        rest_position=ready_state(motor_robot.cartesian_model()),
    )
    try:
        loop.start()
        loop.thread.join(timeout=10)
        assert not loop.thread.is_alive()
        assert isinstance(loop.error, MotionCheckError)
        assert loop.commands_sent == 0
        assert len(motor_robot.sent) == 151  # Rest waypoints, then one measured hold.
        assert motor_robot.sent[-1] == {name: value + 0.01 for name, value in motor_robot.sent[-2].items()}
        assert not motor_robot.is_connected
        result = json.loads((tmp_path / "execution.json").read_text())
        assert result["motion_checks"]["mode"] == "stop"
        assert result["motion_checks"]["hold"] == "requested"
        assert "no acceptable IK solution" in result["reason"]
    finally:
        loop.close()


def test_checking_a_reachable_range_does_not_add_ik_solves_or_change_actions(robot):  # noqa: F811
    model = robot.cartesian_model()
    solve = Mock(wraps=model.inverse)
    model.inverse = solve
    plan = plan_for(robot, reference="world")
    state = ready_state(model)
    off = plan_demo_range(plan, model, 0, state, {}, 0, motion_checks=MotionChecks(mode="off"))
    calls = solve.call_count
    checked = plan_demo_range(plan, model, 0, state, {}, 0, motion_checks=MotionChecks())
    assert solve.call_count == 2 * calls
    assert calls > 0
    assert checked.actions == off.actions


def test_hold_still_reaches_robot_after_journal_failure(motor_robot, tmp_path, monkeypatch):  # noqa: F811
    stop = Event()
    monkeypatch.setattr(stop, "wait", lambda _: stop.is_set())
    writes = 0

    class FailingJournal:
        def emit(self, kind, **_data):
            nonlocal writes
            if kind == "robot.command_requested":
                writes += 1
            if writes > 1:
                raise RuntimeError("journal failed")

    loop = ExecutionLoop(
        plan_for(motor_robot, reference="world"),
        motor_robot,
        tmp_path,
        stop,
        simulate=False,
        rest_position=ready_state(motor_robot.cartesian_model()),
        journal=FailingJournal(),
    )
    try:
        loop.start()
        loop.thread.join(timeout=5)
        assert not loop.thread.is_alive()
        assert len(motor_robot.sent) == 2  # First reset waypoint plus hold, despite broken logging.
        assert motor_robot.sent[-1] == {name: value + 0.01 for name, value in motor_robot.sent[0].items()}
        status = json.loads((tmp_path / "execution.json").read_text())
        assert status["motion_checks"]["hold"] == "requested"
        assert "journal failed" in status["reason"]
        motor_robot.disconnect.assert_called_once()
    finally:
        loop.close()


def test_hold_write_failure_is_visible_and_still_disconnects(motor_robot, tmp_path, monkeypatch):  # noqa: F811
    stop = Event()
    send = motor_robot.send_action

    def fail_hold(action):
        if motor_robot.sent:
            raise RuntimeError("hold write failed")
        result = send(action)
        stop.set()
        return result

    monkeypatch.setattr(motor_robot, "send_action", fail_hold)
    loop = ExecutionLoop(
        plan_for(motor_robot, reference="world"),
        motor_robot,
        tmp_path,
        stop,
        simulate=False,
        rest_position=ready_state(motor_robot.cartesian_model()),
    )
    try:
        loop.start()
        loop.thread.join(timeout=5)
        assert not loop.thread.is_alive()
        status = json.loads((tmp_path / "execution.json").read_text())
        assert status["state"] == "failed"
        assert status["motion_checks"]["hold"] == "failed: hold write failed"
        motor_robot.disconnect.assert_called_once()
    finally:
        loop.close()

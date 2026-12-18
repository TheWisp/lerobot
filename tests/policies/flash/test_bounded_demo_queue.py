"""Lazy planning through the real action queue, motor loop and robot IK.

Only time, planner completion and motor I/O are controlled. Delaying a future
lets the motor cross entry, grasp and range boundaries while IK is pending.
"""

from collections import deque
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import replace
from threading import Event
from time import perf_counter, sleep
from unittest.mock import Mock

import numpy as np
import pytest

from lerobot.policies.flash.demo_execution import PreparedDemoPlan, plan_demo_range
from lerobot.policies.flash.demo_live_worker import ExecutionLoop
from lerobot.policies.flash.execution import MotorLoop
from tests.policies.flash.test_demo_execution import evidence, plan_for, robot  # noqa: F401


def range_plan(robot, *, size=21, reference="world", approach=0.0):  # noqa: F811
    plan = plan_for(robot, reference=reference)
    first = plan["keyframes"][0]
    plan["keyframes"] = []
    for i in range(size):
        key = deepcopy(first)
        key["frame"] = i
        key["reference_from_tool"][0][3] += approach + i * 0.0002
        key["gripper"] = 10 if i < 7 else 60
        plan["keyframes"].append(key)
    return plan


def command_values(actions):
    # Motor deadlines change when a planner is delayed. Joint targets, gripper
    # events, adapted tool poses and the range boundary must not change.
    return [replace(action, tick=0) for action in actions]


class ControlledPlanner:
    def __init__(self):
        self.jobs = deque()

    def submit(self, fn, *args, **kwargs):
        future = Future()
        self.jobs.append((future, fn, args, kwargs))
        return future

    def finish(self):
        future, fn, args, kwargs = self.jobs.popleft()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:
            future.set_exception(exc)


class Driver:
    def __init__(self, plan, robot, directory, *, capacity=6, smoothing=True):  # noqa: F811
        self.now = 1.0
        self.loop = ExecutionLoop(
            plan, robot, directory, Event(), simulate=True, queue_actions=capacity, smoothing=smoothing
        )
        self.loop.observations = evidence()
        self.loop._planner.shutdown(wait=True)
        self.planner = self.loop._planner = ControlledPlanner()
        self.sent = []

        def receipt(value):
            self.sent.append(value.requested)
            self.loop._record_receipt(value)

        self.loop._motor = MotorLoop(
            ExecutionLoop._SimulationRobot(self.loop.state),
            self.loop._queue,
            receipt,
            clock=lambda: self.now,
            sleep=self.sleep,
        )
        self.loop._motor.start()

    def sleep(self, duration):
        self.now += duration

    def step(self, *, finish=True):
        self.loop._plan_next()
        if finish and self.planner.jobs:
            self.planner.finish()
            self.loop._publish_ready()
        assert len(self.loop._queue.snapshot().pending) <= self.loop.queue_actions
        receipt = self.loop._motor.tick()
        self.loop.state = dict(self.loop._motor.last_observed)
        if self.loop._awaiting_final_read and receipt is None:
            self.loop._finish_range()
        return receipt

    def complete(self):
        for _ in range(1000):
            if self.loop.status == "complete":
                return
            self.step()
        pytest.fail("bounded planner never completed")


@pytest.mark.parametrize("count", [2, 6, 10])
@pytest.mark.parametrize("use_degrees", [True, False])
def test_chunk_boundaries_preserve_every_action_and_ik_seed(robot, count, use_degrees):  # noqa: F811
    robot.config.use_degrees = use_degrees
    plan = range_plan(robot, approach=0.003)
    state = plan["keyframes"][0]["state"]
    full = plan_demo_range(plan, robot.cartesian_model(), 0, state, {}, 1)
    model = robot.cartesian_model()
    model.inverse = Mock(wraps=model.inverse)
    chunk = plan_demo_range(plan, model, 0, state, {}, 1, max_actions=count)
    actions = list(chunk.actions)
    while not actions[-1].interval_complete:
        chunk = chunk.take(count)
        assert 0 < len(chunk.actions) <= count
        actions.extend(chunk.actions)
    assert actions == list(full.actions)
    # Exactly one entry solve plus one per demo frame, regardless of chunks.
    assert model.inverse.call_count == 1 + len(plan["keyframes"])


@pytest.mark.parametrize("stored_tools", ["all", "none", "mixed"])
def test_prepared_geometry_preserves_path_lengths_and_range_boundaries(robot, stored_tools):  # noqa: F811
    from lerobot.policies.flash.geometry import transform

    plan = range_plan(robot, size=9, approach=0.002)
    for i, key in enumerate(plan["keyframes"]):
        key["reference_frame"] = i // 3
        if stored_tools == "all" or (stored_tools == "mixed" and i % 2):
            key["demo_tool"] = deepcopy(key["reference_from_tool"])
            key["demo_tool"][1][3] += 0.0003 * i
    prepared = PreparedDemoPlan(plan)
    reference = np.eye(4)
    reference[:3, 3] = [0.02, -0.03, 0.04]
    for start in range(len(plan["keyframes"])):
        end = start + 1
        while (
            end < len(plan["keyframes"])
            and plan["keyframes"][end]["reference_frame"] == plan["keyframes"][start]["reference_frame"]
        ):
            end += 1
        positions = np.asarray(
            [
                transform(key.get("demo_tool", reference @ transform(key["reference_from_tool"])))[:3, 3]
                for key in plan["keyframes"][start:end]
            ]
        )
        expected = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
        assert prepared.range_ends[start] == end
        assert prepared.path_length(start, end, reference) == expected


def test_prepared_geometry_owns_input_and_rejects_invalid_future_pose(robot):  # noqa: F811
    plan = range_plan(robot, size=9)
    prepared = PreparedDemoPlan(plan)
    original = deepcopy(plan["keyframes"])
    plan["keyframes"][-1]["reference_from_tool"][0][3] += 0.1
    assert prepared.data["keyframes"] == original
    np.testing.assert_array_equal(prepared.reference_tools[-1], original[-1]["reference_from_tool"])
    plan["keyframes"][-1]["reference_from_tool"][0][0] = 2.0
    with pytest.raises(ValueError, match="SO\\(3\\)"):
        PreparedDemoPlan(plan)


@pytest.mark.parametrize("size", [1, 3])
def test_legacy_path_metadata_still_rejects_invalid_composed_pose(robot, size):  # noqa: F811
    prepared = PreparedDemoPlan(range_plan(robot, size=size))
    invalid_reference = np.eye(4)
    invalid_reference[0, 0] = 2.0
    with pytest.raises(ValueError, match="SO\\(3\\)"):
        prepared.path_length(0, size, invalid_reference)


def test_live_replanning_only_validates_new_observations(robot, tmp_path, monkeypatch):  # noqa: F811
    from lerobot.policies.flash import demo_execution

    plan = range_plan(robot, size=90, reference="object_1")
    for key in plan["keyframes"]:
        key["demo_tool"] = deepcopy(key["reference_from_tool"])
        key["gripper"] = 10
    driver = Driver(plan, robot, tmp_path)
    validate = Mock(wraps=demo_execution.transform)
    monkeypatch.setattr(demo_execution, "transform", validate)
    for i in range(8):
        pose = np.eye(4)
        pose[0, 3] = i * 0.000001
        driver.loop.observations = evidence(pose)
        driver.step()
    assert validate.call_count > 1  # The test must actually exercise replanning.
    assert validate.call_count <= 8  # Only the fresh observed pose, not 90 fixed poses per job.
    for args, _ in validate.call_args_list:
        np.testing.assert_array_equal(np.asarray(args[0])[:3, :3], np.eye(3))
        assert abs(np.asarray(args[0])[0, 3]) < 0.00001


@pytest.mark.parametrize("capacity", [2, 6, 9])
def test_live_queue_bounds_entry_and_demo_without_repeating_ik(robot, tmp_path, capacity):  # noqa: F811
    plan = range_plan(robot, approach=0.01)
    expected = plan_demo_range(plan, robot.cartesian_model(), 0, plan["keyframes"][0]["state"], {}, 1)
    driver = Driver(plan, robot, tmp_path, capacity=capacity)
    driver.loop.model.inverse = Mock(wraps=driver.loop.model.inverse)
    while not driver.sent or not driver.sent[-1].interval.startswith("demo:"):
        driver.step()
        if driver.loop._entry_remaining > driver.loop.queue_actions:
            # Both endpoint refinements precede approach dispatch; refilling
            # its bounded queue must not solve that endpoint again.
            assert driver.loop.model.inverse.call_count == 2
    driver.complete()
    assert command_values(driver.sent) == command_values(expected.actions)
    assert driver.loop.model.inverse.call_count == 1 + len(plan["keyframes"])
    assert len(driver.loop._completed_ranges) == 1
    assert driver.loop._completed_ranges[0]["recorded_demo_duration_s"] == expected.demo_duration_s
    robot.connect.assert_not_called()
    robot.send_action.assert_not_called()


def test_late_refill_holds_then_sends_every_command_once(robot, tmp_path):  # noqa: F811
    plan = range_plan(robot)
    expected = plan_demo_range(plan, robot.cartesian_model(), 0, plan["keyframes"][0]["state"], {}, 1)
    driver = Driver(plan, robot, tmp_path)
    while not driver.loop._future_append:
        driver.step(finish=not driver.sent)
    for _ in range(12):
        driver.step(finish=False)
    assert not driver.loop._queue.snapshot().pending
    sent = len(driver.sent)
    held = driver.loop._motor.robot.state.copy()
    for _ in range(3):
        assert driver.step(finish=False) is None
    assert len(driver.sent) == sent
    assert driver.loop._motor.robot.state == held
    driver.complete()
    assert command_values(driver.sent) == command_values(expected.actions)
    assert driver.loop._motor.metrics.starved > 0


@pytest.mark.parametrize("capacity", [2, 6, 9])
def test_pose_noise_every_tick_keeps_each_planning_job_bounded(robot, tmp_path, capacity):  # noqa: F811
    plan = range_plan(robot, size=30, reference="object_1", approach=0.004)
    # Keep the reference unlocked throughout; no grasp may hide the noisy-update path.
    for key in plan["keyframes"]:
        key["gripper"] = 10
    driver = Driver(plan, robot, tmp_path, capacity=capacity)
    inverse = driver.loop.model.inverse = Mock(wraps=driver.loop.model.inverse)
    jobs = []
    for tick in range(1000):
        if driver.loop.status == "complete":
            break
        pose = np.eye(4)
        pose[0, 3] = (tick + 1) * 1e-9
        driver.loop.observations = evidence(pose)
        before = inverse.call_count
        driver.step()
        calls = inverse.call_count - before
        if calls:
            jobs.append(calls)
            assert not driver.loop._future_append
        # One initial-target solve plus at most capacity demo solves, even
        # when none of the previous plan's continuation can be reused.
        assert calls <= capacity + 1
    assert driver.loop.status == "complete"
    assert len(jobs) >= len(plan["keyframes"])
    assert max(jobs) == capacity + 1  # Exercise the largest job, not only the approach.
    assert [a.interval for a in driver.sent if a.interval.startswith("demo:")] == [
        f"demo:{key['frame']}" for key in plan["keyframes"]
    ]
    assert sum(a.interval_complete for a in driver.sent) == 1


def pending_mose3_refill(robot, tmp_path, monkeypatch):  # noqa: F811
    from types import SimpleNamespace

    from lerobot.policies.flash import demo_live_worker

    plan = range_plan(robot, size=15, reference="object_1")
    plan.update(tracking_method="mose3", demo_motion_resolved=True)
    for key in plan["keyframes"]:
        key.update(reference_key="pad", gripper=10)
    driver = Driver(plan, robot, tmp_path)
    loop = driver.loop
    monkeypatch.setattr(demo_live_worker, "time", SimpleNamespace(perf_counter=lambda: driver.now))

    def live(y):
        pose = np.eye(4)
        pose[1, 3] = y
        values = evidence(pose, status="depth_supported", source=driver.now)
        values["object_1"].update(reference_key="pad", diagnostics={"action_eligible": True})
        return values

    loop.observations = live(0)
    for _ in range(3):
        driver.step()
    loop._plan_next()
    assert loop._future_append
    return driver, live


def test_refill_keeps_dispatching_during_continuous_tracking(robot, tmp_path, monkeypatch):  # noqa: F811
    driver, live = pending_mose3_refill(robot, tmp_path, monkeypatch)
    # The refill finishes with only one queued command left. A noisy reading
    # must not introduce a hold while the replacement takes two ticks.
    driver.step(finish=False)
    driver.step(finish=False)
    driver.planner.finish()
    driver.loop.observations = live(0.000055)
    assert driver.step(finish=False).requested.interval == "demo:3"
    assert driver.step(finish=False).requested.interval == "demo:4"
    assert driver.step().requested.interval == "demo:5"
    assert driver.loop.evidence["camera_from_reference"][1][3] == 0.000055


@pytest.mark.parametrize(("missed_ticks", "recovery_lost"), [(5, False), (35, False), (35, True)])
def test_refill_cannot_dispatch_an_old_target_after_recovery(
    robot,  # noqa: F811
    tmp_path,
    monkeypatch,
    missed_ticks,
    recovery_lost,
):
    driver, live = pending_mose3_refill(robot, tmp_path, monkeypatch)
    loop = driver.loop
    plan = loop.plan
    driver.planner.finish()
    loop.observations = {}
    for _ in range(missed_ticks):
        driver.step(finish=False)
    assert loop.index == 4
    loop.observations = live(0.012)
    # Run one motor tick before the replacement IK can finish.
    assert driver.step(finish=False) is None
    if recovery_lost:
        # The new solve is discarded. The previous continuation still owes frame 4.
        loop.observations = {}
        assert driver.step() is None
        loop.observations = live(0)
    driver.complete()
    sent = [a for a in driver.sent if a.interval.startswith("demo:")]
    assert [a.interval for a in sent] == [f"demo:{i}" for i in range(15)]
    target = np.linalg.inv(plan["base_from_camera"]) @ sent[4].tool_target
    delta = target - plan["keyframes"][4]["reference_from_tool"]
    np.testing.assert_allclose(delta[:3, 3], [0, 0 if recovery_lost else 0.012, 0], atol=1e-10)


def test_refill_appends_after_commands_deferred_by_a_slow_motor_read(robot, tmp_path):  # noqa: F811
    plan = range_plan(robot)
    expected = plan_demo_range(plan, robot.cartesian_model(), 0, plan["keyframes"][0]["state"], {}, 1)
    driver = Driver(plan, robot, tmp_path)
    while not driver.loop._future_append:
        driver.step(finish=not driver.sent)
    # This is the same deadline slip MotorLoop handles after a slow bus read.
    driver.now += 0.2
    driver.step(finish=False)
    driver.complete()
    assert driver.loop._motor.metrics.skipped_ticks > 0
    assert command_values(driver.sent) == command_values(expected.actions)


@pytest.mark.parametrize("entry_left", [4, 8])
def test_late_target_update_preserves_remaining_approach_and_demo_order(robot, tmp_path, entry_left):  # noqa: F811
    plan = range_plan(robot, reference="object_1", approach=0.004)
    driver = Driver(plan, robot, tmp_path)
    driver.step()
    entry_count = driver.loop._planned.entry_ticks
    while driver.loop._entry_remaining > entry_left:
        driver.step()
    moved = np.eye(4)
    moved[1, 3] = 0.003
    driver.loop.observations = evidence(moved)
    driver.loop._plan_next()
    assert not driver.loop._future_append
    for _ in range(10):
        driver.step(finish=False)
    driver.complete()
    assert sum(a.interval.startswith("entry:") for a in driver.sent) == entry_count
    demos = [a for a in driver.sent if a.interval.startswith("demo:")]
    assert [a.interval for a in demos] == [f"demo:{i}" for i in range(len(plan["keyframes"]))]
    expected_reference = np.asarray(plan["base_from_camera"]) @ moved
    assert driver.loop.evidence["camera_from_reference"] == moved.tolist()
    np.testing.assert_allclose(
        demos[-1].tool_target, expected_reference @ plan["keyframes"][-1]["reference_from_tool"]
    )


def test_gripper_change_during_pending_target_update_keeps_tracking(robot, tmp_path):  # noqa: F811
    plan = range_plan(robot, reference="object_1")
    for key in plan["keyframes"][2:]:
        key["gripper"] = 60
    state = plan["keyframes"][0]["state"]
    expected = plan_demo_range(plan, robot.cartesian_model(), 0, state, evidence(), 1)
    driver = Driver(plan, robot, tmp_path)
    while driver.loop.index < 1:
        driver.step()
    moved = np.eye(4)
    moved[1, 3] = 0.003
    driver.loop.observations = evidence(moved)
    driver.loop._plan_next()
    assert driver.planner.jobs and not driver.loop._future_append
    while driver.loop.index < 3:
        driver.step(finish=False)
    driver.planner.finish()
    driver.loop._publish_ready()
    assert driver.loop.evidence["camera_from_reference"] == moved.tolist()
    driver.loop.observations = {}
    driver.complete()
    assert [a.interval for a in driver.sent] == [a.interval for a in expected.actions]
    np.testing.assert_allclose(
        driver.sent[-1].tool_target,
        np.asarray(plan["base_from_camera"]) @ moved @ plan["keyframes"][-1]["reference_from_tool"],
    )


@pytest.mark.parametrize("late_ticks", [0, 2])
def test_replacement_smooths_only_matching_unsent_targets(robot, tmp_path, late_ticks):  # noqa: F811
    from scipy.spatial.transform import Rotation

    plan = range_plan(robot, reference="object_1")
    driver = Driver(plan, robot, tmp_path)
    for _ in range(7):
        driver.step()
    first = driver.loop.index
    pending = driver.loop._queue.snapshot().pending
    assert len(pending) == 5
    moved = np.eye(4)
    moved[1, 3] = 0.012
    moved[:3, :3] = Rotation.from_euler("z", 9, degrees=True).as_matrix()
    driver.loop.observations = evidence(moved, source=driver.now)
    for _ in range(late_ticks):
        driver.step(finish=False)
    driver.step()
    assert driver.loop.evidence["new_target_weights"] == {
        action.interval: step / 5 for step, action in enumerate(pending, 1)
    }
    driver.complete()
    sent = [a for a in driver.sent if a.interval.startswith("demo:")]
    keys = plan["keyframes"]
    assert [a.interval for a in sent] == [f"demo:{k['frame']}" for k in keys]
    base = np.asarray(plan["base_from_camera"])
    for i, (key, action) in enumerate(zip(keys, sent, strict=True)):
        assert action.action["gripper.pos"] == key["gripper"]
        old = base @ key["reference_from_tool"]
        new = base @ moved @ key["reference_from_tool"]
        fraction = 0 if i < first + late_ticks else min(1, (i - first + 1) / len(pending))
        actual = np.asarray(action.tool_target)
        np.testing.assert_allclose(actual[:3, 3], old[:3, 3] + fraction * (new - old)[:3, 3], atol=1e-10)
        angle = Rotation.from_matrix(actual[:3, :3] @ old[:3, :3].T).magnitude()
        assert np.degrees(angle) == pytest.approx(9 * fraction, abs=1e-8)
    robot.connect.assert_not_called()


def test_next_target_tracks_the_last_observed_demo_sample(robot, tmp_path):  # noqa: F811
    plan = range_plan(robot, size=15, reference="object_1")
    plan["demo_poses"] = {}
    for i, key in enumerate(plan["keyframes"]):
        pose = np.eye(4)
        pose[0, 3] = i * 0.0002
        plan["demo_poses"][str(i)] = {"object_1": pose.tolist()}
        key["demo_camera_from_reference"] = np.eye(4).tolist()
        key["demo_tool"] = deepcopy(key["reference_from_tool"])
    # Leave at most one unsent command to isolate the live target from smoothing.
    driver = Driver(plan, robot, tmp_path, capacity=2)
    for _ in range(30):
        i = driver.loop.index
        if i == 15:
            break
        # A stationary measured object can lag the moving demonstration.
        # A delayed observation must use its capture time, even after a grip.
        j = max(0, i - (3 if i == 10 else 1))
        observed = np.eye(4)
        if i >= 3:
            observed[0, 3] = 0.001
        if i == 10:
            observed[0, 3] = 0.009  # Older than the last accepted observation.
        stamp = driver.now - (2 / 30 if i == 10 else 0)
        driver.loop.observations = evidence(observed, source=stamp)
        receipt = driver.step()
        if not receipt or not receipt.requested.interval.startswith("demo:"):
            continue
        target = np.linalg.inv(plan["base_from_camera"]) @ receipt.requested.tool_target
        delta = target - plan["keyframes"][i]["demo_tool"]
        if i == 10:
            j, observed[0, 3] = 8, 0.001
        assert delta[0, 3] == pytest.approx(observed[0, 3] - j * 0.0002, abs=1e-10)
    driver.complete()
    assert [a.interval for a in driver.sent if a.interval.startswith("demo:")] == [
        f"demo:{i}" for i in range(15)
    ]


def test_open_loop_samples_each_range_only_at_entry(robot, tmp_path):  # noqa: F811
    plan = range_plan(robot, size=10, reference="object_1")
    plan["closed_loop"] = False
    for key in plan["keyframes"][5:]:
        key["reference_frame"] = 5
    driver = Driver(plan, robot, tmp_path)
    first, second = np.eye(4), np.eye(4)
    first[1, 3], second[1, 3] = 0.004, -0.006
    driver.loop.observations = evidence(first)
    driver.step()
    driver.loop.observations = evidence(second)
    driver.complete()
    sent = [a for a in driver.sent if a.interval.startswith("demo:")]
    targets = np.linalg.inv(plan["base_from_camera"]) @ np.array([a.tool_target for a in sent])
    for i, key in enumerate(plan["keyframes"]):
        expected = (first if i < 5 else second) @ key["reference_from_tool"]
        np.testing.assert_allclose(targets[i], expected, atol=1e-10)
    robot.connect.assert_not_called()


def test_ranges_finish_only_after_their_last_frame_then_acquire_next_reference(robot, tmp_path):  # noqa: F811
    plan = range_plan(robot, size=15)
    second = deepcopy(plan["keyframes"][:8])
    for key in second:
        key["frame"] += 40
        key["reference_frame"] = 40
        key["reference"] = "object_1"
        key["reference_from_tool"] = (
            np.linalg.inv(plan["base_from_camera"]) @ key["reference_from_tool"]
        ).tolist()
    plan["keyframes"].extend(second)
    driver = Driver(plan, robot, tmp_path)
    driver.loop.observations = {}
    while not driver.loop._completed_ranges:
        driver.step()
    assert driver.loop.index == 15
    for _ in range(5):
        assert driver.step() is None
    assert "needs a pose" in driver.loop.status
    driver.loop.observations = evidence()
    driver.complete()
    assert len(driver.loop._completed_ranges) == 2
    assert [a.interval for a in driver.sent if a.interval.startswith("demo:")] == [
        f"demo:{key['frame']}" for key in plan["keyframes"]
    ]
    assert sum(a.interval_complete for a in driver.sent) == 2


def test_cancel_does_not_publish_a_finished_refill(robot, tmp_path):  # noqa: F811
    driver = Driver(range_plan(robot), robot, tmp_path)
    while not driver.loop._future_append:
        driver.step(finish=not driver.sent)
    before = driver.loop._queue.snapshot()
    driver.loop.stop_event.set()
    driver.planner.finish()
    driver.loop._publish_ready()
    assert driver.loop._queue.snapshot() == before


def test_status_fk_uses_separate_model_from_pending_ik(robot, tmp_path):  # noqa: F811
    driver = Driver(range_plan(robot), robot, tmp_path)
    driver.loop._submit()
    driver.loop.model.forward = Mock(side_effect=AssertionError("status touched IK data"))
    driver.loop._record_status(1)
    driver.loop.model.forward.assert_not_called()


def test_actual_planner_thread_refills_and_completes_simulation(robot, tmp_path):  # noqa: F811
    plan = range_plan(robot, size=15)
    expected = plan_demo_range(plan, robot.cartesian_model(), 0, plan["keyframes"][0]["state"], {}, 1)
    loop = ExecutionLoop(plan, robot, tmp_path, Event(), simulate=True)
    publish = loop._queue.publish
    depths = []

    def bounded_publish(*args, **kwargs):
        publish(*args, **kwargs)
        depths.append(len(loop._queue.snapshot().pending))

    loop._queue.publish = bounded_publish
    try:
        loop.start()
        deadline = perf_counter() + 5
        while loop.status not in {"complete", "failed"} and perf_counter() < deadline:
            sleep(0.01)
        assert loop.status == "complete", loop.error
    finally:
        loop.close()
    assert len(depths) > 1 and max(depths) <= loop.queue_actions
    sent = [tick["requested"] for tick in loop._motor_trace if tick["requested"] is not None]
    assert sent == [action.action for action in expected.actions]
    robot.connect.assert_not_called()
    robot.send_action.assert_not_called()


def test_failed_later_ik_chunk_stops_execution_without_publishing_partial_work(robot, tmp_path):  # noqa: F811
    plan = range_plan(robot, size=15)
    loop = ExecutionLoop(plan, robot, tmp_path, Event(), simulate=True)
    inverse = loop.model.inverse
    solves = 0

    def fail_in_refill(*args):
        nonlocal solves
        solves += 1
        if solves == 8:
            raise ValueError("later IK failed")
        return inverse(*args)

    loop.model.inverse = fail_in_refill
    try:
        loop.start()
        deadline = perf_counter() + 5
        while loop.status not in {"complete", "failed"} and perf_counter() < deadline:
            sleep(0.01)
        assert loop.status == "failed"
    finally:
        loop.close()
    assert str(loop.error) == "later IK failed"
    assert 0 < loop.commands_sent <= loop.queue_actions
    assert loop._revision == 1  # Only the initial chunk was published.
    assert not loop.thread.is_alive()
    robot.connect.assert_not_called()
    robot.send_action.assert_not_called()


def test_single_tool_flow_matches_an_equivalent_tracker_update(robot, tmp_path, monkeypatch):  # noqa: F811
    """Feed one planner pixels and the other a new pose. Compare dispatched tool targets."""
    from types import SimpleNamespace

    from lerobot.policies.flash import demo_live_worker
    from lerobot.policies.flash.pose_flow import PoseFlow

    plan = range_plan(robot, size=18, reference="object_1")
    plan.update(tracking_method="mose3", mose3_pose_mode="rgbd", demo_motion_resolved=True)
    for key in plan["keyframes"]:
        key.update(reference_key="toy", gripper=10)
    center = np.eye(4)
    center[2, 3] = 0.4
    rgb = np.random.default_rng(9).integers(0, 256, (128, 160, 3), dtype=np.uint8)
    mask = np.ones(rgb.shape[:2], bool)

    def dispatch(use_flow):
        driver = Driver(plan, robot, tmp_path)
        loop = driver.loop
        monkeypatch.setattr(demo_live_worker, "time", SimpleNamespace(perf_counter=lambda: driver.now))
        obj = {
            "status": "depth_supported",
            "reference_key": "toy",
            "pose": np.eye(4),
            "diagnostics": {"action_eligible": True},
            "anchors": [{"camera_pose": center}],
        }
        frame = SimpleNamespace(
            rgb=rgb,
            frame_id=10,
            source_time_s=driver.now,
            intrinsics=np.array([[400, 0, 80], [0, 400, 64], [0, 0, 1]]),
        )
        flow = PoseFlow()
        row = {"objects": {"object_1": obj}}
        flow.reset(frame, row, {"object_1": mask}, loop.observe)
        while loop.index < 3:
            assert len(driver.sent) < 15
            driver.step()
        if use_flow:
            flow.advance(SimpleNamespace(frame_id=11, source_time_s=driver.now, rgb=np.roll(rgb, 3, axis=1)))
        else:
            moved = np.eye(4)
            moved[0, 3] = 0.003
            loop.observations = {"object_1": dict(obj, pose=moved, source_time_s=driver.now)}
        driver.complete()
        return np.array([a.tool_target for a in driver.sent if a.interval.startswith("demo:")])

    via_flow = dispatch(True)
    via_pose = dispatch(False)
    assert len(via_flow) == 18
    np.testing.assert_allclose(via_flow, via_pose, atol=0.0001)
    assert np.linalg.norm(via_flow[0, :3, 3] - via_flow[-1, :3, 3]) > 0.0029
    robot.connect.assert_not_called()

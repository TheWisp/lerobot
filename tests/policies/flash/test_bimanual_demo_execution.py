"""Exercise both calibrated SO107 arms through FLASH without opening a port."""

import json
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from lerobot.datasets.camera_calibration import attach_robot_geometry
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.flash.demo_document import DemoKeyframe, DemoObject, atomic_json, load_document
from lerobot.policies.flash.demo_execution import (
    PreparedDemoPlan,
    compile_actions,
    plan_demo_range,
    validate_demo,
)
from lerobot.policies.flash.demo_live_worker import ExecutionLoop
from lerobot.policies.flash.demo_trajectory import read_demo_trajectory
from lerobot.policies.flash.rollout_diagnostics import read_diagnostics
from lerobot.policies.flash.rollout_recording import RunJournal
from lerobot.policies.flash.rollout_trajectory import read_trajectory
from lerobot.robots.bi_so107_follower import BiSO107Follower, BiSO107FollowerConfig
from lerobot.robots.geometry import RobotGeometry
from lerobot.robots.so107_description.joint_alignment import MOTOR_NAMES


@pytest.fixture
def geometry():
    left, right = np.eye(4), np.eye(4)
    left[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    left[:3, 3] = [0.15, 0.1, -0.2]
    right[:3, :3] = np.diag([-1, -1, 1])
    right[0, 3] = 0.5
    return {
        "robot_id": "rig",
        "shared_camera": "top",
        "arms": {
            side: {
                "robot_id": f"rig_{side}",
                "tool_point": {"offset_m": [0.02, -0.025, -0.017]},
                "cameras": {
                    "top": {
                        "identity": {"type": "intelrealsense", "serial_number_or_name": "test"},
                        "T_base_cam": pose.tolist(),
                    }
                },
            }
            for side, pose in (("right", right), ("left", left))
        },
    }


@pytest.fixture
def robot(tmp_path, geometry):
    pytest.importorskip("pink")
    measurements = tmp_path / "measurements"
    left_cameras = geometry["arms"]["left"]["cameras"]
    left_cameras["overhead"] = left_cameras.pop("top")
    for side in ("left", "right"):
        atomic_json(measurements / f"rig_{side}.json", geometry["arms"][side])
        atomic_json(
            tmp_path / f"rig_{side}.json",
            {
                name: {"id": i, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 4095}
                for i, name in enumerate(MOTOR_NAMES, 1)
            },
        )
    robot = BiSO107Follower(
        BiSO107FollowerConfig(
            id="rig",
            calibration_dir=tmp_path,
            geometry_path=measurements,
            left_arm_port="/never/left",
            right_arm_port="/never/right",
            left_arm_use_degrees=True,
        )
    )
    robot.connect = Mock(side_effect=AssertionError("unexpected physical connection"))
    for arm, gripper in ((robot.left_arm, 70), (robot.right_arm, 25)):
        arm.get_state_observation = Mock(
            return_value=dict(zip(arm.action_features, [0, -30, 45, 0, -30, 0, gripper], strict=True))
        )
        arm.send_action = Mock(side_effect=lambda action: action)
    return robot


def test_requires_same_fixed_camera_and_correct_arm_ids(geometry):
    right = geometry["arms"]["right"]
    right["cameras"]["top"]["identity"]["serial_number_or_name"] = "another"
    with pytest.raises(ValueError, match="same calibrated camera"):
        RobotGeometry(geometry, robot_id="rig")
    right["robot_id"] = "rig_left"
    with pytest.raises(ValueError, match="robot ID"):
        RobotGeometry(geometry, robot_id="rig")


@pytest.fixture
def episode(tmp_path, robot):
    state = robot.get_state_observation()
    camera = "observation.images.top"
    features = {
        key: {"dtype": "float32", "shape": (14,), "names": list(state)}
        for key in ("observation.state", "action")
    }
    intrinsics = {"width": 16, "height": 16, "fx": 12, "fy": 12, "cx": 8, "cy": 8}
    features[camera] = {
        "dtype": "image",
        "shape": (16, 16, 3),
        "names": ["height", "width", "channels"],
        "info": {"camera": {"intrinsics": intrinsics}},
    }
    ds = LeRobotDataset.create("test/arms", root=tmp_path / "demo", fps=30, features=features)
    attach_robot_geometry(ds.meta, robot)
    for i in range(3):
        state["right_shoulder_pan.pos"] = i
        action = {**state, "left_gripper.pos": 50 - i, "right_gripper.pos": 40 + i}
        ds.add_frame(
            {
                "task": "move",
                "observation.state": np.array(list(state.values()), np.float32),
                "action": np.array(list(action.values()), np.float32),
                camera: np.zeros((16, 16, 3), np.uint8),
            }
        )
    ds.save_episode()
    ds.finalize()
    ds = LeRobotDataset("test/arms", root=ds.root)
    doc, _ = load_document(ds, 0)
    doc.objects = [DemoObject(id="object_1", name="toy")]
    doc.keyframes = [DemoKeyframe(frame=i, reference="world") for i in range(3)]
    return ds, doc


def test_shared_object_moves_both_tools_and_preserves_independent_commands(episode, robot):
    ds, doc = episode
    for key in doc.keyframes:
        key.reference = "object_1"
    model = validate_demo(ds, doc, robot, "top")
    state = robot.get_state_observation()
    np.testing.assert_allclose(model.degrees(state)[[1, 7]], [-30, -54])
    tools = model.forward(state)
    camera_tools = []
    rig = robot.geometry.to_dict()
    for i, side in enumerate(("left", "right")):
        arm = {k.removeprefix(f"{side}_"): v for k, v in state.items() if k.startswith(f"{side}_")}
        base = rig["arms"][side]["cameras"][rig["shared_camera"]]["T_base_cam"]
        np.testing.assert_allclose(tools[i], model.arms[side].forward(arm))
        camera_tools.append(np.linalg.inv(base) @ tools[i])
    reference = {"status": "observed_candidate", "pose": np.eye(4)}
    plan = compile_actions(ds, 0, doc, robot, "top", model, {0: reference}, {})
    np.testing.assert_allclose(plan["keyframes"][0]["demo_tool"], camera_tools)
    with pytest.raises(ValueError, match="recorded camera calibration"):
        PreparedDemoPlan({**plan, "base_from_camera": plan["base_from_camera"][::-1]})
    with pytest.raises(ValueError, match="per arm"):
        PreparedDemoPlan({**plan, "keyframes": [{**plan["keyframes"][0], "gripper": 50}]})
    moved = np.eye(4)
    moved[0, 3] = 0.002
    observed = {"object_1": {**reference, "pose": moved.tolist()}}
    planned = plan_demo_range(plan, model, 0, state, observed, 1)
    demo = [a for a in planned.actions if a.interval.startswith("demo:")]
    assert len(demo) == 3
    np.testing.assert_allclose(planned.reference_pose, moved)
    np.testing.assert_allclose(
        np.linalg.inv(plan["base_from_camera"]) @ demo[0].tool_target, moved @ camera_tools, atol=1e-10
    )
    # Pink trades posture against task error. Compare with the same independent
    # solves in each physical base, including the reversed right-hand x axis.
    for i, side in enumerate(("left", "right")):
        solver = model.arms[side]
        seed = {k.removeprefix(f"{side}_"): v for k, v in state.items() if k.startswith(f"{side}_")}
        goal = solver.forward(seed)
        # +2 mm in camera X is +2 mm in left Y and -2 mm in right X.
        goal[:3, 3] += [0, 0.002, 0] if side == "left" else [-0.002, 0, 0]
        expected = solver.inverse(solver.inverse(seed, goal), goal)
        for joint, value in expected.items():
            assert demo[0].action[f"{side}_{joint}"] == pytest.approx(value, abs=1e-7)
        actual = np.linalg.inv(plan["base_from_camera"][i]) @ model.forward(demo[0].action)[i]
        assert actual[0, 3] > camera_tools[i][0, 3]
    assert planned.demo_path_m > 0
    for i, command in enumerate(demo):
        assert command.action.keys() == robot.action_features.keys()
        assert robot.send_action(command.action) == command.action
        assert robot.left_arm.send_action.call_args.args[0]["gripper.pos"] == 50 - i
        assert robot.right_arm.send_action.call_args.args[0]["gripper.pos"] == 40 + i


def test_partial_rest_position_fails_before_connecting(episode, robot, tmp_path):
    ds, doc = episode
    model = validate_demo(ds, doc, robot, "top")
    plan = compile_actions(ds, 0, doc, robot, "top", model, {}, {})
    rest = robot.get_state_observation()
    del rest["right_shoulder_pan.pos"]
    with pytest.raises(ValueError, match="complete rest position"):
        ExecutionLoop(plan, robot, tmp_path, Event(), simulate=False, rest_position=rest)
    robot.connect.assert_not_called()


def test_world_replay_and_saved_paths_include_both_hands(episode, robot, tmp_path):
    ds, doc = episode
    model = validate_demo(ds, doc, robot, "top")
    plan = compile_actions(ds, 0, doc, robot, "top", model, {}, {})
    atomic_json(tmp_path / "plan.json", plan)
    journal = RunJournal(tmp_path)
    try:
        loop = ExecutionLoop(plan, robot, tmp_path, Event(), simulate=True, journal=journal)
        loop.start()
        loop.thread.join(timeout=10)
        assert loop.error is None
        assert loop.status == "complete"
        assert not loop.thread.is_alive()
    finally:
        journal.close()
    robot.connect.assert_not_called()
    assert [loop.state[key] for key in model.gripper_names] == [48, 42]
    for side in ("left", "right"):
        (robot.config.geometry_path / f"rig_{side}.json").unlink()
    original = read_demo_trajectory(ds, 0, doc.camera)
    rollout = read_trajectory(tmp_path)
    for trajectory in (original, rollout):
        assert {p["tool"] for p in trajectory["points"]} == {"left", "right"}
        assert len(trajectory["spans"]) == 2
    for side in ("left", "right"):
        expected = [p["position"] for p in original["points"] if p["tool"] == side]
        dispatched = [
            p["position"] for p in rollout["points"] if p["tool"] == side and p["source"] == "adapted_target"
        ]
        np.testing.assert_allclose(dispatched, expected)
    diagnostics = read_diagnostics(tmp_path)["execution"]
    assert diagnostics["feedback_horizontal_mm"]["max"] < 1e-6
    assert np.shape(diagnostics["feedback_base_xyz_median_mm"]) == (2, 3)
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    residuals = [
        sample for event in events if event["kind"] == "plan.published" for sample in event["ik_feasibility"]
    ]
    assert len(residuals) == len(doc.keyframes)
    assert all(len(sample["tools"]) == 2 for sample in residuals)


def test_arm_selection_changes_stage_and_only_adapts_selected_targets(episode, robot):
    from lerobot.policies.flash.demo_document import save_document, tracking_selection
    from lerobot.policies.flash.demo_preview import demo_stages

    ds, doc = episode
    before = tracking_selection(doc)
    for key, selected in zip(doc.keyframes, (["left"], ["right"], None), strict=True):
        key.reference = "object_1"
        key.arms = selected
    save_document(ds, 0, doc)
    saved, _ = load_document(ds, 0)
    assert tracking_selection(saved) == before
    assert [s["arms"] for s in demo_stages(saved)] == [["left"], ["right"], ["left", "right"]]
    model = validate_demo(ds, saved, robot, "top")
    original = np.eye(4)
    original[:3, 3] = [0.1, 0.01, 0.4]
    refs = {i: {"status": "observed_candidate", "pose": original} for i in range(3)}
    plan = compile_actions(ds, 0, saved, robot, "top", model, refs, {})
    assert [k["reference_frame"] for k in plan["keyframes"]] == [0, 1, 2]
    live = original.copy()
    live[0, 3] += 0.02
    observations = {"object_1": {"status": "observed_candidate", "pose": live}}
    for i, dx in enumerate(([0.02, 0], [0, 0.02], [0.02, 0.02])):
        part = plan_demo_range(
            plan, model, i, robot.get_state_observation(), observations, 1, include_entry=False
        )
        assert part.next_index == i + 1
        (command,) = part.actions
        actual = np.linalg.inv(plan["base_from_camera"]) @ command.tool_target
        expected = np.array(plan["keyframes"][i]["demo_tool"])
        expected[:, 0, 3] += dx
        np.testing.assert_allclose(actual, expected, atol=1e-10)
        assert [command.action[k] for k in model.gripper_names] == [50 - i, 40 + i]
    saved.keyframes[0].arms = ["unknown"]
    with pytest.raises(ValueError, match="Invalid arm selection"):
        save_document(ds, 0, saved)


def test_gripper_change_does_not_disable_selected_stage(episode, robot, tmp_path):
    from tests.policies.flash.test_bounded_demo_queue import Driver

    ds, doc = episode
    for key in doc.keyframes:
        key.reference = "object_1"
        key.arms = ["right"]
    model = validate_demo(ds, doc, robot, "top")
    initial = {"status": "observed_candidate", "pose": np.eye(4)}
    plan = compile_actions(ds, 0, doc, robot, "top", model, {0: initial}, {"closed_loop": True})
    driver = Driver(plan, robot, tmp_path)
    while driver.loop.index < 2:
        assert len(driver.sent) < 20
        driver.step()
    moved = np.eye(4)
    moved[0, 3] = 0.012
    driver.loop.observations = {"object_1": dict(initial, pose=moved)}
    driver.complete()
    target = np.linalg.inv(plan["base_from_camera"]) @ driver.sent[-1].tool_target
    diff = target - plan["keyframes"][-1]["demo_tool"]
    np.testing.assert_allclose(diff[:, 0, 3], [0, 0.012], atol=1e-10)


def test_parallel_pushes_use_both_matches_then_end_at_recorded_tools(episode, robot):
    from lerobot.policies.flash.demo_execution import missing_reference
    from lerobot.policies.flash.demo_preview import demo_stages

    ds, doc = episode
    doc.objects.append(DemoObject(id="object_2", name="ring"))
    doc.keyframes = [
        DemoKeyframe(frame=i, reference=role, end_reference="world", arms=[arm])
        for i in range(3)
        for arm, role in (("right", "object_2"), ("left", "object_1"))
    ]
    model = validate_demo(ds, doc, robot, "top")
    assert {(s["start"], s["end"], s["reference"]) for s in demo_stages(doc)} == {
        (0, 2, "object_1"),
        (0, 2, "object_2"),
    }
    references, observed = {}, {}
    for role, dx in (("object_1", -0.002), ("object_2", 0.003)):
        demo = np.eye(4)
        demo[0, 3] = dx * 50
        references[0, role] = {"pose": demo, "status": "depth_supported", "reference_key": role}
        live = demo.copy()
        live[0, 3] += dx
        observed[role] = {
            "pose": live,
            "status": "depth_supported",
            "reference_key": role,
            "diagnostics": {"action_eligible": True},
            "source_time_s": 1.0,
        }
    plan = compile_actions(ds, 0, doc, robot, "top", model, references, {"tracking_method": "mose3"})
    assert [key["frame"] for key in plan["keyframes"]] == [0, 1, 2]
    first = plan["keyframes"][0]
    assert missing_reference(plan, first, {"object_2": observed["object_2"]}, now=1) == "object_1"
    wrong = {**observed, "object_1": observed["object_2"]}
    assert missing_reference(plan, first, wrong, now=1) == "object_1"
    with pytest.raises(ValueError, match="object_1 needs a pose"):
        plan_demo_range(plan, model, 0, first["state"], wrong, 1)
    result = plan_demo_range(plan, model, 0, first["state"], observed, 1, include_entry=False)
    assert len(result.actions) == 3
    for i, action in enumerate(result.actions):
        targets = np.linalg.inv(plan["base_from_camera"]) @ action.tool_target
        expected = np.array(plan["keyframes"][i]["demo_tool"])
        expected[:, 0, 3] += np.array([-0.002, 0.003]) * [1, 0.5, 0][i]
        np.testing.assert_allclose(targets, expected, atol=1e-10)
        assert [action.action[name] for name in model.gripper_names] == [50 - i, 40 + i]
    robot.connect.assert_not_called()


def test_lane_conflicts_and_transition_length(episode, robot):
    ds, doc = episode
    first = DemoKeyframe(frame=0, reference="object_1", arms=["left"])
    for arms in (None, ["left"], ["left", "right"]):
        doc.keyframes = [first, DemoKeyframe(frame=0, reference="world", arms=arms)]
        with pytest.raises(ValueError, match="per arm"):
            validate_demo(ds, doc, robot, "top")
    doc.keyframes = [DemoKeyframe(frame=0, reference="object_1", end_reference="world", arms=["right"])]
    with pytest.raises(ValueError, match="at least two frames"):
        validate_demo(ds, doc, robot, "top")


def test_offset_ranges_share_one_approach_regardless_of_annotation_order():
    from lerobot.policies.flash.demo_document import DemoDocument
    from lerobot.policies.flash.demo_ranges import demo_windows

    # The ring was annotated first. At frame 2 the left tool starts a
    # transition from an earlier approach, alongside the right tool.
    keys = [DemoKeyframe(frame=i, reference="object_2", arms=["right"]) for i in range(2, 5)] + [
        DemoKeyframe(frame=i, reference="object_1", arms=["left"], end_reference="world" if i >= 2 else None)
        for i in range(5)
    ]
    objects = [DemoObject(id="object_1", name="pad"), DemoObject(id="object_2", name="ring")]
    for order in (keys, list(reversed(keys))):
        doc = DemoDocument(source="test", objects=objects, keyframes=order)
        (window,) = demo_windows(doc)
        assert (window.start, window.end) == (0, 4)
        tracks = window.targets(["left", "right"])
        assert tracks[0][1] == {"start": "world", "end": "object_2", "weight": 0.0}
        assert tracks[1][1]["weight"] == 0.5
        assert tracks[3][0] == {"start": "object_1", "end": "world", "weight": 0.5}
        assert tracks[4][0]["weight"] == 1.0


@pytest.fixture
def parallel_push(episode, robot):
    """Two tools travel 1 mm per sample toward each other after frame 12."""
    from copy import deepcopy

    ds, doc = episode
    doc.objects.append(DemoObject(id="object_2", name="ring"))
    roles = ["object_1", "object_2"]
    doc.keyframes = [
        DemoKeyframe(frame=i, reference=role, end_reference="world", arms=[arm])
        for i in range(3)
        for arm, role in zip(("left", "right"), roles, strict=True)
    ]
    observed = {
        role: {
            "pose": np.eye(4),
            "status": "depth_supported",
            "reference_key": role,
            "diagnostics": {"action_eligible": True},
            "source_time_s": 1.0,
        }
        for role in roles
    }
    plan = compile_actions(
        ds,
        0,
        doc,
        robot,
        "top",
        validate_demo(ds, doc, robot, "top"),
        {(0, role): observed[role] for role in roles},
        {
            "tracking_method": "mose3",
            "mose3_pose_mode": "rgbd",
            "demo_motion_resolved": True,
            "closed_loop": True,
        },
    )
    first = plan["keyframes"][0]
    plan["keyframes"] = []
    for frame in range(48):
        key = deepcopy(first)
        key["frame"] = frame
        for arm, lane in enumerate(key["lanes"]):
            if frame < 12:
                lane["end"] = lane["start"]
            elif frame > 42:
                lane["start"] = "world"
            else:
                lane["weight"] = (frame - 12) / 30
            key["demo_tool"][arm][0][3] += (1 if arm == 0 else -1) * max(0, frame - 12) / 1000
        plan["keyframes"].append(key)
    return plan, observed


@pytest.mark.parametrize("shared", [False, True])
def test_live_stage_updates_every_sample_through_contact(parallel_push, robot, tmp_path, monkeypatch, shared):
    from types import SimpleNamespace

    from lerobot.policies.flash import demo_live_worker
    from tests.policies.flash.test_bounded_demo_queue import Driver

    plan, observed = parallel_push
    keys = plan["keyframes"]
    plan["demo_poses"] = {}
    for i, key in enumerate(keys):
        key["gripper"][0] += int(i >= 2)
        # Both the tool and the pushed object move 1 mm per frame from frame 12.
        pose = np.eye(4)
        pose[0, 3] = max(0, i - 12) / 1000
        plan["demo_poses"][str(i)] = {"object_1": pose.tolist()}
        if shared:
            key["anchors"].pop("object_2", None)
            key["lanes"][1] = {"start": "object_1", "end": "object_1", "weight": 0}
    # Leave at most one unsent command to isolate the live target from smoothing.
    driver = Driver(plan, robot, tmp_path, capacity=2)
    monkeypatch.setattr(demo_live_worker, "time", SimpleNamespace(perf_counter=lambda: driver.now))
    expected = []
    for _ in range(100):
        i = driver.loop.index
        if i == len(keys):
            break
        # Observe the last command. Vary the deviation even after a gripper change.
        offset = (i % 4) / 1000 if i >= 3 else 0
        pose = np.asarray(plan["demo_poses"][str(max(0, i - 1))]["object_1"])
        pose[0, 3] += offset
        live = {role: dict(obj, source_time_s=driver.now) for role, obj in observed.items()}
        live["object_1"]["pose"] = pose
        driver.loop.observations = live
        receipt = driver.step()
        if receipt and receipt.requested.interval.startswith("demo:"):
            influence = np.clip((42 - i) / 30, 0, 1)
            expected.append([offset * influence, offset if shared else 0])
    driver.complete()
    actions = [a for a in driver.sent if a.interval.startswith("demo:")]
    assert [a.interval for a in actions] == [f"demo:{i}" for i in range(48)]
    targets = np.linalg.inv(plan["base_from_camera"]) @ np.asarray([a.tool_target for a in actions])
    delta = targets - np.asarray([key["demo_tool"] for key in keys])
    np.testing.assert_allclose(delta[:, :, 0, 3], expected, atol=1e-10)
    robot.connect.assert_not_called()


@pytest.mark.parametrize("arm", [0, 1])
@pytest.mark.parametrize("closed_loop,smoothing", [(False, True), (True, False), (True, True)])
def test_replan_uses_each_object_and_keeps_the_world_endpoint(
    parallel_push, robot, tmp_path, monkeypatch, arm, closed_loop, smoothing
):
    """Move just one object after a gripper change. Both tools keep their own clock and handoff."""
    from types import SimpleNamespace

    from lerobot.policies.flash import demo_live_worker
    from tests.policies.flash.test_bounded_demo_queue import Driver

    plan, observed = parallel_push
    for key in plan["keyframes"][2:]:
        key["gripper"][arm] += 1
    plan["closed_loop"] = closed_loop
    driver = Driver(plan, robot, tmp_path, smoothing=smoothing)
    monkeypatch.setattr(demo_live_worker, "time", SimpleNamespace(perf_counter=lambda: driver.now))
    for _ in range(100):
        if driver.loop.status == "complete":
            break
        live = {role: dict(obj, source_time_s=driver.now) for role, obj in observed.items()}
        pose = np.eye(4)
        if driver.loop.index >= 4:
            pose[1, 3] = 0.020
        live[f"object_{arm + 1}"]["pose"] = pose
        driver.loop.observations = live if driver.loop.index < 42 else {}
        driver.step()
        assert driver.loop.status != "failed"
    assert driver.loop.status == "complete"
    actions = [a for a in driver.sent if a.interval.startswith("demo:")]
    assert [a.interval for a in actions] == [f"demo:{i}" for i in range(48)]
    camera = np.linalg.inv(plan["base_from_camera"])
    delta = np.array(
        [
            (camera @ action.tool_target - key["demo_tool"])[:, :3, 3]
            for action, key in zip(actions, plan["keyframes"], strict=True)
        ]
    )
    np.testing.assert_allclose(delta[:, 1 - arm], 0, atol=1e-10)
    np.testing.assert_allclose(delta[:4], 0, atol=1e-10)
    if not closed_loop:
        np.testing.assert_allclose(delta, 0, atol=1e-10)
        robot.connect.assert_not_called()
        return
    # Three commands were waiting when the new measurement arrived.
    expected = np.arange(1, 4) * 0.020 / 3 if smoothing else 0.020
    np.testing.assert_allclose(delta[4:7, arm, 1], expected, atol=1e-10)
    np.testing.assert_allclose(delta[7:12, arm, 1], 0.020, atol=1e-10)
    # No 5 mm cap. At the midpoint an offset of 20 mm contributes 10 mm.
    np.testing.assert_allclose(delta[27, arm], [0, 0.010, 0], atol=1e-10)
    np.testing.assert_allclose(delta[42:], 0, atol=1e-10)
    robot.connect.assert_not_called()


def test_secondary_reference_replans_after_gripper_change(parallel_push, robot, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from lerobot.policies.flash import demo_live_worker
    from tests.policies.flash.test_bounded_demo_queue import Driver

    plan, observed = parallel_push
    for key in plan["keyframes"][2:]:
        key["gripper"][0] += 1
    driver = Driver(plan, robot, tmp_path)
    monkeypatch.setattr(demo_live_worker, "time", SimpleNamespace(perf_counter=lambda: driver.now))
    driver.loop.observations = observed
    while driver.loop.index < 4:
        assert len(driver.sent) < 20
        driver.step()
    moved = np.eye(4)
    moved[0, 3] = 0.012
    other = dict(observed["object_2"], pose=moved, source_time_s=driver.now)
    for bad in ({"reference_key": "wrong"}, {"source_time_s": driver.now - 2}, {"diagnostics": {}}):
        assert not driver.loop._target_changed({"object_2": other | bad})
    driver.loop.observations = {**observed, "object_2": other}
    driver.step()
    targets = np.linalg.inv(plan["base_from_camera"]) @ driver.loop._planned.actions[-1].tool_target
    delta = targets - np.asarray(plan["keyframes"][0]["demo_tool"])
    np.testing.assert_allclose(delta[0], 0, atol=1e-10)
    np.testing.assert_allclose(delta[1, :3, 3], [0.012, 0, 0], atol=1e-10)
    robot.connect.assert_not_called()


@pytest.mark.parametrize("status", ["depth_supported", "metric_prediction"])
def test_flow_between_measurements_replans_from_the_same_model_frame(
    parallel_push, robot, tmp_path, monkeypatch, status
):
    """Only the camera pixels move. No new object pose arrives between ticks."""
    from types import SimpleNamespace

    from lerobot.policies.flash import demo_live_worker
    from lerobot.policies.flash.pose_flow import PoseFlow
    from tests.policies.flash.test_bounded_demo_queue import Driver

    plan, observed = parallel_push
    driver = Driver(plan, robot, tmp_path)
    loop = driver.loop
    monkeypatch.setattr(demo_live_worker, "time", SimpleNamespace(perf_counter=lambda: driver.now))
    center = np.eye(4)
    center[2, 3] = 0.4
    obj = observed["object_1"]
    obj["anchors"] = [{"camera_pose": center}]
    loop.observations = observed
    while loop.index < 4:
        assert len(driver.sent) < 20
        driver.step()
    # 400 px focal length at 400 mm makes each pixel a millimetre.
    rgb = np.random.default_rng(2).integers(0, 256, (144, 180, 3), dtype=np.uint8)
    mask = np.zeros(rgb.shape[:2], bool)
    mask[24:-24, 30:-30] = True
    frame = SimpleNamespace(
        rgb=rgb,
        intrinsics=np.array([[400, 0, 90], [0, 400, 72], [0, 0, 1]]),
        source_time_s=driver.now,
        frame_id=10,
    )
    obj["status"] = status
    flow = PoseFlow()
    row = {"objects": observed}
    flow.reset(frame, row, {"object_1": mask}, loop.observe)
    driver.step()
    seen = []
    for i in range(1, 4):
        preview = flow.advance(
            SimpleNamespace(frame_id=10 + i, source_time_s=driver.now, rgb=np.roll(rgb, 3 * i, axis=1))
        )
        driver.step()
        report = loop.evidence["anchors"]["object_1"]
        assert report["source_frame_id"] == 10 + i
        assert report["flow"]["model_frame"] == 10
        assert report["camera_from_reference"] == preview["objects"]["object_1"]["pose"]
        assert (
            loop.observations["object_1"]["anchors"][0]["camera_pose"]
            == preview["objects"]["object_1"]["anchors"][0]["camera_pose"]
        )
        np.testing.assert_allclose(report["flow"]["xy_m"], [0.003 * i, 0], atol=0.0001)
        seen.append(driver.sent[-1])
    assert [a.tick for a in seen] == list(range(seen[0].tick, seen[0].tick + 3))
    assert [a.interval for a in seen] == ["demo:5", "demo:6", "demo:7"]
    camera = np.linalg.inv(plan["base_from_camera"])
    shift = camera @ seen[-1].tool_target - plan["keyframes"][0]["demo_tool"]
    assert shift[0, 0, 3] > 0.001
    np.testing.assert_allclose(shift[1], 0, atol=1e-10)
    np.testing.assert_array_equal(obj["pose"], np.eye(4))
    # A delayed update belonging to the old mask cannot cross a model reset.
    frame.frame_id, frame.source_time_s = 14, driver.now
    flow.reset(frame, row, {"object_1": mask}, loop.observe)
    assert flow.advance(frame) is None
    driver.step()
    assert "flow" not in loop.evidence["anchors"]["object_1"]
    robot.connect.assert_not_called()


def test_pose_flow_requires_current_features_and_advances_past_250_ms():
    from types import SimpleNamespace

    from lerobot.policies.flash.pose_flow import FlowWindow

    rgb = np.random.default_rng(9).integers(0, 256, (128, 160, 3), dtype=np.uint8)
    mask = np.ones(rgb.shape[:2], bool)
    frame = SimpleNamespace(rgb=rgb, frame_id=1, source_time_s=1.0, intrinsics=np.eye(3))

    def capture(i, stamp, image):
        return SimpleNamespace(frame_id=i, source_time_s=stamp, rgb=image)

    window = FlowWindow(frame, {"toy": mask, "hidden": ~mask})
    assert set(window.advance(capture(2, 1.03, rgb))) == {"toy"}
    assert not window.advance(capture(3, 1.06, np.zeros_like(rgb)))
    assert set(window.advance(capture(4, 1.09, rgb))) == {"toy"}
    window = FlowWindow(frame, {"toy": mask})
    for frame_id in range(2, 14):
        update = window.advance(capture(frame_id, 1.0 + (frame_id - 1) / 30, rgb))["toy"]
    assert update.frame_id == 13
    assert not window.advance(capture(14, 1.39, rgb))  # Capture time moved backwards.


def test_pose_flow_replays_intermediate_captures_after_delayed_model_results(monkeypatch):
    from types import SimpleNamespace

    from lerobot.policies.flash import pose_flow

    def capture(i):
        return SimpleNamespace(
            frame_id=i,
            source_time_s=i / 30,
            rgb=np.full((128, 160, 3), i, np.uint8),
            intrinsics=np.array([[400, 0, 80], [0, 400, 60], [0, 0, 1]]),
            depth=np.full((128, 160), 400 + i, np.uint16),
            depth_before_filters=None,
            depth_m_per_unit=0.001,
        )

    pairs = []

    def pair(src, dst, config):
        pairs.append((int(src[0, 0]), int(dst[0, 0])))

        def match(xy):
            keep = np.ones(len(xy), bool)
            keep[0] = False  # Discard the corresponding original pixel and depth on each hop.
            return SimpleNamespace(accepted=keep, target_xy=xy + np.float32([2, 0]))

        return SimpleNamespace(match=match)

    points = np.array([[x, y] for x in (20, 60, 100, 140) for y in (20, 60, 100)], np.float32)
    monkeypatch.setattr(pose_flow, "prepare_image_pair", pair)
    monkeypatch.setattr(pose_flow, "_corners", lambda gray, mask: points)
    pose = np.eye(4)
    pose[2, 3] = 0.4
    obj = {"status": "depth_supported", "pose": pose, "anchors": [{"camera_pose": pose}]}
    flow = pose_flow.PoseFlow()
    observed = []

    def seed(i):
        flow.reset(
            capture(i),
            {"objects": {"toy": obj}},
            {"toy": True},
            lambda frame, row: observed.append(frame.frame_id),
            use_depth=True,
        )

    for i in range(1, 5):
        flow.capture(capture(i))
    seed(1)
    first = flow.advance(capture(4))["objects"]["toy"]
    assert pairs == [(1, 2), (2, 3), (3, 4)]
    assert first["affine"][0][2] == pytest.approx(6)
    assert first["dz_m"] == pytest.approx(0.003)
    flow.capture(capture(5))
    assert flow.advance(capture(5))["objects"]["toy"]["affine"][0][2] == pytest.approx(8)
    assert pairs[3:] == [(4, 5)]

    seed(3)
    flow.capture(capture(6))
    latest = flow.advance(capture(6))["objects"]["toy"]
    assert pairs[4:] == [(3, 4), (4, 5), (5, 6)]
    assert latest["affine"][0][2] == pytest.approx(6)
    assert latest["dz_m"] == pytest.approx(0.003)
    assert observed == [1, 4, 5, 6]


def test_affine_flow_uses_paired_sensor_depth_and_preserves_rigid_pose(monkeypatch):
    from types import SimpleNamespace

    from lerobot.policies.flash import pose_flow

    # The observed width and height change independently. Depth comes from
    # the two raw images, even when the model frame has enhanced depth.
    points = np.array([[x, y] for x in (20, 60, 100, 140) for y in (20, 60, 100)], np.float32)
    dest = (points - [80, 60]) * [1.12, 0.9] + [83, 58]
    match = SimpleNamespace(accepted=np.ones(len(points), bool), target_xy=dest)
    monkeypatch.setattr(
        pose_flow, "prepare_image_pair", lambda *args: SimpleNamespace(match=lambda xy: match)
    )
    monkeypatch.setattr(pose_flow, "_corners", lambda gray, mask: points)

    def capture(i, depth):
        return SimpleNamespace(
            frame_id=i,
            source_time_s=i / 30,
            rgb=np.zeros((128, 160, 3), np.uint8),
            intrinsics=np.array([[400, 0, 80], [0, 400, 60], [0, 0, 1]]),
            depth=np.full((128, 160), depth, np.uint16),
            depth_before_filters=None,
            depth_m_per_unit=0.001,
        )

    seed = capture(1, 700)
    seed.depth_before_filters = np.full_like(seed.depth, 400)
    pose = np.eye(4)
    pose[:3, 3] = [0.02, 0, 0.4]
    obj = {"status": "depth_supported", "pose": pose, "anchors": [{"camera_pose": pose}]}
    flow = pose_flow.PoseFlow()
    observed = []
    flow.reset(
        seed, {"objects": {"toy": obj}}, {"toy": True}, lambda _, row: observed.append(row), use_depth=True
    )
    current = capture(2, 410)
    current.depth[:, :30] = 300  # a minority of matches have foreground depth
    preview = flow.advance(current)["objects"]["toy"]
    moved = observed[-1]["objects"]["toy"]
    assert preview["dz_m"] == pytest.approx(0.010)
    np.testing.assert_allclose(preview["pose"], moved["pose"])
    np.testing.assert_allclose(np.asarray(moved["pose"])[:3, :3], np.eye(3), atol=1e-6)
    np.testing.assert_allclose(moved["anchors"][0]["xy"], [105.4, 58], atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(moved["pose"])[:3, 3], [25.4 * 0.41 / 400, -2 * 0.41 / 400, 0.41], atol=1e-7
    )

    # The next capture lacks depth. Keep the image update and the seed Z.
    missing = flow.advance(capture(3, 0))["objects"]["toy"]
    assert missing["dz_m"] is None
    assert missing["pose"][2][3] == pytest.approx(0.4)
    np.testing.assert_allclose(missing["anchors"][0]["xy"], [105.4, 58], atol=1e-5)


def test_delayed_model_cannot_rewind_flow_or_carry_it_across_loss():
    from types import SimpleNamespace

    from lerobot.policies.flash.demo_execution import reference_available
    from lerobot.policies.flash.pose_flow import PoseFlow

    flow = PoseFlow()
    point = np.eye(4)
    point[2, 3] = 0.4
    obj = {
        "reference": "ring",
        "reference_key": "ring",
        "status": "depth_supported",
        "diagnostics": {"action_eligible": True},
        "pose": np.eye(4),
        "anchors": [{"camera_pose": point}],
    }
    rgb = np.random.default_rng(9).integers(0, 256, (128, 160, 3), dtype=np.uint8)
    mask = np.ones(rgb.shape[:2], bool)
    delivered = []
    captures = []

    def observe(frame, row):
        captures.append(frame.frame_id)
        delivered.append(row["objects"]["ring"])

    def capture(i, shift=0):
        return SimpleNamespace(
            frame_id=i,
            source_time_s=i / 10,
            rgb=np.roll(rgb, shift, axis=1),
            intrinsics=np.diag([400, 400, 1]),
        )

    def reset(i, value):
        flow.reset(capture(i), {"objects": {"ring": value}}, {"ring": mask}, observe)

    reset(10, obj)
    flow.advance(capture(15, 3))
    first = delivered[-1]
    assert first["source_frame_id"] == 15
    assert first["pose"][0][3] == pytest.approx(0.003, abs=0.0001)
    assert reference_available({"tracking_method": "mose3"}, obj, first, now=1.6)
    assert not reference_available({"tracking_method": "mose3"}, obj, first, now=2.1)
    reset(12, obj)
    assert delivered[-1] is first
    reset(13, dict(obj, pose=None, status="lost"))
    assert delivered[-1]["pose"] is None
    reset(14, obj)
    flow.advance(capture(16))
    assert delivered[-1]["source_frame_id"] == 16
    # Loss invalidates 15 immediately. Neither delayed model result winds back the clock.
    assert captures == [10, 15, 15, 16]

    # Turning flow off during a run must not replay an older model result.
    row = {"objects": {"ring": obj}}
    flow.reset(capture(15), row, {"ring": mask}, observe, enabled=False)
    assert flow.advance(capture(17)) is None
    flow.reset(capture(18), row, {"ring": mask}, observe, enabled=False)
    assert "flow" not in delivered[-1]
    assert flow.advance(capture(19)) is None
    flow.reset(capture(20), row, {"ring": mask}, observe, enabled=True)
    flow.advance(capture(21, 2))
    assert "flow" in delivered[-1]
    assert captures == [10, 15, 15, 16, 18, 20, 21]


def test_flow_rotates_landmarks_and_demo_mapping_about_the_same_off_axis_centre():
    from lerobot.policies.flash.pose_flow import FlowUpdate

    # The centroid is [0.1, 0, 0.4] m, 100 pixels right of the principal point.
    # Rotate by 90 degrees around that pixel and displace it by (3, -2) pixels.
    intrinsics = np.array([[400, 0, 160], [0, 400, 120], [0, 0, 1]])
    affine = np.array([[0, -1, 383], [1, 0, -142]])
    update = FlowUpdate(10, 11, 1.1, intrinsics, affine)
    anchors = []
    for x in (0.08, 0.12):
        pose = np.eye(4)
        pose[:3, 3] = [x, 0, 0.4]
        anchors.append({"camera_pose": pose, "visible": x < 0.1})
    obj = {"source_time_s": 1.0, "pose": np.eye(4), "anchors": anchors}
    moved = update.propagate(obj)
    for anchor, new, y in zip(anchors, moved["anchors"], [-0.022, 0.018], strict=True):
        camera = np.asarray(new["camera_pose"])
        np.testing.assert_allclose(camera[:3, 3], [0.103, y, 0.4], atol=1e-9)
        np.testing.assert_allclose(camera[:2, :2], affine[:, :2])
        np.testing.assert_allclose(camera, moved["pose"] @ anchor["camera_pose"])
        assert new["visible"] == anchor["visible"]
    np.testing.assert_array_equal(obj["pose"], np.eye(4))


def test_preview_flow_retries_without_robot_or_majority(monkeypatch):
    from types import SimpleNamespace

    from lerobot.policies.flash import pose_flow

    rgb = np.zeros((128, 160, 3), np.uint8)
    mask = np.ones(rgb.shape[:2], bool)
    points = np.array([[x, y] for y in (15, 50, 80, 108) for x in (20, 60, 100, 140)], np.float32)
    monkeypatch.setattr(pose_flow, "_corners", lambda gray, mask: points)
    counts = iter([0, 7])

    def match(xy):
        np.testing.assert_array_equal(xy, points)
        return SimpleNamespace(accepted=np.arange(len(xy)) < next(counts), target_xy=xy + [3, 0])

    monkeypatch.setattr(pose_flow, "prepare_image_pair", lambda *args: SimpleNamespace(match=match))

    def capture(i):
        return SimpleNamespace(frame_id=i, source_time_s=i / 30, rgb=rgb, intrinsics=np.diag([400, 400, 1]))

    point = np.eye(4)
    point[2, 3] = 0.4
    obj = {
        "status": "depth_supported",
        "pose": np.eye(4),
        "anchors": [{"camera_pose": point}],
        "diagnostics": {"action_eligible": False},
    }
    flow = pose_flow.PoseFlow()
    delivered = []
    outline = [[[10, 15], [80, 45], [30, 70]]]
    flow.reset(
        capture(1),
        {"objects": {"ring": {**obj, "contours": outline}, "hidden": obj}},
        {"ring": mask},
        lambda f, r: delivered.append(r),
    )
    missed = flow.advance(capture(2))["objects"]["ring"]
    assert missed["affine"] is None
    assert missed["contours"] == outline
    assert delivered[-1]["objects"]["ring"]["source_frame_id"] == 1
    result = flow.advance(capture(3))
    assert result["model_frame"] == 1
    assert result["objects"]["ring"]["contours"] == outline
    assert delivered[-1]["frame"] == 3
    assert delivered[-1]["objects"]["hidden"]["source_frame_id"] == 1
    ring = delivered[-1]["objects"]["ring"]
    assert ring["source_frame_id"] == 3
    np.testing.assert_allclose(ring["flow"]["xy_m"], [0.003, 0], atol=1e-8)
    assert ring["diagnostics"]["action_eligible"] is False
    flow.clear()
    assert flow.advance(capture(4)) is None

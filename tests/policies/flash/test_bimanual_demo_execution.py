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


def test_only_gripping_with_selected_arm_locks_the_stage(episode, robot, tmp_path):
    ds, doc = episode
    for key in doc.keyframes:
        key.reference = "object_1"
        key.arms = ["right"]
    model = validate_demo(ds, doc, robot, "top")
    plan = compile_actions(
        ds, 0, doc, robot, "top", model, {0: {"status": "observed_candidate", "pose": np.eye(4)}}, {}
    )
    plan["keyframes"][1]["gripper"] = [30, 40]
    loop = ExecutionLoop(plan, robot, tmp_path, Event(), simulate=True)
    loop._range_start_index = 0
    loop.index = 2
    assert not loop._reference_locked()
    loop.plan["keyframes"][1]["gripper"] = [50, 30]
    assert loop._reference_locked()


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

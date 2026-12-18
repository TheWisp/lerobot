"""A bimanual OpenArm through the same demo path as the SO-107: record, reopen, compile, run.

Only the CAN bus is a stand-in, and it follows what it is told. The dataset
reader, ``compile_demo``, the per-arm URDF kinematics, ``ExecutionLoop``,
``MotorLoop`` and ``BiOpenArmFollower.send_action`` are the production paths.
"""

import math
from threading import Event
from time import perf_counter, sleep

import numpy as np
import pytest

from lerobot.datasets.camera_calibration import attach_robot_geometry
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.flash.demo_document import DemoKeyframe, DemoObject, atomic_json, load_document
from lerobot.policies.flash.demo_execution import compile_demo
from lerobot.policies.flash.demo_live_worker import ExecutionLoop
from lerobot.policies.flash.demo_trajectory import read_demo_trajectory
from lerobot.policies.flash.pipeline_version import PIPELINE_VERSION
from lerobot.policies.flash.surface_session_config import defaults
from lerobot.robots.bi_openarm_follower import BiOpenArmFollower, BiOpenArmFollowerConfig
from lerobot.robots.cartesian_model import CartesianModel
from lerobot.robots.openarm_description.cartesian_ik import make_openarm_arm_kinematics
from lerobot.robots.openarm_follower import OpenArmFollowerConfigBase, openarm_follower as of
from tests.robots.test_openarm_follower_control import StubBus

pytest.importorskip("pink")

CAMERA = "observation.images.top"
# Each arm's base sees the shared camera differently: the two bases are different frames.
BASE_FROM_CAMERA = {
    "left": [[0, -1, 0, 0.3], [-1, 0, 0, 0.1], [0, 0, -1, 0.8], [0, 0, 0, 1]],
    "right": [[0, 1, 0, 0.3], [1, 0, 0, -0.1], [0, 0, -1, 0.8], [0, 0, 0, 1]],
}
TOOL_OFFSET_M = [0.0, 0.0, -0.12]  # a fingertip ahead of the flange
LEFT_READY = [0.0, -45.0, 0.0, 90.0, 0.0, 30.0, 0.0]
RIGHT_REST = [0.0, 45.0, 0.0, 90.0, 0.0, 30.0, 0.0]


class FollowingBus(StubBus):
    """Disconnected until ``connect``; a commanded motor then reads back its command."""

    def __init__(self, port, motors, **kwargs):
        super().__init__(port, motors, **kwargs)
        self.is_connected = False

    def mit_control_batch(self, commands):
        super().mit_control_batch(commands)
        for motor, (_kp, _kd, position, _velocity, _torque) in commands.items():
            self.states[motor]["position"] = position

    def posforce_control(self, motor, position_rad, speed_rad_s, current_pu):
        super().posforce_control(motor, position_rad, speed_rad_s, current_pu)
        self.states[motor]["position"] = math.degrees(position_rad)


def make_rig(tmp_path, monkeypatch):
    monkeypatch.setattr(of, "DamiaoMotorsBus", FollowingBus)
    measurements = tmp_path / "measurements"
    for side, pose in BASE_FROM_CAMERA.items():
        atomic_json(
            measurements / f"rig_{side}.json",
            {
                "robot_id": f"rig_{side}",
                "tool_point": {"offset_m": TOOL_OFFSET_M},
                "cameras": {
                    "top": {"identity": {"type": "zed", "serial_number": 11975257}, "T_base_cam": pose}
                },
            },
        )
    return BiOpenArmFollower(
        BiOpenArmFollowerConfig(
            id="rig",
            calibration_dir=tmp_path / "motors",
            geometry_path=measurements,
            left_arm_config=OpenArmFollowerConfigBase(port="can1", side="left", use_velocity_and_torque=True),
            right_arm_config=OpenArmFollowerConfigBase(
                port="can0", side="right", use_velocity_and_torque=True
            ),
        )
    )


@pytest.fixture
def rig(tmp_path, monkeypatch):
    return make_rig(tmp_path, monkeypatch)


def rest_action(robot):
    """Both arms' rest, in the robot's own action keys."""
    values = dict.fromkeys(robot.action_features, 0.0)
    for index, (left, right) in enumerate(zip(LEFT_READY, RIGHT_REST, strict=True), start=1):
        values[f"left_joint_{index}.pos"] = left
        values[f"right_joint_{index}.pos"] = right
    values["left_gripper.pos"] = 40.0
    return values


def record_demo(robot, tmp_path, elbow_steps=(0.0, 3.0, 6.0), gripper=20.0):
    """An ordinary bimanual recording: 48 state values, 16 actions, the left arm moving."""
    state_names = [key for key, kind in robot.observation_features.items() if kind is float]
    action_names = list(robot.action_features)
    features = {
        "observation.state": {"dtype": "float32", "shape": (len(state_names),), "names": state_names},
        "action": {"dtype": "float32", "shape": (len(action_names),), "names": action_names},
        CAMERA: {
            "dtype": "image",
            "shape": (16, 16, 3),
            "names": ["height", "width", "channels"],
            "info": {
                "camera": {"intrinsics": {"width": 16, "height": 16, "fx": 12, "fy": 12, "cx": 8, "cy": 8}}
            },
        },
    }
    dataset = LeRobotDataset.create(
        "test/openarm", root=tmp_path / "episode", fps=30, features=features, use_videos=False
    )
    attach_robot_geometry(dataset.meta, robot)
    states = []
    for step in elbow_steps:
        action = rest_action(robot) | {"left_joint_4.pos": LEFT_READY[3] + step, "left_gripper.pos": gripper}
        state = dict.fromkeys(state_names, 0.0) | action | {"left_gripper.pos": 38.0}
        states.append(state)
        dataset.add_frame(
            {
                "task": "move",
                "observation.state": np.array([state[name] for name in state_names], np.float32),
                "action": np.array([action[name] for name in action_names], np.float32),
                CAMERA: np.zeros((16, 16, 3), np.uint8),
            }
        )
    dataset.save_episode()
    dataset.finalize()
    dataset = LeRobotDataset("test/openarm", root=dataset.root)
    document, _ = load_document(dataset, 0)
    document.objects = [DemoObject(id="object_1", name="ring")]
    document.keyframes = [
        DemoKeyframe(frame=i, reference="object_1", arms=["left"]) for i in range(len(elbow_steps))
    ]
    folder = tmp_path / "tracked"
    atomic_json(
        folder / "input.json",
        {
            "pipeline_version": PIPELINE_VERSION,
            "document": document.model_dump(mode="json"),
            "settings": defaults(),
            "depth_source": "sensor",
        },
    )
    atomic_json(folder / "status.json", {"state": "complete", "reference_frames": {"object_1": 0}})
    np.savez_compressed(
        folder / "reference.npz",
        rgb=np.zeros((16, 16, 3), np.uint8),
        depth=np.ones((16, 16), np.float32),
        intrinsics=np.eye(3),
        object_1=np.ones((16, 16), bool),
    )
    atomic_json(
        folder / "frames" / "000000.json",
        {"objects": {"object_1": {"status": "observed_candidate", "pose": np.eye(4).tolist()}}},
    )
    return dataset, document, folder, states


def arm_state(state, side):
    return {key.removeprefix(f"{side}_"): value for key, value in state.items() if key.startswith(f"{side}_")}


def camera_tools(model, state):
    """Each arm's tool pose in the shared camera's frame, in arm-name order."""
    return [
        np.linalg.inv(BASE_FROM_CAMERA[side]) @ model.arms[side].forward(arm_state(state, side))
        for side in ("left", "right")
    ]


def test_recorded_bimanual_demo_keeps_both_arms_tool_paths(rig, tmp_path):
    dataset, document, folder, states = record_demo(rig, tmp_path)
    model = rig.cartesian_model()
    assert dataset.meta.info.robot_cartesian == model.description()
    assert {arm["model_id"] for arm in model.description()["arms"].values()} == {
        "openarm:left:measured-tool",
        "openarm:right:measured-tool",
    }
    assert model.gripper_names == ("left_gripper.pos", "right_gripper.pos")
    # The measured tool point sits at its offset from the gripper flange.
    flange = make_openarm_arm_kinematics("left").forward_kinematics(np.asarray(LEFT_READY))
    np.testing.assert_allclose(
        model.arms["left"].forward(arm_state(states[0], "left"))[:3, 3],
        (flange @ [*TOOL_OFFSET_M, 1])[:3],
        atol=1e-9,
    )

    plan = compile_demo(dataset, 0, document, folder, rig, "top")
    np.testing.assert_allclose(
        plan["base_from_camera"], [BASE_FROM_CAMERA["left"], BASE_FROM_CAMERA["right"]]
    )
    for key, state in zip(plan["keyframes"], states, strict=True):
        np.testing.assert_allclose(key["demo_tool"], camera_tools(model, state), atol=1e-8)
        assert key["gripper"] == [20.0, 0.0]
    left_tools = [np.asarray(key["demo_tool"])[0, :3, 3] for key in plan["keyframes"]]
    assert np.linalg.norm(left_tools[-1] - left_tools[0]) > 0.01  # the recorded elbow motion moved the tool

    # The editor draws both paths from the recording alone, with no robot or profile.
    trajectory = read_demo_trajectory(dataset, 0, CAMERA)
    for index, side in enumerate(("left", "right")):
        np.testing.assert_allclose(
            [point["position"] for point in trajectory["points"] if point["tool"] == side],
            [camera_tools(model, state)[index][:3, 3] for state in states],
        )
    rebuilt = CartesianModel.from_description(dataset.meta.info.robot_cartesian, plan["robot_geometry"])
    np.testing.assert_allclose(rebuilt.forward(states[1]), model.forward(states[1]), atol=1e-12)


def test_run_moves_the_selected_arm_to_the_moved_object_and_commands_every_joint(rig, tmp_path, monkeypatch):
    dataset, document, folder, states = record_demo(rig, tmp_path)
    plan = compile_demo(dataset, 0, document, folder, rig, "top")
    model = rig.cartesian_model()
    stop = Event()
    monkeypatch.setattr(stop, "wait", lambda _: stop.is_set())
    loop = ExecutionLoop(plan, rig, tmp_path / "run", stop, simulate=False, rest_position=rest_action(rig))
    # The object sits 10 mm along camera Y of where the demo saw it: 10 mm along -X of the left base.
    moved = np.eye(4)
    moved[1, 3] = 0.01
    now = perf_counter()
    loop.observations = {
        "object_1": {
            "status": "observed_candidate",
            "pose": moved.tolist(),
            "source_time_s": now,
            "available_time_s": now,
        }
    }
    try:
        loop.start()
        deadline = perf_counter() + 10
        while loop.status not in {"complete", "failed"} and perf_counter() < deadline:
            sleep(0.01)
        assert loop.status == "complete", loop.error
    finally:
        loop.close()
    assert not rig.is_connected

    # Every command reaches every joint and gripper of both arms: an OpenArm joint
    # left without commands gives way.
    reset_commands = 150  # the shared three-second, 50 Hz rest ramp
    assert loop.commands_sent >= len(plan["keyframes"])
    joints = {f"joint_{index}" for index in range(1, 8)}
    for arm in (rig.left_arm, rig.right_arm):
        assert len(arm.bus.sent) == reset_commands + loop.commands_sent
        assert all(set(sent) == joints for sent in arm.bus.sent)
        assert len(arm.bus.posforce_sent) == reset_commands + loop.commands_sent

    reached = camera_tools(model, rig_state(rig))
    demo = camera_tools(model, states[-1])
    np.testing.assert_allclose(reached[0][:3, 3], (moved @ demo[0])[:3, 3], atol=0.003)
    np.testing.assert_allclose((moved @ demo[0])[:3, 3] - demo[0][:3, 3], [0, 0.01, 0], atol=1e-9)
    # The arm the stage did not select keeps its recorded path.
    np.testing.assert_allclose(reached[1][:3, 3], demo[1][:3, 3], atol=0.001)
    # The recorded gripper command reaches the force-limited finger, in its own unit.
    assert rig.left_arm.bus.posforce_sent[-1]["position_rad"] == pytest.approx(math.radians(20.0))


def rig_state(robot):
    """Motor readback after disconnect: what the stand-in buses last held."""
    return {
        f"{side}_{name}.pos": state["position"]
        for side, arm in (("left", robot.left_arm), ("right", robot.right_arm))
        for name, state in arm.bus.states.items()
    }


def test_measured_wrist_beyond_the_urdf_range_keeps_its_tool_pose(rig):
    """Recorded episodes of this robot turn joint 7 past the vendored URDF's limit."""
    model = rig.cartesian_model().arms["right"]
    urdf_upper = math.degrees(make_openarm_arm_kinematics("right").q_hi[6])
    assert urdf_upper < 80.0 < model.upper_deg[6]

    def state(wrist, shoulder=30.0):
        angles = [20.0, shoulder, -30.0, 80.0, 40.0, -20.0, wrist]
        return dict(zip(model.joint_names, angles, strict=True)) | {model.gripper: -20.0}

    def turn_between(a, b):
        return math.degrees(math.acos((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2))

    turned, at_urdf_limit = model.forward(state(80.0)), model.forward(state(urdf_upper))
    assert turn_between(turned, at_urdf_limit) == pytest.approx(80.0 - urdf_upper, abs=1e-6)
    # A held joint can read past the limit its commands are clipped to (-11.55 deg
    # against -10 in a recording); the tool is where that reading puts it.
    limit = model.lower_deg[1]
    overshot, at_limit = model.forward(state(0.0, limit - 1.55)), model.forward(state(0.0, limit))
    assert turn_between(overshot, at_limit) == pytest.approx(1.55, abs=1e-6)
    assert np.linalg.norm(overshot[:3, 3] - at_limit[:3, 3]) > 0.005

    joints = state(60.0)
    for _ in range(6):  # each solve regularizes toward its seed; repeat as successive keyframes do
        joints |= model.inverse(joints, turned)
    reached = model.forward(joints)
    np.testing.assert_allclose(reached[:3, 3], turned[:3, 3], atol=1e-3)
    np.testing.assert_allclose(reached[:3, :3], turned[:3, :3], atol=1e-2)
    assert joints[model.joint_names[6]] > urdf_upper + 10


def test_arm_geometry_with_joint_zero_corrections_is_refused(rig):
    """The OpenArm motor zero is its URDF zero; a correction would be dropped, not applied."""
    arm = {"tool_point": {"offset_m": TOOL_OFFSET_M}, "joint_zero_deg": {"joint_2": 1.0}}
    with pytest.raises(ValueError, match="cannot correct joint zeros"):
        rig.left_arm.calibrated_arm_model("left", arm)

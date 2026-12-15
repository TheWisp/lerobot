"""The arms a robot is made of, each with its own base frame, model and calibration files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


#: The joint value that closes each robot family's gripper, in its own units.
@dataclass
class Arm:
    """One kinematic chain: ``name`` is empty on a one-arm robot, ``left``/``right`` on a two-arm one."""

    name: str
    prefix: str
    robot: Any  # the arm's own one-arm robot: its id, calibration_dir and calibration_fpath
    model: Any  # its CartesianModel, keys carrying ``prefix``

    @property
    def type(self) -> str:
        return self.robot.name

    @property
    def id(self) -> str:
        return self.robot.id

    @property
    def motor_calibration(self) -> Path:
        return Path(self.robot.calibration_fpath)

    @property
    def calibration_file(self) -> Path:
        return Path(self.robot.calibration_dir) / f"{self.robot.id}.geometry.json"

    @property
    def gripper_closed(self) -> float | None:
        """The arm's fully shut gripper command, as its robot declares it; None when it does not say."""
        ends = self.robot.gripper_travel().get(self.model.gripper.removeprefix(self.prefix))
        return None if ends is None else ends[1]


def declared_arms(robot: Any) -> list[Arm]:
    """A two-arm robot's ``left_arm``/``right_arm``, or the robot itself.

    Each arm's model is that arm's own, built from its own description, so a
    one-arm profile and a two-arm profile of one arm share a model and a file.
    """
    if hasattr(robot, "left_arm") and hasattr(robot, "right_arm"):
        return [
            Arm(side, f"{side}_", arm, _flange_model(arm, f"{side}_"))
            for side, arm in (("left", robot.left_arm), ("right", robot.right_arm))
        ]
    return [Arm("", "", robot, _flange_model(robot, ""))]


def _flange_model(arm: Any, prefix: str) -> Any:
    """An OpenArm's FK/IK to its gripper flange, under its robot's keys: the fit measures the fingertip."""
    from lerobot.robots.cartesian_model import CartesianModel
    from lerobot.robots.openarm_description.cartesian_ik import MOTOR_NAMES, make_openarm_arm_kinematics

    side, joints = arm.config.side, MOTOR_NAMES[:-1]
    limits = {
        name: (float(arm.config.joint_limits[name][0]), float(arm.config.joint_limits[name][1]))
        for name in joints
    }
    return CartesianModel(
        make_openarm_arm_kinematics(side, joint_range_deg=limits),
        tuple(f"{prefix}{name}.pos" for name in joints),
        (1.0,) * len(joints),  # Damiao motors report and accept degrees
        f"{prefix}gripper.pos",
        tuple(limits[name][0] for name in joints),
        tuple(limits[name][1] for name in joints),
        model_id=f"openarm:{side}:flange",
    )

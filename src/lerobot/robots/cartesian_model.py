"""A robot's optional Cartesian capability, in its ordinary action units.

Building this model never connects hardware. FK and IK belong to the robot;
editors and policies consume this interface without selecting a robot family.
"""

from dataclasses import dataclass, replace

import numpy as np


@dataclass
class CartesianModel:
    kinematics: object
    joint_names: tuple[str, ...]
    units_per_degree: tuple[float, ...]
    gripper: str
    lower_deg: tuple[float, ...]
    upper_deg: tuple[float, ...]
    model_id: str = ""

    @classmethod
    def from_description(cls, description: dict, geometry: dict) -> "CartesianModel | MultiArmCartesianModel":
        """Rebuild a recorded model without hardware or today's profile/calibration files."""
        model_id = description["model_id"]
        if model_id == "independent-arms":
            return MultiArmCartesianModel(
                {
                    name: cls.from_description(arm, geometry["arms"][name])
                    for name, arm in description["arms"].items()
                },
                geometry,
            )
        if model_id not in {"so107:left:measured-tool", "so107:right:measured-tool"}:
            raise ValueError(f"Recorded Cartesian model is not supported: {model_id}")
        from .kinematics import SelectedJointKinematics
        from .so107_description.calibrated_kinematics import make_calibrated_so107_kinematics
        from .so107_description.joint_alignment import MOTOR_NAMES

        names = tuple(name.removesuffix(".pos") for name in description["joint_names"])
        kinematics = make_calibrated_so107_kinematics(
            geometry,
            arm=model_id.split(":")[1],
            joint_limits_deg=dict(
                zip(names, zip(description["lower_deg"], description["upper_deg"], strict=True), strict=True)
            ),
        )
        return cls(
            SelectedJointKinematics(kinematics, MOTOR_NAMES, names, {"gripper": 0.0}),
            **{key: tuple(value) if isinstance(value, list) else value for key, value in description.items()},
        )

    @property
    def gripper_names(self):
        return (self.gripper,)

    def description(self):
        return {
            key: list(getattr(self, key))
            for key in ("joint_names", "units_per_degree", "lower_deg", "upper_deg")
        } | {"gripper": self.gripper, "model_id": self.model_id}

    def degrees(self, state):
        q = np.asarray([state[name] for name in self.joint_names], dtype=float)
        if not np.isfinite(q).all():
            raise ValueError("Robot state contains nonfinite joints")
        return q / np.asarray(self.units_per_degree)

    def forward(self, state):
        return self.kinematics.forward_kinematics(self.degrees(state))

    def inverse(self, state, target):
        q = np.asarray(self.kinematics.inverse_kinematics(self.degrees(state), target))
        if not np.isfinite(q).all():
            raise ValueError("Robot IK produced nonfinite joints")
        # The robot model defines its actual joint range. A Cartesian target
        # may be approximate at a limit; do not turn that into an editor veto.
        q = np.clip(q, self.lower_deg, self.upper_deg)
        return dict(zip(self.joint_names, q * self.units_per_degree, strict=True))


class MultiArmCartesianModel:
    """One robot action, with each tool pose expressed in its own arm base.

    Pose stacks and gripper vectors are always ordered by arm name, including
    after a JSON round trip. Joint actions keep the robot's native prefixes.
    """

    def __init__(self, arms: dict[str, CartesianModel], geometry: dict):
        if set(arms) != set(geometry["arms"]):
            raise ValueError("Cartesian arms differ from the measured geometry")
        self.arms = arms
        self.tools = []
        for name in sorted(arms):
            arm = arms[name]
            model = replace(
                arm,
                joint_names=tuple(f"{name}_{key}" for key in arm.joint_names),
                gripper=f"{name}_{arm.gripper}",
            )
            self.tools.append(model)
        self.joint_names = tuple(key for model in self.tools for key in model.joint_names)
        self.units_per_degree = tuple(unit for model in self.tools for unit in model.units_per_degree)
        self.gripper_names = tuple(model.gripper for model in self.tools)

    def description(self):
        return {
            "model_id": "independent-arms",
            "arms": {name: arm.description() for name, arm in self.arms.items()},
        }

    def degrees(self, state):
        return np.concatenate([model.degrees(state) for model in self.tools])

    def forward(self, state):
        return np.stack([model.forward(state) for model in self.tools])

    def inverse(self, state, target):
        if np.shape(target) != (len(self.tools), 4, 4):
            raise ValueError("Expected one tool pose per arm")
        action = {}
        for model, pose in zip(self.tools, target, strict=True):
            action.update(model.inverse(state, pose))
        return action

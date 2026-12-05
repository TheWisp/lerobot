"""Checks on planned tool poses and dispatched joint goals, without another IK solve.

These are execution checks, not collision detection or a proof of reachability.
Pose tolerances describe acceptable IK error; they are not robot speed limits.
"""

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class MotionCheckError(ValueError):
    """A command must not be dispatched under the selected execution policy."""


class MotionChecks(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    mode: Literal["off", "best_effort", "stop"] = "stop"
    position_tolerance_m: float = Field(default=0.01, gt=0)
    orientation_tolerance_deg: float = Field(default=10.0, gt=0, le=180)

    def check_ik(self, model, action, target, *, frame):
        if self.mode == "off":
            return None
        actual = np.asarray(model.forward(action))
        if actual.shape != (4, 4) or not np.isfinite(actual).all():
            raise MotionCheckError(f"Frame {frame}: IK produced an invalid tool pose")
        position = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
        cosine = (np.trace(target[:3, :3].T @ actual[:3, :3]) - 1) / 2
        orientation = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
        approximate = position > self.position_tolerance_m or orientation > self.orientation_tolerance_deg
        if approximate and self.mode == "stop":
            raise MotionCheckError(
                f"Frame {frame}: no acceptable IK solution found "
                f"(tool error {position * 1000:.1f} mm / {orientation:.1f}°, "
                f"limits {self.position_tolerance_m * 1000:g} mm / {self.orientation_tolerance_deg:g}°)"
            )
        return {
            "position_error_m": position,
            "orientation_error_deg": orientation,
            "approximate": approximate,
        }


class CheckedRobot:
    """Check immediately before sending, using the motor loop's latest joint read.

    The driver still owns hardware limits and gravity compensation. A configured
    max_relative_target is a goal-to-measured-position bound in robot action
    units, not a velocity or acceleration limit.
    """

    def __init__(self, robot, model, checks, max_relative_target=None):
        self.robot, self.model, self.checks = robot, model, checks
        self.action_features = robot.action_features
        self._observed = None
        self.clipped_commands = 0
        self.last_adjustment = None
        self.hold_result = None
        self.command_attempted = False
        self.joint_limits = {
            name: sorted((lower * scale, upper * scale))
            for name, lower, upper, scale in zip(
                model.joint_names, model.lower_deg, model.upper_deg, model.units_per_degree, strict=True
            )
        }
        self.relative_limits = {}
        if max_relative_target is not None:
            for name in (*model.joint_names, model.gripper):
                limit = (
                    max_relative_target[name.removesuffix(".pos")]
                    if isinstance(max_relative_target, dict)
                    else max_relative_target
                )
                if not np.isfinite(limit) or limit < 0:
                    raise ValueError(f"Invalid max_relative_target for {name}")
                self.relative_limits[name] = float(limit)

    def get_state_observation(self):
        self._observed = self.robot.get_state_observation()
        return self._observed

    def get_observation(self):
        self._observed = self.robot.get_observation()
        return self._observed

    def send_action(self, action):
        if not all(np.isfinite(value) for value in action.values()):
            raise MotionCheckError("Nonfinite robot command")
        if self.checks.mode == "off":
            self._observed = None
            self.command_attempted = True
            return self.robot.send_action(action)
        observed = self._observed if self._observed is not None else self.get_state_observation()
        self._observed = None  # Rest interpolation must refresh before its next command too.
        bounded = dict(action)
        for name, value in action.items():
            if name not in self.action_features or name not in observed or not np.isfinite(observed[name]):
                raise MotionCheckError(f"Cannot check measured joint {name}")
            lower, upper = self.joint_limits.get(name, (-np.inf, np.inf))
            if name in self.relative_limits:
                delta = self.relative_limits[name]
                lower, upper = max(lower, observed[name] - delta), min(upper, observed[name] + delta)
            if lower > upper:
                raise MotionCheckError(f"No allowed goal for measured joint {name}")
            bounded[name] = float(min(upper, max(lower, value)))
        changed = [name for name in action if bounded[name] != action[name]]
        if changed:
            message = "Joint goal exceeds configured limits: " + ", ".join(changed)
            if self.checks.mode == "stop":
                raise MotionCheckError(message)
            self.clipped_commands += 1
            self.last_adjustment = message
        self.command_attempted = True
        return self.robot.send_action(bounded)

    def hold(self):
        """Replace the old goal with measured positions before normal disconnect.

        This is a position-hold request, not controlled braking. Disconnect's
        torque policy remains the robot profile's responsibility.
        """
        observed = self.robot.get_state_observation()
        action = {name: float(observed[name]) for name in (*self.model.joint_names, self.model.gripper)}
        if not all(np.isfinite(value) for value in action.values()):
            raise MotionCheckError("Cannot hold: measured joints are nonfinite")
        accepted = self.robot.send_action(action)
        self.hold_result = "requested"
        return {"requested": action, "accepted": accepted}

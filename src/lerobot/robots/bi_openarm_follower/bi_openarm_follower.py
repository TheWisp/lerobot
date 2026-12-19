#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
from functools import cached_property
from typing import Any

from lerobot.cameras.stereo import stereo_channel_keys
from lerobot.types import RobotAction, RobotObservation
from lerobot.utils.bimanual import BimanualMixin
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from ..openarm_follower import OpenArmFollower, OpenArmFollowerConfig
from ..robot import Robot
from .config_bi_openarm_follower import BiOpenArmFollowerConfig

logger = logging.getLogger(__name__)


class BiOpenArmFollower(BimanualMixin, Robot):
    """
    Bimanual OpenArm Follower Arms
    """

    config_class = BiOpenArmFollowerConfig
    name = "bi_openarm_follower"

    def __init__(self, config: BiOpenArmFollowerConfig):
        super().__init__(config)
        self.config = config

        # Top-level cameras are opened by `left_arm` for convenience, but their
        # keys stay unprefixed in observations (tracked via `_top_level_cam_keys`).
        # A stereo camera contributes one channel per eye instead of itself, and
        # those channels are just as top-level as the camera they come from —
        # without this they would be published as `left_top_l`, which no
        # offline-converted dataset would match.
        self._top_level_cam_keys = set(config.cameras)
        for name, cam_cfg in config.cameras.items():
            if getattr(cam_cfg, "stereo_split", False):
                self._top_level_cam_keys.update(stereo_channel_keys(name))
            if getattr(cam_cfg, "use_depth", False):
                # A depth stream is as top-level as the camera that made it.
                self._top_level_cam_keys.add(f"{name}_depth")
        _collisions = self._top_level_cam_keys & set(
            config.left_arm_config.cameras
        ) | self._top_level_cam_keys & set(config.right_arm_config.cameras)
        if _collisions:
            raise ValueError(
                f"Top-level camera names collide with per-arm camera names: {sorted(_collisions)}"
            )
        left_arm_cameras = {**config.left_arm_config.cameras, **config.cameras}

        left_arm_config = OpenArmFollowerConfig(
            id=f"{config.id}_left" if config.id else None,
            calibration_dir=config.calibration_dir,
            port=config.left_arm_config.port,
            disable_torque_on_disconnect=config.left_arm_config.disable_torque_on_disconnect,
            use_velocity_and_torque=config.left_arm_config.use_velocity_and_torque,
            max_relative_target=config.left_arm_config.max_relative_target,
            gravity_ff_gain=config.left_arm_config.gravity_ff_gain,
            gravity_ff_xml=config.left_arm_config.gravity_ff_xml,
            velocity_ff_gain=config.left_arm_config.velocity_ff_gain,
            align_step_limit=config.left_arm_config.align_step_limit,
            align_jump_threshold=config.left_arm_config.align_jump_threshold,
            cameras=left_arm_cameras,
            side=config.left_arm_config.side,
            can_interface=config.left_arm_config.can_interface,
            use_can_fd=config.left_arm_config.use_can_fd,
            can_bitrate=config.left_arm_config.can_bitrate,
            can_data_bitrate=config.left_arm_config.can_data_bitrate,
            motor_config=config.left_arm_config.motor_config,
            position_kd=config.left_arm_config.position_kd,
            position_kp=config.left_arm_config.position_kp,
            joint_limits=config.left_arm_config.joint_limits,
            gripper_control_mode=config.left_arm_config.gripper_control_mode,
            gripper_speed_rad_s=config.left_arm_config.gripper_speed_rad_s,
            gripper_torque_pu=config.left_arm_config.gripper_torque_pu,
        )

        right_arm_config = OpenArmFollowerConfig(
            id=f"{config.id}_right" if config.id else None,
            calibration_dir=config.calibration_dir,
            port=config.right_arm_config.port,
            disable_torque_on_disconnect=config.right_arm_config.disable_torque_on_disconnect,
            use_velocity_and_torque=config.right_arm_config.use_velocity_and_torque,
            max_relative_target=config.right_arm_config.max_relative_target,
            gravity_ff_gain=config.right_arm_config.gravity_ff_gain,
            gravity_ff_xml=config.right_arm_config.gravity_ff_xml,
            velocity_ff_gain=config.right_arm_config.velocity_ff_gain,
            align_step_limit=config.right_arm_config.align_step_limit,
            align_jump_threshold=config.right_arm_config.align_jump_threshold,
            cameras=config.right_arm_config.cameras,
            side=config.right_arm_config.side,
            can_interface=config.right_arm_config.can_interface,
            use_can_fd=config.right_arm_config.use_can_fd,
            can_bitrate=config.right_arm_config.can_bitrate,
            can_data_bitrate=config.right_arm_config.can_data_bitrate,
            motor_config=config.right_arm_config.motor_config,
            position_kd=config.right_arm_config.position_kd,
            position_kp=config.right_arm_config.position_kp,
            joint_limits=config.right_arm_config.joint_limits,
            gripper_control_mode=config.right_arm_config.gripper_control_mode,
            gripper_speed_rad_s=config.right_arm_config.gripper_speed_rad_s,
            gripper_torque_pu=config.right_arm_config.gripper_torque_pu,
        )

        self.left_arm = OpenArmFollower(left_arm_config)
        self.right_arm = OpenArmFollower(right_arm_config)

        # Only for compatibility with other parts of the codebase that expect a `robot.cameras` attribute
        self.cameras = {**self.left_arm.cameras, **self.right_arm.cameras}

        # Build the official shared bimanual MJCF/Mink solver now. Doing it
        # here — before connect() starts any camera read thread — keeps model
        # parsing from
        # starving the camera and tripping its frame-age watchdog.
        self._ik_kinematics: tuple[Any, Any] | None = None
        try:
            from lerobot.robots.openarm_description.mink_ik import make_openarm_mink_kinematics
            from lerobot.robots.openarm_follower.gravity_ff import default_bimanual_xml

            self._ik_kinematics = make_openarm_mink_kinematics(
                xml=default_bimanual_xml(),
                posture_cost=config.ik_posture_cost,
                max_iters=config.ik_max_iters,
                damping=config.ik_damping,
            )
        except Exception:
            logger.exception("%s: Cartesian-IK kinematics unavailable; Cartesian teleop disabled", self.name)

    def cartesian_model(self):
        from ..cartesian_model import MultiArmCartesianModel

        geometry = self.geometry.to_dict() if self.geometry else {}
        if "shared_camera" not in geometry:
            raise NotImplementedError(
                "Bi-OpenArm execution needs left and right measurements of a shared camera"
            )
        return MultiArmCartesianModel(
            {
                side: arm.calibrated_arm_model(side, geometry["arms"][side])
                for side, arm in (("left", self.left_arm), ("right", self.right_arm))
            },
            geometry,
        )

    @property
    def camera_feature_names(self) -> dict[str, str]:
        """The name each camera's features carry: top-level cameras keep their
        key, per-arm cameras take the arm's prefix, the way ``get_observation``
        publishes them. Lets the recorder attach a camera's calibration to the
        features it actually produced."""
        names = {}
        for key in self.left_arm.cameras:
            names[key] = key if key in self._top_level_cam_keys else f"left_{key}"
        for key in self.right_arm.cameras:
            names[key] = f"right_{key}"
        return names

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {
            **{f"left_{k}": v for k, v in self.left_arm._motors_ft.items()},
            **{f"right_{k}": v for k, v in self.right_arm._motors_ft.items()},
        }

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        out: dict[str, tuple] = {}
        for k, v in self.left_arm._cameras_ft.items():
            out[k if k in self._top_level_cam_keys else f"left_{k}"] = v
        for k, v in self.right_arm._cameras_ft.items():
            out[f"right_{k}"] = v
        return out

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return {
            **{f"left_{k}": v for k, v in self.left_arm.action_features.items()},
            **{f"right_{k}": v for k, v in self.right_arm.action_features.items()},
        }

    def gripper_travel(self) -> dict[str, tuple[float, float]]:
        return {
            f"{side}_{key}": ends
            for side, arm in (("left", self.left_arm), ("right", self.right_arm))
            for key, ends in arm.gripper_travel().items()
        }

    def setup_motors(self) -> None:
        raise NotImplementedError(
            "Motor ID configuration is typically done via manufacturer tools for CAN motors."
        )

    def attach_teleop(self, teleop: Any) -> None:
        """Wire a teleoperator as this robot's intent source.

        For a bimanual Cartesian VR teleop (Quest), build the shared MJCF/Mink
        controller and install it into the teleop via
        ``set_action_transform`` so ``teleop.get_action()`` returns
        motor-space joint commands. The IK stays robot-owned and the
        upstream teleoperate / record / replay loops are untouched — they
        just call ``get_action()`` and receive joints.

        For a joint-space leader teleop this is a no-op: it already emits
        joint dicts, which ``send_action`` consumes directly.

        Precondition: the robot is connected — each arm's IK controller is
        seeded from that arm's current joint configuration.
        """
        # Detect a bimanual Cartesian teleop by its action features. Done
        # before importing the IK module so a joint-space leader never
        # requires the optional OpenArm IK dependency.
        from lerobot.robots.openarm_description.cartesian_ik import (
            is_openarm_bimanual_cartesian_teleop,
        )
        from lerobot.robots.openarm_description.mink_ik import build_openarm_mink_transform

        if not is_openarm_bimanual_cartesian_teleop(teleop):
            return

        assert self.is_connected, "attach_teleop requires the robot to be connected"
        assert hasattr(teleop, "set_action_transform"), (
            "a Cartesian teleop must expose set_action_transform()"
        )

        if self._ik_kinematics is None:
            raise RuntimeError(
                "OpenArm Cartesian teleop requires lerobot[openarm-ik]; "
                "the shared MJCF/Mink solver failed to initialize"
            )

        kinematics, setup = self._ik_kinematics
        transform = build_openarm_mink_transform(
            kinematics,
            setup,
            self.left_arm,
            self.right_arm,
        )
        teleop.set_action_transform(transform)
        logger.info("%s: installed Cartesian-IK transform into %s", self.name, type(teleop).__name__)

    @check_if_already_connected
    def connect(self, calibrate: bool = False) -> None:
        self.left_arm.connect(calibrate)
        try:
            self.right_arm.connect(calibrate)
        except Exception:
            try:
                self.left_arm.disconnect()
            except Exception:
                logger.exception("Failed to disconnect left arm while rolling back bimanual connection")
            raise

    @check_if_not_connected
    def get_state_observation(self) -> RobotObservation:
        """Both arms' motor state under the keys ``get_observation`` uses, with no camera read."""
        return {
            **{f"left_{key}": value for key, value in self.left_arm.get_state_observation().items()},
            **{f"right_{key}": value for key, value in self.right_arm.get_state_observation().items()},
        }

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        obs_dict: RobotObservation = {}

        # Add "left_" prefix to per-arm keys; keep top-level camera keys unprefixed.
        for key, value in self.left_arm.get_observation().items():
            obs_dict[key if key in self._top_level_cam_keys else f"left_{key}"] = value

        # Add "right_" prefix
        for key, value in self.right_arm.get_observation().items():
            obs_dict[f"right_{key}"] = value

        return obs_dict

    @check_if_not_connected
    def send_action(
        self,
        action: RobotAction,
        custom_kp: dict[str, float] | None = None,
        custom_kd: dict[str, float] | None = None,
    ) -> RobotAction:
        # Remove "left_" prefix
        left_action = {
            key.removeprefix("left_"): value for key, value in action.items() if key.startswith("left_")
        }
        # Remove "right_" prefix
        right_action = {
            key.removeprefix("right_"): value for key, value in action.items() if key.startswith("right_")
        }

        sent_action_left = self.left_arm.send_action(left_action, custom_kp, custom_kd)
        sent_action_right = self.right_arm.send_action(right_action, custom_kp, custom_kd)

        # Add prefixes back
        prefixed_sent_action_left = {f"left_{key}": value for key, value in sent_action_left.items()}
        prefixed_sent_action_right = {f"right_{key}": value for key, value in sent_action_right.items()}

        return {**prefixed_sent_action_left, **prefixed_sent_action_right}

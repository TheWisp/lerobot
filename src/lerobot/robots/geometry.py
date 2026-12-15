"""Measured, fixed camera poses owned by a robot, separate from motor calibration.

``T_base_cam`` maps camera optical coordinates (metres; x right, y down,
z forward) into this robot's base frame. A geometry file is explicitly bound
to a robot ID and camera configuration. Moving either mount requires a new
measurement; a matching serial number cannot detect a moved camera.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np


def camera_to_bases(geometry: dict, name: str) -> np.ndarray:
    """T_base_cam for each tool, in the same arm-name order as the Cartesian model."""
    if "shared_camera" in geometry:
        if name not in geometry["cameras"]:
            raise ValueError(f"Camera {name!r} is not calibrated for every arm")
        name = geometry["shared_camera"]
        arms = geometry["arms"]
        return np.asarray([arms[side]["cameras"][name]["T_base_cam"] for side in sorted(arms)], dtype=float)
    return np.asarray(geometry["cameras"][name]["T_base_cam"], dtype=float)


class RobotGeometry:
    def __init__(self, data: dict[str, Any], *, robot_id: str | None):
        if not robot_id or data.get("robot_id") != robot_id:
            raise ValueError("Robot geometry belongs to a different robot ID")
        if "shared_camera" in data:
            # Each arm was calibrated separately against the same fixed camera.
            # Only the camera identity is shared. Each base has its own transform.
            name = data["shared_camera"]
            arms = data.get("arms")
            if not isinstance(arms, dict) or not arms or not isinstance(name, str):
                raise ValueError("Shared camera geometry needs named arm measurements")
            shared = None
            for side in sorted(arms):
                if not isinstance(arms[side], dict) or "shared_camera" in arms[side]:
                    raise ValueError(f"Arm {side} needs its single-arm geometry")
                arm = RobotGeometry(arms[side], robot_id=f"{robot_id}_{side}")
                camera = arm._data["cameras"].get(name)
                if not camera or (shared and camera["identity"] != shared["identity"]):
                    raise ValueError(f"Arm {side} needs the same calibrated camera {name!r}")
                tool = arms[side].get("tool_point")
                offset = np.asarray(tool.get("offset_m") if isinstance(tool, dict) else None, dtype=float)
                if offset.shape != (3,) or not np.isfinite(offset).all():
                    raise ValueError(f"The {side} arm needs a measured tool-point offset")
                shared = camera
            aliases = data.get("camera_aliases", [])
            identity = shared["identity"]
            if (aliases or identity["type"] == "intelrealsense") and not identity.get(
                "serial_number_or_name"
            ):
                raise ValueError("Shared camera calibration requires a camera serial")
            cameras = {key: {"identity": identity} for key in [name, *aliases]}
            self._data = copy.deepcopy({**data, "cameras": cameras})
            return
        cameras = data.get("cameras")
        if not isinstance(cameras, dict) or not cameras:
            raise ValueError("Robot geometry needs at least one calibrated camera")
        for name, camera in cameras.items():
            if (
                not isinstance(camera, dict)
                or not isinstance(camera.get("identity"), dict)
                or not camera["identity"]
            ):
                raise ValueError(f"Camera {name!r} needs its identifying configuration")
            if "type" not in camera["identity"]:
                raise ValueError(f"Camera {name!r} identity needs its type")
            transform = np.asarray(camera.get("T_base_cam"), dtype=float)
            if (
                transform.shape != (4, 4)
                or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-6, rtol=0)
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5, rtol=0)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-5, rtol=0)
            ):
                raise ValueError(f"Camera {name!r} needs a rigid 4x4 T_base_cam in metres")
        # Keep the actual measurements, fit errors, tool offset and joint-zero
        # corrections together. Snapshots cannot mutate the robot's geometry.
        self._data = copy.deepcopy(data)

    @classmethod
    def load(cls, path: str | Path | None, *, robot_id: str | None, arm_names=()) -> RobotGeometry | None:
        if path is None:
            return None
        path = Path(path).expanduser()
        if arm_names and path.is_dir():
            data = cls._load_arms(path, robot_id, arm_names)
        else:
            data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError("Robot geometry must be a JSON object")
        rig = cls(data, robot_id=robot_id)
        if arm_names and "shared_camera" in data and set(data["arms"]) != set(arm_names):
            raise ValueError(f"Expected shared camera calibration for {', '.join(arm_names)}")
        return rig

    @staticmethod
    def _load_arms(directory, robot_id, names):
        """Assemble one snapshot from existing single-arm files, without modifying them."""
        if not robot_id or Path(robot_id).name != robot_id:
            raise ValueError("Choose a robot ID for the arm measurements")
        arms = {}
        for side in names:
            arm_id = f"{robot_id}_{side}"
            path = directory / f"{arm_id}.json"
            if not path.is_file():
                raise ValueError(f"Missing {side} arm calibration: {path.name}")
            arm = json.loads(path.read_text())
            cameras = arm.get("cameras") if isinstance(arm, dict) else None
            if not isinstance(cameras, dict) or len(cameras) != 1 or "arms" in arm:
                raise ValueError(f"Select one shared camera in a combined geometry file for {robot_id}")
            arms[side] = arm

        # Keep a stable key even if two profiles name the same fixed camera
        # differently. The constructor checks every camera identity and arm ID.
        shared, *aliases = sorted({next(iter(arm["cameras"])) for arm in arms.values()})
        for arm in arms.values():
            arm["cameras"] = {shared: next(iter(arm["cameras"].values()))}
        data = {"robot_id": robot_id, "shared_camera": shared, "arms": arms}
        if aliases:
            data["camera_aliases"] = aliases
        return data

    def camera_pose(self, name: str, camera_config: Any) -> np.ndarray:
        """Require this specific camera and return a copy of its measured pose."""

        def configured(key: str, default: Any = None) -> Any:
            value = (
                camera_config.get(key, default)
                if isinstance(camera_config, Mapping)
                else getattr(camera_config, key, default)
            )
            return value.value if isinstance(value, Enum) else value

        camera = self._data["cameras"].get(name)
        if camera is None:
            raise ValueError(f"Camera {name!r} has no camera-to-base calibration")
        for key, expected in camera["identity"].items():
            actual = configured(key)
            if actual != expected:
                raise ValueError(f"Camera {name!r} differs from its calibration ({key})")
        # Pixel rotation changes optical axes; it is not just a display setting.
        rotation = configured("rotation", 0)
        if rotation != camera["identity"].get("rotation", 0):
            raise ValueError(f"Camera {name!r} rotation differs from its calibration")
        return camera_to_bases(self._data, name).copy()

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

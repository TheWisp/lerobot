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

"""One arm's measured geometry, stored beside its motor calibration.

``<calibration dir>/<arm id>.geometry.json`` holds the arm's joint-zero corrections,
its tool point, and one camera pose per fixed camera calibrated against it. It follows
the arm, not a robot profile, so two profiles of one arm share it. The zeros were
measured against one motor calibration: the file records that calibration's hash and
modification time, and is stale once either differs.

Units are metres and degrees; ``T_base_cam`` maps camera optical coordinates
(x right, y down, z forward) into the arm's base frame.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "lerobot.arm_calibration"
VERSION = 1
KNOWN_VERSIONS = (1,)
ROBOT_GEOMETRY_VERSION = 2
TOUCH_KEYS = frozenset({"kind", "tag_id", "corner", "cam_m", "joints", "miss_m"})
TOUCH_KINDS = ("pivot", "corner", "revisit")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _plain(value: Any) -> Any:
    """``value`` as JSON would read it back: numpy to lists and floats, tuples to lists."""

    def default(obj: Any) -> Any:
        if isinstance(obj, np.ndarray | np.generic):
            return obj.tolist()
        raise TypeError(f"{type(obj).__name__} is not JSON serialisable")

    return json.loads(json.dumps(value, default=default))


def arm_file_path(calibration_dir: Path, arm_id: str) -> Path:
    if not arm_id or Path(arm_id).name != arm_id or arm_id in {".", ".."}:
        raise ValueError(f"Arm id {arm_id!r} cannot name a file")
    return Path(calibration_dir) / f"{arm_id}.geometry.json"


def motor_stamp(motor_calibration_path: Path) -> dict[str, str] | None:
    """The motor calibration file's SHA-256 and modification time, or None when it is missing."""
    path = Path(motor_calibration_path)
    try:
        content = path.read_bytes()
        mtime_ns = path.stat().st_mtime_ns
    except FileNotFoundError:
        return None
    seconds, nanos = divmod(mtime_ns, 1_000_000_000)
    modified = datetime.fromtimestamp(seconds, UTC).replace(microsecond=nanos // 1000)
    return {"sha256": hashlib.sha256(content).hexdigest(), "modified": modified.isoformat()}


def is_stale(data: Mapping[str, Any], motor_calibration_path: Path) -> bool:
    """True when the motor calibration changed, in content or modification time, since Save."""
    return data.get("motor_calibration") != motor_stamp(motor_calibration_path)


def _check(data: Any) -> None:
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"Not an arm calibration file (format {FORMAT!r})")
    if data.get("version") not in KNOWN_VERSIONS:
        raise ValueError(
            f"Arm calibration version {data.get('version')!r} is not one this lerobot reads {KNOWN_VERSIONS}"
        )
    missing = {"arm", "motor_calibration", "joint_zero_deg", "tool_point", "cameras"} - set(data)
    if missing:
        raise ValueError(f"Arm calibration file lacks {sorted(missing)}")


def load_arm_file(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text())
    _check(data)
    return data


def save_arm_file(path: Path, data: Mapping[str, Any]) -> dict[str, Any]:
    """Write ``data`` stamped with ``saved_at``; a reader sees the old file or the new, never half.

    Returns what was written.
    """
    out = _plain({**data, "saved_at": _now()})
    _check(out)
    text = json.dumps(out, indent=2)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)  # safe-destruct: our own temp file from mkstemp above
        raise
    return out


def new_arm_file(
    arm_type: str,
    arm_id: str,
    motor_stamp: Mapping[str, str] | None,
    joint_zero_deg: Mapping[str, float],
    tool_offset_m: Sequence[float] | np.ndarray,
    tool_frame: str,
) -> dict[str, Any]:
    """A file for newly fitted zeros and tool point, with no cameras.

    Camera poses are fitted against one set of zeros and tool point, so a session that
    refits those starts here and every other camera's entry is dropped.
    """
    tool = np.asarray(tool_offset_m, dtype=float).reshape(3)
    return {
        "format": FORMAT,
        "version": VERSION,
        "arm": {"type": arm_type, "id": arm_id},
        "motor_calibration": None if motor_stamp is None else dict(motor_stamp),
        "joint_zero_deg": {str(k): float(v) for k, v in joint_zero_deg.items()},
        "tool_point": {"offset_m": tool.tolist(), "frame": tool_frame},
        "cameras": [],
    }


def upsert_camera(
    data: Mapping[str, Any],
    identity: Mapping[str, Any],
    T_base_cam: np.ndarray,  # noqa: N803 - the frame-pair name used throughout
    fit: Mapping[str, Any],
    revisit: Mapping[str, Any],
    touches: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """A copy of ``data`` with this camera's entry, replacing one with the same identity.

    ``fit`` carries ``rms_m`` and ``predicted_miss_m``; ``revisit`` ``median_m``, ``max_m``
    and ``corners``; each touch ``kind``, ``tag_id``, ``corner``, ``cam_m``, ``joints``
    and ``miss_m``.
    """
    _check(dict(data))
    transform = np.asarray(T_base_cam, dtype=float)
    if (
        transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.allclose(transform[3], [0, 0, 0, 1])
        or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6)
    ):
        raise ValueError("T_base_cam must be a rigid 4x4 transform")
    for touch in touches:
        if set(touch) != TOUCH_KEYS or touch["kind"] not in TOUCH_KINDS:
            raise ValueError(f"A touch needs exactly {sorted(TOUCH_KEYS)} with kind in {TOUCH_KINDS}")
    entry = _plain(
        {
            "identity": dict(identity),
            "T_base_cam": transform,
            "fit": dict(fit),
            "revisit": dict(revisit),
            "touches": [dict(t) for t in touches],
            "saved_at": _now(),
        }
    )
    out = copy.deepcopy(dict(data))
    out["cameras"] = [c for c in out["cameras"] if c["identity"] != entry["identity"]] + [entry]
    return out


def assemble_robot_geometry(robot_id: str, arms: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """A robot's geometry from its arms' files, keyed by arm name."""
    for data in arms.values():
        _check(dict(data))
    return {"version": ROBOT_GEOMETRY_VERSION, "robot_id": robot_id, "arms": copy.deepcopy(dict(arms))}

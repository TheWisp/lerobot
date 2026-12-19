"""An arm's geometry file must be written whole, refuse what it cannot read, and go stale with its motors."""

import json
import os

import numpy as np
import pytest

from lerobot.robots.arm_calibration import store
from lerobot.robots.arm_calibration.store import (
    arm_file_path,
    assemble_robot_geometry,
    is_stale,
    load_arm_file,
    motor_stamp,
    new_arm_file,
    save_arm_file,
    upsert_camera,
)

ZED = {"type": "zed", "serial_number": 1234, "rotation": 0}
REALSENSE = {"type": "intelrealsense", "serial_number_or_name": "abc", "rotation": 0}
TOUCH = {"kind": "corner", "tag_id": 3, "corner": 0, "cam_m": [0.1, 0.0, 0.6], "joints": {}, "miss_m": None}


def _arm(motors=None):
    stamp = motor_stamp(motors) if motors else None
    return new_arm_file("openarm_follower", "openarm2_left", stamp, {"joint_2.pos": 0.5}, [0, 0, 0.1], "ee")


def _with_camera(data, identity, x=0.0):
    pose = np.eye(4)
    pose[0, 3] = x
    fit = {"rms_m": 0.001, "predicted_miss_m": 0.002}
    revisit = {"median_m": 0.002, "max_m": 0.003, "corners": 2}
    return upsert_camera(data, identity, pose, fit, revisit, [TOUCH])


def test_arm_file_sits_beside_the_motor_calibration(tmp_path):
    assert arm_file_path(tmp_path, "openarm2_left") == tmp_path / "openarm2_left.geometry.json"
    with pytest.raises(ValueError):
        arm_file_path(tmp_path, "../elsewhere")


def test_save_load_round_trip_and_a_failed_save_keeps_the_old_file(tmp_path, monkeypatch):
    path = arm_file_path(tmp_path / "calib", "openarm2_left")
    saved = save_arm_file(path, _with_camera(_arm(), ZED))
    loaded = load_arm_file(path)
    assert loaded == saved and "saved_at" in loaded
    assert loaded["cameras"][0]["T_base_cam"] == np.eye(4).tolist()

    def refuse(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(store.os, "replace", refuse)
    with pytest.raises(OSError, match="disk full"):
        save_arm_file(path, _with_camera(_arm(), REALSENSE))
    monkeypatch.undo()
    assert load_arm_file(path) == saved
    assert os.listdir(path.parent) == [path.name], "no temporary file left behind"


def test_unknown_version_or_format_is_refused(tmp_path):
    path = tmp_path / "arm.geometry.json"
    path.write_text(json.dumps(_arm() | {"version": 99}))
    with pytest.raises(ValueError, match="version 99"):
        load_arm_file(path)
    path.write_text(json.dumps(_arm() | {"format": "something.else"}))
    with pytest.raises(ValueError, match="Not an arm calibration"):
        load_arm_file(path)
    with pytest.raises(ValueError, match="version"):
        save_arm_file(path, _arm() | {"version": 2})


def test_stale_once_the_motor_calibration_changes_in_content_or_time(tmp_path):
    motors = tmp_path / "openarm2_left.json"
    motors.write_text('{"joint_1": 0}')
    data = _arm(motors)
    assert not is_stale(data, motors)

    motors.write_text('{"joint_1": 1}')
    assert is_stale(data, motors)

    motors.write_text('{"joint_1": 0}')
    os.utime(motors, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    data = _arm(motors)
    os.utime(motors, ns=(1_700_000_001_000_000_000, 1_700_000_001_000_000_000))
    assert is_stale(data, motors), "same content, new modification time"

    assert motor_stamp(tmp_path / "missing.json") is None
    assert not is_stale(_arm(), tmp_path / "missing.json")
    assert is_stale(_arm(), motors)


def test_upsert_replaces_the_same_camera_and_keeps_the_others():
    data = _with_camera(_with_camera(_arm(), ZED, x=0.1), REALSENSE)
    data = _with_camera(data, dict(ZED), x=0.2)
    assert [c["identity"] for c in data["cameras"]] == [REALSENSE, ZED]
    assert data["cameras"][1]["T_base_cam"][0][3] == 0.2
    # Refitting zeros and tool point starts a new file: no camera fitted against the old ones survives.
    assert _arm()["cameras"] == []
    with pytest.raises(ValueError, match="rigid"):
        upsert_camera(_arm(), ZED, np.zeros((4, 4)), {}, {}, [])
    with pytest.raises(ValueError, match="touch needs"):
        upsert_camera(_arm(), ZED, np.eye(4), {}, {}, [{"kind": "corner"}])


def test_robot_geometry_assembles_arm_files_by_arm_name():
    left, right = _with_camera(_arm(), ZED), _arm()
    geometry = assemble_robot_geometry("openarm2", {"left": left, "right": right})
    assert geometry == {"version": 2, "robot_id": "openarm2", "arms": {"left": left, "right": right}}
    with pytest.raises(ValueError):
        assemble_robot_geometry("openarm2", {"left": {"format": "nope"}})

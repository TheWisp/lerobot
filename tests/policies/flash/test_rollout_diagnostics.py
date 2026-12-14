"""Saved motor evidence must respect feedback-before-dispatch timing."""

import json

import numpy as np

from lerobot.policies.flash.demo_document import atomic_json
from lerobot.policies.flash.rollout_diagnostics import read_diagnostics
from tests.policies.flash.test_demo_execution import ready_state, robot  # noqa: F401


def test_feedback_uses_previous_command_and_never_claims_grasp_accuracy(robot, tmp_path):  # noqa: F811
    model = robot.cartesian_model()
    first = ready_state(model)
    second = dict(first)
    second[model.joint_names[0]] += 8
    assert np.linalg.norm(model.forward(first)[:3, 3] - model.forward(second)[:3, 3]) > 0.001
    atomic_json(
        tmp_path / "plan.json",
        {
            "robot_cartesian": model.description(),
            "robot_geometry": robot.geometry.to_dict(),
            "mose3_pose_mode": "model",
            "depth_source": "sensor",
        },
    )
    events = [{"kind": "run.started", "time_s": 10}]
    for t, observed, requested in [(11, first, first), (12, first, second), (13, second, None)]:
        receipt = (
            {
                "dispatched_s": t,
                "requested": {"action": requested, "tool_target": model.forward(requested).tolist()},
            }
            if requested
            else None
        )
        events.append(
            {
                "kind": "control.tick",
                "time_s": t,
                "tick": {
                    "observed": observed,
                    "receipt": receipt,
                    # This field records the newly dispatched action, not the command
                    # that existed when feedback was read.
                    "effective_action": requested or second,
                },
            }
        )
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    result = read_diagnostics(tmp_path)
    assert result["execution"]["feedback_horizontal_mm"]["max"] < 1e-6
    assert result["execution"]["feedback_vertical_abs_mm"]["max"] < 1e-6
    assert result["execution"]["ik_residual_mm"]["max"] < 1e-6
    assert result["execution"]["startup_s"] == 1
    assert result["ground_truth"] is False
    assert result["objects"] == {}


def test_rejected_depth_fit_is_not_reported_as_accepted_pose_accuracy(robot, tmp_path):  # noqa: F811
    model = robot.cartesian_model()
    atomic_json(
        tmp_path / "plan.json",
        {
            "robot_cartesian": model.description(),
            "robot_geometry": robot.geometry.to_dict(),
            "mose3_pose_mode": "rgbd",
            "depth_source": "sensor",
        },
    )
    events = []
    for t, status, residual in [(1, "depth_supported", 0.0005), (2, "metric_prediction", 0.004)]:
        events.append(
            {
                "kind": "perception.result",
                "time_s": t,
                "result": {
                    "time_s": t,
                    "objects": {
                        "object_1": {
                            "name": "toy",
                            "status": status,
                            "diagnostics": {"median_error_m": residual},
                        }
                    },
                },
            }
        )
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    obj = read_diagnostics(tmp_path)["objects"]["object_1"]
    assert obj["fit_residual_mm"]["median"] == 0.5
    assert obj["rejected_depth_fit_residual_mm"]["median"] == 4
    assert obj["statuses"] == {"depth_supported": 1, "metric_prediction": 1}

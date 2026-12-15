"""Separate observable consistency checks; none establishes grasp accuracy."""

import json
from collections import Counter
from pathlib import Path

import numpy as np


def distribution(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return dict(zip(("median", "p95", "max"), np.percentile(values, (50, 95, 100)).tolist(), strict=True))


def read_diagnostics(directory):
    from lerobot.robots.cartesian_model import CartesianModel

    directory = Path(directory)
    plan = json.loads((directory / "plan.json").read_text())
    model = CartesianModel.from_description(plan["robot_cartesian"], plan["robot_geometry"])
    objects, times, ik, following = {}, [], [], []
    first_command_s = started_s = None
    previous_action = None
    timings = {key: [] for key in ("processing_ms", "depth_ms", "mask_ms", "display_ms", "age_ms")}
    path = directory / "events.jsonl"
    if not path.exists():
        return {"objects": {}, "execution": {}, "ground_truth": False}
    with path.open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            event = json.loads(line)
            if event["kind"] == "run.started":
                started_s = event["time_s"]
            elif event["kind"] == "perception.result":
                row = event["result"]
                times.append(row.get("time_s", event["time_s"]))
                for role, obj in row.get("objects", {}).items():
                    item = objects.setdefault(
                        role,
                        {
                            "name": obj["name"],
                            "statuses": Counter(),
                            "fit": [],
                            "rejected_fit": [],
                            "model_fit": [],
                            "change": [],
                            "visibility": [],
                            "alignment": None,
                            "landmarks": 0,
                            "mapped_landmarks": None,
                        },
                    )
                    item["statuses"][obj["status"]] += 1
                    item["landmarks"] = max(item["landmarks"], len(obj.get("anchors", [])))
                    d = obj.get("diagnostics", {})
                    valid = d.get("initial_mapping", {}).get("landmark_valid")
                    if valid is not None:
                        item["mapped_landmarks"] = sum(valid)
                    item["alignment"] = item["alignment"] or d.get("initial_mapping", {}).get(
                        "alignment_check"
                    )
                    if d.get("median_error_m") is not None:
                        key = "fit" if obj["status"] == "depth_supported" else "rejected_fit"
                        item[key].append(d["median_error_m"] * 1000)
                    prediction_error = (d.get("motion_prediction") or {}).get("median_error_m")
                    if prediction_error is not None:
                        item["model_fit"].append(prediction_error * 1000)
                    if d.get("change_since_initial"):
                        item["change"].append(d["change_since_initial"]["position_m"] * 1000)
                    if d.get("model_visible_ratio") is not None:
                        item["visibility"].append(d["model_visible_ratio"] * 100)
            elif event["kind"] == "camera.state":
                for key, values in timings.items():
                    value = event.get("timings", {}).get(key)
                    if value is not None:
                        values.append(value)
            elif event["kind"] == "control.tick":
                tick = event["tick"]
                receipt = tick.get("receipt")
                if previous_action is not None and tick.get("observed"):
                    expected = model.forward(previous_action)
                    observed = model.forward(tick["observed"])
                    following.append((observed - expected)[..., :3, 3] * 1000)
                if receipt:
                    first_command_s = first_command_s or receipt["dispatched_s"]
                    request = receipt["requested"]
                    previous_action = request["action"]
                    if request.get("tool_target") is not None:
                        target = np.asarray(request["tool_target"])
                        command = model.forward(request["action"])
                        ik.extend(
                            np.linalg.norm((command - target)[..., :3, 3].reshape(-1, 3), axis=1) * 1000
                        )
    output = {}
    for role, item in objects.items():
        output[role] = {
            "name": item["name"],
            "statuses": dict(item["statuses"]),
            "landmarks": item["landmarks"],
            "mapped_landmarks": item["mapped_landmarks"],
            "initial_alignment": item["alignment"],
            "fit_residual_mm": distribution(item["fit"]),
            "rejected_depth_fit_residual_mm": distribution(item["rejected_fit"]),
            "model_fit_residual_mm": distribution(item["model_fit"]),
            "pose_change_mm": distribution(item["change"]),
            "model_visible_percent": distribution(item["visibility"]),
        }
    # Report signed offsets in each arm's own axes. Pool only magnitudes.
    feedback = np.asarray(following).reshape(-1, 3)
    return {
        "pose_mode": plan.get("mose3_pose_mode"),
        "depth_source": plan.get("depth_source"),
        "objects": output,
        "timings": {key: distribution(values) for key, values in timings.items()},
        "tracking_fps": (len(times) - 1) / (times[-1] - times[0])
        if len(times) > 1 and times[-1] > times[0]
        else None,
        "execution": {
            "startup_s": first_command_s - started_s if first_command_s and started_s else None,
            "ik_residual_mm": distribution(ik),
            "feedback_horizontal_mm": distribution(np.linalg.norm(feedback[:, :2], axis=1))
            if len(feedback)
            else None,
            "feedback_vertical_abs_mm": distribution(abs(feedback[:, 2])) if len(feedback) else None,
            "feedback_base_xyz_median_mm": np.median(following, axis=0).tolist() if len(feedback) else None,
        },
        "ground_truth": False,
        "limitations": "Alignment compares the mapped demo surface with live depth at matched pixels. "
        "It cannot detect a wrong pixel identity or calibration bias. Pose change includes real object motion. "
        "Feedback compares joint-based tool position with the command already in force, including servo lag. "
        "These are separate consistency checks, not measured grasp accuracy.",
    }

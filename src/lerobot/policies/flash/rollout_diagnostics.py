"""Separate observable consistency checks; none establishes grasp accuracy."""

import json
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np


def distribution(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return dict(zip(("median", "p95", "max"), np.percentile(values, (50, 95, 100)).tolist(), strict=True))


def _object_diagnostics():
    return {
        "statuses": Counter(),
        "fit": [],
        "rejected_fit": [],
        "model_fit": [],
        "change": [],
        "visibility": [],
        "alignment": None,
        "landmarks": 0,
        "mapped_landmarks": None,
    }


def _pose_sources(statuses, mode):
    """Fraction of object results that used current depth, including results without a usable pose."""
    depth = statuses["depth_supported"]
    predicted = statuses["metric_prediction"]
    no_pose = statuses["lost"] + statuses["rgb_prediction"]
    total = depth + predicted + no_pose
    return {
        "frames": total,
        "depth_supported": depth,
        "predicted": predicted,
        "no_pose": no_pose,
        "unknown": sum(statuses.values()) - total,
        "rgbd_fit_fraction": depth / total if mode == "rgbd" and total else None,
    }


def _add_fit_counts(item, diagnostics):
    """Pool point counts across frames, including those that used model fallback."""
    initial = diagnostics.get("initial_metric_support")
    usable = diagnostics.get("visible_depth_points")
    agreeing = diagnostics.get("inliers")
    # Older records may have evidence for just one of the two ratios.
    for key, count, total in (("coverage", usable, initial), ("agreement", agreeing, usable)):
        if type(count) is not int or type(total) is not int or total <= 0 or not 0 <= count <= total:
            continue
        pooled = item.setdefault(key, {"count": 0, "total": 0, "frames": 0})
        pooled["count"] += count
        pooled["total"] += total
        pooled["frames"] += 1


def read_diagnostics(directory):
    from lerobot.robots.cartesian_model import CartesianModel

    directory = Path(directory)
    plan = json.loads((directory / "plan.json").read_text())
    mose3 = plan.get("tracking_method") == "mose3"
    mode = plan.get("mose3_pose_mode")
    if mose3 and mode is None and isinstance(plan.get("rgbd_assistance"), bool):
        # Before explicit modes, Off still used model motion at robot scale.
        mode = "rgbd" if plan["rgbd_assistance"] else "model"
    objects = defaultdict(_object_diagnostics)
    pending_frames = None
    if mose3 and (directory / "camera" / "index.json").exists():
        from .tracking_history import read_index

        # A warm camera can finish a pre-rollout capture after the journal opens.
        # Count the saved results once per displayed capture, even for a partial journal.
        pending_frames = set()
        for row in read_index(directory / "camera")["frames"]:
            if row.get("context_only") or not row.get("objects"):
                continue
            pending_frames.add(row["frame"])
            for role, obj in row["objects"].items():
                objects[role]["name"] = obj.get("name") or role
                objects[role]["statuses"][obj.get("status") or "unknown"] += 1
    path = directory / "events.jsonl"
    has_events = path.is_file()
    if not has_events and not objects:
        return {"objects": {}, "execution": {}, "ground_truth": False}
    model = None
    times, ik, following = [], [], []
    first_command_s = started_s = None
    previous_action = None
    timings = {key: [] for key in ("processing_ms", "depth_ms", "mask_ms", "display_ms", "age_ms")}
    with path.open() if has_events else nullcontext(()) as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            event = json.loads(line)
            if event["kind"] == "run.started":
                started_s = event["time_s"]
            elif event["kind"] == "perception.result":
                row = event["result"]
                if pending_frames is not None:
                    if row.get("frame") not in pending_frames:
                        continue
                    pending_frames.remove(row["frame"])
                times.append(row.get("time_s", event["time_s"]))
                for role, obj in row.get("objects", {}).items():
                    item = objects[role]
                    item["name"] = obj.get("name") or role
                    status = obj.get("status") or "unknown"
                    if pending_frames is None:
                        item["statuses"][status] += 1
                    item["landmarks"] = max(item["landmarks"], len(obj.get("anchors", [])))
                    d = obj.get("diagnostics") or {}
                    if mose3 and mode == "rgbd":
                        _add_fit_counts(item, d)
                    mapping = d.get("initial_mapping") or {}
                    valid = mapping.get("landmark_valid")
                    if valid is not None:
                        item["mapped_landmarks"] = sum(valid)
                    item["alignment"] = item["alignment"] or mapping.get("alignment_check")
                    if d.get("median_error_m") is not None:
                        key = "fit" if status == "depth_supported" else "rejected_fit"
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
                if model is None:
                    model = CartesianModel.from_description(plan["robot_cartesian"], plan["robot_geometry"])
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
    # A partial journal can still have saved frame overlays. Only open the
    # missing results, never the camera images or the original demo.
    if mode == "rgbd" and pending_frames:
        for frame in pending_frames:
            overlay = directory / "camera" / f"{frame:010d}.overlay.json"
            if overlay.is_file():
                for role, obj in json.loads(overlay.read_bytes()).get("objects", {}).items():
                    if role in objects:
                        _add_fit_counts(objects[role], obj.get("diagnostics") or {})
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
        if mose3:
            output[role]["pose_sources"] = _pose_sources(item["statuses"], mode)
            output[role]["coverage"] = item.get("coverage")
            output[role]["agreement"] = item.get("agreement")
    # Report signed offsets in each arm's own axes. Pool only magnitudes.
    feedback = np.asarray(following).reshape(-1, 3)
    config = (plan.get("settings") or {}).get("config") or {}
    return {
        "tracking_method": plan.get("tracking_method"),
        "pose_mode": mode,
        "rgbd_fit": {
            "registration_threshold_m": config.get("registration_threshold_m"),
            "registration_min_inliers": config.get("registration_min_inliers"),
        }
        if mose3 and mode == "rgbd"
        else None,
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

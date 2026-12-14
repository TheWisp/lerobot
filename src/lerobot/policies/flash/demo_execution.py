"""Small keyframe executor: shared tracked poses -> robot-owned FK/IK -> actions.

A consecutive range stores measured tool poses relative to its selected object
at range entry (or the robot base), and the demonstrated gripper commands.
The live reference can update the unissued command queue. There is no new
matcher, confidence estimator, attachment inference or recovery search here.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path

import numpy as np

from .demo_document import DEMO_FPS, tracking_stale_reason
from .execution import TimedAction
from .experimental_surface_session import PoseHint
from .geometry import transform
from .live_surface_session import LIVE_METHOD, LiveSurfaceSession
from .observations import RGBDFrame
from .pipeline_version import PIPELINE_VERSION
from .surface_kalman import PoseKalmanFilter

PLAN_VERSION = 4
POSE_AVAILABLE = {"initialized", "observed_candidate", "predicted"}


def load_reference(path, roles, *, frame_id=0, time_s=0.0, calibration_version="demo"):
    with np.load(path, allow_pickle=False) as saved:
        initial = RGBDFrame(
            frame_id,
            saved["rgb"],
            saved["depth"].astype(np.float32),
            saved["intrinsics"],
            1.0,
            np.eye(4),
            time_s,
            time_s,
            calibration_version,
        )
        masks = {role: saved[role].astype(bool) for role in roles}
    if any(mask.shape != initial.depth.shape for mask in masks.values()):
        raise ValueError("Demo reference masks differ from its depth grid")
    return initial, masks


def compile_demo(dataset, episode, document, tracking_directory: Path, robot, camera_name):
    model = validate_demo(dataset, document, robot, camera_name)
    inputs = json.loads((tracking_directory / "input.json").read_text())
    status = json.loads((tracking_directory / "status.json").read_text())
    if status["state"] != "complete":
        raise ValueError("Tracking must complete before applying this demo")
    reason = tracking_stale_reason(inputs, document)
    if reason:
        raise ValueError(f"{reason}; rebuild tracking before applying this demo")
    # One visible reference frame makes the demo->run object coordinates
    # reproducible. Later initialization would require another saved reference.
    roles = {key.reference for key in document.keyframes} - {"world"}
    if any(status["reference_frames"].get(role) != document.reference_frame for role in roles):
        raise ValueError(
            "Choose an object reference frame where every required object is visible, then track again"
        )
    if not (tracking_directory / "reference.npz").exists():
        raise ValueError("Track this demo again to save its object reference")
    load_reference(tracking_directory / "reference.npz", [obj.id for obj in document.objects])
    from .demo_preview import demo_stages

    references = {}
    for stage in demo_stages(document):
        if stage["reference"] == "world":
            continue
        packet = json.loads((tracking_directory / "frames" / f"{stage['start']:06d}.json").read_text())
        evidence = packet["objects"][stage["reference"]]
        if evidence["status"] not in POSE_AVAILABLE or evidence["pose"] is None:
            raise ValueError(
                f"Range starting at frame {stage['start']}: {stage['reference']} has no usable pose"
            )
        references[stage["start"]] = evidence
    return compile_actions(
        dataset,
        episode,
        document,
        robot,
        camera_name,
        model,
        references,
        {
            "tracking_method": "surface",
            "settings": inputs["settings"],
            "depth_source": inputs["depth_source"],
        },
    )


def validate_demo(dataset, document, robot, camera_name):
    if not document.keyframes:
        raise ValueError("Mark at least one keyframe before applying the demo")
    if dataset.fps != DEMO_FPS:
        raise ValueError(
            f"This demo was recorded at {dataset.fps} fps; FLASH replays demos at {DEMO_FPS} fps. "
            f"Record it again at {DEMO_FPS} fps."
        )
    if dataset.meta.info.robot_geometry != robot.geometry.to_dict():
        raise ValueError("Demo and selected robot geometry differ; use the robot that recorded this demo")
    model = robot.cartesian_model()
    if dataset.meta.info.robot_cartesian != model.description():
        raise ValueError("Demo is missing matching robot joint units. Record a new demo with this setup.")
    if document.camera != f"observation.images.{camera_name}":
        raise ValueError("The selected camera differs from the demo camera")
    return model


def compile_actions(dataset, episode, document, robot, camera_name, model, references, tracking):
    """Compile fixed stage-entry coordinates supplied by the selected tracker."""
    base_from_camera = np.asarray(robot.geometry.to_dict()["cameras"][camera_name]["T_base_cam"])
    first, _ = dataset.episode_rows(episode)
    state_names = dataset.meta.features["observation.state"]["names"]
    action_names = dataset.meta.features["action"]["names"]
    keys = []
    previous = None
    reference = np.eye(4)
    reference_frame = None
    reference_status = None
    for key in document.keyframes:
        row = dataset[first + key.frame]
        state = dict(zip(state_names, row["observation.state"].tolist(), strict=True))
        action = dict(zip(action_names, row["action"].tolist(), strict=True))
        tool = model.forward(state)
        if previous is None or key.frame != previous.frame + 1 or key.reference != previous.reference:
            # Same ranges as the editor: contiguous frames with one reference.
            # Re-express the whole demonstrated motion in its entry frame.
            # A held object moving with the tool must not cancel out the lift.
            reference_frame = key.frame
            reference, reference_status = np.eye(4), "world"
            if key.reference != "world":
                evidence = references[key.frame]
                reference = base_from_camera @ transform(evidence["pose"])
                reference_status = evidence["status"]
        gripper = float(action[model.gripper])
        gripper_observed = float(state[model.gripper])
        if not np.isfinite([gripper, gripper_observed]).all():
            raise ValueError("Keyframe gripper action is nonfinite")
        entry_demo_speed = None
        if previous is not None and key.frame > previous.frame + 1:
            # A marked rest frame followed by pre-grasp supplies the actual
            # recorded approach speed, even though the intervening images are
            # not themselves keyframes.
            positions = []
            for frame_index in range(previous.frame, key.frame + 1):
                recorded = dataset[first + frame_index]["observation.state"]
                recorded_state = dict(zip(state_names, recorded.tolist(), strict=True))
                positions.append(model.forward(recorded_state)[:3, 3])
            path_m = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
            entry_demo_speed = path_m * dataset.fps / (key.frame - previous.frame)
        keys.append(
            {
                "frame": key.frame,
                "reference": key.reference,
                "reference_frame": reference_frame,
                "reference_status": reference_status,
                **(
                    {"reference_key": references[reference_frame]["reference_key"]}
                    if key.reference != "world" and "reference_key" in references[reference_frame]
                    else {}
                ),
                "label": key.label,
                "reference_from_tool": (np.linalg.inv(reference) @ tool).tolist(),
                "demo_base_from_reference": reference.tolist(),
                "demo_tool": tool.tolist(),
                "state": state,
                "gripper": gripper,
                "gripper_observed": gripper_observed,
                "entry_demo_speed_m_s": entry_demo_speed,
            }
        )
        previous = key
    return {
        "version": PLAN_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "document": document.model_dump(mode="json"),
        "robot_geometry": robot.geometry.to_dict(),
        "robot_cartesian": model.description(),
        "base_from_camera": base_from_camera.tolist(),
        "keyframes": keys,
        **tracking,
    }


class DemoRunTracker:
    """Use the existing frame session, primed by the demo's exact first observation."""

    def __init__(self, plan, reference_path, mask_source, **session_kwargs):
        self.plan = plan
        self.session = LiveSurfaceSession(plan["settings"], mask_source, **session_kwargs)
        self.engine = self.session.engine
        self.mask_source = mask_source
        self.reference_path = reference_path
        self.started = False
        self.demo_reference_frame = None
        self.live_accepted_roles = set()
        self.method = LIVE_METHOD

    def step(self, frame, *, measured_masks=None):
        measured_masks = measured_masks or self.measure_masks(frame)
        hints = self._initial_pose_hints(frame, measured_masks[1])
        for role, hint in hints.items():
            track = self.engine.candidates[LIVE_METHOD][role]
            # The demo and live scene are separate observations. The demo's
            # motion prior must not pull this first live fit back to its old
            # camera position. Keep the surface; reset only pose prediction.
            track.pose = hint.camera_from_reference.copy()
            track.base_from_camera = frame.base_from_camera.copy()
            track.kalman = None
        result = self.session.step(
            frame,
            measured_masks=measured_masks,
            pose_hints=hints,
        )
        for role in hints:
            track = self.engine.candidates[LIVE_METHOD][role]
            if track.accepted_frame == frame.frame_id and track.kalman is None:
                track.kalman = PoseKalmanFilter(
                    track.pose, track.reference.mean(0), frame.source_time_s, track.config.uncertainty
                )
        for role, track in self.engine.candidates[LIVE_METHOD].items():
            if track.accepted_frame == frame.frame_id:
                self.live_accepted_roles.add(role)
        return result

    def _initial_pose_hints(self, frame, masks):
        """Use each measured live mask to start its first demo-to-scene fit.

        This is a starting pose only. The shared surface check must still
        accept the fitted pose before the executor can use it.
        """
        hints = {}
        depth = frame.depth.astype(np.float32) * frame.depth_m_per_unit
        for role, track in self.engine.candidates[LIVE_METHOD].items():
            if role in self.live_accepted_roles or track.reference is None:
                continue
            valid = masks[role] & np.isfinite(depth) & (depth > 0)
            y, x = np.nonzero(valid)
            if len(x) < 3:
                continue
            z = depth[y, x]
            intrinsics = frame.intrinsics
            measured = np.column_stack(
                (
                    (x - intrinsics[0, 2]) * z / intrinsics[0, 0],
                    (y - intrinsics[1, 2]) * z / intrinsics[1, 1],
                    z,
                )
            )
            pose = np.eye(4)
            pose[:3, 3] = np.median(measured, axis=0) - np.median(track.reference, axis=0)
            hints[role] = PoseHint(
                pose,
                "demo_live_mask_center",
                frame.source_time_s,
                frame.source_time_s,
                track.reference_frame,
            )
        return hints

    def measure_masks(self, frame):
        if not self.started:
            initial, masks = load_reference(
                self.reference_path,
                self.engine.sessions,
                frame_id=frame.frame_id - 1,
                time_s=frame.source_time_s - 1,
                calibration_version=frame.calibration_version,
            )
            # Initialize SAM's memory with the same demo image, not the first
            # live image or click coordinates from a different camera view.
            self.mask_source.masks(initial)
            self.session.step(initial, measured_masks=(initial.frame_id, masks, 0.0))
            self.demo_reference_frame = initial.frame_id
            # Transfer the object's measured surface and appearance, not the
            # old scene's depth. Only a live accepted view may later veto a
            # live pose or become the last accepted image-match reference.
            for track in self.engine.candidates[LIVE_METHOD].values():
                track.accepted_frame = None
                track.accepted_pose = None
                track.accepted_observation = None
                track.accepted_intrinsics = None
            self.started = True
        return self.session.measure_masks(frame)

    def close(self):
        self.session.close()


@dataclass(frozen=True)
class PlannedDemoRange:
    """A chunk of a range and its single-consumer continuation.

    Only the planning thread advances ``remaining_actions``. Keeping the same
    iterator across refills preserves the IK seed and the approach progress.
    """

    actions: tuple[TimedAction, ...]
    next_index: int
    target: np.ndarray
    evidence: dict | None
    entry_speed_m_s: float
    seed_deg: np.ndarray
    demo_path_m: float
    demo_duration_s: float
    reference_pose: np.ndarray
    start_index: int
    entry_ticks: int
    remaining_actions: Iterator[TimedAction]

    def take(self, count):
        """Compute the next chunk, without restarting IK or the entry move."""
        return replace(self, actions=tuple(islice(self.remaining_actions, count)))


def _robot_action(model, joints_deg, gripper):
    """Convert the robot's IK degrees to its ordinary action units."""
    values = np.asarray(joints_deg, dtype=float)
    if values.shape != (len(model.joint_names),) or not np.isfinite(values).all():
        raise ValueError("Robot IK did not produce finite joints")
    if not np.isfinite(gripper):
        raise ValueError("Demo gripper action is nonfinite")
    return dict(zip(model.joint_names, values * model.units_per_degree, strict=True)) | {
        model.gripper: float(gripper)
    }


def _solve_robot_ik(model, seed_deg, target, gripper):
    seed = _robot_action(model, seed_deg, gripper)
    solved = model.inverse(seed, target)
    return np.asarray([solved[name] for name in model.joint_names]) / model.units_per_degree


def reference_available(plan, first, observed, *, now):
    if first["reference"] == "world":
        return True
    if not observed or observed.get("pose") is None:
        return False
    if plan.get("tracking_method") == "mose3":
        return (
            observed.get("status") in {"depth_supported", "metric_prediction"}
            and observed.get("reference_key") == first["reference_key"]
            and observed.get("diagnostics", {}).get("action_eligible") is True
            and (now is None or 0 <= now - observed.get("source_time_s", -float("inf")) <= 1.0)
        )
    return observed.get("status") in POSE_AVAILABLE


def _reference_for_range(plan, first, observations, now):
    role = first["reference"]
    if role == "world":
        return np.eye(4), None
    observed = observations.get(role)
    if not reference_available(plan, first, observed, now=now):
        raise ValueError(f"{role} needs a pose before this range")
    reference = np.asarray(plan["base_from_camera"]) @ transform(observed["pose"])
    evidence = {
        "reference": role,
        "reference_frame": first["reference_frame"],
        "status": observed["status"],
        "reference_key": observed.get("reference_key"),
        "tracking_method": plan.get("tracking_method", "surface"),
        "source_time_s": observed.get("source_time_s"),
        "source_frame_id": observed.get("source_frame_id"),
        "available_time_s": observed.get("available_time_s"),
        "base_from_reference": reference.tolist(),
    }
    return reference, evidence


class PreparedDemoPlan:
    """Own a fixed demo's validated geometry for repeated live planning.

    Object observations remain live inputs. Stored tool poses and path lengths
    do not change during a run, so validate and convert them only at preparation.
    A private copy keeps later edits to the input document out of queued work.
    """

    def __init__(self, plan):
        self.data = deepcopy(plan)
        keys = self.data["keyframes"]
        self.reference_tools = tuple(transform(key["reference_from_tool"]) for key in keys)
        self.demo_positions = np.asarray(
            [transform(key["demo_tool"])[:3, 3] if "demo_tool" in key else [np.nan] * 3 for key in keys]
        )
        self.path_steps = np.linalg.norm(np.diff(self.demo_positions, axis=0), axis=1)
        self.range_ends = [len(keys)] * len(keys)
        for i in range(len(keys) - 2, -1, -1):
            self.range_ends[i] = (
                self.range_ends[i + 1]
                if keys[i]["reference_frame"] == keys[i + 1]["reference_frame"]
                else i + 1
            )

    def path_length(self, start, end, reference):
        length = float(self.path_steps[start : end - 1].sum())
        if np.isnan(length) or np.isnan(self.demo_positions[start]).any():
            # Older/minimal plans omit demo_tool: preserve their path measured
            # from the current reference, including plans with mixed entries.
            positions = np.asarray(
                [
                    transform(reference @ self.reference_tools[i])[:3, 3]
                    if np.isnan(self.demo_positions[i]).any()
                    else self.demo_positions[i]
                    for i in range(start, end)
                ]
            )
            length = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
        return length


def plan_demo_range(
    plan,
    model,
    index,
    state,
    observations,
    now,
    *,
    fps=DEMO_FPS,
    max_actions=None,
    include_entry=True,
    entry_gripper=None,
):
    """Solve only the requested prefix; keep the rest as a lazy continuation.

    The robot owns IK and joint units. The editor supplies only the recorded
    tool path, the latest reference pose, and the recorded gripper actions.
    Omitting ``max_actions`` materializes the complete range for offline callers.
    Live execution prepares a PreparedDemoPlan once and advances the continuation
    in its planning thread. Plain dictionaries remain supported for offline use.
    """
    prepared = plan if isinstance(plan, PreparedDemoPlan) else PreparedDemoPlan(plan)
    plan = prepared.data
    keys = plan["keyframes"]
    first = keys[index]
    end = prepared.range_ends[index]
    range_keys = keys[index:end]
    reference, evidence = _reference_for_range(plan, first, observations, now)
    if evidence is not None:
        evidence["planned_at_s"] = now
    first_target = reference @ prepared.reference_tools[index]
    seed = model.degrees(state)
    period = 1.0 / fps
    path_m = prepared.path_length(index, end, reference)
    duration_s = (range_keys[-1]["frame"] - first["frame"]) * period
    speed = first.get("entry_demo_speed_m_s") or (path_m / duration_s if duration_s and path_m else 0.04)
    # Join a newly acquired range at the demo's measured approach speed.
    start_tool = model.forward(state)
    entry_distance = float(np.linalg.norm(first_target[:3, 3] - start_tool[:3, 3]))
    entry_ticks = max(1, int(np.ceil(entry_distance / speed * fps)))

    def actions():
        joints = _solve_robot_ik(model, seed.copy(), first_target, float(first["gripper"]))
        # Preserve the initial solution's existing refinement, but finish it
        # before emitting the approach. Both the approach endpoint and first
        # demo sample must use this same final configuration.
        joints = _solve_robot_ik(model, joints, first_target, float(first["gripper"]))
        tick = 0
        if include_entry:
            # Contact blocks the measured jaws before the closing target.
            # Keep the last command across stages so that contact does not
            # become an instruction to release. Initial entry uses readback.
            first_gripper = float(state[model.gripper] if entry_gripper is None else entry_gripper)
            yield TimedAction(tick, _robot_action(model, seed, first_gripper), f"entry:{first['frame']}")
            tick += 1
            for step in range(1, entry_ticks + 1):
                ratio = step / entry_ticks
                action = _robot_action(
                    model,
                    seed + ratio * (joints - seed),
                    first_gripper + ratio * (float(first["gripper"]) - first_gripper),
                )
                yield TimedAction(tick, action, f"entry:{first['frame']}")
                tick += 1
        for i, key in enumerate(range_keys, start=index):
            target = reference @ prepared.reference_tools[i]
            # The approach already ends at the first solved configuration.
            # Solving that same pose again can move an approximate IK result
            # further in one tick, creating a jump at the demo boundary.
            if i != index:
                joints = _solve_robot_ik(model, joints, target, float(key["gripper"]))
            yield TimedAction(
                tick,
                _robot_action(model, joints, float(key["gripper"])),
                f"demo:{key['frame']}",
                interval_complete=key is range_keys[-1],
                tool_target=tuple(tuple(float(value) for value in row) for row in target),
            )
            tick += 1

    return PlannedDemoRange(
        (),
        end,
        reference @ prepared.reference_tools[end - 1],
        evidence,
        speed,
        seed,
        path_m,
        duration_s,
        reference,
        index,
        entry_ticks + 1 if include_entry else 0,
        actions(),
    ).take(max_actions)

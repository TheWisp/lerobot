"""Small keyframe executor: shared tracked poses -> robot-owned FK/IK -> actions.

A consecutive range stores measured tool poses relative to its selected object
at range entry (or World), plus the recorded motion of the reference itself.
The live reference can update the unissued command queue. There is no new
matcher, confidence estimator, attachment inference or recovery search here.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import groupby, islice
from pathlib import Path

import numpy as np

from lerobot.robots.geometry import camera_to_bases

from .demo_document import DEMO_FPS, resolve_stage_arms, tracking_stale_reason
from .execution import TimedAction
from .experimental_surface_session import PoseHint
from .geometry import interpolate, stage_tool_targets, transform
from .live_surface_session import LIVE_METHOD, LiveSurfaceSession
from .observations import RGBDFrame
from .pipeline_version import PIPELINE_VERSION
from .surface_kalman import PoseKalmanFilter

PLAN_VERSION = 8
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


def compile_demo(
    dataset, episode, document, tracking_directory: Path, robot, camera_name, *, closed_loop=False
):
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
    from .demo_preview import demo_stages

    stages = [stage for stage in demo_stages(document) if stage["reference"] != "world"]
    roles = {stage["reference"] for stage in stages}
    if any(status["reference_frames"].get(role) != document.reference_frame for role in roles):
        raise ValueError(
            "Choose an object reference frame where every required object is visible, then track again"
        )
    if not (tracking_directory / "reference.npz").exists():
        raise ValueError("Track this demo again to save its object reference")
    load_reference(tracking_directory / "reference.npz", [obj.id for obj in document.objects])
    references = {}
    demo_poses = {}
    for frame, simultaneous in groupby(stages, key=lambda stage: stage["start"]):
        group = list(simultaneous)
        end = group[0]["end"] if closed_loop else frame
        for sample in range(frame, end + 1):
            packet = json.loads((tracking_directory / "frames" / f"{sample:06d}.json").read_text())
            poses = demo_poses[str(sample)] = {}
            for stage in group:
                role = stage["reference"]
                evidence = packet["objects"].get(role)
                if evidence and evidence["status"] in POSE_AVAILABLE and evidence["pose"] is not None:
                    poses[role] = evidence["pose"]
                    if sample == frame:
                        references[frame, role] = evidence
                elif sample == frame:
                    raise ValueError(f"Range starting at frame {frame}: {role} has no usable pose")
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
            "closed_loop": closed_loop,
            "demo_poses": demo_poses,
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
    resolve_stage_arms(document, sorted(model.description().get("arms", {})))
    return model


def gripper_values(model, action):
    """Keep the scalar format of existing single-tool plans."""
    values = [float(action[name]) for name in model.gripper_names]
    return values[0] if len(values) == 1 else values


def tool_steps(positions):
    """Both arms share a clock. Use the furthest moving tool at each step."""
    lengths = np.linalg.norm(np.diff(positions, axis=0), axis=-1)
    return lengths if lengths.ndim == 1 else lengths.max(axis=1)


def _samples(document, names, references):
    """Emit exactly one sample per selected frame, even with overlapping lanes."""
    from .demo_ranges import demo_windows

    object_names = {obj.id: obj.name for obj in document.objects}
    for window in demo_windows(document):
        stages = list(window.stages(object_names))
        anchors = {}
        for stage in stages:
            role = stage["reference"]
            if role == "world":
                continue
            identity = (window.start, role)
            # Single-object callers may still supply one pose per entry frame.
            if identity in references:
                evidence = references[identity]
            elif len(stages) == 1 and window.start in references:
                evidence = references[window.start]
            else:
                raise ValueError(f"Missing {role} reference at frame {window.start}")
            anchors[role] = {
                "reference": role,
                "reference_frame": window.start,
                "arms": stage["arms"],
                "demo_camera_from_reference": transform(evidence["pose"]).tolist(),
                "reference_status": evidence["status"],
                **({"reference_key": evidence["reference_key"]} if "reference_key" in evidence else {}),
            }
        targets = window.targets(names) if window.coordinated else None
        for frame in range(window.start, window.end + 1):
            extra = (
                {"anchors": anchors, "lanes": targets[frame - window.start]} if targets is not None else {}
            )
            yield frame, stages[0], anchors.get(stages[0]["reference"], {}), extra


def compile_actions(dataset, episode, document, robot, camera_name, model, references, tracking):
    """Compile fixed stage-entry coordinates supplied by the selected tracker."""
    base_from_camera = camera_to_bases(robot.geometry.to_dict(), camera_name)
    camera_from_base = np.linalg.inv(base_from_camera)
    # World stays fixed in the workspace. For a stationary rig choose its axes
    # to coincide with the scene camera at recording time.
    camera_from_world = np.eye(4)
    # Read the recorded joint columns directly. Fetching each whole row would
    # also decode the scene, depth, stereo and wrist images during every edit.
    first, length = dataset.episode_rows(episode)
    joints = dataset.hf_dataset.select_columns(["observation.state", "action"])[first : first + length]
    state_names = dataset.meta.features["observation.state"]["names"]
    action_names = dataset.meta.features["action"]["names"]
    keys = []
    previous = None
    names = sorted(model.description().get("arms", {}))
    labels = {key.frame: key.label for key in document.keyframes if key.label}
    for frame, stage, focus, extra in _samples(document, names, references):
        state = dict(zip(state_names, joints["observation.state"][frame].tolist(), strict=True))
        action = dict(zip(action_names, joints["action"][frame].tolist(), strict=True))
        tool = camera_from_base @ model.forward(state)
        reference = np.asarray(focus.get("demo_camera_from_reference", camera_from_world))
        gripper = gripper_values(model, action)
        gripper_observed = gripper_values(model, state)
        if not np.isfinite([gripper, gripper_observed]).all():
            raise ValueError("Keyframe gripper action is nonfinite")
        entry_demo_speed = None
        if previous is not None and frame > previous + 1:
            # A marked rest frame followed by pre-grasp supplies the actual
            # recorded approach speed, even though the intervening images are
            # not themselves keyframes.
            positions = []
            for frame_index in range(previous, frame + 1):
                recorded = joints["observation.state"][frame_index]
                recorded_state = dict(zip(state_names, recorded.tolist(), strict=True))
                positions.append((camera_from_base @ model.forward(recorded_state))[..., :3, 3])
            path_m = float(tool_steps(positions).sum())
            entry_demo_speed = path_m * dataset.fps / (frame - previous)
        keys.append(
            {
                "frame": frame,
                "reference": stage["reference"],
                "arms": stage["arms"],
                "reference_frame": stage["start"],
                "reference_status": focus.get("reference_status", "world"),
                **({"reference_key": focus["reference_key"]} if "reference_key" in focus else {}),
                **extra,
                "label": labels.get(frame, ""),
                "reference_from_tool": (np.linalg.inv(reference) @ tool).tolist(),
                "demo_camera_from_reference": reference.tolist(),
                "demo_tool": tool.tolist(),
                "state": state,
                "gripper": gripper,
                "gripper_observed": gripper_observed,
                "entry_demo_speed_m_s": entry_demo_speed,
            }
        )
        previous = frame
    return {
        "version": PLAN_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "document": document.model_dump(mode="json"),
        "robot_geometry": robot.geometry.to_dict(),
        "robot_cartesian": model.description(),
        "planning_frame": "camera",
        "camera_from_world": camera_from_world.tolist(),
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

    @property
    def references(self):
        """Object records actually used to solve this revision, including independent arms."""
        if self.evidence is None:
            return {}
        return self.evidence.get("anchors", {self.evidence["reference"]: self.evidence})

    def take(self, count):
        """Compute the next chunk, without restarting IK or the entry move."""
        return replace(self, actions=tuple(islice(self.remaining_actions, count)))


def _robot_action(model, joints_deg, gripper):
    """Convert the robot's IK degrees to its ordinary action units."""
    values = np.asarray(joints_deg, dtype=float)
    if values.shape != (len(model.joint_names),) or not np.isfinite(values).all():
        raise ValueError("Robot IK did not produce finite joints")
    grippers = np.atleast_1d(gripper)
    if not np.isfinite(grippers).all():
        raise ValueError("Demo gripper action is nonfinite")
    return dict(zip(model.joint_names, values * model.units_per_degree, strict=True)) | {
        name: float(value) for name, value in zip(model.gripper_names, grippers, strict=True)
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
        # An updated camera pose cannot extend the lifetime of its underlying measurement.
        measured = observed.get("measurement_time_s", observed.get("source_time_s", -float("inf")))
        return (
            observed.get("status") in {"depth_supported", "metric_prediction"}
            and observed.get("reference_key") == first["reference_key"]
            and observed.get("diagnostics", {}).get("action_eligible") is True
            and (now is None or 0 <= now - measured <= 1.0)
        )
    return observed.get("status") in POSE_AVAILABLE


def required_references(key):
    if "anchors" in key:
        return key["anchors"]
    return {} if key["reference"] == "world" else {key["reference"]: key}


def _contributes(key, role):
    """Only the demo's reference weights control feedback, including at a World endpoint."""
    return "lanes" not in key or any(
        (lane["start"] == role and lane["weight"] < 1) or (lane["end"] == role and lane["weight"] > 0)
        for lane in key["lanes"]
    )


def missing_reference(plan, key, observations, *, now, initial=True):
    if not initial and not plan.get("closed_loop", False):
        return None
    return next(
        (
            role
            for role, anchor in required_references(key).items()
            if (initial or _contributes(key, role))
            and not reference_available(plan, anchor, observations.get(role), now=now)
        ),
        None,
    )


def _lane_targets(key, offsets):
    """Blend two mapped poses of the *same* recorded tool sample, in camera coordinates."""
    demo = np.asarray(key["demo_tool"])
    tools = []
    for lane, tool in zip(key["lanes"], np.reshape(demo, (-1, 4, 4)), strict=True):
        start, end, weight = lane["start"], lane["end"], lane["weight"]
        a = offsets[start] @ tool
        if start == end or weight == 0:
            tools.append(a)
        elif weight == 1:
            tools.append(offsets[end] @ tool)
        else:
            tools.append(interpolate(a, offsets[end] @ tool, weight))
    return np.asarray(tools).reshape(demo.shape)


def _reference_record(plan, first, observed, frame):
    reference = transform(observed["pose"])
    return {
        "reference": first["reference"],
        "demo_frame": frame,
        "reference_frame": first["reference_frame"],
        "arms": first.get("arms"),
        "status": observed["status"],
        "reference_key": observed.get("reference_key"),
        "tracking_method": plan.get("tracking_method", "surface"),
        "source_time_s": observed.get("source_time_s"),
        "source_frame_id": observed.get("source_frame_id"),
        "available_time_s": observed.get("available_time_s"),
        **({"flow": observed["flow"]} if "flow" in observed else {}),
        "camera_from_reference": reference.tolist(),
    }


def _tool_poses(value):
    poses = np.asarray(value)
    if poses.ndim == 3:
        return np.stack([transform(pose) for pose in poses])
    return transform(poses)


def _frozen_target(target):
    if target.ndim == 3:
        return tuple(_frozen_target(pose) for pose in target)
    return tuple(map(tuple, target.tolist()))


class PreparedDemoPlan:
    """Own a fixed demo's validated geometry for repeated live planning.

    Object observations remain live inputs. Stored tool poses and path lengths
    do not change during a run, so validate and convert them only at preparation.
    A private copy keeps later edits to the input document out of queued work.
    """

    def __init__(self, plan):
        self.data = deepcopy(plan)
        if self.data.get("version") != PLAN_VERSION or self.data.get("planning_frame") != "camera":
            raise ValueError("Rebuild the execution plan for camera-frame planning")
        self.base_from_camera = _tool_poses(self.data["base_from_camera"])
        transform(self.data["camera_from_world"])
        keys = self.data["keyframes"]
        # Both trackers provide the recorded object's pose in camera coordinates.
        # Keep gaps explicit so a missing measurement cannot reset a live correction.
        self.demo_poses = {
            int(frame): {role: transform(pose) for role, pose in poses.items()}
            for frame, poses in self.data.get("demo_poses", {}).items()
        }
        self.reference_tools = tuple(_tool_poses(key["reference_from_tool"]) for key in keys)
        # Reject incomplete multi-arm plans before connecting or moving to rest.
        arms = self.data.get("robot_cartesian", {}).get("arms")
        expected_shape = (len(arms), 4, 4) if arms else (4, 4)
        if self.base_from_camera.shape != expected_shape:
            raise ValueError("Expected a camera calibration for each robot base")
        name = self.data["document"]["camera"].removeprefix("observation.images.")
        if not np.array_equal(self.base_from_camera, camera_to_bases(self.data["robot_geometry"], name)):
            raise ValueError("Execution plan does not match the recorded camera calibration")
        self.arm_indices = {}
        for key in keys:
            if "lanes" in key:
                if np.shape(key["demo_tool"]) != expected_shape or len(key["lanes"]) != (
                    len(arms) if arms else 1
                ):
                    raise ValueError("Expected one trajectory per tool")
                roles = {"world", *key["anchors"]}
                for lane in key["lanes"]:
                    if lane["start"] not in roles or lane["end"] not in roles or not 0 <= lane["weight"] <= 1:
                        raise ValueError("Invalid trajectory reference or weight")
                for role, anchor in key["anchors"].items():
                    if role != anchor["reference"] or anchor["reference_frame"] != key["reference_frame"]:
                        raise ValueError("Mismatched trajectory reference")
                    transform(anchor["demo_camera_from_reference"])
        if arms:
            names = sorted(arms)
            for key, tool in zip(keys, self.reference_tools, strict=True):
                if tool.shape != (len(arms), 4, 4) or np.shape(key["gripper"]) != (len(arms),):
                    raise ValueError("Each keyframe needs one pose and gripper command per arm")
                if key["reference"] != "world":
                    selected = key.get("arms")
                    if not selected or selected != [name for name in names if name in selected]:
                        raise ValueError("Object stage needs a valid arm selection")
                    indices = [names.index(name) for name in selected]
                    if self.arm_indices.setdefault(key["reference_frame"], indices) != indices:
                        raise ValueError("Arm selection changed inside a stage")
                    if len(indices) != len(names) and np.shape(key.get("demo_tool")) != expected_shape:
                        raise ValueError("Unselected arms need their recorded workspace poses")
        self.demo_positions = np.asarray(
            [
                _tool_poses(key["demo_tool"])[..., :3, 3]
                if "demo_tool" in key
                else np.full_like(tool[..., :3, 3], np.nan)
                for key, tool in zip(keys, self.reference_tools, strict=True)
            ]
        )
        self.path_steps = tool_steps(self.demo_positions)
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
                    _tool_poses(reference @ self.reference_tools[i])[..., :3, 3]
                    if np.isnan(self.demo_positions[i]).any()
                    else self.demo_positions[i]
                    for i in range(start, end)
                ]
            )
            length = float(tool_steps(positions).sum())
        return length


class DemoStage:
    """Match observations to the demo clock and resolve the next timed tool targets."""

    def __init__(self, prepared, index, observations, now, *, previous=None, dispatched=()):
        self.prepared = prepared
        self.index = index
        self.now = now
        keys = prepared.data["keyframes"]
        key = keys[index]
        self.records = previous.references if previous else {}
        self.updates = {}
        self.missing = missing_reference(prepared.data, key, observations, now=now, initial=previous is None)
        # Keep the entry alignment for this range. World transitions still use each sample's weights.
        if previous is not None and not prepared.data.get("closed_loop", False):
            return
        for role, anchor in required_references(key).items():
            old = self.records.get(role)
            if old and not _contributes(key, role):
                continue
            obs = observations.get(role)
            if not reference_available(prepared.data, anchor, obs, now=now):
                continue
            stamp = obs.get("source_time_s")
            if (
                old
                and stamp is not None
                and old.get("source_time_s") is not None
                and stamp < old["source_time_s"]
            ):
                continue
            # Find the last commanded sample at capture, even if the queue
            # advanced while the measurement was in flight.
            last = len(dispatched) if stamp is None else bisect_right(dispatched, stamp)
            frame = key["reference_frame"]
            if last and keys[last - 1]["reference_frame"] == frame:
                frame = keys[last - 1]["frame"]
            elif not dispatched and previous is None:
                frame = key["frame"]
            if frame in prepared.demo_poses and role not in prepared.demo_poses[frame] and old:
                continue
            if (
                old
                and np.array_equal(obs["pose"], old["camera_from_reference"])
                and (frame not in prepared.demo_poses or old.get("demo_frame") == frame)
            ):
                continue
            self.updates[role] = (obs, frame)

    def targets(self):
        prepared = self.prepared
        plan = prepared.data
        keys = plan["keyframes"]
        first = keys[self.index]
        if self.missing:
            raise ValueError(f"{self.missing} needs a pose before this range")
        records = dict(self.records)
        anchors = required_references(first)
        for role, (obs, frame) in self.updates.items():
            records[role] = _reference_record(plan, anchors[role], obs, frame)

        offsets = {"world": np.eye(4)}
        reference = np.asarray(plan["camera_from_world"])
        for role, record in records.items():
            live = np.asarray(record["camera_from_reference"])
            entry = np.asarray(anchors[role].get("demo_camera_from_reference", np.eye(4)))
            recorded = prepared.demo_poses.get(record["demo_frame"], {}).get(role, entry)
            # Express every upcoming tool sample relative to the object at
            # capture time. A push advances by the demonstrated increment.
            offsets[role] = live @ np.linalg.inv(recorded)
            if role == first["reference"]:
                reference = offsets[role] @ entry

        evidence = None
        if records:
            evidence = {**records[first["reference"]], "planned_at_s": self.now}
            if "anchors" in first:
                evidence["anchors"] = records

        selected = prepared.arm_indices.get(first["reference_frame"])

        def target(i):
            if "lanes" in keys[i]:
                return prepared.base_from_camera @ _lane_targets(keys[i], offsets)
            return stage_tool_targets(
                prepared.base_from_camera,
                reference,
                prepared.reference_tools[i],
                keys[i].get("demo_tool"),
                selected,
            )

        return target, reference, evidence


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
    stage=None,
    pending=(),
):
    """Resolve a demo stage, then plan the requested prefix of its timed targets."""
    prepared = plan if isinstance(plan, PreparedDemoPlan) else PreparedDemoPlan(plan)
    stage = stage or DemoStage(prepared, index, observations, now)
    desired, reference, evidence = stage.targets()
    keys = prepared.data["keyframes"]
    end = prepared.range_ends[index]
    path_m = prepared.path_length(index, end, reference)
    # Smooth a replacement before IK, pairing only unsent targets for the same
    # demo frame. The last overlapping frame reaches the new trajectory exactly.
    overlap = {a.interval: a.tool_target for a in pending if a.tool_target is not None}
    weights = {frame: step / len(overlap) for step, frame in enumerate(overlap, 1)}
    if len(overlap) > 1 and evidence is not None:
        evidence["new_target_weights"] = weights

    def target(i):
        new = desired(i)
        interval = f"demo:{keys[i]['frame']}"
        weight = weights.get(interval, 1.0)
        if weight == 1.0:
            return new
        old = np.asarray(overlap[interval]).reshape(-1, 4, 4)
        tools = zip(old, new.reshape(-1, 4, 4), strict=True)
        return np.asarray([interpolate(a, b, weight) for a, b in tools]).reshape(new.shape)

    actions, seed, speed, duration_s, entry_ticks = _plan_targets(
        model,
        state,
        keys[index:end],
        index,
        target,
        path_m,
        fps=fps,
        include_entry=include_entry,
        entry_gripper=entry_gripper,
    )
    return PlannedDemoRange(
        (),
        end,
        target(end - 1),
        evidence,
        speed,
        seed,
        path_m,
        duration_s,
        reference,
        index,
        entry_ticks,
        actions,
    ).take(max_actions)


def _plan_targets(model, state, range_keys, index, ik_target, path_m, *, fps, include_entry, entry_gripper):
    """One clock and robot IK for any sequence of tool targets and gripper actions."""
    first = range_keys[0]
    first_target = ik_target(index)
    seed = model.degrees(state)
    period = 1.0 / fps
    duration_s = (range_keys[-1]["frame"] - first["frame"]) * period
    speed = first.get("entry_demo_speed_m_s") or (path_m / duration_s if duration_s and path_m else 0.04)
    # Join a newly acquired range at the demo's measured approach speed.
    start_tool = model.forward(state)
    entry_distance = float(np.linalg.norm((first_target - start_tool)[..., :3, 3], axis=-1).max())
    entry_ticks = max(1, int(np.ceil(entry_distance / speed * fps)))

    def actions():
        joints = _solve_robot_ik(model, seed.copy(), first_target, first["gripper"])
        # Preserve the initial solution's existing refinement, but finish it
        # before emitting the approach. Both the approach endpoint and first
        # demo sample must use this same final configuration.
        joints = _solve_robot_ik(model, joints, first_target, first["gripper"])
        tick = 0
        if include_entry:
            # Contact blocks the measured jaws before the closing target.
            # Keep the last command across stages so that contact does not
            # become an instruction to release. Initial entry uses readback.
            first_gripper = np.asarray(
                gripper_values(model, state) if entry_gripper is None else entry_gripper
            )
            yield TimedAction(tick, _robot_action(model, seed, first_gripper), f"entry:{first['frame']}")
            tick += 1
            for step in range(1, entry_ticks + 1):
                ratio = step / entry_ticks
                action = _robot_action(
                    model,
                    seed + ratio * (joints - seed),
                    first_gripper + ratio * (first["gripper"] - first_gripper),
                )
                yield TimedAction(tick, action, f"entry:{first['frame']}")
                tick += 1
        for i, key in enumerate(range_keys, start=index):
            target = first_target if i == index else ik_target(i)
            # The approach already ends at the first solved configuration.
            # Solving that same pose again can move an approximate IK result
            # further in one tick, creating a jump at the demo boundary.
            if i != index:
                joints = _solve_robot_ik(model, joints, target, key["gripper"])
            yield TimedAction(
                tick,
                _robot_action(model, joints, key["gripper"]),
                f"demo:{key['frame']}",
                interval_complete=key is range_keys[-1],
                tool_target=_frozen_target(target),
            )
            tick += 1

    return actions(), seed, speed, duration_s, entry_ticks + 1 if include_entry else 0

"""Persistent demo identities, stage motion and the shared robot executor.

Objects are initialized in the author's visible reference image, then carried
through occluded stages. Measured depth grounds the initial coordinates; current
RGB-D fits and metric model predictions retain distinct evidence labels.
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .appearance import Sam3MaskSource
from .demo_execution import compile_actions, required_references, validate_demo
from .demo_preview import demo_stages
from .mose3_recorded_depth import RECORDED_DEPTH_VERSION
from .mose3_recording import (
    MASK_VERSION,
    RECORDING_VERSION,
    SAMPLE_VERSION,
    RecordedRange,
    Recording,
    reference_bundle,
)
from .mose3_session import MODEL_REVISION
from .pipeline_version import MOSE3_PIPELINE_VERSION
from .tracking_graph import tracking_graph

# Independent of recorded surface results and the execution plan schema.
MOSE3_EXECUTION_VERSION = 10


def execution_protocol():
    return {
        "version": MOSE3_EXECUTION_VERSION,
        "model_revision": MODEL_REVISION,
        "depth_protocol": RECORDED_DEPTH_VERSION,
        "recording": RECORDING_VERSION,
        "masks": MASK_VERSION,
        "sampling": SAMPLE_VERSION,
    }


def compile_mose3_demo(
    dataset, episode, document, robot, camera_name, directory, settings, depth_source, *, closed_loop=False
):
    model = validate_demo(dataset, document, robot, camera_name)
    directory = Path(directory)
    references, stages = {}, []
    digest = None
    relative = "references/author.npz"
    for index, stage in enumerate(demo_stages(document)):
        if stage["reference"] == "world":
            continue
        if document.reference_frame > stage["start"]:
            raise ValueError("Choose an object reference image before the first object-relative stage")
        if digest is None:
            digest = reference_bundle(dataset, episode, document, directory / relative, depth_source)
        context = {
            "execution_protocol": execution_protocol(),
            "document_revision": document.revision,
            "stage_index": index,
            "stage": stage,
            "camera": document.camera,
            "reference_frame": document.reference_frame,
            "reference_candidates": [document.reference_frame],
            "entry_frame": stage["start"],
            "action_eligible": False,
            "bundle_sha256": digest,
        }
        key = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
        context["reference_key"] = key
        stages.append({"bundle": relative, "context": context})
        references[stage["start"], stage["reference"]] = {
            "pose": np.eye(4),
            "status": "pending_mose3",
            "reference_key": key,
        }
    return compile_actions(
        dataset,
        episode,
        document,
        robot,
        camera_name,
        model,
        references,
        {
            "tracking_method": "mose3",
            "recording": {
                "root": str(dataset.root),
                "episode": episode,
                "length": dataset.episode_rows(episode)[1],
            },
            "closed_loop": closed_loop,
            "pipeline_version": MOSE3_PIPELINE_VERSION,
            "tracking_protocol": execution_protocol(),
            "settings": settings,
            "depth_source": depth_source,
            "stages": stages,
            "demo_motion_resolved": False,
        },
    )


def validate_references(plan, directory):
    if plan.get("tracking_protocol") != execution_protocol():
        raise ValueError("MoSE3 execution code changed; prepare the demo again")
    expected = {a["reference_key"] for k in plan["keyframes"] for a in required_references(k).values()}
    actual = {s["context"]["reference_key"] for s in plan["stages"]}
    if actual != expected:
        raise ValueError("MoSE3 stage references do not match the prepared actions")
    bundles = {s["bundle"]: s["context"]["bundle_sha256"] for s in plan["stages"]}
    for bundle, digest in bundles.items():
        path = Path(directory) / bundle
        if not path.is_relative_to(Path(directory)) or ".." in path.parts:
            raise ValueError("Invalid MoSE3 reference path")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("MoSE3 stage reference changed; prepare the demo again")


class MoSE3RunTracker:
    method = "mose3"

    def __init__(
        self,
        plan,
        directory,
        mask_source,
        model,
        current_keyframe,
        *,
        prepare_bundle=None,
        allow_native=False,
    ):
        validate_references(plan, directory)
        self.plan, self.directory, self.mask_source, self.model = plan, Path(directory), mask_source, model
        self.current_keyframe = current_keyframe
        if prepare_bundle is None and plan["depth_source"] != "sensor":
            raise ValueError("Recorded MoSE3 references require the selected live depth provider")
        self.prepare_bundle = prepare_bundle or (lambda path: path)
        from .tracking_graph import pose_mode_from_options

        mode = pose_mode_from_options(plan)
        if mode == "native" and not allow_native:
            raise ValueError("MoSE3 only has no robot-scale pose; choose robot scale or RGB-D fit")
        self.graph = tracking_graph("mose3", pose_mode=mode)
        self.sessions = {}
        self.input_debug = None
        options = plan.get("tracking_options", {})
        self.strategy = "visible_memory" if options.get("retain_visible_frame", False) else "recent"
        self.window_images = options.get("mose3_window_images", 4)

    def reset_live(self):
        """Start independent SAM and MoSE3 tracks without repeating demo preparation."""
        self.mask_source.reset_tracking(clear_clicks=True)
        for session in self.sessions.values():
            session.reset_live()

    def set_context_strategy(self, strategy):
        self.strategy = strategy
        self.plan.setdefault("tracking_options", {})["retain_visible_frame"] = strategy == "visible_memory"
        for session in self.sessions.values():
            session.set_context_strategy(strategy)

    @property
    def session(self):
        key = self.current_keyframe()
        return self.sessions.get(key["reference"]) if key else None

    def _select_stage_object(self, stage):
        previous = self.mask_source
        previous.reset_tracking(clear_clicks=True)
        selected_object = next(
            obj
            for obj in self.plan["document"]["objects"]
            if obj["id"] == stage["context"]["stage"]["reference"]
        )
        self.mask_source = Sam3MaskSource(
            {"object": stage["context"]["stage"]["name"]},
            camera_id=self.plan["document"]["camera"],
            resolution=previous.resolution,
            adapter_factory=previous.adapter_factory,
            detection_correction=previous.detection_correction,
            click_sequence_start=previous.next_click_sequence,
            seed_points_by_role=(
                {"object": selected_object["point"]} if selected_object["point"] is not None else {}
            ),
        )

    def _stage_session(self, stage, reference_mask):
        from .mose3_demo_session import MoSE3DemoSession

        self._select_stage_object(stage)
        session = None
        try:
            session = MoSE3DemoSession(
                self.plan["settings"],
                self.mask_source,
                self.model,
                self.directory / stage["bundle"],
                stage["context"],
                graph=self.graph,
                prepare_bundle=self.prepare_bundle,
                context_strategy=self.strategy,
                window_images=self.window_images,
                reference_mask=reference_mask,
            )
            if (
                self.graph.needs("reference_geometry")
                and int(session.depth_valid.sum()) < session.config.registration_min_inliers
            ):
                raise ValueError("Not enough measured depth on the demo object")
            return session
        except ValueError as exc:
            if session:
                session.close()
            context = stage["context"]
            reason = str(exc).removesuffix(" Camera remains live.").rstrip(".")
            raise ValueError(
                f"Stage {context['stage_index'] + 1}, frame {context['reference_frame']}: {reason}. "
                "Choose an initial object reference where the object is visible with depth."
            ) from exc

    def validate_demo_images(self, *, progress=None, prepare_full=False):
        """Resolve recorded motion before constructing the motor execution plan."""
        import torch

        from .demo_document import DemoDocument, atomic_json
        from .tracking_graph import pose_mode_from_options

        recording = Recording(
            **self.plan["recording"],
            document=DemoDocument.model_validate(self.plan["document"]),
            settings=self.plan["settings"],
            mode=pose_mode_from_options(self.plan),
            depth_source=self.plan["depth_source"],
        )
        demo_poses = self.plan["demo_poses"] = {}
        with torch.inference_mode():
            for stage in self.plan["stages"]:
                context = stage["context"]
                role = context["stage"]["reference"]
                name = context["stage"]["name"]
                start = context["entry_frame"]
                span = RecordedRange(role, start, context["stage"]["end"])
                saved = recording.read(span)
                if not (prepare_full or self.plan["closed_loop"]) and saved is None:
                    span = RecordedRange(role, start, start)
                    saved = recording.read(span)
                total = span.end - span.start + 1
                if saved is not None:
                    message = f"Loading saved demo · {name} · {total} frames"
                elif self.graph.needs("metric_motion"):
                    message = f"Preparing demo · {name} · 0/{total} frames"
                else:
                    message = f"Preparing demo reference · {name}"
                print(message, flush=True)
                if progress:
                    progress(message)
                masks = recording.read_masks(span) if saved is None else None
                if role not in self.sessions:
                    self.sessions[role] = self._stage_session(stage, recording.mask(saved or masks))
                elif saved is None and masks is None and self.graph.needs("current_mask"):
                    # A revisited stage starts a fresh SAM sequence at the author frame.
                    self._select_stage_object(stage)
                    self.sessions[role].mask_source = self.mask_source
                    self.mask_source.masks(self.sessions[role].demo)
                session = self.sessions[role]
                from .live_surface_io import image_snapshot

                atomic_json(
                    self.directory / f"mose3-reference-{context['stage_index']:04d}.json",
                    {
                        "snapshot": image_snapshot(session.demo),
                        "landmarks": session.context["landmarks"],
                        "bounds_xyxy": session.context["bounds_xyxy"],
                        "reference_frame": session.demo.frame_id,
                    },
                )
                if not self.graph.needs("metric_motion"):
                    continue

                last_log = 0

                def report(done, name=name, total=total):
                    nonlocal last_log
                    message = f"Preparing demo · {name} · {done}/{total} frames"
                    progress(message)
                    # Publish every batch to the UI, but only log each tenth of the range.
                    if done * 10 // total > last_log:
                        last_log = done * 10 // total
                        print(message, flush=True)

                track = saved or recording.track(session, span, report if progress else None, masks=masks)
                end = span.end if self.plan["closed_loop"] else start
                for frame_id in range(start, end + 1):
                    poses = demo_poses.setdefault(str(frame_id), {})
                    motion = track["frames"][frame_id - start]["motion"]
                    if frame_id == start:
                        if motion is None:
                            raise ValueError(f"MoSE3 could not resolve {name} at demo frame {start}")
                        stage["demo_motion"] = motion
                    if motion is not None:
                        poses[role] = motion["pose"]
                pose_data = stage["demo_motion"]["pose"]
                reference_from_camera = np.linalg.inv(pose_data)
                update = {
                    "demo_camera_from_reference": pose_data,
                    "reference_status": "depth_supported"
                    if stage["demo_motion"]["source"] == "external_depth"
                    else "metric_prediction",
                }
                for key in self.plan["keyframes"]:
                    anchor = key.get("anchors", {}).get(role)
                    if anchor and anchor["reference_key"] == context["reference_key"]:
                        anchor.update(update)
                    if key.get("reference_key") == context["reference_key"]:
                        key.update(update)
                        key["reference_from_tool"] = (reference_from_camera @ key["demo_tool"]).tolist()
        self.plan["demo_motion_resolved"] = self.graph.needs("metric_motion")
        atomic_json(self.directory / "plan.json", self.plan)
        previous = self.mask_source
        previous.reset_tracking(clear_clicks=True)
        objects = {o["id"]: o for o in self.plan["document"]["objects"]}
        self.mask_source = Sam3MaskSource(
            {role: objects[role]["name"] for role in self.sessions},
            camera_id=self.plan["document"]["camera"],
            resolution=previous.resolution,
            adapter_factory=previous.adapter_factory,
            detection_correction=previous.detection_correction,
            click_sequence_start=previous.next_click_sequence,
        )

    def measure_masks(self, frame):
        from .live_surface_session import measure_frame_masks

        if not self.graph.needs("current_mask") and all(s.initialized for s in self.sessions.values()):
            return frame.frame_id, {}, 0.0
        return measure_frame_masks(self.mask_source, frame, self.mask_source.prompts)

    def _memories(self):
        # Snapshot before any object observes this frame. A late initial match
        # has a different query image and must keep a separate history.
        memories = {}
        for session in self.sessions.values():
            if session.context_images.memory is not None:
                memories.setdefault(session.live_reference_frame, []).append(session.context_images.memory)
        return memories

    @property
    def rgb_ready(self):
        return bool(self.sessions) and all(s.rgb_ready for s in self.sessions.values())

    def infer_rgb(self, frame):
        memories, predictions = self._memories(), {}
        # Every object sees this same full capture, even if the older images
        # differ. Keep distinct query histories and share the new image only.
        image = next(iter(self.sessions.values())).current_image(frame)
        return {
            role: session.infer_rgb(
                frame,
                predictions=predictions,
                memories=memories.get(session.live_reference_frame),
                image=image,
            )
            for role, session in self.sessions.items()
        }

    def step(self, frame, *, measured_masks=None, rgb_prediction=None, flow_points=None):
        if measured_masks is None:
            measured_masks = self.measure_masks(frame)
        started = time.perf_counter()
        mask_id, masks, mask_ms = measured_masks
        row = {
            "frame": frame.frame_id,
            "time_s": frame.source_time_s,
            "objects": {},
            "tracking_method": "mose3",
            "pipeline_version": MOSE3_PIPELINE_VERSION,
        }
        current = self.current_keyframe()
        display = current
        if display is None or display["reference"] == "world":
            display = next((key for key in self.plan["keyframes"] if key["reference"] != "world"), None)
        row["mose3_by_object"] = {}
        memories = self._memories() if rgb_prediction is None else {}
        predictions = {} if rgb_prediction is None and len(self.sessions) > 1 else None
        current_depth = None
        if self.graph.needs("rigid_fit") and len(self.sessions) > 1:
            current_depth = next(iter(self.sessions.values())).current_depth(frame)
        for role, session in self.sessions.items():
            active = required_references(current).get(role) if current else None
            displayed = display is not None and display["reference"] == role
            session.input_debug = self.input_debug if displayed else None
            if displayed and self.input_debug is not None:
                self.input_debug.stage_index = next(
                    s["context"]["stage_index"]
                    for s in self.plan["stages"]
                    if s["context"]["reference_key"] == display["reference_key"]
                )
            result, _, _ = session.step(
                frame,
                measured_masks=(mask_id, {"object": masks[role]} if role in masks else {}, 0.0),
                predictions=predictions,
                memories=memories.get(session.live_reference_frame),
                rgb_prediction=rgb_prediction[role] if rgb_prediction is not None else None,
                current_depth=current_depth,
                flow_points=flow_points,
                flow_role=role,
            )
            obj = result["objects"]["object"]
            # Geometry, support gates and occlusion fallback are shared with
            # camera preview. Execution adds only stage identity and eligibility.
            obj["reference_key"] = (
                active["reference_key"]
                if active
                else next(
                    s["context"]["reference_key"]
                    for s in self.plan["stages"]
                    if s["context"]["stage"]["reference"] == role
                )
            )
            obj["diagnostics"]["action_eligible"] = (
                obj["status"] in {"depth_supported", "metric_prediction"} and obj["pose"] is not None
            )
            row["objects"][role] = obj
            if "mose3" in result:
                row["mose3_by_object"][role] = result["mose3"]
            if displayed and "mose3" in result:
                row["mose3"] = result["mose3"]
                active_stage = next(
                    s["context"]
                    for s in self.plan["stages"]
                    if s["context"]["reference_key"] == display["reference_key"]
                )
                row["demo_preview"] = {
                    **result["demo_preview"],
                    "stage_index": active_stage["stage_index"],
                    "stage": active_stage["stage"],
                }
        row["execution_ready"] = bool(self.sessions) and all(
            s.metric_reference is not None for s in self.sessions.values()
        )
        row["mask_ms"] = mask_ms
        row["processing_ms"] = mask_ms + (time.perf_counter() - started) * 1000
        return row, {}, masks

    def save_identities(self, directory):
        """Persist both pixel identities and original RGB-D captures for replay."""
        for role, session in self.sessions.items():
            if not session.initialized:
                raise ValueError(f"{role} has not matched the live scene yet")
            frame = session.live_reference_capture
            np.savez_compressed(
                Path(directory) / f"mose3-identity-{role}.npz",
                demo_rgb=session.demo.rgb,
                demo_depth=session.demo.metric_depth(),
                demo_mask=session.reference.region_mask,
                demo_intrinsics=session.demo.intrinsics,
                live_rgb=frame.rgb,
                live_depth=frame.metric_depth(),
                live_mask=session.live_reference_mask,
                live_intrinsics=frame.intrinsics,
                demo_query=session.queries.cpu().numpy(),
                live_query=session.model_query.cpu().numpy(),
                mapping_valid=session.mapping_valid.cpu().numpy(),
                landmark_indices=session.reference.landmark_indices,
                live_frame=frame.frame_id,
                **(session.initial_evidence or {}),
            )

    def close(self):
        for session in self.sessions.values():
            session.close()
        self.sessions.clear()

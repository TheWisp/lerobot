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
from .demo_tracking import DemoFrames
from .mose3_recorded_depth import RECORDED_DEPTH_VERSION, save_recorded_bundle
from .mose3_session import MODEL_REVISION
from .mose3_window import LiveWindow
from .pipeline_version import MOSE3_PIPELINE_VERSION
from .tracking_graph import tracking_graph

# Independent of recorded surface results and the execution plan schema.
MOSE3_EXECUTION_VERSION = 8


def execution_protocol():
    return {
        "version": MOSE3_EXECUTION_VERSION,
        "model_revision": MODEL_REVISION,
        "depth_protocol": RECORDED_DEPTH_VERSION,
    }


def compile_mose3_demo(dataset, episode, document, robot, camera_name, directory, settings, depth_source):
    model = validate_demo(dataset, document, robot, camera_name)
    directory = Path(directory)
    references, stages = {}, []
    for index, stage in enumerate(demo_stages(document)):
        if stage["reference"] == "world":
            continue
        if document.reference_frame > stage["start"]:
            raise ValueError("Choose an object reference image before the first object-relative stage")
        # Recorded preparation can use eight views. Keep the author's visible
        # image and chronological context through the entry, including occlusion.
        frame_ids = np.unique(np.linspace(document.reference_frame, stage["start"], 8).astype(int))
        frames = [
            next(iter(DemoFrames(dataset, episode, document.model_copy(update={"reference_frame": int(i)}))))
            for i in frame_ids
        ]
        recorded = DemoFrames(dataset, episode, document)
        recorded.require_depth_source(depth_source)
        frame = frames[0]
        if depth_source == "sensor" and not np.any(
            np.isfinite(frame.metric_depth()) & (frame.metric_depth() > 0)
        ):
            raise ValueError(f"Stage {index + 1} has no recorded depth")
        relative = f"references/{index:04d}.npz"
        bundle = directory / relative
        bundle.parent.mkdir(parents=True, exist_ok=True)
        save_recorded_bundle(bundle, frame_ids, frames, recorded.stereo_geometry)
        digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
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
    for stage in plan["stages"]:
        path = Path(directory) / stage["bundle"]
        if not path.is_relative_to(Path(directory)) or ".." in path.parts:
            raise ValueError("Invalid MoSE3 reference path")
        if hashlib.sha256(path.read_bytes()).hexdigest() != stage["context"]["bundle_sha256"]:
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
        self.live_window = LiveWindow()
        self.input_debug = None
        options = plan.get("tracking_options", {})
        self.strategy = "visible_memory" if options.get("retain_visible_frame", False) else "recent"
        self.window_images = options.get("mose3_window_images", 4)
        self.shared_crop = options.get("mose3_shared_crop", True)
        self.depth_crop = plan["depth_source"] == "foundation_stereo" and options.get(
            "foundation_stereo_crop", True
        )

    def reset_live(self):
        """Start independent SAM and MoSE3 tracks without repeating demo preparation."""
        self.mask_source.reset_tracking(clear_clicks=True)
        self.live_window = LiveWindow()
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

    def _stage_session(self, stage):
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

    def validate_demo_images(self):
        """Resolve recorded motion before constructing the motor execution plan."""
        import torch

        from .demo_document import atomic_json
        from .mose3_geometry import measured_motion, pose_disagreement, tracked_pixels
        from .mose3_metric_motion import metric_prediction
        from .mose3_prediction import sample
        from .mose3_window import ImageGrid
        from .observations import RGBDFrame

        with torch.inference_mode():
            for stage in self.plan["stages"]:
                context = stage["context"]
                role = context["stage"]["reference"]
                print(
                    f"Tracking demo {context['stage']['name']} to frame {context['entry_frame']}…", flush=True
                )
                if role not in self.sessions:
                    self.sessions[role] = self._stage_session(stage)
                else:
                    # The worker shares one SAM adapter. Restore this object's
                    # prompt and author-frame seed after another object's stage.
                    self._select_stage_object(stage)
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
                prepared_bundle = self.prepare_bundle(self.directory / stage["bundle"])
                with np.load(prepared_bundle, allow_pickle=False) as stored:
                    images = [
                        session.full_image(session.tensor(rgb).permute(2, 0, 1) / 255)
                        for rgb in stored["rgb"]
                    ]
                    ids = stored["frame_ids"].tolist()
                    entry = RGBDFrame(
                        ids[-1],
                        stored["rgb"][-1],
                        stored["depth"][-1],
                        stored["intrinsics"],
                        1.0,
                        np.eye(4),
                        float(ids[-1]),
                        float(ids[-1]),
                        "demo-preview",
                    )
                grid = ImageGrid(session.demo.rgb.shape[1::-1])
                query = grid.to_model(session.queries)
                valid_depth = session.depth_valid & grid.contains(query)
                with torch.autocast(
                    session.device.type, dtype=torch.bfloat16, enabled=session.device.type == "cuda"
                ):
                    output = self.model(torch.stack(images)[None], query_frame_idx=0)
                predicted_pose, predicted_ok, predicted_count, predicted_error = metric_prediction(
                    output,
                    query,
                    session.xyz,
                    valid_depth,
                    session.k,
                    session.demo.rgb.shape[1::-1],
                    session.config,
                )
                xy, self_error = tracked_pixels(output, query)
                xy = grid.to_camera(xy)
                visibility = sample(output["visibility_logits"][0, -1, ..., None], query)[:, 0] > 0
                measured_pose = torch.eye(4, device=session.device)
                measured_ok = torch.tensor(False, device=session.device)
                measured_count = valid_count = torch.tensor(0, device=session.device)
                measured_error = torch.tensor(float("nan"), device=session.device)
                if self.graph.needs("rigid_fit"):
                    entry_mask = self.mask_source.masks(entry).get(
                        "object", np.zeros(entry.depth.shape, bool)
                    )
                    measured_pose, measured_ok, measured_count, measured_error, valid_count = measured_motion(
                        session.xyz,
                        valid_depth,
                        xy,
                        visibility,
                        session.tensor(entry.metric_depth()),
                        session.tensor(entry_mask),
                        session.k,
                        session.config,
                    )
                difference_m, difference_deg = pose_disagreement(measured_pose, predicted_pose)
                pose = torch.where(measured_ok, measured_pose, predicted_pose)
                values = (
                    torch.stack(
                        (
                            measured_ok.float(),
                            predicted_ok.float(),
                            measured_count.float(),
                            measured_error,
                            predicted_count.float(),
                            predicted_error,
                            valid_count.float(),
                            valid_depth.sum().float(),
                            self_error.nanmedian(),
                            difference_m,
                            difference_deg,
                        )
                    )
                    .cpu()
                    .tolist()
                )
                (
                    measured,
                    predicted,
                    count,
                    error,
                    pred_count,
                    pred_error,
                    support,
                    initial_support,
                    pixel_error,
                    distance,
                    angle,
                ) = values
                if not (measured or predicted):
                    raise ValueError(
                        f"MoSE3 could not resolve {context['stage']['name']} at demo frame {context['entry_frame']}"
                    )
                source = "external_depth" if measured else "metric_prediction"
                stage["demo_motion"] = {
                    "pose": pose.cpu().tolist(),
                    "source": source,
                    "depth_source": self.plan["depth_source"],
                    "input_frame_ids": ids,
                    "inliers": int(count if measured else pred_count),
                    "median_error_m": (error if measured else pred_error),
                    "visible_depth_points": int(support),
                    "initial_metric_support": int(initial_support),
                    "depth_inlier_ratio": count / initial_support if initial_support else 0.0,
                    "reference_reconstruction_error_px": pixel_error,
                    "estimator_disagreement": {
                        "translation_m": distance if measured and predicted else None,
                        "rotation_deg": angle if measured and predicted else None,
                    },
                }
                pose_data = stage["demo_motion"]["pose"]
                reference_from_camera = np.linalg.inv(pose_data)
                update = {
                    "demo_camera_from_reference": pose_data,
                    "reference_status": "depth_supported" if measured else "metric_prediction",
                }
                for key in self.plan["keyframes"]:
                    anchor = key.get("anchors", {}).get(role)
                    if anchor and anchor["reference_key"] == context["reference_key"]:
                        anchor.update(update)
                    if key.get("reference_key") == context["reference_key"]:
                        key.update(update)
                        key["reference_from_tool"] = (reference_from_camera @ key["demo_tool"]).tolist()
                # Release the dense inference result before processing another stage.
                del output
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

    def step(self, frame, *, measured_masks=None, rgb_prediction=None):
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
        if self.rgb_ready and hasattr(getattr(self.model, "base", None), "encoder"):
            if (self.shared_crop or self.depth_crop) and self.graph.needs("rigid_fit"):
                regions = list(masks.values())
                if self.live_window.bounds is None:
                    regions.extend(s.live_reference_mask for s in self.sessions.values())
                self.live_window.update(regions, crop=self.shared_crop)
            for session in self.sessions.values():
                session.context_images.live_window = self.live_window
            for details in row["mose3_by_object"].values():
                details["encoder_cache_hits"] = self.live_window.hits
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

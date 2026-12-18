"""Past-only MoSE3 camera inspection with fixed object-owned query points.

RGB predictions and their native local rotations are display evidence. A separate
RGB-D consensus supplies metric anchors when visible support permits it. This
session does not register a demo, command a robot, or maintain scene groups.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .live_surface_session import measure_frame_masks
from .mose3_context import MoSE3Context
from .mose3_landmarks import LANDMARK_SELECTION_VERSION, select_landmarks
from .pipeline_version import MOSE3_PIPELINE_VERSION
from .registration import unproject_pixels
from .surface_observation import prepare_surface_frame
from .tracking_graph import tracking_graph
from .vision_config import VisionPipelineConfig

MODEL_REVISION = "5280ca2ea4c8cf41ac174645fd3aada430af7f40"
SOURCE_REVISION = "bfd2ab3dbda6b2808473855567137d37cd6413d4"
LIVE_WINDOW_IMAGES = 4
ANCHOR_COUNT = 5  # Display ceiling; selection may keep only one or two distinctive points.
SUPPORT_COUNT = 512
MODEL_LONG_EDGE = 518


def load_model(progress=None, *, accelerate_live=False):
    import torch

    from .live_tracking import supports_mose3_acceleration

    def report(message):
        if progress is not None:
            progress(message)

    report("Importing MoSE3…")
    try:
        from accelerate import init_empty_weights
        from mose3.models.mose3 import MoSE3
    except ImportError as exc:
        raise RuntimeError(
            "MoSE3 and Accelerate must be installed in the tracking environment. "
            "See FLASH's MoSE3 live-camera setup."
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("MoSE3 live tracking requires a CUDA GPU")
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from safetensors.torch import load_file

    def checkpoint_file(name):
        args = {"repo_id": "mose3-tracker/MoSE3", "filename": name, "revision": MODEL_REVISION}
        try:
            return hf_hub_download(**args, local_files_only=True)
        except LocalEntryNotFoundError:
            report(f"Downloading MoSE3 {name}…")
            return hf_hub_download(**args)

    report("Reading MoSE3 checkpoint…")
    config = json.loads(Path(checkpoint_file("config.json")).read_text())
    weights_path = checkpoint_file("model.safetensors")
    report("Preparing MoSE3…")
    # Skip allocating/randomizing 1.54B parameters that the checkpoint replaces.
    # Keep constructor buffers real: upstream uses CPU scalar values during setup.
    with init_empty_weights(include_buffers=False):
        model = MoSE3(
            track_start_layer=config["track_start_layer"], rigidity_emb_dim=config["rigidity_emb_dim"]
        )
    report("Loading MoSE3 weights…")
    model.load_state_dict(load_file(weights_path), strict=True, assign=True)
    report("Moving MoSE3 to GPU…")
    if accelerate_live and supports_mose3_acceleration():
        _prepare_live_inference(model)
    return model.cuda().eval()


def _prepare_live_inference(model):
    """Prepare the model used exclusively under live CUDA BF16 autocast."""
    import torch

    # Transfer these projections directly in the dtype used by autocast.
    # Moving the full FP32 checkpoint first would double peak GPU memory.
    # The pinned model disables autocast in the output heads. Leave those
    # and the normalization layers in their original precision.
    blocks = (
        "base.encoder.",
        "base.decoder.",
        "tracking_blocks.",
        "base.camera_decoder.",
        "base.point_decoder.",
        "base.conf_decoder.",
        "track_decoder.",
        "rigid_decoder.",
    )
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and name.startswith(blocks):
            module.to(device="cuda", dtype=torch.bfloat16, non_blocking=True)
    try:
        from .mose3_rope import install
    except ImportError:
        return
    install(model)


def spaced_indices(points, count):
    """Deterministic coverage, starting at the feature closest to the centre."""
    if not len(points):
        return np.empty(0, dtype=int)
    chosen = [int(np.argmin(np.linalg.norm(points - np.median(points, axis=0), axis=1)))]
    distance = np.full(len(points), np.inf)
    for _ in range(min(count, len(points)) - 1):
        distance = np.minimum(distance, np.linalg.norm(points - points[chosen[-1]], axis=1))
        distance[chosen] = -1
        chosen.append(int(np.argmax(distance)))
    return np.asarray(chosen)


def weighted_motion(source, target, weights):
    """Native rigidity-weighted rigid fit for a small set of displayed anchors."""
    weights = weights / weights.sum()
    a, b = weights @ source, weights @ target
    u, singular, vt = np.linalg.svd((source - a).T @ (weights[:, None] * (target - b)))
    if singular[1] <= max(singular[0] * 1e-4, 1e-12):
        return None
    rotation = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
    return rotation, b - rotation @ a


class MoSE3Session:
    method = "mose3"

    def __init__(
        self,
        settings,
        mask_source,
        model,
        *,
        window_images=LIVE_WINDOW_IMAGES,
        graph=None,
        context_strategy="recent",
    ):
        self.config = VisionPipelineConfig.from_dict(settings["config"])
        self.mask_source = mask_source
        self.model = model
        self.graph = graph or tracking_graph("mose3")
        self.window_images = window_images
        self.context_images = MoSE3Context(window_images, context_strategy)
        self.input_debug = None
        self.recent = self.context_images.recent
        self.reference = None
        self.objects = {}
        self.last_frame_id = None
        self.last_time_s = None
        self.initialization_frame = None

    def measure_masks(self, frame):
        if self.reference is not None and not self.graph.needs("current_mask"):
            return frame.frame_id, {}, 0.0
        return measure_frame_masks(self.mask_source, frame, self.mask_source.prompts)

    def _usable(self, frame, mask):
        depth = frame.metric_depth()
        filters = prepare_surface_frame(depth, asdict(self.config.observation))
        binary = mask.astype(np.uint8)
        _, _, width, height = cv2.boundingRect(binary)
        # A fixed four-pixel inset can erase a Lego stud. Scale only this
        # border exclusion; keep depth reliability and fitting requirements.
        radius = min(self.config.observation.mask_margin_px, min(width, height) // 10)
        interior = cv2.erode(
            binary,
            np.ones((2 * radius + 1,) * 2, np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).astype(bool)
        return interior & filters.reliable & np.isfinite(depth) & (depth > 0)

    def _initialize(self, frame, masks):
        h, w = frame.rgb.shape[:2]
        size = tuple(max(14, round(n * MODEL_LONG_EDGE / max(w, h) / 14) * 14) for n in (w, h))
        self.size = size
        self.original_size = np.asarray([w, h])
        self.scale = self.original_size / size
        gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
        sample_x = np.rint((np.arange(size[0]) + 0.5) * self.scale[0] - 0.5).astype(int)
        sample_y = np.rint((np.arange(size[1]) + 0.5) * self.scale[1] - 0.5).astype(int)
        for role, mask in masks.items():
            usable = self._usable(frame, mask) if self.graph.needs("rigid_fit") else mask
            small = usable[sample_y[:, None], sample_x]
            y, x = np.nonzero(small)
            minimum = self.config.registration_min_inliers if self.graph.needs("rigid_fit") else 1
            if len(x) < minimum:
                continue
            grid = np.column_stack((x, y))
            # Sample at actual model-pixel centres, not at a nearby selected feature.
            candidates = grid[np.linspace(0, len(grid) - 1, min(len(grid), SUPPORT_COUNT), dtype=int)]
            corners = cv2.goodFeaturesToTrack(gray, ANCHOR_COUNT * 10, 0.01, 8, mask=usable.astype(np.uint8))
            if corners is not None:
                candidates = np.concatenate(
                    (np.rint((corners[:, 0] + 0.5) / self.scale - 0.5).astype(int), candidates)
                )
            candidates = np.unique(candidates, axis=0)
            candidates = candidates[((candidates >= 0) & (candidates < size)).all(axis=1)]
            pixels = (candidates + 0.5) * self.scale - 0.5
            ix = np.rint(pixels).astype(int)
            ix = np.clip(ix, 0, self.original_size - 1)
            keep = usable[ix[:, 1], ix[:, 0]]
            candidates, pixels = candidates[keep], pixels[keep]
            if len(pixels) < minimum:
                continue
            xyz = (
                unproject_pixels(frame.depth, frame.intrinsics, pixels, frame.depth_m_per_unit)
                if self.graph.needs("reference_geometry")
                else None
            )
            started = time.perf_counter()
            # Candidate pixels already passed the existing measured-depth checks.
            # Freeze these IDs now; visibility changes must not silently reseed them.
            selection = select_landmarks(frame.rgb, pixels, count=ANCHOR_COUNT, xyz=xyz)
            self.objects[role] = {
                "pixels": candidates,
                "xyz": xyz,
                "reference_mask": mask.copy(),
                "anchors": selection.indices,
                "selection": selection,
                "selection_ms": (time.perf_counter() - started) * 1000,
            }
        if not self.objects:
            return False
        self.reference = {
            "id": frame.frame_id,
            "time_s": frame.source_time_s,
            "rgb": self._image_tensor(frame.rgb),
            "calibration": frame.calibration_version,
            "intrinsics": frame.intrinsics.copy(),
            "frame": frame,
        }
        return True

    def _image_tensor(self, rgb):
        import torch

        resized = cv2.resize(rgb, self.size, interpolation=cv2.INTER_AREA)
        return (
            torch.from_numpy(resized)
            .to(next(self.model.parameters()).device)
            .permute(2, 0, 1)
            .float()
            .div_(255)
        )

    def set_context_strategy(self, strategy):
        self.context_images.set_strategy(strategy)

    def set_graph(self, graph, *, reference_frame_transform=None):
        """Change optional evidence without replacing queries or RGB history."""
        if graph.needs("reference_geometry") and self.reference is not None:
            frame = self.reference["frame"]
            if (
                reference_frame_transform is not None
                and graph.needs("depth")
                and not self.graph.needs("depth")
            ):
                frame = reference_frame_transform(frame)
                self.reference["frame"] = frame
                for obj in self.objects.values():
                    obj.pop("geometry", None)
                    obj["xyz"] = None
            for obj in self.objects.values():
                if obj["xyz"] is None:
                    pixels = (obj["pixels"] + 0.5) * self.scale - 0.5
                    xyz = unproject_pixels(frame.depth, frame.intrinsics, pixels, frame.depth_m_per_unit)
                    indices = np.clip(np.rint(pixels).astype(int), 0, self.original_size - 1)
                    valid = self._usable(frame, obj["reference_mask"])[indices[:, 1], indices[:, 0]]
                    xyz[~valid] = np.nan
                    obj["xyz"] = xyz
        self.graph = graph

    def _reference_tensors(self, obj):
        import torch

        from .mose3_geometry import depth_points

        if "geometry" not in obj:
            frame = self.reference["frame"]
            device = next(self.model.parameters()).device

            def tensor(value):
                return torch.as_tensor(np.array(value, copy=True), dtype=torch.float32, device=device)

            query = tensor(obj["pixels"])
            pixels = (query + 0.5) * tensor(self.scale) - 0.5
            xyz, valid = depth_points(
                tensor(frame.metric_depth()), tensor(obj["reference_mask"]), pixels, tensor(frame.intrinsics)
            )
            obj["geometry"] = xyz, valid, tensor(frame.intrinsics)
            obj["xyz"] = xyz.masked_fill(~valid[:, None], torch.nan).cpu().numpy()
        return obj["geometry"]

    def _metric_pose(self, frame, mask, obj, xy, visible):
        import torch

        from .mose3_geometry import measured_motion

        source, valid, intrinsics = self._reference_tensors(obj)

        def tensor(value):
            if isinstance(value, torch.Tensor):
                return value.to(device=source.device, dtype=torch.float32)
            return torch.as_tensor(np.array(value, copy=True), dtype=torch.float32, device=source.device)

        pose, ok, count, error, accepted = measured_motion(
            source,
            valid,
            tensor(xy),
            tensor(visible).bool(),
            tensor(frame.metric_depth()),
            tensor(mask if mask is not None else np.zeros(frame.depth.shape, bool)),
            intrinsics,
            self.config,
        )
        stats = (
            torch.stack((ok.float(), count.float(), error, accepted.float(), valid.sum().float()))
            .cpu()
            .tolist()
        )
        ok, count, error, accepted, support = stats
        return pose.cpu().numpy() if ok else None, {
            "visible_mask_points": int(accepted),
            "visible_depth_points": int(accepted),
            "support_points": len(xy),
            "initial_metric_support": int(support),
            "inliers": int(count),
            "median_error_m": error if np.isfinite(error) else None,
            "depth_inlier_ratio": count / support if support else 0.0,
        }

    def _object_result(self, frame, mask, role, output, flow_points=None):
        import torch

        from .mose3_geometry import tracked_pixels
        from .mose3_metric_motion import metric_prediction
        from .mose3_prediction import prediction_geometry

        obj = self.objects[role]
        x, y = obj["pixels"].T
        # Only small CPU arrays survive the call; no dense model history is retained.
        visibility_gpu = output["visibility_logits"][0, -1, y, x].float()
        visibility = visibility_gpu.cpu().numpy()
        query = torch.as_tensor(obj["pixels"], device=output["tracks_local"].device, dtype=torch.float32)
        xy_model, reference_error = tracked_pixels(output, query)
        xy_gpu = (xy_model + 0.5) * query.new_tensor(self.scale) - 0.5
        xy = xy_gpu.cpu().numpy()
        if flow_points is not None:
            flow_points[role] = xy[visibility > 0]
        ids = torch.as_tensor(obj["anchors"], device=query.device)
        native_axes, native_valid, native_poses, native_lengths, native_points = prediction_geometry(
            output, query, ids
        )
        native = (
            torch.cat(
                (
                    native_axes.flatten(1),
                    native_poses.flatten(1),
                    native_lengths[:, None],
                    native_valid[:, None].float(),
                ),
                1,
            )
            .cpu()
            .numpy()
        )
        native_points_cpu = native_points.cpu().numpy()
        native_focal = output["track_focal"][0].float().cpu().numpy()
        if not self.graph.needs("rigid_fit"):
            pose, details = (
                None,
                {"support_points": len(xy), "model_visible_points": int((visibility > 0).sum())},
            )
        else:
            pose, details = self._metric_pose(frame, mask, obj, xy_gpu, visibility_gpu > 0)
        metric_source = "visible_rigid_support" if pose is not None else None
        if self.graph.needs("metric_motion"):
            source, valid, intrinsics = self._reference_tensors(obj)
            predicted, predicted_ok, predicted_count, predicted_error = metric_prediction(
                output,
                query,
                source,
                valid,
                intrinsics,
                self.original_size,
                self.config,
            )
            prediction_stats = (
                torch.stack((predicted_ok.float(), predicted_count.float(), predicted_error)).cpu().tolist()
            )
            pred_ok, pred_count, pred_error = prediction_stats
            predicted_cpu = predicted.cpu().numpy() if pred_ok else None
            details["motion_prediction"] = {
                "pose": predicted_cpu.tolist() if pred_ok else None,
                "inliers": int(pred_count),
                "median_error_m": pred_error if np.isfinite(pred_error) else None,
            }
            if pose is not None and pred_ok:
                cosine = np.clip((np.trace(pose[:3, :3] @ predicted_cpu[:3, :3].T) - 1) / 2, -1, 1)
                details["estimator_disagreement"] = {
                    "translation_m": float(np.linalg.norm(pose[:3, 3] - predicted_cpu[:3, 3])),
                    "rotation_deg": float(np.rad2deg(np.arccos(cosine))),
                }
            if pose is None and pred_ok:
                pose, metric_source = predicted_cpu, "metric_prediction"
        lost = (
            self.graph.needs("rigid_fit")
            and pose is None
            and details.get("visible_mask_points", 0) < self.config.registration_min_inliers
        )
        details.update(
            geometry_source="external_depth"
            if metric_source == "visible_rigid_support"
            else metric_source or "rgb_only",
            model_visible_points=int((visibility > 0).sum()),
            model_visible_ratio=float((visibility > 0).mean()),
            reference_reconstruction_error_px=float(reference_error.nanmedian()),
        )
        anchors = []
        for number, index in enumerate(obj["anchors"]):
            axes_xy = None
            if native[number, -1]:
                projected = (native[number, :8].reshape(4, 2) + 0.5) * self.scale - 0.5
                axes_xy = projected.tolist()
            camera_pose = None
            if pose is not None and np.isfinite(obj["xyz"][index]).all():
                camera_pose = pose.copy()
                camera_pose[:3, 3] = pose[:3, :3] @ obj["xyz"][index] + pose[:3, 3]
            anchors.append(
                {
                    "id": f"{role}:{number + 1}",
                    "label": str(number + 1),
                    "xy": xy[index].tolist() if np.isfinite(xy[index]).all() else None,
                    "visible": bool(visibility[index] > 0),
                    "visibility_logit": float(visibility[index]) if np.isfinite(visibility[index]) else None,
                    "memory_checks": {
                        "initial_match_valid": True,
                        "finite_xy": bool(np.isfinite(xy[index]).all()),
                        "inside_image": bool(
                            0 <= xy[index, 0] < frame.rgb.shape[1] and 0 <= xy[index, 1] < frame.rgb.shape[0]
                        ),
                        "confident": bool(np.isfinite(visibility[index]) and visibility[index] > 1.0),
                        "inside_mask": None,
                    },
                    "selection": {
                        "version": LANDMARK_SELECTION_VERSION,
                        "feature_backed": bool(obj["selection"].feature_backed[index]),
                        "distinctive": bool(obj["selection"].distinctive[index]),
                        "strength": float(obj["selection"].strength[index]),
                        "uniqueness": float(obj["selection"].uniqueness[index]),
                    },
                    "axes_xy": axes_xy,
                    "prediction_axes_xy": axes_xy,
                    "prediction_visible": bool(visibility[index] > 0),
                    "prediction_pose": native[number, 8:24].reshape(4, 4).tolist()
                    if native[number, -1]
                    else None,
                    "prediction_axis_length": float(native[number, 24]) if native[number, -1] else None,
                    "camera_pose": camera_pose.tolist() if camera_pose is not None else None,
                    "metric_source": metric_source,
                }
            )
        contours = (
            cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if mask is not None
            else []
        )
        return {
            "name": self.mask_source.prompts[role],
            "pose": pose.tolist() if pose is not None else None,
            "status": "metric_prediction"
            if metric_source == "metric_prediction"
            else "lost"
            if lost
            else "depth_supported"
            if pose is not None
            else "rgb_prediction",
            "reason": "MoSE3 model motion; scale from initial reference depth"
            if metric_source == "metric_prediction"
            else None
            if pose is not None
            else "Object lost; waiting for visible point support"
            if lost
            else "RGB prediction only; insufficient consistent visible depth"
            if self.graph.needs("rigid_fit")
            else "MoSE3 prediction; depth and mask validation disabled",
            "anchors": anchors,
            "surface": [],
            "prediction_surface": native_points_cpu[
                np.isfinite(native_points_cpu).all(1) & (native_points_cpu[:, 2] > 0)
            ].tolist(),
            "prediction_camera": {
                "width": self.size[0],
                "height": self.size[1],
                "intrinsics": [
                    [float(native_focal[0]), 0, self.size[0] / 2 - 0.5],
                    [0, float(native_focal[1]), self.size[1] / 2 - 0.5],
                    [0, 0, 1],
                ],
            },
            "contours": [c[:, 0].tolist() for c in contours],
            "diagnostics": {
                **details,
                "reference_frame": self.reference["id"],
                "landmark_selection_initialization_ms": obj["selection_ms"],
                "action_eligible": False,
            },
        }

    @property
    def rgb_ready(self):
        return self.reference is not None and self.reference["rgb"].is_cuda

    def infer_rgb(self, frame):
        reference = self.reference
        image = self._image_tensor(frame.rgb) if frame.frame_id != reference["id"] else None
        return self.context_images.infer(
            self.model, (reference["id"], reference["rgb"]), frame.frame_id, image
        )

    def step(self, frame, *, measured_masks=None, rgb_prediction=None, flow_points=None):
        import torch

        if self.last_frame_id is not None and (
            frame.frame_id <= self.last_frame_id or frame.source_time_s <= self.last_time_s
        ):
            raise ValueError(
                "MoSE3 requires increasing capture IDs and times; create a new session to reseed"
            )
        measured_masks = measured_masks if measured_masks is not None else self.measure_masks(frame)
        mask_frame, masks, mask_ms = measured_masks
        if mask_frame != frame.frame_id or any(m.shape != frame.depth.shape for m in masks.values()):
            raise ValueError("Masks must come from the same camera frame as the depth")
        self.last_frame_id, self.last_time_s = frame.frame_id, frame.source_time_s
        started = time.perf_counter()
        row = {
            "pipeline_version": MOSE3_PIPELINE_VERSION,
            "frame": frame.frame_id,
            "time_s": frame.source_time_s,
            "mask_ms": mask_ms,
            "objects": {},
            "tracking_method": self.method,
        }
        if self.reference is None and not self._initialize(frame, masks):
            row["objects"] = {
                role: {
                    "name": name,
                    "pose": None,
                    "status": "lost",
                    "anchors": [],
                    "surface": [],
                    "reason": "Selection has too few reliable depth samples; move closer or select a larger region",
                }
                for role, name in self.mask_source.prompts.items()
            }
        else:
            if (
                frame.calibration_version != self.reference["calibration"]
                or frame.rgb.shape[1::-1] != tuple(self.original_size)
                or not np.array_equal(frame.intrinsics, self.reference["intrinsics"])
            ):
                raise ValueError("Camera calibration changed; select the object again")
            prediction = rgb_prediction or self.infer_rgb(frame)
            prediction.check_frame(frame)
            images, ids, output = prediction.images, prediction.frame_ids, prediction.output
            with torch.inference_mode():
                row["objects"] = {
                    role: self._object_result(frame, masks.get(role), role, output, flow_points)
                    for role in self.objects
                }
                if self.input_debug is not None:
                    self.input_debug.capture(
                        images,
                        ids,
                        query_source="live_reference",
                        strategy=self.context_images.strategy,
                        memory_frame_id=self.context_images.diagnostics()["memory_frame_id"],
                        output=output,
                        query_groups=[
                            {"role": role, "query": obj["pixels"], "landmarks": obj["anchors"]}
                            for role, obj in self.objects.items()
                        ],
                    )
                del output, prediction
            # Reuse the displayed-landmark readback; no additional GPU sync.
            anchors = [a for obj in row["objects"].values() for a in obj["anchors"]]
            memory_decision = self.context_images.observe(
                bool(anchors)
                and all(
                    all(a["memory_checks"][k] for k in ("confident", "finite_xy", "inside_image"))
                    for a in anchors
                )
            )
            initializing = self.initialization_frame is None
            if initializing:
                self.initialization_frame = frame.frame_id
            row["mose3"] = {
                **self.context_images.diagnostics(),
                "input_frame_ids": ids,
                "memory_decision": memory_decision,
                "memory_gate": {"visibility_logit_threshold": 1.0, "current_mask_required": False},
                "reference_frame": self.reference["id"],
                "initialization_frame": self.initialization_frame,
                "query_source": "live_reference",
                "window_limit": self.window_images,
                "model_size": self.size,
                "gpu_resident_window": self.reference["rgb"].is_cuda,
                "model_revision": MODEL_REVISION,
                "expected_source_revision": SOURCE_REVISION,
                "native_axes": "RGB model orientation; display-only 2D length",
                "metric_axes": "RGB-D rigid consensus; initial camera axes",
            }
            if initializing:
                row["mose3"]["initial_queries"] = {
                    "objects": {
                        role: {
                            "model_query_xy": obj["pixels"].tolist(),
                            "landmark_indices": obj["anchors"].tolist(),
                        }
                        for role, obj in self.objects.items()
                    },
                    "coordinate_units": "pixels in resized live image",
                }
        row["processing_ms"] = mask_ms + (time.perf_counter() - started) * 1000
        return row, {"frame": frame.frame_id, "objects": {}}, masks

    def close(self):
        self.context_images.clear()
        self.objects.clear()
        self.reference = None

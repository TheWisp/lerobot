"""Cropped demo-to-live initialization, then full-frame live point tracking."""

import time

import cv2
import numpy as np
import torch
import torch.nn.functional as functional

from .live_surface_session import measure_frame_masks
from .mose3_context import MoSE3Context
from .mose3_correspondence import MoSE3Reference
from .mose3_geometry import (
    depth_points,
    measured_motion,
    pose_disagreement,
    rigid_fit as rigid_fit,
    tracked_pixels,
)
from .mose3_prediction import prediction_geometry, sample
from .mose3_session import MODEL_REVISION, SOURCE_REVISION
from .observations import RGBDFrame
from .pipeline_version import MOSE3_PIPELINE_VERSION
from .tracking_graph import tracking_graph
from .vision_config import VisionPipelineConfig

MODEL_SIZE = (518, 294)


class MoSE3DemoSession:
    method = "mose3"

    def __init__(
        self,
        settings,
        mask_source,
        model,
        bundle,
        context,
        progress=None,
        *,
        graph=None,
        prepare_bundle=None,
        context_strategy="recent",
        window_images=4,
        reference_mask=None,
    ):
        self.config = VisionPipelineConfig.from_dict(settings["config"])
        self.mask_source, self.model, self.context = mask_source, model, dict(context)
        self.graph = graph or tracking_graph("mose3")
        self.device = next(model.parameters()).device
        self.context_images = MoSE3Context(
            window_images,
            context_strategy,
            reuse_encoder=self.device.type == "cuda" and hasattr(getattr(model, "base", None), "encoder"),
        )
        self.input_debug = None
        self.recent = self.context_images.recent
        self.prediction_observer = None
        self.raw_bundle = bundle
        self.prepare_bundle = prepare_bundle or (lambda path: path)
        bundle = self.prepare_bundle(bundle) if self.graph.needs("depth") else bundle
        with np.load(bundle, allow_pickle=False) as stored:
            self.depth_source = str(stored.get("depth_source", "sensor"))
            batched = "frame_ids" in stored
            frame_ids = stored["frame_ids"] if batched else [context["reference_frame"]]
            rgbs = stored["rgb"] if batched else stored["rgb"][None]
            depths = stored["depth"] if batched else stored["depth"][None]
            for index, rgb, depth in zip(frame_ids, rgbs, depths, strict=True):
                if int(index) not in context.get("reference_candidates", frame_ids):
                    continue
                if progress:
                    progress(f"Finding {context['stage']['name']} in demo frame {int(index)}…")
                self.depth_key = str(stored["depth_keys"][0]) if "depth_keys" in stored else None
                self.mask_source.reset_tracking()
                self.demo = RGBDFrame(
                    int(index), rgb, depth, stored["intrinsics"], 1.0, np.eye(4), 0.0, 0.0, "demo-preview"
                )
                mask = reference_mask
                if mask is None:
                    masks = self.mask_source.masks(self.demo)
                    mask = masks.get("object", np.zeros(self.demo.depth.shape, bool))
                if np.count_nonzero(mask) >= self.config.registration_min_inliers:
                    self.context["reference_frame"] = int(index)
                    self.context["reference_outside_stage"] = not (
                        context["stage"].get("start", int(index))
                        <= int(index)
                        <= context["stage"].get("end", int(index))
                    )
                    break
            else:
                raise ValueError(
                    "Object not found in this stage or the demo's saved object reference. Camera remains live."
                )
        self.reference = MoSE3Reference.create(context["reference_key"], self.demo.rgb, mask)
        self.context["reference_key"] = self.reference.reference_key
        self.context["landmarks"] = [
            {
                "id": f"{self.reference.reference_key}:{int(i)}",
                "label": str(n + 1),
                "xy": self.reference.query_xy[i].tolist(),
                "visible": True,
            }
            for n, i in enumerate(self.reference.landmark_indices)
        ]
        self.k = self.tensor(self.demo.intrinsics)
        self.queries = self.tensor(self.reference.query_xy)
        self.landmark_ids = torch.as_tensor(self.reference.landmark_indices.copy(), device=self.device)
        self.reset_live()
        self._reference_geometry(mask)
        y, x = np.nonzero(mask)
        self.context["bounds_xyxy"] = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]

    def reset_live(self):
        """Keep the authored demo points, but map them anew in the next live image."""
        self.context_images.clear()
        self.context.pop("live_reference_frame", None)
        self.demo_rgb = self.tensor(self.demo.rgb).permute(2, 0, 1) / 255
        self.model_query = None
        self.last_id = self.last_time = None
        self.live_calibration = None
        self.initialized = False
        self.live_reference_image = None
        self.live_reference_frame = None
        self.live_reference_capture = None
        self.live_reference_mask = None
        self.mapping_valid = None
        self.initial_mapping = None
        self.initial_evidence = None
        self.initial_alignment_checked = False
        self.initial_pose_cpu = None
        self.initial_origin_cpu = None
        self.initial_queries = None
        self.metric_reference = None
        self.motion_prediction = None
        self.reference_pixel_error = None

    def set_context_strategy(self, strategy):
        self.context_images.set_strategy(strategy)

    def set_graph(self, graph, *, reference_frame_transform=None):
        """Keep demo query identity and full-image history when assistance changes."""
        if graph.needs("depth"):
            from dataclasses import replace

            with np.load(self.prepare_bundle(self.raw_bundle), allow_pickle=False) as stored:
                ids = (
                    stored.get("frame_ids", [self.demo.frame_id]).tolist()
                    if "frame_ids" in stored
                    else [self.demo.frame_id]
                )
                depth = (
                    stored["depth"][ids.index(self.demo.frame_id)]
                    if "frame_ids" in stored
                    else stored["depth"]
                )
                self.demo = replace(self.demo, depth=depth)
                self.depth_source = str(stored.get("depth_source", "sensor"))
        self.graph = graph
        self.initial_pose_cpu = self.initial_origin_cpu = None
        self._reference_geometry(self.reference.region_mask)
        if graph.needs("rigid_fit") and self.live_reference_capture is not None:
            # Enabling metric inspection later must ground the *original* live
            # image, with the same selected depth provider, without reseeding IDs.
            frame = self.live_reference_capture
            if reference_frame_transform is not None:
                frame = reference_frame_transform(frame)
            with torch.inference_mode():
                k = self.tensor(frame.intrinsics)
                xy = (self.model_query + 0.5) * self.tensor(
                    np.asarray(frame.rgb.shape[1::-1]) / MODEL_SIZE
                ) - 0.5
                pose, ok, *_ = measured_motion(
                    self.xyz,
                    self.depth_valid & self.mapping_valid,
                    xy,
                    self.mapping_valid,
                    self.tensor(frame.metric_depth()),
                    self.tensor(self.live_reference_mask),
                    k,
                    self.config,
                )
                if bool(ok):
                    self.metric_reference = {
                        "pose": pose,
                        "xyz": self.xyz @ pose[:3, :3].T + pose[:3, 3],
                        "intrinsics": k,
                        "size": frame.rgb.shape[1::-1],
                    }

    def _reference_geometry(self, mask):
        metric_reference = self.graph.needs("reference_geometry")
        if metric_reference:
            self.xyz, self.depth_valid = depth_points(
                self.tensor(self.demo.depth), self.tensor(mask), self.queries, self.k
            )
        else:
            self.xyz = torch.zeros(len(self.queries), 3, device=self.device)
            self.depth_valid = torch.zeros(len(self.queries), dtype=torch.bool, device=self.device)
        # Reference axes use the demo camera basis, which the live rigid fit
        # transforms. Read back only the displayed landmarks once at startup.
        positions = self.xyz[self.landmark_ids]
        if not metric_reference:
            # A reference coordinate basis can be displayed at a pixel without
            # claiming metric position: use rays at unit depth and a pixel length.
            positions = torch.cat(
                (
                    (self.queries[self.landmark_ids] - self.k[:2, 2]) / self.k.diag()[:2],
                    torch.ones(len(self.landmark_ids), 1, device=self.device),
                ),
                1,
            )
        length = 0.025 if metric_reference else 18 / self.k[0, 0]
        offsets = torch.cat(
            (torch.zeros(1, 3, device=self.device), torch.eye(3, device=self.device) * length)
        )
        nodes = positions[:, None] + offsets
        axes = nodes[..., :2] / nodes[..., 2:].clamp_min(1e-6) * self.k.diag()[:2] + self.k[:2, 2]
        reference_geometry = (
            torch.cat((positions, axes.flatten(1), self.depth_valid[self.landmark_ids, None].float()), 1)
            .cpu()
            .numpy()
        )
        for landmark, geometry in zip(self.context["landmarks"], reference_geometry, strict=True):
            pose = np.eye(4)
            pose[:3, 3] = geometry[:3]
            landmark["camera_pose"] = pose.tolist() if geometry[-1] else None
            landmark["axes_xy"] = (
                geometry[3:11].reshape(4, 2).tolist() if geometry[-1] or not metric_reference else None
            )

    def tensor(self, value):
        # Queue transfers in stream order. Read-only camera buffers must
        # be copied before the source can be reused by the capture thread.
        return torch.from_numpy(np.array(value, copy=True)).to(
            device=self.device, dtype=torch.float32, non_blocking=True
        )

    def measure_masks(self, frame):
        if self.initialized and not self.graph.needs("current_mask"):
            return frame.frame_id, {}, 0.0
        return measure_frame_masks(self.mask_source, frame, self.mask_source.prompts)

    def full_image(self, rgb):
        """Resize the entire RGB image on-device, independently of object location."""
        return functional.interpolate(
            rgb[None], size=MODEL_SIZE[::-1], mode="bilinear", align_corners=False, antialias=True
        )[0]

    def _initial_crop(self, rgb, intrinsics, center, extent):
        """Equal extents on the demo calibration grid; crop only at initialization."""
        width, height = MODEL_SIZE
        y, x = torch.meshgrid(
            torch.arange(height, device=self.device), torch.arange(width, device=self.device), indexing="ij"
        )
        origin = self.tensor(center - extent / 2 + 0.5)
        xy = (torch.stack((x, y), -1) + 0.5) * self.tensor(extent / MODEL_SIZE) + origin - 0.5
        native = (xy - self.k[:2, 2]) / self.k.diag()[:2] * intrinsics.diag()[:2] + intrinsics[:2, 2]
        grid = native / native.new_tensor([rgb.shape[2] - 1, rgb.shape[1] - 1]) * 2 - 1
        return functional.grid_sample(rgb[None], grid[None], align_corners=True)[0], origin

    def _initialize_live(self, frame, mask):
        """Transfer fixed demo identities once, independently of RGB-D assistance."""
        y, x = np.nonzero(self.reference.region_mask)
        demo_center = np.array([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2])
        demo_extent = np.array([np.ptp(x) + 1, np.ptp(y) + 1])
        y, x = np.nonzero(mask)
        ratio = self.demo.intrinsics.diagonal()[:2] / frame.intrinsics.diagonal()[:2]
        live_center = (
            np.array([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2]) - frame.intrinsics[:2, 2]
        ) * ratio + self.demo.intrinsics[:2, 2]
        live_extent = np.array([np.ptp(x) + 1, np.ptp(y) + 1]) * ratio
        extent = np.maximum(demo_extent, live_extent) * 1.3
        extent = np.asarray(MODEL_SIZE) * max(np.max(extent / MODEL_SIZE), 64 / min(MODEL_SIZE))
        current_k = self.tensor(frame.intrinsics)
        rgb = self.tensor(frame.rgb).permute(2, 0, 1) / 255
        demo_crop, demo_origin = self._initial_crop(self.demo_rgb, self.k, demo_center, extent)
        live_crop, live_origin = self._initial_crop(rgb, current_k, live_center, extent)
        crop_scale = self.tensor(extent / MODEL_SIZE)
        query = (self.queries + 0.5 - demo_origin) / crop_scale - 0.5
        forward, visibility, initial_output = self.predict([demo_crop, live_crop], query, with_output=True)
        reverse, reverse_visibility = self.predict([live_crop, demo_crop], forward.nan_to_num())
        restored = (reverse + 0.5) * crop_scale + demo_origin - 0.5
        canonical = (forward + 0.5) * crop_scale + live_origin - 0.5
        live_xy = (canonical - self.k[:2, 2]) / self.k.diag()[:2] * current_k.diag()[:2] + current_k[:2, 2]
        valid = torch.isfinite(live_xy).all(1) & (visibility > 0) & (reverse_visibility > 0)
        valid &= torch.linalg.vector_norm(restored - self.queries, dim=1) <= 5
        valid &= (forward >= 0).all(1) & (forward < forward.new_tensor(MODEL_SIZE)).all(1)
        valid &= (live_xy >= 0).all(1) & (live_xy < live_xy.new_tensor(frame.rgb.shape[1::-1])).all(1)
        valid &= sample(self.tensor(mask)[..., None], live_xy.nan_to_num(), mode="nearest")[:, 0] > 0.5
        # One small initialization readback decides whether to hand off. Dense
        # correspondence and full-image query coordinates never leave the GPU.
        counts = torch.cat((valid.sum()[None], valid[self.landmark_ids])).cpu().tolist()
        self.initial_mapping = {
            "frame": frame.frame_id,
            "matched_points": int(counts[0]),
            "support_points": len(self.queries),
            "landmark_valid": [bool(v) for v in counts[1:]],
        }
        if counts[0] < min(self.config.registration_min_inliers, len(self.queries)) or not any(counts[1:]):
            if self.input_debug is not None:
                self.input_debug.capture(
                    [demo_crop, live_crop],
                    [self.context["reference_frame"], frame.frame_id],
                    query_source="recorded_demo",
                    strategy="initialization",
                    memory_frame_id=None,
                )
            return
        self.mapping_valid = valid
        # Preserve the actual initialization output for post-run attribution.
        # This is sampled once; it neither changes tracks nor runs a depth model.
        raw_points = torch.stack([sample(initial_output["tracks_local"][0, i], query) for i in (0, -1)])
        self.initial_evidence = {
            "raw_model_points": raw_points.cpu().numpy(),
            "crop_query": query.cpu().numpy(),
            "crop_origins": torch.stack((demo_origin, live_origin)).cpu().numpy(),
            "crop_scale": crop_scale.cpu().numpy(),
            "model_focal": initial_output["track_focal"][0].float().cpu().numpy(),
            "live_pixels": live_xy.cpu().numpy(),
            "crop_images": torch.stack((demo_crop, live_crop))
            .mul(255)
            .round()
            .clamp(0, 255)
            .to(torch.uint8)
            .cpu()
            .numpy(),
        }
        if self.graph.needs("rigid_fit"):
            # Ground the original live image using the correspondence just
            # established for that image. A later full-frame reconstruction is
            # not a new initialization, and may temporarily be occluded/invalid.
            pose, ok, count, error, _ = measured_motion(
                self.xyz,
                self.depth_valid & valid,
                live_xy.nan_to_num(),
                valid,
                self.tensor(frame.metric_depth()),
                self.tensor(mask),
                current_k,
                self.config,
            )
            self.initial_mapping["geometry"] = {
                "source": "external_depth",
                "inliers": int(count),
                "median_error_m": float(error) if torch.isfinite(error) else None,
            }
            if not bool(ok):
                return
            self.metric_reference = {
                "pose": pose,
                "xyz": self.xyz @ pose[:3, :3].T + pose[:3, 3],
                "intrinsics": current_k,
                "size": frame.rgb.shape[1::-1],
            }
        elif self.graph.needs("metric_motion"):
            from .mose3_metric_motion import metric_crop_prediction

            pose, ok, count, error = metric_crop_prediction(
                initial_output,
                query,
                self.xyz,
                self.depth_valid & valid,
                self.k,
                current_k,
                crop_scale,
                demo_origin,
                live_origin,
                self.config,
            )
            self.initial_mapping["geometry"] = {
                "source": "metric_prediction",
                "inliers": int(count),
                "median_error_m": float(error) if torch.isfinite(error) else None,
            }
            if bool(ok):
                self.metric_reference = {
                    "pose": pose,
                    "xyz": self.xyz @ pose[:3, :3].T + pose[:3, 3],
                    "intrinsics": current_k,
                    "size": frame.rgb.shape[1::-1],
                }
            else:
                return
        live_scale = self.tensor(np.asarray(frame.rgb.shape[1::-1]) / MODEL_SIZE)
        self.model_query = (live_xy.nan_to_num() + 0.5) / live_scale - 0.5
        self.live_reference_image = self.full_image(rgb)
        self.live_reference_frame = frame.frame_id
        self.live_reference_capture = frame
        self.live_reference_mask = mask.copy()
        self.context["live_reference_frame"] = frame.frame_id
        # Persist the transferred queries once in the initial live result. Later
        # results depend on that record instead of copying dense diagnostics.
        transferred = torch.cat((self.queries, self.model_query, valid[:, None]), 1).cpu().numpy()
        self.initial_queries = {
            "demo_query_xy": transferred[:, :2].tolist(),
            "model_query_xy": transferred[:, 2:4].tolist(),
            "valid": transferred[:, 4].astype(bool).tolist(),
            "landmark_indices": self.reference.landmark_indices.tolist(),
            "coordinate_units": "pixels; demo_query_xy in demo image, model_query_xy in resized live image",
        }
        self.initialized = True
        self.demo_rgb = None

    @property
    def rgb_ready(self):
        return self.initialized and self.device.type == "cuda"

    @torch.inference_mode()
    def current_image(self, frame):
        rgb = self.tensor(frame.rgb).permute(2, 0, 1) / 255
        return self.full_image(rgb)

    @torch.inference_mode()
    def current_depth(self, frame):
        # Keep the recorded depth units through upload. Convert once on the
        # device, using the same scale and precision as RGBDFrame.metric_depth.
        return self.tensor(frame.depth) * frame.depth_m_per_unit

    @torch.inference_mode()
    def infer_rgb(self, frame, *, memories=None, predictions=None, image=None):
        if image is None and frame.frame_id != self.live_reference_frame:
            image = self.current_image(frame)
        return self.context_images.infer(
            self.model,
            (self.live_reference_frame, self.live_reference_image),
            frame.frame_id,
            image,
            memories=memories,
            predictions=predictions,
        )

    def predict(self, images, query, *, with_axes=False, with_output=False, output=None):
        # Cropped initialization calls never participate in full-frame sharing.
        if output is None:
            with torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
            ):
                output = self.model(torch.stack(images)[None], query_frame_idx=0)
        visibility = sample(output["visibility_logits"][0, -1, ..., None], query)[:, 0]
        if with_axes:
            xy, self.reference_pixel_error = tracked_pixels(output, query)
            self.motion_prediction = None
            if self.graph.needs("metric_motion") and self.metric_reference is not None:
                from .mose3_metric_motion import metric_prediction

                reference = self.metric_reference
                delta, valid, count, error = metric_prediction(
                    output,
                    query,
                    reference["xyz"],
                    self.mapping_valid & self.depth_valid,
                    reference["intrinsics"],
                    reference["size"],
                    self.config,
                )
                self.motion_prediction = (delta @ reference["pose"], valid, count, error)
            if self.prediction_observer is not None:
                self.prediction_observer(output, query)
            axes, valid, poses, lengths, points = prediction_geometry(
                output, query, self.landmark_ids, query_valid=self.mapping_valid
            )
            # Keep only the two small fields needed by the optional debug view.
            # Capture after the normal geometry readback, without introducing a
            # GPU synchronization between model inference and geometry launches.
            debug_output = {key: output[key] for key in ("tracks_pix_norm", "visibility_logits")}
            return (
                xy,
                visibility,
                axes,
                valid,
                poses,
                lengths,
                points,
                output["track_focal"][0].float(),
                debug_output,
            )
        xy = (
            sample(output["tracks_pix_norm"][0, -1], query) * (np.hypot(*MODEL_SIZE) / 2)
            + query.new_tensor(MODEL_SIZE) / 2
            - 0.5
        )
        return (xy, visibility, output) if with_output else (xy, visibility)

    def step(
        self,
        frame,
        *,
        measured_masks=None,
        predictions=None,
        memories=None,
        rgb_prediction=None,
        current_depth=None,
        flow_points=None,
        flow_role="object",
    ):
        if self.last_id is not None and (
            frame.frame_id <= self.last_id or frame.source_time_s <= self.last_time
        ):
            raise ValueError("Preview frames must increase in capture order")
        self.last_id, self.last_time = frame.frame_id, frame.source_time_s
        mask_id, masks, mask_ms = measured_masks if measured_masks is not None else self.measure_masks(frame)
        mask = masks.get("object")
        if mask_id != frame.frame_id or (mask is not None and mask.shape != frame.depth.shape):
            raise ValueError("Preview masks must match the current RGB-D capture")
        if self.live_calibration is None:
            self.live_calibration = (frame.calibration_version, frame.rgb.shape, frame.intrinsics.copy())
        version, shape, intrinsics = self.live_calibration
        if (
            frame.calibration_version != version
            or frame.rgb.shape != shape
            or not np.array_equal(frame.intrinsics, intrinsics)
        ):
            raise ValueError("Camera calibration changed; restart the preview")
        started = time.perf_counter()
        row = {
            "pipeline_version": MOSE3_PIPELINE_VERSION,
            "frame": frame.frame_id,
            "time_s": frame.source_time_s,
            "mask_ms": mask_ms,
            "tracking_method": "mose3",
            "demo_preview": self.context,
        }
        if not self.initialized and mask is not None and mask.any():
            with torch.inference_mode():
                self._initialize_live(frame, mask)
        if not self.initialized:
            obj = {
                "name": self.context["stage"]["name"],
                "status": "lost",
                "pose": None,
                "anchors": [],
                "surface": [],
                "reason": "Looking for the stage's object"
                if mask is None or not mask.any()
                else "Waiting for a consistent demo-to-live match",
                "diagnostics": {"action_eligible": False, "initial_mapping": self.initial_mapping},
            }
        else:
            with torch.inference_mode():
                current_k = self.tensor(frame.intrinsics)
                live_scale = self.tensor(np.asarray(frame.rgb.shape[1::-1]) / MODEL_SIZE)
                prediction = rgb_prediction or self.infer_rgb(
                    frame, memories=memories, predictions=predictions
                )
                prediction.check_frame(frame)
                images, input_ids, retained_ids = (
                    prediction.images,
                    prediction.frame_ids,
                    prediction.retained_ids,
                )
                (
                    xy_model,
                    visibility,
                    predicted_axes,
                    predicted_axes_valid,
                    predicted_poses,
                    predicted_lengths,
                    predicted_points,
                    predicted_focal,
                    debug_output,
                ) = self.predict(images, self.model_query, with_axes=True, output=prediction.output)
                xy = (xy_model + 0.5) * live_scale - 0.5
                predicted_axes = (predicted_axes + 0.5) * live_scale - 0.5
                finite = torch.isfinite(xy).all(1)
                safe_xy = xy.nan_to_num(nan=-1, posinf=-1, neginf=-1)
                model_visible = finite & (visibility > 0) & self.mapping_valid
                visible = model_visible.clone()
                in_mask = torch.ones_like(visible)
                if self.graph.needs("current_mask"):
                    mask_gpu = self.tensor(mask if mask is not None else np.zeros(frame.rgb.shape[:2], bool))
                    in_mask = sample(mask_gpu[..., None], safe_xy, mode="nearest")[:, 0] > 0.5
                    visible &= in_mask
                # Only transferred landmark identities can be displayed or
                # qualify a live frame for retention. All current checks stay on GPU.
                inside_image = (
                    (xy_model >= 0).all(1)
                    & (xy_model < xy_model.new_tensor(MODEL_SIZE)).all(1)
                    & (xy >= 0).all(1)
                    & (xy < xy.new_tensor(frame.rgb.shape[1::-1])).all(1)
                )
                memory_visible = (
                    (visibility[self.landmark_ids] > 1.0)
                    & torch.isfinite(visibility[self.landmark_ids])
                    & visible[self.landmark_ids]
                    & inside_image[self.landmark_ids]
                )
                mapped_landmarks = self.mapping_valid[self.landmark_ids]
                memory_visible = (memory_visible | ~mapped_landmarks).all() & mapped_landmarks.any()
                fit_pose = torch.eye(4, device=self.device)
                ok, count, error = (
                    fit_pose.new_tensor(False, dtype=torch.bool),
                    fit_pose.new_tensor(0),
                    fit_pose.new_tensor(float("nan")),
                )
                valid_count = fit_pose.new_tensor(0)
                initial_support = self.mapping_valid & self.depth_valid
                if self.graph.needs("rigid_fit"):
                    fit_pose, ok, count, error, valid_count = measured_motion(
                        self.xyz,
                        initial_support,
                        safe_xy,
                        visible,
                        current_depth if current_depth is not None else self.current_depth(frame),
                        mask_gpu,
                        current_k,
                        self.config,
                    )
                prediction_pose, prediction_ok, prediction_count, prediction_error = (
                    self.motion_prediction
                    if self.motion_prediction is not None
                    else (
                        torch.eye(4, device=self.device),
                        ok.new_tensor(False),
                        count.new_tensor(0),
                        error.new_tensor(float("nan")),
                    )
                )
                metric_ok = ok | prediction_ok
                pose = torch.where(ok, fit_pose, prediction_pose)
                disagreement_m, disagreement_deg = pose_disagreement(fit_pose, prediction_pose)
                disagreement_m = disagreement_m.masked_fill(~(ok & prediction_ok), torch.nan)
                disagreement_deg = disagreement_deg.masked_fill(~(ok & prediction_ok), torch.nan)
                ids = self.landmark_ids
                positions = self.xyz[ids] @ pose[:3, :3].T + pose[:3, 3]
                predicted_points = predicted_points.masked_fill(~self.mapping_valid[:, None], torch.nan)
                nodes = torch.cat((positions[:, None], positions[:, None] + pose[:3, :3].T[None] * 0.02), 1)
                axes = (
                    nodes[..., :2] / nodes[..., 2:].clamp_min(1e-6) * current_k.diag()[:2] + current_k[:2, 2]
                )
                # Keep optional visible flow samples in the same GPU readback.
                flow_xy = (
                    xy.masked_fill(~(visible & inside_image)[:, None], torch.nan).flatten()
                    if flow_points is not None
                    else xy.new_empty(0)
                )
                packed = (
                    torch.cat(
                        (
                            safe_xy[ids].flatten(),
                            visible[ids].float(),
                            self.depth_valid[ids].float(),
                            positions.flatten(),
                            axes.flatten(),
                            predicted_axes.nan_to_num().flatten(),
                            predicted_axes_valid.float(),
                            model_visible[ids].float(),
                            visibility[ids],
                            finite[ids].float(),
                            inside_image[ids].float(),
                            in_mask[ids].float(),
                            predicted_poses.flatten(),
                            predicted_lengths,
                            flow_xy,
                            predicted_points.flatten(),
                            predicted_focal,
                            pose.flatten(),
                            prediction_pose.flatten(),
                            torch.stack(
                                (
                                    ok.float(),
                                    count.float(),
                                    error,
                                    visible.sum().float(),
                                    memory_visible.float(),
                                    metric_ok.float(),
                                    prediction_ok.float(),
                                    prediction_count.float(),
                                    prediction_error,
                                    initial_support.sum().float(),
                                    valid_count.float(),
                                    (finite & (visibility > 0) & self.mapping_valid).sum().float(),
                                    self.mapping_valid.sum().float(),
                                    self.reference_pixel_error.masked_fill(
                                        ~self.mapping_valid, torch.nan
                                    ).nanmedian(),
                                    disagreement_m,
                                    disagreement_deg,
                                )
                            ),
                        )
                    )
                    .cpu()
                    .numpy()
                )
                n = len(ids)
                cursor = 0

                def take(size, shape):
                    nonlocal cursor
                    value = packed[cursor : cursor + size].reshape(shape)
                    cursor += size
                    return value

                points = take(n * 2, (n, 2))
                seen = take(n, (n,))
                metric = take(n, (n,))
                positions_cpu = take(n * 3, (n, 3))
                axes_cpu = take(n * 8, (n, 4, 2))
                predicted_axes_cpu = take(n * 8, (n, 4, 2))
                predicted_axes_valid_cpu = take(n, (n,))
                model_visible = take(n, (n,))
                confidence_cpu = take(n, (n,))
                finite_cpu = take(n, (n,))
                inside_cpu = take(n, (n,))
                mask_cpu = take(n, (n,))
                predicted_poses_cpu = take(n * 16, (n, 4, 4))
                predicted_lengths_cpu = take(n, (n,))
                if flow_points is not None:
                    flow_points[flow_role] = take(len(self.queries) * 2, (len(self.queries), 2))
                predicted_points_cpu = take(len(self.queries) * 3, (len(self.queries), 3))
                predicted_focal_cpu = take(2, (2,))
                pose_cpu = take(16, (4, 4))
                prediction_pose_cpu = take(16, (4, 4))
                (
                    fit_ok,
                    count_cpu,
                    error_cpu,
                    visible_cpu,
                    memory_visible_cpu,
                    metric_ok_cpu,
                    prediction_ok_cpu,
                    prediction_count_cpu,
                    prediction_error_cpu,
                    support_cpu,
                    valid_cpu,
                    model_visible_cpu,
                    mapped_cpu,
                    self_error_cpu,
                    disagreement_m_cpu,
                    disagreement_deg_cpu,
                ) = packed[cursor:]
                if (
                    metric_ok_cpu
                    and not self.initial_alignment_checked
                    and frame.frame_id == self.live_reference_frame
                ):
                    observed_xyz, observed_valid = depth_points(
                        self.tensor(frame.metric_depth()),
                        self.tensor(self.live_reference_mask),
                        safe_xy,
                        current_k,
                    )
                    checked = self.depth_valid & self.mapping_valid & observed_valid
                    mapped_xyz = self.xyz @ pose[:3, :3].T + pose[:3, 3]
                    residual = mapped_xyz - observed_xyz
                    values = (
                        torch.stack(
                            (
                                checked.sum(),
                                residual[:, 2].masked_fill(~checked, torch.nan).nanmedian(),
                                torch.linalg.vector_norm(residual, dim=1)
                                .masked_fill(~checked, torch.nan)
                                .nanmedian(),
                            )
                        )
                        .cpu()
                        .tolist()
                    )
                    self.initial_mapping["alignment_check"] = {
                        "kind": "external_depth_disagreement",
                        "points": int(values[0]),
                        "camera_z_median_m": values[1] if np.isfinite(values[1]) else None,
                        "position_median_m": values[2] if np.isfinite(values[2]) else None,
                        "depth_source": self.depth_source,
                        "ground_truth": False,
                    }
                    self.initial_evidence.update(
                        measured_demo_xyz=self.xyz.cpu().numpy(),
                        measured_live_xyz=observed_xyz.cpu().numpy(),
                        checked=checked.cpu().numpy(),
                        first_published_pose=pose_cpu,
                    )
                    self.initial_alignment_checked = True
                if self.input_debug is not None:
                    self.input_debug.capture(
                        images,
                        input_ids,
                        query_source="live_reference",
                        strategy=self.context_images.strategy,
                        memory_frame_id=retained_ids[0] if retained_ids else None,
                        retained_frame_ids=retained_ids,
                        output=debug_output,
                        query_groups=[
                            {
                                "role": "object",
                                "query": self.model_query,
                                "valid": self.mapping_valid,
                                "landmarks": self.landmark_ids,
                            }
                        ],
                    )
                del debug_output
                memory_decision = self.context_images.observe(bool(memory_visible_cpu))
                motion_change = None
                if metric_ok_cpu and self.metric_reference is not None:
                    if self.initial_pose_cpu is None:
                        self.initial_pose_cpu = self.metric_reference["pose"].cpu().numpy()
                        self.initial_origin_cpu = (
                            self.xyz[self.depth_valid & self.mapping_valid].mean(0).cpu().numpy()
                        )
                    initial_pose = self.initial_pose_cpu
                    origin = self.initial_origin_cpu
                    initial_origin = initial_pose[:3, :3] @ origin + initial_pose[:3, 3]
                    current_origin = pose_cpu[:3, :3] @ origin + pose_cpu[:3, 3]
                    cosine = np.clip((np.trace(pose_cpu[:3, :3] @ initial_pose[:3, :3].T) - 1) / 2, -1, 1)
                    motion_change = {
                        "position_m": float(np.linalg.norm(current_origin - initial_origin)),
                        "rotation_deg": float(np.rad2deg(np.arccos(cosine))),
                        "includes_object_motion": True,
                    }
                anchors = []
                for i, definition in enumerate(self.context["landmarks"]):
                    camera_pose = pose_cpu.copy()
                    camera_pose[:3, 3] = positions_cpu[i]
                    grounded = bool(metric_ok_cpu and metric[i] and self.initial_mapping["landmark_valid"][i])
                    anchors.append(
                        {
                            **definition,
                            "xy": points[i].tolist()
                            if 0 <= points[i, 0] < frame.rgb.shape[1]
                            and 0 <= points[i, 1] < frame.rgb.shape[0]
                            else None,
                            "visible": bool(seen[i]),
                            "visibility_logit": float(confidence_cpu[i])
                            if np.isfinite(confidence_cpu[i])
                            else None,
                            "memory_checks": {
                                "initial_match_valid": self.initial_mapping["landmark_valid"][i],
                                "finite_xy": bool(finite_cpu[i]),
                                "inside_image": bool(inside_cpu[i]),
                                "confident": bool(np.isfinite(confidence_cpu[i]) and confidence_cpu[i] > 1.0),
                                "inside_mask": bool(mask_cpu[i])
                                if self.graph.needs("current_mask")
                                else None,
                            },
                            "axes_xy": axes_cpu[i].tolist() if grounded else None,
                            "prediction_axes_xy": predicted_axes_cpu[i].tolist()
                            if predicted_axes_valid_cpu[i] and self.initial_mapping["landmark_valid"][i]
                            else None,
                            "prediction_visible": bool(model_visible[i]),
                            "prediction_pose": predicted_poses_cpu[i].tolist()
                            if predicted_axes_valid_cpu[i] and self.initial_mapping["landmark_valid"][i]
                            else None,
                            "prediction_axis_length": float(predicted_lengths_cpu[i])
                            if predicted_axes_valid_cpu[i] and self.initial_mapping["landmark_valid"][i]
                            else None,
                            "camera_pose": camera_pose.tolist() if grounded else None,
                            "metric_source": ("visible_rigid_support" if fit_ok else "metric_prediction")
                            if grounded
                            else None,
                        }
                    )
                contours = (
                    cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                    if mask is not None
                    else []
                )
                obj = {
                    "name": self.context["stage"]["name"],
                    "pose": pose_cpu.tolist() if metric_ok_cpu else None,
                    "status": "depth_supported"
                    if fit_ok
                    else "metric_prediction"
                    if metric_ok_cpu
                    else "rgb_prediction"
                    if visible_cpu
                    else "lost",
                    "reason": None
                    if fit_ok
                    else "MoSE3 model motion; scale from initial reference depth"
                    if metric_ok_cpu
                    else "No consistent metric match"
                    if visible_cpu
                    else "Looking for matching demo points",
                    "anchors": anchors,
                    "surface": [],
                    "prediction_surface": predicted_points_cpu[
                        np.isfinite(predicted_points_cpu).all(1) & (predicted_points_cpu[:, 2] > 0)
                    ].tolist(),
                    "prediction_camera": {
                        "width": MODEL_SIZE[0],
                        "height": MODEL_SIZE[1],
                        "intrinsics": [
                            [float(predicted_focal_cpu[0]), 0, MODEL_SIZE[0] / 2 - 0.5],
                            [0, float(predicted_focal_cpu[1]), MODEL_SIZE[1] / 2 - 0.5],
                            [0, 0, 1],
                        ],
                    },
                    "contours": [c[:, 0].tolist() for c in contours],
                    "diagnostics": {
                        "action_eligible": False,
                        "inliers": int(count_cpu),
                        "median_error_m": float(error_cpu) if np.isfinite(error_cpu) else None,
                        "round_trip_checked": True,
                        "support_points": len(self.queries),
                        "initial_mapping": self.initial_mapping,
                        "reference_depth_source": self.depth_source,
                        "geometry_source": "external_depth"
                        if fit_ok
                        else "metric_prediction"
                        if metric_ok_cpu
                        else "rgb_only",
                        "initial_metric_support": int(support_cpu),
                        "change_since_initial": motion_change,
                        "visible_depth_points": int(valid_cpu),
                        "model_visible_points": int(model_visible_cpu),
                        "mapped_points": int(mapped_cpu),
                        "model_visible_ratio": float(model_visible_cpu / mapped_cpu) if mapped_cpu else 0.0,
                        "depth_inlier_ratio": float(count_cpu / support_cpu) if support_cpu else 0.0,
                        "reference_reconstruction_error_px": float(self_error_cpu)
                        if np.isfinite(self_error_cpu)
                        else None,
                        "motion_prediction": {
                            "pose": prediction_pose_cpu.tolist() if prediction_ok_cpu else None,
                            "inliers": int(prediction_count_cpu),
                            "median_error_m": float(prediction_error_cpu)
                            if np.isfinite(prediction_error_cpu)
                            else None,
                        },
                        "estimator_disagreement": {
                            "translation_m": float(disagreement_m_cpu)
                            if np.isfinite(disagreement_m_cpu)
                            else None,
                            "rotation_deg": float(disagreement_deg_cpu)
                            if np.isfinite(disagreement_deg_cpu)
                            else None,
                        },
                    },
                }
                row["mose3"] = {
                    **self.context_images.diagnostics(),
                    "input_frame_ids": input_ids,
                    "retained_frame_ids": retained_ids,
                    "memory_decision": memory_decision,
                    "memory_gate": {
                        "visibility_logit_threshold": 1.0,
                        "current_mask_required": self.graph.needs("current_mask"),
                    },
                    "query_source": "live_reference",
                    "reference_frame": self.live_reference_frame,
                    "initialization_frame": self.live_reference_frame,
                    "demo_reference_frame": self.context["reference_frame"],
                    "window_limit": self.context_images.window_images,
                    "model_size": MODEL_SIZE,
                    "image_region": "full_frame",
                    "gpu_resident_window": True,
                    "model_revision": MODEL_REVISION,
                    "expected_source_revision": SOURCE_REVISION,
                }
                if self.initial_queries is not None:
                    row["mose3"]["initial_queries"] = self.initial_queries
                    self.initial_queries = None
        row["objects"] = {"object": obj}
        row["processing_ms"] = mask_ms + (time.perf_counter() - started) * 1000
        return row, {"frame": frame.frame_id, "objects": {}}, masks

    def close(self):
        self.context_images.clear()
        self.metric_reference = self.motion_prediction = None
        self.live_reference_capture = self.live_reference_mask = None
        for name in ("demo_rgb", "live_reference_image", "queries", "model_query", "xyz", "mapping_valid"):
            if hasattr(self, name):
                setattr(self, name, None)

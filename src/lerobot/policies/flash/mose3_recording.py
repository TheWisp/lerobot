"""Cache the existing stage predictions under the recording, independent of the motor plan."""

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from pathlib import Path
from typing import NamedTuple
from zipfile import BadZipFile

import numpy as np

from lerobot.datasets.mask_codec import decode_mask, encode_mask

from .appearance import Sam3MaskSource
from .demo_document import DemoDocument, atomic_json, document_path, episode_source, tracking_selection
from .demo_preview import demo_stages
from .demo_tracking import DemoFrames
from .mose3_context import predict_window
from .mose3_recorded_depth import RECORDED_DEPTH_VERSION, bundle_arrays, depth_cache, save_recorded_bundle
from .mose3_session import MODEL_REVISION, SOURCE_REVISION

# Bump the sample version for changes to inputs, queries or model sampling.
# A fit/display change invalidates only the derived tracks.
MASK_VERSION = 1
SAMPLE_VERSION = 2
RECORDING_VERSION = 3


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def reference_bundle(dataset, episode, document, path, depth_source):
    frames = DemoFrames(dataset, episode, document)
    frames.require_depth_source(depth_source)
    frame = next(iter(frames))
    path.parent.mkdir(parents=True, exist_ok=True)
    save_recorded_bundle(path, [frame.frame_id], [frame], frames.stereo_geometry)
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=6)
def _read(path, key, stat):
    saved = json.loads(path.read_text())
    result = saved["result"]
    if saved["digest"] == _digest([key, result]):
        return result


class RecordedRange(NamedTuple):
    role: str
    start: int
    end: int

    def windows(self, reference):
        """Preserve the execution sampler. Only the final entry prediction is used."""
        if self.start < reference:
            raise ValueError("Choose an object reference image before the first object-relative stage")
        yield np.unique(np.linspace(reference, self.start, 8).astype(int)).tolist()
        for begin in range(self.start + 1, self.end + 1, 7):
            yield [reference, *range(begin, min(begin + 7, self.end + 1))]


@dataclass
class RecordedTrack:
    """Per-range state. Only pixels, depth and dense image predictions are shared."""

    session: object
    source: Sam3MaskSource
    masks: dict | None
    frames: list = field(default_factory=list)
    frame_masks: list = field(default_factory=list)
    samples: Path = field(init=False)

    def observe(self, span, frame, ids, observations, i, depth_key):
        session = self.session
        measured = None
        if session.graph.needs("current_mask"):
            from .mose3_geometry import measured_points

            mask = session.reference.region_mask
            if self.masks is None:
                if not self.frames and self.source.last_frame_id is None:
                    self.source.masks(session.demo)
                current_mask = self.source.masks(frame).get("object")
                if current_mask is None:
                    current_mask = np.zeros_like(mask)
                self.frame_masks.append(encode_mask(current_mask))
            else:
                current_mask = decode_mask(self.masks["frames"][frame.frame_id - span.start], mask.shape)
            xyz, valid = measured_points(
                session.tensor(observations["xy"][i]),
                session.tensor(observations["visible"][i]).bool(),
                session.tensor(frame.metric_depth()),
                session.tensor(current_mask),
                session.k,
            )
            measured = (xyz.cpu(), valid.cpu())
        self.frames.append((ids, observations, i, measured, depth_key))

    def estimates(self):
        # The fit draws random point triples. Preserve the original per-object
        # draw order, retaining only compact point data between windows.
        for ids, observations, i, measured, depth_key in self.frames:
            evidence = _estimate(self.session, ids, observations, i, measured)
            if self.session.depth_source != "sensor":
                evidence["depth_key"] = self.session.depth_key if i == 0 else str(depth_key)
            yield evidence


@dataclass
class Recording:
    root: str
    episode: int
    length: int
    document: DemoDocument
    settings: dict
    mode: str
    depth_source: str
    _frame_features: dict = field(default_factory=dict, init=False, repr=False)

    @property
    def folder(self):
        return document_path(self, self.episode).with_suffix("") / "mose3"

    @cached_property
    def selections(self):
        common = tracking_selection(self.document)
        objects = common.pop("objects")
        config = self.settings["config"]
        selection = [config.get(k) for k in ("sam_resolution", "detection_correction")]
        return {obj["id"]: [common, selection, obj] for obj in objects}

    @cached_property
    def samples(self):
        return {
            role: _digest([SAMPLE_VERSION, MODEL_REVISION, SOURCE_REVISION, *selection])
            for role, selection in self.selections.items()
        }

    def mask_key(self, span):
        # SAM propagates from the reference through this particular range.
        # Even identical frame numbers can have different earlier masks.
        return _digest([MASK_VERSION, self.selections[span.role], span.start, span.end])

    @cached_property
    def fit_keys(self):
        config = self.settings["config"]
        fit = [
            config.get(k)
            for k in ("registration_threshold_m", "registration_trials", "registration_min_inliers")
        ]
        return {
            role: _digest(
                [
                    sample,
                    MASK_VERSION,
                    RECORDING_VERSION,
                    self.mode,
                    self.depth_source,
                    RECORDED_DEPTH_VERSION,
                    fit,
                ]
            )
            for role, sample in self.samples.items()
        }

    def key(self, span):
        return _digest([self.fit_keys[span.role], span.start, span.end])

    @cached_property
    def keys(self):
        ranges = [
            RecordedRange(s["reference"], s["start"], s["end"])
            for s in demo_stages(self.document)
            if s["reference"] != "world"
        ]
        marked = {span.role for span in ranges}
        # Before an object is assigned to a stage, allow playback from the author image.
        # Such a track can only serve a plan that requests exactly this range.
        ranges.extend(
            RecordedRange(role, self.document.reference_frame, self.length - 1)
            for role in self.samples
            if role not in marked
        )
        return {span: self.key(span) for span in ranges}

    @property
    def identity(self):
        return _digest(sorted(self.keys.values()))

    def path(self, span):
        return self.folder / "tracks" / f"{self.key(span)}.json"

    def read(self, span):
        return self._read_range(span, self.path(span), self.key(span))

    def read_masks(self, span):
        key = self.mask_key(span)
        return self._read_range(span, self.folder / "masks" / f"{key}.json", key)

    @staticmethod
    def _read_range(span, path, key):
        try:
            stat = path.stat()
            result = _read(path, key, (stat.st_ino, stat.st_mtime_ns, stat.st_size))
            if result and len(result["frames"]) == span.end - span.start + 1:
                return result
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            pass
        return None

    def display(self, frame):
        objects = {}
        for span in self.keys:
            if not span.start <= frame <= span.end:
                continue
            result = self.read(span)
            if result is None:
                return None
            evidence = result["frames"][frame - span.start]
            objects[span.role] = {"status": evidence["status"], "anchors": evidence["anchors"]}
        if not objects:
            return None
        return {
            "frame": frame,
            "result_id": self.identity,
            "intrinsics": result["intrinsics"],
            "objects": objects,
        }

    def display_depth(self, frame):
        """Use the same cached capture as the fit. Never run inference while playing video."""
        if self.depth_source == "sensor":
            return None
        span = next((s for s in self.keys if s.start <= frame <= s.end), None)
        if span is None or (result := self.read(span)) is None:
            return None
        key = result["frames"][frame - span.start].get("depth_key")
        if key and len(key) == 64 and all(c in "0123456789abcdef" for c in key):
            path = depth_cache() / f"{key}.npy"
            if path.exists():
                return np.load(path, allow_pickle=False)
        return None

    @staticmethod
    def mask(result):
        if result is None:
            return None
        shape = result["shape"]
        bits = np.frombuffer(bytes.fromhex(result["mask"]), dtype=np.uint8)
        return np.unpackbits(bits, count=int(np.prod(shape))).reshape(shape).astype(bool)

    @cached_property
    def frames(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        root = Path(self.root)
        if not root.is_dir():
            raise ValueError("The demo recording is missing")
        dataset = LeRobotDataset(root.name, root=root)
        if episode_source(dataset, self.episode)["identity"] != self.document.source:
            raise ValueError("The demo recording changed. Reopen the demo.")
        return DemoFrames(dataset, self.episode, self.document)

    def mask_source(self, role, adapter_factory, detection_correction, resolution=None):
        obj = next(obj for obj in self.document.objects if obj.id == role)

        def independent(**options):
            from lerobot.overlays.adapters import Sam3TrackByDetectionAdapter

            adapter = (adapter_factory or Sam3TrackByDetectionAdapter)(**options)
            if hasattr(adapter, "independent_track"):
                return adapter.independent_track(self._frame_features)
            return adapter

        return Sam3MaskSource(
            {"object": obj.name},
            camera_id=self.document.camera,
            resolution=resolution,
            adapter_factory=independent,
            detection_correction=detection_correction,
            seed_points_by_role={"object": obj.point} if obj.point else {},
        )

    def track(self, pending, progress):
        """Schedule only frame IDs up front. Keep one window of image data in memory."""
        windows = {}
        for span, track in pending.items():
            session = track.session
            if session.depth_source != self.depth_source:
                raise ValueError("Recorded reference depth does not match the selected depth source")
            query_hash = hashlib.sha256(session.reference.query_xy.tobytes()).hexdigest()
            track.samples = self.folder / "samples" / _digest([self.samples[span.role], query_hash])
            track.samples.mkdir(parents=True, exist_ok=True)
            for ids in span.windows(session.demo.frame_id):
                windows.setdefault(tuple(ids), []).append(span)

        for ids in sorted(windows, key=lambda ids: ids[-1]):
            spans = windows[ids]
            self._window(list(ids), {span: pending[span] for span in spans})
            for span in spans:
                if ids[-1] == span.end:
                    pending[span].source.reset_tracking(clear_clicks=True)
            progress(spans, ids[-1])
        self._frame_features.clear()
        return {span: self._save(span, track) for span, track in pending.items()}

    def _window(self, ids, tracks):
        session = next(iter(tracks.values())).session
        reference = session.demo
        window = [reference, *self.frames.frames_at(ids[1:])]
        depth_keys = [None] * len(window)
        if len(window) > 1 and self.depth_source != "sensor":
            arrays = bundle_arrays(ids[1:], window[1:], self.frames.stereo_geometry)
            prepared = session.prepare_bundle(arrays, in_memory=True)
            if str(prepared["depth_source"]) != self.depth_source:
                raise ValueError("Recorded depth does not match the selected depth source")
            depth_keys[1:] = prepared["depth_keys"]
            window[1:] = [
                replace(f, depth=depth) for f, depth in zip(window[1:], prepared["depth"], strict=True)
            ]
        predictions, observations = {}, {}
        for span, track in tracks.items():
            points = _samples(track.session, window, track.samples / f"{_digest(ids)}.npz", predictions)
            observations[span] = _observations(track.session, points)
        predictions.clear()

        # An entry window uses only its final image. The same images can also
        # be a continuation for another object, which uses every non-reference frame.
        first = 1 if any(span.start < ids[-1] for span in tracks) else len(ids) - 1
        for i in range(first, len(ids)):
            frame = replace(
                window[i],
                rgb=np.ascontiguousarray(window[i].rgb),
                calibration_version=reference.calibration_version,
                source_time_s=float(ids[i]),
                available_time_s=float(ids[i]),
            )
            for span, track in tracks.items():
                entry = ids[-1] == span.start
                if not entry or i == len(ids) - 1:
                    track.observe(
                        span, frame, ids if entry else ids[1:], observations[span], i, depth_keys[i]
                    )

    def _save(self, span, track):
        session = track.session
        mask = session.reference.region_mask
        result = {
            "shape": list(mask.shape),
            "mask": np.packbits(mask).tobytes().hex(),
            "intrinsics": session.demo.intrinsics.tolist(),
            "frames": list(track.estimates()),
        }
        if track.frame_masks:
            # Publish a complete SAM sequence together, including empty masks.
            key = self.mask_key(span)
            saved = {"mask": result["mask"], "shape": result["shape"], "frames": track.frame_masks}
            atomic_json(
                self.folder / "masks" / f"{key}.json", {"digest": _digest([key, saved]), "result": saved}
            )
        atomic_json(self.path(span), {"digest": _digest([self.key(span), result]), "result": result})
        return result


def _samples(session, window, path, predictions):
    """Save the predictions before visibility filtering, axis selection or pose fitting.

    Column j always corresponds to query_xy[j] in reference image pixels, even
    when occluded. xy is in recorded pixels and local is in model camera units.
    The reference rigidity embedding supplies weights for any local rotation.
    """
    import torch

    from .mose3_demo_session import MODEL_SIZE
    from .mose3_geometry import tracked_pixels
    from .mose3_prediction import sample

    try:
        with np.load(path, allow_pickle=False) as stored:
            if (
                str(stored["key"]) == path.parent.name
                and stored["ids"].tolist() == [f.frame_id for f in window]
                and np.array_equal(stored["query_xy"], session.reference.query_xy)
            ):
                return dict(stored)
    except (FileNotFoundError, ValueError, KeyError, BadZipFile, EOFError):
        pass
    output = predict_window(
        session.model, [f.frame_id for f in window], (session.current_image(f) for f in window), predictions
    )
    scale = session.tensor(np.asarray(session.demo.rgb.shape[1::-1]) / MODEL_SIZE)
    query = (session.queries + 0.5) / scale - 0.5
    rows = []
    for i in range(len(window)):
        xy, error = tracked_pixels({"tracks_pix_norm": output["tracks_pix_norm"][:, : i + 1]}, query)
        rows.append(
            {
                "xy": (xy + 0.5) * scale - 0.5,
                "local": sample(output["tracks_local"][0, i], query),
                "visibility_logits": sample(output["visibility_logits"][0, i, ..., None], query)[:, 0],
            }
        )
    data = {k: torch.stack([row[k] for row in rows]).cpu().numpy() for k in rows[0]}
    data["query_xy"] = session.reference.query_xy
    data["reference_embedding"] = sample(output["rigidity_emb"][0, 0], query).cpu().numpy()
    data["error"] = error.nanmedian().cpu().numpy()
    data["focal"] = output["track_focal"][0].float().cpu().numpy()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        np.savez(tmp, key=path.parent.name, ids=[f.frame_id for f in window], **data)
    os.replace(tmp.name, path)
    return data


def _observations(session, points):
    """Apply the current landmark selection and visibility rule to saved point tracks."""
    import torch

    from .mose3_demo_session import MODEL_SIZE
    from .mose3_prediction import geometry_from_samples

    local = session.tensor(points["local"])
    embedding = session.tensor(points["reference_embedding"])
    focal = session.tensor(points["focal"])
    scale = session.tensor(np.asarray(session.demo.rgb.shape[1::-1]) / MODEL_SIZE)
    axes, valid = [], []
    for target in local:
        nodes, ok, *_ = geometry_from_samples(
            local[0], target, embedding, session.landmark_ids, focal, MODEL_SIZE
        )
        axes.append((nodes + 0.5) * scale - 0.5)
        valid.append(ok)
    return {
        "local": points["local"],
        "focal": points["focal"],
        "error": points["error"],
        "xy": points["xy"],
        "visible": points["visibility_logits"] > 0,
        "axes": torch.stack(axes).cpu().numpy(),
        "valid": torch.stack(valid).cpu().numpy(),
    }


def _estimate(session, ids, observations, i, measured):
    motion = (
        _motion(session, ids, observations, i, measured) if session.graph.needs("metric_motion") else None
    )
    anchors = []
    for n, idx in enumerate(session.reference.landmark_indices):
        xy = observations["xy"][i, idx]
        if not np.isfinite(xy).all():
            continue
        landmark = session.context["landmarks"][n]
        anchor = {
            "label": landmark["label"],
            "xy": xy.tolist(),
            "visible": bool(observations["visible"][i, idx]),
        }
        if motion and landmark["camera_pose"] is not None:
            anchor["camera_pose"] = (np.asarray(motion["pose"]) @ landmark["camera_pose"]).tolist()
        elif observations["valid"][i, n]:
            anchor["axes_xy"] = observations["axes"][i, n].tolist()
        anchors.append(anchor)
    status = motion["source"] if motion else "lost" if session.graph.needs("metric_motion") else "native"
    if status == "lost":
        anchors = []
    return {"motion": motion, "status": status, "anchors": anchors}


def _motion(session, ids, observations, i, measured):
    import torch

    from .mose3_demo_session import MODEL_SIZE
    from .mose3_geometry import measured_motion_from_points, pose_disagreement
    from .mose3_metric_motion import metric_from_samples

    predicted_pose, predicted_ok, predicted_count, predicted_error = metric_from_samples(
        session.tensor(observations["local"][[0, i]]).nan_to_num(nan=0, posinf=0, neginf=0),
        session.tensor(observations["focal"]),
        MODEL_SIZE,
        session.xyz,
        session.depth_valid,
        session.k,
        session.demo.rgb.shape[1::-1],
        session.config,
    )
    self_error = session.tensor(observations["error"])
    measured_pose = torch.eye(4, device=session.device)
    measured_ok = torch.tensor(False, device=session.device)
    measured_count = valid_count = torch.tensor(0, device=session.device)
    measured_error = torch.tensor(float("nan"), device=session.device)
    if session.graph.needs("rigid_fit"):
        xyz, valid = measured
        measured_pose, measured_ok, measured_count, measured_error, valid_count = measured_motion_from_points(
            session.xyz,
            session.depth_valid,
            xyz.to(session.device),
            valid.to(session.device),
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
                session.depth_valid.sum().float(),
                self_error,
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
        return None
    source = "external_depth" if measured else "metric_prediction"
    return {
        "pose": pose.cpu().tolist(),
        "source": source,
        "depth_source": session.depth_source,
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


def track_recording(dataset, episode, document, destination, settings, depth_source, mode):
    """Editor worker. No robot profile or motor plan required."""
    import torch

    from lerobot.overlays.adapters import Sam3TrackByDetectionAdapter

    from .depth_enhancement import make_depth_source
    from .live_tracking import load_tracking_model
    from .mose3_demo_session import MoSE3DemoSession
    from .mose3_recorded_depth import prepare_depth_bundle
    from .tracking_graph import tracking_graph
    from .vision_config import VisionPipelineConfig

    recording = Recording(
        str(dataset.root), episode, dataset.episode_rows(episode)[1], document, settings, mode, depth_source
    )
    if destination.name != recording.identity:
        raise ValueError("The demo object selection changed. Track the current selection.")
    pending = [span for span in recording.keys if recording.read(span) is None]
    objects = {obj.id: obj for obj in document.objects}
    total = sum(s.end - s.start + 1 for s in pending)
    status = {"total": total, "done": 0, "state": "loading"}
    path = destination / "status.json"
    atomic_json(path, status)
    try:
        if pending:
            graph = tracking_graph("mose3", pose_mode=mode)
            config = VisionPipelineConfig.from_dict(settings["config"])
            model = load_tracking_model("mose3", {}, print)
            adapter = Sam3TrackByDetectionAdapter(device="cuda", resolution=config.sam_resolution)
            depth = make_depth_source(depth_source)

            def prepare(bundle, **options):
                return prepare_depth_bundle(bundle, depth, depth_source, **options)

            recording.frames = DemoFrames(dataset, episode, document)

            def progress(spans, frame):
                names = ", ".join(objects[s.role].name for s in spans)
                done = sum(len(track.frames) for track in tracks.values())
                status.update(state="running", done=done, object=names)
                atomic_json(path, status)

            tracks, sessions = {}, {}
            with tempfile.TemporaryDirectory(dir=destination) as tmp, torch.inference_mode():
                reference = Path(tmp) / "author.npz"
                reference_bundle(dataset, episode, document, reference, depth_source)
                try:
                    for span in pending:
                        obj = objects[span.role]
                        progress([span], 0)
                        source = recording.mask_source(
                            span.role, lambda **_: adapter, config.detection_correction.control(offline=False)
                        )
                        masks = recording.read_masks(span)
                        if span.role not in sessions:
                            context = {
                                "stage": {"name": obj.name},
                                "reference_frame": document.reference_frame,
                                "reference_key": recording.samples[obj.id],
                            }
                            session = sessions[span.role] = MoSE3DemoSession(
                                settings,
                                source,
                                model,
                                reference,
                                context,
                                graph=graph,
                                prepare_bundle=prepare,
                                reference_mask=recording.mask(masks),
                            )
                            if (
                                graph.needs("reference_geometry")
                                and int(session.depth_valid.sum()) < config.registration_min_inliers
                            ):
                                raise ValueError(f"Not enough measured depth on {obj.name}")
                        tracks[span] = RecordedTrack(sessions[span.role], source, masks)
                    recording.track(tracks, progress)
                finally:
                    for session in sessions.values():
                        session.close()
        atomic_json(path, {**status, "state": "complete"})
    except Exception as exc:
        atomic_json(path, {**status, "state": "failed", "reason": str(exc)})
        raise

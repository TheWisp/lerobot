"""Cache the existing stage predictions under the recording, independent of the motor plan."""

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from pathlib import Path
from typing import NamedTuple
from zipfile import BadZipFile

import numpy as np

from lerobot.datasets.mask_codec import decode_mask, encode_mask

from .demo_document import DemoDocument, atomic_json, document_path, episode_source, tracking_selection
from .demo_preview import demo_stages
from .demo_tracking import DemoFrames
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
class Recording:
    root: str
    episode: int
    length: int
    document: DemoDocument
    settings: dict
    mode: str
    depth_source: str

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

    def track(self, session, span, progress=None, *, masks=None):
        """Decode one bounded window at a time. Publish only a complete range."""
        if session.depth_source != self.depth_source:
            raise ValueError("Recorded reference depth does not match the selected depth source")
        mask = session.reference.region_mask
        result = {
            "shape": list(mask.shape),
            "mask": np.packbits(mask).tobytes().hex(),
            "intrinsics": session.demo.intrinsics.tolist(),
            "frames": [],
        }
        frame_masks = []
        query_hash = hashlib.sha256(session.reference.query_xy.tobytes()).hexdigest()
        samples = self.folder / "samples" / _digest([self.samples[span.role], query_hash])
        samples.mkdir(parents=True, exist_ok=True)
        reference = session.demo
        for batch, ids in enumerate(span.windows(reference.frame_id)):
            # The complete ordered list matters, including other images after the
            # requested frame. MoSE3 attends to every image in the batch.
            window = [reference, *self.frames.frames_at(ids[1:])]
            if len(window) > 1 and self.depth_source != "sensor":
                arrays = bundle_arrays(ids[1:], window[1:], self.frames.stereo_geometry)
                prepared = session.prepare_bundle(arrays, in_memory=True)
                if str(prepared["depth_source"]) != self.depth_source:
                    raise ValueError("Recorded depth does not match the selected depth source")
                window[1:] = [
                    replace(f, depth=depth) for f, depth in zip(window[1:], prepared["depth"], strict=True)
                ]
            points = _samples(session, window, samples / f"{_digest(ids)}.npz")
            observations = _observations(session, points)
            for i in range(1 if batch else len(ids) - 1, len(ids)):
                frame = replace(
                    window[i],
                    calibration_version=reference.calibration_version,
                    source_time_s=float(ids[i]),
                    available_time_s=float(ids[i]),
                )
                current_mask = None
                if session.graph.needs("current_mask"):
                    if masks is None:
                        current_mask = session.mask_source.masks(frame).get("object")
                        if current_mask is None:
                            current_mask = np.zeros_like(mask)
                        frame_masks.append(encode_mask(current_mask))
                    else:
                        current_mask = decode_mask(masks["frames"][frame.frame_id - span.start], mask.shape)
                evidence = _estimate(session, frame, ids[1:] if batch else ids, observations, i, current_mask)
                if self.depth_source != "sensor":
                    evidence["depth_key"] = (
                        session.depth_key if i == 0 else str(prepared["depth_keys"][i - 1])
                    )
                result["frames"].append(evidence)
            if progress:
                progress(len(result["frames"]))
            else:
                print(
                    f"Tracking demo {span.role} · {len(result['frames'])}/{span.end - span.start + 1} frames",
                    flush=True,
                )
        if frame_masks:
            # Publish a complete SAM sequence together, including empty masks.
            # Mixing hits with new calls would leave gaps in SAM's memory.
            key = self.mask_key(span)
            saved = {"mask": result["mask"], "shape": result["shape"], "frames": frame_masks}
            atomic_json(
                self.folder / "masks" / f"{key}.json", {"digest": _digest([key, saved]), "result": saved}
            )
        atomic_json(self.path(span), {"digest": _digest([self.key(span), result]), "result": result})
        return result


def _samples(session, window, path):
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
    images = [session.full_image(session.tensor(f.rgb).permute(2, 0, 1) / 255) for f in window]
    with torch.autocast(session.device.type, dtype=torch.bfloat16, enabled=session.device.type == "cuda"):
        output = session.model(torch.stack(images)[None], query_frame_idx=0)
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
        "local": local.nan_to_num(nan=0, posinf=0, neginf=0),
        "focal": focal,
        "error": session.tensor(points["error"]),
        "xy": points["xy"],
        "visible": points["visibility_logits"] > 0,
        "axes": torch.stack(axes).cpu().numpy(),
        "valid": torch.stack(valid).cpu().numpy(),
    }


def _estimate(session, frame, ids, observations, i, mask):
    motion = (
        _motion(session, frame, ids, observations, i, mask) if session.graph.needs("metric_motion") else None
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


def _motion(session, entry, ids, observations, i, entry_mask):
    import torch

    from .mose3_demo_session import MODEL_SIZE
    from .mose3_geometry import measured_motion, pose_disagreement
    from .mose3_metric_motion import metric_from_samples

    predicted_pose, predicted_ok, predicted_count, predicted_error = metric_from_samples(
        torch.stack((observations["local"][0], observations["local"][i])),
        observations["focal"],
        MODEL_SIZE,
        session.xyz,
        session.depth_valid,
        session.k,
        session.demo.rgb.shape[1::-1],
        session.config,
    )
    xy = session.tensor(observations["xy"][i])
    visibility = session.tensor(observations["visible"][i]).bool()
    self_error = observations["error"]
    measured_pose = torch.eye(4, device=session.device)
    measured_ok = torch.tensor(False, device=session.device)
    measured_count = valid_count = torch.tensor(0, device=session.device)
    measured_error = torch.tensor(float("nan"), device=session.device)
    if session.graph.needs("rigid_fit"):
        measured_pose, measured_ok, measured_count, measured_error, valid_count = measured_motion(
            session.xyz,
            session.depth_valid,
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

    from .appearance import Sam3MaskSource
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
            sequence = 1
            with tempfile.TemporaryDirectory(dir=destination) as tmp, torch.inference_mode():
                reference = Path(tmp) / "author.npz"
                reference_bundle(dataset, episode, document, reference, depth_source)
                for span in pending:
                    obj = objects[span.role]

                    def progress(done, offset=status["done"], name=obj.name):
                        status.update(state="running", done=offset + done, object=name)
                        atomic_json(path, status)

                    progress(0)
                    source = Sam3MaskSource(
                        {"object": obj.name},
                        camera_id=document.camera,
                        adapter_factory=lambda **_: adapter,
                        detection_correction=config.detection_correction.control(offline=False),
                        click_sequence_start=sequence,
                        seed_points_by_role={"object": obj.point} if obj.point else {},
                    )
                    context = {
                        "stage": {"name": obj.name},
                        "reference_frame": document.reference_frame,
                        "reference_key": recording.samples[obj.id],
                    }
                    masks = recording.read_masks(span)
                    session = MoSE3DemoSession(
                        settings,
                        source,
                        model,
                        reference,
                        context,
                        graph=graph,
                        prepare_bundle=prepare,
                        reference_mask=recording.mask(masks),
                    )
                    try:
                        if (
                            graph.needs("reference_geometry")
                            and int(session.depth_valid.sum()) < config.registration_min_inliers
                        ):
                            raise ValueError(f"Not enough measured depth on {obj.name}")
                        recording.track(session, span, progress, masks=masks)
                    finally:
                        session.close()
                        source.reset_tracking(clear_clicks=True)
                    sequence = source.next_click_sequence
        atomic_json(path, {**status, "state": "complete"})
    except Exception as exc:
        atomic_json(path, {**status, "state": "failed", "reason": str(exc)})
        raise

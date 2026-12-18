"""Propagate object and landmark poses between tracker results."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from threading import Condition, Lock, Thread

import cv2
import numpy as np

from .image_matching import LKMatchConfig, prepare_image_pair


@dataclass(frozen=True)
class FlowUpdate:
    """Image-plane motion from one specific tracker image to a newer capture."""

    model_id: int
    frame_id: int
    captured: float
    intrinsics: np.ndarray
    affine: np.ndarray
    dz_m: float | None = None

    def propagate(self, obj, *, native_size=None):
        """Lift the same pixel motion in the pose provider's camera and units."""
        native = native_size is not None
        field = "prediction_pose" if native else "camera_pose"
        anchors = obj.get("anchors", ())
        points = [np.asarray(a[field])[:3, 3] for a in anchors if a.get(field) is not None]
        if not points:
            return None
        k = self.intrinsics
        if native:
            # Model intrinsics describe the resized network image. LK uses
            # original capture pixels. Preserve pixel centres when resizing.
            camera = obj["prediction_camera"]
            k = np.array(camera["intrinsics"], dtype=float)
            scale = np.array(native_size) / [camera["width"], camera["height"]]
            k[:2, :2] *= scale[:, None]
            k[:2, 2] = (k[:2, 2] + 0.5) * scale - 0.5
        point = np.mean(points, axis=0)
        if not np.isfinite(point).all() or point[2] <= 0 or not np.all(k.diagonal()[:2] > 0):
            return None
        uv = k @ point
        pixel = uv[:2] / uv[2]
        dest = self.affine @ np.r_[pixel, 1.0]
        z = point[2] + (self.dz_m if self.dz_m is not None and not native else 0.0)
        xy = (dest - k[:2, 2]) * z / k.diagonal()[:2] - point[:2]
        if z <= 0 or not np.isfinite(xy).all():
            return None
        # The contour can stretch in the image. Transfer only the closest
        # rotation to the rigid pose, rotating about the landmark centre.
        a, b = self.affine[:, :2]
        c, s = a[0] + b[1], b[0] - a[1]
        motion = np.eye(4)
        motion[:2, :2] = np.array([[c, -s], [s, c]]) / np.hypot(c, s)
        motion[:2, 3] = point[:2] + xy - motion[:2, :2] @ point[:2]
        motion[2, 3] = z - point[2]

        def move(anchor):
            if anchor.get(field) is None:
                return anchor
            pose = motion @ anchor[field]
            origin = pose[:3, 3]
            length = anchor["prediction_axis_length"] if native else 0.025
            axes = np.vstack([origin, origin + length * pose[:3, :3].T]) @ k.T
            pixels = (axes[:, :2] / axes[:, 2:]).tolist() if np.all(axes[:, 2] > 0) else None
            axes_field = "prediction_axes_xy" if native else "axes_xy"
            return {**anchor, field: pose.tolist(), "xy": pixels[0] if pixels else None, axes_field: pixels}

        return {
            **obj,
            "pose": None if native else (motion @ obj["pose"]).tolist(),
            "anchors": [move(a) for a in anchors],
            "source_frame_id": self.frame_id,
            "source_time_s": self.captured,
            "measurement_time_s": obj["source_time_s"],
            "flow": {
                "model_frame": self.model_id,
                "model_time_s": obj["source_time_s"],
                ("xy_model" if native else "xy_m"): xy.tolist(),
                "dz_m": None if native else self.dz_m,
                "angle_rad": float(np.arctan2(motion[1, 0], motion[0, 0])),
            },
        }


def _visible_points(points, shape):
    """Bound LK work per object without changing the model's tracked points."""
    inside = ((points >= 0) & (points < shape[::-1])).all(axis=1)
    xy = points[inside]
    if len(xy) < 6:
        return None
    if len(xy) > 64:
        xy = xy[np.linspace(0, len(xy) - 1, 64, dtype=int)]
    return np.ascontiguousarray(xy, dtype=np.float32)


def _corners(gray, mask):
    if mask.shape != gray.shape:
        return None
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    if min(w, h) < 12:
        return None
    region = mask[y : y + h, x : x + w].astype(np.uint8)
    inside = cv2.erode(region, np.ones((9, 9), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    points = cv2.goodFeaturesToTrack(gray[y : y + h, x : x + w], 64, 0.01, 5, mask=inside, blockSize=5)
    if points is None or len(points) < 6:
        return None
    return points.reshape(-1, 2) + np.float32([x, y])


def _affine(source, target):
    """Fit the shared image warp and retain the matching pixels for depth."""
    if len(source) < 6:
        return None
    fit, inliers = cv2.estimateAffine2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=2, maxIters=50
    )
    if fit is None or inliers.sum() < 6 or not np.linalg.det(fit[:, :2]) > 0:
        return None
    keep = inliers.ravel() > 0
    x, y = source[keep], target[keep]
    if np.mean(((x - x.mean(0)) ** 2).sum(1)) < 12**2:
        return None
    residual = np.linalg.norm(x @ fit[:, :2].T + fit[:, 2] - y, axis=1)
    if not np.median(residual) <= 1.5:
        return None
    return fit, keep


def _sensor_depth_m(frame, xy):
    """Median raw depth in a 5×5 patch around each aligned colour pixel."""
    # Enhanced frames keep the original aligned sensor image here.
    depth = frame.depth_before_filters if frame.depth_before_filters is not None else frame.depth
    x, y = np.rint(xy).astype(int).T
    offsets = np.arange(-2, 3)
    cols = (x[:, None] + offsets).clip(0, depth.shape[1] - 1)
    rows = (y[:, None] + offsets).clip(0, depth.shape[0] - 1)
    samples = depth[rows[:, :, None], cols[:, None, :]].reshape(len(xy), -1)
    valid = (samples > 0) & np.isfinite(samples)
    # Sorting 25 samples also handles empty patches without all-NaN warnings.
    ordered = np.sort(np.where(valid, samples, np.nan), axis=1)
    count = valid.sum(1)
    idx = np.arange(len(xy))
    return (ordered[idx, (count - 1) // 2] + ordered[idx, count // 2]) * (0.5 * frame.depth_m_per_unit)


class FlowWindow:
    """Advance all objects through the same RGB pairs, reseeding on each model result."""

    def __init__(self, frame, sources, *, from_tracks=False, use_depth=False):
        self.model_id = self.last_id = frame.frame_id
        self.last_time = frame.source_time_s
        self.intrinsics = frame.intrinsics
        self.gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
        self.tracks = {}
        self.depths = {}
        for role, source in sources.items():
            xy = _visible_points(source, self.gray.shape) if from_tracks else _corners(self.gray, source)
            if xy is not None:
                self.tracks[role] = xy
                if use_depth:
                    self.depths[role] = _sensor_depth_m(frame, xy)

        self.origins = self.tracks.copy()

    def _step(self, gray):
        # All objects share one forward/backward pass. Keep the original
        # pixel and depth paired with each surviving feature through every hop.
        pair = prepare_image_pair(self.gray, gray, LKMatchConfig())
        matches = pair.match(np.concatenate(list(self.tracks.values())))
        offset = 0
        tracked = {}
        for role, xy in self.tracks.items():
            block = slice(offset, offset + len(xy))
            offset += len(xy)
            keep = matches.accepted[block]
            if keep.sum() < 6:
                continue
            tracked[role] = matches.target_xy[block][keep]
            self.origins[role] = self.origins[role][keep]
            if role in self.depths:
                self.depths[role] = self.depths[role][keep]
        if not tracked:
            # A blank capture must not replace the last usable image.
            return False
        self.gray, self.tracks = gray, tracked
        return True

    def advance(self, frame, history=()):
        frame_id, stamp, rgb = frame.frame_id, frame.source_time_s, frame.rgb
        if frame_id <= self.last_id or not self.last_time < stamp or rgb.shape[:2] != self.gray.shape:
            self.tracks.clear()
        if not self.tracks:
            return {}
        # A delayed result starts a fresh chain at its own capture. Intermediate
        # images advance pixels only. Publish one fit to the newest capture.
        gray = None
        for fid, image in history:
            if self.last_id < fid < frame_id:
                self._step(image)
            elif fid == frame_id:
                gray = image
        self.last_id, self.last_time = frame_id, stamp
        if not self._step(gray if gray is not None else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)):
            return {}

        updates = {}
        for role, target in self.tracks.items():
            source = self.origins[role]
            fit = _affine(source, target)
            if fit is None:
                continue
            affine, inliers = fit
            dz_m = None
            if role in self.depths:
                delta = _sensor_depth_m(frame, target[inliers]) - self.depths[role][inliers]
                valid = delta[np.isfinite(delta)]
                if len(valid) >= 6:
                    dz_m = float(np.median(valid))
            updates[role] = FlowUpdate(self.model_id, frame_id, stamp, self.intrinsics, affine, dz_m)
        return updates


class PoseFlow:
    """Track through camera captures, restarting at each completed model image."""

    def __init__(self, publish=None):
        self.publish = publish
        self.condition = Condition()
        self.frame = None
        # Keep only grayscale for catch-up, never a backlog of RGB-D packets.
        self.history = deque(maxlen=16)
        self.anchor = None
        self.lock = Lock()
        self.latest = {}
        self.last_frame = None
        self.closed = False
        self.thread = Thread(target=self._run, name="flash-pose-flow", daemon=True)

    def capture(self, frame, *, enabled=True):
        # Keep every capture even if preview encoding skips a delivery.
        gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY) if enabled else None
        with self.condition:
            if enabled:
                self.history.append((frame.frame_id, gray))
            else:
                self.history.clear()
            self.frame = frame
            self.condition.notify()

    def reset(
        self, frame, row, masks, observe=None, *, enabled=True, points=None, native=False, use_depth=False
    ):
        """Deliver a model observation and seed independent matches to future captures."""
        objects = {
            role: dict(obj, source_frame_id=frame.frame_id, source_time_s=frame.source_time_s)
            for role, obj in row["objects"].items()
        }

        def usable(obj):
            if obj.get("status") == "lost":
                return False
            if native:
                return any(a.get("prediction_pose") is not None for a in obj.get("anchors", ()))
            return obj.get("pose") is not None

        sources = masks if points is None else points
        seeds = {role: value for role, value in sources.items() if role in objects and usable(objects[role])}
        # Retain the delivery clock when switching off. The next completed
        # model frame can be older than the last pose sent to the planner.
        window = None
        if enabled:
            window = FlowWindow(frame, seeds, from_tracks=points is not None, use_depth=use_depth)
        with self.lock:
            # Model results arrive late. Never rewind the same track, or carry a
            # previous pose across loss, a reference change or revoked eligibility.
            latest = objects.copy()
            for role, obj in objects.items():
                old = self.latest.get(role)
                if (
                    old is not None
                    and old["source_time_s"] > frame.source_time_s
                    and usable(obj)
                    and old.get("reference_key") == obj.get("reference_key")
                    and old.get("diagnostics", {}).get("action_eligible")
                    == obj.get("diagnostics", {}).get("action_eligible")
                ):
                    latest[role] = old
            # A delayed result seeds the next capture. Only invalidate a previously
            # usable track immediately (including when the camera has stalled).
            invalidated = any(
                old["source_time_s"] > frame.source_time_s and latest.get(role) is not old
                for role, old in self.latest.items()
            )
            self.latest = latest
            self.anchor = window, objects, row, observe, native
            if self.last_frame is None or frame.frame_id > self.last_frame.frame_id:
                self.last_frame = frame
            elif not invalidated:
                return
            self._observe(self.last_frame)

    def _observe(self, frame):
        _, _, row, observe, _ = self.anchor
        if observe is not None:
            observe(frame, dict(row, frame=frame.frame_id, time_s=frame.source_time_s, objects=self.latest))

    def clear(self):
        with self.condition:
            self.history.clear()
            self.frame = None
        with self.lock:
            self.anchor = None
            self.latest = {}
            self.last_frame = None

    def advance(self, frame):
        """Produce one ordinary observation for all objects, before encoding the preview."""
        with self.lock:
            anchor = self.anchor
            if anchor is None or anchor[0] is None:
                return None
            if (
                frame.frame_id <= self.last_frame.frame_id
                or frame.source_time_s <= self.last_frame.source_time_s
            ):
                return None
        window, objects, row, _, native = anchor
        with self.condition:
            history = tuple(self.history)
        updates = window.advance(frame, history)
        moved = {}
        for role, update in updates.items():
            obj = update.propagate(objects[role], native_size=frame.rgb.shape[1::-1] if native else None)
            if obj is not None:
                moved[role] = obj
        with self.lock:
            if self.anchor is not anchor:
                return None
            # Missing objects retain their actual timestamps, even when another
            # object in this observation has a fresh pose.
            latest = self.latest = {**self.latest, **moved}
            self.last_frame = frame
            self._observe(frame)
        fields = ("id", "label", "camera_pose", "xy", "visible")
        if native:
            fields += ("prediction_axes_xy", "prediction_visible")
        return {
            "model_frame": window.model_id,
            "demo_preview": row.get("demo_preview"),
            "objects": {
                role: {
                    "name": obj.get("name"),
                    "status": obj["status"],
                    "reason": obj.get("reason"),
                    "pose": obj.get("pose"),
                    # The outline belongs to the latest segmentation, even if the pose is held.
                    "contours": objects[role].get("contours", ()),
                    "anchors": [{key: a.get(key) for key in fields} for a in obj.get("anchors", ())],
                    "affine": updates[role].affine.tolist() if role in moved else None,
                    "dz_m": updates[role].dz_m if role in moved else None,
                }
                for role, obj in latest.items()
            },
        }

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify()
        if self.thread.ident is not None:
            self.thread.join(timeout=2)

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.frame is not None)
                if self.closed:
                    return
                frame, self.frame = self.frame, None
            try:
                preview = self.advance(frame)
            except Exception:
                logging.exception("Optical flow failed on camera frame %s", frame.frame_id)
                preview = None
            self.publish(frame, preview)

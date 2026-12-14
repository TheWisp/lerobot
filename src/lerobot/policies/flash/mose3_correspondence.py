"""Single-region cross-image MoSE3 matching in original RGB pixel coordinates.

Segmentation is one producer of the supplied region masks. The matcher does not
require a complete object outline or define an action target from a mask centre.
Results are 2D correspondence candidates, never an action-eligible metric pose.
The demo session consumes these reference definitions. The standalone matcher
also supports cross-image research without starting execution.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .mose3_landmarks import select_landmarks

MOSE3_CORRESPONDENCE_VERSION = 3


def _mask(mask, shape):
    mask = np.asarray(mask)
    if mask.shape != shape or mask.dtype != np.bool_:
        raise ValueError("Region mask must be boolean and aligned with the RGB image")
    return mask


def _rgb(rgb):
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 2:
        raise ValueError("RGB image must be a nonempty HxWx3 uint8 array")
    return rgb


def _readonly(values):
    values = np.array(values, copy=True)
    values.flags.writeable = False
    return values


def _inside(xy, mask):
    """Mask membership using the nearest original-image pixel centre."""
    xy = np.asarray(xy, dtype=float)
    height, width = mask.shape
    inside = np.isfinite(xy).all(axis=1)
    inside &= ((xy >= 0) & (xy <= [width - 1, height - 1])).all(axis=1)
    ids = np.flatnonzero(inside)
    pixels = np.rint(xy[ids]).astype(int)
    inside[ids] &= mask[pixels[:, 1], pixels[:, 0]]
    return inside


@dataclass(frozen=True)
class CropMapping:
    """Invertible pixel-centre mapping from native image to padded model image."""

    box_xyxy: tuple[int, int, int, int]
    model_size_wh: tuple[int, int]
    resized_size_wh: tuple[int, int]
    padding_xy: tuple[int, int]

    @classmethod
    def from_mask(cls, mask, model_size_wh=(518, 294), padding_fraction=0.15):
        if (
            len(model_size_wh) != 2
            or any(type(n) is not int or n < 14 or n % 14 for n in model_size_wh)
            or not np.isfinite(padding_fraction)
            or padding_fraction < 0
        ):
            raise ValueError("Model dimensions must be positive multiples of 14; padding must be nonnegative")
        if mask.ndim != 2 or mask.dtype != np.bool_:
            raise ValueError("Region mask must be a two-dimensional boolean array")
        y, x = np.nonzero(mask)
        if not len(x):
            raise ValueError("Cannot crop an empty region")
        low = np.array([x.min(), y.min()])
        high = np.array([x.max() + 1, y.max() + 1])
        margin = np.ceil((high - low) * padding_fraction).astype(int)
        low = np.maximum(low - margin, 0)
        high = np.minimum(high + margin, mask.shape[::-1])
        crop_wh = high - low
        size = np.asarray(model_size_wh)
        resized = np.maximum(1, np.rint(crop_wh * min(size / crop_wh)).astype(int))
        pad = (size - resized) // 2
        return cls(
            tuple(int(n) for n in np.r_[low, high]),
            tuple(model_size_wh),
            tuple(int(n) for n in resized),
            tuple(int(n) for n in pad),
        )

    @property
    def scale(self):
        box = np.asarray(self.box_xyxy)
        return np.asarray(self.resized_size_wh) / (box[2:] - box[:2])

    def to_model(self, xy):
        return (np.asarray(xy) - self.box_xyxy[:2] + 0.5) * self.scale + self.padding_xy - 0.5

    def to_image(self, xy):
        return (np.asarray(xy) + 0.5 - self.padding_xy) / self.scale + self.box_xyxy[:2] - 0.5

    def image(self, rgb):
        x, y, right, bottom = self.box_xyxy
        width, height = self.model_size_wh
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        left, top = self.padding_xy
        rw, rh = self.resized_size_wh
        canvas[top : top + rh, left : left + rw] = cv2.resize(
            rgb[y:bottom, x:right], self.resized_size_wh, interpolation=cv2.INTER_LINEAR
        )
        return canvas


def select_query_pixels(rgb, region_mask, *, count=512, margin_px=2):
    """Bounded mixture of image corners and spatial coverage in native pixels."""
    rgb = _rgb(rgb)
    mask = _mask(region_mask, rgb.shape[:2])
    if type(count) is not int or count < 1 or type(margin_px) is not int or margin_px < 0:
        raise ValueError("Point count must be positive and mask margin nonnegative")
    usable = cv2.erode(
        mask.astype(np.uint8),
        np.ones((2 * margin_px + 1,) * 2, np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    y, x = np.nonzero(usable)
    if not len(x):
        raise ValueError("Region has no interior pixels at the selected margin")
    grid = np.column_stack((x, y))
    corners = cv2.goodFeaturesToTrack(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), max(1, count // 2), 0.01, 3, mask=usable
    )
    selected = [] if corners is None else np.rint(corners[:, 0]).astype(int).tolist()
    selected_set = {tuple(p) for p in selected}
    # Bound candidate work independently of camera resolution. Farthest-point
    # completion prevents a textureless part from disappearing from the support.
    grid = grid[np.linspace(0, len(grid) - 1, min(len(grid), count * 8)).astype(int)]
    distance = np.full(len(grid), np.inf)
    for point in selected:
        distance = np.minimum(distance, ((grid - point) ** 2).sum(axis=1))
    if not selected:
        selected.append(grid[len(grid) // 2].tolist())
        selected_set.add(tuple(selected[-1]))
        distance = ((grid - selected[-1]) ** 2).sum(axis=1).astype(float)
    while len(selected) < count and distance.max() > 0:
        index = int(distance.argmax())
        point = grid[index]
        distance = np.minimum(distance, ((grid - point) ** 2).sum(axis=1))
        if tuple(point) not in selected_set:
            selected.append(point.tolist())
            selected_set.add(tuple(point))
    return np.asarray(selected, dtype=float)


@dataclass(frozen=True)
class MoSE3Reference:
    image_id: str
    reference_key: str
    rgb: np.ndarray
    region_mask: np.ndarray
    query_xy: np.ndarray
    crop: CropMapping
    padding_fraction: float
    landmark_indices: np.ndarray

    @classmethod
    def create(
        cls,
        image_id,
        rgb,
        region_mask,
        *,
        query_xy=None,
        count=512,
        model_size_wh=(518, 294),
        padding_fraction=0.15,
    ):
        if not isinstance(image_id, str) or not image_id:
            raise ValueError("Reference image identity is required")
        rgb = _rgb(rgb)
        mask = _mask(region_mask, rgb.shape[:2])
        crop = CropMapping.from_mask(mask, model_size_wh, padding_fraction)
        query = (
            select_query_pixels(rgb, mask, count=count)
            if query_xy is None
            else np.asarray(query_xy, dtype=float)
        )
        if query.ndim != 2 or query.shape[1] != 2 or not len(query) or not _inside(query, mask).all():
            raise ValueError("Reference queries must be finite Nx2 pixels inside the selected region")
        if len(np.unique(query, axis=0)) != len(query):
            raise ValueError("Reference query pixels must be distinct")
        candidate_ids = np.linspace(0, len(query) - 1, min(len(query), 1024), dtype=int)
        landmarks = select_landmarks(rgb, query[candidate_ids])
        fingerprint = hashlib.sha256()
        fingerprint.update(
            f"{MOSE3_CORRESPONDENCE_VERSION}:{image_id}:{rgb.shape}:{crop}:{padding_fraction}".encode()
        )
        for values in (rgb, mask, query.astype("<f8")):
            fingerprint.update(np.ascontiguousarray(values).tobytes())
        return cls(
            image_id,
            fingerprint.hexdigest(),
            _readonly(rgb),
            _readonly(mask),
            _readonly(query),
            crop,
            padding_fraction,
            _readonly(candidate_ids[landmarks.indices]),
        )


def _sample(field, xy):
    """Read a small set from a dense torch field without retaining GPU history."""
    height, width = field.shape[:2]
    valid = np.isfinite(xy).all(axis=1) & ((xy >= 0) & (xy <= [width - 1, height - 1])).all(axis=1)
    result = np.full((len(xy), *field.shape[2:]), np.nan)
    query = xy[valid]
    lower = np.floor(query).astype(int)
    fx, fy = (query - lower).T
    corners = np.stack([lower, lower + [1, 0], lower + [0, 1], lower + [1, 1]])
    corners = np.minimum(corners, [width - 1, height - 1])
    values = field[corners[..., 1], corners[..., 0]].float().cpu().numpy()
    weights = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
    if values.ndim == 3:
        weights = weights[..., None]
    result[valid] = (weights * values).sum(axis=0)
    return result


class MoSE3RegionMatcher:
    """Two-image initialization candidates with persistent reference-point IDs.

    One selected region per image; callers own segmentation and model loading.
    The reference may be reused on different target sizes/views. A target mask
    never reseeds the reference or changes its point IDs. Mask/visibility/cycle
    checks are diagnostics and do not certify point identity or metric geometry.
    """

    def __init__(self, model, *, max_cycle_error_px=5.0):
        if not np.isfinite(max_cycle_error_px) or max_cycle_error_px <= 0:
            raise ValueError("Cycle tolerance must be positive, in original reference-image pixels")
        self.model = model
        self.max_cycle_error_px = max_cycle_error_px

    def _predict(self, images, query):
        import torch

        device = next(self.model.parameters()).device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        batch = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float().div_(255)[None]
        with (
            torch.inference_mode(),
            torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
        ):
            output = self.model(batch, query_frame_idx=0)
        width, height = images.shape[2:0:-1]
        xy = _sample(output["tracks_pix_norm"][0, -1], query)
        xy = xy * np.hypot(width, height) / 2 + np.array([width, height]) / 2 - 0.5
        logits = _sample(output["visibility_logits"][0, -1], query)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return xy, logits, (time.perf_counter() - start) * 1000

    def match(self, reference, target_id, target_rgb, target_mask, *, round_trip=True):
        rgb = _rgb(target_rgb)
        mask = _mask(target_mask, rgb.shape[:2])
        if not isinstance(target_id, str) or not target_id:
            raise ValueError("Target image identity is required")
        count = len(reference.query_xy)
        result = {
            "correspondence_version": MOSE3_CORRESPONDENCE_VERSION,
            "reference_key": reference.reference_key,
            "source_image_id": reference.image_id,
            "target_image_id": target_id,
            "point_ids": np.arange(count),
            "landmark_ids": reference.landmark_indices.copy(),
            "source_xy": reference.query_xy.copy(),
            "target_xy": np.full((count, 2), np.nan),
            "visibility_logits": np.full(count, np.nan),
            "target_in_mask": np.zeros(count, dtype=bool),
            "cycle_error_source_px": np.full(count, np.nan),
            "candidate_2d": np.zeros(count, dtype=bool),
            "round_trip_checked": round_trip,
            "max_cycle_error_source_px": self.max_cycle_error_px,
            "action_eligible": False,
            "source_crop": reference.crop,
            "target_crop": None,
            "status": "unavailable",
            "reason": "Selected region is absent in the target image",
            "forward_ms": 0.0,
            "reverse_ms": 0.0,
        }
        if not mask.any():
            return result
        crop = CropMapping.from_mask(mask, reference.crop.model_size_wh, reference.padding_fraction)
        images = np.stack([reference.crop.image(reference.rgb), crop.image(rgb)])
        query = reference.crop.to_model(reference.query_xy)
        target_model, logits, elapsed = self._predict(images, query)
        target_xy = crop.to_image(target_model)
        in_mask = _inside(target_xy, mask)
        candidate = in_mask & np.isfinite(logits) & (logits > 0)
        if round_trip:
            back, _, reverse_ms = self._predict(images[::-1].copy(), target_model)
            cycle = np.linalg.norm(reference.crop.to_image(back) - reference.query_xy, axis=1)
            result.update(cycle_error_source_px=cycle, reverse_ms=reverse_ms)
            candidate &= np.isfinite(cycle) & (cycle <= self.max_cycle_error_px)
        result.update(
            target_xy=target_xy,
            visibility_logits=logits,
            target_in_mask=in_mask,
            candidate_2d=candidate,
            target_crop=crop,
            forward_ms=elapsed,
            status="candidates" if candidate.any() else "unavailable",
            reason="2D candidates require independent geometric validation"
            if candidate.any()
            else "No correspondences passed the selected 2D diagnostics",
        )
        return result

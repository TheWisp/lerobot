"""Bounded CPU ranking of existing source-image 2D point candidates.

Scores are appearance heuristics, not correspondence confidence. No model is
called; measured-depth eligibility and any observed repeatability come from the
caller. Select once per reference, then preserve the returned point identities.
"""

from dataclasses import dataclass

import cv2
import numpy as np

LANDMARK_SELECTION_VERSION = 2
_SCORE_IMAGE_EDGE = 128
_SHORTLIST = 64
_MIN_DISPLAY_DISTANCE_PX = 24
_MIN_UNIQUENESS = 0.02
_MIN_RELATIVE_QUALITY = 0.5


@dataclass(frozen=True)
class LandmarkSelection:
    indices: np.ndarray
    strength: np.ndarray
    uniqueness: np.ndarray
    feature_backed: np.ndarray
    distinctive: np.ndarray


def select_landmarks(rgb, query_xy, *, count=6, eligible=None, repeatability=None, xyz=None):
    """Rank up to 1024 existing points; `count` is a ceiling, not a quota.

    RGB and query_xy use the same image grid. Optional xyz is Nx3 in one metric
    coordinate system; it supplies spacing only. `eligible` is a caller-computed
    mask, e.g. measured depth validity; `repeatability` is an optional cached 0..1
    score, never manufactured from this single image. No source coordinates are
    changed by the small appearance-scoring image used internally.
    Stop at weak/redundant features and keep at least 24 original-image pixels
    between displayed points. If no distinctive point remains, return one
    explicitly non-distinctive coverage point instead of filling the ceiling.
    """
    xy = np.asarray(query_xy, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("RGB must be an HxWx3 uint8 image")
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) > 1024 or type(count) is not int or count < 1:
        raise ValueError("Expected at most 1024 Nx2 candidate pixels and a positive count")
    n = len(xy)
    valid = np.isfinite(xy).all(1) & ((xy >= 0) & (xy <= np.array(rgb.shape[1::-1]) - 1)).all(1)
    if eligible is not None:
        eligible = np.asarray(eligible, dtype=bool)
        if eligible.shape != (n,):
            raise ValueError("Eligibility must align with candidate points")
        valid &= eligible
    history = np.ones(n, dtype=np.float32)
    if repeatability is not None:
        history = np.asarray(repeatability, dtype=np.float32)
        if history.shape != (n,) or not np.isfinite(history).all() or ((history < 0) | (history > 1)).any():
            raise ValueError("Repeatability must contain one finite 0..1 score per point")
        valid &= history > 0
    space = xy if xyz is None else np.asarray(xyz, dtype=np.float32)
    if space.shape != (n, 2 if xyz is None else 3):
        raise ValueError("Spacing coordinates must align with candidate points")
    valid &= np.isfinite(space).all(1)
    strength = np.zeros(n, dtype=np.float32)
    uniqueness = np.zeros(n, dtype=np.float32)
    feature = np.zeros(n, dtype=bool)
    distinctive = np.zeros(n, dtype=bool)
    ids = np.flatnonzero(valid)
    if not len(ids):
        return LandmarkSelection(ids, strength, uniqueness, feature, distinctive)

    # Bound image work regardless of camera resolution. This is only a scoring
    # image: model inputs, source points and camera calibration remain unchanged.
    low = np.maximum(np.floor(xy[ids].min(0)).astype(int) - 6, 0)
    high = np.minimum(np.ceil(xy[ids].max(0)).astype(int) + 7, rgb.shape[1::-1])
    patch = rgb[low[1] : high[1], low[0] : high[0]]
    size = np.maximum(2, np.rint((high - low) * min(1, _SCORE_IMAGE_EDGE / max(high - low))).astype(int))
    small = cv2.resize(patch, tuple(size), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    positions = (xy[ids] - low.astype(np.float32) + 0.5) * (size / (high - low)).astype(np.float32) - 0.5
    pixels = np.clip(np.rint(positions).astype(int), 0, size - 1)
    response = cv2.cornerMinEigenVal(gray, blockSize=3, ksize=3)
    raw = response[pixels[:, 1], pixels[:, 0]]
    strongest = float(raw.max())
    if strongest > 1e-8:
        strength[ids] = raw / strongest
        feature[ids] = raw >= max(1e-8, strongest * 0.01)

    # Compare compact colour patches against all candidates, excluding overlapping
    # neighbourhoods. This measures ambiguity within this view, not invariance to
    # arbitrary viewpoint changes. A copied distant patch receives low uniqueness.
    candidates = ids[np.argsort(-strength[ids], kind="stable")[:_SHORTLIST]]
    lookup = np.full(n, -1, dtype=int)
    lookup[ids] = np.arange(len(ids))
    offsets = np.array([-4, -2, 0, 2, 4])
    px = np.clip(pixels[:, 0, None, None] + offsets[None, None, :], 0, size[0] - 1)
    py = np.clip(pixels[:, 1, None, None] + offsets[None, :, None], 0, size[1] - 1)
    texture = gray[py, px].reshape(len(ids), -1).astype(np.float32)
    texture -= texture.mean(1, keepdims=True)
    colour = small[pixels[:, 1], pixels[:, 0]].astype(np.float32)
    colour -= colour.mean(1, keepdims=True)
    descriptors = np.concatenate((texture, colour), axis=1)
    descriptors /= np.maximum(np.linalg.norm(descriptors, axis=1, keepdims=True), 1e-6)
    similarity = cv2.gemm(descriptors[lookup[candidates]], descriptors, 1, None, 0, flags=cv2.GEMM_2_T)
    norms = np.square(positions).sum(1)
    distance2 = norms[lookup[candidates], None] + norms[None]
    distance2 -= 2 * cv2.gemm(positions[lookup[candidates]], positions, 1, None, 0, flags=cv2.GEMM_2_T)
    similarity[distance2 < 100] = -1
    uniqueness[candidates] = np.clip((1 - similarity.max(1)) / 2, 0, 1)
    quality = np.sqrt(strength[candidates]) * (0.25 + 0.75 * np.sqrt(uniqueness[candidates]))
    quality *= history[candidates]

    threshold = float(quality.max()) * _MIN_RELATIVE_QUALITY
    distinctive[candidates] = (
        feature[candidates]
        & (strength[candidates] >= 0.1)
        & (uniqueness[candidates] >= _MIN_UNIQUENESS)
        & (quality >= threshold)
    )
    good = distinctive[candidates]
    if not good.any():
        # A flat or repeated-looking object gets one honest fallback. Prefer
        # available feature evidence, otherwise the centre of valid support.
        if feature[candidates].any():
            fallback = candidates[int(quality.argmax())]
        else:
            centre = (xy[ids].min(0) + xy[ids].max(0)) / 2
            fallback = ids[int(np.square(xy[ids] - centre).sum(1).argmin())]
        return LandmarkSelection(np.array([fallback]), strength, uniqueness, feature, distinctive)
    candidates, quality = candidates[good], quality[good]
    coords = space[candidates]
    extent2 = max(float(np.square(np.ptp(space[ids], axis=0)).sum()), 1e-12)
    distance = np.full(len(candidates), np.inf, dtype=np.float32)
    image_distance = np.full(len(candidates), np.inf, dtype=np.float32)
    chosen = []
    for _ in range(min(count, len(candidates))):
        score = quality * np.minimum(distance / (extent2 * 0.04), 1)
        score[image_distance < _MIN_DISPLAY_DISTANCE_PX**2] = -1
        score[chosen] = -1
        best = int(score.argmax())
        if score[best] < threshold:
            break
        chosen.append(best)
        distance = np.minimum(distance, np.square(coords - coords[best]).sum(1))
        image_distance = np.minimum(image_distance, np.square(xy[candidates] - xy[candidates[best]]).sum(1))
    return LandmarkSelection(candidates[chosen], strength, uniqueness, feature, distinctive)

#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Printed ArUco tags as the camera's reference points for touch calibration.

A tag's corners are lifted to 3D by intersecting their pixel rays with a plane
fitted to the depth inside the tag: depth at the corner itself is the worst
place to sample a stereo sensor, where the black-white edge smears. The printed
size gives a second, independent lift (perspective-n-point) for cross-checks.

A tag is only a reference while it holds still, and it can only be seen to hold
still when nothing covers it. :class:`TagTracker` follows tags across frames,
measures each over a window of frames, and tells whether a tag the arm covered
was found in the same place afterwards.
"""

from __future__ import annotations

import io
import itertools
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np

TagStateName = Literal["measuring", "measured", "covered"]
Recheck = Literal["same", "moved", "pending"]

#: Interior depth points farther from the plane than this many median distances
#: are dropped before the refit: a finger, a cable, a smeared edge.
PLANE_OUTLIER_FACTOR = 4.0
#: Normal-distribution scale of the median absolute deviation.
MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True, eq=False)
class TagDetection:
    id: int
    corners_px: np.ndarray  # (4, 2) in ArUco order: top-left, top-right, bottom-right, bottom-left


def _dictionary(name: str) -> Any:
    value = getattr(cv2.aruco, name, None) if name.startswith("DICT_") else None
    if not isinstance(value, int):
        raise ValueError(f"Unknown ArUco dictionary {name!r}")
    return cv2.aruco.getPredefinedDictionary(value)


def detect_tags(gray: np.ndarray, dictionary: str = "DICT_4X4_50") -> list[TagDetection]:
    """ArUco tags in a grayscale image, corners refined to sub-pixel, sorted by ID."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _rejected = cv2.aruco.ArucoDetector(_dictionary(dictionary), params).detectMarkers(gray)
    if ids is None:
        return []
    found = [
        TagDetection(int(tag_id), quad.reshape(4, 2).astype(float))
        for quad, tag_id in zip(corners, ids.ravel(), strict=True)
    ]
    return sorted(found, key=lambda d: d.id)


def _rays(pixels: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Unit-depth camera rays ``(n, 3)`` through ``(n, 2)`` pixels."""
    px = np.asarray(pixels, dtype=float).reshape(-1, 2)
    rays = np.column_stack([px, np.ones(len(px))]) @ np.linalg.inv(np.asarray(k, dtype=float)).T
    return rays / rays[:, 2:3]


def _plane(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares plane ``(unit normal facing the camera, centroid)``."""
    centroid = points.mean(axis=0)
    _u, sv, vt = np.linalg.svd(points - centroid, full_matrices=False)
    if sv[1] < 1e-9 * max(sv[0], 1e-12):
        raise ValueError("Depth points inside the tag are collinear; no plane")
    normal = vt[2]
    return (-normal if normal @ centroid > 0 else normal), centroid


def corners_from_depth_plane(
    corners_px: np.ndarray,
    depth_m: np.ndarray,
    k: np.ndarray,
    *,
    shrink: float = 0.7,
    min_pixels: int = 30,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Lift a tag's corners to camera 3D through a plane fitted to the depth inside it.

    Args:
        corners_px: ``(4, 2)`` tag corners in the colour image.
        depth_m: Metric depth aligned to the colour image; zero or non-finite is a hole.
        k: 3x3 colour intrinsics.
        shrink: The fitted area is the quad scaled by this about its centre, keeping
            the border, where stereo depth smears across the black-white edge, out.
        min_pixels: Fewest valid depth pixels to fit.

    Returns:
        ``(corners_cam (4, 3), normal (3,), plane_rms_m)``; the normal faces the camera.

    Raises:
        ValueError: Too few valid depth pixels, or a corner ray misses the plane.
    """
    corners_px = np.asarray(corners_px, dtype=float).reshape(4, 2)
    depth = np.asarray(depth_m, dtype=float)
    centre = corners_px.mean(axis=0)
    inner = centre + shrink * (corners_px - centre)
    mask = np.zeros(depth.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(inner).astype(np.int32), 1)
    vs, us = np.nonzero(mask)
    z = depth[vs, us]
    ok = np.isfinite(z) & (z > 0)
    if ok.sum() < min_pixels:
        raise ValueError(f"Only {int(ok.sum())} valid depth pixels inside the tag; need {min_pixels}")
    points = _rays(np.column_stack([us[ok], vs[ok]]), k) * z[ok, None]
    normal, centroid = _plane(points)
    dist = (points - centroid) @ normal
    keep = np.abs(dist) < PLANE_OUTLIER_FACTOR * max(float(np.median(np.abs(dist))), 1e-4)
    if keep.sum() >= min_pixels:
        normal, centroid = _plane(points[keep])
        dist = (points[keep] - centroid) @ normal
    rays = _rays(corners_px, k)
    denom = rays @ normal
    if np.any(np.abs(denom) < 1e-9):
        raise ValueError("A corner ray runs parallel to the tag plane")
    scale = (centroid @ normal) / denom
    if np.any(scale <= 0):
        raise ValueError("The tag plane lies behind the camera")
    return rays * scale[:, None], normal, float(np.sqrt(np.mean(dist**2)))


def corners_from_size(corners_px: np.ndarray, side_m: float, k: np.ndarray) -> np.ndarray:
    """Lift a tag's corners to camera 3D from its printed side (perspective-n-point on the square).

    A cross-check on :func:`corners_from_depth_plane` only: the range depends on the
    print scale, and the tilt is poorly observed on a small tag.
    """
    if side_m <= 0:
        raise ValueError("Tag side must be positive")
    half = side_m / 2.0
    square = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], dtype=float)
    image = np.asarray(corners_px, dtype=float).reshape(4, 1, 2)
    solve = cv2.solvePnP  # spellchecker:disable-line
    ok, rvec, tvec = solve(square, image, np.asarray(k, dtype=float), None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        raise ValueError("Perspective-n-point failed on the tag")
    rotation, _ = cv2.Rodrigues(rvec)
    return (rotation @ square.T).T + tvec.reshape(1, 3)


def tag_normal(corners_cam: np.ndarray) -> np.ndarray:
    """Unit normal of a tag from its four 3D corners, facing the camera."""
    c = np.asarray(corners_cam, dtype=float).reshape(4, 3)
    normal = np.cross(c[2] - c[0], c[3] - c[1])
    normal /= np.linalg.norm(normal)
    return -normal if normal @ c.mean(axis=0) > 0 else normal


# ── tracking ────────────────────────────────────────────────────────────────


@dataclass(frozen=True, eq=False)
class TagState:
    """One tag as the tracker knows it.

    ``measurement`` is the median of the latest full window, ``(4, 3)`` camera metres,
    and ``scatter`` its per-corner robust spread, ``(4,)`` metres per axis. While the
    state is ``measuring`` after a cover they are still the ones from before the cover.
    """

    uid: int
    id: int
    corners_px: np.ndarray
    measurement: np.ndarray | None
    scatter: np.ndarray | None
    state: TagStateName
    last_seen: float


@dataclass
class _Track:
    uid: int
    id: int
    corners_px: np.ndarray
    window: deque
    last_seen: float
    visible: bool = True
    latest: tuple[np.ndarray, np.ndarray] | None = None
    before_cover: tuple[np.ndarray, np.ndarray] | None = None


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    lo, hi = np.maximum(a.min(axis=0), b.min(axis=0)), np.minimum(a.max(axis=0), b.max(axis=0))
    inter = float(np.prod(np.clip(hi - lo, 0, None)))
    union = float(np.prod(np.ptp(a, axis=0)) + np.prod(np.ptp(b, axis=0))) - inter
    return inter / union if union > 0 else 0.0


class TagTracker:
    """Tags followed across frames, each measured over a window of frames.

    A detection is the same tag as before when it has the same ID and its pixel
    outline overlaps the tag's last one; otherwise it is a new tag, so two tags
    printed with one ID are told apart by place and a tag moved far is a new tag.

    A tag measured and then not detected is ``covered``. It keeps the measurement
    from before the cover, which is what a touch on it uses. Seen again, it is
    measured afresh over a full window and :meth:`recheck` compares the two.
    A tag that is lost before it was ever measured is forgotten.

    Args:
        window: Frames with depth per measurement.
        iou_threshold: Bounding-box overlap above which a detection continues a tag.
        scatter_floor_m: Smallest scatter reported, so a perfectly still synthetic or
            quantised reading does not claim zero noise.
        strictness: A re-seen tag has moved when a corner shifted by more than this
            many times its two measurements' combined scatter.
    """

    def __init__(
        self,
        *,
        window: int = 15,
        iou_threshold: float = 0.5,
        scatter_floor_m: float = 5e-4,
        strictness: float = 3.0,
    ) -> None:
        if window < 1 or not 0 <= iou_threshold < 1 or scatter_floor_m < 0 or strictness <= 0:
            raise ValueError("Invalid tag tracker settings")
        self.window = window
        self.iou_threshold = iou_threshold
        self.scatter_floor_m = scatter_floor_m
        self.strictness = strictness
        self._tracks: dict[int, _Track] = {}
        self._uids = itertools.count()

    def update(
        self,
        detections: Sequence[TagDetection],
        corners_cam: Sequence[np.ndarray | None],
        timestamp: float,
    ) -> list[int]:
        """Feed one frame; ``corners_cam[i]`` is detection ``i``'s ``(4, 3)`` corners or None
        when its depth failed. Returns each detection's tag uid."""
        if len(detections) != len(corners_cam):
            raise ValueError("One corner set (or None) per detection")
        pairs = sorted(
            (
                (iou, i, uid)
                for i, det in enumerate(detections)
                for uid, track in self._tracks.items()
                if track.id == det.id
                and (iou := _box_iou(np.asarray(det.corners_px), track.corners_px)) > self.iou_threshold
            ),
            reverse=True,
        )
        matched: dict[int, int] = {}
        for _iou, i, uid in pairs:
            if i not in matched and uid not in matched.values():
                matched[i] = uid
        for uid in set(self._tracks) - set(matched.values()):
            track = self._tracks[uid]
            if track.latest is None:
                del self._tracks[uid]
            elif track.visible:
                track.visible = False
                track.before_cover = track.latest
                track.window.clear()
        uids = []
        for i, det in enumerate(detections):
            if i in matched:
                track = self._tracks[matched[i]]
            else:
                uid = next(self._uids)
                track = self._tracks[uid] = _Track(
                    uid, det.id, np.empty((4, 2)), deque(maxlen=self.window), timestamp
                )
            track.corners_px = np.asarray(det.corners_px, dtype=float).reshape(4, 2)
            track.visible = True
            track.last_seen = timestamp
            if corners_cam[i] is not None:
                corners = np.asarray(corners_cam[i], dtype=float).reshape(4, 3)
                if np.isfinite(corners).all():
                    track.window.append(corners)
                    if len(track.window) == self.window:
                        track.latest = self._summarise(track.window)
            uids.append(track.uid)
        return uids

    def _summarise(self, window: deque) -> tuple[np.ndarray, np.ndarray]:
        stack = np.stack(window)
        median = np.median(stack, axis=0)
        sigma = MAD_TO_SIGMA * np.median(np.abs(stack - median), axis=0)
        return median, np.maximum(np.sqrt(np.mean(sigma**2, axis=1)), self.scatter_floor_m)

    def _state(self, track: _Track) -> TagStateName:
        if not track.visible:
            return "covered"
        return "measured" if len(track.window) == self.window else "measuring"

    def tags(self) -> list[TagState]:
        return [
            TagState(
                t.uid,
                t.id,
                t.corners_px.copy(),
                None if t.latest is None else t.latest[0].copy(),
                None if t.latest is None else t.latest[1].copy(),
                self._state(t),
                t.last_seen,
            )
            for t in self._tracks.values()
        ]

    def snapshot(self, uid: int) -> tuple[np.ndarray, np.ndarray] | None:
        """``(corners (4, 3), scatter (4,))`` a touch on this tag uses: the latest measurement,
        which while it is covered or being re-measured is the one from before the cover."""
        latest = self._tracks[uid].latest
        return None if latest is None else (latest[0].copy(), latest[1].copy())

    def recheck(self, uid: int) -> Recheck:
        """Did the tag stay put while it was covered?

        ``pending`` while it is covered or its fresh window is filling; ``same`` once
        every corner agrees with the measurement from before the cover (and for a tag
        never covered); ``moved`` otherwise.
        """
        track = self._tracks[uid]
        if track.before_cover is None:
            return "same"
        if self._state(track) != "measured" or track.latest is None:
            return "pending"
        (before, s_before), (after, s_after) = track.before_cover, track.latest
        shift = np.linalg.norm(after - before, axis=1)
        return "moved" if np.any(shift > self.strictness * np.hypot(s_before, s_after)) else "same"


# ── printable sheet ─────────────────────────────────────────────────────────


def _sheet_pages(dictionary: str, side_mm: float, count: int, dpi: int) -> list[Any]:
    from PIL import Image, ImageDraw, ImageFont

    aruco = _dictionary(dictionary)
    if not 1 <= count <= aruco.bytesList.shape[0]:
        raise ValueError(f"{dictionary} holds {aruco.bytesList.shape[0]} tags; asked for {count}")

    def px(mm: float) -> int:
        return int(round(mm * dpi / 25.4))

    # 200 x 270 mm fits both A4 and Letter at 100 %.
    page_w, page_h, margin, label = 200.0, 270.0, 6.0, 6.0
    quiet = max(6.0, side_mm / 6.0)  # white border the detector needs around each tag
    cell = side_mm + 2 * quiet + label
    bar_y = page_h - 14.0
    cols = int((page_w - 2 * margin) // cell)
    rows = int((bar_y - 4 - margin) // cell)
    if side_mm <= 0 or cols < 1 or rows < 1:
        raise ValueError(f"A {side_mm:g} mm tag does not fit a page")
    try:
        font = ImageFont.load_default(size=px(3))
    except TypeError:  # Pillow < 10.1: bitmap default only
        font = ImageFont.load_default()
    pages = []
    per_page = cols * rows
    for first in range(0, count, per_page):
        sheet = Image.new("L", (px(page_w), px(page_h)), 255)
        draw = ImageDraw.Draw(sheet)
        for slot, tag_id in enumerate(range(first, min(first + per_page, count))):
            r, c = divmod(slot, cols)
            x0, y0 = px(margin + c * cell + quiet), px(margin + r * cell + quiet)
            sheet.paste(Image.fromarray(cv2.aruco.generateImageMarker(aruco, tag_id, px(side_mm))), (x0, y0))
            draw.text((x0, y0 + px(side_mm + 1)), f"id {tag_id}   {side_mm:g} mm   {dictionary}", 0, font)
        y = px(bar_y)
        draw.line([(px(margin), y), (px(margin + 100), y)], fill=0, width=px(0.5))
        for mm in (0, 50, 100):
            draw.line([(px(margin + mm), y - px(2)), (px(margin + mm), y + px(2))], fill=0, width=px(0.4))
        note = "100 mm scale bar: print at 100 % (actual size) and check it with a ruler"
        draw.text((px(margin), y + px(3)), note, 0, font)
        pages.append(sheet)
    return pages


def tag_sheet_pdf(dictionary: str, side_mm: float, count: int, dpi: int = 300) -> bytes:
    """Printable tags ``0..count-1`` at ``side_mm``, each labelled, with a 100 mm scale bar.

    The PDF carries the dpi so a 100 % print is true to size; more tags than fit
    one page continue on further pages.
    """
    pages = _sheet_pages(dictionary, side_mm, count, dpi)
    buf = io.BytesIO()
    pages[0].save(buf, format="PDF", resolution=dpi, save_all=True, append_images=pages[1:])
    return buf.getvalue()

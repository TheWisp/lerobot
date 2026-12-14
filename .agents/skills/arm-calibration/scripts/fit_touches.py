"""Fit a fixed tool point and camera-to-base pose from one arm's saved touches.

Input JSON contains two lists. Every touch has 'anchor' (T_base_anchor in
metres). Each 'contacts' entry also has 'cam_depth_m' (optical XYZ in metres).
All 'pivots' touch one physical point. Joint calibration is held fixed.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def anchors(rows):
    poses = np.asarray([row["anchor"] for row in rows], dtype=float)
    if poses.shape != (len(rows), 4, 4) or not np.isfinite(poses).all():
        raise ValueError("Need finite 4x4 anchor poses")
    rot = poses[:, :3, :3]
    if not (
        np.allclose(poses[:, 3], [0, 0, 0, 1])
        and np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=1e-5)
        and np.allclose(np.linalg.det(rot), 1, atol=1e-5)
    ):
        raise ValueError("Anchor poses must be rigid")
    return rot, poses[:, :3, 3]


def align(camera, base):
    """Solve base = R @ camera + t without fitting a scale or reflection."""
    src, dst = camera - camera.mean(0), base - base.mean(0)
    u, singular, vt = np.linalg.svd(src.T @ dst)
    if singular[1] <= np.finfo(float).eps * max(1, singular[0]):
        raise ValueError("Spread touches across non-collinear corners")
    transform = np.eye(4)
    transform[:3, :3] = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    transform[:3, 3] = base.mean(0) - transform[:3, :3] @ camera.mean(0)
    return transform


def fit(pivots, contacts):
    if len(pivots) < 3 or len(contacts) < 4:
        raise ValueError("Need at least three pivot orientations and four corners for holdout")
    rotations, xyz = anchors(pivots)
    # Subtract the mean to eliminate the unknown position of the fixed pivot.
    design = (rotations - rotations.mean(0)).reshape(-1, 3)
    offset, _, rank, singular = np.linalg.lstsq(design, (xyz.mean(0) - xyz).ravel(), rcond=None)
    if rank < 3 or singular[-1] <= np.finfo(float).eps * len(design):
        raise ValueError("Pivot offset is ambiguous. Vary tilt as well as roll.")
    tips = rotations @ offset + xyz
    rotations, xyz = anchors(contacts)
    base = rotations @ offset + xyz
    camera = np.asarray([row["cam_depth_m"] for row in contacts], dtype=float)
    if camera.shape != base.shape or not np.isfinite(camera).all() or (camera[:, 2] <= 0).any():
        raise ValueError("Need finite optical XYZ in metres with positive depth for each corner")
    pairs = list(combinations(range(len(base)), 2))
    gaps = [abs(np.linalg.norm(camera[i] - camera[j]) - np.linalg.norm(base[i] - base[j])) for i, j in pairs]
    pose = align(camera, base)
    residuals = camera @ pose[:3, :3].T + pose[:3, 3] - base
    held_out = []
    for i in range(len(base)):
        keep = np.arange(len(base)) != i
        other = align(camera[keep], base[keep])
        held_out.append(1000 * np.linalg.norm(other[:3, :3] @ camera[i] + other[:3, 3] - base[i]))

    def rms_mm(errors):
        return 1000 * np.sqrt(np.mean(np.sum(errors**2, axis=1)))

    return {
        "offset_m": offset.tolist(),
        "T_base_cam": pose.tolist(),
        "pivot_condition": singular[0] / singular[-1],
        "pivot_rms_mm": rms_mm(tips - tips.mean(0)),
        "largest_distance_disagreement_mm": max(gaps) * 1000,
        "contact_indices": pairs[np.argmax(gaps)],
        "camera_rms_mm": rms_mm(residuals),
        "held_out_mm_fixed_fk": held_out,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    data = json.loads(parser.parse_args().file.read_text())
    print(json.dumps(fit(data["pivots"], data["contacts"]), indent=2, allow_nan=False))

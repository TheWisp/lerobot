"""Shared GPU geometry for recorded stages, camera previews and robot tracking.

Image correspondences use the network's current pixel prediction directly.
Reference reconstruction error is diagnostic evidence, not a pixel correction.
"""

import numpy as np
import torch

from .mose3_prediction import sample


def depth_points(depth, mask, xy, intrinsics):
    offsets = xy.new_tensor([[x, y] for y in (-1, 0, 1) for x in (-1, 0, 1)])
    around = (xy[:, None] + offsets).flatten(0, 1)
    z = sample(depth[..., None], around, mode="nearest")[:, 0].reshape(-1, 9)
    inside = sample(mask[..., None], around, mode="nearest")[:, 0].reshape(-1, 9) > 0.5
    valid = torch.isfinite(z).all(1) & (z > 0).all(1) & inside.all(1)
    valid &= z.max(1).values - z.min(1).values < 0.02
    center = z[:, 4]
    xyz = torch.cat(((xy - intrinsics[:2, 2]) / intrinsics.diag()[:2] * center[:, None], center[:, None]), 1)
    return xyz.nan_to_num(nan=0, posinf=0, neginf=0), valid


def rigid_fit(source, target, valid, *, threshold=0.005, min_inliers=12, trials=100):
    """Batched three-point hypotheses and consensus refit, entirely on the device."""

    def solve(a, b, weights):
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
        ca = (a * weights[..., None]).sum(-2)
        cb = (b * weights[..., None]).sum(-2)
        cov = (a - ca[..., None, :]).transpose(-1, -2) @ ((b - cb[..., None, :]) * weights[..., None])
        u, singular, vh = torch.linalg.svd(cov)
        correction = torch.ones_like(singular)
        correction[..., -1] = torch.linalg.det(vh.transpose(-1, -2) @ u.transpose(-1, -2))
        rotation = (vh.transpose(-1, -2) * correction[..., None, :]) @ u.transpose(-1, -2)
        translation = cb - (rotation @ ca[..., None]).squeeze(-1)
        return rotation, translation, singular

    # Invalid pairs have zero hypothesis probability except in the all-invalid
    # case, which still computes a finite result and fails the final gate.
    ids = torch.multinomial(valid.float() + 1e-12, trials * 3, replacement=True).reshape(trials, 3)
    r, t, s = solve(source[ids], target[ids], torch.ones_like(ids, dtype=source.dtype))
    residual = torch.linalg.vector_norm(source[None] @ r.transpose(-1, -2) + t[:, None] - target, dim=-1)
    inliers = (residual < threshold) & valid & (s[:, 1, None] > 1e-9)
    weights = inliers[inliers.sum(1).argmax()]
    for _ in range(2):
        r, t, s = solve(source, target, weights.float())
        errors = torch.linalg.vector_norm(source @ r.T + t - target, dim=-1)
        weights = (errors < threshold) & valid
    ok = (weights.sum() >= min_inliers) & (s[1] > 1e-9)
    pose = torch.eye(4, device=source.device)
    pose[:3, :3], pose[:3, 3] = r, t
    error = torch.where(weights, errors, torch.nan).nanmedian()
    return pose, ok, weights.sum(), error


def tracked_pixels(output, query):
    """Return current model pixels and reference reconstruction error.

    The reference reconstruction can deform independently of the target. Its
    error is not a shared offset: subtracting it moves target pixels off the
    object and corrupts the depth sampled at those correspondences.
    """
    height, width = output["tracks_pix_norm"].shape[2:4]
    pixels = torch.stack([sample(output["tracks_pix_norm"][0, i], query) for i in (0, -1)])
    pixels = pixels * (np.hypot(width, height) / 2) + query.new_tensor([width, height]) / 2 - 0.5
    error = torch.linalg.vector_norm(pixels[0] - query, dim=-1)
    return pixels[1], error


def measured_motion(reference_xyz, reference_valid, xy, visibility, depth, mask, intrinsics, config):
    """Fit corresponding external-depth points with the same gate on both sides.

    A small visible patch on an occluder must not replace the object's pose:
    require at least half of its initially valid correspondences as inliers.
    Returns device tensors; callers batch their diagnostic readback.
    """
    xyz, valid = measured_points(xy, visibility, depth, mask, intrinsics)
    return measured_motion_from_points(reference_xyz, reference_valid, xyz, valid, config)


def measured_points(xy, visibility, depth, mask, intrinsics):
    """Gather the current camera points before discarding the image and depth map."""
    xyz, valid = depth_points(depth, mask, xy, intrinsics)
    return xyz, valid & visibility & torch.isfinite(xy).all(1)


def measured_motion_from_points(reference_xyz, reference_valid, xyz, valid, config):
    """Fit the observed point pairs after sampling the current depth image."""
    valid = reference_valid & valid
    pose, ok, count, error = rigid_fit(
        reference_xyz,
        xyz,
        valid,
        threshold=config.registration_threshold_m,
        min_inliers=config.registration_min_inliers,
        trials=config.registration_trials,
    )
    ok &= count * 2 >= reference_valid.sum()
    return pose, ok, count, error, valid.sum()


def pose_disagreement(a, b):
    """Translation in metres and rotation in degrees, not ground-truth error."""
    distance = torch.linalg.vector_norm(a[:3, 3] - b[:3, 3])
    cosine = ((torch.trace(a[:3, :3] @ b[:3, :3].T) - 1) / 2).clamp(-1, 1)
    return distance, torch.rad2deg(torch.acos(cosine))

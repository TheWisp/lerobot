"""Convert predicted 3D tracks to robot scale, then fit one object motion.

The current frame may be occluded. Its depth is deliberately not sampled here:
this is an explicitly selected postprocessor, distinct from native model output.
Initial depth supplies scale only; measured shape never corrects model tracks.
"""

import torch

from .mose3_geometry import rigid_fit
from .mose3_prediction import sample


def metric_crop_prediction(
    output,
    query,
    reference_xyz,
    reference_valid,
    demo_k,
    live_k,
    crop_scale,
    demo_origin,
    live_origin,
    config,
):
    """Ground the existing crop match without sampling any live depth.

    Both crops use the demo calibration grid and equal pixel extents. Undo
    those transforms before unprojecting; only the initial demo supplies scale.
    """
    local = torch.stack([sample(output["tracks_local"][0, i], query) for i in (0, -1)])
    height, width = output["tracks_local"].shape[2:4]
    valid = reference_valid & torch.isfinite(local).all((0, 2)) & (local[..., 2] > 0).all(0)
    valid &= torch.isfinite(reference_xyz).all(1) & (reference_xyz[:, 2] > 0)
    scale = (reference_xyz[:, 2] / local[0, :, 2]).masked_fill(~valid, torch.nan).nanmedian()
    pixels = local[..., :2] / local[..., 2:] * output["track_focal"][0].float()
    pixels += query.new_tensor([width, height]) / 2 - 0.5
    demo_xy = (pixels[0] + 0.5) * crop_scale + demo_origin - 0.5
    canonical_live = (pixels[1] + 0.5) * crop_scale + live_origin - 0.5
    live_xy = (canonical_live - demo_k[:2, 2]) / demo_k.diag()[:2] * live_k.diag()[:2] + live_k[:2, 2]
    metric = []
    for i, (xy, k) in enumerate(((demo_xy, demo_k), (live_xy, live_k))):
        z = local[i, :, 2:] * scale
        metric.append(torch.cat(((xy - k[:2, 2]) / k.diag()[:2] * z, z), -1))
    valid &= torch.isfinite(metric[0]).all(1) & torch.isfinite(metric[1]).all(1)
    return rigid_fit(
        metric[0].nan_to_num(),
        metric[1].nan_to_num(),
        valid,
        threshold=config.registration_threshold_m,
        min_inliers=config.registration_min_inliers,
        trials=config.registration_trials,
    )


def metric_prediction(output, query, reference_xyz, reference_valid, intrinsics, image_size, config):
    """Return reference-camera → current-camera motion, in metres, on the GPU."""
    local = torch.stack([sample(output["tracks_local"][0, i], query) for i in (0, -1)])
    height, width = output["tracks_local"].shape[2:4]
    return metric_from_samples(
        local,
        output["track_focal"][0].float(),
        (width, height),
        reference_xyz,
        reference_valid,
        intrinsics,
        image_size,
        config,
    )


def metric_from_samples(
    local, focal, model_size, reference_xyz, reference_valid, intrinsics, image_size, config
):
    """Fit the same metric motion from live or saved query samples."""
    size = local.new_tensor(model_size)
    scale_xy = local.new_tensor(image_size) / size
    valid = reference_valid & torch.isfinite(local).all((0, 2)) & (local[..., 2] > 0).all(0)
    valid &= torch.isfinite(reference_xyz).all(1) & (reference_xyz[:, 2] > 0)
    depth_scale = (reference_xyz[:, 2] / local[0, :, 2]).masked_fill(~valid, torch.nan).nanmedian()
    pixels = local[..., :2] / local[..., 2:] * focal + size / 2 - 0.5
    native = (pixels + 0.5) * scale_xy - 0.5
    z = local[..., 2:] * depth_scale
    metric = torch.cat(((native - intrinsics[:2, 2]) / intrinsics.diag()[:2] * z, z), -1)
    # Fit the two predicted clouds themselves. Adding predicted displacement to
    # measured reference XYZ would introduce an unrequested shape correction.
    valid &= torch.isfinite(metric).all((0, 2))
    pose, ok, count, error = rigid_fit(
        metric[0].nan_to_num(),
        metric[1].nan_to_num(),
        valid,
        threshold=config.registration_threshold_m,
        min_inliers=config.registration_min_inliers,
        trials=config.registration_trials,
    )
    return pose, ok, count, error

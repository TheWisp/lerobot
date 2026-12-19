"""Project MoSE3's native local motion without consulting measured depth."""

import torch
import torch.nn.functional as functional


def sample(field, xy, *, mode="bilinear"):
    """Sample an H×W×C device field without reading intermediate results back."""
    height, width = field.shape[:2]
    grid = xy / xy.new_tensor([width - 1, height - 1]) * 2 - 1
    return functional.grid_sample(
        field.permute(2, 0, 1)[None].float(), grid[None, :, None], align_corners=True, mode=mode
    )[0, :, :, 0].T


def prediction_geometry(output, query, landmark_ids, *, query_valid=None):
    """Rigidity-weighted local rotations, projected into the model image.

    All fits and projections stay on the model device. Axes have a display-only
    length of 18 model pixels; no metric depth, mask or visibility gate is used.
    """
    source = sample(output["tracks_local"][0, 0], query)
    target = sample(output["tracks_local"][0, -1], query)
    embedding = sample(output["rigidity_emb"][0, 0], query)
    height, width = output["tracks_local"].shape[2:4]
    return geometry_from_samples(
        source,
        target,
        embedding,
        landmark_ids,
        output["track_focal"][0].float(),
        (width, height),
        query_valid,
    )


def geometry_from_samples(source, target, embedding, landmark_ids, focal, model_size, query_valid=None):
    """Derive local axes for any subset of the original queries, live or recorded."""
    finite = torch.isfinite(source).all(1) & torch.isfinite(target).all(1) & torch.isfinite(embedding).all(1)
    if query_valid is not None:
        finite &= query_valid
    source = source.nan_to_num(nan=0, posinf=0, neginf=0)
    target = target.nan_to_num(nan=0, posinf=0, neginf=0)
    embedding = functional.normalize(embedding.nan_to_num(nan=0, posinf=0, neginf=0), dim=1)
    logits = embedding[landmark_ids] @ embedding.T / 0.01
    weights = logits.masked_fill(~finite[None], -1e9).softmax(-1) * finite[None]
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
    a, b = weights @ source, weights @ target
    cov = (source[None] - a[:, None]).transpose(-1, -2) @ (weights[..., None] * (target[None] - b[:, None]))
    u, singular, vh = torch.linalg.svd(cov)
    correction = torch.ones_like(singular)
    correction[:, -1] = torch.linalg.det(vh.transpose(-1, -2) @ u.transpose(-1, -2))
    rotation = (vh.transpose(-1, -2) * correction[:, None]) @ u.transpose(-1, -2)
    origin = target[landmark_ids]
    length = 18 * origin[:, 2] / focal[0]
    nodes = torch.cat(
        (origin[:, None], origin[:, None] + rotation.transpose(-1, -2) * length[:, None, None]), 1
    )
    axes = nodes[..., :2] / nodes[..., 2:].clamp_min(1e-6) * focal + source.new_tensor(model_size) / 2 - 0.5
    valid = finite[landmark_ids] & (finite.sum() >= 3)
    valid &= singular[:, 1] > torch.maximum(singular[:, 0] * 1e-4, singular.new_tensor(1e-12))
    valid &= torch.isfinite(axes).all((1, 2)) & (nodes[..., 2] > 0).all(1)
    poses = torch.eye(4, device=source.device).expand(len(landmark_ids), 4, 4).clone()
    poses[:, :3, :3], poses[:, :3, 3] = rotation, origin
    return axes, valid, poses, length, target

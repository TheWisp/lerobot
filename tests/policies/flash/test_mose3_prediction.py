"""Native local motion preserves independent rotations without metric inputs."""

import pytest
import torch

from lerobot.policies.flash.mose3_prediction import prediction_geometry


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
    ],
)
def test_two_parts_keep_different_rotations_even_when_hidden(device):
    y, x = torch.meshgrid(torch.arange(8, device=device), torch.arange(12, device=device), indexing="ij")
    source = torch.stack(((x - 6) / 40, (y - 4) / 40, torch.ones_like(x)), -1).float()
    rotation = source.new_tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    target = source.clone()
    target[:, 6:] = source[:, 6:] @ rotation.T + source.new_tensor([0.1, 0, 0])
    embedding = torch.stack((x < 6, x >= 6), -1).float()
    output = {
        "tracks_local": torch.stack((source, target))[None],
        "rigidity_emb": torch.stack((embedding, embedding))[None],
        "track_focal": source.new_tensor([[40, 40]]),
        "visibility_logits": torch.full((1, 2, 8, 12), -1.0, device=device),
    }
    query = torch.stack((x, y), -1).flatten(0, 1).float()
    ids = torch.tensor([3 * 12 + 2, 3 * 12 + 9], device=device)
    axes, valid, poses, lengths, points = prediction_geometry(output, query, ids)
    assert valid.all() and poses.device.type == device
    torch.testing.assert_close(poses[0, :3, :3], torch.eye(3, device=device), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(poses[1, :3, :3], rotation, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(poses[:, :3, 3], target.flatten(0, 1)[ids])
    torch.testing.assert_close(points, target.flatten(0, 1))
    torch.testing.assert_close(lengths, torch.full_like(lengths, 18 / 40))
    expected_pixels = points[ids, :2] / points[ids, 2:] * 40 + source.new_tensor([5.5, 3.5])
    torch.testing.assert_close(axes[:, 0], expected_pixels)
    # Untransferred queries must not contribute to the orientation of a valid
    # transferred landmark, even when MoSE3 assigns them the same rigidity group.
    output["rigidity_emb"] = torch.ones_like(output["rigidity_emb"])
    _, mapped_valid, mapped_poses, _, _ = prediction_geometry(
        output, query, ids, query_valid=(x < 6).flatten()
    )
    assert mapped_valid.tolist() == [True, False]
    torch.testing.assert_close(mapped_poses[0, :3, :3], torch.eye(3, device=device), atol=1e-5, rtol=1e-5)
    # A line does not determine all rotations; no fabricated frame should survive.
    output["tracks_local"][..., 1] = 0
    _, valid, _, _, _ = prediction_geometry(output, query, ids)
    assert not valid.any()

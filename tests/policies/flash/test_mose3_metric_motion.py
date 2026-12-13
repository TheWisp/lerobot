"""Known metric motion remains measurable when the target visibility is zero."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.policies.flash.mose3_metric_motion import metric_prediction


@pytest.mark.parametrize("source_valid", [True, False])
def test_metric_displacement_uses_initial_depth_not_occluder_depth(source_valid):
    width, height = 16, 12
    focal = 20.0
    k = torch.tensor([[focal, 0, width / 2 - 0.5], [0, focal, height / 2 - 0.5], [0, 0, 1]])
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    pixels = torch.stack((x, y), -1).float()
    z = 0.4 + x[..., None] * 0.001
    xyz = torch.cat(((pixels - k[:2, 2]) / k.diag()[:2] * z, z), -1)
    angle = np.deg2rad(7)
    rotation = torch.tensor(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]],
        dtype=torch.float32,
    )
    translation = torch.tensor([0.013, -0.008, 0.021])
    target = xyz @ rotation.T + translation
    model_units_per_m = 3.7
    output = {
        "tracks_local": torch.stack([xyz, target])[None] * model_units_per_m,
        "track_focal": torch.tensor([[focal, focal]]),
        "visibility_logits": torch.full((1, 2, height, width), -20.0),
    }
    config = SimpleNamespace(
        registration_threshold_m=0.005, registration_min_inliers=12, registration_trials=100
    )
    pose, ok, _, error = metric_prediction(
        output,
        pixels.reshape(-1, 2),
        xyz.reshape(-1, 3),
        torch.full((width * height,), source_valid),
        k,
        (width, height),
        config,
    )
    assert bool(ok) == source_valid
    if source_valid:
        torch.testing.assert_close(pose[:3, :3], rotation, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pose[:3, 3], translation, atol=1e-5, rtol=1e-5)
        assert error < 1e-6


def test_robot_scale_does_not_replace_predicted_shape_with_measured_shape():
    """Known rotation of a reconstructed cloud, independently of measured X/Y."""
    width, height, focal = 16, 12, 20.0
    k = torch.tensor([[focal, 0, 7.5], [0, focal, 5.5], [0, 0, 1]])
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    query = torch.stack((x, y), -1).float()
    measured = torch.cat(((query - k[:2, 2]) / focal, torch.ones(height, width, 1)), -1)
    reconstructed = measured.clone()
    reconstructed[..., 0] *= 1.4
    reconstructed[..., 1] += reconstructed[..., 0] * 0.3
    angle = np.deg2rad(17)
    rotation = torch.tensor(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]],
        dtype=torch.float32,
    )
    translation = torch.tensor([0.01, -0.02, 0.03])
    output = {
        "tracks_local": torch.stack((reconstructed, reconstructed @ rotation.T + translation))[None],
        "track_focal": torch.tensor([[focal, focal]]),
    }
    pose, ok, _, _ = metric_prediction(
        output,
        query.reshape(-1, 2),
        measured.reshape(-1, 3),
        torch.ones(width * height, dtype=torch.bool),
        k,
        (width, height),
        SimpleNamespace(registration_threshold_m=0.005, registration_min_inliers=12, registration_trials=100),
    )
    assert ok
    torch.testing.assert_close(pose[:3, :3], rotation, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(pose[:3, 3], translation, atol=1e-5, rtol=1e-5)

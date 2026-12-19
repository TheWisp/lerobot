"""Independent depth, image-coordinate and cache checks for preview/Apply parity."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.policies.flash.mose3_geometry import measured_motion, tracked_pixels
from lerobot.policies.flash.mose3_recorded_depth import prepare_depth_bundle, save_recorded_bundle
from lerobot.policies.flash.observations import RGBDFrame
from lerobot.policies.flash.vision_config import VisionPipelineConfig


def test_reference_reconstruction_error_does_not_shift_target_correspondence():
    height, width = 30, 40
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    grid = torch.stack((x, y), -1).float()
    # The target is translated one pixel right. The independently reconstructed
    # reference has an error; it must not change that target correspondence.
    predicted = torch.stack((grid + torch.tensor([3, 2]), grid + torch.tensor([1, 0])))
    output = {
        "tracks_pix_norm": (
            (predicted + 0.5 - torch.tensor([width, height]) / 2) / (np.hypot(width, height) / 2)
        )[None]
    }
    query = grid[5:25:2, 5:25:2].reshape(-1, 2)
    xy, bias = tracked_pixels(output, query)
    torch.testing.assert_close(xy, query + torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(bias, torch.full_like(bias, np.sqrt(13)))
    k = torch.tensor([[100.0, 0, 20], [0, 100, 15], [0, 0, 1]])
    reference = torch.cat(((query - k[:2, 2]) / 100, torch.ones(len(query), 1)), 1)
    pose, ok, _, _, _ = measured_motion(
        reference,
        torch.ones(len(query), dtype=torch.bool),
        xy,
        torch.ones(len(query), dtype=torch.bool),
        torch.ones(height, width),
        torch.ones(height, width),
        k,
        VisionPipelineConfig(),
    )
    assert ok
    torch.testing.assert_close(pose[:3, 3], torch.tensor([0.01, 0, 0]), atol=1e-6, rtol=0)


def test_saved_visible_ring_keeps_external_depth_support():
    """Real ring capture: correcting target pixels with source error broke the fit."""
    path = Path(__file__).parents[2] / "fixtures/flash/mose3-visible-ring.npz"
    with np.load(path, allow_pickle=False) as saved:
        data = {key: torch.from_numpy(saved[key]) for key in saved.files}
    xy, reconstruction_error = tracked_pixels(data, data["query"])
    height, width = data["tracks_pix_norm"].shape[2:4]
    xy = (xy + 0.5) * data["image_size"] / torch.tensor([width, height]) - 0.5
    with torch.random.fork_rng():
        torch.manual_seed(0)
        _, accepted, count, residual, _ = measured_motion(
            data["reference_xyz"],
            data["reference_valid"],
            xy,
            data["visibility"],
            data["depth"],
            data["mask"].float(),
            data["intrinsics"],
            VisionPipelineConfig(),
        )
    assert reconstruction_error.median() > 8  # The saved failure exercises the correction.
    assert accepted, f"Visible ring lost depth support: {count} inliers"
    assert residual < 0.005


def test_small_consistent_patch_cannot_replace_majority_of_object():
    y, x = torch.meshgrid(torch.arange(10, 30), torch.arange(10, 30), indexing="ij")
    xy = torch.stack((x, y), -1).float().reshape(-1, 2)
    xyz = torch.cat((xy / 100, torch.ones(len(xy), 1)), 1)
    visible = torch.arange(len(xy)) < 80
    pose, ok, count, error, accepted = measured_motion(
        xyz,
        torch.ones(len(xy), dtype=torch.bool),
        xy,
        visible,
        torch.ones(40, 40),
        torch.ones(40, 40),
        torch.diag(torch.tensor([100.0, 100.0, 1.0])),
        VisionPipelineConfig(),
    )
    assert not ok and accepted == 80 and count == 80
    assert float(error) < 1e-6  # A low fit residual alone is insufficient.


def test_recorded_depth_uses_selected_provider_and_reuses_captures_across_stages(tmp_path):
    frame = RGBDFrame(
        0,
        np.zeros((20, 30, 3), np.uint8),
        np.ones((20, 30), np.float32),
        np.eye(3),
        1.0,
        np.eye(4),
        0.0,
        0.0,
        "recorded",
    )
    later = replace(frame, frame_id=1, rgb=np.ones_like(frame.rgb))
    bundle = tmp_path / "stage.npz"
    save_recorded_bundle(bundle, [0, 1], [frame, later], None)
    calls = []

    class Depth:
        def predict(self, inputs):
            calls.append(inputs)
            return SimpleNamespace(depth_m=np.full((20, 30), 2.0, np.float32))

    selected = prepare_depth_bundle(bundle, Depth(), "lingbot", cache_root=tmp_path / "cache")
    with np.load(selected) as stored:
        assert str(stored["depth_source"]) == "lingbot"
        np.testing.assert_allclose(stored["depth"], 2.0)
    in_memory = prepare_depth_bundle(
        bundle, Depth(), "lingbot", cache_root=tmp_path / "cache", in_memory=True
    )
    with np.load(selected) as stored:
        for key in ("rgb", "frame_ids", "depth", "intrinsics"):
            np.testing.assert_array_equal(in_memory[key], stored[key])
    assert len(calls) == 2
    # A different stage/document bundle selects the same recorded capture.
    next_bundle = tmp_path / "other-stage.npz"
    save_recorded_bundle(next_bundle, [1], [later], None)
    prepare_depth_bundle(next_bundle, Depth(), "lingbot", cache_root=tmp_path / "cache")
    assert len(calls) == 2
    with np.load(bundle) as original:
        np.testing.assert_allclose(original["depth"], 1.0)
    with pytest.raises(ValueError, match="no recorded stereo"):
        prepare_depth_bundle(bundle, Depth(), "foundation_stereo", cache_root=tmp_path / "cache")

"""Known camera coordinates through the actual model sampler and back."""

import numpy as np
import pytest
import torch

from lerobot.policies.flash.mose3_demo_session import MoSE3DemoSession


@pytest.mark.parametrize(
    "width,height,expected",
    [
        (1280, 720, (518, 294)),
        (848, 480, (518, 294)),
        (1280, 960, (518, 392)),
        (1920, 1200, (518, 322)),
        (720, 1280, (294, 518)),
        (641, 481, (518, 392)),
    ],
)
def test_model_samples_camera_pixels_at_one_pitch(width, height, expected):
    # Encode original camera coordinates in the image. A round trip alone
    # would also pass for an invertible stretch.
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    rgb = torch.stack((x, y, x * 0)).float()
    image = MoSE3DemoSession.full_image(None, rgb)
    w, h = expected
    assert image.shape == (3, h, w)
    pitch = min(width / w, height / h)
    for source, target, line in (
        (width, w, image[0, h // 2]),
        (height, h, image[1, :, w // 2]),
    ):
        expected_pixels = (torch.arange(target) + 0.5 - target / 2) * pitch + source / 2 - 0.5
        torch.testing.assert_close(line, expected_pixels, atol=0.001, rtol=0)


def test_landmarks_mask_and_crop_use_the_same_camera_pixels():
    from lerobot.policies.flash.mose3_window import ImageGrid, LiveWindow

    grid = ImageGrid((1280, 960))
    # The 4:3 camera loses a fractional strip on each side. Its centre stays fixed.
    xy = np.array([[639.5, 479.5], [759.5, 479.5], [639.5, 599.5]])
    model_xy = grid.to_model(xy)
    np.testing.assert_allclose(model_xy, [[258.5, 195.5], [307.5, 195.5], [258.5, 244.5]])
    np.testing.assert_allclose(grid.to_camera(model_xy), xy)
    edge = torch.tensor([[0.0, 480.0], [8.0, 480.0], [1279.0, 480.0]])
    assert grid.contains(grid.to_model(edge)).tolist() == [False, True, False]
    mask = np.zeros((960, 1280), bool)
    mask[470:490, 630:650] = True
    window = LiveWindow()
    window.update([mask])
    x, y, right, bottom = window.region
    assert (right - x, bottom - y) == (336, 252)
    assert x < 258.5 < right and y < 195.5 < bottom
    full = torch.zeros(3, 392, 518)
    assert window.crop([full])[0].shape == (3, 252, 336)
    with pytest.raises(ValueError, match="full image grid"):
        window.crop([torch.zeros(3, 294, 518)])


def test_cropped_model_motion_uses_original_camera_rays():
    from types import SimpleNamespace

    from lerobot.policies.flash.mose3_metric_motion import metric_prediction

    # A 4:3 camera sees a plane at 1 m. A 1/4 turn around the optical axis
    # produces no translation, even in an off-centre 336 by 252 crop.
    k = torch.tensor([[960, 0, 639.5], [0, 960, 479.5], [0, 0, 1.0]])
    region = (42, 84, 378, 336)
    y, x = torch.meshgrid(torch.arange(252), torch.arange(336), indexing="ij")
    xy = torch.stack((x, y), -1).float()
    principal = torch.tensor([258.5 - 42, 195.5 - 84])
    xyz = torch.cat(((xy - principal) / 392, torch.ones(252, 336, 1)), -1)
    rotation = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    local = torch.stack([xyz, xyz @ rotation.T])
    local[..., :2] += (principal - torch.tensor([167.5, 125.5])) / 392
    output = {"tracks_local": local[None], "track_focal": torch.tensor([[392.0, 392.0]])}
    query = xy[48:170:12, 140:256:12].reshape(-1, 2)
    pose, ok, _, _ = metric_prediction(
        output,
        query,
        xyz[query[:, 1].long(), query[:, 0].long()],
        torch.ones(len(query), dtype=torch.bool),
        k,
        (1280, 960),
        SimpleNamespace(registration_threshold_m=0.005, registration_min_inliers=12, registration_trials=100),
        region=region,
    )
    assert ok
    torch.testing.assert_close(pose[:3, :3], rotation, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(pose[:3, 3], torch.zeros(3), atol=1e-5, rtol=0)

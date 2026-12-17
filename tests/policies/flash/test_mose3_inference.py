"""Compare accelerated camera inputs with their original implementations."""

import numpy as np
import pytest
import torch

from lerobot.policies.flash.depth_enhancement import FoundationStereoDepth, _TensorRtSession


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA stereo preprocessing")
@pytest.mark.parametrize("width", [640, 848])
def test_ir_upload_matches_normalized_engine_input(width):
    # Non-contiguous, read-only camera crop containing every possible input value.
    image = np.arange(4 * 900, dtype=np.uint8).reshape(4, 900)[:, 13 : width + 13]
    image.setflags(write=False)
    session = _TensorRtSession.__new__(_TensorRtSession)
    session.torch = torch
    session._normalized = session._normalization_table()
    actual = session._infrared_input(image)
    assert actual.is_contiguous()
    np.testing.assert_array_equal(actual.cpu().numpy(), FoundationStereoDepth._image(image))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA MoSE3 inference")
@pytest.mark.parametrize("frames", [4, 8])
def test_live_rotation_matches_pinned_model(frames):
    pytest.importorskip("triton")
    pos_embed = pytest.importorskip("mose3.models.layers.pos_embed")
    from lerobot.policies.flash import mose3_rope

    generator = torch.Generator(device="cuda").manual_seed(492)
    rope = pos_embed.RoPE2D()
    with torch.inference_mode():
        # Alternate a strided per-image QKV projection and contiguous cross-image attention.
        qkv = torch.randn(frames, 341, 3, 16, 64, device="cuda", dtype=torch.bfloat16, generator=generator)
        query = qkv[:, :, 0].transpose(1, 2)
        positions = torch.randint(0, 25, (frames, 341, 2), device="cuda", generator=generator)
        inputs = [
            (query, positions),
            (qkv[:, :, 1].reshape(1, -1, 16, 64).transpose(1, 2).contiguous(), positions.reshape(1, -1, 2)),
        ]
        expected = [rope(tokens, coords) for tokens, coords in inputs]
        mose3_rope.install(rope)
        for (tokens, coords), value in zip(inputs, expected, strict=True):
            actual = rope(tokens, coords)
            assert rope.forward.__func__ is mose3_rope._forward
            torch.testing.assert_close(actual, value, rtol=0, atol=0)


def test_cached_window_keeps_frame_order_and_invalidates_on_growth():
    from types import SimpleNamespace

    from lerobot.policies.flash.mose3_window import LiveWindow

    class Encoder(torch.nn.Module):
        def forward(self, images, *, is_training):
            return {"x_norm_patchtokens": 2 * images}

    class Model:
        base = SimpleNamespace(encoder=Encoder())

        def __call__(self, batch, query_frame_idx):
            return self.base.encoder(batch[0], is_training=True)["x_norm_patchtokens"]

    window = LiveWindow()
    mask = np.zeros((294, 518), bool)
    mask[100:140, 220:300] = True
    window.update([mask])
    first = window.region
    model = Model()
    for ids in ([1, 2, 3, 4], [1, 2, 4, 5]):
        images = torch.tensor(ids)[None, :, None]
        torch.testing.assert_close(window.predict(model, ids, images), 2 * images[0])
    assert window.hits == 2
    window.update([])
    assert window.region == first
    mask[:20, :30] = True
    window.update([mask])
    assert window.region[:2] == (0, 0)
    assert window.region[2:] == first[2:]
    assert not window.features
    images = images + 20
    torch.testing.assert_close(window.predict(model, ids, images), 2 * images[0])
    assert window.hits == 0
    # A later uncropped inference must not be intercepted.
    torch.testing.assert_close(model(images, 0), 2 * images[0])


def test_live_stereo_crop_shares_origin_and_falls_back_outside_coverage():
    from unittest.mock import Mock

    from lerobot.policies.flash.depth_enhancement import DepthInput, LiveStereoWindow, StereoInput

    k = np.array([[600.0, 0, 424], [0, 600.0, 240], [0, 0, 1]])
    left = np.arange(480 * 848, dtype=np.uint8).reshape(480, 848)
    stereo = StereoInput(left, left + 1, k.copy(), np.eye(4), 0.05)
    frame = DepthInput(np.zeros((480, 848, 3), np.uint8), np.zeros_like(left), k, stereo)
    full, small = Mock(), Mock()
    region = (168, 84, 350, 210)
    source = LiveStereoWindow(full, small, lambda: region)
    source.predict(frame)
    crop = small.predict.call_args.args[0].stereo
    x, y = source.origin
    np.testing.assert_array_equal(crop.left, left[y : y + 384, x : x + 640])
    np.testing.assert_array_equal(crop.right, crop.left + 1)
    np.testing.assert_allclose(crop.left_intrinsics[:2, 2], k[:2, 2] - [x, y])
    np.testing.assert_array_equal(stereo.left_intrinsics, k)
    region = (0, 0, 518, 294)
    source.predict(frame)
    full.predict.assert_called_once_with(frame)

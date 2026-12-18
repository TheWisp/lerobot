"""Check the live MoSE3 optimizations against the original inference operations."""

from copy import deepcopy

import pytest
import torch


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA MoSE3 inference")
def test_live_projection_precision_preserves_normalization_and_output_head():
    pytest.importorskip("mose3.models.layers.pos_embed")
    from lerobot.policies.flash.mose3_session import _prepare_live_inference

    model = torch.nn.Module()
    model.track_decoder = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.LayerNorm(8))
    model.track_head = torch.nn.Linear(8, 2)
    images = torch.arange(32, device="cuda", dtype=torch.float32).reshape(4, 8) / 32

    def predict(net):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features = net.track_decoder(images)
        return net.track_head(features.float())

    with torch.inference_mode():
        expected = predict(deepcopy(model).cuda())
        _prepare_live_inference(model)
        assert model.track_decoder[0].weight.device.type == "cuda"
        assert model.track_decoder[0].weight.dtype == torch.bfloat16
        assert model.track_decoder[1].weight.dtype == model.track_head.weight.dtype == torch.float32
        torch.testing.assert_close(predict(model.cuda()), expected, rtol=0, atol=0)

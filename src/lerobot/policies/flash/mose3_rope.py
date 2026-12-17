"""Optional fused 2D rotary position encoding for the pinned MoSE3 inference model."""

import logging

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(
    tokens,
    positions,
    cosine,
    sine,
    output,
    length,
    batch_stride,
    head_stride,
    token_stride,
    pos_batch,
    pos_token,
    pos_axis,
    heads: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
):
    # Each block covers whole heads. A head has two coordinate axes, each
    # split again into the two components of a rotation.
    index = tl.program_id(0) * block + tl.arange(0, block)
    row = index // width
    batch = row // (length * heads)
    head = row // length % heads
    token = row % length
    channel = index % width
    axis = channel // (width // 2)
    coord = tl.load(positions + batch * pos_batch + token * pos_token + axis * pos_axis)
    valid = (coord >= 0) & (coord < length)
    table = coord * (width // 2) + channel % (width // 2)
    base = batch * batch_stride + head * head_stride + token * token_stride
    value = tl.load(tokens + base + channel)
    partner = tl.load(tokens + base + (channel ^ (width // 4)))
    rotated = tl.where(channel % (width // 2) < width // 4, -partner, partner)
    # Round each product as in eager Torch. Fusing the multiply and add
    # instead would change the logits used to decide visibility.
    left = (value.to(tl.float32) * tl.load(cosine + table, valid, float("nan")).to(tl.float32)).to(
        value.dtype
    )
    right = (rotated.to(tl.float32) * tl.load(sine + table, valid, float("nan")).to(tl.float32)).to(
        value.dtype
    )
    tl.store(output + index, left.to(tl.float32) + right.to(tl.float32))


def _forward(self, tokens, positions):
    batch, heads, length, width = tokens.shape
    if (
        not tokens.is_cuda
        or tokens.dtype != torch.bfloat16
        or tokens.stride(-1) != 1
        or width not in (32, 64, 128)
        or heads * width % 256
        or positions.shape != (batch, length, 2)
        or positions.device != tokens.device
        or positions.dtype != torch.int64
        or not torch.is_inference_mode_enabled()
    ):
        return type(self).forward(self, tokens, positions)
    cos, sin = self.get_cos_sin(width // 2, length, tokens.device, tokens.dtype)
    output = torch.empty(tokens.shape, dtype=tokens.dtype, device=tokens.device)
    try:
        _rotate[(tokens.numel() // 256,)](
            tokens,
            positions,
            cos,
            sin,
            output,
            length,
            *tokens.stride()[:3],
            *positions.stride(),
            heads,
            width,
            256,
            enable_fp_fusion=False,
        )
    except Exception:
        logging.getLogger(__name__).warning("Using the original MoSE3 position encoder", exc_info=True)
        del self.forward
        return self(tokens, positions)
    return output


def install(model):
    from mose3.models.layers.pos_embed import RoPE2D

    for module in model.modules():
        if type(module) is RoPE2D:
            module.forward = _forward.__get__(module)

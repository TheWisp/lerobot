"""Causal context selection retains visible RGB without retaining model outputs."""

import pytest
import torch

from lerobot.policies.flash.mose3_context import MoSE3Context


@pytest.mark.parametrize("strategy", ["recent", "visible_memory", None])
def test_memory_outlives_occlusion_without_growing_or_repeating_inputs(strategy):
    context = MoSE3Context() if strategy is None else MoSE3Context(4, strategy)
    retained = None
    for frame in range(1, 101):
        image = torch.full((3, 2, 2), float(frame))
        context.append(frame, image)
        selected = context.inputs()
        ids = [i for i, _ in selected]
        assert ids == sorted(set(ids)) and ids[-1] == frame and len(ids) <= 3
        if frame == 3:
            retained = image
        if frame >= 6:
            assert ids == (
                [3, frame - 1, frame] if strategy == "visible_memory" else list(range(frame - 2, frame + 1))
            )
            if strategy == "visible_memory":
                assert selected[0][1] is retained
        context.observe(frame <= 3)
        assert len(context.recent) <= 3
    context.clear()
    assert not context.recent and context.memory is None


@pytest.mark.parametrize("size", [2, 3, 4, 8])
def test_startup_and_duplicate_memory_use_available_unique_images(size):
    context = MoSE3Context(size, "visible_memory")
    for frame in range(1, 12):
        context.append(frame, torch.zeros(3, 2, 2))
        ids = [i for i, _ in context.inputs()]
        assert ids == list(range(max(1, frame - size + 2), frame + 1))
        context.observe(True)
    with pytest.raises(ValueError, match="capture order"):
        context.append(11, torch.zeros(3, 2, 2))


def test_live_switch_releases_memory_but_preserves_recent_images():
    context = MoSE3Context(strategy="visible_memory")
    for frame in range(1, 8):
        context.append(frame, torch.full((3, 2, 2), float(frame)))
        context.observe(frame <= 2)
    assert [i for i, _ in context.inputs()] == [2, 6, 7]
    recent = list(context.recent)
    context.set_strategy("recent")
    assert context.memory is None
    assert [i for i, _ in context.inputs()] == [5, 6, 7]
    assert all(a is b for (_, a), (_, b) in zip(context.inputs(), recent, strict=True))
    context.set_strategy("visible_memory")
    assert context.memory is None
    context.observe(False)
    assert context.memory is None
    context.append(8, torch.zeros(3, 2, 2))
    context.observe(True)
    assert context.memory[0] == 8
    with pytest.raises(ValueError, match="Unknown"):
        context.set_strategy("invalid")
    assert context.memory[0] == 8

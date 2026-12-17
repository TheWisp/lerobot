"""Causal context selection retains visible RGB without retaining model outputs."""

from types import SimpleNamespace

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


@pytest.mark.parametrize(
    "size, memories, expected, retained",
    [
        (4, (2, 4), [1, 4, 11, 12], [4]),
        (4, (4, 2), [1, 4, 11, 12], [4]),
        (4, (2, 11), [1, 2, 11, 12], [2, 11]),
        (8, (2, 4), [1, 2, 4, 8, 9, 10, 11, 12], [2, 4]),
        (8, (2, 2), [1, 2, 7, 8, 9, 10, 11, 12], [2]),
        (8, (None, None), [1, 6, 7, 8, 9, 10, 11, 12], []),
    ],
)
def test_objects_share_one_chronological_model_input(size, memories, expected, retained):
    calls = []

    def model(batch, query_frame_idx):
        assert query_frame_idx == 0
        calls.append(batch[0, :, 0, 0, 0].tolist())
        return {}

    images = {i: torch.full((3, 1, 1), float(i)) for i in range(1, 13)}
    contexts = [MoSE3Context(size, "visible_memory") for _ in memories]
    for context, last_visible in zip(contexts, memories, strict=True):
        for i in range(2, 12):
            context.append(i, images[i])
            context.observe(i == last_visible)
    shared = [context.memory for context in contexts if context.memory is not None]
    predictions = {}
    for context in contexts:
        result = context.infer(
            model, (1, images[1]), 12, images[12], memories=shared, predictions=predictions
        )
        assert result.frame_ids == expected
        assert result.retained_ids == retained
    assert calls == [expected]


@pytest.mark.parametrize("size", [4, 8])
def test_reusing_encoded_images_keeps_full_inputs_and_releases_the_last_window(size):
    encoded = []

    class Encoder(torch.nn.Module):
        def forward(self, images, *, is_training):
            encoded.append(len(images))
            return {"x_norm_patchtokens": images.square()}

    class Model:
        base = SimpleNamespace(encoder=Encoder())

        def __call__(self, batch, query_frame_idx):
            return self.base.encoder(batch[0] + 1, is_training=True)["x_norm_patchtokens"]

    model = Model()
    cached = MoSE3Context(size, "visible_memory", reuse_encoder=True)
    baseline = MoSE3Context(size, "visible_memory")
    for start in [0, 100]:
        images = [torch.full((3, 2, 2), float(start + i)) for i in range(size + 3)]
        for i, image in enumerate(images[1:], 1):
            full = baseline.infer(model, (0, images[0]), i, image)
            actual = cached.infer(model, (0, images[0]), i, image)
            torch.testing.assert_close(actual.output, full.output, rtol=0, atol=0)
            assert actual.frame_ids == full.frame_ids
            assert len(cached.encoder_cache) == len(full.frame_ids)
            for context in (baseline, cached):
                context.observe(i == 1)
        assert encoded[-2:] == [size, 2]
        for context in (baseline, cached):
            context.clear()
        assert not cached.encoder_cache

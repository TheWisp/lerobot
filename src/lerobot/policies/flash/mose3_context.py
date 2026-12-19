"""Bounded causal RGB context; the original query image is owned by the session."""

from collections import deque
from dataclasses import dataclass
from itertools import pairwise


@dataclass
class RGBPrediction:
    frame_ids: list[int]
    images: list
    retained_ids: list[int]
    output: dict

    def check_frame(self, frame):
        if self.frame_ids[-1] != frame.frame_id:
            raise ValueError("MoSE3 prediction and RGB-D observation must use the same capture")


def assert_live_frame_order(frame_ids, current_frame_id):
    """Guard the complete live window, including its initial query image.

    Cross-scene demo matching has separate capture IDs and is not a live window.
    Raise explicitly so this invariant also runs under optimized Python.
    """
    if (
        not frame_ids
        or frame_ids[-1] != current_frame_id
        or any(earlier >= later for earlier, later in pairwise(frame_ids))
    ):
        raise AssertionError(
            "MoSE3 live input frames must be unique and strictly chronological, "
            f"ending at current frame {current_frame_id}; got {frame_ids}"
        )


def _predict_with_cache(model, images, batch, cache):
    """Reuse only the independent encoder, preserving the full decoder input."""
    import torch

    # The pinned model normalizes images before its single encoder call and
    # reads only patch tokens. Keep at least a pair for the encoder batch.
    encoder = model.base.encoder
    missing = [i for i, image in enumerate(images) if image not in cache or i >= len(images) - 2]

    def select(module, args):
        (normalized,) = args
        return (torch.stack([normalized[i] for i in missing]),)

    def merge(module, args, result):
        fresh = result["x_norm_patchtokens"]
        for i, tokens in zip(missing, fresh, strict=True):
            cache[images[i]] = tokens.clone()
        # Inputs are immutable tensors. A new capture with a reused integer ID
        # cannot hit an old entry. Hold at most the last window per session.
        ordered = [cache[image] for image in images]
        cache.clear()
        cache.update(zip(images, ordered, strict=True))
        return {"x_norm_patchtokens": torch.stack(ordered)}

    # One synchronous model call on the camera worker. Remove hooks on failure too.
    with encoder.register_forward_pre_hook(select), encoder.register_forward_hook(merge):
        return model(batch, query_frame_idx=0)


def predict_window(model, ids, images, predictions, encoder_cache=None):
    """Share dense output for one camera and model, keyed by the exact ordered captures.

    Callers own the cache for one live update or one recorded window. Recorded
    images can be lazy so a second object need not resize the same frames.
    """
    import torch

    window = tuple(ids)
    if predictions is not None and window in predictions:
        return predictions[window]
    images = list(images)
    device = images[0].device.type
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        batch = torch.stack(images)[None]
        if encoder_cache is None:
            output = model(batch, query_frame_idx=0)
        else:
            output = _predict_with_cache(model, images, batch, encoder_cache)
    if predictions is not None:
        predictions[window] = output
    return output


class MoSE3Context:
    def __init__(self, window_images=4, strategy="recent", *, reuse_encoder=False):
        if window_images < 2:
            raise ValueError("MoSE3 needs room for the reference and current image")
        if strategy not in ("recent", "visible_memory"):
            raise ValueError(f"Unknown MoSE3 context strategy: {strategy}")
        self.encoder_cache = {} if reuse_encoder else None
        self.window_images = window_images
        self.strategy = strategy
        self.recent = deque(maxlen=window_images - 1)
        self.memory = None

    def append(self, frame_id, image):
        if self.recent and frame_id <= self.recent[-1][0]:
            raise ValueError("Context images must increase in capture order")
        self.recent.append((frame_id, image))

    def set_strategy(self, strategy):
        """Switch live without resetting recent images or the session's queries."""
        if strategy not in ("recent", "visible_memory"):
            raise ValueError(f"Unknown MoSE3 context strategy: {strategy}")
        if strategy != self.strategy:
            self.memory = None
            self.strategy = strategy

    def inputs(self):
        """Select before inference; memory comes only from an earlier result."""
        return self.select([self.memory] if self.memory is not None else [])

    def select(self, memories):
        """Budget unique past captures after reserving the initial query, previous and current."""
        capacity = self.window_images - 1
        if self.strategy == "recent" or not memories or capacity < 3:
            return list(self.recent)
        chosen = dict(list(self.recent)[-2:])
        # The previous frame may already be one object's last visible image.
        # Share the remaining slots across objects, newest distinct memories first.
        for frame_id, image in sorted(memories, key=lambda item: item[0], reverse=True):
            if len(chosen) >= capacity:
                break
            chosen.setdefault(frame_id, image)
        for frame_id, image in reversed(self.recent):
            if len(chosen) >= capacity:
                break
            chosen.setdefault(frame_id, image)
        return sorted(chosen.items())

    def infer(self, model, reference, frame_id, image, *, memories=None, predictions=None):
        """Run the RGB branch once per distinct image window in this update."""
        reference_id, reference_image = reference
        if frame_id != reference_id:
            self.append(frame_id, image)
        context = self.inputs() if memories is None else self.select(memories)
        ids = [reference_id, *(i for i, _ in context)]
        assert_live_frame_order(ids, frame_id)
        images = [reference_image, *(im for _, im in context)]
        output = predict_window(model, ids, images, predictions, self.encoder_cache)
        retained = {i for i, _ in memories} if memories is not None else set()
        if memories is None and self.memory is not None:
            retained.add(self.memory[0])
        return RGBPrediction(ids, images, [i for i, _ in context if i in retained], output)

    def observe(self, confidently_visible):
        """Retain the existing GPU tensor, never a model output or copied image."""
        before = self.memory[0] if self.memory is not None else None
        reason = (
            "strategy_disabled"
            if self.strategy != "visible_memory"
            else "window_too_small"
            if self.window_images < 4
            else "landmark_checks_failed"
            if not confidently_visible
            else "initial_reference_only"
            if not self.recent
            else "landmark_checks_passed"
        )
        if reason == "landmark_checks_passed":
            self.memory = self.recent[-1]
        return {
            "candidate_frame_id": self.recent[-1][0] if self.recent else None,
            "before_frame_id": before,
            "after_frame_id": self.memory[0] if self.memory is not None else None,
            "accepted": reason == "landmark_checks_passed",
            "reason": reason,
            "landmarks_qualified": bool(confidently_visible),
        }

    def diagnostics(self):
        return {
            "context_strategy": self.strategy,
            "memory_frame_id": self.memory[0] if self.memory is not None else None,
        }

    def clear(self):
        if self.encoder_cache is not None:
            self.encoder_cache.clear()
        self.recent.clear()
        self.memory = None

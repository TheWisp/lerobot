"""Bounded causal RGB context; the original query image is owned by the session."""

from collections import deque
from itertools import pairwise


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


class MoSE3Context:
    def __init__(self, window_images=4, strategy="recent"):
        if window_images < 2:
            raise ValueError("MoSE3 needs room for the reference and current image")
        if strategy not in ("recent", "visible_memory"):
            raise ValueError(f"Unknown MoSE3 context strategy: {strategy}")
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
        capacity = self.window_images - 1
        if self.strategy == "recent" or self.memory is None or capacity < 3:
            return list(self.recent)
        # Keep previous/current images and replace the oldest context slot.
        chosen = dict([self.memory, *list(self.recent)[-(capacity - 1) :]])
        for frame_id, image in reversed(self.recent):
            if len(chosen) >= capacity:
                break
            chosen.setdefault(frame_id, image)
        return sorted(chosen.items())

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
        self.recent.clear()
        self.memory = None

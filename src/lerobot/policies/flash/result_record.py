"""Fields of a live result record that the tracker and the history writer both build.

Kept free of the history writer's storage dependencies so the display-packet
code can use them without importing it.
"""

import numpy as np


def mask_runs(masks):
    """``{role: [[first, length], ...]}``: each boolean mask's runs of True in row-major order, holes kept."""
    runs = {}
    for role, mask in masks.items():
        edges = np.flatnonzero(np.diff(np.pad(mask.ravel().astype(np.int8), (1, 1))))
        runs[role] = np.column_stack((edges[::2], edges[1::2] - edges[::2])).tolist()
    return runs


def result_summary(header, depth_bytes):
    """What the history writer keeps of a result packet's header, so it need not parse the packet.

    Args:
        header: the header dict that was encoded into the packet.
        depth_bytes: byte length of the packet's display depth.
    """
    models = [header.get("mose3") or {}, *(header.get("mose3_by_object") or {}).values()]
    dependencies = set()
    for model in models:
        dependencies.update(model.get("input_frame_ids", ()))
        dependencies.update(
            model.get(key) for key in ("reference_frame", "initialization_frame", "memory_frame_id")
        )
        decision = model.get("memory_decision", {})
        dependencies.update(decision.get(key) for key in ("before_frame_id", "after_frame_id"))
    dependencies.discard(None)
    return {
        "frame": header["frame"],
        "depth_source": header.get("depth_source", "sensor"),
        "depth_bytes": depth_bytes,
        "dependencies": sorted(dependencies),
        "objects": {
            role: {key: obj.get(key) for key in ("name", "status", "reason")}
            for role, obj in header.get("objects", {}).items()
        },
    }

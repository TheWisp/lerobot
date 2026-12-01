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
    return {
        "frame": header["frame"],
        "depth_source": header.get("depth_source", "sensor"),
        "depth_bytes": depth_bytes,
        "objects": {
            role: {key: obj.get(key) for key in ("name", "status", "reason")}
            for role, obj in header.get("objects", {}).items()
        },
    }

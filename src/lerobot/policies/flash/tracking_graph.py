"""Resolve live tracking dependencies before loading models or opening streams."""

from dataclasses import dataclass
from typing import Literal

MoSE3PoseMode = Literal["native", "model", "rgbd"]


def pose_mode_from_options(options):
    """Read the explicit mode, migrating the former assistance switch at the boundary."""
    mode = options.get("mose3_pose_mode")
    if mode is None:
        mode = "rgbd" if options.get("rgbd_assistance", True) else "native"
    if mode not in ("native", "model", "rgbd"):
        raise ValueError(f"Unknown MoSE3 pose processing: {mode}")
    return mode


@dataclass(frozen=True)
class TrackingNode:
    inputs: tuple[str, ...]
    cadence: str = "frame"


NODES = {
    "rgb": TrackingNode((), "capture"),
    "selection_mask": TrackingNode(("rgb",), "selection"),
    "queries": TrackingNode(("rgb", "selection_mask"), "selection"),
    "mose3": TrackingNode(("rgb", "queries")),
    "local_motion": TrackingNode(("mose3",)),
    "depth": TrackingNode(("rgb",)),
    "initial_depth": TrackingNode(("rgb",), "selection"),
    "reference_geometry": TrackingNode(("queries", "initial_depth"), "selection"),
    "metric_motion": TrackingNode(("local_motion", "reference_geometry")),
    "current_mask": TrackingNode(("rgb", "queries")),
    "rigid_fit": TrackingNode(("mose3", "reference_geometry", "depth", "current_mask")),
    # The established surface engine remains one provider, with its own internal graph.
    "surface_tracking": TrackingNode(("rgb", "depth", "current_mask")),
}


@dataclass(frozen=True)
class TrackingGraph:
    method: str
    outputs: tuple[str, ...]
    order: tuple[str, ...]

    def needs(self, node):
        return node in self.order

    def describe(self):
        return {
            "outputs": list(self.outputs),
            "nodes": {
                name: {"inputs": list(NODES[name].inputs), "cadence": NODES[name].cadence}
                for name in self.order
            },
        }


def tracking_graph(method, *, rgbd_assistance=True, pose_mode=None):
    if method not in ("surface", "mose3"):
        raise ValueError(f"Unknown tracking method: {method}")
    mode = pose_mode_from_options({"mose3_pose_mode": pose_mode, "rgbd_assistance": rgbd_assistance})
    outputs = (
        ("surface_tracking",)
        if method == "surface"
        else ("metric_motion", "rigid_fit")
        if mode == "rgbd"
        else ("metric_motion",)
        if mode == "model"
        else ("local_motion",)
    )
    order, visiting = [], set()

    def visit(name):
        if name in visiting:
            raise ValueError(f"Cyclic tracking dependency: {name}")
        if name in order:
            return
        visiting.add(name)
        for parent in NODES[name].inputs:
            visit(parent)
        visiting.remove(name)
        order.append(name)

    for output in outputs:
        visit(output)
    return TrackingGraph(method, outputs, tuple(order))

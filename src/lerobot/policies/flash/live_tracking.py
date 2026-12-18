"""Live-camera method selection; independent of demo compilation/execution."""

from typing import Literal

from .tracking_graph import tracking_graph

LiveTrackingMethod = Literal["surface", "mose3"]


def tracking_capabilities(method: LiveTrackingMethod, graph=None) -> dict[str, bool]:
    if method not in ("surface", "mose3"):
        raise ValueError(f"Unknown live tracking method: {method}")
    graph = graph or tracking_graph(method)
    return {
        "groups": method == "surface",
        "surface": method == "surface",
        "rejected_poses": method == "surface",
        "anchors": method == "mose3",
        "pose": True,
        "depth": graph.needs("depth"),
        "metric_pose": graph.needs("reference_geometry") or graph.needs("depth"),
        "scene_3d": graph.needs("depth"),
    }


def supports_mose3_acceleration() -> bool:
    """Check the current device in the tracking environment, excluding BF16 emulation."""
    import torch

    return torch.version.cuda is not None and torch.cuda.is_bf16_supported(including_emulation=False)


def load_tracking_model(method, config, progress=None):
    if method == "mose3":
        from .mose3_session import load_model

        return load_model(progress, accelerate_live=config.get("mose3_gpu_acceleration", True))
    from .surface_tracking import load_ufm

    shared = config["pipeline_settings"]["shared_matching"]
    return load_ufm() if shared is None or shared["backend"] == "ufm" else None


def make_live_session(
    method, settings, source, model, kernels=None, pool=None, *, graph=None, window_images=4
):
    if method == "mose3":
        from .mose3_session import MoSE3Session

        return MoSE3Session(settings, source, model, graph=graph, window_images=window_images)
    from .live_surface_session import LiveSurfaceSession

    return LiveSurfaceSession(settings, source, model, kernels, pool)

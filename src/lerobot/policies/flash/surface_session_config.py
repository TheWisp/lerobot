"""One settings schema for the experiment runner and live inspector."""

from dataclasses import asdict

from .experimental_surface_session import GrowingSurfaceConfig
from .motion_groups import GroupConfig
from .shared_image_tracking import SharedMatchingConfig
from .vision_config import VisionPipelineConfig


def defaults():
    # The validated research recipe, shared by fresh live and recorded sessions.
    # Stored playback retains its original metadata. Reruns normalize retired
    # solver settings to the maintained surface fitter via VisionPipelineConfig.
    config = asdict(VisionPipelineConfig())
    config["observation"].update(
        component_gap_m=None,
        depth_outlier_sigma=3,
        filtered_depth_for_fitting=True,
        mask_margin_px=4,
        outer_mask_margin_px=2,
    )
    config["shape"].update(
        require_full_mask_coverage=True,
        mask_coverage_weight=0.5,
        scene_depth_constraints=True,
        prefer_observed_overlap=True,
    )
    config["shape"]["registration"]["backend"] = "small_gicp"
    surface = asdict(GrowingSurfaceConfig())
    surface.update(partial_surface_matching=True, fit_view_limit=1, refresh_observed_surface=True)
    surface["uncertainty"].update(
        position_process_std_m_sqrt_s=0.03,
        unmeasured_rotation_std_deg_sqrt_s=10,
        reset_on_geometry_conflict=False,
    )
    return {
        "config": config,
        "surface_experiment": surface,
        "group_experiment": asdict(GroupConfig()),
        "shared_matching": asdict(SharedMatchingConfig(backend="lk")),
        "retain_motion_reference": True,
    }


def validate(values):
    """Return what the real benchmark consumers accept; reject unknown keys."""
    unknown = values.keys() - defaults().keys()
    if unknown:
        raise ValueError(f"Unknown pipeline sections: {sorted(unknown)}")
    if set(values) != set(defaults()):
        raise ValueError("Supply every pipeline section; use null to disable an optional section")
    result = {"config": asdict(VisionPipelineConfig.from_dict(values["config"]))}
    surface_values = dict(values["surface_experiment"]) if values["surface_experiment"] is not None else None
    group_values = dict(values["group_experiment"]) if values["group_experiment"] is not None else None
    # Live settings saved during the discarded averaging trial included its
    # disabled switch. Remove that no-op without retaining another policy.
    # An enabled experiment must be chosen again explicitly, not silently
    # replayed with different semantics.
    if surface_values is not None and surface_values.pop("refinement_max_weight", 0) != 0:
        raise ValueError("The averaging experiment was removed; choose refresh_observed_surface instead")
    if surface_values is not None:
        # Settings recorded before this switch existed ran without it, whatever its default becomes.
        surface_values.setdefault("pose_from_earlier_frame", False)
    if group_values is not None:
        # Recorded settings from before pose-evidence tuning moved downstream.
        previous_weight = group_values.pop("point_evidence_weight", None)
        if previous_weight is not None and surface_values is not None:
            surface_values.setdefault("group_point_evidence_weight", previous_weight)
    for key, parse in (
        ("surface_experiment", lambda v: GrowingSurfaceConfig(**v)),
        ("group_experiment", GroupConfig.from_dict),
        ("shared_matching", SharedMatchingConfig.from_dict),
    ):
        setting = {"surface_experiment": surface_values, "group_experiment": group_values}.get(
            key, values[key]
        )
        result[key] = asdict(parse(setting)) if setting is not None else None
    if result["group_experiment"] is not None and result["surface_experiment"] is None:
        raise ValueError("Groups require surface_experiment")
    if type(values["retain_motion_reference"]) is not bool:
        raise ValueError("retain_motion_reference must be boolean")
    result["retain_motion_reference"] = values["retain_motion_reference"]
    return result

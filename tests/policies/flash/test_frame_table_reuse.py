"""Each camera observation's fit tables are built once, and reuse changes no result.

The production session runs over real recorded frames. Every table it reused
instead of rebuilding is compared with the construction it replaced: the same
objective, check or view built from scratch from the observation.
"""

from collections import Counter
from contextlib import contextmanager
from dataclasses import fields, replace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("small_gicp", reason="Recorded pipeline uses the small_gicp registration backend")

import benchmarks.flash_motion_recovery as recovery  # noqa: E402
from lerobot.policies.flash import experimental_surface_session as ess  # noqa: E402
from lerobot.policies.flash.surface_acceleration import SearchPool  # noqa: E402
from lerobot.policies.flash.surface_grounding import PreparedTargetSurface, WholeSurfaceFit  # noqa: E402


@pytest.fixture(scope="module")
def recorded():
    """Prepared tables, fits and growth views from the session's own call sites."""
    fixture = recovery.load_fixture()
    seen = {"builds": Counter(), "observations": [], "fits": [], "views": []}
    build = PreparedTargetSurface.build.__func__
    prepare = ess.GrowingSurfaceSession.prepare_geometry
    from_observation = ess.SurfaceView.from_observation.__func__
    # Fits keep their search threads; the replay would close them after its last frame.
    pool = SearchPool(fixture[0]["settings"]["config"]["shape"]["batch_query_workers"])

    @contextmanager
    def kept_pool(_workers):
        yield pool

    def counting_build(cls, observation, config):
        seen["builds"][id(observation)] += 1
        seen["observations"].append(observation)  # alive, so ids stay unique
        return build(cls, observation, config)

    def recording_prepare(self, prepared):
        fit = prepare(self, prepared)
        if fit is not None:
            seen["fits"].append((fit, self.pose.copy()))
        return fit

    def recording_view(cls, observation, intrinsics, shape_config, **kwargs):
        view = from_observation(cls, observation, intrinsics, shape_config, **kwargs)
        if kwargs.get("prepared_target") is not None:
            seen["views"].append((observation, intrinsics, shape_config, kwargs, view))
        return view

    with (
        patch.object(recovery, "SearchPool", kept_pool),
        patch.object(PreparedTargetSurface, "build", classmethod(counting_build)),
        patch.object(ess.GrowingSurfaceSession, "prepare_geometry", recording_prepare),
        patch.object(ess.SurfaceView, "from_observation", classmethod(recording_view)),
    ):
        for case in fixture[0]["cases"]:
            recovery.replay(case, policy="checked_fit", fixture=fixture)
    yield seen
    pool.close()


def poses_near(pose):
    """The pose itself and 4 mm / 3 degree steps along each axis."""
    poses = [pose]
    for axis in range(3):
        for sign in (-1, 1):
            shifted = pose.copy()
            shifted[axis, 3] += sign * 0.004
            turned = pose.copy()
            turned[:3, :3] = (
                Rotation.from_rotvec(sign * np.radians(3) * np.eye(3)[axis]).as_matrix() @ pose[:3, :3]
            )
            poses += [shifted, turned]
    return poses


def table_arrays(target):
    """Every computed field of a frame's tables, as arrays."""
    arrays = {}
    for field in fields(target):
        value = getattr(target, field.name)
        if field.name in ("observation", "config"):
            continue
        if isinstance(value, np.ndarray):
            arrays[field.name] = value
        elif field.name == "tree":
            arrays[field.name] = value.data
        else:
            raise AssertionError(f"compare new table field {field.name}")
    return arrays


def test_each_observation_is_prepared_once(recorded):
    assert recorded["builds"]
    assert max(recorded["builds"].values()) == 1, "an observation's tables were rebuilt"
    fits = [fit for fit, _ in recorded["fits"]]
    # The shortcuts compared below all ran: carried tables, a shared validator, growth.
    assert any(view.prepared_target is not None for fit in fits for view in fit.reference_views)
    assert any(
        fit._latest_rejection[1] is not None
        and any(fit._latest_rejection[1].reverse_fits[0][1] is reverse for _, reverse in fit.reverse_fits)
        for fit in fits
        if hasattr(fit, "_latest_rejection")
    )
    assert recorded["views"]


def test_retained_views_and_validator_equal_fresh_construction(recorded):
    compared = 0
    for fit, pose in recorded["fits"]:
        if not fit.reverse_fits:
            continue
        same_execution = {"fit_kernels": fit.fit_kernels, "search_pool": fit.search_pool}
        views = tuple(replace(view, prepared_target=None) for view in fit.reference_views)
        reverse_config = replace(fit.config, require_full_mask_coverage=False)
        # Before reuse: each retained view's objective built all of its own tables.
        fresh_reverse = [
            (
                view.camera_from_reference,
                WholeSurfaceFit(
                    fit.target, view.observation, view.intrinsics, reverse_config, **same_execution
                ),
            )
            for view in views
        ]
        fresh = WholeSurfaceFit(
            fit.reference,
            fit.observation,
            fit.k,
            fit.config,
            reference_views=views,
            prepared_reverse_fits=fresh_reverse,
            **same_execution,
        )
        _, validator, _ = getattr(fit, "_latest_rejection", (None, None, None))
        fresh_validator = (
            WholeSurfaceFit(
                validator.reference,
                fit.observation,
                fit.k,
                fit.config,
                prepared_target=fit.prepared_target,
                reference_views=(replace(validator.reference_views[0], prepared_target=None),),
                **same_execution,
            )
            if validator is not None
            else None
        )
        for probe in poses_near(pose):
            np.testing.assert_array_equal(fit.residual(probe), fresh.residual(probe))
            assert fit.scene_depth_check(probe) == fresh.scene_depth_check(probe)
            assert fit.partial_surface_check(probe) == fresh.partial_surface_check(probe)
            if validator is not None:
                assert validator.scene_depth_check(probe) == fresh_validator.scene_depth_check(probe)
                assert validator.partial_surface_check(probe) == fresh_validator.partial_surface_check(probe)
        compared += 1
    assert compared


def test_growth_view_equals_fresh_view(recorded):
    for observation, intrinsics, config, kwargs, view in recorded["views"]:
        fresh = ess.SurfaceView.from_observation(
            observation, intrinsics, config, retain_measurement=kwargs.get("retain_measurement", False)
        )
        for field in fields(view):
            a, b = getattr(view, field.name), getattr(fresh, field.name)
            if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
                assert a.dtype == b.dtype and np.array_equal(a, b), field.name
            else:
                assert a == b, field.name


def test_frame_tables_do_not_depend_on_mask_coverage(recorded):
    """for_config() relabels tables instead of rebuilding them; build() must ignore the flag."""
    fit = max((fit for fit, _ in recorded["fits"]), key=lambda fit: len(fit.target))
    # The recorded frames fit within the production sample budget; half their size subsamples.
    for budget in (fit.config.max_fit_points, len(fit.target) // 2):
        config = replace(fit.config, max_fit_points=budget)
        covered = PreparedTargetSurface.build(
            fit.observation, replace(config, require_full_mask_coverage=True)
        )
        uncovered = PreparedTargetSurface.build(
            fit.observation, replace(config, require_full_mask_coverage=False)
        )
        a, b = table_arrays(covered), table_arrays(uncovered)
        assert a.keys() == b.keys()
        for name in a:
            np.testing.assert_array_equal(a[name], b[name], err_msg=f"{name} at budget {budget}")
    with pytest.raises(ValueError, match="another fit configuration"):
        covered.for_config(replace(fit.config, max_fit_points=fit.config.max_fit_points // 2))

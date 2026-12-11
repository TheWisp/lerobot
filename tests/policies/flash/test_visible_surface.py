"""An image that shows too little of the stored surface changes nothing.

A flat plate is stored from a full view. Later images show part of it while
something nearer covers the rest; fitting, geometry checks and the filter all
run for real on that depth and mask.
"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lerobot.gui.flash_live_scene import object_evidence
from lerobot.policies.flash.experimental_surface_session import (
    GrowingSurfaceConfig,
    GrowingSurfaceSession,
    PoseHint,
    SurfacePatch,
)
from lerobot.policies.flash.surface_observation import move
from lerobot.policies.flash.surface_refresh import RefreshedPatch, RefreshingSurfaceStore
from lerobot.policies.flash.surface_uncertainty import PoseUncertaintyConfig
from tests.policies.flash.test_experimental_surface_session import prepared_frames, transform

PLATE_COLUMNS = (25, 76)


def hold_restored_surface(session):
    """Hold a surface restored from a saved checkpoint in a patch, as a running session does.

    The patch records the camera of the last accepted image. Without it no camera is
    known to have seen the surface, and none of it counts as facing the camera.
    """
    frame, pose = session.accepted_frame, session.accepted_pose
    patch = SurfacePatch(
        frame, move(session.store.points, pose), pose.copy(), session.store.version, {frame}, active=True
    )
    if isinstance(session.store, RefreshingSurfaceStore):
        patch = RefreshedPatch(**vars(patch))
    session.store.patches[frame] = patch


def tracked_plate(monkeypatch, **settings):
    prepare, rgb, depth, mask, k = prepared_frames(monkeypatch)
    session = GrowingSurfaceSession(
        prepare.shape_config,
        GrowingSurfaceConfig(
            uncertainty=PoseUncertaintyConfig(enabled=True, mode="kalman", reset_on_geometry_conflict=False),
            refresh_observed_surface=True,
            **settings,
        ),
    )
    assert session.update(prepare.prepare(rgb, depth, mask, k, 0), 0.0)["status"] == "initialized"

    def show(until_column, hint=None):
        """Frame 1: the plate up to this image column, the rest behind something nearer."""
        visible, covered = mask.copy(), depth.copy()
        visible[:, until_column:] = False
        covered[:, until_column:][mask[:, until_column:]] = 0.8
        hint = None if hint is None else PoseHint(hint, "group", 0.1, 0.0, 0)
        return session.update(prepare.prepare(rgb, covered, visible, k, 1), 0.1, hint=hint)

    return session, show


@pytest.mark.parametrize("group", [None, "supported", "contradicted"])
def test_image_showing_too_little_changes_nothing(monkeypatch, group):
    session, show = tracked_plate(monkeypatch)
    surface, version = session.store.points.copy(), session.store.version
    group_pose = {None: None, "supported": np.eye(4), "contradicted": transform(z=0.1)}[group]

    result = show(45, hint=group_pose)

    details = result["diagnostics"]
    visible = details["visible_surface"]
    assert details["reason"] == "too_little_surface_visible"
    assert visible["facing_points"] == visible["stored_points"] == len(surface)
    assert 0 < visible["seen_points"] < 0.6 * visible["facing_points"]
    assert visible["share"] == visible["seen_points"] / visible["facing_points"]
    assert not visible["enough"]
    # The fit passed the geometry checks; it is recorded, not used.
    assert details["fit"]["rejected_camera_from_reference"] is not None
    assert session.store.version == version
    np.testing.assert_array_equal(session.store.points, surface)
    assert session.accepted_frame == 0
    prior = session.kalman.last_prediction
    np.testing.assert_array_equal(session.kalman.covariance, prior["prior_covariance"])
    if group == "supported":
        assert result["status"] == "predicted"
        assert details["prediction_source"] == "group"
        np.testing.assert_allclose(result["camera_from_reference"], group_pose)
        np.testing.assert_allclose(session.kalman.pose, group_pose)
    else:
        assert result["status"] == "lost"
        assert result["camera_from_reference"] is None
        np.testing.assert_allclose(session.kalman.pose, prior["prior_pose"])
    # What live history and video results keep of this image, and the text the live view shows.
    shown = object_evidence({"pose_status": result["status"], "pose_details": details}, "pose")
    assert shown["diagnostics"]["visible_surface"] == visible
    assert (
        shown["reason"]
        == {
            None: "Too little of the saved surface is in view",
            "supported": None,
            "contradicted": "Too little of the saved surface is in view; group pose protrudes into measured empty space",
        }[group]
    )


def test_same_image_is_accepted_with_the_rule_off(monkeypatch):
    # The complement of the test above: the partial view's fit passes every other
    # check, so without the rule it corrects the filter and refreshes the surface.
    session, show = tracked_plate(monkeypatch, min_visible_surface_share=0.0)
    version = session.store.version

    result = show(45)

    assert result["status"] == "observed_candidate"
    assert "visible_surface" not in result["diagnostics"]
    assert result["diagnostics"]["kalman"]["accepted"]
    assert session.accepted_frame == 1
    assert session.store.version > version


def test_image_showing_enough_is_accepted(monkeypatch):
    session, show = tracked_plate(monkeypatch)
    version = session.store.version

    result = show(60)

    visible = result["diagnostics"]["visible_surface"]
    assert 0.6 <= visible["share"] < 1 and visible["enough"]
    assert result["status"] == "observed_candidate"
    assert session.accepted_frame == 1
    assert session.store.version > version


@pytest.mark.parametrize("more_than_stored", [False, True])
def test_too_few_points_in_view_is_too_little_whatever_the_share(monkeypatch, more_than_stored):
    stored = len(tracked_plate(monkeypatch)[0].store.points)
    session, show = tracked_plate(monkeypatch, min_visible_surface_points=stored + more_than_stored)

    result = show(PLATE_COLUMNS[1])

    visible = result["diagnostics"]["visible_surface"]
    assert visible["seen_points"] == visible["facing_points"] == stored
    assert visible["share"] == 1.0
    assert visible["enough"] is not more_than_stored
    assert result["status"] == ("lost" if more_than_stored else "observed_candidate")
    assert result["diagnostics"].get("reason") == ("too_little_surface_visible" if more_than_stored else None)


def test_surface_no_patch_holds_faces_no_camera(monkeypatch):
    session, _ = tracked_plate(monkeypatch)
    surface = session.store.points
    session.store.patches.clear()
    session.store.points = surface.copy()

    unknown = session._visible_surface(np.eye(4), surface)
    assert unknown["facing_points"] == 0 and not unknown["enough"]

    session.accepted_frame, session.accepted_pose = 0, np.eye(4)
    hold_restored_surface(session)
    session.store.points = surface.copy()
    assert session._visible_surface(np.eye(4), surface)["share"] == 1.0


def test_no_stored_point_facing_or_seen_counts_as_too_little(monkeypatch):
    session, _ = tracked_plate(monkeypatch)
    surface = session.store.points
    # The plate was stored from the camera at the origin, looking along +z.
    np.testing.assert_allclose(session.store.facing_normals(), np.tile([0, 0, -1.0], (len(surface), 1)))

    seen_from_the_front = session._visible_surface(np.eye(4), surface)
    assert seen_from_the_front["share"] == 1.0 and seen_from_the_front["enough"]

    # Turned half a turn about its own centre, the plate shows the camera its back.
    turned = np.eye(4)
    turned[:3, :3] = Rotation.from_euler("y", 180, degrees=True).as_matrix()
    turned[:3, 3] = surface.mean(0) - turned[:3, :3] @ surface.mean(0)
    back = session._visible_surface(turned, surface)
    assert back == {
        "stored_points": len(surface),
        "facing_points": 0,
        "seen_points": 0,
        "share": 0.0,
        "enough": False,
    }

    nothing_measured = session._visible_surface(np.eye(4), np.empty((0, 3)))
    assert nothing_measured["facing_points"] == len(surface)
    assert nothing_measured["seen_points"] == 0 and nothing_measured["share"] == 0.0
    assert not nothing_measured["enough"]


@pytest.mark.parametrize(
    "settings",
    [
        {"min_visible_surface_share": -0.1},
        {"min_visible_surface_share": 1.1},
        {"min_visible_surface_points": 2},
        {"min_visible_surface_points": 12.0},
    ],
)
def test_settings_outside_their_range_are_refused(settings):
    with pytest.raises(ValueError, match="min_visible_surface"):
        GrowingSurfaceConfig(**settings)

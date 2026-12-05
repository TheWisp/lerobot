"""With pose_from_earlier_frame the published pose comes from an earlier frame's surface, and tracking is untouched."""

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

pytest.importorskip("small_gicp", reason="The earlier frame is registered with small_gicp")

from lerobot.gui.flash_live_scene import published_surface
from lerobot.policies.flash.earlier_frame_pose import EarlierFramePose
from lerobot.policies.flash.experimental_surface_session import (
    GrowingSurfaceConfig,
    GrowingSurfaceSession,
    ImageConditionedFit,
)
from lerobot.policies.flash.surface_grounding import ShapeConfig
from lerobot.policies.flash.surface_observation import move
from lerobot.policies.flash.surface_registration import LibraryConfig
from lerobot.policies.flash.surface_tracking import SurfaceTrackingSession
from lerobot.policies.flash.surface_uncertainty import PoseUncertaintyConfig

K = np.array([[500.0, 0, 60], [0, 500.0, 50], [0, 0, 1]])
IMAGES = 5
SLIDE_M = 0.001
TURN_DEG = 1.0


def measurement(frame, rows=(15, 85)):
    """A still object 0.4 m away with 5 mm bumps, in front of a table 0.1 m behind it."""
    mask = np.zeros((100, 120), bool)
    mask[rows[0] : rows[1], 20:100] = True
    y, x = np.mgrid[0:100, 0:120]
    depth = np.full(mask.shape, 0.5, np.float32)
    depth[mask] = (0.4 - 0.005 * np.sin(2 * np.pi * x / 40) * np.sin(2 * np.pi * y / 40))[mask]
    builder = SurfaceTrackingSession(None, shape_config=ShapeConfig())
    return builder.prepare(np.zeros((*mask.shape, 3), np.uint8), depth, mask, K, frame)


def slide(_centre):
    step = np.eye(4)
    step[0, 3] = SLIDE_M
    return step


def turn(centre):
    """A turn about the viewing direction through the object's centre."""
    step = np.eye(4)
    step[:3, :3] = Rotation.from_euler("z", TURN_DEG, degrees=True).as_matrix()
    step[:3, 3] = centre - step[:3, :3] @ centre
    return step


def track(monkeypatch, *, on, step_for=None, rows=(15, 85)):
    """Track a still object; with ``step_for`` every fit accepts a pose moved one more step.

    Returns the session, the pose published at each image, the tracker's own pose,
    stored surface and status at each image, and the last image's result.
    """
    session = GrowingSurfaceSession(
        ShapeConfig(),
        GrowingSurfaceConfig(
            refresh_observed_surface=True,
            pose_from_earlier_frame=on,
            uncertainty=PoseUncertaintyConfig(enabled=False),
        ),
    )
    published, own = [], []
    for image in range(IMAGES + 1):
        if image and step_for is not None:
            wandered = step_for(session.reference.mean(0)) @ session.pose
            monkeypatch.setattr(
                ImageConditionedFit, "correct_surface_first", lambda *a, _p=wandered, **kw: (_p.copy(), {})
            )
        prepared = measurement(image, rows)
        result = session.update(prepared, 0.1 * image)
        assert result["status"] == ("observed_candidate" if image else "initialized")
        published.append(np.array(session.published_pose(result)))
        own.append((session.pose.copy(), session.store.points.copy(), result["status"]))
    return session, published, own, result


def centre_error_m(pose, centre):
    return float(np.linalg.norm(move(centre[None], pose)[0] - centre))


def turn_error_deg(pose):
    return float(np.rad2deg(Rotation.from_matrix(pose[:3, :3]).magnitude()))


def test_published_position_stays_while_the_fit_slides(monkeypatch):
    session, published, own, _ = track(monkeypatch, on=True, step_for=slide)
    centre = session.reference.mean(0)
    # The tracker's own pose took every slide. The published one never holds two: the solver
    # leaves a start it cannot improve, so up to one slide can stay.
    assert centre_error_m(own[-1][0], centre) == pytest.approx(IMAGES * SLIDE_M)
    assert max(centre_error_m(pose, centre) for pose in published) < 2 * SLIDE_M


def test_published_orientation_stays_while_the_fit_turns(monkeypatch):
    # A long object: its outline says which way it points.
    _, published, own, _ = track(monkeypatch, on=True, step_for=turn, rows=(35, 65))
    assert turn_error_deg(own[-1][0]) == pytest.approx(IMAGES * TURN_DEG)
    # A turn in the surface's own plane is weakly held by a fit, so only part of each frame's
    # turn is taken back; at every frame the published orientation is still closer than the tracker's.
    for pose, (own_pose, _, _) in zip(published[1:], own[1:], strict=True):
        assert turn_error_deg(pose) < turn_error_deg(own_pose)


@pytest.mark.parametrize("step_for", [None, slide], ids=["real fit", "sliding fit"])
def test_tracking_is_the_same_with_the_setting_on_or_off(monkeypatch, step_for):
    _, published_on, own_on, _ = track(monkeypatch, on=True, step_for=step_for)
    _, published_off, own_off, _ = track(monkeypatch, on=False, step_for=step_for)
    for (pose_on, stored_on, status_on), (pose_off, stored_off, status_off) in zip(
        own_on, own_off, strict=True
    ):
        np.testing.assert_array_equal(pose_on, pose_off)
        np.testing.assert_array_equal(stored_on, stored_off)
        assert status_on == status_off
    if step_for is not None:
        # Without this, a setting that does nothing would pass the checks above.
        assert not np.allclose(published_on[-1], published_off[-1], atol=1e-4)


def test_off_by_default_the_fits_own_pose_is_published(monkeypatch):
    assert not GrowingSurfaceConfig().pose_from_earlier_frame
    session, published, own, _ = track(monkeypatch, on=False, step_for=slide)
    assert session.earlier_frame is None
    np.testing.assert_array_equal(published[-1], own[-1][0])


def test_stored_surface_is_drawn_where_the_trackers_own_pose_puts_it(monkeypatch):
    # The stored surface is in the fit's coordinates; a display draws it with the published pose.
    session, published, own, result = track(monkeypatch, on=True, step_for=slide)
    row = {"tracked": published[-1].tolist(), "tracked_details": result["diagnostics"]}
    drawn = move(published_surface(session.store.points, row, "tracked"), published[-1])
    np.testing.assert_allclose(drawn, move(session.store.points, own[-1][0]), atol=1e-12)
    # Drawn as it is, it would sit off the object by the slides the published pose did not take.
    assert np.linalg.norm(move(session.store.points, published[-1]) - drawn, axis=1).min() > SLIDE_M

    session, published, _, result = track(monkeypatch, on=False, step_for=slide)
    row = {"tracked": published[-1].tolist(), "tracked_details": result["diagnostics"]}
    assert published_surface(session.store.points, row, "tracked") is session.store.points


def test_experiment_score_and_browser_put_the_saved_surface_where_the_trackers_own_pose_puts_it(
    monkeypatch, tmp_path
):
    from benchmarks.flash_experiment_browser import surface_geometry
    from benchmarks.flash_surface_score import score_surface_trace

    session, published, own, result = track(monkeypatch, on=True, step_for=slide)
    row = {
        "tracked": published[-1].tolist(),
        "tracked_details": {**result["diagnostics"], "map_version_after": 1},
    }
    models = tmp_path / "surface_models" / "tracked" / "object"
    models.mkdir(parents=True)
    np.savez(models / "000001.npz", points=session.store.points)
    # The labelled model is the stored surface itself, placed in the camera by the tracker's own pose.
    np.save(tmp_path / "model.npy", session.store.points)
    score = score_surface_trace(
        {"points_m": str(tmp_path / "model.npy")},
        [np.eye(4), own[-1][0]],
        [row, row],
        "tracked",
        session.reference,
        run=tmp_path,
        role="object",
    )
    assert score["frames_scored"] == 1 and score["median_mm"] < 1e-6

    axes = session.reference[:4]
    geometry = surface_geometry(axes, session.store.points, row, "tracked")
    np.testing.assert_array_equal(geometry[:4], axes)
    np.testing.assert_allclose(
        move(geometry[4:], published[-1]), move(session.store.points, own[-1][0]), atol=1e-12
    )


def bumpy(x_range, spacing):
    """Points of a bumpy surface 0.4 m from the camera over ``x_range`` (m) and 60 mm in y."""
    x, y = np.meshgrid(np.arange(*x_range, spacing), np.arange(-0.03, 0.03, spacing))
    z = 0.4 - 0.005 * np.sin(2 * np.pi * x / 0.03) * np.sin(2 * np.pi * y / 0.03)
    return np.column_stack((x.ravel(), y.ravel(), z.ravel()))


# The object never moves, so its true pose is the identity. The tracker's own pose slides one
# step a frame, and its stored surface is saved through that pose, so where its pose places the
# stored surface is always where the object is: the drift is only in the pose.
FACE = (-0.04, 0.04)  # the part seen in the first frame
NEAR = (0.07, 0.09)  # a part that comes into view later, too far for any point to pair with FACE
LESS_FACE, MORE_NEAR = (-0.015, 0.04), (0.07, 0.11)  # part of FACE leaves the stored surface, NEAR grows
OTHER = (0.2, 0.28)  # a part far from all of the above
FRAME_SLIDE_M = 0.002
CENTRE = bumpy(FACE, 0.003).mean(0)


def saved(pose, *ranges):
    """The stored surface a tracker with ``pose`` would hold after seeing ``ranges``."""
    return move(np.concatenate([bumpy(r, 0.003) for r in ranges]), np.linalg.inv(pose))


def slid(steps):
    pose = np.eye(4)
    pose[0, 3] = steps * FRAME_SLIDE_M
    return pose


def share_on(points, *ranges):
    """Share of ``points`` within the growth agreement distance of the surface over ``ranges``."""
    surface = cKDTree(np.concatenate([bumpy(r, 0.003) for r in ranges]))
    return float(np.mean(surface.query(points)[0] <= GrowingSurfaceConfig().growth_agreement_m))


def kept_surface_is(earlier_frame, stored):
    return np.array_equal(earlier_frame.earlier.points, stored)


@pytest.fixture
def earlier_frame():
    return EarlierFramePose(GrowingSurfaceConfig(), LibraryConfig(threads=1))


def test_published_pose_stays_while_the_trackers_own_pose_slides(earlier_frame):
    assert np.allclose(earlier_frame.update(np.eye(4), True, saved(np.eye(4), FACE)), np.eye(4))
    for frame in range(1, 5):
        published = earlier_frame.update(slid(frame), False, saved(slid(frame), FACE))
        assert centre_error_m(slid(frame), CENTRE) == pytest.approx(frame * FRAME_SLIDE_M)
        assert centre_error_m(published, CENTRE) < FRAME_SLIDE_M / 2


def test_earlier_frame_advances_to_the_frame_right_before_and_never_goes_back(earlier_frame):
    first = saved(np.eye(4), FACE)
    earlier_frame.update(np.eye(4), True, first)
    second = saved(slid(1), FACE, NEAR)
    earlier_frame.update(slid(1), False, second)
    assert kept_surface_is(earlier_frame, first), "the first frame's surface still lies on the tracker's"

    # Part of the first frame's part leaves the tracker's surface: too little of the first frame's
    # surface lies on it now, but enough of the frame right before does.
    assert share_on(bumpy(FACE, 0.003), LESS_FACE, MORE_NEAR) < GrowingSurfaceConfig().growth_min_overlap
    assert (
        share_on(np.concatenate((bumpy(FACE, 0.003), bumpy(NEAR, 0.003))), LESS_FACE, MORE_NEAR)
        >= GrowingSurfaceConfig().growth_min_overlap
    )
    published = earlier_frame.update(slid(2), False, saved(slid(2), LESS_FACE, MORE_NEAR))
    assert kept_surface_is(earlier_frame, second), "the earlier frame is now the frame right before"
    # That frame's pose came from the first frame, so the tracker's two slides are not in the published pose.
    assert centre_error_m(published, CENTRE) < FRAME_SLIDE_M

    # The whole first part is back: the first frame would match again, and is not taken back.
    earlier_frame.update(slid(3), False, saved(slid(3), FACE))
    assert kept_surface_is(earlier_frame, second)


def test_chain_restarts_when_neither_the_earlier_frame_nor_the_one_before_matches(earlier_frame):
    earlier_frame.update(np.eye(4), True, saved(np.eye(4), FACE))
    earlier_frame.update(slid(1), False, saved(slid(1), FACE))
    elsewhere = saved(slid(2), OTHER)
    published = earlier_frame.update(slid(2), False, elsewhere)
    assert kept_surface_is(earlier_frame, elsewhere)
    # Nothing matches, so the pose moves as the tracker's own moved since the last frame.
    np.testing.assert_allclose(published, slid(2) @ np.linalg.inv(slid(1)) @ np.eye(4), atol=1e-6)


def test_a_registration_that_leaves_the_trackers_surface_is_not_published(earlier_frame, monkeypatch):
    # With most of an object hidden, a registration can land turned on its edge. Most of the
    # earlier frame's surface is then off the tracker's surface, so it must not be published.
    first = saved(np.eye(4), FACE)
    earlier_frame.update(np.eye(4), True, first)
    on_edge = np.eye(4)
    on_edge[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    on_edge[:3, 3] = np.array([0, 0, 0.4]) - on_edge[:3, :3] @ np.array([0, 0, 0.4])
    monkeypatch.setattr(
        earlier_frame.solver, "refine", lambda *args, **kwargs: (on_edge, {"library_levels": 2})
    )
    published = earlier_frame.update(slid(1), False, saved(slid(1), FACE))
    assert turn_error_deg(published) < 1.0, "the turned registration was published"
    np.testing.assert_allclose(published, slid(1), atol=1e-12)


def test_new_object_coordinates_start_a_new_chain(earlier_frame):
    earlier_frame.update(np.eye(4), True, saved(np.eye(4), FACE))
    earlier_frame.update(slid(1), False, saved(slid(1), FACE))
    # The tracker starts new object coordinates. The old earlier frame would still match, but it
    # belongs to the old coordinates: the published pose starts again from the tracker's own.
    restarted = saved(slid(5), FACE)
    np.testing.assert_allclose(earlier_frame.update(slid(5), True, restarted), slid(5))
    assert kept_surface_is(earlier_frame, restarted)


def test_a_frame_that_cannot_be_registered_changes_nothing(earlier_frame):
    first = saved(np.eye(4), FACE)
    earlier_frame.update(np.eye(4), True, first)
    kept = earlier_frame.earlier
    published = earlier_frame.update(slid(1), False, first[:3])
    np.testing.assert_allclose(published, slid(1))
    assert earlier_frame.earlier is kept


def test_no_pose_from_the_tracker_publishes_nothing(earlier_frame):
    first = saved(np.eye(4), FACE)
    earlier_frame.update(np.eye(4), True, first)
    assert earlier_frame.update(None, False, first) is None

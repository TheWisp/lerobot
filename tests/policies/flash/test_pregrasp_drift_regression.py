"""A still gamepad that the arm's cable passes over: the published pose comes back after the cable.

Real recorded RGB-D with frozen SAM3 masks and learned depth, run through the live tracker
with the shared default settings and the pose taken from an earlier frame. Refresh re-saves
the stored surface through every accepted pose, so the error accepted while the cable is over
the gamepad stays in the tracker's own pose. The earlier frame's surface, fitted to the
tracker's surface, takes most of it back once the cable has gone. While the cable is over the
gamepad its depth is distorted and both poses leave the stationary budget; part of the
tracker's surface also stays off the gamepad after the cable, where its depth is unknown, so
the published pose is required to be closer than the tracker's own rather than within the
budget. Provenance: benchmarks/flash_pregrasp_drift.py and
fixtures/pregrasp_drift_20261201/manifest.json.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("small_gicp", reason="The shared defaults use the small_gicp registration backend")
pytest.importorskip("av", reason="The fixture stores the recording's original AV1 video packets")

from benchmarks.flash_pregrasp_drift import load_fixture, replay
from lerobot.policies.flash.surface_observation import move
from lerobot.policies.flash.surface_session_config import defaults

# The budget of the existing recorded still-gamepad check; its rationale is in that file.
BUDGET = json.loads((Path(__file__).with_name("fixtures") / "gamepad_stationary.json").read_text())


def replayed(*, pose_from_earlier_frame):
    settings = defaults()
    settings["surface_experiment"]["pose_from_earlier_frame"] = pose_from_earlier_frame
    # Two solver threads give run-to-run differences; one makes the replay repeatable.
    settings["config"]["shape"]["registration"]["threads"] = 1
    previous = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        return replay(load_fixture(), settings)
    finally:
        cv2.setNumThreads(previous)


@pytest.fixture(scope="module")
def tracked():
    # The setting is opt-in for now. Once it is the default, this replays the shared defaults.
    return replayed(pose_from_earlier_frame=True)


@pytest.fixture(scope="module")
def tracked_without():
    return replayed(pose_from_earlier_frame=False)


def offset_from_reference(pose, reference):
    """Centre displacement (mm) and rotation (deg) of a pose from the reference pose, the identity."""
    centre = reference.mean(0, keepdims=True)
    return (
        float(1000 * np.linalg.norm(move(centre, pose) - centre)),
        float(np.rad2deg(Rotation.from_matrix(pose[:3, :3]).magnitude())),
    )


def offsets(tracked, image):
    """Published and tracker's own pose at ``image``, each as (mm, deg) from the reference pose."""
    row = tracked["rows"][image]
    assert row["pose"] is not None, f"no published pose at image {image}"
    return offset_from_reference(row["pose"], tracked["reference"]), offset_from_reference(
        row["own_pose"], tracked["reference"]
    )


def test_published_pose_is_closer_than_the_trackers_own_at_the_last_still_image(tracked):
    meta = tracked["meta"]
    assert tracked["reference_frame"] == meta["frames"][0], "the truth is the pose at the reference image"
    last = meta["still_last_frame"]
    (mm, deg), (own_mm, own_deg) = offsets(tracked, last)
    assert mm < own_mm and deg < own_deg, (
        f"at image {last}, the last still image, the published pose is {mm:.2f} mm / {deg:.2f} deg from the "
        f"reference pose and the tracker's own {own_mm:.2f} mm / {own_deg:.2f} deg"
    )


# The cable covers the gamepad at images 272-345 (manifest annotation).
CABLE_GONE = 346


def test_after_the_cable_has_gone_the_centre_stays_closer_than_the_trackers_own(tracked):
    after = [image for image in tracked["rows"] if CABLE_GONE <= image <= tracked["meta"]["still_last_frame"]]
    assert after, "no image after the cable in the fixture"
    for image in after:
        (mm, _), (own_mm, _) = offsets(tracked, image)
        assert mm < own_mm, (
            f"at image {image} the centre is {mm:.2f} mm from its place, the tracker's own {own_mm:.2f} mm"
        )


def test_with_a_clear_view_the_published_pose_stays_within_the_stationary_budget(tracked):
    first, last = tracked["meta"]["clear_view_frames"]
    max_mm, max_deg = BUDGET["max_center_displacement_mm"], BUDGET["max_rotation_deg"]
    for image in range(first, last + 1):
        (mm, deg), _ = offsets(tracked, image)
        assert mm <= max_mm and deg <= max_deg, (
            f"at image {image}, with a clear view, the pose is {mm:.2f} mm / {deg:.2f} deg from the reference "
            f"pose, outside the stationary budget ({max_mm:g} mm / {max_deg:g} deg)"
        )


def test_clear_view_before_the_arm_reaches_the_gamepad_is_observed(tracked):
    # Without this, a tracker that publishes nothing would pass the checks above.
    first, last = tracked["meta"]["clear_view_frames"]
    statuses = {n: tracked["rows"][n]["status"] for n in range(first, last + 1)}
    assert set(statuses.values()) == {"observed_candidate"}, statuses


def test_tracking_is_the_same_with_the_setting_on_or_off(tracked, tracked_without):
    # The setting may change what is published, never what the tracker fits, stores or decides.
    assert tracked["rows"].keys() == tracked_without["rows"].keys()
    for image, row in tracked["rows"].items():
        other = tracked_without["rows"][image]
        assert row["status"] == other["status"], image
        assert (row["pose"] is None) == (other["pose"] is None), image
        np.testing.assert_array_equal(row["own_pose"], other["own_pose"], err_msg=str(image))
    np.testing.assert_array_equal(tracked["stored"], tracked_without["stored"])
    # Without this, a setting that does nothing would pass the checks above.
    last = tracked["meta"]["still_last_frame"]
    assert not np.allclose(tracked["rows"][last]["pose"], tracked_without["rows"][last]["pose"], atol=1e-4)

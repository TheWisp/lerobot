"""Analytical controls plus real surface-session consumption of a temporal EKF."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lerobot.policies.flash.experimental_surface_session import (
    GrowingSurfaceConfig,
    GrowingSurfaceSession,
    PoseHint,
)
from lerobot.policies.flash.surface_kalman import MeasuredGroupMotion, PoseKalmanFilter, rotate_covariance
from lerobot.policies.flash.surface_observation import move
from lerobot.policies.flash.surface_uncertainty import PoseUncertaintyConfig
from tests.policies.flash.test_experimental_surface_session import points, prepared_frames, transform


def config(**kwargs):
    return PoseUncertaintyConfig(enabled=True, mode="kalman", **kwargs)


@pytest.mark.parametrize("measurement_std", [0.002, 0.5])
def test_large_disagreement_still_weights_strong_and_weak_measurements(measurement_std):
    f = PoseKalmanFilter(
        np.eye(4),
        np.zeros(3),
        0.0,
        config(initial_position_std_m=0.01, reset_on_geometry_conflict=False),
    )
    info = np.zeros((6, 6))
    info[5, 5] = 1 / measurement_std**2
    result = f.correct(transform(x=0.2, z=0.1), info, np.array([0.2, 0, 0.1]))
    assert result["accepted"] and result["reason"] == "corrected"
    gain = 0.01**2 / (0.01**2 + measurement_std**2)
    assert f.pose[2, 3] == pytest.approx(gain * 0.1)
    assert f.pose[0, 3] == 0  # No information in this direction.
    assert f.covariance[5, 5] == pytest.approx((1 - gain) * 0.01**2)
    if measurement_std == 0.002:
        assert result["innovation_squared"] > result["innovation_limit"]


def test_correction_requires_measurement_information():
    f = PoseKalmanFilter(
        np.eye(4),
        np.zeros(3),
        0.0,
        config(reset_on_geometry_conflict=False),
    )
    before = f.snapshot()
    result = f.correct(transform(x=0.2), np.zeros((6, 6)), np.zeros(3))
    assert not result["accepted"] and result["reason"] == "no_observation_information"
    np.testing.assert_array_equal(f.pose, before["pose"])
    np.testing.assert_array_equal(f.covariance, before["covariance"])


@pytest.mark.parametrize("prior_std,measurement_std,expected_mm", [(0.002, 0.004, 0.8), (0.004, 0.002, 3.2)])
def test_both_covariances_change_the_output_as_analytic_scalar_kalman_gain(
    prior_std, measurement_std, expected_mm
):
    f = PoseKalmanFilter(np.eye(4), np.zeros(3), 0.0, config())
    f.covariance = np.eye(6) * prior_std**2
    info = np.zeros((6, 6))
    info[5, 5] = 1 / measurement_std**2
    result = f.correct(transform(z=0.004), info, np.array([0.0, 0.0, 0.004]))
    assert result["accepted"]
    assert f.pose[2, 3] * 1000 == pytest.approx(expected_mm)
    assert f.covariance[5, 5] == pytest.approx(0.0000032)
    # Unmeasured x/y directions retain their prior uncertainty.
    assert f.covariance[3, 3] == prior_std**2


def test_visible_plane_corrects_depth_without_inventing_in_plane_measurements():
    f = PoseKalmanFilter(np.eye(4), np.zeros(3), 0.0, config(initial_position_std_m=0.01))
    info = np.zeros((6, 6))
    info[5, 5] = 1 / 0.01**2
    result = f.correct(transform(x=0.2, z=0.004), info, np.array([0.2, 0.0, 0.004]))
    assert result["accepted"]
    assert f.pose[2, 3] == pytest.approx(0.002)
    assert f.pose[0, 3] == pytest.approx(0.0)


def test_rotation_correction_uses_fixed_object_center_not_camera_origin():
    center = np.array([0.2, -0.1, 0.6])
    f = PoseKalmanFilter(np.eye(4), center, 0.0, config(initial_rotation_std_deg=10))
    measurement = np.eye(4)
    measurement[:3, :3] = Rotation.from_euler("y", 20, degrees=True).as_matrix()
    measurement[:3, 3] = center - measurement[:3, :3] @ center
    info = np.zeros((6, 6))
    info[1, 1] = 1 / np.deg2rad(10) ** 2
    result = f.correct(measurement, info, center)
    assert result["accepted"]
    np.testing.assert_allclose(f.pose[:3, :3], Rotation.from_euler("y", 10, degrees=True).as_matrix())
    np.testing.assert_allclose(f.center(), center)
    assert f.covariance[1, 1] == pytest.approx(np.deg2rad(10) ** 2 / 2)


def test_sequential_updates_carry_posterior_covariance_instead_of_resetting():
    f = PoseKalmanFilter(np.eye(4), np.zeros(3), 0.0, config(initial_position_std_m=0.002))
    info = np.zeros((6, 6))
    info[5, 5] = 1 / 0.002**2
    f.correct(transform(z=0.002), info, np.array([0.0, 0.0, 0.002]))
    assert f.pose[2, 3] == pytest.approx(0.001)
    f.correct(transform(z=0.002), info, np.array([0.0, 0.0, 0.002]))
    assert f.pose[2, 3] == pytest.approx(0.004 / 3)
    assert f.covariance[5, 5] == pytest.approx(0.002**2 / 3)


def test_no_information_cannot_confirm_or_reset_a_pose():
    f = PoseKalmanFilter(np.eye(4), np.zeros(3), 0.0, config())
    before = f.covariance.copy()
    result = f.correct(transform(x=0.2), np.zeros((6, 6)), np.zeros(3), contradicted=True)
    assert not result["accepted"]
    np.testing.assert_array_equal(f.pose, np.eye(4))
    np.testing.assert_array_equal(f.covariance, before)


def test_changing_measurement_pivot_does_not_change_the_filter_update():
    # Same linearized measurement, written about two different origins.
    a = PoseKalmanFilter(np.eye(4), np.zeros(3), 0.0, config())
    b = PoseKalmanFilter(np.eye(4), np.zeros(3), 0.0, config())
    measured = transform(z=0.004)
    center = np.array([0.0, 0.0, 0.004])
    pivot = center + [0.1, 0.0, 0.0]
    information = np.diag([100.0, 200.0, 300.0, 1e5, 2e5, 3e5])
    # Translation at the shifted point gains omega cross [0.1, 0, 0].
    from lerobot.policies.flash.surface_kalman import skew

    center_to_pivot = np.eye(6)
    center_to_pivot[3:, :3] = -skew(pivot - center)
    inverse = np.linalg.inv(center_to_pivot)
    a.correct(measured, information, center)
    b.correct(measured, inverse.T @ information @ inverse, pivot)
    np.testing.assert_allclose(a.pose, b.pose, atol=1e-12)
    np.testing.assert_allclose(a.covariance, b.covariance, atol=1e-12)


def test_hidden_group_moves_corrected_pose_and_increases_uncertainty():
    p = points()
    f = PoseKalmanFilter(transform(x=0.003), p.mean(0), 0.0, config())
    before = f.covariance.copy()
    motion = MeasuredGroupMotion(p, p + [0.01, 0.0, 0.0], 0.0, 0.1, "surroundings")
    f.predict(0.1, np.eye(4), np.eye(4), motion)
    assert f.pose[0, 3] == pytest.approx(0.013)
    assert np.linalg.eigvalsh(f.covariance - before).min() > 0
    assert f.last_prediction["motion_covariance"] is not None
    pose, covariance = f.pose.copy(), f.covariance.copy()
    with pytest.raises(ValueError, match="consecutive"):
        f.predict(0.2, transform(x=0.1), np.eye(4), motion)
    np.testing.assert_array_equal(f.pose, pose)
    np.testing.assert_array_equal(f.covariance, covariance)


def test_camera_rotation_transports_pose_and_covariance_without_world_motion():
    f = PoseKalmanFilter(transform(x=0.1), np.zeros(3), 0.0, config())
    f.covariance = np.diag([0.01, 0.02, 0.03, 0.001, 0.002, 0.003])
    original = f.covariance.copy()
    camera = np.eye(4)
    camera[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    camera[:3, 3] = [0.02, 0.03, 0.0]
    f.predict(0.1, camera, np.linalg.inv(camera))
    np.testing.assert_allclose(f.pose, camera @ transform(x=0.1), atol=1e-12)
    expected = rotate_covariance(original, camera[:3, :3])
    np.testing.assert_allclose(f.covariance - np.asarray(f.last_prediction["process_covariance"]), expected)


def test_process_noise_depends_on_elapsed_time_not_frame_count():
    a = PoseKalmanFilter(np.eye(4), np.zeros(3), 0.0, config())
    b = PoseKalmanFilter(np.eye(4), np.zeros(3), 0.0, config())
    a.predict(1.0, np.eye(4), np.eye(4))
    for t in np.linspace(0.1, 1.0, 10):
        b.predict(t, np.eye(4), np.eye(4))
    np.testing.assert_allclose(a.covariance, b.covariance)


def test_legacy_reset_is_separate_from_normal_covariance_weighted_correction():
    measurement = transform(z=0.1)
    for reset in (False, True):
        f = PoseKalmanFilter(np.eye(4), np.zeros(3), 0.0, config(reset_on_geometry_conflict=reset))
        result = f.correct(measurement, np.eye(6) * 1e6, measurement[:3, 3], contradicted=True)
        assert result["accepted"]
        if reset:
            np.testing.assert_allclose(f.pose, measurement)
        else:
            gain = 0.005**2 / (0.005**2 + 0.001**2)
            assert f.pose[2, 3] == pytest.approx(gain * 0.1)
            assert result["reason"] == "corrected"


def test_actual_session_hidden_motion_camera_change_and_reappearance(monkeypatch):
    prepare, rgb, depth, mask, k = prepared_frames(monkeypatch)
    session = GrowingSurfaceSession(
        prepare.shape_config, GrowingSurfaceConfig(uncertainty=config(), retain_unobserved_pose=True)
    )
    session.update(prepare.prepare(rgb, depth, mask, k, 0), 0.0)
    original = session.store.points.copy()
    prior = session.kalman.covariance.copy()
    p = points()
    # The group's pose, not the prior its motion moved, is what a hidden object shows.
    hint = PoseHint(
        transform(z=0.025),
        "group",
        0.1,
        0.0,
        0,
        motion=MeasuredGroupMotion(p, p + [0.0, 0.0, 0.02], 0.0, 0.1, "group"),
    )
    result = session.update(prepare.prepare(rgb, depth, mask & False, k, 1), 0.1, hint=hint)
    assert result["status"] == "predicted"
    np.testing.assert_allclose(np.asarray(result["camera_from_reference"])[2, 3], 0.025, atol=1e-9)
    np.testing.assert_array_equal(session.store.points, original)
    assert np.linalg.eigvalsh(session.kalman.covariance - prior).min() > 0
    # Current depth is actually 30mm farther than initialization. The group's
    # position must not prevent this real surface fit from correcting it.
    result = session.update(prepare.prepare(rgb, depth + 0.03, mask, k, 2), 0.2)
    assert result["status"] == "observed_candidate"
    assert abs(np.asarray(result["camera_from_reference"])[2, 3] - 0.03) < 0.005
    assert result["diagnostics"]["kalman"]["prior_rejected_by_depth_mask"]
    assert result["diagnostics"]["kalman"]["gain"] is not None


def test_group_rotation_is_measured_from_visible_points():
    p = points()
    pivot = p.mean(0)
    motion_pose = np.eye(4)
    motion_pose[:3, :3] = Rotation.from_euler("y", 20, degrees=True).as_matrix()
    motion_pose[:3, 3] = pivot - motion_pose[:3, :3] @ pivot
    f = PoseKalmanFilter(np.eye(4), pivot, 0.0, config())
    f.predict(0.1, np.eye(4), np.eye(4), MeasuredGroupMotion(p, move(p, motion_pose), 0.0, 0.1, "support"))
    np.testing.assert_allclose(f.pose, motion_pose, atol=1e-12)
    assert np.linalg.eigvalsh(f.covariance).min() > 0


def test_checked_fit_updates_prediction_without_claiming_measurement_certainty():
    center = np.array([0.2, -0.1, 0.6])
    f = PoseKalmanFilter(np.eye(4), center, 0.0, config())
    prior = f.snapshot()
    measured = transform(x=0.02)
    measured[:3, :3] = Rotation.from_euler("y", 30, degrees=True).as_matrix()
    measured[:3, 3] += center - measured[:3, :3] @ center
    f.accept_checked_fit(measured)
    np.testing.assert_array_equal(f.pose, measured)
    np.testing.assert_array_equal(f.covariance, prior["covariance"])
    # Prediction must start from the fallback, including camera compensation.
    camera = transform(z=0.01)
    f.predict(0.1, camera, np.eye(4))
    np.testing.assert_allclose(f.pose, camera @ measured)


@pytest.mark.parametrize(
    "group,prediction_x,group_veto",
    [
        # A prediction the frame supports is still not a pose of its own.
        (None, 0.0, False),
        ("supported", 0.1, False),
        ("contradicted", 0.0, False),
        ("contradicted", 0.1, True),
    ],
)
def test_rejected_fusion_prefers_checked_group_pose_then_checked_fit(
    monkeypatch, group, prediction_x, group_veto
):
    prepare, rgb, depth, mask, k = prepared_frames(monkeypatch)
    session = GrowingSurfaceSession(
        prepare.shape_config,
        GrowingSurfaceConfig(
            uncertainty=config(reset_on_geometry_conflict=False), allow_fitted_pose_fallback=True
        ),
    )
    session.update(prepare.prepare(rgb, depth, mask, k, 0), 0.0)
    surface = session.store.points.copy()
    version = session.store.version
    session.pose = session.kalman.pose = transform(z=prediction_x)
    real_correct = session.kalman.correct

    def bad_fusion(*args, **kwargs):
        result = real_correct(*args, **kwargs)
        assert result["accepted"]
        session.kalman.pose = transform(z=0.2)
        return result

    # Force only the fused result to contradict depth. The fitter and every
    # candidate/group acceptance check still consume actual RGB-D geometry.
    monkeypatch.setattr(session.kalman, "correct", bad_fusion)
    group_pose = {None: None, "supported": np.eye(4), "contradicted": transform(z=0.1)}[group]
    result = session.update(
        prepare.prepare(rgb, depth, mask, k, 1),
        0.1,
        hint=None if group_pose is None else PoseHint(group_pose, "group", 0.1, 0.0, 0),
        candidate_check=(lambda *_: (False, {})) if group_veto else None,
    )
    assert result["diagnostics"]["kalman"]["reason"] == (
        "surface_group_disagreement" if group_veto else "fused_pose_contradicts_observation"
    )
    assert not result["diagnostics"]["kalman"]["accepted"]
    assert session.store.version == version
    np.testing.assert_array_equal(session.store.points, surface)
    assert session.accepted_frame == 0
    prior_covariance = session.kalman.last_prediction["prior_covariance"]
    if group_veto:
        assert result["status"] == "lost"
        assert not result["diagnostics"]["pose_fallback"]["accepted"]
        np.testing.assert_allclose(session.kalman.covariance, prior_covariance)
    elif group == "supported":
        np.testing.assert_allclose(result["camera_from_reference"], group_pose)
        assert result["status"] == "predicted"
        assert result["diagnostics"]["prediction_source"] == "group"
        assert result["diagnostics"]["pose_fallback"]["source"] == "group"
        # The next frame predicts from the published group pose, at the prior uncertainty.
        np.testing.assert_allclose(session.kalman.pose, group_pose)
        np.testing.assert_array_equal(session.kalman.covariance, prior_covariance)
    else:
        assert result["status"] == "observed_candidate"
        assert result["diagnostics"]["pose_fallback"]["source"] == "checked_surface_fit"
        assert np.abs(np.asarray(result["camera_from_reference"])[:3, 3]).max() < 0.005
        np.testing.assert_allclose(result["camera_from_reference"], session.kalman.pose)
        np.testing.assert_array_equal(session.kalman.covariance, prior_covariance)

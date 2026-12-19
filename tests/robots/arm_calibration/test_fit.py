"""The calibration fit must recover a known camera, fingertip and zero errors from touches alone."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from scipy.optimize import least_squares  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from lerobot.robots.arm_calibration.fit import (  # noqa: E402
    CorrectedModel,
    Touch,
    choose_zeros,
    fit,
    fit_tool_only,
    predicted_miss,
    revisit_miss,
    verify_target,
)
from lerobot.robots.cartesian_model import CartesianModel  # noqa: E402

NAMES = tuple(f"joint_{i}.pos" for i in range(1, 7))
# A 6-joint arm: pan, shoulder, elbow, forearm roll, wrist pitch, wrist roll.
AXES = "zyyxyx"
LINKS = np.array([[0, 0, 0.10], [0, 0, 0.05], [0.30, 0, 0], [0.25, 0, 0], [0.05, 0, 0], [0.05, 0, 0]])
FLANGE = np.array([0.03, 0.0, 0.0])
Q0 = np.array([0.0, -20.0, 70.0, 0.0, 40.0, 0.0])
TRUE_TOOL = np.array([0.12, 0.01, -0.02])
TRUE_ZEROS = {"joint_2.pos": 2.0, "joint_3.pos": -1.5, "joint_4.pos": 1.0, "joint_5.pos": 2.5}
MIDDLE = set(NAMES[1:-1])
NOISE_M = 5e-4


def _rot(axis: str, deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


def _pose(rotation=None, t=(0.0, 0.0, 0.0)) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = np.eye(3) if rotation is None else rotation
    out[:3, 3] = t
    return out


TRUE_CAM = _pose(Rotation.from_euler("xyz", [210, 5, 90], degrees=True).as_matrix(), (0.45, 0.4, 0.6))


class SerialArm:
    def forward_kinematics(self, q_deg: np.ndarray) -> np.ndarray:
        pose = np.eye(4)
        for axis, link, q in zip(AXES, LINKS, q_deg, strict=True):
            pose = pose @ _pose(t=link) @ _pose(_rot(axis, q))
        return pose @ _pose(t=FLANGE)

    def inverse_kinematics(
        self, seed_deg: np.ndarray, target: np.ndarray, orientation_weight: float = 1.0
    ) -> np.ndarray:
        def error(q):
            pose = self.forward_kinematics(q)
            turn = Rotation.from_matrix(target[:3, :3].T @ pose[:3, :3]).as_rotvec()
            return np.concatenate([pose[:3, 3] - target[:3, 3], 0.1 * orientation_weight * turn])

        return least_squares(error, np.asarray(seed_deg, dtype=float), xtol=1e-14, ftol=1e-14, gtol=1e-14).x


def make_model(units=(1.0,) * 6) -> CartesianModel:
    return CartesianModel(SerialArm(), NAMES, units, "gripper.pos", (-180.0,) * 6, (180.0,) * 6)


def corner_touch(truth: CorrectedModel, q: np.ndarray, rng, noise: float = NOISE_M) -> Touch:
    cam = np.linalg.inv(TRUE_CAM) @ np.append(truth.tip(q), 1.0)
    return Touch("corner", q, cam[:3] + rng.normal(0, noise, 3), cam_scatter_m=NOISE_M)


def reading_for(truth: CorrectedModel, tip_pose: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """Joint readings that put the true fingertip at ``tip_pose``, solved on the bare arm."""
    flange = tip_pose @ _pose(t=-truth.tool_offset_m)
    return truth.model.kinematics.inverse_kinematics(seed + truth.delta_deg, flange) - truth.delta_deg


def pivot_touches(truth, rotations, rng, noise=3e-4, group=0) -> list[Touch]:
    start = truth.pose(Q0)
    touches = []
    for rotation in rotations:
        tip = _pose(start[:3, :3] @ rotation, start[:3, 3] + rng.normal(0, noise, 3))
        touches.append(Touch("pivot", reading_for(truth, tip, Q0), group=group))
    return touches


TWO_AXIS_TILTS = [
    np.eye(3),
    _rot("y", 15),
    _rot("y", -15),
    _rot("z", 15),
    _rot("z", -15),
    _rot("y", 10) @ _rot("z", 10),
    _rot("x", 20),
    _rot("x", -20),
]


@pytest.fixture(scope="module")
def session():
    rng = np.random.default_rng(0)
    model = make_model()
    truth = CorrectedModel(model, TRUE_ZEROS, TRUE_TOOL)
    pivots = pivot_touches(truth, TWO_AXIS_TILTS, rng)
    corners = [corner_touch(truth, Q0 + rng.uniform(-25, 25, 6), rng) for _ in range(20)]
    result = fit(model, pivots + corners, fit_zeros=True)
    return model, truth, pivots, corners, result


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(a.T @ b).as_rotvec())))


def test_fit_recovers_camera_tool_and_middle_zeros(session):
    model, truth, pivots, corners, result = session
    assert result.determined and result.weak == ()
    assert np.linalg.norm(result.T_base_cam[:3, 3] - TRUE_CAM[:3, 3]) < 2.5e-3
    assert _angle_deg(result.T_base_cam[:3, :3], TRUE_CAM[:3, :3]) < 0.25
    assert np.linalg.norm(result.tool_offset_m - TRUE_TOOL) < 2e-3
    assert set(result.joint_zero_deg) == MIDDLE
    for name, value in result.joint_zero_deg.items():
        assert value == pytest.approx(TRUE_ZEROS[name], abs=0.25)
    assert result.rms_m < 2 * NOISE_M

    without = fit(model, pivots + corners, fit_zeros=False)
    assert without.joint_zero_deg == {}
    assert without.rms_m > 2 * result.rms_m


def test_revisit_touches_never_enter_the_fit(session):
    model, truth, pivots, corners, result = session
    bogus = Touch("revisit", Q0, np.array([5.0, 5.0, 5.0]))
    again = fit(model, pivots + corners + [bogus], fit_zeros=True)
    assert all(t.kind != "revisit" for t in again.touches)
    np.testing.assert_allclose(again.T_base_cam, result.T_base_cam, atol=1e-9)


def test_first_and_last_joint_zeros_are_absorbed_not_fitted():
    """The first trades with the camera's turn about it, the last with the tool point."""
    rng = np.random.default_rng(1)
    model = make_model()
    truth = CorrectedModel(model, {"joint_1.pos": 3.0, "joint_6.pos": -4.0}, TRUE_TOOL)
    corners = [corner_touch(truth, Q0 + rng.uniform(-25, 25, 6), rng) for _ in range(16)]
    result = fit(model, corners, fit_zeros=False)
    assert result.determined
    assert result.rms_m < 2 * NOISE_M
    assert set(fit(model, corners, fit_zeros=True).joint_zero_deg) == MIDDLE


def test_one_orientation_is_not_determined_until_the_tilt_varies():
    rng = np.random.default_rng(2)
    model = make_model()
    truth = CorrectedModel(model, {}, TRUE_TOOL)
    start = truth.pose(Q0)
    same = [
        corner_touch(truth, reading_for(truth, _pose(start[:3, :3], start[:3, 3] + step), Q0), rng, 0.0)
        for step in ([0, 0, 0], [0.05, 0, 0], [0, 0.06, 0], [0.04, 0.05, 0.02])
    ]
    flat = fit(model, same, fit_zeros=False)
    assert not flat.determined
    assert {"tool_point", "camera_translation"} <= set(flat.weak)
    assert flat.covariance is None
    with pytest.raises(ValueError, match="not determined"):
        predicted_miss(flat, [(same[0].cam_xyz, NOISE_M)])

    tilted = [corner_touch(truth, Q0 + rng.uniform(-25, 25, 6), rng) for _ in range(6)]
    assert fit(model, same + tilted, fit_zeros=False).determined


def test_pivot_touches_find_the_fingertip_but_not_along_a_single_turn_axis():
    rng = np.random.default_rng(3)
    model = make_model()
    truth = CorrectedModel(model, TRUE_ZEROS, TRUE_TOOL)
    tool = fit_tool_only(model, pivot_touches(truth, TWO_AXIS_TILTS, rng), TRUE_ZEROS)
    assert tool.determined
    assert np.linalg.norm(tool.tool_offset_m - TRUE_TOOL) < 2e-3
    assert 0 < tool.sigma_along_m < 5e-3 and 0 < tool.sigma_across_m < 5e-3

    about_z = [_rot("z", deg) for deg in (-20, -10, 0, 10, 20)]
    spun = fit_tool_only(model, pivot_touches(truth, about_z, rng, noise=0.0), TRUE_ZEROS)
    assert not spun.determined and spun.covariance is None
    assert abs(spun.weak_axis @ [0, 0, 1]) == pytest.approx(1.0, abs=1e-6)


def test_predicted_miss_is_the_size_of_the_revisit_miss(session):
    model, truth, pivots, corners, result = session
    rng = np.random.default_rng(4)
    predicted = predicted_miss(result, [(c.cam_xyz, NOISE_M) for c in corners])
    assert np.all(predicted.per_corner_m >= np.sqrt(3) * NOISE_M)
    held_out = [corner_touch(truth, Q0 + rng.uniform(-25, 25, 6), rng) for _ in range(10)]
    revisits = np.median([revisit_miss(result, t.cam_xyz, t.q_deg) for t in held_out])
    assert 0.25 < revisits / predicted.median_m < 4


def test_choose_zeros_keeps_corrections_the_arm_needs(session):
    model, truth, pivots, corners, result = session
    choice = choose_zeros(model, pivots + corners)
    assert choice.kept_zeros
    assert choice.loo_with_m < choice.loo_without_m
    assert set(choice.result.joint_zero_deg) == MIDDLE


def test_corrected_inverse_round_trips_forward():
    model = make_model(units=(1.0, 2.0, 1.0, 0.5, 1.0, 1.0))
    corrected = CorrectedModel(model, TRUE_ZEROS, TRUE_TOOL)

    def state(q_deg):
        return dict(zip(NAMES, q_deg * np.asarray(model.units_per_degree), strict=True))

    target = corrected.forward(state(Q0 + [10, -5, 8, 6, -7, 12]))
    action = corrected.inverse(state(Q0), target)
    np.testing.assert_allclose(corrected.forward(action), target, atol=1e-7)
    # The zeros matter: the bare model with the same fingertip lands elsewhere.
    bare = CorrectedModel(model, {}, TRUE_TOOL)
    assert np.linalg.norm(bare.forward(action)[:3, 3] - target[:3, 3]) > 5e-3


def test_verify_target_hovers_above_the_corner_toward_the_camera(session):
    model, truth, pivots, corners, result = session
    cam = corners[0].cam_xyz
    away = cam / np.linalg.norm(cam)  # a normal pointing away from the camera gets flipped
    current = result.corrected.pose(Q0)
    goal = verify_target(result, cam, away, 0.02, current)
    corner_base = result.T_base_cam[:3, :3] @ cam + result.T_base_cam[:3, 3]
    toward = -result.T_base_cam[:3, :3] @ away
    np.testing.assert_allclose(goal[:3, 3], corner_base + 0.02 * toward, atol=1e-12)
    np.testing.assert_allclose(goal[:3, :3], current[:3, :3])
    np.testing.assert_allclose(verify_target(result, cam, -away, 0.02, current), goal)

    action = result.corrected.inverse(dict(zip(NAMES, Q0, strict=True)), goal)
    np.testing.assert_allclose(result.corrected.forward(action), goal, atol=1e-7)

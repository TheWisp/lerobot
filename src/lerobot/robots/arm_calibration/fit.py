#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A fixed camera's pose, the fingertip and joint-zero corrections, from fingertip touches.

A touch rests the fingertip on a point and records the joint readings ``q``:

- ``corner``: on a tag corner the camera measured, so ``T_base_cam · cam = tip(q)``;
- ``pivot``: on one point nobody measured, from several orientations, so ``tip(q)``
  is one unknown point for every touch of its group;
- ``revisit``: a check on a finished fit; it never enters one.

``tip(q) = FK(q + δ) · tool``: a reading ``q`` is the model's joint angle ``q + δ``,
and ``tool`` is the fingertip on the model's tool frame. The zeros of the first and
last joint are never fitted: the first trades exactly with turning the camera about
the first axis, the last with turning the tool point about the last.

Requires scipy (``lerobot[scipy-dep]``), imported where it is used.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

import numpy as np

TouchKind = Literal["pivot", "corner", "revisit"]

#: Smallest ratio of the smallest to the largest singular value of the column-scaled
#: data Jacobian at which every unknown counts as determined.
CONDITIONING_LIMIT = 1e-3
#: How far, per axis, a fingertip resting on a point may sit from it.
TOUCH_SIGMA_M = 1e-3
#: Standard deviation of the prior pulling each zero correction to zero.
ZERO_PRIOR_DEG = 5.0
#: A parameter belongs to a weak direction when its share of that singular vector
#: is at least this fraction of the largest share.
WEAK_SHARE = 0.3


def _translation(offset: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, 3] = offset
    return out


def _rotation(rotvec: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(rotvec).as_matrix()


def _rotvec(matrix: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(matrix).as_rotvec()


def _pose(rotvec: np.ndarray, t: np.ndarray) -> np.ndarray:
    out = _translation(t)
    out[:3, :3] = _rotation(rotvec)
    return out


def kabsch(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Rigid 4x4 transform taking ``(n, 3)`` ``src`` onto ``dst`` in the least-squares sense."""
    src, dst = np.asarray(src, dtype=float), np.asarray(dst, dtype=float)
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    u, _sv, vt = np.linalg.svd((src - mu_s).T @ (dst - mu_d))
    sign = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    r = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    out = _translation(mu_d - r @ mu_s)
    out[:3, :3] = r
    return out


class CorrectedModel:
    """A :class:`~lerobot.robots.cartesian_model.CartesianModel` with zero corrections and a fingertip.

    ``FK_true(q_cmd) = FK_nominal(q_cmd + δ)``: a reading (or command) ``q`` is the
    model's joint angle ``q + δ``. Poses are of the fingertip frame: the tool frame's
    rotation, at the fingertip. ``joint_zero_deg`` is keyed by ``model.joint_names``;
    absent joints have no correction.
    """

    def __init__(
        self,
        model: Any,
        joint_zero_deg: Mapping[str, float] | None = None,
        tool_offset_m: np.ndarray | Sequence[float] | None = None,
    ) -> None:
        names = tuple(model.joint_names)
        zeros = {str(k): float(v) for k, v in (joint_zero_deg or {}).items()}
        if unknown := set(zeros) - set(names):
            raise ValueError(f"Zero corrections for joints the model lacks: {sorted(unknown)}")
        tool = np.zeros(3) if tool_offset_m is None else np.asarray(tool_offset_m, dtype=float).reshape(3)
        if not np.isfinite(tool).all() or not np.isfinite(list(zeros.values())).all():
            raise ValueError("Zero corrections and the tool offset must be finite")
        self.model = model
        self.joint_zero_deg = zeros
        self.delta_deg = np.array([zeros.get(name, 0.0) for name in names])
        self.tool_offset_m = tool
        self._tool = _translation(tool)

    def pose(self, q_deg: np.ndarray) -> np.ndarray:
        """4x4 fingertip pose in the base frame for readings ``q_deg`` (model order, degrees)."""
        flange = self.model.kinematics.forward_kinematics(np.asarray(q_deg, dtype=float) + self.delta_deg)
        return np.asarray(flange, dtype=float) @ self._tool

    def tip(self, q_deg: np.ndarray) -> np.ndarray:
        return self.pose(q_deg)[:3, 3]

    def forward(self, state: Mapping[str, float]) -> np.ndarray:
        return self.pose(self.model.degrees(state))

    def inverse(
        self, state: Mapping[str, float], target: np.ndarray, *, orientation_weight: float | None = None
    ) -> dict[str, float]:
        """Action-unit joints that put the fingertip frame at ``target``, seeded from ``state``.

        ``orientation_weight``, when given, goes to the solver: low lets the fingertip position win
        when its position and its turn cannot both be met.
        """
        seed = self.model.degrees(state) + self.delta_deg
        flange = np.asarray(target, dtype=float) @ _translation(-self.tool_offset_m)
        weight = {} if orientation_weight is None else {"orientation_weight": orientation_weight}
        q = np.asarray(self.model.kinematics.inverse_kinematics(seed, flange, **weight), dtype=float)
        q = q - self.delta_deg
        if not np.isfinite(q).all():
            raise ValueError("Robot IK produced nonfinite joints")
        # Limits bound the motor, so they apply to the command, not the model angle.
        q = np.clip(q, self.model.lower_deg, self.model.upper_deg)
        return dict(zip(self.model.joint_names, q * np.asarray(self.model.units_per_degree), strict=True))


@dataclass(eq=False)
class Touch:
    """One fingertip touch: ``q_deg`` in model joint order, ``cam_xyz`` the corner in camera
    metres (None for a pivot on an unmeasured point), ``group`` the pivot point it shares."""

    kind: TouchKind
    q_deg: np.ndarray
    cam_xyz: np.ndarray | None = None
    group: int | None = None
    tag_uid: int | None = None
    corner: int | None = None
    cam_scatter_m: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ("pivot", "corner", "revisit"):
            raise ValueError(f"Unknown touch kind {self.kind!r}")
        self.q_deg = np.asarray(self.q_deg, dtype=float)
        if self.cam_xyz is not None:
            self.cam_xyz = np.asarray(self.cam_xyz, dtype=float).reshape(3)
        if self.kind == "pivot" and self.group is None:
            raise ValueError("A pivot touch needs its group")
        if self.kind != "pivot" and self.cam_xyz is None:
            raise ValueError(f"A {self.kind} touch needs the corner from the camera")


@dataclass(eq=False)
class FitResult:
    """A fit of the camera pose, tool point, zero corrections and pivot points.

    ``params``/``param_names``/``covariance`` are in fit units: rotation vector (rad)
    and translation (m) of ``T_base_cam``, tool point (m), zero corrections (deg),
    pivot points (m). ``covariance`` is None when the fit is not determined.
    ``residuals_m`` are aligned with ``touches`` (pivot and corner touches only).
    """

    T_base_cam: np.ndarray
    tool_offset_m: np.ndarray
    joint_zero_deg: dict[str, float]
    pivot_points_m: dict[Any, np.ndarray]
    touches: tuple[Touch, ...]
    residuals_m: np.ndarray
    rms_m: float
    determined: bool
    weak: tuple[str, ...]
    conditioning: float
    params: np.ndarray
    param_names: tuple[str, ...]
    covariance: np.ndarray | None
    corrected: CorrectedModel = field(repr=False)


def _conditioning(
    jac: np.ndarray, labels: Sequence[str], limit: float
) -> tuple[bool, tuple[str, ...], float]:
    """Is every unknown determined by ``jac``'s rows? Columns are scaled to unit norm so the
    verdict does not depend on units; the near-null singular vectors name the weak unknowns."""
    norms = np.linalg.norm(jac, axis=0)
    unseen = norms <= 1e-12 * max(float(norms.max()), 1e-300)
    scaled = jac / np.where(unseen, 1.0, norms)
    _u, sv, vt = np.linalg.svd(scaled, full_matrices=True)
    sv = np.concatenate([sv, np.zeros(jac.shape[1] - len(sv))])
    ratio = float(sv[-1] / sv[0]) if sv[0] > 0 else 0.0
    weak_idx = set(np.flatnonzero(unseen))
    for value, vector in zip(sv, vt, strict=True):
        if value <= limit * sv[0]:
            share = np.abs(vector)
            weak_idx |= set(np.flatnonzero(share >= WEAK_SHARE * share.max()))
    weak = tuple(dict.fromkeys(labels[i] for i in sorted(weak_idx)))
    return not weak_idx, weak, ratio


def _covariance(jac: np.ndarray, chi2: float, dof: int) -> np.ndarray:
    # Scale by the reduced chi-square when residuals exceed the noise model, never below it:
    # a lucky handful of touches must not claim more precision than the model allows.
    return max(1.0, chi2 / dof if dof > 0 else 1.0) * np.linalg.pinv(jac.T @ jac)


class _Problem:
    """Parameter layout and residuals of one fit: ``[rotvec, t, tool?, zeros, pivots]``."""

    def __init__(
        self,
        model: Any,
        touches: Sequence[Touch],
        fit_zeros: bool,
        fixed_tool: np.ndarray | None,
        fixed_zeros: Mapping[str, float] | None,
        zero_prior_deg: float,
        touch_sigma_m: float,
    ) -> None:
        if fit_zeros and fixed_zeros is not None:
            raise ValueError("Either fit the zero corrections or fix them, not both")
        if zero_prior_deg <= 0 or touch_sigma_m <= 0:
            raise ValueError("The zero prior and the touch sigma must be positive")
        self.model = model
        self.touches = tuple(t for t in touches if t.kind != "revisit")
        if sum(t.kind == "corner" for t in self.touches) < 3:
            raise ValueError("A camera fit needs at least three corner touches")
        names = tuple(model.joint_names)
        self.base = CorrectedModel(model, fixed_zeros)
        self.zero_names = names[1:-1] if fit_zeros else ()
        self.zero_idx = np.array([names.index(n) for n in self.zero_names], dtype=int)
        self.fixed_tool = None if fixed_tool is None else np.asarray(fixed_tool, dtype=float).reshape(3)
        self.groups = list(dict.fromkeys(t.group for t in self.touches if t.kind == "pivot"))
        self.q = np.array([t.q_deg for t in self.touches])
        self.corner = np.array([t.kind == "corner" for t in self.touches])
        self.cam = np.array([t.cam_xyz if t.kind == "corner" else np.zeros(3) for t in self.touches])
        self.group_idx = np.array(
            [self.groups.index(t.group) if t.kind == "pivot" else -1 for t in self.touches]
        )
        self.sigma = np.hypot(
            touch_sigma_m, [t.cam_scatter_m if t.kind == "corner" else 0.0 for t in self.touches]
        )
        self.prior_deg = zero_prior_deg
        self.labels = (
            ["camera_rotation"] * 3
            + ["camera_translation"] * 3
            + (["tool_point"] * 3 if self.fixed_tool is None else [])
            + [f"zero:{n}" for n in self.zero_names]
            + [f"pivot:{g}" for g in self.groups for _ in range(3)]
        )
        axes = ("x", "y", "z")
        self.names = tuple(
            label if label.startswith("zero:") else f"{label}.{axes[i % 3]}"
            for i, label in enumerate(self.labels)
        )
        n_tool = 0 if self.fixed_tool is not None else 3
        self.s_tool = slice(6, 6 + n_tool)
        self.s_zero = slice(self.s_tool.stop, self.s_tool.stop + len(self.zero_names))
        self.s_pivot = slice(self.s_zero.stop, self.s_zero.stop + 3 * len(self.groups))

    def unpack(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tool = self.fixed_tool if self.fixed_tool is not None else x[self.s_tool]
        delta = self.base.delta_deg.copy()
        delta[self.zero_idx] = x[self.s_zero]
        return _pose(x[:3], x[3:6]), tool, delta, x[self.s_pivot].reshape(-1, 3)

    def misses(self, x: np.ndarray) -> np.ndarray:
        """``(n, 3)`` reference point minus fingertip, metres, per touch."""
        pose, tool, delta, pivots = self.unpack(x)
        fk = self.model.kinematics.forward_kinematics
        tips = np.array([np.asarray(fk(q + delta))[:3, :] @ np.append(tool, 1.0) for q in self.q])
        ref = self.cam @ pose[:3, :3].T + pose[:3, 3]
        if self.groups:
            ref[~self.corner] = pivots[self.group_idx[~self.corner]]
        return ref - tips

    def residuals(self, x: np.ndarray) -> np.ndarray:
        data = (self.misses(x) / self.sigma[:, None]).ravel()
        return np.concatenate([data, x[self.s_zero] / self.prior_deg])

    def start(self) -> np.ndarray:
        """Nominal zeros, the pivot-only tool point, and the camera from a rigid fit of corners to tips."""
        tool = self.fixed_tool
        if tool is None:
            pivots = [t for t in self.touches if t.kind == "pivot"]
            tool = (
                fit_tool_only(self.model, pivots, self.base.joint_zero_deg).tool_offset_m
                if pivots
                else np.zeros(3)
            )
        nominal = CorrectedModel(self.model, self.base.joint_zero_deg, tool)
        tips = np.array([nominal.tip(q) for q in self.q])
        camera = kabsch(self.cam[self.corner], tips[self.corner])
        pivots = [tips[self.group_idx == g].mean(axis=0) for g in range(len(self.groups))]
        return np.concatenate(
            [
                _rotvec(camera[:3, :3]),
                camera[:3, 3],
                tool if self.fixed_tool is None else [],
                np.zeros(len(self.zero_names)),
                np.ravel(pivots),
            ]
        )


def _solve(problem: _Problem, x0: np.ndarray | None, conditioning_limit: float) -> FitResult:
    from scipy.optimize import least_squares

    sol = least_squares(problem.residuals, problem.start() if x0 is None else x0, x_scale="jac")
    n_data = 3 * len(problem.touches)
    determined, weak, ratio = _conditioning(sol.jac[:n_data], problem.labels, conditioning_limit)
    chi2 = float(np.sum(sol.fun[:n_data] ** 2))
    covariance = _covariance(sol.jac, chi2, len(sol.fun) - len(sol.x)) if determined else None
    pose, tool, delta, pivots = problem.unpack(sol.x)
    residuals = np.linalg.norm(problem.misses(sol.x), axis=1)
    names = problem.model.joint_names
    zeros = problem.base.joint_zero_deg | {n: float(delta[names.index(n)]) for n in problem.zero_names}
    return FitResult(
        T_base_cam=pose,
        tool_offset_m=np.array(tool, dtype=float),
        joint_zero_deg=zeros,
        pivot_points_m=dict(zip(problem.groups, pivots, strict=True)),
        touches=problem.touches,
        residuals_m=residuals,
        rms_m=float(np.sqrt(np.mean(residuals**2))),
        determined=determined,
        weak=weak,
        conditioning=ratio,
        params=sol.x,
        param_names=problem.names,
        covariance=covariance,
        corrected=CorrectedModel(problem.model, zeros, tool),
    )


def fit(
    model: Any,
    touches: Sequence[Touch],
    *,
    fit_zeros: bool,
    fixed_tool: np.ndarray | Sequence[float] | None = None,
    fixed_zeros: Mapping[str, float] | None = None,
    zero_prior_deg: float = ZERO_PRIOR_DEG,
    touch_sigma_m: float = TOUCH_SIGMA_M,
    conditioning_limit: float = CONDITIONING_LIMIT,
) -> FitResult:
    """Fit ``T_base_cam``, the tool point and zero corrections to corner and pivot touches.

    Corner residuals are ``T_base_cam · cam − tip(q)`` weighted by the touch sigma and the
    corner's scatter; pivot residuals ``pivot_point − tip(q)``; each fitted zero is pulled
    weakly to 0 with ``zero_prior_deg``. Zeros are fitted for every joint but the first and
    last when ``fit_zeros``; otherwise ``fixed_zeros`` (or none) apply. The tool point is
    fitted unless ``fixed_tool``. Revisit touches are ignored.

    ``determined`` judges the data alone, without the prior; ``weak`` names the unknowns in
    the directions the data leaves open (``camera_rotation``, ``camera_translation``,
    ``tool_point``, ``zero:<joint>``, ``pivot:<group>``).

    Raises:
        ValueError: Fewer than three corner touches, or both ``fit_zeros`` and ``fixed_zeros``.
    """
    problem = _Problem(model, touches, fit_zeros, fixed_tool, fixed_zeros, zero_prior_deg, touch_sigma_m)
    return _solve(problem, None, conditioning_limit)


@dataclass(eq=False)
class ToolFit:
    """The fingertip from pivot touches alone.

    ``sigma_along_m`` is the standard deviation along the tool axis (the fitted offset's
    direction), ``sigma_across_m`` the radial one across it; both infinite and
    ``weak_axis`` (tool frame) set when the touches leave the offset undetermined.
    """

    tool_offset_m: np.ndarray
    pivot_points_m: dict[Any, np.ndarray]
    residuals_m: np.ndarray
    rms_m: float
    determined: bool
    conditioning: float
    covariance: np.ndarray | None
    sigma_along_m: float
    sigma_across_m: float
    weak_axis: np.ndarray | None


def fit_tool_only(
    model: Any,
    touches: Sequence[Touch],
    zeros: Mapping[str, float] | None = None,
    *,
    touch_sigma_m: float = TOUCH_SIGMA_M,
    conditioning_limit: float = CONDITIONING_LIMIT,
) -> ToolFit:
    """The fingertip on the tool frame from pivot touches, before any corner is touched.

    Each pivot touch gives ``p_i + R_i d = P_group``, linear in the offset ``d`` and the
    points; rotations about a single tool axis leave ``d`` undetermined along that axis.

    Raises:
        ValueError: No pivot touches.
    """
    pivots = [t for t in touches if t.kind == "pivot"]
    if not pivots:
        raise ValueError("The fingertip step needs pivot touches")
    flange = CorrectedModel(model, zeros)
    groups = list(dict.fromkeys(t.group for t in pivots))
    n_params = 3 + 3 * len(groups)
    a = np.zeros((3 * len(pivots), n_params))
    b = np.zeros(3 * len(pivots))
    for i, touch in enumerate(pivots):
        pose = flange.pose(touch.q_deg)
        g = 3 + 3 * groups.index(touch.group)
        a[3 * i : 3 * i + 3, :3] = pose[:3, :3]
        a[3 * i : 3 * i + 3, g : g + 3] = -np.eye(3)
        b[3 * i : 3 * i + 3] = -pose[:3, 3]
    x, *_ = np.linalg.lstsq(a, b, rcond=None)
    misses = (a @ x - b).reshape(-1, 3)
    residuals = np.linalg.norm(misses, axis=1)
    labels = ["tool_point"] * 3 + [f"pivot:{g}" for g in groups for _ in range(3)]
    determined, _weak, ratio = _conditioning(a, labels, conditioning_limit)
    offset = x[:3]
    covariance = weak_axis = None
    along = across = float("inf")
    if determined:
        chi2 = float(np.sum(misses**2)) / touch_sigma_m**2
        covariance = _covariance(a / touch_sigma_m, chi2, a.shape[0] - n_params)[:3, :3]
        length = np.linalg.norm(offset)
        axis = offset / length if length > 1e-9 else np.array([0.0, 0.0, 1.0])
        along_var = float(axis @ covariance @ axis)
        along = float(np.sqrt(along_var))
        across = float(np.sqrt(max(float(np.trace(covariance)) - along_var, 0.0)))
    else:
        null = np.linalg.svd(a, full_matrices=True)[2][-1][:3]
        weak_axis = null / np.linalg.norm(null) if np.linalg.norm(null) > 1e-12 else None
    return ToolFit(
        tool_offset_m=offset,
        pivot_points_m={g: x[3 + 3 * i : 6 + 3 * i] for i, g in enumerate(groups)},
        residuals_m=residuals,
        rms_m=float(np.sqrt(np.mean(residuals**2))),
        determined=determined,
        conditioning=ratio,
        covariance=covariance,
        sigma_along_m=along,
        sigma_across_m=across,
        weak_axis=weak_axis,
    )


class PredictedMiss(NamedTuple):
    per_corner_m: np.ndarray
    median_m: float


def predicted_miss(result: FitResult, corners: Sequence[tuple[np.ndarray, float]]) -> PredictedMiss:
    """Expected distance between where the fit puts each corner and where it is.

    Per ``(cam_xyz, cam_scatter_m)``: the camera pose's covariance carried to the corner
    in the base frame, plus the corner's own scatter on every axis. Tool point and zero
    uncertainty are left out.

    Raises:
        ValueError: The fit is not determined, or no corners.
    """
    if result.covariance is None:
        raise ValueError("The fit is not determined; its miss cannot be predicted")
    if not corners:
        raise ValueError("No corners to predict a miss for")
    rotvec, cov = result.params[:3], result.covariance[:6, :6]
    per = []
    for cam, scatter in corners:
        point = np.asarray(cam, dtype=float)
        # The base point R(rotvec)·cam + t: translation enters with an identity Jacobian.
        jac = np.hstack([_numeric_jacobian(lambda r, c=point: _rotation(r) @ c, rotvec), np.eye(3)])
        per.append(np.sqrt(np.trace(jac @ cov @ jac.T) + 3.0 * float(scatter) ** 2))
    per_corner = np.array(per)
    return PredictedMiss(per_corner, float(np.median(per_corner)))


def _numeric_jacobian(f: Callable[[np.ndarray], np.ndarray], x: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    cols = []
    for i in range(len(x)):
        step = np.zeros_like(x)
        step[i] = eps
        cols.append((f(x + step) - f(x - step)) / (2 * eps))
    return np.column_stack(cols)


class ZeroChoice(NamedTuple):
    result: FitResult
    kept_zeros: bool
    loo_without_m: float
    loo_with_m: float


def _leave_one_out(problem_args: dict, start: FitResult, conditioning_limit: float) -> float:
    """RMS distance at which each corner touch is predicted by a fit of all the others."""
    touches = list(start.touches)
    misses = []
    for i, touch in enumerate(touches):
        if touch.kind != "corner":
            continue
        try:
            problem = _Problem(touches=touches[:i] + touches[i + 1 :], **problem_args)
        except ValueError:
            return float("inf")
        other = _solve(problem, start.params, conditioning_limit)
        misses.append(revisit_miss(other, touch.cam_xyz, touch.q_deg))
    return float(np.sqrt(np.mean(np.square(misses))))


def choose_zeros(
    model: Any,
    touches: Sequence[Touch],
    *,
    fixed_tool: np.ndarray | Sequence[float] | None = None,
    zero_prior_deg: float = ZERO_PRIOR_DEG,
    touch_sigma_m: float = TOUCH_SIGMA_M,
    conditioning_limit: float = CONDITIONING_LIMIT,
) -> ZeroChoice:
    """Fit with and without zero corrections; keep them only if they predict left-out corners better."""
    results, loo = {}, {}
    for fit_zeros in (False, True):
        args = {
            "model": model,
            "fit_zeros": fit_zeros,
            "fixed_tool": fixed_tool,
            "fixed_zeros": None,
            "zero_prior_deg": zero_prior_deg,
            "touch_sigma_m": touch_sigma_m,
        }
        results[fit_zeros] = _solve(_Problem(touches=touches, **args), None, conditioning_limit)
        loo[fit_zeros] = _leave_one_out(args, results[fit_zeros], conditioning_limit)
    keep = loo[True] < loo[False]
    return ZeroChoice(results[keep], keep, loo[False], loo[True])


def revisit_miss(result: FitResult, cam_xyz: np.ndarray, q_deg: np.ndarray) -> float:
    """Base-frame distance between the corner from the camera and the fingertip at ``q_deg``."""
    corner = result.T_base_cam[:3, :3] @ np.asarray(cam_xyz, dtype=float) + result.T_base_cam[:3, 3]
    return float(np.linalg.norm(corner - result.corrected.tip(q_deg)))


def verify_target(
    result: FitResult,
    cam_xyz: np.ndarray,
    cam_normal: np.ndarray,
    clearance_m: float,
    current_tool_pose: np.ndarray,
) -> np.ndarray:
    """Fingertip pose ``clearance_m`` above a corner along its tag's normal, at the current tool
    orientation: the target for :meth:`CorrectedModel.inverse`. The normal is turned toward the
    camera, which is the side of the tag the arm can reach."""
    cam = np.asarray(cam_xyz, dtype=float)
    normal = np.asarray(cam_normal, dtype=float) / np.linalg.norm(cam_normal)
    if normal @ cam > 0:
        normal = -normal
    rotation, t = result.T_base_cam[:3, :3], result.T_base_cam[:3, 3]
    target = np.eye(4)
    target[:3, :3] = np.asarray(current_tool_pose, dtype=float)[:3, :3]
    target[:3, 3] = rotation @ cam + t + clearance_m * (rotation @ normal)
    return target

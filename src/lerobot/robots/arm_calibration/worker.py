"""A camera calibration session: one process that owns the robot and the fixed camera until it ends.

Commands arrive as JSON lines on stdin; the session's state and the annotated
camera image are written to its directory for the GUI to serve. The arm only
moves toward the gizmo's target, which the operator drags or Verify places,
or to the profile's rest position when the session ends.
"""

from __future__ import annotations

import json
import math
import queue
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .arms import Arm, declared_arms
from .fit import CorrectedModel, Touch, fit, fit_tool_only, predicted_miss, revisit_miss, verify_target
from .store import (
    is_stale,
    load_arm_file,
    motor_stamp,
    new_arm_file,
    save_arm_file,
    upsert_camera,
)
from .tags import TagTracker, corners_from_depth_plane, detect_tags, tag_normal

CONTROL_HZ = 30.0
FRAME_WRITE_S = 0.2
#: Solver orientation weight when the fingertip's turn keeps its position out of reach: the
#: default of lerobot's ``RobotKinematics.inverse_kinematics``, under which position dominates.
POSITION_FIRST = 0.01
#: Ticks the arm must stay short of the reference before the row says it cannot reach the handle.
STALL_TICKS = 10
#: Defaults; every one is a session setting.
DEFAULTS = {
    "walk_m_s": 0.040,
    "turn_deg_s": 30.0,
    "rotation_cap_deg": 60.0,
    "reach_tol_m": 0.004,
    "reach_tol_deg": 3.0,
    # How far the command may lead the real fingertip: on contact, a light press.
    "push_m": 0.005,
    # How long the arm may press before it stops pushing and holds where it is.
    "press_s": 2.0,
    "follow_tol_deg": 12.0,
    "follow_timeout_s": 1.5,
    "jump_deg_s": 360.0,
    "joint_speed_deg_s": 60.0,
    "still_window_s": 0.5,
    "fingertip_touches": 6,
    "fingertip_min_tilt_deg": 15.0,
    "target_miss_m": 0.006,
    "clearance_margin": 3.0,
    "clearance_floor_m": 0.015,
    "dictionary": "DICT_4X4_50",
    "zero_prior_deg": 3.0,
}


def _pose(position, quaternion) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    pose[:3, 3] = position
    return pose


def _pose_json(pose: np.ndarray) -> dict:
    return {
        "position": pose[:3, 3].tolist(),
        "quaternion": Rotation.from_matrix(pose[:3, :3]).as_quat().tolist(),
    }


def _angle(r_a: np.ndarray, r_b: np.ndarray) -> float:
    return float(np.linalg.norm(Rotation.from_matrix(r_a.T @ r_b).as_rotvec()))


def _toward(start: np.ndarray, goal: np.ndarray, max_m: float, max_rad: float) -> np.ndarray:
    """One capped step from ``start`` toward ``goal``: straight line, geodesic rotation."""
    out = np.eye(4)
    delta = goal[:3, 3] - start[:3, 3]
    dist = float(np.linalg.norm(delta))
    out[:3, 3] = start[:3, 3] + (delta * min(1.0, max_m / dist) if dist > 1e-9 else 0)
    rotvec = Rotation.from_matrix(start[:3, :3].T @ goal[:3, :3]).as_rotvec()
    angle = float(np.linalg.norm(rotvec))
    if angle > 1e-9:
        rotvec = rotvec * min(1.0, max_rad / angle)
    out[:3, :3] = start[:3, :3] @ Rotation.from_rotvec(rotvec).as_matrix()
    return out


@dataclass(eq=False)
class Record(Touch):
    """A touch as the session keeps it: confirmed once its tag is seen again in place."""

    confirmed: bool = False
    miss_m: float | None = None
    tag_id: int | None = None

    def to_json(self, model, prefix: str) -> dict:
        names = [n.removeprefix(prefix).removesuffix(".pos") for n in model.joint_names]
        return {
            "kind": self.kind,
            "tag_id": self.tag_id,
            "corner": self.corner,
            "cam_m": None if self.cam_xyz is None else np.asarray(self.cam_xyz).tolist(),
            "joints": dict(zip(names, np.asarray(self.q_deg).tolist(), strict=True)),
            "miss_m": self.miss_m,
        }


def _with_prefix(zeros: dict, prefix: str) -> dict:
    """Saved zeros are keyed by motor name; this arm's model by its action keys."""
    return {f"{prefix}{k.removesuffix('.pos')}.pos": v for k, v in zeros.items()}


def _without_prefix(zeros: dict, prefix: str) -> dict:
    return {k.removeprefix(prefix).removesuffix(".pos"): v for k, v in zeros.items()}


@dataclass
class ArmSession:
    arm: Arm
    model: CorrectedModel
    saved: dict | None
    stale: bool
    tool_known: bool
    touches: list[Record] = field(default_factory=list)
    result: Any = None
    fresh_since_verify: bool = True
    held: dict[str, float] = field(default_factory=dict)
    tool_fit: Any = None


class Session:
    def __init__(self, directory: Path, config: dict, make_robot, make_camera=None, read_stdin=True) -> None:
        self.directory = directory
        self.profile = config["robot"]
        self.camera_name = config["camera"]
        self.camera_fields = config["camera_fields"]
        self.identity = config["camera_identity"]
        self.settings = DEFAULTS | config.get("settings", {})
        self.make_robot = make_robot
        self.make_camera = make_camera
        self.read_stdin = read_stdin
        self.commands: queue.Queue[dict] = queue.Queue()
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.tracker = TagTracker()
        self.frame_jpeg: bytes | None = None
        self.robot = None
        self.camera = None
        self.arms: list[ArmSession] = []
        self.picked = 0
        self.phase = "connecting"
        self.message = ""
        self.failure: str | None = None
        # Jog state, for the picked arm, in its base frame, fingertip frame.
        self.target: np.ndarray | None = None
        self.reference: np.ndarray | None = None
        self.last_cmd: dict[str, float] | None = None
        self.holding = False  # the handle is out of the arm's reach
        self.stalled = 0
        self.short_m = 0.0
        self.lead_m = 0.0  # how far the commanded fingertip is ahead of the real one
        self.pressing_since: float | None = None
        self.let_go = False
        self.frozen: str | None = None
        self.bad_reads = 0
        self.prev_q: np.ndarray | None = None
        self.prev_t: float | None = None
        self.not_following_since: float | None = None
        self.history: list[tuple[float, np.ndarray]] = []
        self.noise_deg: np.ndarray | None = None
        self.gripper_closed = False
        self.ring: tuple[int, int] | None = None  # (tag uid, corner)
        self.passed: set[tuple[int, int]] = set()
        self.legs: list[np.ndarray] = []
        self.revisit_corner: tuple[int, int] | None = None
        self.state_obs: dict[str, float] = {}
        self.read_tip: np.ndarray | None = None

    # ── lifecycle ─────────────────────────────────────────────────────────
    def run(self) -> None:
        try:
            self._connect()
            self.camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
            self.camera_thread.start()
            if self.read_stdin:
                # The GUI closing its end of the pipe ends the session safely.
                threading.Thread(target=self._stdin_loop, daemon=True).start()
            self._control_loop()
        except BaseException as exc:  # noqa: BLE001 - reported to the GUI, then re-raised
            self.failure = f"{type(exc).__name__}: {exc}"
            self.phase = "failed"
            self._publish()
            raise
        finally:
            self._shutdown()

    def _connect(self) -> None:
        from lerobot.policies.flash.live_camera import open_live_camera

        self._publish()
        self.robot = self.make_robot(self.profile)
        self.robot.connect(calibrate=False)
        for arm in declared_arms(self.robot):
            saved = None
            if arm.calibration_file.exists():
                saved = load_arm_file(arm.calibration_file)
            stale = bool(saved) and is_stale(saved, arm.motor_calibration)
            usable = saved if saved and not stale else None
            model = CorrectedModel(
                arm.model,
                _with_prefix((usable or {}).get("joint_zero_deg", {}), arm.prefix),
                np.asarray((usable or {}).get("tool_point", {}).get("offset_m", [0.0, 0.0, 0.0])),
            )
            self.arms.append(ArmSession(arm, model, saved, stale, tool_known=usable is not None))
        self.camera = (self.make_camera or open_live_camera)(self.camera_fields, stereo_pair=False)
        self.camera.connect()
        obs = self._read()
        for session in self.arms:
            session.held = {name: obs[name] for name in session.arm.model.joint_names}
        self._measure_noise()
        self.phase = "touching"
        self._enter_arm(0)

    def _shutdown(self) -> None:
        self.stop.set()
        if getattr(self, "camera_thread", None) is not None:
            self.camera_thread.join(timeout=3)
        try:
            if self.camera is not None and self.camera.is_connected:
                self.camera.disconnect()
        finally:
            if self.robot is not None and self.robot.is_connected:
                self.robot.disconnect()
        self._publish()

    def _measure_noise(self) -> None:
        """Joint reading noise while every arm holds, the floor below which a joint is still."""
        samples = []
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            samples.append(self._picked_q(self._read()))
            time.sleep(1 / CONTROL_HZ)
        self.noise_deg = np.maximum(np.std(samples, axis=0) * 3, 0.05)

    # ── reading and commanding ────────────────────────────────────────────
    def _read(self) -> dict[str, float]:
        read = getattr(self.robot, "get_state_observation", None) or self.robot.get_observation
        obs = read()
        self.state_obs = {k: float(v) for k, v in obs.items() if isinstance(v, (int, float))}
        return self.state_obs

    def _picked(self) -> ArmSession:
        return self.arms[self.picked]

    def _record(
        self, kind: str, q: np.ndarray, cam, group, corner: tuple[int, int], scatter: float
    ) -> Record:
        tag_id = next((t.id for t in self.tracker.tags() if t.uid == corner[0]), None)
        return Record(kind, q, cam, group, corner[0], corner[1], scatter, tag_id=tag_id)

    def _corner(self, uid: int, k: int) -> tuple[np.ndarray, float]:
        """A corner as last measured before the arm covered its tag."""
        snap = self.tracker.snapshot(uid)
        if snap is None:
            raise ValueError("that tag is not measured yet")
        corners, scatter = snap
        return np.asarray(corners[k]), float(scatter[k])

    def _picked_q(self, obs: dict[str, float]) -> np.ndarray:
        return self._picked().arm.model.degrees(obs)

    def _check(self, q: np.ndarray, now: float) -> None:
        """A reading becomes a command only if its count, range and rate are possible."""
        model = self._picked().arm.model
        lo = np.asarray(model.lower_deg) - 5
        hi = np.asarray(model.upper_deg) + 5
        if not np.isfinite(q).all() or (q < lo).any() or (q > hi).any():
            raise ValueError("joint reading out of range")
        if self.prev_q is not None and self.prev_t is not None:
            limit = self.settings["jump_deg_s"] * max(now - self.prev_t, 1 / CONTROL_HZ) + 2
            if (np.abs(q - self.prev_q) > limit).any():
                raise ValueError("joint reading jumped")

    def _still(self, now: float) -> bool:
        window = [q for t, q in self.history if now - t <= self.settings["still_window_s"]]
        if len(window) < 3 or self.noise_deg is None:
            return False
        return bool((np.ptp(np.asarray(window), axis=0) <= self.noise_deg).all())

    def _control_loop(self) -> None:
        period = 1 / CONTROL_HZ
        last_publish = 0.0
        while not self.stop.is_set():
            start = time.monotonic()
            self._handle_commands()
            if self.phase in ("ended", "released"):
                break
            if self.phase == "ending":
                self._end()
                break
            try:
                self._tick(start)
            except ValueError as exc:
                self.bad_reads += 1
                if self.bad_reads >= 5:
                    self._freeze(str(exc))
            if start - last_publish >= FRAME_WRITE_S:
                with self.lock:
                    self._publish()
                last_publish = start
            time.sleep(max(0.0, period - (time.monotonic() - start)))

    def _tick(self, now: float) -> None:
        obs = self._read()
        session = self._picked()
        q = self._picked_q(obs)
        self._check(q, now)
        self.bad_reads = 0
        self.prev_q, self.prev_t = q, now
        self.history = [(t, v) for t, v in self.history if now - t <= 2.0] + [(now, q)]
        self.read_tip = session.model.pose(q)
        self.lead_m = float(np.linalg.norm(self._commanded_tip()[:3, 3] - self.read_tip[:3, 3]))
        if not self.frozen and self.last_cmd is not None:
            cmd = np.asarray([self.last_cmd[n] for n in session.arm.model.joint_names]) / np.asarray(
                session.arm.model.units_per_degree
            )
            if (np.abs(cmd - q) > self.settings["follow_tol_deg"]).any():
                self.not_following_since = self.not_following_since or now
                if now - self.not_following_since > self.settings["follow_timeout_s"]:
                    # Hold where the arm is, not where it was sent, and keep sending it: the
                    # motors stop pushing on whatever stopped the arm.
                    session.held = {name: obs[name] for name in session.arm.model.joint_names}
                    self._freeze("a joint stopped following its command")
            else:
                self.not_following_since = None
        command = dict(session.held) if self.frozen else self._jog(obs, q, now)
        action = dict(command)
        for other in self.arms:
            if other is not session:
                action |= other.held
        gripper = session.arm.model.gripper
        if self.gripper_closed and session.arm.gripper_closed is not None:
            action[gripper] = session.arm.gripper_closed
        self.robot.send_action(action)
        self.last_cmd = command
        session.held = dict(command)

    def _held_q(self, session: ArmSession) -> np.ndarray:
        model = session.arm.model
        return np.asarray([session.held[n] for n in model.joint_names]) / np.asarray(model.units_per_degree)

    def _jog(self, obs: dict[str, float], q: np.ndarray, now: float) -> dict[str, float]:
        """Walk the reference toward the handle and solve for it.

        The reference never leads the commanded fingertip by more than the reach tolerance, so a
        handle the arm cannot reach leaves the arm as close as it gets, and dragging the handle
        anywhere else moves it again at once.
        """
        session = self._picked()
        if self.target is None or self.reference is None:
            return dict(session.held)
        s = self.settings
        if self.lead_m > s["push_m"]:
            # The real fingertip is behind the command: something is in the way, or the arm is
            # catching up. Keep the command, so a press stays light; if it lasts, stop pushing.
            self.pressing_since = self.pressing_since or now
            if now - self.pressing_since > s["press_s"]:
                self._let_go(obs)
            return dict(session.held)
        self.pressing_since = None
        dt = 1 / CONTROL_HZ
        goal = self.target.copy()
        cap = math.radians(s["rotation_cap_deg"])
        if _angle(self.read_tip[:3, :3], goal[:3, :3]) > cap:
            goal = _toward(self.read_tip, goal, np.inf, cap)
        self.reference = _toward(self.reference, goal, s["walk_m_s"] * dt, math.radians(s["turn_deg_s"]) * dt)
        q_cmd, reached, lead = self._solve(session, obs)
        leash = s["reach_tol_m"]
        if lead > leash:
            self.reference[:3, 3] = reached[:3, 3] + (self.reference[:3, 3] - reached[:3, 3]) * leash / lead
        self.stalled = self.stalled + 1 if lead > leash else 0
        self.holding = self.stalled >= STALL_TICKS
        self.short_m = float(np.linalg.norm(goal[:3, 3] - reached[:3, 3]))
        miss = min(lead, leash) + _angle(reached[:3, :3], self.reference[:3, :3]) * 0.05
        if self.phase == "going" and lead <= leash and miss < leash:
            arrived = np.linalg.norm(self.reference[:3, 3] - self.target[:3, 3]) < 1e-4
            if arrived and _angle(self.reference[:3, :3], self.target[:3, :3]) < 1e-3:
                if self.legs:
                    self.target = self.legs.pop(0)
                else:
                    self.phase = "above"
        model = session.arm.model
        return dict(zip(model.joint_names, q_cmd * np.asarray(model.units_per_degree), strict=True))

    def _solve(self, session: ArmSession, obs: dict[str, float]) -> tuple[np.ndarray, np.ndarray, float]:
        """Joints toward the reference: ``(degrees, fingertip pose, how far short it falls)``.

        Seeded from the last command, as teleop is: the solver's pull toward its seed leaves part
        of a step undone, and the next tick finishes it. The full pose is tried first; if it falls
        more than one tick's walk behind, the fingertip's turn is what blocks its position (a joint
        at its limit), and position goes first. Each joint moves at most its speed cap from the
        last command, so no solution jumps the arm.
        """
        model = session.arm.model
        held = self._held_q(session)
        step = self.settings["joint_speed_deg_s"] / CONTROL_HZ
        keeps_up = self.settings["walk_m_s"] / CONTROL_HZ
        seed = obs | session.held
        best = None
        for weight in (None, POSITION_FIRST):
            command = session.model.inverse(seed, self.reference, orientation_weight=weight)
            q_cmd = np.asarray([command[n] for n in model.joint_names]) / np.asarray(model.units_per_degree)
            q_cmd = held + np.clip(q_cmd - held, -step, step)
            reached = session.model.pose(q_cmd)
            lead = float(np.linalg.norm(self.reference[:3, 3] - reached[:3, 3]))
            if best is None or lead < best[2]:
                best = (q_cmd, reached, lead)
            if lead <= keeps_up:
                break
        return best

    def _model_changed(self) -> None:
        """A new fit moves the fingertip frame: drop the target and hold, so the handle re-snaps."""
        self.target = None
        self.reference = None
        self.holding = False
        self.stalled = 0
        self.pressing_since = None

    def _let_go(self, obs: dict[str, float]) -> None:
        """Stop pushing: command where the arm is and drop the goal, so the motors rest."""
        session = self._picked()
        session.held = {name: obs[name] for name in session.arm.model.joint_names}
        self.target = None
        self.reference = None
        self.legs = []
        self.pressing_since = None
        self.let_go = True
        if self.phase == "going":
            self.phase = "above"

    def _freeze(self, reason: str) -> None:
        self.frozen = reason
        self.target = None

    # ── commands ──────────────────────────────────────────────────────────
    def _stdin_loop(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if line:
                try:
                    self.commands.put(json.loads(line))
                except json.JSONDecodeError:
                    continue
        self.commands.put({"cmd": "end"})

    def _handle_commands(self) -> None:
        while True:
            try:
                msg = self.commands.get_nowait()
            except queue.Empty:
                return
            try:
                with self.lock:
                    getattr(self, f"_cmd_{msg['cmd']}")(msg)
            except Exception as exc:  # noqa: BLE001 - one bad command must not end the session
                self.message = f"{msg.get('cmd')}: {exc}"

    def _cmd_target(self, msg: dict) -> None:
        if self.frozen or self.phase in ("ending", "ended"):
            return
        self.legs = []
        if self.phase == "going":
            self.phase = "above"
        self.target = _pose(msg["position"], msg["quaternion"])
        if self.reference is None:
            self.reference = self._commanded_tip()
        self.holding = False
        self.stalled = 0
        self.let_go = False

    def _commanded_tip(self) -> np.ndarray:
        """Where the last command puts the fingertip: the reference starts here, not at the reading,
        so an arm sagging under its own weight is not commanded further down each drag."""
        session = self._picked()
        return session.model.pose(self._held_q(session))

    def _cmd_close_gripper(self, _msg: dict) -> None:
        self.gripper_closed = True

    def _cmd_resume(self, _msg: dict) -> None:
        obs = self._read()
        session = self._picked()
        session.held = {name: obs[name] for name in session.arm.model.joint_names}
        self.frozen = None
        self.target = None
        self.reference = None
        self.last_cmd = None
        self.pressing_since = None
        self.not_following_since = None
        self.bad_reads = 0

    def _cmd_arm(self, msg: dict) -> None:
        names = [s.arm.name for s in self.arms]
        self._enter_arm(names.index(msg["name"]))

    def _enter_arm(self, index: int) -> None:
        self.picked = index
        self.target = None
        self.reference = None
        self.last_cmd = None
        self.holding = False
        self.stalled = 0
        self.pressing_since = None
        self.let_go = False
        self.prev_q = None
        self.history = []
        self.ring = None
        self.phase = "touching"

    def _cmd_pick(self, msg: dict) -> None:
        corner = (int(msg["tag"]), int(msg["corner"]))
        if self.ring is not None and self.ring != corner:
            self.passed.add(self.ring)
        self.ring = corner

    def _cmd_touch(self, _msg: dict) -> None:
        now = time.monotonic()
        if not self._still(now):
            raise ValueError("the arm is still moving")
        session = self._picked()
        q = self.prev_q
        if self.phase == "above" and self.revisit_corner is not None:
            cam, scatter = self._corner(*self.revisit_corner)
            touch = self._record("revisit", q, cam, None, self.revisit_corner, scatter)
            touch.miss_m = revisit_miss(session.result, cam, q)
            session.touches.append(touch)
            self.phase = "verified"
            return
        if self.ring is None:
            raise ValueError("pick a corner on the image first")
        cam, scatter = self._corner(*self.ring)
        if self._fingertip_step():
            session.touches.append(self._record("pivot", q, None, 0, self.ring, scatter))
            self._fit_fingertip()
        else:
            session.touches.append(self._record("corner", q, cam, None, self.ring, scatter))
            session.fresh_since_verify = True
            self._refit()

    def _cmd_verify(self, _msg: dict) -> None:
        session = self._picked()
        if session.result is None:
            raise ValueError("touch more corners first")
        corner = self.ring or self._suggest_revisit()
        cam, scatter = self._corner(*corner)
        normal = tag_normal(self.tracker.snapshot(corner[0])[0])
        tags = [t.measurement for t in self.tracker.tags() if t.measurement is not None]
        clearance = max(
            self.settings["clearance_floor_m"],
            self.settings["clearance_margin"] * predicted_miss(session.result, [(cam, scatter)]).median_m,
        )
        goal = verify_target(session.result, cam, normal, clearance, self.read_tip)
        top = max(
            (session.result.T_base_cam[:3, :3] @ m.T + session.result.T_base_cam[:3, 3:4])[2].max()
            for m in tags
        )
        lift = max(self.read_tip[2, 3], top + clearance)
        up = self.read_tip.copy()
        up[2, 3] = lift
        across = goal.copy()
        across[2, 3] = lift
        self.legs = [up, across, goal]
        self.revisit_corner = corner
        self.target = self.legs.pop(0)
        self.reference = self._commanded_tip()
        self.holding = False
        self.stalled = 0
        self.phase = "going"

    def _cmd_touch_more(self, _msg: dict) -> None:
        self._picked().fresh_since_verify = False
        self.phase = "touching"

    def _cmd_drop_touches(self, msg: dict) -> None:
        uid = int(msg["tag"])
        session = self._picked()
        session.touches = [t for t in session.touches if not (t.tag_uid == uid and not t.confirmed)]
        self._refit()

    def _cmd_remove_touch(self, msg: dict) -> None:
        session = self._picked()
        del session.touches[int(msg["index"])]
        self._refit()

    def _cmd_refit_arm(self, _msg: dict) -> None:
        session = self._picked()
        session.tool_known = False
        session.model = CorrectedModel(session.arm.model, {}, np.zeros(3))
        session.touches = []
        session.result = None
        self._model_changed()

    def _cmd_save(self, _msg: dict) -> None:
        session = self._picked()
        if session.result is None:
            raise ValueError("nothing fitted yet")
        if any(not t.confirmed for t in session.touches):
            raise ValueError("drag the arm off the tags so the camera sees them again")
        arm = session.arm
        refit = not session.tool_known or session.stale
        data = session.saved if session.saved and not refit else None
        if data is None:
            data = new_arm_file(
                arm.type,
                arm.id,
                motor_stamp(arm.motor_calibration),
                _without_prefix(session.model.joint_zero_deg, arm.prefix),
                session.model.tool_offset_m,
                arm.model.model_id,
            )
        revisits = [t.miss_m for t in session.touches if t.kind == "revisit"]
        data = upsert_camera(
            data,
            self.identity,
            session.result.T_base_cam,
            {"rms_m": session.result.rms_m, "predicted_miss_m": self._predicted(session)},
            {
                "median_m": float(np.median(revisits)) if revisits else None,
                "max_m": float(np.max(revisits)) if revisits else None,
                "corners": len(revisits),
            },
            [t.to_json(arm.model, arm.prefix) for t in session.touches],
        )
        save_arm_file(arm.calibration_file, data)
        session.saved = data
        session.stale = False
        session.tool_known = True
        self.phase = "saved"

    def _cmd_end(self, _msg: dict) -> None:
        self.phase = "ending"

    def _cmd_release(self, _msg: dict) -> None:
        self.phase = "released"

    # ── touches and fits ──────────────────────────────────────────────────
    def _fingertip_step(self) -> bool:
        session = self._picked()
        if session.tool_known:
            return False
        pivots = [t for t in session.touches if t.kind == "pivot"]
        if len(pivots) < self.settings["fingertip_touches"]:
            return True
        rotvecs = []
        first = session.model.pose(pivots[0].q_deg)[:3, :3]
        for t in pivots[1:]:
            r = session.model.pose(t.q_deg)[:3, :3]
            rotvecs.append(Rotation.from_matrix(first.T @ r).as_rotvec())
        spread = np.linalg.svd(np.asarray(rotvecs), compute_uv=False)
        return len(spread) < 2 or math.degrees(spread[1]) < self.settings["fingertip_min_tilt_deg"]

    def _fit_fingertip(self) -> None:
        session = self._picked()
        pivots = [t for t in session.touches if t.kind == "pivot"]
        if len(pivots) >= 3:
            tool = fit_tool_only(session.arm.model, pivots, session.model.joint_zero_deg)
            session.model = CorrectedModel(
                session.arm.model, session.model.joint_zero_deg, tool.tool_offset_m
            )
            session.tool_fit = tool
            self._model_changed()

    def _refit(self) -> None:
        session = self._picked()
        touches = [t for t in session.touches if t.kind in ("pivot", "corner")]
        if sum(t.kind == "corner" for t in touches) < 3:
            session.result = None
            return
        if session.tool_known and not session.stale:
            result = fit(
                session.arm.model,
                touches,
                fit_zeros=False,
                fixed_tool=session.model.tool_offset_m,
                fixed_zeros=session.model.joint_zero_deg,
            )
        else:
            result = fit(
                session.arm.model, touches, fit_zeros=True, zero_prior_deg=self.settings["zero_prior_deg"]
            )
            session.model = CorrectedModel(session.arm.model, result.joint_zero_deg, result.tool_offset_m)
            self._model_changed()
        session.result = result

    def _predicted(self, session: ArmSession) -> float | None:
        if session.result is None or not session.result.determined:
            return None
        corners = [
            (m[k], s[k])
            for t in self.tracker.tags()
            if (m := t.measurement) is not None and (s := t.scatter) is not None
            for k in range(4)
        ]
        return predicted_miss(session.result, corners).median_m if corners else None

    def _suggest_revisit(self) -> tuple[int, int]:
        session = self._picked()
        touched = {t.tag_uid for t in session.touches if t.kind != "revisit"}
        tags = [t for t in self.tracker.tags() if t.measurement is not None]
        fresh = [t for t in tags if t.uid not in touched]
        if fresh:
            return (fresh[0].uid, 0)
        corners = [t for t in session.touches if t.kind == "corner"]
        middle = np.mean([t.cam_xyz for t in corners], axis=0)
        far = max(corners, key=lambda t: float(np.linalg.norm(np.asarray(t.cam_xyz) - middle)))
        return (far.tag_uid, far.corner)

    def _suggest(self) -> tuple[int, int] | None:
        session = self._picked()
        tags = [t for t in self.tracker.tags() if t.measurement is not None]
        if not tags:
            return None
        if self._fingertip_step():
            pivots = [t for t in session.touches if t.kind == "pivot"]
            if pivots:
                return (pivots[0].tag_uid, pivots[0].corner)
            middle = np.mean([t.corners_px.mean(axis=0) for t in tags], axis=0)
            nearest = min(tags, key=lambda t: float(np.linalg.norm(t.corners_px.mean(axis=0) - middle)))
            return (nearest.uid, 0)
        touched = [t for t in session.touches if t.kind == "corner"]
        touched_uids = {t.tag_uid for t in touched}
        candidates = [(t.uid, 0) for t in tags if t.uid not in touched_uids]
        if not candidates:
            used = {(t.tag_uid, t.corner) for t in touched}
            candidates = [(t.uid, k) for t in tags for k in range(4) if (t.uid, k) not in used]
        candidates = [c for c in candidates if c not in self.passed]
        if not candidates:
            return None
        if not touched:
            return candidates[0]
        points = np.asarray([t.cam_xyz for t in touched])
        by_uid = {t.uid: t for t in tags}
        return max(
            candidates,
            key=lambda c: float(np.min(np.linalg.norm(points - by_uid[c[0]].measurement[c[1]], axis=1))),
        )

    # ── camera ────────────────────────────────────────────────────────────
    def _camera_loop(self) -> None:
        import cv2

        last_write = 0.0
        intrinsics = self.camera.intrinsics
        while not self.stop.is_set():
            try:
                grab = self.camera.read(1000)
            except Exception as exc:  # noqa: BLE001 - a dropped frame is retried
                self.message = f"camera: {exc}"
                continue
            gray = cv2.cvtColor(grab.rgb, cv2.COLOR_RGB2GRAY)
            depth_m = grab.depth.astype(np.float32) * float(self.camera.depth_m_per_unit)
            detections = detect_tags(gray, self.settings["dictionary"])
            corners = []
            for det in detections:
                try:
                    corners.append(corners_from_depth_plane(det.corners_px, depth_m, intrinsics)[0])
                except ValueError:
                    corners.append(None)
            with self.lock:
                self.tracker.update(detections, corners, grab.captured_s)
                self._confirm_touches()
            now = time.monotonic()
            if now - last_write >= FRAME_WRITE_S:
                self._write_frame(grab.rgb, intrinsics)
                last_write = now

    def _confirm_touches(self) -> None:
        for session in self.arms:
            for touch in list(session.touches):
                if touch.confirmed:
                    continue
                verdict = self.tracker.recheck(touch.tag_uid)
                if verdict == "same":
                    touch.confirmed = True
                elif verdict == "moved":
                    session.touches.remove(touch)
                    self.message = "a tag moved while the arm was over it; that touch was dropped"

    def _write_frame(self, rgb: np.ndarray, intrinsics: np.ndarray) -> None:
        import cv2

        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        session = self._picked() if self.arms else None
        touched = {(t.tag_uid, t.corner) for t in session.touches} if session else set()
        for tag in self.tracker.tags():
            colour = (60, 200, 60) if tag.measurement is not None else (150, 150, 150)
            pts = tag.corners_px.astype(np.int32)
            cv2.polylines(image, [pts], True, colour, 2)
            cv2.putText(image, str(tag.id), tuple(pts[0] + [4, -6]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
            for k in range(4):
                if (tag.uid, k) in touched:
                    cv2.circle(image, tuple(pts[k]), 5, (60, 200, 60), -1)
        ring = self.revisit_corner if self.phase in ("going", "above") else (self.ring or self._suggest())
        by_uid = {t.uid: t for t in self.tracker.tags()}
        if ring and ring[0] in by_uid:
            centre = tuple(by_uid[ring[0]].corners_px[ring[1]].astype(int))
            cv2.circle(image, centre, 12, (0, 150, 255), 3)
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            tmp = self.directory / "frame.jpg.tmp"
            tmp.write_bytes(jpeg.tobytes())
            tmp.replace(self.directory / "frame.jpg")

    # ── ending ───────────────────────────────────────────────────────────
    def _end(self) -> None:
        from lerobot.policies.flash.demo_rest import move_to_rest_position

        rest = self.profile.get("rest_position")
        if not rest:
            self.phase = "no_rest"
            self._publish()
            while not self.stop.is_set() and self.phase == "no_rest":
                self._handle_commands()
                time.sleep(0.05)
            return
        self.phase = "resting"
        self._publish()
        move_to_rest_position(self.robot, rest, stop_event=self.stop)
        self.phase = "ended"

    # ── state for the GUI ────────────────────────────────────────────────
    def _row_with_note(self) -> dict:
        """The row, with why the arm stopped short as a note, so the row's button stays."""
        row = self._row()
        note = None
        if self.pressing_since is not None:
            left = self.settings["press_s"] - (time.monotonic() - self.pressing_since)
            note = (
                f"Something is in the way: the arm presses lightly and stops pushing in {max(left, 0):.0f} s."
            )
        elif self.let_go:
            note = "Something was in the way: the arm stopped pushing and holds where it is."
        elif self.holding:
            note = (
                f"The arm can't reach the handle: it stopped {self.short_m * 1000:.0f} mm short. "
                "Drag it back toward the fingertip, or up if the arm is stretched straight."
            )
        if note and not self.frozen and not self.failure:
            row["detail"] = " · ".join(filter(None, [row.get("detail"), note]))
        return row

    def _row(self) -> dict:
        if self.failure:
            return {"text": "The session stopped.", "detail": self.failure, "button": None}
        if self.phase == "connecting":
            return {"text": "Connecting the robot and the camera…", "button": None}
        if self.phase == "resting":
            return {"text": "Moving to the rest position…", "button": None}
        if self.phase == "no_rest":
            return {"text": "Drag each arm somewhere it can be released.", "button": "release"}
        if self.frozen:
            return {"text": f"The arm froze: {self.frozen}.", "button": "resume"}
        session = self._picked()
        tags = [t for t in self.tracker.tags() if t.measurement is not None]
        if not tags:
            return {
                "text": "No tag measured: move a tag into view, closer, or out from under the arm.",
                "button": None,
            }
        unconfirmed = sorted({t.tag_uid for t in session.touches if not t.confirmed})
        if self.phase == "saved":
            others = [s for s in self.arms if s is not session and (not s.saved or s.stale)]
            if others:
                return {
                    "text": f"Saved. Drag this arm clear of the tags; {others[0].arm.name} is not calibrated.",
                    "button": f"arm:{others[0].arm.name}",
                }
            return {"text": "Saved. Drag the arm clear of the tags, then Done.", "button": "end"}
        if self.phase == "going":
            return {
                "text": "The arm is on its way above the corner; dragging the handle takes over.",
                "button": None,
            }
        if self.phase == "above":
            return {
                "text": "The arm came here from the camera and the fit alone: drag the fingertip onto the ringed corner.",
                "button": "touch",
            }
        if self.phase == "verified":
            misses = [t.miss_m for t in session.touches if t.kind == "revisit" and t.miss_m is not None]
            median = float(np.median(misses)) if misses else None
            text = f"Revisited {len(misses)}: miss {median * 1000:.1f} mm median, {max(misses) * 1000:.1f} worst."
            if median is not None and median > self.settings["target_miss_m"]:
                return {"text": text + " Touch more corners near the worst.", "button": "touch_more"}
            if unconfirmed:
                return {
                    "text": text + " Drag the arm off the tags so the camera sees them again.",
                    "button": None,
                }
            return {"text": text, "button": "save"}
        if not self.gripper_closed and session.arm.gripper_closed is not None:
            return {
                "text": "Close the gripper: the fingertip is the tip of the closed fingers.",
                "button": "close_gripper",
            }
        if self._fingertip_step():
            n = sum(t.kind == "pivot" for t in session.touches)
            return {
                "text": f"Find the fingertip: touch the ringed corner from another orientation ({n} so far).",
                "button": "touch",
            }
        predicted = self._predicted(session)
        n = sum(t.kind == "corner" for t in session.touches)
        if session.result is None or not session.result.determined:
            return {
                "text": f"Rest the fingertip on the ringed corner without pushing ({n} corners so far).",
                "button": "touch",
            }
        if (
            predicted is not None
            and predicted <= self.settings["target_miss_m"]
            and session.fresh_since_verify
        ):
            return {"text": f"Predicted miss {predicted * 1000:.1f} mm: ready to verify.", "button": "verify"}
        pm = f"predicted miss {predicted * 1000:.1f} mm" if predicted is not None else "fitting"
        return {
            "text": f"Touch corner {n + 1} without pushing ({pm}, target {self.settings['target_miss_m'] * 1000:.0f} mm).",
            "button": "touch",
        }

    def _publish(self) -> None:
        from lerobot.policies.flash.demo_document import atomic_json

        arms = []
        for s in self.arms:
            if s.stale:
                status = "stale"
            elif s.saved and any(c.get("identity") == self.identity for c in s.saved.get("cameras", [])):
                status = "calibrated"
            elif s.saved:
                status = "not calibrated for this camera"
            else:
                status = "not calibrated"
            arms.append({"name": s.arm.name, "prefix": s.arm.prefix, "status": status})
        state = {
            "phase": self.phase,
            "failure": self.failure,
            "message": self.message,
            "arms": arms,
            "picked": self.arms[self.picked].arm.name if self.arms else None,
            "joints": self.state_obs,
            "row": self._row_with_note()
            if self.arms or self.failure
            else {"text": "Connecting…", "button": None},
            "holding": self.holding,
            "pressing": self.pressing_since is not None,
            "lead_m": self.lead_m,
            "frozen": self.frozen,
            "tip": _pose_json(self.read_tip) if self.read_tip is not None else None,
            "target": _pose_json(self.target) if self.target is not None else None,
            "touches": [
                {
                    "kind": t.kind,
                    "tag": t.tag_uid,
                    "corner": t.corner,
                    "confirmed": t.confirmed,
                    "miss_m": t.miss_m,
                }
                for t in (self._picked().touches if self.arms else [])
            ],
            "tags": [
                {
                    "uid": t.uid,
                    "id": t.id,
                    "corners_px": t.corners_px.tolist(),
                    "measured": t.measurement is not None,
                }
                for t in self.tracker.tags()
            ],
            "updated": time.time(),
        }
        atomic_json(self.directory / "state.json", state)


def main() -> None:
    from lerobot.gui.api.robot import _make_robot_from_profile

    directory = Path(sys.argv[1])
    config = json.loads((directory / "config.json").read_text())
    session = Session(directory, config, _make_robot_from_profile)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: session.commands.put({"cmd": "end"}))
    session.run()


if __name__ == "__main__":
    main()

"""Editor execution adapter around the existing live camera/depth/tracker worker."""

import json
import signal
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import chain, islice
from pathlib import Path
from threading import Event, Lock, Thread

import numpy as np

from lerobot.gui.flash_live_scene import object_evidence
from lerobot.robots.gripper_calibration import GripperCalibration

from .appearance import Sam3MaskSource
from .demo_document import atomic_json
from .demo_execution import (
    DemoRunTracker,
    PreparedDemoPlan,
    gripper_values,
    load_reference,
    missing_reference,
    plan_demo_range,
    reference_available,
    tool_steps,
)
from .demo_rest import move_to_rest_position
from .execution import DEFAULT_QUEUE_ACTIONS, ActionQueue, MotorLoop, TimedAction
from .geometry import transform
from .jaw_contact import JawContact
from .live_surface_session import LIVE_METHOD
from .live_surface_worker import run
from .rollout_cameras import open_other_cameras
from .rollout_recording import RecordedRobot, RunJournal, finish_run


def pose_residual(actual, target):
    """Kinematic residual, not physical object/grasp error; base-frame metres."""
    target = np.asarray(target)
    if actual.ndim == 3:
        return {"tools": [pose_residual(a, b) for a, b in zip(actual, target, strict=True)]}
    xyz = actual[:3, 3] - target[:3, 3]
    cosine = np.clip((np.trace(actual[:3, :3] @ target[:3, :3].T) - 1) / 2, -1, 1)
    return {
        "position_m": float(np.linalg.norm(xyz)),
        "base_xyz_m": xyz.tolist(),
        "rotation_deg": float(np.rad2deg(np.arccos(cosine))),
    }


class ExecutionLoop:
    """One worker owns the initial rest move and subsequent MotorLoop dispatch.

    A changed object target replaces the unissued queue. Refills advance the
    same lazy plan. Motor dispatch never waits for IK or camera processing.
    """

    def __init__(
        self,
        plan,
        robot,
        directory,
        stop,
        *,
        simulate,
        rest_position=None,
        journal=None,
        queue_actions=DEFAULT_QUEUE_ACTIONS,
        gripper_calibration=None,
        kinematic_models=None,
    ):
        if plan.get("tracking_method") == "mose3" and not plan.get("demo_motion_resolved"):
            raise ValueError("Resolve recorded MoSE3 motion before constructing robot actions")
        # Six commands cover 200 ms at 30 Hz; start a refill with half left.
        if not isinstance(queue_actions, int) or queue_actions < 2:
            raise ValueError("The action queue must hold at least two commands")
        self.queue_actions = queue_actions
        self.robot, self.directory, self.stop_event = robot, directory, stop
        self.journal = journal
        # The profile's gripper measurement, by action key: each measured gripper is judged every motor tick. One
        # that cannot be read (saved by hand, or before profiles checked it) goes unjudged: a label never fails a run.
        self.gripper_calibration, self._jaws = {}, {}
        for key, value in (gripper_calibration or {}).items():
            try:
                self._jaws[key] = JawContact(GripperCalibration.from_dict(value))
            except (KeyError, TypeError, ValueError):
                continue
            self.gripper_calibration[key] = value
        self.jaw_states = {}
        self.simulate = simulate
        self.rest_position = dict(rest_position or {})
        # FK and IK mutate Pinocchio data: planner and status need separate models.
        self.model, self._status_model = kinematic_models or (
            robot.cartesian_model(),
            robot.cartesian_model(),
        )
        if (
            robot.geometry.to_dict() != plan["robot_geometry"]
            or self.model.description() != plan["robot_cartesian"]
        ):
            raise ValueError("Robot geometry or joint units changed since preparation")
        if len(self.model.gripper_names) > 1 and (not simulate or self.rest_position):
            expected = set(self.model.joint_names) | set(self.model.gripper_names)
            if (
                self.rest_position.keys() != expected
                or not np.isfinite(list(self.rest_position.values())).all()
            ):
                raise ValueError("Save a complete rest position for all arms and grippers before Apply")
        self._planning_plan = PreparedDemoPlan(plan)
        self.plan = self._planning_plan.data
        self.state = dict(plan["keyframes"][0]["state"])
        self.observations = {}
        self.lock = Lock()
        self.thread = None
        self.error = None
        self.commands_sent = 0
        self.index = 0  # Next demonstration keyframe that has not been sent.
        self.status = "ready"
        self.evidence = None
        self.target = None
        self._planned = None
        self._range_start_index = None
        self._future = None
        self._future_append = False
        self._refill_waited_for_tracking = False
        self._entry_remaining = 0
        self._planner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flash-editor-ik")
        self._queue = ActionQueue()
        self._revision = 0
        self._motor = None
        self._awaiting_final_read = False
        self._measurements = deque(maxlen=30)
        self._completed_ranges = []
        self._completed_at = None
        self._range_first_command_s = None
        self._demo_first_command_s = None
        self._demo_last_command_s = None
        self._motor_trace = deque(maxlen=3600)
        self._motor_trace_total = 0
        self._frame_to_index = {key["frame"]: i for i, key in enumerate(plan["keyframes"])}

    @property
    def status(self):
        return self._status

    @status.setter
    def status(self, value):
        if value != getattr(self, "_status", None) and self.journal:
            self.journal.emit("execution.state", state=value, keyframe=self.index)
        self._status = value

    class _SimulationRobot:
        def __init__(self, state):
            self.state = dict(state)
            self.action_features = dict.fromkeys(state, float)

        def get_state_observation(self):
            return self.state.copy()

        def get_observation(self):
            return self.get_state_observation()

        def send_action(self, action):
            self.state.update(action)
            return action

    def observe(self, frame, row):
        available = time.perf_counter()
        values = {
            role: {
                **(
                    value
                    if self.plan.get("tracking_method") == "mose3"
                    else object_evidence(value, LIVE_METHOD)
                ),
                "source_time_s": frame.source_time_s,
                "available_time_s": available,
                "source_frame_id": frame.frame_id,
            }
            for role, value in row["objects"].items()
        }
        with self.lock:
            self.observations = values

    def current_keyframe(self):
        with self.lock:
            return (
                dict(self.plan["keyframes"][self.index]) if self.index < len(self.plan["keyframes"]) else None
            )

    def start(self):
        # A robot that does not say where its grippers open and shut cannot be measured: nothing to journal.
        if self.journal and self.robot.gripper_travel():
            # Which measurement the run's gripper states come from, empty when the profile has none.
            self.journal.emit("gripper.calibration", grippers=self.gripper_calibration)
        io = self._SimulationRobot(self.state) if self.simulate else self.robot
        if self.journal:
            io = RecordedRobot(io, self.journal)
        self._motor = MotorLoop(
            io,
            self._queue,
            self._record_receipt,
            on_tick=self._record_motor_tick,
            clock=time.perf_counter,
        )
        self.thread = Thread(target=self._run, name="flash-editor-motors", daemon=True)
        self.thread.start()

    def _record_receipt(self, receipt):
        self.commands_sent += 1
        self._range_first_command_s = self._range_first_command_s or receipt.dispatched_s
        interval = receipt.requested.interval
        if interval.startswith("entry:"):
            self._entry_remaining -= 1
        elif interval.startswith("demo:"):
            self._demo_first_command_s = self._demo_first_command_s or receipt.dispatched_s
            self._demo_last_command_s = receipt.dispatched_s
            self.index = self._frame_to_index[int(interval.removeprefix("demo:"))] + 1
            if receipt.requested.interval_complete:
                self._awaiting_final_read = True
                self.status = "reading final state"

    def _record_motor_tick(self, tick):
        if self.journal:
            self.journal.emit("control.tick", tick=tick)
        self._judge_jaws(tick)
        self._motor_trace_total += 1
        self._motor_trace.append(
            {
                "tick": tick.tick,
                "scheduled_s": tick.scheduled_s,
                "observed_at_s": tick.observed_at_s,
                "observed": dict(tick.observed),
                "requested": dict(tick.receipt.requested.action) if tick.receipt else None,
                "accepted": dict(tick.receipt.accepted) if tick.receipt and tick.receipt.accepted else None,
            }
        )

    def _judge_jaws(self, tick):
        """Each measured gripper's state from the command in force and the reading; journaled when it changes."""
        for key, detector in self._jaws.items():
            try:
                call = detector.update(float(tick.effective_action[key]), float(tick.observed[key]))
            except (KeyError, ValueError):  # No finite command or reading this tick; the run goes on.
                continue
            if call.state != self.jaw_states.get(key):
                self.jaw_states[key] = call.state
                if self.journal:
                    self.journal.emit("gripper.state", gripper=key, state=call.state, gap=call.gap)

    def _current_observations(self):
        with self.lock:
            return dict(self.observations)

    def _entry_gripper(self):
        issued = self._queue.snapshot().last_issued
        return gripper_values(self.model, issued if issued is not None else self.state)

    def _reference_locked(self):
        first = self.plan["keyframes"][self.index]
        if first["reference"] == "world" or "lanes" in first:
            return True
        # Once a demo changes its gripper command, the range may carry a
        # grasped object. Keep the range-entry object frame through that motion.
        range_first = self.plan["keyframes"][self._range_start_index]
        selected = self._planning_plan.arm_indices.get(first["reference_frame"])
        for key in self.plan["keyframes"][self._range_start_index : self.index]:
            if selected is None:
                changed = key["gripper"] != range_first["gripper"]
            else:
                changed = any(key["gripper"][i] != range_first["gripper"][i] for i in selected)
            if changed:
                return True
        return False

    def _target_changed(self, observations):
        if self._planned is None or self._future is not None or self.index >= self._planned.next_index:
            return False
        if self._reference_locked():
            return False
        first = self.plan["keyframes"][self.index]
        observed = observations.get(first["reference"])
        if not reference_available(self.plan, first, observed, now=time.perf_counter()):
            return False
        return not np.array_equal(
            transform(observed["pose"]),
            self._planned.reference_pose,
        )

    def _submit(self):
        if self.index >= len(self.plan["keyframes"]):
            self.status = "complete"
            return
        observations = self._current_observations()
        first = self.plan["keyframes"][self.index]
        missing = missing_reference(self.plan, first, observations, now=time.perf_counter())
        if missing:
            if self._planned is None:
                self.status = f"waiting: {missing} needs a pose"
            return
        self._future_append = False
        self._future = self._planner.submit(
            plan_demo_range,
            self._planning_plan,
            self.model,
            self.index,
            dict(self.state),
            observations,
            time.perf_counter(),
            # During a long approach only its new endpoint is needed. The
            # first demo solution also seeds the rest of this new plan.
            max_actions=1 if self._entry_remaining >= self.queue_actions else self.queue_actions,
            include_entry=self._planned is None,
            entry_gripper=self._entry_gripper(),
        )
        if self.journal:
            self.journal.emit(
                "plan.requested", keyframe=self.index, state=dict(self.state), observations=observations
            )
        if self._planned is None:
            self.status = "planning"

    def _plan_next(self):
        if self.stop_event.is_set():
            return
        if self._future is not None:
            self._publish_ready()
        if self._future is not None or self.status == "complete" or self._awaiting_final_read:
            return
        if self._planned is None or self._target_changed(self._current_observations()):
            self._submit()
        elif not self._planned.actions[-1].interval_complete:
            pending = self._queue.snapshot().pending
            if len(pending) <= self.queue_actions // 2:
                count = self.queue_actions - len(pending)
                self._future_append = True
                self._refill_waited_for_tracking = False
                self._future = self._planner.submit(self._planned.take, count)
                if self.journal:
                    self.journal.emit("plan.refill_requested", keyframe=self.index, actions=count)

    def _publish_ready(self):
        if self._future is None or not self._future.done():
            return
        future, self._future = self._future, None
        planned = future.result()
        if self.stop_event.is_set():
            return
        if self.index >= planned.next_index:
            return  # The motor finished this range during planning.
        append = self._future_append
        if self.plan.get("tracking_method") == "mose3" and (
            self._planned is None or not self._reference_locked()
        ):
            first = self.plan["keyframes"][self.index]
            observations = self._current_observations()
            if missing := missing_reference(self.plan, first, observations, now=time.perf_counter()):
                if append:
                    self._future = future
                    self._refill_waited_for_tracking = True
                self.status = f"waiting: {missing} needs a current metric match"
                return
            if append and self._refill_waited_for_tracking and self._target_changed(observations):
                # Replan on recovery only. Restore the samples consumed by take()
                # in case tracking drops again before the replacement is ready.
                self._planned = replace(
                    self._planned, remaining_actions=chain(planned.actions, planned.remaining_actions)
                )
                return
        if (
            not append
            and self._planned is not None
            and self._reference_locked()
            and not np.array_equal(planned.reference_pose, self._planned.reference_pose)
        ):
            return  # A gripper change committed the old reference while IK ran.
        actions = planned.actions
        queued = self._queue.snapshot()
        pending = queued.pending
        if self._planned is None:
            self._entry_remaining = planned.entry_ticks
        elif not append:
            # The old queue kept moving while IK ran. Drop every keyframe it
            # already sent. Preserve its remaining entry time; otherwise a
            # new camera result on every frame would restart the approach.
            next_frame = self.plan["keyframes"][self.index]["frame"]
            remaining = [
                action
                for action in actions
                if action.interval.startswith("demo:")
                and int(action.interval.removeprefix("demo:")) >= next_frame
            ]
            if not remaining:
                return
            entry_ticks = self._entry_remaining
            bridge = iter(())
            if entry_ticks:
                # Replace the command trajectory at the last issued command.
                # Restarting from lagging feedback sends the arm backwards on
                # each camera update, just as it used to release a held grip.
                # Initial stage entry still uses measured arm positions.
                start = {
                    name: float((queued.last_issued or self.state)[name]) for name in remaining[0].action
                }
                goal = remaining[0].action
                bridge = (
                    TimedAction(
                        tick=0,
                        action={
                            name: start[name] + step / entry_ticks * (goal[name] - start[name])
                            for name in goal
                        },
                        interval=f"entry:{next_frame}",
                    )
                    for step in range(1, entry_ticks + 1)
                )
            continuation = chain(bridge, remaining, planned.remaining_actions)
            # Only interpolation and already solved actions run here. The next
            # IK remains in the planning thread, even if the old queue drained.
            actions = tuple(islice(continuation, min(self.queue_actions, entry_ticks + len(remaining))))
            planned = replace(planned, actions=actions, remaining_actions=continuation)
        first_tick = pending[-1].tick + 1 if append and pending else self._motor.metrics.ticks
        published = [replace(action, tick=first_tick + offset) for offset, action in enumerate(actions)]
        self._queue.publish(self._revision, published)
        if self.journal:
            self.journal.emit(
                "plan.published",
                revision=self._revision,
                first_tick=first_tick,
                keyframe=self.index,
                evidence=planned.evidence,
                target=planned.target,
                actions=published,
                replaces_revision=None if append else self._revision - 1,
                append=append,
                ik_feasibility=[
                    {
                        "tick": action.tick,
                        "interval": action.interval,
                        **pose_residual(self._status_model.forward(action.action), action.tool_target),
                    }
                    for action in published
                    if action.tool_target is not None
                ],
            )
        self._revision += 1
        if self._range_start_index is None:
            self._range_start_index = planned.start_index
        self._planned = planned
        self.evidence = planned.evidence
        self.target = planned.target
        self.status = "moving"
        if self._range_first_command_s is None:
            atomic_json(
                self.directory / "preflight.json",
                {
                    "keyframe": self.index,
                    "state": {name: float(value) for name, value in self.state.items()},
                    "evidence": self.evidence,
                    "commands": len(actions),
                },
            )

    def _record_status(self, now):
        tool = self._status_model.forward(self.state)
        self._measurements.append((now, tool[..., :3, 3].copy()))
        speed = None
        if len(self._measurements) > 1:
            elapsed = self._measurements[-1][0] - self._measurements[0][0]
            if elapsed > 0:
                positions = np.asarray([point for _, point in self._measurements])
                speed = float(tool_steps(positions).sum() / elapsed)
        atomic_json(
            self.directory / "execution.json",
            {
                "mode": "simulation" if self.simulate else "robot",
                "state": self.status,
                "reason": str(self.error) if self.error else None,
                "keyframe": self.index,
                "total": len(self.plan["keyframes"]),
                "commands": self.commands_sent,
                "tool": tool.tolist(),
                "target": self.target.tolist() if self.target is not None else None,
                "measured_tool_speed_m_s": speed,
                "last_range": self._completed_ranges[-1] if self._completed_ranges else None,
                "completed_ranges": self._completed_ranges,
                "motor": {
                    "late_ticks": self._motor.metrics.late_ticks,
                    "skipped_ticks": self._motor.metrics.skipped_ticks,
                    "max_dispatch_gap_s": self._motor.metrics.max_dispatch_gap_s,
                },
                "updated_s": now,
                "evidence": self.evidence,
            },
        )

    def _finish_range(self):
        planned = self._planned
        self._completed_ranges.append(
            {
                "reference_frame": self.plan["keyframes"][planned.start_index]["reference_frame"],
                "commands": self.commands_sent,
                "recorded_demo_path_m": planned.demo_path_m,
                "recorded_demo_duration_s": planned.demo_duration_s,
                "commanded_demo_duration_s": (
                    self._demo_last_command_s - self._demo_first_command_s
                    if self._demo_first_command_s is not None
                    else 0.0
                ),
            }
        )
        if self.journal:
            self.journal.emit("execution.range_finished", **self._completed_ranges[-1], observed=self.state)
        self._planned = None
        self._range_start_index = None
        self._entry_remaining = 0
        self._awaiting_final_read = False
        self._range_first_command_s = None
        self._demo_first_command_s = None
        self._demo_last_command_s = None
        self.target = None
        self.status = "complete" if self.index == len(self.plan["keyframes"]) else "ready"

    def _run(self):
        try:
            if self.stop_event.is_set():
                return
            if not self.simulate:
                if not self.rest_position:
                    raise ValueError("Save a rest position in the robot profile before running a demo")
                self.status = "connecting"
                self._record_status(time.perf_counter())
                self.robot.connect(calibrate=False)
            self.state = self._motor.robot.get_state_observation()
            if self.rest_position and not self.stop_event.is_set():
                self.status = "resetting to rest position"
                self._record_status(time.perf_counter())
                move_to_rest_position(self._motor.robot, self.rest_position, stop_event=self.stop_event)
                # Plan the approach from measured joints, including any lag or
                # clipping during reset, never from the requested rest target.
                self.state = self._motor.robot.get_state_observation()
            if self.stop_event.is_set():
                return
            self.status = "ready"
            self._motor.start()
            last_status_write = 0.0
            while not self.stop_event.is_set():
                self._plan_next()
                if self.stop_event.is_set():
                    break
                receipt = self._motor.tick()
                if self._motor.last_observed is not None:
                    self.state = self._motor.last_observed
                if self._awaiting_final_read and receipt is None:
                    self._finish_range()
                if self.status == "complete":
                    # Keep a short final scene in the recording, then finalize
                    # the same worker that owns the robot and all cameras.
                    now = time.perf_counter()
                    if self._completed_at is None:
                        self._completed_at = now
                    elif now - self._completed_at >= 1.0:
                        self.stop_event.set()
                if time.perf_counter() - last_status_write >= 0.2:
                    self._record_status(time.perf_counter())
                    last_status_write = time.perf_counter()
        except Exception as exc:
            self.error = exc
            self.stop_event.set()
            self._status = "failed"
        finally:
            self._planner.shutdown(wait=False, cancel_futures=True)
            try:
                if not self.simulate and self.robot.is_connected:
                    self.robot.disconnect()
            except Exception as exc:
                self.error = self.error or exc
                self.stop_event.set()
            finally:
                if self.error is not None:
                    self._status = "failed"
                elif self.status != "complete":
                    self._status = "stopped"
                # Startup can fail before a valid joint read. Publishing the
                # terminal state must not require FK or delay motor cleanup.
                atomic_json(
                    self.directory / "execution.json",
                    {
                        "mode": "simulation" if self.simulate else "robot",
                        "state": self.status,
                        "reason": str(self.error) if self.error else None,
                        "keyframe": self.index,
                        "total": len(self.plan["keyframes"]),
                        "commands": self.commands_sent,
                    },
                )
                atomic_json(
                    self.directory / "motor_trace.json",
                    {
                        "total_ticks": self._motor_trace_total,
                        "samples": list(self._motor_trace),
                    },
                )

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=3)
            if self.thread.is_alive():
                raise RuntimeError("Motor worker did not finish; rollout is incomplete")
        if self.thread is None and not self.simulate and self.robot.is_connected:
            self.robot.disconnect()


def make_demo_tracker(plan, folder, source, model, kernels, pool, current_keyframe, *, prepare_bundle=None):
    """Consume the prepared provider in both simulation and physical execution."""
    if plan.get("tracking_method", "surface") not in ("surface", "mose3"):
        raise ValueError("Unknown demo tracking provider")
    if plan.get("tracking_method") == "mose3":
        from .mose3_execution import MoSE3RunTracker

        tracker = MoSE3RunTracker(
            plan, folder, source, model, current_keyframe, prepare_bundle=prepare_bundle
        )
        tracker.validate_demo_images()
        return tracker
    objects = plan["document"]["objects"]
    source = Sam3MaskSource(
        {obj["id"]: obj["name"] for obj in objects},
        camera_id=plan["document"]["camera"],
        resolution=source.resolution,
        adapter_factory=source.adapter_factory,
        seed_points_by_role={obj["id"]: obj["point"] for obj in objects if obj["point"] is not None},
        detection_correction=source.detection_correction,
        click_sequence_start=source.next_click_sequence,
    )
    return DemoRunTracker(
        plan, folder / "reference.npz", source, model=model, kernels=kernels, search_pool=pool
    )


def main():
    from lerobot.gui.api.robot import _make_robot_from_profile

    directory = Path(sys.argv[1])
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    journal = RunJournal(directory)
    motor = tracker = None
    recordings = []
    failure = None

    def session_factory(settings, source, model, kernels, pool, *, prepare_bundle=None):
        nonlocal motor, tracker
        tracker = make_demo_tracker(
            plan,
            folder,
            source,
            model,
            kernels,
            pool,
            lambda: motor.current_keyframe() if motor else None,
            prepare_bundle=prepare_bundle,
        )
        if motor is None:
            motor = make_motor()
        return tracker

    def make_motor():
        return ExecutionLoop(
            plan,
            robot,
            directory,
            stop,
            simulate=setup["simulate"],
            rest_position=setup["robot"].get("rest_position"),
            journal=journal,
            queue_actions=setup.get("queue_actions", DEFAULT_QUEUE_ACTIONS),
            gripper_calibration=setup["robot"].get("gripper_calibration"),
        )

    def observe(frame, row):
        motor.observe(frame, row)
        # Initialize every required identity before the arm can cover one of
        # them. Keep their histories running across all subsequent stages.
        if plan.get("tracking_method") == "mose3" and motor.thread is None and row["execution_ready"]:
            tracker.save_identities(directory)
            motor.start()

    try:
        config = json.loads((directory / "config.json").read_text())
        setup = config["demo_execution"]
        journal.emit(
            "run.started", mode="simulation" if setup["simulate"] else "robot", wall_time_s=time.time()
        )
        folder = Path(setup["plan_directory"])
        plan = json.loads((folder / "plan.json").read_text())
        if plan.get("tracking_method") == "mose3":
            from .mose3_execution import validate_references
            from .tracking_graph import pose_mode_from_options

            validate_references(plan, folder)
            if pose_mode_from_options(config) != pose_mode_from_options(plan):
                raise ValueError("Execution geometry differs from the prepared demo")
        else:
            load_reference(folder / "reference.npz", [obj["id"] for obj in plan["document"]["objects"]])
        if config.get("tracking_method", "surface") != plan.get("tracking_method", "surface"):
            raise ValueError("Execution tracker differs from the prepared demo")
        robot = _make_robot_from_profile(setup["robot"])
        # Before anything can move the robot: a profile camera that cannot open fails the run here.
        recordings = open_other_cameras(setup["robot"], setup["camera"], directory, journal)
        if plan.get("tracking_method", "surface") == "surface":
            motor = make_motor()
        run(
            directory,
            config,
            session_factory=session_factory,
            on_observation=observe,
            stop_event=stop,
            journal=journal,
            on_camera_ready=motor.start if plan.get("tracking_method", "surface") == "surface" else None,
        )
        if motor and motor.error:
            raise motor.error
    except BaseException as exc:
        failure = exc
        if motor is None or motor.thread is None:
            atomic_json(
                directory / "execution.json",
                {"state": "failed", "reason": str(exc), "commands": 0, "keyframe": 0},
            )
        raise
    finally:
        try:
            if motor:
                motor.close()
                if motor.error:
                    raise motor.error
        except BaseException as exc:
            failure = exc
            raise
        finally:
            for recording in recordings:
                recording.close()
            state = "failed" if failure else "complete" if motor and motor.status == "complete" else "stopped"
            try:
                try:
                    journal.emit(
                        "run.finished",
                        state=state,
                        reason=str(failure) if failure else None,
                        commands=motor.commands_sent if motor else 0,
                        keyframe=motor.index if motor else 0,
                    )
                finally:
                    journal.close()
            except BaseException as exc:
                failure = exc
                state = "failed"
                raise
            finally:
                finish_run(
                    directory,
                    state=state,
                    reason=str(failure) if failure else None,
                    commands=motor.commands_sent if motor else 0,
                    keyframe=motor.index if motor else 0,
                )


if __name__ == "__main__":
    main()

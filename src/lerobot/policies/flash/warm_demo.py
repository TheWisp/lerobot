"""Prepare and inspect the execution tracker before explicitly enabling motors.

The camera, models and prepared demo stay warm. Each Apply must obtain its
own live matches before the worker can attach motor execution.
"""

import json
import os
import shutil
import time
from pathlib import Path
from threading import Event, Lock

from .demo_document import atomic_json
from .mose3_execution import MoSE3RunTracker
from .rollout_recording import RunJournal, finish_run
from .tracking_history import RollingHistory


class WarmDemo:
    def __init__(self, worker_directory, input_debug):
        self.worker_directory = Path(worker_directory)
        self.input_debug = input_debug
        self.tracker = None
        self.prepared_for = None
        self.plan_directory = None
        self.full_motion = False
        self.context = None
        self.motor = None
        self.journal = None
        self.history = None
        self.directory = None
        self.recordings = []
        self.preview_recordings = None
        self.lock = Lock()
        self.stop = None
        self.robot = None
        self.kinematic_models = None

    @property
    def active(self):
        return self.motor is not None

    def matches(self, directory, *, preview=False):
        return (
            self.tracker is not None
            and self.plan_directory == Path(directory)
            and (not preview or self.full_motion)
        )

    def current_keyframe(self):
        if self.motor is not None:
            return self.motor.current_keyframe()
        if self.tracker is None:
            return None
        stage = next(
            (
                stage
                for stage in self.tracker.plan["stages"]
                if stage["context"]["stage_index"] == self.context["stage_index"]
            ),
            self.tracker.plan["stages"][0],
        )
        from .demo_execution import required_references

        role = stage["context"]["stage"]["reference"]
        for key in self.tracker.plan["keyframes"]:
            selected = required_references(key).get(role)
            if selected and selected["reference_key"] == stage["context"]["reference_key"]:
                return {**key, **selected}
        raise ValueError("No matching reference in the prepared demo")

    def select(self, directory, context, source, model, prepare_bundle, *, progress=None, preview=True):
        if self.active:
            raise ValueError("End the robot run before changing its reference")
        self.prepared_for = None
        self.context = dict(context)
        if self.matches(directory, preview=preview):
            return self.tracker
        if self.tracker is not None:
            self.tracker.close()
            self.tracker = None
        self.plan_directory = Path(directory)
        # Load kinematics while selecting the demo, before Apply. Some native
        # imports hold the GIL long enough to starve an already-running camera.
        from lerobot.gui.api.robot import _make_robot_from_profile

        prepared_source = json.loads((self.plan_directory / "source.json").read_text())
        self.robot = _make_robot_from_profile(prepared_source["profile"])
        self.kinematic_models = (self.robot.cartesian_model(), self.robot.cartesian_model())
        plan = json.loads((self.plan_directory / "plan.json").read_text())
        tracker = MoSE3RunTracker(
            plan,
            self.plan_directory,
            source,
            model,
            self.current_keyframe,
            prepare_bundle=prepare_bundle,
            allow_native=True,
        )
        # A cancelled or failed recording must not become a reusable warm session.
        try:
            # A direct open-loop Apply without a preview only needs the entry poses.
            tracker.validate_demo_images(progress=progress, prepare_full=preview)
        except Exception:
            tracker.close()
            raise
        self.full_motion = preview or plan["closed_loop"]
        self.tracker = tracker
        return tracker

    def prepare_apply(self, rollout_id):
        """Invalidate preview evidence before matching for this specific rollout."""
        if self.active or self.tracker is None:
            raise ValueError("Select an idle demo before applying it")
        self.prepared_for = None
        self.tracker.reset_live()
        self.prepared_for = rollout_id

    def start(self, directory, setup, config):
        from .demo_live_worker import ExecutionLoop
        from .rollout_cameras import open_other_cameras

        if self.active:
            raise ValueError("A robot application is already running")
        if self.tracker is None or not self.matches(setup["prepared_directory"]):
            raise ValueError("Preview this prepared demo before applying it")
        if not self.tracker.plan.get("demo_motion_resolved"):
            raise ValueError("MoSE3 only has no robot-scale pose")
        if self.prepared_for != Path(directory).name or not all(
            session.initialized and session.metric_reference is not None
            for session in self.tracker.sessions.values()
        ):
            raise ValueError("Apply requires fresh live matches for this rollout")
        self.prepared_for = None
        self.directory = Path(directory)
        self.stop = Event()
        self.journal = RunJournal(self.directory)
        try:
            # Save the prepared demo and this rollout’s fresh live references.
            atomic_json(self.directory / "plan.json", self.tracker.plan)
            for path in self.plan_directory.glob("mose3-reference-*.json"):
                shutil.copyfile(path, self.directory / path.name)
            self.tracker.save_identities(self.directory)
            self.journal.emit(
                "run.started",
                mode="simulation" if setup["simulate"] else "robot",
                wall_time_s=time.time(),
                warm_camera=True,
                pose_mode=config["mose3_pose_mode"],
                prepared_directory=str(self.plan_directory),
            )
            if self.preview_recordings is None:
                self.recordings = open_other_cameras(
                    setup["robot"], setup["camera"], self.directory, self.journal
                )
            else:
                for camera in self.preview_recordings:
                    camera.begin_recording(self.directory / "other_cameras" / camera.name, self.journal)
                    self.recordings.append(camera)
            robot = self.robot
            self.motor = ExecutionLoop(
                self.tracker.plan,
                robot,
                self.directory,
                self.stop,
                simulate=setup["simulate"],
                rest_position=setup["robot"].get("rest_position"),
                journal=self.journal,
                queue_actions=setup["queue_actions"],
                smoothing=setup.get("smoothing", True),
                gripper_calibration=setup["robot"].get("gripper_calibration"),
                kinematic_models=self.kinematic_models,
            )
            self.input_debug.set_recording_directory(self.directory)
            history = RollingHistory(self.directory / "camera", seconds=None, journal=self.journal)
            with self.lock:
                self.history = history
            atomic_json(
                self.directory / "execution.json", {"state": "waiting_for_tracking", "warm_camera": True}
            )
        except BaseException as exc:
            self.finish(exc)
            raise

    def record_frame(self, frame):
        with self.lock:
            if self.history is not None:
                self.history.submit_frame(frame)

    def attach_context(self, row):
        if self.context is not None and self.tracker is not None:
            preview = row.setdefault("demo_preview", {})
            for key in ("demo_id", "request_id", "document_revision", "revision"):
                if key in self.context:
                    preview[key] = self.context[key]

    def observe(self, frame, row):
        motor = self.motor
        if motor is not None:
            motor.observe(frame, row)
            if motor.thread is None and row.get("execution_ready"):
                motor.start()

    def record_result(self, frame, packet, summary, depth_source, masks_rle):
        if self.history is not None:
            if self.history.error:
                raise RuntimeError(self.history.error)
            self.history.attach_processed_frame(frame, depth_source, masks_rle=masks_rle)
            self.history.attach_result(packet, summary)

    def poll(self):
        if self.motor is not None and self.stop.is_set():
            self.finish(self.motor.error)

    def finish(self, failure=None):
        motor = self.motor
        if self.stop is not None:
            self.stop.set()
        with self.lock:
            history, self.history = self.history, None
        callbacks = ([motor.close] if motor is not None else []) + [
            r.end_recording if r in (self.preview_recordings or []) else r.close for r in self.recordings
        ]
        if history is not None:
            callbacks.append(history.close)
        callbacks.append(lambda: self.input_debug.set_recording_directory(None))
        for close in callbacks:
            try:
                close()
            except BaseException as exc:
                failure = failure or exc
        failure = failure or (motor.error if motor else None)
        self.recordings = []
        state = "failed" if failure else "complete" if motor and motor.status == "complete" else "stopped"
        try:
            if self.directory is not None:
                data = {
                    "state": state,
                    "reason": str(failure) if failure else None,
                    "commands": motor.commands_sent if motor else 0,
                    "keyframe": motor.index if motor else 0,
                }
                try:
                    if self.journal is not None:
                        try:
                            self.journal.emit("run.finished", **data, warm_camera=True)
                        finally:
                            self.journal.close()
                finally:
                    finish_run(self.directory, **data)
                    atomic_json(self.directory / "execution.json", {**data, "warm_camera": True})
                    # The active run follows the camera log through a hardlink.
                    # Freeze that evidence before later preview activity appends.
                    log = self.directory / "output.log"
                    if log.exists():
                        snapshot = log.with_suffix(".snapshot")
                        shutil.copyfile(log, snapshot)
                        os.replace(snapshot, log)
        finally:
            self.motor = self.journal = self.stop = None
            self.directory = None
        if motor and motor.thread and motor.thread.is_alive():
            raise RuntimeError("Motor worker did not stop; closing the camera session") from failure

    def close(self):
        if self.directory is not None:
            self.finish()

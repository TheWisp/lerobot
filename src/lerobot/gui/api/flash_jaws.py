"""Live jaw calls for the grippers of the running teleop or record session, for testing them by hand.

The robot process already publishes each frame's observation and the action it sent to the observation stream.
A sampler thread reads both, feeds one ``JawContact`` per gripper measured on the Robot page (the profile's
``gripper_calibration``), and keeps the last seconds of calls for the Run tab's Gripper panel. The stream is
best-effort telemetry, so a frame it skips is a frame the panel skips; a demo run computes its calls from its own
motor loop instead.

The FLASH editor shows the same calls on its wrist camera view: this sampler's while a demo is recorded, and
``episode_states`` over a recorded demo's frames.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from fastapi import APIRouter

from lerobot.policies.flash.jaw_contact import JawCall, JawContact
from lerobot.robots.gripper_calibration import GripperCalibration
from lerobot.robots.obs_stream import stream_identity

router = APIRouter(prefix="/api/run/flash/jaws", tags=["flash-jaws"])
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gui-flash-jaws")

SESSIONS = ("teleoperate", "record")
HISTORY_S = 10.0  # How far back the panel draws.


NOT_MEASURED = "Measure this robot's grippers on the Robot page to see them here."


def calibrations(profile: dict) -> dict[str, GripperCalibration]:
    """The grippers measured for this profile, by action key."""
    return {
        key: GripperCalibration.from_dict(value)
        for key, value in (profile.get("gripper_calibration") or {}).items()
    }


def wrist_cameras(profile: dict, tracked: str) -> list[str]:
    """The cameras a gripper's state is shown on: the ones a demo run records beside the tracked camera.

    FLASH takes each of them to ride on the gripper. Nothing records which gripper a camera rides on, so on a
    robot with two grippers each of these cameras shows both.
    """
    from lerobot.policies.flash.rollout_cameras import other_cameras

    try:
        configs, _ = other_cameras(profile, tracked)
    except ValueError:  # A malformed camera entry; a run refuses to start on it and says why.
        return []
    return list(configs)


def episode_states(dataset, episode: int, measured: dict[str, GripperCalibration]):
    """``(states, reason)``: each measured gripper's state at every frame of a recorded episode.

    The live detector fed the recorded action and reading of every frame in order, so the same frames are called
    the same way live and on replay. ``reason`` names the grippers the recording has no command or reading for.
    """
    commands = dataset.meta.features.get("action", {}).get("names") or []
    readings = dataset.meta.features.get("observation.state", {}).get("names") or []
    keys = [key for key in measured if key in commands and key in readings]
    missing = [key for key in measured if key not in keys]
    reason = f"This recording has no command and reading for {', '.join(missing)}" if missing else None
    if not keys:
        return {}, reason
    action = dataset.episode_column("action", episode)
    state = dataset.episode_column("observation.state", episode)
    # Both columns are stored as float32, coarser than the float64 the noise was measured in.
    precision = float(np.finfo(np.float32).eps)
    states = {}
    for key in keys:
        detector = JawContact(measured[key], precision=precision)
        command, reading = commands.index(key), readings.index(key)
        states[key] = [
            detector.update(float(sent[command]), float(read[reading])).state
            for sent, read in zip(action, state, strict=True)
        ]
    return states, reason


class Sampler:
    """Reads the stream at four times the session's frame rate, so a read is never what skips a frame.

    Runs until ``running()`` turns false: the session it was started for has ended. A failure ends it too, and
    ``error`` says why, so the panel never shows the last call as current.
    """

    def __init__(
        self,
        owner,
        measured: dict[str, GripperCalibration],
        fps: float,
        running: Callable[[], bool],
        reader_factory,
        identity: Callable[[], int | None] = stream_identity,
    ):
        self.owner, self.measured, self.period, self.running = owner, measured, 1 / (4 * fps), running
        self.reader_factory, self.identity = reader_factory, identity
        # The stream carries float32, coarser than the float64 the noise was measured in.
        precision = float(np.finfo(np.float32).eps)
        self.detectors = {key: JawContact(m, precision=precision) for key, m in measured.items()}
        self.frames = {key: deque(maxlen=max(1, round(HISTORY_S * fps))) for key in measured}
        self.calls: dict[str, JawCall] = {}
        self.lock = threading.Lock()
        self.error: str | None = None
        self.thread = threading.Thread(target=self._run, name="gui-flash-jaws-sampler", daemon=True)
        self.thread.start()

    def _run(self):
        reader, attached, last = None, None, None
        try:
            while self.running():
                time.sleep(self.period)
                # A session that restarts its stream leaves the old one's memory mapped under the same names: a
                # reader must follow the new one, or it reads one frame and nothing after.
                identity = self.identity()
                if reader is not None and identity != attached:
                    reader.close()
                    reader = None
                if reader is None:
                    if identity is None:
                        continue  # No stream yet: the session is still connecting.
                    try:
                        reader = self.reader_factory()
                    except Exception:  # The stream is still being created.  # nosec B112
                        continue
                    attached = identity
                    missing = [key for key in self.measured if key not in reader.obs_scalar_keys]
                    if missing:
                        self.error = f"The session publishes no reading for {', '.join(missing)}"
                        return
                observed, action = reader.read_obs_stamped(), reader.read_action_stamped()
                # A cycle writes its reading, then the command it answered with: a read between the two would
                # pair this reading with the last cycle's command.
                if observed is None or action is None or observed[1].cycle != action[1].cycle:
                    continue
                if observed[1].write_ts == last:
                    continue
                last = observed[1].write_ts
                with self.lock:
                    for key, detector in self.detectors.items():
                        if key in action[0]:
                            call = detector.update(action[0][key], observed[0][key])
                            self.calls[key] = call
                            self.frames[key].append((last, round(call.gap, 4), call.state))
        except Exception as exc:
            self.error = f"The gripper calls stopped: {exc}"
        finally:
            if reader is not None:
                reader.close()

    def view(self, since: float) -> dict:
        with self.lock:
            grippers = []
            for key, detector in self.detectors.items():
                call = self.calls.get(key)
                grippers.append(
                    {
                        "key": key,
                        "state": None if call is None else call.state,
                        "gap": None if call is None else call.gap,
                        "free_band": list(detector.calibration.free_gap),
                        "level": detector.level,
                        "frames": [frame for frame in self.frames[key] if frame[0] > since],
                    }
                )
        return {"available": True, "grippers": grippers, "error": self.error, "history_s": HISTORY_S}


_sampler: Sampler | None = None
# The session's process and why it has no sampler (None: nothing to show), so it is decided once per session.
_unavailable: tuple[object, str | None] | None = None


def _current() -> tuple[Sampler | None, str | None]:
    """Start or reuse the sampler for the running session; otherwise say why there is none.

    No sampler and no reason means the panel has nothing to show for this run: it is not a teleop or record
    session, or its robot does not say where its grippers open and shut, so they cannot be measured.
    """
    from lerobot.robots.obs_stream import ObservationStreamReader

    from . import run
    from .robot import gripper_travel_of

    global _sampler, _unavailable
    process, command, config = run._active_process, run._active_command, run._active_config
    if process is None or process.returncode is not None or command not in SESSIONS or not config:
        return None, None
    if _sampler is not None and _sampler.owner is process:
        return _sampler, None
    if _unavailable is not None and _unavailable[0] is process:
        return None, _unavailable[1]
    try:
        measured = calibrations(config["robot"])
    except (KeyError, TypeError, ValueError) as exc:
        _unavailable = (
            process,
            f"The profile's gripper measurement cannot be read ({exc}); measure it again.",
        )
        return None, _unavailable[1]
    if not measured:
        # A robot that does not say where its grippers open and shut cannot be measured: nothing to suggest.
        _unavailable = (process, NOT_MEASURED if gripper_travel_of(config["robot"]) else None)
        return None, _unavailable[1]

    def running() -> bool:
        return run._active_process is process and process.returncode is None

    _sampler = Sampler(process, measured, float(config["fps"]), running, ObservationStreamReader)
    return _sampler, None


@router.get("")
async def jaws(since: float = 0.0) -> dict:
    """The latest call per gripper, and its frames after ``since`` (stream time, seconds) within the window.

    Unavailable with no reason: the panel has nothing to show for this run and stops asking.
    """
    sampler, reason = await asyncio.get_running_loop().run_in_executor(_pool, _current)
    if sampler is None:
        return {"available": False, "reason": reason}
    return sampler.view(since)

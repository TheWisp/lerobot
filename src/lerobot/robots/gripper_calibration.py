"""Measuring a robot's grippers with nothing in their jaws, once, so a session can judge them from its first frame.

Pure logic like ``rest_position``: the caller connects the robot and keeps the result (the GUI stores it in the
robot profile).

Each gripper is driven by its own motor to its fully open command and then to its fully shut one, both from
``Robot.gripper_travel()``, and held at each until it rests. Every other joint is commanded every frame to where it
read at the start, so the arm stays where it is: an OpenArm2 joint left without commands gives way, and was seen to
turn 5 degrees as its gripper pushed on the table. At each rest the routine reads:

- the reading: open and shut give the jaws' real travel, and which way they close;
- the gap, how much further shut the command is than the reading: what a free gripper falls short at rest,
  including an empty gripper that stops before its shut command;
- the largest step of the reading from one frame to the next: the reading's noise at rest.

The durations are choices: long enough for a free gripper to cross its travel and settle. A gripper still moving
when the rest window opens shows up as a large step and so as a loose still limit, never as a hidden error.
"""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass

from lerobot.robots.robot import Robot
from lerobot.utils.robot_utils import precise_sleep


@dataclass(frozen=True)
class GripperCalibration:
    """One gripper measured with its jaws empty. Readings and gaps are in its action units."""

    open: float  # Reading at rest when commanded fully open.
    shut: float  # Reading at rest when commanded fully shut on nothing.
    free_gap: tuple[float, float]  # Lowest and highest gap at those two rests.
    jitter: float  # Largest step of the reading between two frames at those rests.

    def __post_init__(self):
        values = (self.open, self.shut, *self.free_gap, self.jitter)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Gripper calibration values must be finite, got {values}")
        if self.open == self.shut:
            raise ValueError(f"The gripper read {self.open} both open and shut: its jaws did not move")
        if self.free_gap[0] > self.free_gap[1]:
            raise ValueError(f"free_gap must be (lowest, highest), got {self.free_gap}")
        if self.jitter < 0:
            raise ValueError(f"jitter must not be negative, got {self.jitter}")

    @property
    def closing(self) -> int:
        """+1 when the reading rises as the jaws close, -1 when it falls."""
        return 1 if self.shut > self.open else -1

    def to_dict(self) -> dict:
        return {"open": self.open, "shut": self.shut, "free_gap": list(self.free_gap), "jitter": self.jitter}

    @classmethod
    def from_dict(cls, data: dict) -> GripperCalibration:
        low, high = data["free_gap"]
        return cls(float(data["open"]), float(data["shut"]), (float(low), float(high)), float(data["jitter"]))


def _read(robot: Robot, keys) -> dict[str, float]:
    observation = robot.get_observation()
    return {key: float(observation[key]) for key in keys}


def _ramp(
    robot: Robot,
    held: dict[str, float],
    start: dict[str, float],
    end: dict[str, float],
    move_s: float,
    fps: float,
) -> None:
    steps = max(1, round(move_s * fps))
    for step in range(1, steps + 1):
        began = time.perf_counter()
        alpha = step / steps
        robot.send_action({**held, **{key: start[key] + (end[key] - start[key]) * alpha for key in end}})
        precise_sleep(max(0.0, 1 / fps - (time.perf_counter() - began)))


def _hold(
    robot: Robot, held: dict[str, float], target: dict[str, float], duration_s: float, fps: float
) -> list[dict[str, float]]:
    """Command ``target`` every frame for ``duration_s`` and return what the grippers read each frame."""
    frames = []
    for _ in range(max(2, round(duration_s * fps))):
        began = time.perf_counter()
        robot.send_action({**held, **target})
        frames.append(_read(robot, target))
        precise_sleep(max(0.0, 1 / fps - (time.perf_counter() - began)))
    return frames


def measure_grippers(
    robot: Robot, *, fps: float = 30.0, move_s: float = 1.0, settle_s: float = 1.0, rest_s: float = 1.0
) -> dict[str, GripperCalibration]:
    """Open each gripper fully, then shut it fully on nothing, and return what it read at rest.

    The robot must be connected and its jaws empty. Every gripper moves at once while the rest of the robot is held
    where it was; afterwards each gripper is put back where it started and left to settle there. Raises before
    anything moves if the robot does not say where its grippers open and shut or gives no reading for a joint it
    takes commands for, and afterwards if a gripper's reading did not move toward its shut command.
    """
    travel = robot.gripper_travel()
    if not travel:
        raise ValueError(f"{robot.name} does not say where its grippers open and shut")
    observation = robot.get_observation()
    unread = [key for key in robot.action_features if key not in observation]
    if unread:
        raise ValueError(f"{robot.name} gives no reading for {', '.join(unread)}, so it cannot be held still")
    held = {key: float(observation[key]) for key in robot.action_features if key not in travel}
    start = {key: float(observation[key]) for key in travel}
    rests: dict[int, list[dict[str, float]]] = {}
    position = start
    for end in (0, 1):  # Fully open, then fully shut.
        target = {key: ends[end] for key, ends in travel.items()}
        _ramp(robot, held, position, target, move_s, fps)
        _hold(robot, held, target, settle_s, fps)
        rests[end] = _hold(robot, held, target, rest_s, fps)
        position = rests[end][-1]
    _ramp(robot, held, position, start, move_s, fps)
    # Torque may go off once this returns: let the gripper get there first.
    _hold(robot, held, start, settle_s, fps)

    calibrations = {}
    for key, (open_command, shut_command) in travel.items():
        closing = 1 if shut_command > open_command else -1
        open_reading = statistics.median(frame[key] for frame in rests[0])
        shut_reading = statistics.median(frame[key] for frame in rests[1])
        if closing * (shut_reading - open_reading) <= 0:
            raise RuntimeError(
                f"{key} did not close: it read {open_reading:.2f} commanded open ({open_command}) and "
                f"{shut_reading:.2f} commanded shut ({shut_command})"
            )
        gaps = [
            closing * (command - frame[key])
            for end, command in enumerate(travel[key])
            for frame in rests[end]
        ]
        steps = [
            abs(after[key] - before[key])
            for end in (0, 1)
            for before, after in zip(rests[end], rests[end][1:], strict=False)
        ]
        calibrations[key] = GripperCalibration(open_reading, shut_reading, (min(gaps), max(gaps)), max(steps))
    return calibrations

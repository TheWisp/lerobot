"""Whether a gripper's jaws are touching something, from its command and its reading, one frame at a time.

The gap is how much further shut the command is than the reading. A free gripper at rest settles near its
command, so its gap stays in a narrow band; jaws shut on an object stop short and the gap grows past that band.
Every level comes from the gripper's calibration (``lerobot.robots.gripper_calibration``), measured once with its
jaws empty, so the first frame of a session is judged like any other. Only past frames are used:

- still: for the last ``still_frames`` frames neither the reading nor the command stepped by more than the
  reading's noise at rest. While the jaws move the reading trails the command, so a moving gap says nothing.
- touching: starts on a still frame whose gap is above the free band's top by more than the band's width (the
  level), and lasts while the gap stays above the level. A small step in the reading, such as the object giving a
  little, makes the jaws "not still" for a few frames but does not end it; opening the gripper does.

``still_frames`` is a choice; its default is the value the rule was checked with on recorded SO-107 demos and
policy rollouts.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

from lerobot.robots.gripper_calibration import GripperCalibration


@dataclass(frozen=True)
class JawCall:
    gap: float
    still: bool
    touching: bool

    @property
    def state(self) -> str:
        """What the GUI shows: touching, free (still and not touching) or moving."""
        return "touching" if self.touching else "free" if self.still else "moving"


class JawContact:
    """One gripper's calls, against its calibration. ``touching`` is the last call's; set it False when a frame cannot
    be judged.

    ``precision`` is the relative precision the commands and readings arrive with: float64's by default, coarser for
    a float32 stream. A step equal to the measured noise but for that rounding counts as no larger than it.
    """

    def __init__(
        self,
        calibration: GripperCalibration,
        still_frames: int = 5,
        precision: float = sys.float_info.epsilon,
    ):
        if still_frames < 1:
            raise ValueError(f"still_frames must be at least 1, got {still_frames}")
        if not 0 <= precision < 1:
            raise ValueError(f"precision must be inside [0, 1), got {precision}")
        self.calibration = calibration
        self.still_frames = still_frames
        self.precision = precision
        self.closing = calibration.closing
        low, high = calibration.free_gap
        self.level = 2 * high - low
        self._previous: tuple[float, float] | None = None
        self._quiet = 0  # Frames in a row without a step larger than the reading's noise at rest.
        self.touching = False

    def update(self, command: float, reading: float) -> JawCall:
        if not (math.isfinite(command) and math.isfinite(reading)):
            raise ValueError(f"Gripper command {command!r} and reading {reading!r} must be finite")
        if self._previous is not None:
            # The noise is a difference of two readings measured elsewhere in the travel; a step of the same size
            # here differs from it by rounding only: at most the precision of each of the four numbers involved,
            # none of which is larger in magnitude than ``scale``.
            low, high = self.calibration.open, self.calibration.shut
            steps = ((command, self._previous[0]), (reading, self._previous[1]))
            steady = True
            for now, before in steps:
                scale = max(abs(low), abs(high), abs(now), abs(before))
                steady &= abs(now - before) <= self.calibration.jitter + 4 * self.precision * scale
            self._quiet = self._quiet + 1 if steady else 0
        self._previous = (command, reading)
        still = self._quiet >= self.still_frames
        gap = self.closing * (command - reading)
        # Only a still gripper starts it: while the jaws move the reading trails the command, empty or not.
        self.touching = gap > self.level and (still or self.touching)
        return JawCall(gap, still, self.touching)

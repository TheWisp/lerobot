"""The Run tab's Gripper panel: which grippers a session's profile has measured, and live calls off its stream."""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.gui.api import flash_jaws, run
from lerobot.policies.flash.jaw_contact import JawContact
from lerobot.robots.gripper_calibration import GripperCalibration
from lerobot.robots.obs_stream import BlockStamp, CaptureSource, ObservationStream, ObservationStreamReader

LEFT, RIGHT = "left_gripper.pos", "right_gripper.pos"
# Measured with empty jaws: open at rest within 0.1 of the command, shut on nothing at 89.
MEASURED = {
    LEFT: GripperCalibration(open=30.0, shut=89.0, free_gap=(-0.1, 0.1), jitter=0.2),
    RIGHT: GripperCalibration(open=70.0, shut=11.0, free_gap=(-0.1, 0.1), jitter=0.2),
}


def session(monkeypatch, command="teleoperate", **robot):
    monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=4242, returncode=None))
    monkeypatch.setattr(run, "_active_command", command)
    monkeypatch.setattr(run, "_active_config", {"robot": {"type": "virtual_bi_so107", **robot}, "fps": 30})
    monkeypatch.setattr(flash_jaws, "_sampler", None)
    monkeypatch.setattr(flash_jaws, "_unavailable", None)


def test_a_profile_whose_grippers_were_never_measured_gets_no_calls(monkeypatch):
    session(monkeypatch, fields={})
    assert flash_jaws._current() == (None, flash_jaws.NOT_MEASURED)


def test_a_robot_that_cannot_be_measured_gets_nothing_to_show_not_a_request_to_measure_it(monkeypatch):
    import tests.mocks.mock_robot  # noqa: F401  Registers the mock robot type.

    session(monkeypatch, fields={})
    run._active_config["robot"]["type"] = "mock_robot"
    assert flash_jaws._current() == (None, None)


def test_a_measurement_that_cannot_be_read_says_to_measure_again(monkeypatch):
    broken = {LEFT: {"open": 50.0, "shut": 50.0, "free_gap": [0, 0], "jitter": 0}}
    session(monkeypatch, fields={}, gripper_calibration=broken)
    sampler, reason = flash_jaws._current()
    assert sampler is None and "measure it again" in reason


def test_a_measured_profile_gets_a_sampler_for_its_measured_grippers(monkeypatch):
    session(monkeypatch, fields={}, gripper_calibration={key: m.to_dict() for key, m in MEASURED.items()})
    sampler, reason = flash_jaws._current()
    try:
        assert reason is None and sampler.measured == MEASURED
        assert flash_jaws._current() == (sampler, None)  # The same session keeps its sampler.
    finally:
        run._active_process.returncode = 0
        sampler.thread.join(5)


@pytest.mark.parametrize("command", ["replay", "hvla", "flash_demo_run"])
def test_a_run_that_is_not_teleop_or_record_gets_nothing_to_show(monkeypatch, command):
    session(monkeypatch, command=command)
    assert flash_jaws._current() == (None, None)


def frames():
    """Left gripper: rest open, then shut on an object at 60 while commanded to 90; nothing before it, as a session
    that grasps first thing. Right gripper: the same motion mirrored, as a right arm reads it."""
    ramp = [30 + 6 * (i + 1) for i in range(10)]
    left = [(30, 30 + (0.1, -0.1, 0.0)[i % 3]) for i in range(10)]
    left += [(c, min(r, 60)) for c, r in zip(ramp, [30, 30, *ramp[:-2]], strict=True)] + [(90, 60)] * 15
    return [(c, r, 100 - c, 100 - r) for c, r in left]


def test_the_panel_calls_each_frame_of_the_live_stream_as_the_detector_does():
    features = {LEFT: float, RIGHT: float}
    stream = ObservationStream(features, features)
    done = False
    sampler = flash_jaws.Sampler(7, MEASURED, 30, lambda: not done, ObservationStreamReader)
    try:
        for i, (left_command, left_reading, right_command, right_reading) in enumerate(frames()):
            # As the robot loop writes a cycle: its reading, then the command it answered with.
            stream.write_obs({LEFT: left_reading, RIGHT: right_reading})
            stream.write_action({LEFT: left_command, RIGHT: right_command})
            deadline = time.monotonic() + 5
            while len(sampler.frames[LEFT]) <= i and time.monotonic() < deadline:
                time.sleep(0.001)
            assert len(sampler.frames[LEFT]) == i + 1, f"frame {i} was never read"
        done = True
        sampler.thread.join(5)
        assert not sampler.thread.is_alive()
    finally:
        done = True
        stream.cleanup()

    # The detector given what the stream carries: the same numbers rounded to float32.
    f32, precision = (lambda value: float(np.float32(value))), float(np.finfo(np.float32).eps)
    left = JawContact(MEASURED[LEFT], precision=precision)
    right = JawContact(MEASURED[RIGHT], precision=precision)
    expected_left = [left.update(f32(c), f32(r)).state for c, r, _, _ in frames()]
    expected_right = [right.update(f32(c), f32(r)).state for _, _, c, r in frames()]
    left_states = [state for _, _, state in sampler.frames[LEFT]]
    assert left_states == expected_left
    assert [state for _, _, state in sampler.frames[RIGHT]] == expected_right
    # Resting open, the reading steps by at most the measured noise: after five such steps the gripper is free,
    # float32 rounding notwithstanding. Shut on the object it is touching, and not before.
    assert left_states[5:10] == ["free"] * 5
    assert left_states[-1] == "touching" and "touching" not in left_states[:-15]
    view = sampler.view(since=0)
    assert [g["state"] for g in view["grippers"]] == ["touching", "touching"]
    assert view["grippers"][0]["level"] == pytest.approx(0.3)  # The measured free gap is -0.1 to 0.1.


def stamp(cycle, write_ts):
    return BlockStamp(
        seq=cycle, write_ts=write_ts, cycle=cycle, capture_ts=write_ts, capture_source=CaptureSource.WRITE
    )


class ScriptedReader:
    """A stream reader that returns ``reads`` one ``(reading, command)`` pair of stamped blocks per read, then
    keeps returning the last."""

    obs_scalar_keys = [LEFT]

    def __init__(self, reads):
        self.reads, self.closed = list(reads), False

    def _next(self):
        return self.reads.pop(0) if len(self.reads) > 1 else self.reads[0]

    def read_obs_stamped(self):
        self.pending = self._next()
        return self.pending[0]

    def read_action_stamped(self):
        return self.pending[1]

    def close(self):
        self.closed = True


def sample(readers, identities, frames_wanted=1, timeout=5.0):
    """Run a sampler over ``readers`` (one per attach) while the stream's identity steps through ``identities``."""
    readers, identities = list(readers), list(identities)
    done = False
    sampler = flash_jaws.Sampler(
        7,
        {LEFT: MEASURED[LEFT]},
        30,
        lambda: not done,
        lambda: readers.pop(0),
        identity=lambda: identities.pop(0) if len(identities) > 1 else identities[0],
    )
    deadline = time.monotonic() + timeout
    while (
        len(sampler.frames[LEFT]) < frames_wanted
        and sampler.thread.is_alive()
        and time.monotonic() < deadline
    ):
        time.sleep(0.005)
    time.sleep(0.05)  # Let a wrong extra frame show up too, if it is coming.
    done = True
    sampler.thread.join(5)
    return sampler


def test_a_reading_is_never_paired_with_the_command_of_the_cycle_before():
    # Read between the two writes of cycle 2: its reading is there, its command not yet.
    reader = ScriptedReader(
        [
            (({LEFT: 40.0}, stamp(2, 2.0)), ({LEFT: 30.0}, stamp(1, 1.0))),
            (({LEFT: 40.0}, stamp(2, 2.0)), ({LEFT: 60.0}, stamp(2, 2.0))),
        ]
    )
    sampler = sample([reader], [1])
    # 60 commanded and 40 read: never the 30 commanded the cycle before against the 40.
    assert [gap for _, gap, _ in sampler.frames[LEFT]] == [20.0]


def test_the_panel_says_the_calls_stopped_rather_than_showing_the_last_one_as_current():
    reader = ScriptedReader(
        [
            (({LEFT: 40.0}, stamp(1, 1.0)), ({LEFT: 40.0}, stamp(1, 1.0))),
            (({LEFT: float("nan")}, stamp(2, 2.0)), ({LEFT: 40.0}, stamp(2, 2.0))),
        ]
    )
    sampler = sample([reader], [1], frames_wanted=2)
    assert not sampler.thread.is_alive() and reader.closed
    assert len(sampler.frames[LEFT]) == 1
    assert sampler.view(0)["error"].startswith("The gripper calls stopped")


def test_a_stream_made_again_under_the_same_names_is_followed_to_its_new_frames():
    # The old mapping keeps showing its last frame; the new stream has moved on.
    stale = ScriptedReader([(({LEFT: 40.0}, stamp(1, 1.0)), ({LEFT: 40.0}, stamp(1, 1.0)))])
    fresh = ScriptedReader([(({LEFT: 41.0}, stamp(1, 5.0)), ({LEFT: 41.0}, stamp(1, 5.0)))])
    sampler = sample([stale, fresh], [1, 1, 1, 2], frames_wanted=2)
    assert stale.closed
    assert [time_s for time_s, _, _ in sampler.frames[LEFT]] == [1.0, 5.0]

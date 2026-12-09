"""The jaw call, one frame at a time: touching from a still frame shut short of the command past the free band, until
the jaws stop pressing."""

import pytest

from lerobot.policies.flash.jaw_contact import JawContact
from lerobot.robots.gripper_calibration import GripperCalibration

OPEN, SHUT, OBJECT = 30.0, 90.0, 60.0  # A left-arm gripper: its reading rises as it closes.
FLICKER = 0.07  # A servo's last count, alternating at rest.
# Measured with empty jaws: open it rests on its command, shut on nothing it meets 0.5 short.
LEFT = GripperCalibration(open=OPEN, shut=SHUT - 0.5, free_gap=(-FLICKER, 0.5), jitter=FLICKER)
RIGHT = GripperCalibration(open=100 - OPEN, shut=100 - SHUT + 0.5, free_gap=(-FLICKER, 0.5), jitter=FLICKER)


def rest(command, frames, reading=None):
    """Still frames: the command holds, the reading settles at ``reading`` (its command by default) and flickers."""
    reading = command if reading is None else reading
    return [(command, reading + FLICKER * (i % 2)) for i in range(frames)]


def move(start, end, frames):
    """The command steps from start to end; the reading trails it by two frames."""
    commands = [start + (end - start) * (i + 1) / frames for i in range(frames)]
    readings = [start, start, *commands[:-2]]
    return list(zip(commands, readings, strict=True))


def calls(frames, calibration=LEFT):
    detector = JawContact(calibration)
    return [detector.update(command, reading) for command, reading in frames]


def mirrored(frames):
    """The same motion on a right-arm gripper, whose reading falls as it closes."""
    return [(100 - command, 100 - reading) for command, reading in frames]


def grasp():
    """The reading stops at the object while the command goes on to fully shut, reaching it on its last frame."""
    return [(command, min(reading, OBJECT)) for command, reading in move(OPEN, SHUT, 10)]


def test_a_free_gripper_shut_on_nothing_is_never_touching():
    frames = (
        rest(OPEN, 20)
        + move(OPEN, SHUT, 10)
        + rest(SHUT, 20, reading=SHUT - 0.5)
        + move(SHUT, OPEN, 10)
        + rest(OPEN, 20)
    )
    result = calls(frames)
    assert any(call.still and call.gap > 0.4 for call in result)  # Resting shut, short of its command.
    assert not any(call.touching for call in result)


def test_jaws_shut_on_an_object_are_touching_once_still_from_the_first_grasp_of_a_session():
    # No warm-up: the first thing this session does is close on the object.
    frames = rest(OPEN, 10) + grasp() + [(SHUT, OBJECT)] * 20 + move(SHUT, OPEN, 10) + rest(OPEN, 10)
    settled = 10 + 10 - 1
    result = calls(frames)
    touching = [i for i, call in enumerate(result) if call.touching]
    assert result[settled].gap == pytest.approx(SHUT - OBJECT)
    # Still is five steps in a row without a move: only past frames decide, so the call comes five frames late,
    # and it ends on the first frame the command opens again.
    assert touching == list(range(settled + 5, settled + 21))
    assert not any(call.still for call in result[settled : settled + 5])


def test_a_session_that_starts_holding_is_called_after_five_still_frames():
    result = calls([(SHUT, OBJECT)] * 10)
    assert [call.touching for call in result] == [False] * 5 + [True] * 5


def test_a_step_larger_than_the_measured_noise_is_movement_and_does_not_end_touching():
    # Flickering by the measured count keeps the gripper still; one step a count larger starts the five again, while
    # the jaws, still short of the command, keep touching.
    frames = [(SHUT, OBJECT)] * 6 + [(SHUT, OBJECT + 2 * FLICKER)] + [(SHUT, OBJECT)] * 6
    result = calls(frames)
    assert [call.still for call in result] == [False] * 5 + [True] + [False] * 6 + [True]
    assert [call.state for call in result] == ["moving"] * 5 + ["touching"] * 8
    flickering = [(SHUT, OBJECT + FLICKER * (i % 2)) for i in range(10)]
    assert [call.touching for call in calls(flickering)] == [False] * 5 + [True] * 5


def test_a_gap_within_the_band_and_its_width_again_is_free():
    # The level is the band's top plus its width: 0.5 + 0.57. Just under it is free, just over is touching.
    level = 0.5 + (0.5 + FLICKER)
    assert calls([(SHUT, SHUT - level + 0.01)] * 6)[-1].state == "free"
    assert calls([(SHUT, SHUT - level - 0.01)] * 6)[-1].state == "touching"


def test_a_right_arm_gripper_is_called_the_same():
    frames = rest(OPEN, 10) + grasp() + [(SHUT, OBJECT)] * 20
    left = [call.touching for call in calls(frames)]
    assert any(left)
    assert [call.touching for call in calls(mirrored(frames), RIGHT)] == left


def test_a_large_object_stopping_the_jaws_while_mostly_open_is_touching():
    # Commanded a third of the way shut, stopped a twelfth of the way: called like any other object, once still.
    assert [call.touching for call in calls([(OPEN + 20, OPEN + 5)] * 10)] == [False] * 5 + [True] * 5


def test_still_frames_is_at_least_one_and_a_missing_reading_is_refused():
    with pytest.raises(ValueError, match="still_frames"):
        JawContact(LEFT, still_frames=0)
    with pytest.raises(ValueError, match="finite"):
        JawContact(LEFT).update(1.0, float("nan"))


def test_touching_lasts_through_a_reading_step_until_the_jaws_let_go():
    detector = JawContact(GripperCalibration(open=0.0, shut=100.0, free_gap=(0.0, 0.3), jitter=0.0))
    closing = [(90.0, reading) for reading in (20, 40, 55, 60)]  # Jaws travelling: the gap says nothing yet.
    settled = [(90.0, 60.0)] * 6  # Stopped on an object at 60, commanded to 90.
    step = [(90.0, 61.0)] + [(90.0, 61.0)] * 2  # The object gives a little: "still" restarts.
    released = [(30.0, 61.0), (30.0, 40.0)]  # Commanded open: the jaws stop pressing at once.
    held = [detector.update(c, r).touching for c, r in closing + settled + step + released]
    # The last closing frame already reads 60, so the fifth settled frame is the fifth without a step: still.
    first = len(closing) + 4
    assert not any(held[:first])  # Not while closing, nor before the jaws are still.
    assert all(held[first : len(closing) + len(settled) + len(step)])  # Through the step.
    assert not any(held[-len(released) :])

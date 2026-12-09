"""Measuring a robot's grippers with empty jaws: what is stored, what moves, and when it refuses."""

import math

import pytest

from lerobot.robots.gripper_calibration import GripperCalibration, measure_grippers

FAST = {"fps": 1000.0, "move_s": 0.02, "settle_s": 0.02, "rest_s": 0.03}


class SimulatedGripperArm:
    """One arm's motors, read once per frame. Its gripper moves toward the command at ``speed`` per frame; shutting
    on nothing, its jaws meet at ``touch`` before the shut command, and fully open they rest ``open_short`` short.
    The reading alternates by ``flicker`` at rest, as a servo's last count can. The shoulder stays where it reads."""

    name = "simulated_arm"

    action_features = {"shoulder_pan.pos": float, "gripper.pos": float}

    def __init__(
        self,
        travel=(0.0, 100.0),
        touch=97.0,
        open_short=0.2,
        flicker=0.07,
        start=40.0,
        moves=True,
        speed=10.0,
    ):
        self.travel, self.touch, self.open_short, self.flicker, self.moves, self.speed = (
            travel,
            touch,
            open_short,
            flicker,
            moves,
            speed,
        )
        self.closing = 1 if travel[1] > travel[0] else -1
        self.command = self.reading = start
        self.frame = 0
        self.sent: list[dict] = []

    def gripper_travel(self):
        return {"gripper.pos": self.travel}

    def send_action(self, action):
        self.sent.append(dict(action))
        self.command = action["gripper.pos"]
        return action

    def get_observation(self):
        self.frame += 1
        if self.moves:
            goal = self.command
            if self.closing * (goal - self.touch) > 0:  # Past where the jaws meet: they stop there.
                goal = self.touch
            if self.closing * (self.travel[0] - goal) >= 0:  # At or past fully open: it rests short.
                goal = self.travel[0] + self.closing * self.open_short
            step = max(-self.speed, min(self.speed, goal - self.reading))
            self.reading += step
            if step == 0:
                self.reading = goal + (self.flicker if self.frame % 2 else 0.0)
        return {"shoulder_pan.pos": 12.5, "gripper.pos": self.reading}


@pytest.mark.parametrize(
    "travel, touch, open_reading, free_gap",
    # The flicker raises the reading, which is toward shut for a left arm and toward open for a right one.
    [((0.0, 100.0), 97.0, 0.2, (-0.27, 3.0)), ((100.0, 0.0), 3.0, 99.8, (-0.2, 3.07))],
    ids=["left", "right"],
)
def test_the_stored_values_are_what_the_empty_gripper_read_at_rest(travel, touch, open_reading, free_gap):
    arm = SimulatedGripperArm(travel=travel, touch=touch)
    measured = measure_grippers(arm, **FAST)["gripper.pos"]
    assert measured.open == pytest.approx(open_reading, abs=0.07)
    assert measured.shut == pytest.approx(touch, abs=0.07)
    assert measured.closing == arm.closing
    # Open, the reading rests 0.2 short of the command, a gap of -0.2 counted toward shut; shut on nothing, the
    # jaws meet 3 short of it. The flicker widens one end or the other.
    assert measured.free_gap == pytest.approx(free_gap, abs=1e-6)
    assert measured.jitter == pytest.approx(0.07)


def test_the_arm_is_held_where_it_read_and_the_gripper_is_put_back_where_it_started():
    arm = SimulatedGripperArm(start=40.0)
    measure_grippers(arm, **FAST)
    # Every command also holds the shoulder where it read: a joint left without commands can give way.
    assert all(
        action == {"shoulder_pan.pos": 12.5, "gripper.pos": action["gripper.pos"]} for action in arm.sent
    )
    # Back to the reading it started at; the simulated servo's flicker makes that 40 or one count above.
    assert arm.sent[-1]["gripper.pos"] == pytest.approx(40.0, abs=0.07 + 1e-9)
    # It went fully open and fully shut on the way.
    commands = [action["gripper.pos"] for action in arm.sent]
    assert min(commands) == 0.0 and max(commands) == 100.0


def test_a_gripper_slower_than_the_return_move_is_left_to_get_back_before_the_measurement_ends():
    # It covers 2 per frame, so it trails the 57-wide return move of 20 frames by 17 when that move ends.
    arm = SimulatedGripperArm(start=40.0, speed=2.0)
    measure_grippers(arm, **{**FAST, "settle_s": 0.05})
    # At the reading it was sent back to, give or take the servo's flicker.
    assert arm.reading == pytest.approx(arm.sent[-1]["gripper.pos"], abs=0.07 + 1e-9)


def test_a_robot_without_a_reading_for_a_joint_it_takes_commands_for_is_refused_before_anything_moves():
    arm = SimulatedGripperArm()
    arm.action_features = {**arm.action_features, "elbow.pos": float}
    with pytest.raises(ValueError, match="gives no reading for elbow.pos"):
        measure_grippers(arm, **FAST)
    assert arm.sent == []


def test_a_gripper_whose_reading_never_moves_is_refused():
    with pytest.raises(RuntimeError, match="gripper.pos did not close"):
        measure_grippers(SimulatedGripperArm(moves=False), **FAST)


def test_a_robot_that_does_not_say_where_its_grippers_open_and_shut_is_refused():
    arm = SimulatedGripperArm()
    arm.gripper_travel = dict
    with pytest.raises(ValueError, match="does not say where its grippers open and shut"):
        measure_grippers(arm, **FAST)
    assert arm.sent == []


def test_the_virtual_bimanual_so107_measures_a_perfect_tracker():
    from lerobot.robots.virtual_bi_so107 import VirtualBiSO107FollowerConfig
    from lerobot.robots.virtual_bi_so107.virtual_bi_so107 import VirtualBiSO107Follower

    robot = VirtualBiSO107Follower(VirtualBiSO107FollowerConfig())
    robot.connect()
    before = robot.get_observation()
    measured = measure_grippers(robot, **FAST)
    after = robot.get_observation()
    assert measured["left_gripper.pos"] == GripperCalibration(0.0, 100.0, (0.0, 0.0), 0.0)
    assert measured["right_gripper.pos"] == GripperCalibration(100.0, 0.0, (0.0, 0.0), 0.0)
    assert after == pytest.approx(before)


def test_a_calibration_round_trips_through_the_profile_and_refuses_what_cannot_be_measured():
    calibration = GripperCalibration(3.1, 97.8, (-0.2, 0.4), 0.07)
    assert GripperCalibration.from_dict(calibration.to_dict()) == calibration
    for bad in [
        {"open": 5.0, "shut": 5.0, "free_gap": [0, 0], "jitter": 0},
        {"open": 0.0, "shut": 100.0, "free_gap": [0.4, -0.2], "jitter": 0},
        {"open": 0.0, "shut": 100.0, "free_gap": [0, 0], "jitter": -1},
        {"open": math.nan, "shut": 100.0, "free_gap": [0, 0], "jitter": 0},
    ]:
        with pytest.raises(ValueError):
            GripperCalibration.from_dict(bad)

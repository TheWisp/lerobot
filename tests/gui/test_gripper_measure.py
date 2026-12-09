"""The Robot page's gripper measurement: which robots say where their grippers open and shut, and the endpoint
that measures them and saves the result into the profile."""

import asyncio
import functools
import json
import threading
from importlib.util import find_spec
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from lerobot.gui.api import robot as robot_api, run
from lerobot.gui.api.robot import (
    GripperMeasureRequest,
    GripperTravelRequest,
    _make_robot_from_profile,
    _motor_config_fields,
    gripper_travel_endpoint,
    measure_grippers_endpoint,
)
from lerobot.robots import gripper_calibration

LEFT, RIGHT = "left_gripper.pos", "right_gripper.pos"
FAST = {"fps": 1000.0, "move_s": 0.02, "settle_s": 0.02, "rest_s": 0.03}


def profile(robot_type, tmp_path, name="arms", **fields):
    return {"type": robot_type, "name": name, "fields": {"calibration_dir": str(tmp_path), **fields}}


def travel(robot_profile):
    return _make_robot_from_profile(robot_profile).gripper_travel()


@pytest.mark.parametrize(
    "robot_type, fields",
    [
        ("virtual_bi_so107", {}),
        pytest.param(
            "bi_so107_follower",
            {"left_arm_port": "/dev/null", "right_arm_port": "/dev/null"},
            marks=pytest.mark.skipif(find_spec("scservo_sdk") is None, reason="needs the feetech extra"),
        ),
    ],
)
def test_a_bimanual_so107_shuts_its_left_gripper_at_100_and_its_right_at_0(tmp_path, robot_type, fields):
    # Recorded bimanual demos: the right gripper reads about 44 open and 5 holding, the left 61 open and 85 holding.
    robot_profile = profile(robot_type, tmp_path, **fields)
    assert travel(robot_profile) == {LEFT: (0.0, 100.0), RIGHT: (100.0, 0.0)}
    # The keys are the action keys a session publishes, or the panel would find no command for them.
    assert {LEFT, RIGHT} <= set(_make_robot_from_profile(robot_profile).action_features)


@pytest.mark.parametrize("arm, ends", [("left", (0.0, 100.0)), ("right", (100.0, 0.0))])
def test_a_single_so107_arm_takes_its_travel_from_its_side(tmp_path, arm, ends):
    pytest.importorskip("pinocchio")
    pytest.importorskip("scservo_sdk")
    assert travel(profile("so107_follower_gravity", tmp_path, port="/dev/null", arm=arm)) == {
        "gripper.pos": ends
    }


def test_a_bimanual_openarm2_opens_its_left_gripper_at_45_and_its_right_at_minus_45(tmp_path):
    pytest.importorskip("can")
    # Recorded right-arm walnut demos: the right wrist camera shows no finger at -45 and both fingers shut on the
    # walnut commanded 0, where it reads -4 to -13. The left gripper never closes in them; at 45 its camera, too,
    # shows no finger.
    robot_profile = profile(
        "bi_openarm_follower",
        tmp_path,
        left_arm_config={"port": "can1", "side": "left"},
        right_arm_config={"port": "can0", "side": "right"},
    )
    assert travel(robot_profile) == {LEFT: (45.0, 0.0), RIGHT: (-45.0, 0.0)}
    assert {LEFT, RIGHT} <= set(_make_robot_from_profile(robot_profile).action_features)


@pytest.mark.parametrize("side, ends", [("left", (45.0, 0.0)), ("right", (-45.0, 0.0)), (None, None)])
def test_a_single_openarm2_arm_takes_its_travel_from_its_side(tmp_path, side, ends):
    pytest.importorskip("can")
    # Without a side the arm runs on small safety limits, which are not where its gripper opens and shuts.
    expected = {"gripper.pos": ends} if ends else {}
    assert travel(profile("openarm_follower", tmp_path, port="can0", side=side)) == expected


def test_a_stale_field_or_camera_nested_in_an_arm_config_is_left_out_as_the_launch_leaves_it_out(tmp_path):
    pytest.importorskip("can")
    camera = {"wrist": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480, "fps": 30}}
    robot_profile = profile(
        "bi_openarm_follower",
        tmp_path,
        left_arm_config={"port": "can1", "side": "left", "dropped": 1, "cameras": camera},
        right_arm_config={"port": "can0", "side": "right"},
        dropped_too=True,
    )
    robot = _make_robot_from_profile(robot_profile)  # A dropped field would fail the config's decode.
    assert robot.left_arm.cameras == {} and robot.left_arm.config.side == "left"
    # The same fields a session's launch passes on, cameras aside: the two read the profile by one rule.
    launched = {
        arg.split("=", 1)[0].removeprefix("--robot.")
        for arg in run._profile_to_cli_args(robot_profile, "robot", include_cameras=False)
    } - {"type", "left_arm_config.cameras"}

    def paths(fields, prefix=""):
        for key, value in fields.items():
            nested = isinstance(value, dict) and key.endswith("_arm_config")
            yield from paths(value, f"{prefix}{key}.") if nested else [f"{prefix}{key}"]

    assert set(paths(_motor_config_fields(robot_profile))) == launched
    assert "left_arm_config.port" in launched and not any("dropped" in path for path in launched)


def test_the_page_is_told_which_robots_say_where_their_grippers_open_and_shut(tmp_path):
    import tests.mocks.mock_robot  # noqa: F401  Registers the mock robot type.

    def ask(robot_profile):
        return asyncio.run(gripper_travel_endpoint(GripperTravelRequest(robot=robot_profile)))["travel"]

    assert ask(profile("virtual_bi_so107", tmp_path)) == {LEFT: [0.0, 100.0], RIGHT: [100.0, 0.0]}
    assert ask(profile("mock_robot", tmp_path)) == {}


def test_a_profile_cannot_be_saved_with_a_gripper_measurement_that_cannot_be_read():
    measured = {"open": 0.0, "shut": 100.0, "free_gap": [0.0, 0.1], "jitter": 0.0}
    robot_api.ProfileData(type="virtual_bi_so107", name="arms", gripper_calibration={LEFT: measured})
    for broken in ({**measured, "free_gap": None}, {"open": 0.0}, {**measured, "shut": 0.0}):
        with pytest.raises(ValidationError, match="cannot be read"):
            robot_api.ProfileData(type="virtual_bi_so107", name="arms", gripper_calibration={LEFT: broken})


@pytest.fixture
def fast_measurement(monkeypatch):
    monkeypatch.setattr(
        gripper_calibration,
        "measure_grippers",
        functools.partial(gripper_calibration.measure_grippers, **FAST),
    )


def save(robot_profile, **extra):
    robot_api.ROBOT_PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    path = robot_api.ROBOT_PROFILES_DIR / f"{robot_profile['name']}.json"
    path.write_text(json.dumps({**robot_profile, "cameras": {}, **extra}))
    return path


def measure(robot_profile):
    return asyncio.run(
        measure_grippers_endpoint(robot_profile["name"], GripperMeasureRequest(robot=robot_profile))
    )


def test_the_measurement_is_saved_into_the_profile_and_nothing_else_there_changes(tmp_path, fast_measurement):
    # A field the robot config has since dropped: the launch skips it, so the measurement must too.
    robot_profile = profile("virtual_bi_so107", tmp_path, joint_limits_deg={"left_gripper": [0, 100]})
    rest = {LEFT: 93.5, RIGHT: 5.5}
    path = save(robot_profile, rest_position=rest)
    result = measure(robot_profile)
    expected = {
        LEFT: {"open": 0.0, "shut": 100.0, "free_gap": [0.0, 0.0], "jitter": 0.0},
        RIGHT: {"open": 100.0, "shut": 0.0, "free_gap": [0.0, 0.0], "jitter": 0.0},
    }
    assert result == {"status": "ok", "gripper_calibration": expected}
    saved = json.loads(path.read_text())
    assert saved["gripper_calibration"] == expected
    assert saved["rest_position"] == rest and saved["fields"] == robot_profile["fields"]
    # The page's Save puts the whole profile back through this endpoint: the measurement survives it.
    asyncio.run(robot_api.update_robot_profile(robot_profile["name"], robot_api.ProfileData(**saved)))
    assert json.loads(path.read_text())["gripper_calibration"] == expected


def test_nothing_is_measured_while_a_run_owns_the_robot(tmp_path, monkeypatch, fast_measurement):
    robot_profile = profile("virtual_bi_so107", tmp_path)
    save(robot_profile)
    monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=1, returncode=None))
    built = []
    monkeypatch.setattr(robot_api, "_make_robot_from_profile", built.append)
    with pytest.raises(HTTPException) as refused:
        measure(robot_profile)
    assert refused.value.status_code == 409 and built == []


def test_a_profile_not_saved_yet_is_refused_before_anything_moves(tmp_path, monkeypatch, fast_measurement):
    built = []
    monkeypatch.setattr(robot_api, "_make_robot_from_profile", built.append)
    with pytest.raises(HTTPException) as refused:
        measure(profile("virtual_bi_so107", tmp_path, name="unsaved"))
    assert refused.value.status_code == 404 and built == []


def test_a_robot_that_does_not_say_where_its_grippers_open_and_shut_is_refused(tmp_path, fast_measurement):
    import tests.mocks.mock_robot  # noqa: F401  Registers the mock robot type.

    robot_profile = profile("mock_robot", tmp_path)
    path = save(robot_profile)
    with pytest.raises(
        HTTPException, match="mock_robot does not say where its grippers open and shut"
    ) as refused:
        measure(robot_profile)
    assert refused.value.status_code == 400  # The request, not the server, is what cannot be done.
    assert "gripper_calibration" not in json.loads(path.read_text())


@pytest.fixture
def idle_robot_page(monkeypatch):
    """Nothing on the Robot page or in a run has the robot; the launch's sweep of old streams is skipped."""
    from lerobot.robots import obs_stream

    monkeypatch.setattr(run, "_active_process", None)
    monkeypatch.setattr(run, "_launch_lock", asyncio.Lock())
    monkeypatch.setattr(robot_api, "_robot_task", None)
    monkeypatch.setattr(robot_api, "_rest_recording_robot", None)
    monkeypatch.setattr(robot_api, "_trajectory_recording_robot", None)
    monkeypatch.setattr(obs_stream, "cleanup_stale_streams", lambda **_: 0)


def test_no_run_launches_while_the_grippers_are_being_measured(tmp_path, monkeypatch, idle_robot_page):
    robot_profile = profile("virtual_bi_so107", tmp_path)
    save(robot_profile)
    measuring, release = threading.Event(), threading.Event()

    def held_measurement(robot, **_):
        measuring.set()
        release.wait(10)
        return {}

    monkeypatch.setattr(gripper_calibration, "measure_grippers", held_measurement)

    async def scenario():
        measurement = asyncio.create_task(
            measure_grippers_endpoint("arms", GripperMeasureRequest(robot=robot_profile))
        )
        await asyncio.get_running_loop().run_in_executor(None, measuring.wait, 10)
        try:
            with pytest.raises(HTTPException, match="Measuring the grippers on the Robot page") as refused:
                run._ensure_no_active_process()
            assert refused.value.status_code == 409
        finally:
            release.set()
        await measurement
        run._ensure_no_active_process()  # Once it is done, a run may start.

    asyncio.run(scenario())


MOVES = {
    "move to rest": lambda p: robot_api.move_to_rest_position_endpoint(
        robot_api.RestPositionMoveRequest(robot=p, rest_position={LEFT: 1.0})
    ),
    "replay a trajectory": lambda p: robot_api.replay_trajectory_endpoint(
        robot_api.TrajectoryReplayRequest(robot=p, rest_position={LEFT: 1.0}, profile_name="arms")
    ),
    "recover": lambda p: robot_api.recover_endpoint(robot_api.RecoverRequest(robot=p)),
    "measure": lambda p: measure_grippers_endpoint("arms", GripperMeasureRequest(robot=p)),
    "record a rest position": lambda p: robot_api.start_rest_recording_endpoint(
        robot_api.RestPositionRecordRequest(robot=p)
    ),
    "record a trajectory": lambda p: robot_api.start_trajectory_recording_endpoint(
        robot_api.TrajectoryRecordRequest(robot=p, rest_position={LEFT: 1.0})
    ),
}


@pytest.mark.parametrize("move", MOVES)
@pytest.mark.parametrize("holder", ["a run", "a launch", "another move"])
def test_the_robot_page_opens_no_robot_that_a_run_or_another_move_has(
    tmp_path, monkeypatch, idle_robot_page, move, holder
):
    robot_profile = profile("virtual_bi_so107", tmp_path)
    save(robot_profile)
    built = []
    monkeypatch.setattr(robot_api, "_make_robot_from_profile", built.append)
    if holder == "a run":
        monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=1, returncode=None))
    elif holder == "another move":
        monkeypatch.setattr(robot_api, "_robot_task", "Moving to the rest position")

    async def attempt():
        if holder == "a launch":
            async with run._launch_lock:
                return await MOVES[move](robot_profile)
        return await MOVES[move](robot_profile)

    with pytest.raises(HTTPException) as refused:
        asyncio.run(attempt())
    assert refused.value.status_code == 409 and built == []


@pytest.mark.parametrize(
    ("move", "holder"),
    [
        # The page leaves Record clickable while measuring.
        ("record a rest position", "Measuring the grippers"),
        ("measure", "Recording a rest position"),
        ("record a trajectory", "Recording a rest position"),
        ("record a rest position", "Recording a trajectory"),
    ],
)
def test_no_robot_page_task_opens_the_robot_another_one_has(
    tmp_path, monkeypatch, idle_robot_page, move, holder
):
    robot_profile = profile("virtual_bi_so107", tmp_path)
    save(robot_profile)
    built = []
    monkeypatch.setattr(robot_api, "_make_robot_from_profile", built.append)
    if holder == "Recording a rest position":
        monkeypatch.setattr(robot_api, "_rest_recording_robot", SimpleNamespace(is_connected=False))
    elif holder == "Recording a trajectory":
        monkeypatch.setattr(robot_api, "_trajectory_recording_robot", SimpleNamespace(is_connected=False))
    else:
        monkeypatch.setattr(robot_api, "_robot_task", holder)
    with pytest.raises(HTTPException, match=holder) as refused:
        asyncio.run(MOVES[move](robot_profile))
    assert refused.value.status_code == 409 and built == []


def test_recording_a_rest_position_again_replaces_the_one_left_open(tmp_path, monkeypatch, idle_robot_page):
    # After a page reload the Done and Cancel buttons are gone; Record again is the way back to them.
    left_open = SimpleNamespace(
        is_connected=True, disconnect=lambda: setattr(left_open, "is_connected", False)
    )
    monkeypatch.setattr(robot_api, "_rest_recording_robot", left_open)
    fresh = SimpleNamespace(connect=lambda: None)
    monkeypatch.setattr(robot_api, "_make_robot_from_profile", lambda _: fresh)
    monkeypatch.setattr(robot_api, "_disable_torque", lambda _: None)
    result = asyncio.run(MOVES["record a rest position"](profile("virtual_bi_so107", tmp_path)))
    assert result["status"] == "ok"
    assert robot_api._rest_recording_robot is fresh and not left_open.is_connected
    assert robot_api.robot_page_task() == "Recording a rest position"


def test_a_recording_still_starting_is_not_replaced(tmp_path, monkeypatch, idle_robot_page):
    monkeypatch.setattr(robot_api, "_robot_task", "Recording a rest position")
    built = []
    monkeypatch.setattr(robot_api, "_make_robot_from_profile", built.append)
    with pytest.raises(HTTPException) as refused:
        asyncio.run(MOVES["record a rest position"](profile("virtual_bi_so107", tmp_path)))
    assert refused.value.status_code == 409 and built == []

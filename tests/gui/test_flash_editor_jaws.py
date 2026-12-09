"""The gripper's state on FLASH's wrist camera view: while a demo is recorded, on its replay, and during a demo run.

The single-arm case FLASH runs today: one gripper, ``gripper.pos``, and one wrist camera beside the tracked one. Its
measurement and motion are the Run tab panel's left gripper's (``tests/gui/test_flash_jaws.py``): resting open with
a one-count flicker, then shutting on an object at 60 while commanded to 90.
"""

import asyncio
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.gui.api import flash_editor, flash_jaws, robot as robot_api, run
from lerobot.policies.flash.demo_document import atomic_json
from lerobot.policies.flash.jaw_contact import JawContact
from lerobot.policies.flash.rollout_cameras import FOLDER
from lerobot.policies.flash.rollout_recording import RunJournal
from tests.gui.test_flash_editor import (  # noqa: F401
    _listed_demos,
    _record_episode,
    dataset_registry,
    no_editor_jobs,
)
from tests.gui.test_flash_jaws import LEFT, MEASURED, frames
from tests.policies.flash.test_demo_execution import motor_robot, plan_for, ready_state, robot  # noqa: F401

GRIPPER = "gripper.pos"
CALIBRATION = MEASURED[LEFT]
GRASP = [(command, reading) for command, reading, _, _ in frames()]  # Ends shut on the object: touching.
WRIST = {"type": "opencv", "index_or_path": "/dev/video9", "fps": 30, "width": 64, "height": 48}


def setup(gripper_calibration=None, cameras=None, robot_type="so107_follower_gravity"):
    """The editor's setup: a robot profile tracking on ``scene``, with a wrist camera beside it."""
    robot_api.ROBOT_PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    cameras = cameras or {
        "scene": {
            "type": "intelrealsense",
            "serial_number_or_name": "1",
            "fps": 30,
            "width": 96,
            "height": 64,
        },
        "wrist": WRIST,
    }
    profile = {"type": robot_type, "name": "arm", "fields": {}, "cameras": cameras}
    if gripper_calibration is not None:
        profile["gripper_calibration"] = gripper_calibration
    (robot_api.ROBOT_PROFILES_DIR / "arm.json").write_text(json.dumps(profile))
    settings = flash_editor.EditorSettings(robot="arm", camera="scene", depth_source="sensor")
    atomic_json(flash_editor.EDITOR_DIR / "settings.json", settings.model_dump())
    return profile


def measured():
    return {GRIPPER: CALIBRATION.to_dict()}


def live_states(values):
    """What the Run tab's sampler calls these frames off the float32 observation stream."""
    detector = JawContact(CALIBRATION, precision=float(np.finfo(np.float32).eps))
    return [detector.update(*np.float32(value)).state for value in values]


@pytest.mark.asyncio
async def test_a_recorded_demo_is_called_on_every_frame_as_the_live_stream_calls_it(
    tmp_path,
    dataset_registry,  # noqa: F811
):
    from lerobot.gui.api import datasets

    setup(measured())
    datasets._app_state.datasets["demo"] = _record_episode(tmp_path / "demo", wrist=True, gripper=GRASP)
    result = await flash_editor.episode_jaws("demo", 0)
    # The tracked camera is not a wrist camera.
    assert result["cameras"] == ["wrist"]
    assert result["reason"] is None
    [gripper] = result["grippers"]
    assert gripper["key"] == GRIPPER
    assert gripper["states"] == live_states(GRASP)
    # Resting open, its one-count flicker is not movement; shut on the object it is touching.
    assert set(gripper["states"][5:10]) == {"free"}
    assert gripper["states"][-1] == "touching"


@pytest.mark.asyncio
async def test_a_demo_says_why_it_has_no_gripper_state(tmp_path, dataset_registry):  # noqa: F811
    from lerobot.gui.api import datasets

    datasets._app_state.datasets["demo"] = _record_episode(tmp_path / "demo", wrist=True, gripper=GRASP)
    setup(robot_type="virtual_bi_so107")
    assert (await flash_editor.episode_jaws("demo", 0))["reason"] == flash_jaws.NOT_MEASURED
    # A robot that does not say where its grippers open and shut cannot be measured: nothing to show.
    import tests.mocks.mock_robot  # noqa: F401  Registers the mock robot type.

    setup(robot_type="mock_robot")
    assert await flash_editor.episode_jaws("demo", 0) == {
        "cameras": ["wrist"],
        "grippers": [],
        "reason": None,
    }
    # Measured for another robot's gripper: this recording never commanded it.
    setup({"left_gripper.pos": CALIBRATION.to_dict()})
    result = await flash_editor.episode_jaws("demo", 0)
    assert result["grippers"] == []
    assert result["reason"] == "This recording has no command and reading for left_gripper.pos"


@pytest.mark.asyncio
async def test_while_a_demo_is_recorded_its_wrist_camera_gets_the_live_call(monkeypatch):
    from lerobot.robots.obs_stream import ObservationStream

    setup(measured())
    # Before the session starts there is nothing to show, and no reason to show instead.
    assert await flash_editor.recording_jaws() == {"cameras": ["wrist"], "grippers": [], "reason": None}
    process = SimpleNamespace(pid=24680, returncode=None)
    monkeypatch.setattr(run, "_active_process", process)
    monkeypatch.setattr(run, "_active_command", "record")
    monkeypatch.setattr(run, "_active_config", {"robot": setup(measured()), "fps": 30})
    monkeypatch.setattr(flash_jaws, "_sampler", None)
    monkeypatch.setattr(flash_jaws, "_unavailable", None)
    stream = ObservationStream({GRIPPER: float}, {GRIPPER: float})
    try:
        assert (await flash_editor.recording_jaws())["grippers"] == [{"key": GRIPPER, "state": None}]
        sampler = flash_jaws._sampler
        for i, (command, reading) in enumerate(GRASP):
            stream.write_obs({GRIPPER: reading})
            stream.write_action({GRIPPER: command})
            deadline = time.monotonic() + 5
            while len(sampler.frames[GRIPPER]) <= i and time.monotonic() < deadline:
                time.sleep(0.001)
        result = await flash_editor.recording_jaws()
        assert result == {
            "cameras": ["wrist"],
            "grippers": [{"key": GRIPPER, "state": "touching"}],
            "reason": None,
        }
    finally:
        process.returncode = 0
        if flash_jaws._sampler is not None:
            flash_jaws._sampler.thread.join(5)
        stream.cleanup()


def rollout(identity):
    destination = flash_editor.EDITOR_DIR / "rollouts" / identity
    atomic_json(destination / "run.json", {"id": identity, "state": "running", "created_at": 1})
    return destination


def test_a_demo_run_journals_each_change_of_its_grippers_state_for_the_wrist_view(
    motor_robot,  # noqa: F811
    monkeypatch,
):
    """The run's own motor loop judges the gripper; the rollout view reads what it judged from the journal."""
    from threading import Event

    from lerobot.policies.flash.demo_live_worker import ExecutionLoop

    send = motor_robot.send_action

    def shut_on_an_object(action):
        result = send(action)
        motor_robot.state[GRIPPER] = min(action[GRIPPER], 60.0)  # The jaws stop on the object.
        return result

    monkeypatch.setattr(motor_robot, "send_action", shut_on_an_object)
    plan = plan_for(motor_robot, reference="world")
    plan["keyframes"][0]["gripper"] = 90.0  # Commanded past the object.
    identity = "rollout-" + "b" * 32
    directory = rollout(identity)
    journal = RunJournal(directory)
    stop = Event()
    monkeypatch.setattr(stop, "wait", lambda _: stop.is_set())
    loop = ExecutionLoop(
        plan,
        motor_robot,
        directory,
        stop,
        simulate=False,
        rest_position=ready_state(motor_robot.cartesian_model()),
        journal=journal,
        gripper_calibration=measured(),
    )
    try:
        loop.start()
        deadline = time.perf_counter() + 5
        while (
            loop.jaw_states.get(GRIPPER) != "touching"
            and loop.error is None
            and time.perf_counter() < deadline
        ):
            time.sleep(0.01)
    finally:
        loop.close()
        journal.close()
    assert loop.error is None
    jaws = asyncio.run(flash_editor.rollout_jaws(identity, cursor=0))
    assert jaws["measured"] == [GRIPPER] and jaws["reason"] is None
    states = [state for _, key, state in jaws["changes"] if key == GRIPPER]
    # Journaled only when it changes, and it ends shut on the object.
    assert all(before != after for before, after in zip(states, states[1:], strict=False))
    assert states[0] == "moving" and states[-1] == "touching"
    times = [time_s for time_s, _, _ in jaws["changes"]]
    assert times == sorted(times)
    # A later read from the cursor it was given sees nothing twice.
    assert asyncio.run(flash_editor.rollout_jaws(identity, cursor=jaws["cursor"]))["changes"] == []


def test_a_measurement_that_cannot_be_read_leaves_that_gripper_unjudged_and_the_run_starts(
    motor_robot,  # noqa: F811
):
    from threading import Event

    from lerobot.policies.flash.demo_live_worker import ExecutionLoop

    loop = ExecutionLoop(
        plan_for(motor_robot, reference="world"),
        motor_robot,
        rollout("rollout-" + "e" * 32),
        Event(),
        simulate=True,
        gripper_calibration={**measured(), "other_gripper.pos": {"open": 0.0, "shut": 100.0}},
    )
    # Journaled as the run's measurement, so only the readable one is shown as judged.
    assert list(loop.gripper_calibration) == [GRIPPER]


def test_a_run_of_a_profile_never_measured_says_so_and_a_run_from_before_says_nothing():
    unmeasured, older = "rollout-" + "c" * 32, "rollout-" + "d" * 32
    journal = RunJournal(rollout(unmeasured))
    journal.emit("gripper.calibration", grippers={})
    journal.close()
    rollout(older)
    jaws = asyncio.run(flash_editor.rollout_jaws(unmeasured, cursor=0))
    assert (jaws["measured"], jaws["reason"]) == ([], flash_jaws.NOT_MEASURED)
    assert asyncio.run(flash_editor.rollout_jaws(older, cursor=0))["measured"] is None


@pytest.mark.parametrize("can_be_measured", [True, False])
def test_a_run_on_a_robot_that_cannot_be_measured_shows_nothing_on_its_wrist_view(
    robot,  # noqa: F811
    monkeypatch,
    can_be_measured,
):
    from threading import Event

    from lerobot.policies.flash.demo_live_worker import ExecutionLoop

    if not can_be_measured:
        # Says nothing about where its grippers open and shut.
        monkeypatch.setattr(robot, "gripper_travel", dict)
    identity = "rollout-" + ("1" if can_be_measured else "2") * 32
    directory = rollout(identity)
    journal = RunJournal(directory)
    loop = ExecutionLoop(
        plan_for(robot, reference="world"), robot, directory, Event(), simulate=True, journal=journal
    )
    try:
        loop.start()  # The profile was never measured.
    finally:
        loop.close()
        journal.close()
    jaws = asyncio.run(flash_editor.rollout_jaws(identity, cursor=0))
    if can_be_measured:
        assert (jaws["measured"], jaws["reason"]) == ([], flash_jaws.NOT_MEASURED)
    else:
        assert (jaws["measured"], jaws["reason"], jaws["changes"]) == (None, None, [])


def test_a_run_in_progress_serves_each_wrist_cameras_newest_image(monkeypatch):
    identity = "rollout-" + "f" * 32
    destination = rollout(identity)
    wrist, idle = destination / FOLDER / "wrist", destination / FOLDER / "idle"
    wrist.mkdir(parents=True)
    idle.mkdir()
    # More index than the end that is read, and the recorder half way through the next line.
    lines = "".join(json.dumps({"image": n, "time_s": n / 30}) + "\n" for n in range(400))
    (wrist / "images.jsonl").write_text(lines + '{"image": 400, "ti')
    latest = asyncio.run(flash_editor.rollout_other_cameras_latest(identity))
    assert latest == {
        "cameras": [
            {"name": "idle", "image": None, "time_s": None},
            {"name": "wrist", "image": 399, "time_s": 399 / 30},
        ]
    }
    # The page finds the run's rollout from the run itself; a rest move records none.
    monkeypatch.setattr(flash_editor, "_execution_process", SimpleNamespace(pid=1, returncode=None))
    monkeypatch.setattr(flash_editor, "_execution_directory", destination)
    assert asyncio.run(flash_editor.execution())["rollout"] == identity
    monkeypatch.setattr(flash_editor, "_execution_directory", flash_editor.EDITOR_DIR / "rest-moves" / "move")
    assert asyncio.run(flash_editor.execution())["rollout"] is None


def test_a_demo_run_judges_the_gripper_with_the_measurement_in_its_profile(robot, tmp_path, monkeypatch):  # noqa: F811
    """From the run's config.json, as the GUI writes it, to the states in its journal."""
    from lerobot.policies.flash import demo_live_worker as worker

    folder = tmp_path / "rollout"
    atomic_json(folder / "run.json", {"state": "running"})
    atomic_json(folder / "plan.json", {**plan_for(robot, reference="world"), "document": {"objects": []}})
    profile = {
        "type": "so107_follower_gravity",
        "fields": {},
        "cameras": {},
        "gripper_calibration": measured(),
    }
    setup = {"plan_directory": str(folder), "robot": profile, "camera": "scene", "simulate": True}
    atomic_json(folder / "config.json", {"demo_execution": setup})
    monkeypatch.setattr(worker.sys, "argv", ["demo_live_worker", str(folder)])
    monkeypatch.setattr(worker.signal, "signal", lambda *_: None)
    monkeypatch.setattr(worker, "load_reference", lambda *_: None)
    monkeypatch.setattr(robot_api, "_make_robot_from_profile", lambda _: robot)

    def cameras_and_tracker(directory, config, *, stop_event, on_camera_ready, **_):
        on_camera_ready()  # The tracked camera's first image: the motors start.
        loop = on_camera_ready.__self__
        deadline = time.monotonic() + 5
        while loop.jaw_states.get(GRIPPER) != "free" and time.monotonic() < deadline:
            time.sleep(0.01)
        stop_event.set()

    monkeypatch.setattr(worker, "run", cameras_and_tracker)
    worker.main()
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    [calibration] = [event for event in events if event["kind"] == "gripper.calibration"]
    assert calibration["grippers"] == measured()
    # Simulated, the reading is the command: the gripper settles free.
    states = [event["state"] for event in events if event["kind"] == "gripper.state"]
    assert states == ["moving", "free"]

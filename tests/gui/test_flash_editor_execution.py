"""Exercise Apply through the real editor/API/episode reader, stubbing only launch."""

import asyncio
import json
import shutil
from pathlib import Path
from threading import Event
from time import perf_counter, sleep
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from playwright.sync_api import expect

from lerobot.gui.api import flash_editor, flash_tracking, robot as robot_api, run
from lerobot.policies.flash.demo_document import (
    DemoKeyframe,
    atomic_json,
    document_path,
    load_document,
    save_document,
)
from tests.policies.flash.test_demo_execution import (  # noqa: F401
    make_annotated_demo,
    motor_robot,
    ready_state,
    robot,
)
from tests.policies.flash.test_demo_tracking import rgbd_episode  # noqa: F401


@pytest.fixture
def prepared(tmp_path, robot, monkeypatch):  # noqa: F811
    ds, document, tracked = make_annotated_demo(robot, tmp_path)
    document = save_document(ds, 0, document)
    folder = document_path(ds, 0).with_suffix("")
    destination = folder / "fixture"
    shutil.copytree(tracked, destination)
    inputs = json.loads((destination / "input.json").read_text())
    inputs["document"] = document.model_dump(mode="json")
    atomic_json(destination / "input.json", inputs)
    atomic_json(folder / "latest.json", {"directory": "fixture"})
    profile = {
        "type": robot.robot_type,
        "fields": {"id": robot.id, "geometry_path": str(robot.config.geometry_path)},
        "cameras": {
            "camera": {
                "type": "intelrealsense",
                "serial_number_or_name": "test",
                "width": 16,
                "height": 16,
                "fps": 30,
            }
        },
    }
    setup = flash_editor.EditorSettings(robot="test", camera="camera", depth_source="sensor")
    atomic_json(robot_api.ROBOT_PROFILES_DIR / "test.json", profile)
    atomic_json(flash_editor.EDITOR_DIR / "settings.json", setup.model_dump())
    atomic_json(
        flash_editor.EDITOR_DIR / "demos.json",
        {
            "recent": None,
            "demos": [
                {
                    "id": "fixture",
                    "root": str(ds.root),
                    "episode": 0,
                    "name": "Three objects",
                    "created_at": 1,
                }
            ],
        },
    )
    monkeypatch.setattr(robot_api, "_make_robot_from_profile", lambda profile: robot)
    monkeypatch.setattr(flash_editor, "_preview_process", None)
    monkeypatch.setattr(flash_editor, "_execution_process", None)
    return ds, document


@pytest.mark.asyncio
async def test_prepare_apply_pins_real_episode_and_uses_shared_camera_worker(prepared, monkeypatch, tmp_path):
    result = await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="fixture"))
    assert len(result["keyframes"]) == 3
    plan_folder = flash_editor.EDITOR_DIR / "plans" / result["plan"]
    assert (plan_folder / "reference.npz").is_file()
    calls = []
    process = SimpleNamespace(pid=456, returncode=None)

    async def start(request, **kwargs):
        calls.append((request, kwargs))
        monkeypatch.setattr(run, "_active_process", process)
        monkeypatch.setattr(flash_tracking, "_directory", tmp_path)

    monkeypatch.setattr(flash_tracking, "start_worker", start)
    result = await flash_editor.apply_demo(flash_editor.ApplyDemo(plan=result["plan"]))
    assert result["pid"] == 456
    assert result["mode"] == "simulation"
    assert (flash_editor.EDITOR_DIR / "rollouts" / result["rollout"] / "plan.json").exists()
    request, kwargs = calls[0]
    assert request.serial == "test"
    assert request.pipeline_settings == flash_editor.EditorSettings().pipeline_settings
    assert kwargs["module"] == "lerobot.policies.flash.demo_live_worker"
    assert kwargs["extra"]["demo_execution"]["simulate"] is True
    assert kwargs["extra"]["demo_execution"]["queue_actions"] == 6
    assert kwargs["extra"]["initial_selection"]["action"] == "select"
    assert flash_editor._preview_process is process
    assert (await flash_editor.execution())["running"] is True
    # Editor Stop cannot terminate another tab's replacement process.
    stop = AsyncMock()
    monkeypatch.setattr(run, "stop_process", stop)
    monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=999, returncode=None))
    await flash_editor.stop_preview()
    stop.assert_not_called()


@pytest.mark.asyncio
async def test_measuring_the_grippers_leaves_a_prepared_demo_ready_and_its_run_reads_the_measurement(
    prepared, monkeypatch, tmp_path
):
    result = await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="fixture"))
    path = robot_api.ROBOT_PROFILES_DIR / "test.json"
    profile = json.loads(path.read_text())
    # Anything else in the profile still asks for the demo to be prepared again.
    atomic_json(path, {**profile, "rest_position": {"gripper.pos": 1.0}})
    with pytest.raises(HTTPException, match="Setup changed"):
        await flash_editor.apply_demo(flash_editor.ApplyDemo(plan=result["plan"]))
    measured = {"gripper.pos": {"open": 0.0, "shut": 100.0, "free_gap": [0.0, 0.1], "jitter": 0.0}}
    atomic_json(path, {**profile, "gripper_calibration": measured})
    calls = []

    async def start(request, **kwargs):
        calls.append(kwargs)
        monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=456, returncode=None))
        monkeypatch.setattr(flash_tracking, "_directory", tmp_path)

    monkeypatch.setattr(flash_tracking, "start_worker", start)
    await flash_editor.apply_demo(flash_editor.ApplyDemo(plan=result["plan"]))
    assert calls[0]["extra"]["demo_execution"]["robot"]["gripper_calibration"] == measured


@pytest.mark.asyncio
async def test_live_camera_and_other_tabs_cannot_stop_or_steer_a_robot_run(prepared, monkeypatch, tmp_path):
    """The live camera's Stop and object controls act only on the live camera, and the editor's
    preview stop never ends a demo, so Apply from another tab is refused rather than stopping it."""
    result = await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="fixture"))
    process = SimpleNamespace(pid=456, returncode=None)
    launches = []

    async def launch(args, command, config, extra_env=None, output_log=None):
        launches.append(command)
        monkeypatch.setattr(run, "_active_process", process)
        monkeypatch.setattr(run, "_active_command", command)

    monkeypatch.setattr(run, "_active_process", None)
    monkeypatch.setattr(run, "_active_command", None)
    monkeypatch.setattr(run, "_launch_lock", asyncio.Lock())
    monkeypatch.setattr(run, "_launch_subprocess", launch)
    monkeypatch.setattr(flash_tracking, "_directory", None)
    monkeypatch.setattr(flash_tracking, "_check_registration_backend", AsyncMock())
    monkeypatch.setattr(robot_api, "release_preview_cameras", lambda: None)
    monkeypatch.setattr(flash_editor, "_execution_directory", None)
    await flash_editor.apply_demo(flash_editor.ApplyDemo(plan=result["plan"]))
    assert launches == [flash_tracking.DEMO_RUN_COMMAND]
    stop = AsyncMock()
    monkeypatch.setattr(run, "stop_process", stop)

    assert await flash_tracking.stop() == {"status": "stopped"}
    with pytest.raises(HTTPException) as refused:
        await flash_tracking.control(flash_tracking.TrackingControl(action="clear", id="clear"))
    assert refused.value.status_code == 409
    await flash_editor.stop_preview()
    with pytest.raises(HTTPException) as refused:
        await flash_editor.apply_demo(flash_editor.ApplyDemo(plan=result["plan"]))
    assert refused.value.status_code == 409
    stop.assert_not_called()
    assert launches == [flash_tracking.DEMO_RUN_COMMAND]
    # The editor still sees its run's camera and status.
    assert (await flash_tracking.state())["running"] is True


@pytest.mark.asyncio
async def test_apply_rejects_edited_demo_before_camera_or_motors(prepared, monkeypatch):
    ds, document = prepared
    result = await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="fixture"))
    document.keyframes.pop()
    save_document(ds, 0, document)
    launch = AsyncMock()
    monkeypatch.setattr(flash_tracking, "start_worker", launch)
    with pytest.raises(HTTPException, match="Demo changed"):
        await flash_editor.apply_demo(flash_editor.ApplyDemo(plan=result["plan"]))
    launch.assert_not_called()


@pytest.mark.asyncio
async def test_prepare_rejects_a_listed_demo_whose_files_are_gone_without_recreating_them(prepared):
    ds, _ = prepared
    # What a delete that could not finish leaves: still listed, its folder moved away.
    shutil.rmtree(ds.root)
    with pytest.raises(HTTPException, match="This demo was deleted"):
        await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="fixture"))
    # Opening the missing dataset would have created its folder again, and the next
    # delete would have found a folder that is not a recording.
    assert not ds.root.exists()


@pytest.mark.asyncio
async def test_apply_rejects_a_plan_whose_demo_was_deleted_without_recreating_it(prepared, monkeypatch):
    ds, _ = prepared
    result = await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="fixture"))
    shutil.rmtree(ds.root)
    launch = AsyncMock()
    monkeypatch.setattr(flash_tracking, "start_worker", launch)
    with pytest.raises(HTTPException, match="This demo was deleted"):
        await flash_editor.apply_demo(flash_editor.ApplyDemo(plan=result["plan"]))
    launch.assert_not_called()
    # Opening the missing dataset would have created its folder again.
    assert not ds.root.exists()


@pytest.mark.asyncio
async def test_apply_rejects_old_execution_rules_before_camera_or_motors(prepared, monkeypatch):
    result = await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="fixture"))
    path = flash_editor.EDITOR_DIR / "plans" / result["plan"] / "plan.json"
    plan = json.loads(path.read_text())
    plan["version"] = 1
    atomic_json(path, plan)
    launch = AsyncMock()
    monkeypatch.setattr(flash_tracking, "start_worker", launch)
    with pytest.raises(HTTPException, match="Execution rules changed"):
        await flash_editor.apply_demo(flash_editor.ApplyDemo(plan=result["plan"]))
    launch.assert_not_called()


@pytest.mark.asyncio
async def test_robot_apply_requires_saved_rest_before_launch(prepared, monkeypatch):
    result = await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="fixture"))
    launch = AsyncMock()
    monkeypatch.setattr(flash_tracking, "start_worker", launch)
    with pytest.raises(HTTPException, match="Save a rest position"):
        await flash_editor.apply_demo(flash_editor.ApplyDemo(plan=result["plan"], simulate=False))
    launch.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("queue_actions", [None, 2, 9])
async def test_apply_profile_reaches_worker_and_resets_before_waiting_for_objects(
    prepared,
    motor_robot,  # noqa: F811
    monkeypatch,
    tmp_path,
    queue_actions,
):
    from lerobot.policies.flash import demo_live_worker as worker

    rest = ready_state(motor_robot.cartesian_model())
    profile_path = robot_api.ROBOT_PROFILES_DIR / "test.json"
    profile = json.loads(profile_path.read_text())
    profile["rest_position"] = rest
    atomic_json(profile_path, profile)
    setup_path = flash_editor.EDITOR_DIR / "settings.json"
    setup = json.loads(setup_path.read_text())
    if queue_actions is None:
        setup.pop("queue_actions")  # Settings saved before this option existed.
    else:
        setup["queue_actions"] = queue_actions
    atomic_json(setup_path, setup)
    result = await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="fixture"))
    directory = tmp_path / "worker"

    async def launch(request, **kwargs):
        # Serialize exactly what Apply gives the real subprocess.
        atomic_json(directory / "config.json", {**request.model_dump(), **kwargs["extra"]})
        monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=456, returncode=None))
        monkeypatch.setattr(flash_tracking, "_directory", directory)

    monkeypatch.setattr(flash_tracking, "start_worker", launch)
    await flash_editor.apply_demo(flash_editor.ApplyDemo(plan=result["plan"], simulate=False))
    stop = Event()
    monkeypatch.setattr(stop, "wait", lambda _: stop.is_set())
    monkeypatch.setattr(worker, "Event", lambda: stop)
    monkeypatch.setattr(worker.signal, "signal", lambda *_: None)
    monkeypatch.setattr(worker.sys, "argv", ["demo_live_worker", str(directory)])
    monkeypatch.setattr(robot_api, "_make_robot_from_profile", lambda _: motor_robot)

    def camera_run(_directory, _config, **_kwargs):
        assert _kwargs["on_camera_ready"].__self__.queue_actions == (queue_actions or 6)
        _kwargs["on_camera_ready"]()
        deadline = perf_counter() + 3
        while perf_counter() < deadline:
            path = directory / "execution.json"
            status = json.loads(path.read_text()) if path.exists() else {}
            if str(status.get("state")).startswith("waiting:"):
                assert status["commands"] == 0
                return
            assert status.get("state") != "failed", status
            sleep(0.01)
        pytest.fail("Worker never finished reset and reached the live-reference wait")

    monkeypatch.setattr(worker, "run", camera_run)
    worker.main()
    assert len(motor_robot.sent) == 150
    assert motor_robot.sent[-1] == rest
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    requested = [e["requested"] for e in events if e["kind"] == "robot.command_requested"]
    accepted = [e["accepted"] for e in events if e["kind"] == "robot.command_accepted"]
    assert requested == motor_robot.sent == accepted
    assert events[-1]["kind"] == "run.finished"
    motor_robot.disconnect.assert_called_once()
    assert (await flash_editor.execution())["state"] == "stopped"


@pytest.mark.asyncio
async def test_a_run_records_the_profiles_wrist_camera_before_the_robot_moves(
    prepared,
    motor_robot,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    from unittest.mock import patch

    from lerobot.cameras.opencv import OpenCVCamera
    from lerobot.policies.flash import demo_live_worker as worker
    from lerobot.policies.flash.rollout_cameras import FOLDER, read_index
    from tests.cameras.test_opencv import DEFAULT_PNG_FILE_PATH
    from tests.policies.flash.test_rollout_cameras import NumberedCapture

    profile_path = robot_api.ROBOT_PROFILES_DIR / "test.json"
    profile = json.loads(profile_path.read_text())
    profile["rest_position"] = ready_state(motor_robot.cartesian_model())
    profile["cameras"]["wrist"] = {
        "type": "opencv",
        "index_or_path": str(DEFAULT_PNG_FILE_PATH),
        "warmup_s": 0,
    }
    atomic_json(profile_path, profile)
    result = await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="fixture"))
    directory = tmp_path / "worker"

    async def launch(request, **kwargs):
        atomic_json(directory / "config.json", {**request.model_dump(), **kwargs["extra"]})
        monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=456, returncode=None))
        monkeypatch.setattr(flash_tracking, "_directory", directory)

    monkeypatch.setattr(flash_tracking, "start_worker", launch)
    await flash_editor.apply_demo(flash_editor.ApplyDemo(plan=result["plan"], simulate=False))
    stop = Event()
    monkeypatch.setattr(stop, "wait", lambda _: stop.is_set())
    monkeypatch.setattr(worker, "Event", lambda: stop)
    monkeypatch.setattr(worker.signal, "signal", lambda *_: None)
    monkeypatch.setattr(worker.sys, "argv", ["demo_live_worker", str(directory)])
    monkeypatch.setattr(robot_api, "_make_robot_from_profile", lambda _: motor_robot)

    def camera_run(_directory, _config, **kwargs):
        assert motor_robot.sent == []  # the wrist camera opened before anything moved the robot
        kwargs["on_camera_ready"]()
        deadline = perf_counter() + 5
        while perf_counter() < deadline and (
            not motor_robot.sent or len(read_index(directory / FOLDER / "wrist")) < 5
        ):
            sleep(0.01)

    monkeypatch.setattr(worker, "run", camera_run)
    with patch(f"{OpenCVCamera.__module__}.cv2.VideoCapture", new=NumberedCapture):
        worker.main()
    assert motor_robot.sent
    rows = read_index(directory / FOLDER / "wrist")
    assert len(rows) >= 5
    assert all((directory / FOLDER / "wrist" / f"{number:08d}.jpg").is_file() for number, _ in rows)
    assert sorted(path.name for path in (directory / FOLDER).iterdir()) == [
        "wrist"
    ]  # never the tracked camera
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    kinds = [e["kind"] for e in events]
    # The tracked camera is the run's own; it is neither recorded nor reported as left out.
    assert "camera.recording_skipped" not in kinds
    assert kinds.index("camera.recording_started") < kinds.index("robot.command_requested")
    finished = events[kinds.index("camera.recording_finished")]
    assert (finished["camera"], finished["images"], finished["reason"]) == ("wrist", len(rows), None)
    # The camera stops after the motors and before the run is closed.
    assert kinds.index("camera.recording_finished") > max(
        i for i, kind in enumerate(kinds) if kind.startswith("robot.")
    )
    assert kinds[-1] == "run.finished"
    # Every wrist image was taken while the run's journal was open, on its clock.
    assert events[0]["time_s"] < rows[0][1] and rows[-1][1] < events[-1]["time_s"]


def test_new_controls_need_no_persistence_registration(gui_page, prepared):
    page = gui_page
    url = page.url.split("#")[0].rstrip("/") + "/api/run/flash/editor/settings"

    def add_controls():
        page.get_by_role("button", name="FLASH", exact=True).click()
        page.locator("#flash-source-editor").click()
        page.locator("#flash-editor-control-options > summary").click()
        expect(page.locator("#flash-editor-closed-loop")).to_be_enabled()
        page.evaluate("""() => {
            document.querySelector('#flash-editor-control-panel').insertAdjacentHTML('beforeend',
                '<input name="future_size" type="number"><input id="future_flag" type="checkbox" checked>');
            document.querySelector('#flash-editor-full-recording').parentElement.insertAdjacentHTML('beforeend',
                '<select id="future_view"></select>');
        }""")
        # Choices can arrive later, for example when a recording loads.
        page.locator("#future_view").evaluate("el => el.append(new Option('one'), new Option('two'))")

    add_controls()
    flag = page.locator("#future_flag")
    size = page.locator('[name="future_size"]')
    view = page.locator("#future_view")
    flag.uncheck()
    size.fill("0")
    view.select_option("two", force=True)
    expect(page.locator("#flash-editor-control-status")).to_have_text("Saved")
    saved = page.request.get(url).json()
    assert saved["preferences"]["future_flag"] is False
    assert saved["preferences"]["future_size"] == 0
    assert "future_view" not in saved["preferences"]
    assert "future_size" not in saved
    page.reload()
    add_controls()
    expect(flag).not_to_be_checked()
    expect(size).to_have_value("0")
    expect(view).to_have_value("two")


def test_reenter_during_camera_discovery_keeps_loaded_controls_enabled(gui_page, prepared):
    page = gui_page
    pending = []
    page.route("**/api/run/flash/editor/robot-geometry", lambda route: pending.append(route))
    page.get_by_role("button", name="FLASH", exact=True).click()
    with page.expect_request("**/api/run/flash/editor/robot-geometry"):
        page.locator("#flash-source-editor").click()
    page.locator("#flash-source-editor").click()
    pending[0].continue_()
    expect(page.locator("#flash-editor-closed-loop")).to_be_enabled()


def test_control_options_survive_reload_and_reach_apply(gui_page, prepared, monkeypatch, tmp_path):
    page = gui_page
    url = page.url.rstrip("/") + "/api/run/flash/editor/settings"
    path = flash_editor.EDITOR_DIR / "settings.json"
    # Simulate an existing setup saved before the toolbar choices were persisted.
    original = json.loads(path.read_text())
    original.pop("preferences", None)
    atomic_json(path, original)
    profile_path = robot_api.ROBOT_PROFILES_DIR / "test.json"
    atomic_json(profile_path, {**json.loads(profile_path.read_text()), "rest_position": {"joint.pos": 0}})
    launches = []

    async def start(request, **kwargs):
        launches.append(kwargs["extra"]["demo_execution"])
        monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=456, returncode=None))
        monkeypatch.setattr(flash_tracking, "_directory", tmp_path)

    monkeypatch.setattr(flash_tracking, "start_worker", start)

    def open_controls():
        page.get_by_role("button", name="FLASH", exact=True).click()
        page.locator("#flash-source-editor").click()
        page.locator("#flash-editor-control-options > summary").click()
        expect(loop).to_be_enabled()

    loop = page.locator("#flash-editor-closed-loop")
    smoothing = page.locator("#flash-editor-smoothing")
    queue = page.locator("#flash-editor-control-queue")
    open_controls()
    expect(loop).not_to_be_checked()
    expect(smoothing).to_be_checked()
    expect(queue).to_have_value("")
    loop.check()
    smoothing.uncheck()
    queue.fill("8")
    loop.uncheck()
    expect(page.locator("#flash-editor-control-status")).to_have_text("Saved")
    # A setup dialog holding the old values cannot reset the toolbar.
    assert page.request.put(url, data={**original, "queue_actions": 7}).ok
    for change in ({"queue_actions": 1}, {"queue_actions": True}, {"closed_loop": "yes"}):
        assert page.request.patch(url, data=change).status == 422
    page.reload()
    open_controls()
    expect(loop).not_to_be_checked()
    expect(smoothing).to_be_disabled()
    expect(smoothing).not_to_be_checked()
    expect(queue).to_have_value("8")
    expect(queue).to_have_attribute("placeholder", "7")
    loop.check()
    queue.fill("")
    expect(page.locator("#flash-editor-control-status")).to_have_text("Saved")
    # Extensible preferences cannot override command fields.
    assert page.request.patch(url, data={"simulate": True, "plan": "wrong"}).ok
    page.reload()
    open_controls()
    expect(loop).to_be_checked()
    expect(smoothing).to_be_enabled()
    expect(smoothing).not_to_be_checked()
    expect(queue).to_have_value("")
    page.locator("#flash-editor-control-options > summary").click()
    page.locator("#flash-editor-apply-demo").select_option("fixture")
    with page.expect_request("**/api/run/flash/editor/apply") as apply_request:
        page.locator("#flash-editor-apply").click()
    expect(page.locator("#flash-editor-rollouts .flash-demo-nav")).to_have_count(1)
    assert apply_request.value.post_data_json["simulate"] is False
    assert apply_request.value.post_data_json["plan"] != "wrong"
    execution = launches[0]
    assert execution["queue_actions"] == 7
    assert execution["smoothing"] is False
    assert json.loads((Path(execution["plan_directory"]) / "plan.json").read_text())["closed_loop"] is True


def test_display_preferences_survive_reload_and_demo_open(gui_page, rgbd_episode):  # noqa: F811
    doc, _ = load_document(rgbd_episode, 0)
    doc.keyframes = [DemoKeyframe(frame=i, reference="world") for i in (1, 2)]
    save_document(rgbd_episode, 0, doc)
    entry = {"id": "fixture", "root": str(rgbd_episode.root), "episode": 0, "name": "View", "created_at": 1}
    atomic_json(flash_editor.EDITOR_DIR / "demos.json", {"recent": None, "demos": [entry]})
    page = gui_page
    # This video has depth, but no calibrated robot. Supply a visible tool path.
    page.route(
        "**/api/run/flash/editor/trajectory?**",
        lambda route: route.fulfill(
            json={
                "spans": [],
                "points": [{"time_s": 0.1, "position": [0, 0, 1], "tool": "arm"}],
                "camera": {"width": 128, "height": 96, "intrinsics": [[100, 0, 64], [0, 100, 48], [0, 0, 1]]},
            }
        ),
    )
    page.set_default_timeout(6000)
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.locator("#flash-source-editor").click()
    page.locator("#flash-editor-view-options > summary").click()
    page.locator("#flash-live-mask").uncheck()
    page.locator("#flash-live-rejected").check()
    page.locator('#flash-live-groups button[data-mode="all"]').click()
    page.locator('#flash-live-stream-mode button[data-mode="raw"]').click()
    page.locator("#flash-editor-view-options > summary").click()
    page.locator('#flash-live-view-mode button[data-mode="depth"]').click()
    # A temporary capability fallback must not become the preferred mode.
    page.evaluate("setFlashLiveView('2d')")

    def open_demo():
        page.locator("#flash-editor-library-toggle").click()
        page.locator("#flash-editor-demos .flash-demo-nav").click()
        expect(page.locator("#flash-editor-edit-view")).to_be_visible()

    open_demo()
    page.locator("#flash-editor-surface").check()
    page.locator("#flash-editor-full-recording").check()
    page.locator("#flash-editor-trajectory").uncheck()
    page.locator("#flash-editor-view-depth").click()
    page.reload()
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.locator("#flash-source-editor").click()
    expect(page.locator("#flash-live-view-mode")).to_have_attribute("data-mode", "depth")
    expect(page.locator("#flash-live-stream-mode")).to_have_attribute("data-mode", "raw")
    expect(page.locator("#flash-live-groups")).to_have_attribute("data-mode", "all")
    expect(page.locator("#flash-live-mask")).not_to_be_checked()
    expect(page.locator("#flash-live-rejected")).to_be_checked()
    open_demo()
    expect(page.locator("#flash-editor-view-depth")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#flash-editor-depth-info")).to_contain_text("RealSense depth")
    expect(page.locator("#flash-editor-surface")).to_be_checked()
    expect(page.locator("#flash-editor-full-recording")).to_be_checked()
    expect(page.locator("#flash-editor-trajectory")).to_be_enabled()
    expect(page.locator("#flash-editor-trajectory")).not_to_be_checked()


def test_queue_setting_persists_and_rejects_invalid_values(gui_page, prepared):
    page = gui_page
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.locator("#flash-editor-camera-settings").click()
    queue = page.get_by_label("Action queue size (commands)")
    expect(queue).to_have_value("6")
    queue.fill("9")
    page.locator("#flash-editor-settings-save").click()
    expect(page.locator("#flash-editor-settings-dialog")).not_to_be_visible()
    page.reload()
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.locator("#flash-editor-camera-settings").click()
    expect(queue).to_have_value("9")
    url = page.url.split("#")[0].rstrip("/") + "/api/run/flash/editor/settings"
    saved = page.request.get(url).json()
    for invalid in [0, 1, -1, 2.5, True, "6", None]:
        response = page.request.put(url, data={**saved, "queue_actions": invalid})
        assert response.status == 422
        assert page.request.get(url).json()["queue_actions"] == 9
    queue.fill("1")
    page.locator("#flash-editor-settings-save").click()
    expect(page.locator("#flash-editor-settings-dialog")).to_be_visible()
    assert page.request.get(url).json()["queue_actions"] == 9


@pytest.mark.asyncio
async def test_persisted_sensor_filters_reach_preview_and_apply(prepared, monkeypatch):
    plan = await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="fixture"))
    filters = {"spatial": True, "temporal": False, "hole_filling": True}
    await flash_editor.save_preferences(flash_editor.EditorPreferences(depth_processing=filters))
    start = AsyncMock(return_value={"status": "started"})
    monkeypatch.setattr(flash_tracking, "start", start)
    await flash_editor.preview()
    assert start.await_args.args[0].depth_processing == filters

    async def launch(request, **kwargs):
        assert request.depth_processing == filters
        monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=456, returncode=None))

    worker = AsyncMock(side_effect=launch)
    monkeypatch.setattr(flash_tracking, "start_worker", worker)
    await flash_editor.apply_demo(flash_editor.ApplyDemo(plan=plan["plan"]))
    worker.assert_awaited_once()


@pytest.mark.parametrize("entry_point", ["live", "demo"])
def test_apply_starts_robot_directly_and_shows_execution(
    gui_page, prepared, monkeypatch, tmp_path, entry_point
):
    profile_path = robot_api.ROBOT_PROFILES_DIR / "test.json"
    profile = json.loads(profile_path.read_text())
    profile["rest_position"] = {"joint.pos": 0}
    atomic_json(profile_path, profile)

    async def start(request, **kwargs):
        assert kwargs["extra"]["demo_execution"]["simulate"] is False
        settings = kwargs["extra"]["demo_execution"]
        assert settings["smoothing"] is (entry_point == "live")
        assert settings["queue_actions"] == 8
        plan = json.loads((Path(settings["plan_directory"]) / "plan.json").read_text())
        assert plan["closed_loop"] is True
        (tmp_path / "output.log").write_text("Connecting to robot\n")
        monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=456, returncode=None))
        monkeypatch.setattr(flash_tracking, "_directory", tmp_path)

    monkeypatch.setattr(flash_tracking, "start_worker", start)
    page = gui_page
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    menu = page.locator("#flash-editor-control-options > summary")
    menu.click()
    loop = page.locator("#flash-editor-closed-loop")
    smoothing = page.locator("#flash-editor-smoothing")
    expect(loop).not_to_be_checked()
    expect(smoothing).to_be_checked()
    expect(smoothing).to_be_disabled()
    loop.check()
    expect(smoothing).to_be_enabled()
    page.locator("#flash-editor-control-queue").fill("8")
    menu.click()
    if entry_point == "demo":
        page.locator("#flash-editor-library-toggle").click()
        page.locator("#flash-editor-demos .flash-demo-nav").click()
        expect(page.locator("#flash-editor-edit-view")).to_be_visible()
        menu.click()
        expect(loop).to_be_checked()
        smoothing.uncheck()
        loop.uncheck()
        expect(smoothing).to_be_disabled()
        loop.check()
        expect(smoothing).not_to_be_checked()
        page.locator("#flash-editor-run-demo").click()
        expect(page.locator("#flash-editor-live-actions")).to_be_visible()
        expect(page.locator("#flash-editor-apply-demo")).to_have_value("fixture")
    else:
        page.locator("#flash-editor-apply-demo").select_option("fixture")
        page.locator("#flash-editor-apply").click()
    expect(page.locator("#flash-editor-apply-dialog")).to_have_count(0)
    expect(page.locator("#flash-editor-rollouts .flash-demo-nav")).to_have_count(1)
    # A new worker may be importing/loading before writing execution.json.
    # Missing mode must not be presented as a simulation with "no motion".
    expect(page.locator("#flash-editor-execution")).to_have_text("Run · starting")
    expect(loop).to_be_disabled()
    expect(smoothing).to_be_disabled()
    expect(page.get_by_role("button", name="Stop run", exact=True)).to_be_visible()
    atomic_json(
        tmp_path / "execution.json",
        {"mode": "robot", "state": "resetting to rest position", "keyframe": 0, "total": 3},
    )
    expect(page.locator("#flash-editor-execution")).to_contain_text("resetting to rest position")
    expect(page.get_by_role("button", name="Stop robot", exact=True)).to_be_visible()
    expect(page.locator("#flash-editor-run-log")).to_be_visible()
    expect(page.locator("#flash-editor-terminal")).to_contain_text("Connecting to robot")
    expect(page.locator("#flash-editor-rest")).to_be_disabled()
    page.locator("#flash-editor-camera-settings").click()
    expect(page.get_by_label("Action queue size (commands)")).to_be_disabled()
    page.get_by_role("button", name="Close demo settings").click()
    atomic_json(
        tmp_path / "execution.json",
        {"mode": "robot", "state": "waiting: object_1 needs a pose", "keyframe": 0, "total": 3},
    )
    expect(page.locator("#flash-editor-execution")).to_contain_text("waiting: object_1")
    atomic_json(
        tmp_path / "execution.json",
        {"mode": "robot", "state": "complete", "keyframe": 3, "total": 3},
    )
    expect(page.locator("#flash-editor-execution")).to_contain_text("Stopping automatically")
    expect(page.get_by_role("button", name="Stop robot", exact=True)).to_be_visible()
    expect(page.get_by_role("button", name="End run", exact=True)).to_have_count(0)
    expect(page.locator("#flash-editor-rest")).to_be_disabled()
    process = flash_editor._execution_process
    process.returncode = 0
    expect(page.locator("#flash-editor-rest")).to_be_enabled()
    expect(page.locator("#flash-editor-execution")).to_contain_text("Robot · complete")
    expect(page.locator("#flash-editor-status")).to_contain_text("Rollout saved")
    # A subsequent setup failure must reopen the same output panel and show
    # the saved traceback even when no demo command was issued.
    page.locator("#flash-editor-run-log summary").click()
    (tmp_path / "output.log").write_text("ConnectionError: wrist_roll (id=6): no status packet\n")
    atomic_json(
        tmp_path / "execution.json", {"mode": "robot", "state": "failed", "reason": "no status packet"}
    )
    process.returncode = 1
    expect(page.locator("#flash-editor-terminal")).to_be_visible()
    expect(page.locator("#flash-editor-terminal")).to_contain_text("wrist_roll (id=6)")
    expect(page.locator("#flash-editor-execution")).to_contain_text("no status packet")
    page.evaluate("window._copyTextToClipboard = async text => {window.copiedRobotLog=text; return true;}")
    page.get_by_role("button", name="Copy robot log").click()
    assert "wrist_roll (id=6)" in page.evaluate("window.copiedRobotLog")
    assert not errors


def test_rollout_shows_each_other_camera_as_it_was_when_the_main_image_arrived(gui_page, prepared, tmp_path):
    import re

    import cv2
    import numpy as np

    from lerobot.policies.flash.rollout_cameras import FOLDER
    from tests.policies.flash.test_tracking_history import new_history, submit

    identity = "rollout-" + "f" * 32
    directory = flash_editor.EDITOR_DIR / "rollouts" / identity
    history = new_history(directory / "camera")
    submit(history, 0, 1, 2, 3)  # tracked images captured at 0, 1, 2 and 3 s
    history.close()
    atomic_json(
        directory / "run.json", {"id": identity, "name": "Wrist run", "state": "complete", "created_at": 1}
    )
    # The wrist records throughout; the side camera stops after 1.1 s.
    recorded = {"wrist": {10: 0.4, 11: 1.2, 12: 1.9, 13: 2.5, 14: 3.1}, "side": {20: 0.5, 21: 1.1}}
    for name, images in recorded.items():
        folder = directory / FOLDER / name
        folder.mkdir(parents=True)
        for number in images:
            image = np.full((48, 64, 3), (number * 9 % 256, 80, 160), np.uint8)
            cv2.imwrite(str(folder / f"{number:08d}.jpg"), image)
        (folder / "images.jsonl").write_text(
            "".join(json.dumps({"image": n, "time_s": t}) + "\n" for n, t in images.items())
        )
    page = gui_page
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.locator("#flash-editor-library-toggle").click()
    page.locator("#flash-editor-rollouts .flash-demo-nav").click()
    wrist, side = page.get_by_role("img", name="wrist camera"), page.get_by_role("img", name="side camera")
    # These history frames are camera captures without tracking results, so they play as the raw stream.
    page.locator("#flash-editor-view-options > summary").click()
    page.locator('#flash-live-stream-mode button[data-mode="raw"]').click()
    page.locator("#flash-editor-view-options > summary").click()
    expect(page.locator("#flash-live-history-position")).to_have_attribute("max", "3")
    expect(page.locator("#flash-live-cameras")).to_be_visible()
    expect(page.locator("#flash-live-cameras-divider")).to_be_visible()
    shown = {
        0: (None, None, "side"),  # neither camera had an image yet
        1: ("10", "20", "side"),
        2: ("12", "21", "side · stopped 0.9 s earlier"),
        3: ("13", "21", "side · stopped 1.9 s earlier"),
    }
    for index, (wrist_image, side_image, side_caption) in shown.items():
        page.locator("#flash-live-history-position").evaluate(
            "(slider, index) => {slider.value = index; slider.dispatchEvent(new Event('input'));}", index
        )
        expect(page.locator("#flash-live-play-time")).to_have_text(f"{index:.2f} s")
        for view, number, name in ((wrist, wrist_image, "wrist"), (side, side_image, "side")):
            if number is None:
                expect(view).not_to_have_attribute("src", re.compile("."))
            else:
                expect(view).to_have_attribute("src", re.compile(f"/other-cameras/{name}/{number}$"))
        expect(page.locator("#flash-live-cameras figcaption").first).to_have_text(side_caption)
    # The image itself arrived: the tile shows the recorded picture, at its recorded size.
    page.wait_for_function(
        "document.querySelector('#flash-live-cameras img[alt=\"wrist camera\"]').naturalWidth === 64"
    )
    page.locator("#flash-editor-workspace").screenshot(path=str(tmp_path / "rollout-other-cameras.png"))
    # Leaving for Live hides them even when the camera preview cannot start and the panel stays in place.
    page.route(
        "**/api/run/flash/editor/preview",
        lambda route: route.fulfill(
            status=409, content_type="application/json", body='{"detail": "Camera busy"}'
        ),
    )
    page.locator("#flash-editor-library-toggle").click()
    page.locator("#flash-editor-live").click()
    expect(page.locator("#flash-editor-status")).to_have_text("Camera busy")
    expect(page.locator("#flash-live-history-menu summary")).to_be_visible()
    expect(page.locator("#flash-live-playback")).to_be_hidden()
    assert page.evaluate("flashLive.frame === null && flashLive.packet === null")
    assert (
        page.locator("#flash-live-image").evaluate("c => c.getContext('2d').getImageData(0, 0, 1, 1).data[3]")
        == 0
    )
    expect(page.locator("#flash-live-cameras")).to_be_hidden()
    expect(page.locator("#flash-live-cameras-divider")).to_be_hidden()
    assert page.locator("#flash-live-cameras figure").count() == 0
    assert not errors


def test_saved_failure_keeps_output_and_rest_controls_within_view(gui_page, prepared, tmp_path):
    from tests.policies.flash.test_tracking_history import new_history, submit

    identity = "rollout-" + "d" * 32
    directory = flash_editor.EDITOR_DIR / "rollouts" / identity
    history = new_history(directory / "camera")
    submit(history, 0, 1)
    history.close()
    atomic_json(
        directory / "run.json",
        {
            "id": identity,
            "name": "Failed setup",
            "state": "failed",
            "reason": "No motor reply",
            "created_at": 1,
        },
    )
    (directory / "output.log").write_text("Robot configuration failed\n" + "traceback detail\n" * 30)
    page = gui_page
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.locator("#flash-editor-library-toggle").click()
    page.locator("#flash-editor-rollouts .flash-demo-nav").click()
    expect(page.locator("#flash-editor-terminal")).to_be_visible()
    expect(page.locator("#flash-editor-terminal")).to_contain_text("Robot configuration failed")
    expect(page.locator("#flash-editor-status")).to_contain_text("No motor reply")
    expect(page.locator("#flash-editor-rest")).to_be_visible()
    expect(page.locator("#flash-editor-stop")).to_be_hidden()
    divider = page.locator("#flash-editor-output-divider")
    divider.focus()
    divider.press("ArrowUp")
    terminal = page.locator("#flash-editor-run-log").bounding_box()
    workspace = page.locator("#flash-editor-main").bounding_box()
    assert terminal["y"] + terminal["height"] <= workspace["y"] + workspace["height"]
    assert page.locator("#flash-editor-preview-host").bounding_box()["height"] >= 120
    page.locator("#flash-editor-workspace").screenshot(path=str(tmp_path / "saved-failure-output.png"))


@pytest.mark.asyncio
async def test_surface_demo_and_plan_from_before_tracker_selection_still_apply(prepared, monkeypatch):
    dataset, _ = prepared
    inputs_path = document_path(dataset, 0).with_suffix("") / "fixture" / "input.json"
    inputs = json.loads(inputs_path.read_text())
    inputs["pipeline_version"] = 2  # The surface version on main before MoSE3.
    atomic_json(inputs_path, inputs)
    plan = await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="fixture"))
    folder = flash_editor.EDITOR_DIR / "plans" / plan["plan"]
    assert json.loads((folder / "plan.json").read_text())["pipeline_version"] == 2
    source = json.loads((folder / "source.json").read_text())
    source["setup"] = {
        k: source["setup"][k]
        for k in ("robot", "teleop", "camera", "depth_source", "pipeline_settings", "queue_actions")
    }
    atomic_json(folder / "source.json", source)

    launch = AsyncMock()
    monkeypatch.setattr(flash_tracking, "start_worker", launch)
    monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=456, returncode=None))
    await flash_editor.apply_demo(flash_editor.ApplyDemo(plan=plan["plan"]))
    assert launch.await_args.args[0].tracking_method == "surface"

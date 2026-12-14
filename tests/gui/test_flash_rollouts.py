import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lerobot.gui.api import flash_editor, flash_tracking, run
from lerobot.policies.flash.demo_document import atomic_json
from lerobot.policies.flash.rollout_recording import RunJournal


@pytest.mark.asyncio
async def test_recorder_completion_registers_demo_without_library_poll(tmp_path, monkeypatch):
    from tests.mocks.editorrobot import calibrated_profile

    monkeypatch.setattr(flash_editor, "_recording", None)
    monkeypatch.setattr(flash_editor, "_record_process", None)
    done = asyncio.Event()
    process = SimpleNamespace(returncode=None)

    async def finish():
        await done.wait()
        process.returncode = 0

    process.wait = finish
    monkeypatch.setattr(run, "_active_process", process)
    monkeypatch.setattr(run, "start_record", AsyncMock(return_value={"pid": 42}))
    recording = await flash_editor.record(
        run.RecordRequest(
            robot=calibrated_profile(tmp_path),
            teleop={"type": "scripted_bimanual_ee", "fields": {}},
            repo_id="test/auto",
            root=str(tmp_path / "dataset"),
            single_task="test",
        )
    )
    tasks = list(flash_editor._record_tasks)
    done.set()
    await asyncio.gather(*tasks)
    persisted = json.loads((flash_editor.EDITOR_DIR / "demos.json").read_text())
    assert [d["id"] for d in persisted["demos"]] == [recording["id"]]
    assert persisted["demos"][0]["name"].startswith("Demo ·")


@pytest.mark.asyncio
async def test_rollout_survives_new_worker_and_restart_with_joinable_events(tmp_path, monkeypatch):
    identity = "rollout-" + "a" * 32
    destination = flash_editor.EDITOR_DIR / "rollouts" / identity
    atomic_json(destination / "run.json", {"id": identity, "state": "complete", "created_at": 1})
    journal = RunJournal(destination)
    journal.emit("control.tick", tick={"tick": 0, "observed": {"joint": 1}})
    journal.emit("plan.published", revision=1)
    journal.close()
    monkeypatch.setattr(flash_tracking, "_check_registration_backend", AsyncMock())
    monkeypatch.setattr(run, "_ensure_no_active_process", lambda: None)
    monkeypatch.setattr(run, "_launch_subprocess", AsyncMock())
    monkeypatch.setattr(run, "_active_process", None)
    from lerobot.gui.api import robot

    monkeypatch.setattr(robot, "release_preview_cameras", lambda: None)
    monkeypatch.setattr(flash_tracking, "history_root", lambda: tmp_path / "history")
    monkeypatch.setattr(flash_tracking, "_directory", destination)
    await flash_tracking.start_worker(flash_tracking.TrackingStart(depth_source="sensor"))
    monkeypatch.setattr(flash_editor, "_execution_process", None)
    monkeypatch.setattr(flash_editor, "_execution_directory", None)
    assert (await flash_editor.rollouts())[0]["state"] == "complete"
    page = await flash_editor.rollout_events(identity, cursor=0, limit=1, kind="")
    assert page["events"][0]["tick"]["observed"] == {"joint": 1}
    next_page = await flash_editor.rollout_events(identity, cursor=page["cursor"], limit=1, kind="")
    assert next_page["events"][0]["revision"] == 1
    assert not next_page["more"]
    # A process killed mid-write leaves earlier events readable, with no fake
    # final event or silently advanced cursor over the incomplete line.
    with (destination / "events.jsonl").open("a") as stream:
        stream.write('{"kind":')
    partial = await flash_editor.rollout_events(identity, cursor=next_page["cursor"], limit=1, kind="")
    assert partial["events"] == []
    assert partial["cursor"] == next_page["cursor"]


@pytest.mark.asyncio
async def test_rollout_console_survives_memory_buffer_reset(tmp_path, monkeypatch):
    identity = "rollout-" + "b" * 32
    destination = flash_editor.EDITOR_DIR / "rollouts" / identity
    atomic_json(destination / "run.json", {"id": identity, "state": "complete", "created_at": 1})
    from lerobot.gui.api import overlays, robot

    monkeypatch.setattr(robot, "release_preview_cameras", lambda: None)
    monkeypatch.setattr(overlays, "stop_data_publisher", lambda: None)
    monkeypatch.setattr(run, "_close_obs_reader", lambda: None)
    for name, value in {
        "_active_process": None,
        "_active_command": None,
        "_active_config": None,
        "_active_phase": None,
        "_active_loop": None,
        "_last_failure": None,
        "_stream_tasks": [],
        "_output_lines": [],
    }.items():
        monkeypatch.setattr(run, name, value)
    await run._launch_subprocess(
        [
            sys.executable,
            "-c",
            "import sys; print('Camera ready'); print('Motor 7 unavailable', file=sys.stderr)",
        ],
        command="flash_live",
        config={},
        output_log=destination / "output.log",
    )
    async with asyncio.timeout(10):
        while run._active_process is not None:
            await asyncio.sleep(0.01)
    monkeypatch.setattr(run, "_output_lines", [])
    text = (await flash_editor.rollout_log(identity))["text"]
    assert "\nCamera ready\n" in text
    assert "\n[stderr] Motor 7 unavailable\n" in text
    assert text.endswith("--- Process exited with code 0 ---\n")


@pytest.mark.asyncio
async def test_old_rollout_log_reports_recorded_reason_without_fabricating_console(tmp_path):
    identity = "rollout-" + "c" * 32
    destination = flash_editor.EDITOR_DIR / "rollouts" / identity
    atomic_json(destination / "run.json", {"id": identity, "state": "failed", "created_at": 1})
    journal = RunJournal(destination)
    journal.emit("run.started", mode="robot")
    journal.emit("run.finished", state="failed", reason="Motor 7 unavailable")
    journal.close()
    text = (await flash_editor.rollout_log(identity))["text"]
    assert "Console output was not saved" in text
    assert "Motor 7 unavailable" in text


@pytest.mark.asyncio
async def test_output_write_failure_does_not_stop_draining_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "_output_lines", [])
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "for i in range(3000): print('worker line', i)",
        stdout=asyncio.subprocess.PIPE,
    )
    # A directory is unwritable as a log file, like an unavailable output disk.
    await asyncio.wait_for(run._read_stream(process.stdout, output_log=tmp_path), timeout=10)
    assert await asyncio.wait_for(process.wait(), timeout=10) == 0
    assert "worker line 2999" in run._output_lines


@pytest.mark.asyncio
async def test_rollout_serves_the_other_camera_images_it_lists_and_nothing_else(tmp_path):
    from fastapi import HTTPException

    from lerobot.policies.flash.rollout_cameras import FOLDER

    identity = "rollout-" + "e" * 32
    destination = flash_editor.EDITOR_DIR / "rollouts" / identity
    atomic_json(destination / "run.json", {"id": identity, "state": "complete", "created_at": 1})
    assert await flash_editor.rollout_other_cameras(identity) == {"cameras": []}  # a run from before this
    wrist = destination / FOLDER / "wrist"
    wrist.mkdir(parents=True)
    (wrist / "00000004.jpg").write_bytes(b"\xff\xd8 image four")
    # The recorder is still writing image 5's line, and has written no file for it yet.
    (wrist / "images.jsonl").write_text('{"image": 4, "time_s": 1.5}\n{"image": 5, "ti')
    # What a request naming ".." as its camera would reach.
    (destination / "00000004.jpg").write_bytes(b"not a camera image")
    assert await flash_editor.rollout_other_cameras(identity) == {
        "cameras": [{"name": "wrist", "images": [(4, 1.5)]}]
    }
    image = await flash_editor.rollout_other_camera_image(identity, "wrist", 4)
    assert (image.body, image.media_type) == (b"\xff\xd8 image four", "image/jpeg")
    for name, number in (("wrist", 5), ("wrist", -1), ("..", 4), ("other", 4), (".", 4)):
        with pytest.raises(HTTPException) as refused:
            await flash_editor.rollout_other_camera_image(identity, name, number)
        assert refused.value.status_code == 404


@pytest.mark.asyncio
async def test_rollout_delete_measures_storage_preserves_demo_and_keeps_warm_camera(tmp_path, monkeypatch):
    from fastapi import HTTPException

    identity = "rollout-" + "d" * 32
    directory = flash_editor.EDITOR_DIR / "rollouts" / identity
    manifest = {"id": identity, "state": "running", "created_at": 1, "warm_camera": True}
    atomic_json(directory / "run.json", manifest)
    demo = tmp_path / "original-demo"
    demo.mkdir()
    (demo / "recording").write_bytes(b"keep demo")
    (directory / "camera").mkdir()
    (directory / "camera" / "image").write_bytes(b"camera evidence")
    # Apply is still matching and has not yet attached a motor loop.
    with monkeypatch.context() as pending:
        pending.setattr(flash_editor, "_pending_rollout", identity)
        pending.setattr(flash_editor, "_execution_directory", None)
        with pytest.raises(HTTPException, match="End this robot run"):
            await flash_editor.delete_rollout(identity)
        assert directory.is_dir()
    camera = SimpleNamespace(pid=981, returncode=None)
    monkeypatch.setattr(flash_editor, "_execution_directory", directory)
    monkeypatch.setattr(flash_editor, "_execution_process", camera)
    monkeypatch.setattr(flash_editor, "_preview_process", camera)
    monkeypatch.setattr(run, "_active_process", camera)
    monkeypatch.setattr(run, "_launch_lock", asyncio.Lock())
    monkeypatch.setattr(run, "_active_command", flash_tracking.DEMO_RUN_COMMAND)
    listing = await flash_editor.rollouts()
    assert listing[0]["size_bytes"] == sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())
    with pytest.raises(HTTPException, match="End this robot run"):
        await flash_editor.delete_rollout(identity)
    atomic_json(directory / "run.json", {**manifest, "state": "complete"})
    await flash_editor.delete_rollout(identity)
    assert not directory.exists()
    assert (demo / "recording").read_bytes() == b"keep demo"
    assert (await flash_editor.execution()) == {"running": False}
    assert flash_editor._preview_process is run._active_process is camera
    assert run._active_command == flash_tracking.LIVE_COMMAND
    assert await flash_editor.rollouts() == []
    link = flash_editor.EDITOR_DIR / "rollouts" / identity
    link.symlink_to(demo, target_is_directory=True)
    with pytest.raises(HTTPException, match="Invalid rollout"):
        await flash_editor.delete_rollout(identity)
    with pytest.raises(HTTPException):
        await flash_editor.delete_rollout("../original-demo")
    assert (demo / "recording").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("active", [False, True])
async def test_reset_releases_idle_warm_camera_but_never_interrupts_execution(tmp_path, monkeypatch, active):
    from fastapi import HTTPException

    from lerobot.gui.api import robot

    folder = tmp_path / "rollout"
    atomic_json(folder / "run.json", {"state": "running" if active else "complete", "warm_camera": True})
    process = SimpleNamespace(pid=501, returncode=None)
    monkeypatch.setattr(flash_editor, "_preview_process", process)
    monkeypatch.setattr(flash_editor, "_execution_process", process)
    monkeypatch.setattr(flash_editor, "_execution_directory", folder)
    monkeypatch.setattr(run, "_active_process", process)
    monkeypatch.setattr(run, "_active_command", flash_tracking.LIVE_COMMAND)
    monkeypatch.setattr(run, "_launch_lock", asyncio.Lock())
    monkeypatch.setattr(flash_editor, "_profiles", lambda *a, **k: ({"rest_position": {"joint": 0}}, None))
    monkeypatch.setattr(robot, "release_preview_cameras", lambda: None)

    async def stop():
        process.returncode = 0
        run._active_process = None

    async def launch(*a, **k):
        run._active_process = SimpleNamespace(pid=502, returncode=None)

    stop_call, launch_call = AsyncMock(side_effect=stop), AsyncMock(side_effect=launch)
    monkeypatch.setattr(run, "stop_process", stop_call)
    monkeypatch.setattr(run, "_launch_subprocess", launch_call)
    if active:
        with pytest.raises(HTTPException, match="already running"):
            await flash_editor.return_to_rest()
        stop_call.assert_not_called()
        launch_call.assert_not_called()
    else:
        assert (await flash_editor.return_to_rest())["pid"] == 502
        stop_call.assert_awaited_once()
        launch_call.assert_awaited_once()

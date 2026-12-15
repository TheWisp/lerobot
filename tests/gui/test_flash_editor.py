"""Editor → normal recorder / dataset / player, with no physical hardware."""

import asyncio
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.gui.api import flash_editor, run
from lerobot.policies.flash.demo_document import (
    DemoDocument,
    DemoKeyframe,
    DemoObject,
    atomic_json,
    load_document,
    save_document,
)
from tests.mocks.editorrobot import calibrated_profile


@pytest.mark.asyncio
async def test_demo_preview_cannot_select_on_a_robot_run(monkeypatch):
    from unittest.mock import Mock

    process = SimpleNamespace(returncode=None, stdin=SimpleNamespace(write=Mock(), drain=AsyncMock()))
    monkeypatch.setattr(flash_editor, "_preview_process", process)
    monkeypatch.setattr(flash_editor, "_preview_request_id", None)
    monkeypatch.setattr(run, "_active_process", process)
    monkeypatch.setattr(run, "_active_command", "lerobot-flash-run-demo")
    with pytest.raises(HTTPException, match="Start the editor camera"):
        await flash_editor.preview_match(flash_editor.DemoPreviewRequest(request_id="select", demo_id="demo"))
    await flash_editor.preview_match(flash_editor.DemoPreviewRequest(request_id="clear"))
    process.stdin.write.assert_not_called()


@pytest.mark.asyncio
async def test_clearing_preview_during_reference_preparation_discards_late_selection(monkeypatch, tmp_path):
    import json
    from threading import Event
    from unittest.mock import Mock

    from lerobot.gui.api import flash_tracking
    from lerobot.policies.flash import demo_preview

    process = SimpleNamespace(returncode=None, stdin=SimpleNamespace(write=Mock(), drain=AsyncMock()))
    monkeypatch.setattr(flash_editor, "_preview_process", process)
    monkeypatch.setattr(flash_editor, "_preview_request_id", None)
    monkeypatch.setattr(run, "_active_process", process)
    monkeypatch.setattr(run, "_active_command", flash_tracking.LIVE_COMMAND)
    monkeypatch.setattr(flash_editor, "_read_library", lambda: {"demos": [{"id": "demo", "episode": 0}]})
    monkeypatch.setattr(flash_editor, "_open_demo", lambda _: object())
    monkeypatch.setattr(flash_editor, "load_document", lambda *_: (SimpleNamespace(camera="scene"), {}))
    monkeypatch.setattr(
        flash_editor,
        "_read_settings",
        lambda: flash_editor.EditorSettings(live_tracking_method="mose3", camera="scene"),
    )
    entered, release = asyncio.Event(), Event()
    loop = asyncio.get_running_loop()

    def prepare(*_):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        return {"bundle": str(tmp_path / "reference.npz"), "context": {"stage": {"name": "toy"}}}

    monkeypatch.setattr(demo_preview, "prepare_preview", prepare)
    monkeypatch.setattr(flash_editor, "_prepare_demo_plan", lambda *_, **__: {"plan": "test-plan"})
    pending = asyncio.create_task(
        flash_editor.preview_match(flash_editor.DemoPreviewRequest(request_id="old", demo_id="demo"))
    )
    try:
        await asyncio.wait_for(entered.wait(), 5)
        await flash_editor.preview_match(flash_editor.DemoPreviewRequest(request_id="clear"))
    finally:
        release.set()
    with pytest.raises(HTTPException, match="Preview selection changed"):
        await pending
    assert [json.loads(call.args[0]) for call in process.stdin.write.call_args_list] == [
        {"id": "clear", "action": "clear"}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["missing", "robot", "camera", "matrix"])
async def test_uncalibrated_demo_fails_before_hardware_launch(tmp_path, monkeypatch, fault):
    import json

    profile = calibrated_profile(tmp_path)
    if fault == "missing":
        profile["fields"].pop("geometry_path")
    elif fault == "robot":
        profile["fields"]["id"] = "different-robot"
    elif fault == "camera":
        profile["cameras"]["scene"]["index_or_path"] = 1
    else:
        path = Path(profile["fields"]["geometry_path"])
        data = json.loads(path.read_text())
        data["cameras"]["scene"]["T_base_cam"] = np.zeros((4, 4)).tolist()
        path.write_text(json.dumps(data))
    launch = AsyncMock(return_value={"pid": 42})
    monkeypatch.setattr(run, "start_record", launch)
    status = await flash_editor.robot_geometry(profile)
    assert status["ready"] is False
    with pytest.raises(HTTPException) as error:
        await flash_editor.record(
            run.RecordRequest(
                robot=profile,
                teleop={"type": "scripted_bimanual_ee", "fields": {}},
                repo_id="test/demo",
                root=str(tmp_path / "recording"),
                single_task="test",
            )
        )
    assert error.value.status_code == 400
    assert error.value.detail == status["reason"]
    launch.assert_not_called()


@pytest.fixture(autouse=True)
def child_observation_namespace(tmp_path, monkeypatch):
    """The real recorder must publish into pytest's private observation stream.

    The suite tags the parent stream at configure; a fresh child interpreter
    does not inherit that monkeypatch. Pass its name without touching the
    developer's running GUI stream (see tests/fixtures/shm_namespace.py).
    """
    from lerobot.robots.obs_stream import SHM_PREFIX

    startup = tmp_path / "child-startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(
        f"import lerobot.robots.obs_stream as stream\nstream.SHM_PREFIX = {SHM_PREFIX!r}\n"
        "import tests.mocks.editorrobot\n"
    )
    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(startup), str(root / "src"), str(root)]))


WRIST_BLUE = (0, 0, 220)


def _record_episode(root, frames=10, wrist=False, others=None, gripper=None):
    """A demo the editor can open. The wrist stream, when asked for, is flat blue so
    a test can tell its frames from the scene camera's red ones. ``others`` names more
    cameras, each with its (height, width) and flat colour. ``gripper`` gives each
    frame's gripper (command, reading), one frame each."""
    images = {"dtype": "video", "names": ["height", "width", "channels"]}
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["joint.pos", "gripper.pos"]},
        "action": {"dtype": "float32", "shape": (2,), "names": ["joint.pos", "gripper.pos"]},
        "observation.images.scene": {**images, "shape": (64, 96, 3)},
    }
    others = {"wrist": ((48, 64), WRIST_BLUE)} if wrist else (others or {})
    for name, (shape, _) in others.items():
        features[f"observation.images.{name}"] = {**images, "shape": (*shape, 3)}
    dataset = LeRobotDataset.create(
        repo_id="test/editor",
        root=root,
        fps=10,
        robot_type="virtual_bi_so107",
        use_videos=True,
        features=features,
    )
    gripper = gripper or [(1, 0)] * frames
    for frame, (command, reading) in enumerate(gripper):
        rgb = np.zeros((64, 96, 3), dtype=np.uint8)
        rgb[:, :, 0] = (20 + frame * 20) % 256
        rgb[15:30, 20:40, 1] = 200
        values = {
            "task": "move the cube",
            "observation.state": np.array([frame, reading], dtype=np.float32),
            "action": np.array([frame, command], dtype=np.float32),
            "observation.images.scene": rgb,
        }
        for name, (shape, colour) in others.items():
            values[f"observation.images.{name}"] = np.full((*shape, 3), colour, dtype=np.uint8)
        dataset.add_frame(values)
    dataset.save_episode()
    dataset.finalize()
    return LeRobotDataset("test/editor", root=dataset.root)


@pytest.fixture
def episode(tmp_path, request):
    return _record_episode(tmp_path / "demo", frames=getattr(request, "param", 10))


def test_document_survives_reopen_and_rejects_stale_edits(episode):
    document, source = load_document(episode, 0)
    document.objects = [DemoObject(id="object_1", name="cube", point=(25, 20))]
    document.keyframes = [DemoKeyframe(frame=7, reference="object_1")]
    saved = save_document(episode, 0, document)
    reopened = LeRobotDataset(episode.repo_id, root=episode.root)
    actual, actual_source = load_document(reopened, 0)
    assert actual == saved
    assert actual_source == source
    assert actual.keyframes[0].reference == actual.objects[0].id
    # The original camera and motor data remain readable through LeRobot.
    assert reopened[7]["action"].tolist() == [7.0, 1.0]
    with pytest.raises(ValueError, match="newer edit"):
        save_document(reopened, 0, document)


def test_document_bounds_and_reference_validation(episode):
    document, _ = load_document(episode, 0)
    document.objects = [DemoObject(id="object_1", name="cube", point=(96, 20))]
    with pytest.raises(ValueError, match="outside.*image"):
        save_document(episode, 0, document)
    document.objects = []
    document.keyframes = [DemoKeyframe(frame=10, reference="world")]
    with pytest.raises(ValueError, match="outside.*episode"):
        save_document(episode, 0, document)
    with pytest.raises(ValidationError, match="not selected"):
        DemoDocument(source="source", keyframes=[DemoKeyframe(frame=0, reference="object_1")])
    with pytest.raises(ValidationError):
        DemoDocument(source="source", objects=[DemoObject(id="object_1", name=str(i)) for i in range(4)])


@pytest.mark.parametrize("episode", [241], indirect=True)
def test_dense_contact_interval_saves_every_recorded_frame(episode):
    document, source = load_document(episode, 0)
    document.keyframes = [DemoKeyframe(frame=i, reference="world") for i in range(source["length"])]
    # Exercise the same JSON validation boundary as a GUI save, not an unchecked
    # assignment. Long intervals used to fail at the arbitrary 200-keyframe cap.
    saved = save_document(episode, 0, DemoDocument.model_validate_json(document.model_dump_json()))
    reopened, _ = load_document(LeRobotDataset(episode.repo_id, root=episode.root), 0)
    assert reopened == saved
    assert [key.frame for key in reopened.keyframes] == list(range(241))


def _write_arm_measurements(tmp_path, profile):
    import json

    fields = profile["fields"]
    arm = json.loads(Path(fields["geometry_path"]).read_text())
    arm["tool_point"] = {"offset_m": [0.02, -0.025, -0.017]}
    directory = tmp_path / "geometry"
    fields["geometry_path"] = str(directory)
    for side in ("left", "right"):
        identity = f"{fields['id']}_{side}"
        atomic_json(directory / f"{identity}.json", {**arm, "robot_id": identity})


@pytest.mark.asyncio
async def test_two_arm_setup_requires_both_measured_tools_before_recording(tmp_path, monkeypatch):
    import json

    profile = calibrated_profile(tmp_path, stereo=True)
    profile["type"] = "bi_so107_follower"
    assert not (await flash_editor.robot_geometry(profile))["ready"]
    _write_arm_measurements(tmp_path, profile)
    assert (await flash_editor.robot_geometry(profile))["ready"]
    right = tmp_path / "geometry" / "editor-test_right.json"
    measurement = json.loads(right.read_text())
    del measurement["tool_point"]
    atomic_json(right, measurement)
    launch = AsyncMock()
    monkeypatch.setattr(run, "start_record", launch)
    for problem in ("tool-point", "editor-test_right.json"):
        status = await flash_editor.robot_geometry(profile)
        assert not status["ready"] and problem in status["reason"]
        with pytest.raises(HTTPException) as error:
            await flash_editor.record(
                run.RecordRequest(
                    robot=profile,
                    teleop={"type": "bi_so107_leader", "fields": {}},
                    repo_id="test/demo",
                    root=str(tmp_path / "episode"),
                    single_task="move",
                )
            )
        assert error.value.detail == status["reason"]
        right.unlink(missing_ok=True)
    launch.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "robot,teleop",
    [
        (
            {"type": "so101_follower", "fields": {"port": "/dev/test"}},
            {"type": "so101_leader", "fields": {"port": "/dev/test-leader"}},
        ),
        (
            {"type": "bi_so107_follower", "fields": {"left_arm_port": "/dev/l", "right_arm_port": "/dev/r"}},
            {"type": "bi_so107_leader", "fields": {"left_arm_port": "/dev/ll", "right_arm_port": "/dev/lr"}},
        ),
        ({"type": "editor_test_robot", "fields": {}}, {"type": "scripted_bimanual_ee", "fields": {}}),
    ],
)
async def test_editor_record_reaches_real_record_config(robot, teleop, tmp_path, monkeypatch):
    from lerobot.scripts.lerobot_record import RecordConfig
    from tests.gui.test_cli_contract import _parse

    calibrated = calibrated_profile(tmp_path)
    if robot["type"] == "bi_so107_follower":
        _write_arm_measurements(tmp_path, calibrated)
    robot = {
        **robot,
        "fields": {**robot["fields"], **calibrated["fields"]},
        "cameras": calibrated["cameras"],
    }
    argv = []

    async def launch(args, **kwargs):
        argv.extend(args)

    monkeypatch.setattr(run, "_launch_subprocess", launch)
    monkeypatch.setattr(run, "_release_preview_cameras", AsyncMock())
    monkeypatch.setattr(run, "_ensure_no_active_process", lambda: None)
    monkeypatch.setattr(
        run, "_active_process", SimpleNamespace(pid=42, returncode=None, wait=AsyncMock(return_value=0))
    )
    monkeypatch.setattr(flash_editor, "_record_process", None)
    monkeypatch.setattr(flash_editor, "_recording", None)
    response = await flash_editor.record(
        run.RecordRequest(
            robot=robot,
            teleop=teleop,
            repo_id="test/demo",
            root=str(tmp_path / "recording"),
            single_task="pick cube",
            num_episodes=50,
        )
    )
    config = _parse(RecordConfig, argv)
    from lerobot.robots.config import RobotConfig
    from lerobot.teleoperators.config import TeleoperatorConfig

    # SO-100 and SO-101 are registry aliases for the same config class.
    assert type(config.robot) is RobotConfig.get_choice_class(robot["type"])
    if robot["type"] == "bi_so107_follower":
        assert config.robot.record_depth is True  # Omitted from this saved profile, required for FLASH.
    assert type(config.teleop) is TeleoperatorConfig.get_choice_class(teleop["type"])
    assert config.dataset.num_episodes == 1
    assert str(config.dataset.root) == response["root"]
    # Reload knows this process, but cannot stop a replacement process.
    assert (await flash_editor.recording())["recording"]["pid"] == 42
    monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=43, returncode=None))
    with pytest.raises(HTTPException, match="no longer"):
        await flash_editor.stop(flash_editor.StopRecording(pid=42))


def test_playback_defaults_to_keyframe_span_without_cutting_recording(gui_page, episode):
    from playwright.sync_api import expect

    document, _ = load_document(episode, 0)
    document.objects = [DemoObject(id="object_1", name="cube", point=(25, 20))]
    document.keyframes = [DemoKeyframe(frame=i, reference="object_1") for i in (2, 7)]
    save_document(episode, 0, document)
    atomic_json(
        flash_editor.EDITOR_DIR / "demos.json",
        {
            "recent": {
                "id": "fixture",
                "root": str(episode.root),
                "episode": 0,
                "created_at": 1,
                "name": "Last replay",
            },
            "demos": [],
        },
    )
    page = gui_page
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.locator("#flash-editor-library-toggle").click()
    page.locator("#flash-editor-demos button").first.click()
    page.wait_for_function("flashEditor.player?.state().lastPainted === 2")
    expect(page.locator("#flash-editor-time")).to_contain_text("Frame 2 · 10 frames")
    expect(page.locator("#flash-editor-camera")).to_have_count(0)
    expect(page.locator("#flash-editor-resolution")).to_have_text("96 × 64")
    expect(page.locator("#flash-editor-resolution")).to_be_visible()
    expect(page.locator("#flash-editor-position")).to_have_attribute("min", "2")
    expect(page.locator("#flash-editor-position")).to_have_attribute("max", "7")
    expect(page.locator("#flash-editor-full-recording")).not_to_be_checked()
    page.locator("#flash-editor-play").click()
    page.wait_for_function(
        "flashEditor.player.metrics.wraps.length >= 2 || "
        "flashEditor.player.metrics.painted.some(p=>p.frame<2 || p.frame>7)"
    )
    page.locator("#flash-editor-play").click()
    # The actual shared player's painted RGB frames stay in the span, including
    # its unmarked middle, rather than jumping between the two keyframes.
    painted = page.evaluate("flashEditor.player.metrics.painted.map(p=>p.frame)")
    assert set(painted) == set(range(2, 8))
    page.locator("#flash-editor-full-recording").check()
    page.locator("#flash-editor-position").fill("9")
    page.wait_for_function("flashEditor.player.state().lastPainted === 9")
    expect(page.locator("#flash-editor-time")).to_contain_text("Frame 9 · 10 frames")
    page.locator("#flash-editor-full-recording").uncheck()
    page.wait_for_function("flashEditor.player.state().lastPainted === 7")
    # Object selection can still return to its earlier image outside the span.
    page.get_by_role("button", name="Picked", exact=True).click()
    page.wait_for_function("flashEditor.player.state().lastPainted === 0")
    expect(page.locator("#flash-editor-full-recording")).to_be_checked()
    assert episode.episode_rows(0)[1] == 10
    assert len(load_document(episode, 0)[0].keyframes) == 2


@pytest.mark.parametrize("remove_key", [False, True], ids=["open-single-key", "delete-down-to-one"])
def test_single_keyframe_does_not_freeze_playback(gui_page, episode, tmp_path, remove_key):
    from playwright.sync_api import expect

    document, _ = load_document(episode, 0)
    document.keyframes = [DemoKeyframe(frame=i, reference="world") for i in ([2, 7] if remove_key else [2])]
    save_document(episode, 0, document)
    atomic_json(
        flash_editor.EDITOR_DIR / "demos.json",
        {
            "recent": None,
            "demos": [
                {
                    "id": "fixture",
                    "root": str(episode.root),
                    "episode": 0,
                    "created_at": 1,
                    "name": "One keyframe playback test",
                }
            ],
        },
    )
    page = gui_page
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.locator("#flash-editor-library-toggle").click()
    page.locator("#flash-editor-demos .flash-demo-nav").click()
    page.wait_for_function("flashEditor.player?.state().lastPainted === 2")
    if remove_key:
        expect(page.locator("#flash-editor-full-recording")).not_to_be_checked()
        page.get_by_role("button", name="Remove keyframe 7", exact=True).click()
        page.get_by_role("button", name="Save changes", exact=True).click()
        expect(page.locator("#flash-editor-save-state")).to_have_text("Saved")
    expect(page.locator("#flash-editor-full-recording")).to_be_checked()
    expect(page.locator("#flash-editor-full-recording")).to_be_disabled()
    expect(page.locator("#flash-editor-position")).to_have_attribute("min", "0")
    expect(page.locator("#flash-editor-position")).to_have_attribute("max", "9")
    expect(page.locator("#flash-editor-stop")).to_be_hidden()
    page.locator("#flash-editor-play").click()
    page.wait_for_function("new Set(flashEditor.player.metrics.painted.map(p=>p.frame)).size >= 4")
    page.locator("#flash-editor-play").click()
    page.locator("#flash-editor-position").fill("8")
    page.wait_for_function("flashEditor.player.state().lastPainted === 8")
    expect(page.locator("#flash-editor-time")).to_contain_text("Frame 8 · 10 frames")
    assert load_document(episode, 0)[0].keyframes == [DemoKeyframe(frame=2, reference="world")]
    assert not errors
    page.locator("#flash-editor-workspace").screenshot(path=str(tmp_path / "single-key-playback.png"))


def test_saved_keyframe_references_follow_playback_not_new_key_choice(gui_page, episode):
    from playwright.sync_api import expect

    document, _ = load_document(episode, 0)
    document.objects = [DemoObject(id="object_1", name="cube", point=(25, 20))]
    document.keyframes = [DemoKeyframe(frame=2, reference="world")] + [
        DemoKeyframe(frame=i, reference="object_1") for i in range(5, 8)
    ]
    save_document(episode, 0, document)
    atomic_json(
        flash_editor.EDITOR_DIR / "demos.json",
        {
            "recent": None,
            "demos": [
                {
                    "id": "fixture",
                    "root": str(episode.root),
                    "episode": 0,
                    "name": "References",
                    "created_at": 1,
                }
            ],
        },
    )
    page = gui_page
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.locator("#flash-editor-library-toggle").click()
    page.locator("#flash-editor-demos .flash-demo-nav").click()
    keys = page.locator("#flash-editor-keys")
    expect(keys).to_contain_text("Keyframe 2")
    expect(keys).to_contain_text("Relative to World (fixed workspace)")
    expect(keys).to_contain_text("Frames 5–7 · 3 keyframes")
    expect(keys).to_contain_text("Relative to cube")
    current = page.locator("#flash-editor-current-key")
    expect(current).to_have_text("Keyframe 2 · Relative to World (fixed workspace)")
    page.locator("#flash-editor-position").fill("6")
    expect(current).to_have_text("Keyframe 6 · Relative to cube")
    expect(keys.locator('[aria-current="true"]')).to_contain_text("Frames 5–7")
    # Choosing a reference for a future edit must not relabel a saved keyframe.
    page.locator("#flash-editor-references").get_by_role("button", name="World", exact=True).click()
    expect(current).to_have_text("Keyframe 6 · Relative to cube")
    page.locator("#flash-editor-position").fill("4")
    expect(current).to_have_text("Frame 4 · Not a keyframe")
    expect(keys.locator('[aria-current="true"]')).to_have_count(0)
    assert load_document(episode, 0)[0].keyframes == document.keyframes


@pytest.mark.parametrize("endpoint", ["editor/settings", "tracking/shared-defaults"])
def test_early_settings_click_opens_dialog_when_editor_finishes_loading(gui_page, endpoint):
    from playwright.sync_api import expect

    pending, errors = [], []
    gui_page.on("pageerror", lambda error: errors.append(str(error)))
    gui_page.get_by_role("button", name="FLASH", exact=True).click()
    url = f"**/api/run/flash/{endpoint}"
    gui_page.route(url, lambda route: pending.append(route))
    with gui_page.expect_request(url):
        gui_page.get_by_role("button", name="Demo editor", exact=True).click()

    # Keep the real response pending until after the user's only click.
    gui_page.locator("#flash-editor-settings").click()
    assert len(pending) == 1
    pending[0].continue_()
    expect(gui_page.locator("#flash-editor-settings-dialog")).to_be_visible()
    expect(gui_page.locator("#flash-editor-matcher option").first).to_be_attached()
    assert not errors


def test_editor_ui_edits_real_episode(gui_page, episode):
    from playwright.sync_api import expect

    page = gui_page
    base = page.url.split("#")[0].rstrip("/")
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    atomic_json(
        flash_editor.EDITOR_DIR / "demos.json",
        {
            "recent": {
                "id": "fixture",
                "root": str(episode.root),
                "episode": 0,
                "created_at": 1,
                "name": "Last replay",
            },
            "demos": [],
        },
    )
    # Profile availability follows the real registries, including newly added
    # robot and teleop types. The editor has no second allowlist.
    for schemas, profiles in [("schemas", "profiles"), ("teleop-schemas", "teleop-profiles")]:
        entries = page.request.get(f"{base}/api/robot/{schemas}").json()
        for entry in entries:
            response = page.request.post(
                f"{base}/api/robot/{profiles}",
                data={
                    "name": entry["type_name"],
                    "type": entry["type_name"],
                    "fields": {},
                },
            )
            assert response.ok
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.locator("#flash-editor-library-toggle").click()
    for control, schemas in [("robot", "schemas"), ("teleop", "teleop-schemas")]:
        entries = page.request.get(f"{base}/api/robot/{schemas}").json()
        expect(page.locator(f"#flash-editor-{control} option")).to_have_count(len(entries) + 1)
    page.locator("#flash-editor-settings").click()
    page.locator("#flash-editor-robot").select_option("virtual_bi_so107")
    expect(page.locator("#flash-editor-geometry")).to_contain_text("camera-to-base calibration")
    page.locator("#flash-editor-teleop").select_option("scripted_bimanual_ee")
    page.locator("#flash-editor-settings-save").click()
    page.locator("#flash-editor-demos button").first.click()
    expect(page.locator("#flash-editor-play")).to_be_enabled(timeout=30_000)
    page.wait_for_function("document.getElementById('flash-editor-image').width === 96", timeout=30_000)
    page.get_by_label("Demo object name").fill("cube")
    page.locator("#flash-editor-add-object").click()
    page.get_by_role("button", name="Pick", exact=True).click()
    page.locator("#flash-editor-image").click(position={"x": 25, "y": 20})
    page.locator("#flash-editor-references").get_by_role("button", name="cube").click()
    page.locator("#flash-editor-position").fill("7")
    page.wait_for_function("flashEditor.frame === 7")
    page.locator("#flash-editor-mark").click()
    page.locator("#flash-editor-save").click()
    expect(page.locator("#flash-editor-save-state")).to_have_text("Saved")
    saved, _ = load_document(episode, 0)
    assert saved.objects[0].point is not None
    assert saved.keyframes == [DemoKeyframe(frame=7, reference="object_1")]
    # Dense range crosses the browser -> API -> durable document boundary.
    page.locator("#flash-editor-position").fill("5")
    page.wait_for_function("flashEditor.frame === 5")
    page.locator("#flash-editor-range-start").click()
    expect(page.locator("#flash-editor-range-hint")).to_contain_text("Relative to cube")
    page.locator("#flash-editor-position").fill("4")
    page.wait_for_function("flashEditor.frame === 4")
    page.locator("#flash-editor-range-end").click()
    expect(page.locator("#flash-editor-status")).to_contain_text("at or after")
    page.locator("#flash-editor-position").fill("9")
    page.wait_for_function("flashEditor.frame === 9")
    page.locator("#flash-editor-range-end").click()
    page.locator("#flash-editor-save").click()
    expect(page.locator("#flash-editor-save-state")).to_have_text("Saved")
    saved, _ = load_document(episode, 0)
    assert saved.keyframes == [DemoKeyframe(frame=i, reference="object_1") for i in range(5, 10)]
    expect(page.locator("#flash-editor-keys > div")).to_have_count(1)
    # An overlapping interval with a different reference must not silently
    # reassign existing contact frames or partially insert new ones.
    page.locator("#flash-editor-references").get_by_role("button", name="World", exact=True).click()
    page.locator("#flash-editor-position").fill("3")
    page.wait_for_function("flashEditor.frame === 3")
    page.locator("#flash-editor-range-start").click()
    expect(page.locator("#flash-editor-range-hint")).to_contain_text("Relative to World (fixed workspace)")
    page.locator("#flash-editor-position").fill("6")
    page.wait_for_function("flashEditor.frame === 6")
    page.locator("#flash-editor-range-end").click()
    expect(page.locator("#flash-editor-status")).to_contain_text("Frame 5 uses another reference: cube")
    expect(page.locator("#flash-editor-status")).to_contain_text("This range uses World (fixed workspace)")
    # The rejected edit changes nothing, so there is nothing new to save.
    expect(page.locator("#flash-editor-save")).to_be_disabled()
    expect(page.locator("#flash-editor-save-state")).to_have_text("Saved")
    assert load_document(episode, 0)[0].keyframes == saved.keyframes
    page.locator("#flash-editor-range-cancel").click()
    for name in ["ring", "dowel"]:
        page.get_by_label("Demo object name").fill(name)
        page.locator("#flash-editor-add-object").click()
    expect(page.locator("#flash-editor-add-object")).to_be_disabled()
    expect(page.locator("#flash-editor-object-count")).to_have_text("3 / 3")
    page.locator("#flash-editor-save").click()
    expect(page.locator("#flash-editor-save-state")).to_have_text("Saved")
    assert len(load_document(episode, 0)[0].objects) == 3
    page.locator("#flash-editor-settings").click()
    page.get_by_role("button", name="Robot / cameras…", exact=True).click()
    expect(page.locator("#tab-robot")).to_be_visible()
    page.wait_for_function("currentProfile?.name === 'virtual_bi_so107'")
    page.get_by_role("button", name="Run", exact=True).first.click()
    page.get_by_role("button", name="FLASH", exact=True).click()
    expect(page.locator("#flash-editor-workspace")).to_be_visible()
    expect(page.locator("#flash-editor-objects")).to_contain_text("cube")
    expect(page.locator("#flash-editor-robot")).to_have_value("virtual_bi_so107")
    expect(page.locator("#flash-editor-status")).not_to_have_text("Buffering recording…")
    assert not errors


def test_typed_demo_name_is_an_unsaved_change(gui_page, episode):
    from playwright.sync_api import expect

    atomic_json(
        flash_editor.EDITOR_DIR / "demos.json",
        {
            "recent": None,
            "demos": [
                {
                    "id": "fixture",
                    "root": str(episode.root),
                    "episode": 0,
                    "created_at": 1,
                    "name": "Demo · 01 Jan, 00:00",
                }
            ],
        },
    )
    page = gui_page
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.locator("#flash-editor-library-toggle").click()
    page.locator("#flash-editor-demos .flash-demo-nav").click()
    expect(page.locator("#flash-editor-play")).to_be_enabled(timeout=30_000)
    name, save = page.get_by_label("Demo name", exact=True), page.locator("#flash-editor-save")
    expect(save).to_be_disabled()
    name.fill("Stack the cube")
    # Still focused, so the save-on-blur has not run: the button alone shows the pending name.
    expect(name).to_be_focused()
    expect(save).to_be_enabled()
    expect(page.locator("#flash-editor-save-state")).to_have_text("Unsaved")
    assert load_document(episode, 0)[0].revision == 0
    save.click()
    expect(page.locator("#flash-editor-save-state")).to_have_text("Saved")
    expect(save).to_be_disabled()
    expect(page.locator("#flash-editor-demos")).to_contain_text("Stack the cube")
    saved, _ = load_document(episode, 0)
    assert (saved.name, saved.revision) == ("Stack the cube", 1)


@pytest.mark.asyncio
async def test_a_demo_stores_each_of_two_wrist_cameras_with_its_own_image(tmp_path, monkeypatch):
    from lerobot.gui.api._run_core import get_run_output_tail

    monkeypatch.setattr(flash_editor, "_record_process", None)
    monkeypatch.setattr(flash_editor, "_recording", None)
    profile = calibrated_profile(tmp_path, stereo=True)
    wrists = {
        name: {"type": "opencv", "index_or_path": index, "width": 96, "height": 64, "fps": 10}
        for name, index in (("left_wrist", 1), ("right_wrist", 2))
    }
    profile["cameras"] = {**wrists, **profile["cameras"]}
    launched = await flash_editor.record(
        run.RecordRequest(
            robot=profile,
            teleop={"type": "scripted_bimanual_ee", "fields": {"id": "editor-test", "shape": "circle"}},
            repo_id="test/two-wrists",
            root=str(tmp_path / "two-wrists"),
            single_task="circle",
            fps=30,
            episode_time_s=1,
            play_sounds=False,
        )
    )
    try:
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            status = (await flash_editor.recording())["recording"]
            if not status["running"]:
                break
            await asyncio.sleep(0.1)
        else:
            pytest.fail(f"Recorder did not finish: {get_run_output_tail(40)}")
        assert status["returncode"] == 0, "\n".join(get_run_output_tail(40)["lines"])
        dataset = LeRobotDataset("test/two-wrists", root=launched["root"])
        document, source = load_document(dataset, 0)
        assert list(source["cameras"]) == [
            "observation.images.left_wrist",
            "observation.images.right_wrist",
            "observation.images.scene",
        ]
        assert document.camera == "observation.images.scene"
        assert dataset.num_frames >= 5
        for index in range(dataset.num_frames):
            row = dataset[index]
            # The virtual robot paints the left wrist 130 and the right 170: each
            # stream must hold its own camera's image.
            for name, shade in (("left_wrist", 130), ("right_wrist", 170)):
                np.testing.assert_allclose(row[f"observation.images.{name}"].numpy() * 255, shade, atol=2)
    finally:
        if (await flash_editor.recording())["recording"]["running"]:
            await flash_editor.stop(flash_editor.StopRecording(pid=launched["pid"]))


@pytest.mark.asyncio
@pytest.mark.parametrize(("stereo", "wrist"), [(False, False), (True, False), (True, True)])
async def test_editor_records_virtual_robot_through_real_writer(tmp_path, monkeypatch, stereo, wrist):
    from lerobot.gui.api._run_core import get_run_output_tail

    monkeypatch.setattr(flash_editor, "_record_process", None)
    monkeypatch.setattr(flash_editor, "_recording", None)
    launched = await flash_editor.record(
        run.RecordRequest(
            robot=calibrated_profile(tmp_path, stereo=stereo, wrist=wrist),
            teleop={"type": "scripted_bimanual_ee", "fields": {"id": "editor-test", "shape": "circle"}},
            repo_id="test/virtual-demo",
            root=str(tmp_path / "virtual-demo"),
            single_task="circle",
            fps=30,
            episode_time_s=1,
            play_sounds=False,
        )
    )
    try:
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            status = (await flash_editor.recording())["recording"]
            if not status["running"]:
                break
            await asyncio.sleep(0.1)
        else:
            pytest.fail(f"Recorder did not finish: {get_run_output_tail(40)}")
        assert status["returncode"] == 0, "\n".join(get_run_output_tail(40)["lines"])
        dataset = LeRobotDataset("test/virtual-demo", root=launched["root"])
        assert dataset.meta.total_episodes == 1
        assert dataset.meta.info.robot_geometry["robot_id"] == "editor-test"
        assert dataset.meta.info.robot_geometry["cameras"]["scene"]["T_base_cam"] == np.eye(4).tolist()
        assert dataset.num_frames >= 5
        actions = np.asarray(dataset.episode_column("action", 0))
        assert np.isfinite(actions).all()
        assert np.ptp(actions, axis=0).max() > 0.01
        if stereo:
            from lerobot.policies.flash.demo_tracking import DemoFrames

            document, source = load_document(dataset, 0)
            colour = (
                ["observation.images.wrist", "observation.images.scene"]
                if wrist
                else ["observation.images.scene"]
            )
            assert list(source["cameras"]) == colour
            # The wrist stream is listed first and has no depth: the demo must still
            # open on the camera it can be tracked with.
            assert document.camera == "observation.images.scene"
            frames = DemoFrames(dataset, 0, document)
            frames.require_depth_source("foundation_stereo")
            assert frames.stereo_geometry[2] == 0.05
            for current in frames:
                row = dataset[current.frame_id]
                sequence = row["observation.cameras.scene.frame_sequence"].item()
                value = sequence % 255
                assert np.all(current.infrared_left == value)
                assert np.all(current.infrared_right == value + 1)
                np.testing.assert_allclose(current.metric_depth(), (400 + value) * 0.001, atol=1e-7)
                # The robot's independently read RGB was 90: recording must use
                # RGB from the IR snapshot, not attach the IR pair to that image.
                np.testing.assert_allclose(current.rgb, value, atol=2)
                assert current.source_time_s == pytest.approx((sequence - 1) * 0.103, abs=1e-9)
                if wrist:
                    # The wrist stream holds the wrist camera's own image, which the
                    # virtual robot paints 130.
                    np.testing.assert_allclose(row["observation.images.wrist"].numpy() * 255, 130, atol=2)
    finally:
        if (await flash_editor.recording())["recording"]["running"]:
            await flash_editor.stop(flash_editor.StopRecording(pid=launched["pid"]))


def test_record_stop_auto_opens_episode_in_editor(gui_page, tmp_path, monkeypatch):
    from playwright.sync_api import expect

    from lerobot.utils import constants

    monkeypatch.setattr(constants, "HF_LEROBOT_HOME", tmp_path / "datasets")
    monkeypatch.setattr(flash_editor, "_record_process", None)
    monkeypatch.setattr(flash_editor, "_recording", None)
    page = gui_page
    base = page.url.split("#")[0].rstrip("/")
    for endpoint, profile in [
        ("profiles", {"name": "virtual", **calibrated_profile(tmp_path, "editor-ui")}),
        (
            "teleop-profiles",
            {"name": "script", "type": "scripted_bimanual_ee", "fields": {"id": "editor-ui"}},
        ),
    ]:
        assert page.request.post(f"{base}/api/robot/{endpoint}", data=profile).ok
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    expect(page.locator("#flash-editor-robot option")).to_have_count(2)
    page.locator("#flash-editor-camera-settings").click()
    page.locator("#flash-editor-robot").select_option("virtual")
    page.locator("#flash-editor-teleop").select_option("script")
    expect(page.locator("#flash-editor-geometry")).to_have_text("Calibrated: scene")
    page.locator("#flash-editor-settings-save").click()
    page.locator("#flash-editor-record").click()
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            state = page.request.get(f"{base}/api/run/status").json()
            if (state.get("phase") or "").startswith("recording episode"):
                break
            page.wait_for_timeout(100)
        else:
            pytest.fail(f"Recorder did not reach recording: {state}")
        expect(page.locator("#flash-editor-live-host #rerun-viewer")).to_be_visible()
        # Moving to Run restores the shared viewer; returning to FLASH keeps the
        # same process rather than reopening the robot or the camera.
        pid = page.request.get(f"{base}/api/run/status").json()["pid"]
        page.get_by_role("button", name="Run", exact=True).first.click()
        expect(page.locator("#run-main #rerun-viewer")).to_be_visible()
        page.get_by_role("button", name="FLASH", exact=True).click()
        expect(page.locator("#flash-editor-live-host #rerun-viewer")).to_be_visible()
        assert page.request.get(f"{base}/api/run/status").json()["pid"] == pid
        first_action_time = None
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            state = page.request.get(f"{base}/api/run/obs-stream/state").json()
            if state.get("action_ts"):
                first_action_time = first_action_time or state["action_ts"]
                if state["action_ts"] - first_action_time > 0.1:
                    break
            page.wait_for_timeout(100)
        else:
            from lerobot.gui.api._run_core import get_run_output_tail

            pytest.fail(
                f"No changing robot observations: {state}; {page.request.get(f'{base}/api/run/obs-stream/meta').json()}; {get_run_output_tail(20)}"
            )
        page.get_by_role("button", name="Finish recording", exact=True).click()
        try:
            expect(page.locator("#flash-editor-edit-view")).to_be_visible(timeout=30_000)
        except AssertionError:
            from lerobot.gui.api._run_core import get_run_output_tail

            pytest.fail(
                f"Editor: {page.locator('#flash-editor-status').inner_text()}\n{get_run_output_tail(30)}"
            )
        expect(page.locator("#flash-editor-status")).to_contain_text("Select up to three objects")
        library = page.request.get(f"{base}/api/run/flash/editor/library").json()
        dataset = LeRobotDataset("local/test-demo", root=library["recent"]["root"])
        assert dataset.num_frames > 0
        assert dataset.meta.total_episodes == 1
        page.get_by_label("Demo name", exact=True).fill("Circle demo")
        # Renaming already saves on blur, without a separate save click.
        page.get_by_label("Demo name", exact=True).press("Tab")
        expect(page.locator("#flash-editor-demos")).to_contain_text("Circle demo")
        expect(page.locator("#flash-editor-save")).to_be_disabled()
        page.reload()
        expect(page.locator("#flash-editor-demos")).to_contain_text("Circle demo")
        page.locator("#flash-editor-demos .flash-demo-nav").click()
        expect(page.locator("#flash-editor-edit-view")).to_be_visible()
        expect(page.locator("#flash-editor-name")).to_have_value("Circle demo")
        assert page.request.get(f"{base}/api/run/status").json()["running"] is False
        assert not errors
    finally:
        status = page.request.get(f"{base}/api/run/flash/editor/recording").json().get("recording")
        if status and status["running"]:
            page.request.post(
                f"{base}/api/run/flash/editor/stop", data={"pid": status["pid"]}, timeout=30_000
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tracking_method,rgbd_assistance", [("surface", True), ("mose3", True), ("mose3", False)]
)
async def test_saved_setup_drives_recorder_and_camera(
    tmp_path, monkeypatch, tracking_method, rgbd_assistance
):
    from lerobot.gui.api import flash_tracking, robot as robot_api

    robot = calibrated_profile(tmp_path)
    camera = {
        "type": "intelrealsense",
        "serial_number_or_name": "test-serial",
        "width": 848,
        "height": 480,
        "fps": 30,
    }
    robot["cameras"] = {"scene": camera}
    import json

    geometry_path = Path(robot["fields"]["geometry_path"])
    geometry = json.loads(geometry_path.read_text())
    geometry["cameras"]["scene"]["identity"] = {
        "type": "intelrealsense",
        "serial_number_or_name": "test-serial",
    }
    atomic_json(geometry_path, geometry)
    teleop = {"type": "scripted_bimanual_ee", "fields": {"id": "test"}}
    atomic_json(robot_api.ROBOT_PROFILES_DIR / "robot.json", robot)
    atomic_json(robot_api.TELEOP_PROFILES_DIR / "leader.json", teleop)
    settings = flash_editor.EditorSettings(
        robot="robot",
        teleop="leader",
        camera="scene",
        live_tracking_method=tracking_method,
        rgbd_assistance=rgbd_assistance,
    )
    settings.pipeline_settings["config"]["shape"]["registration"]["backend"] = "open3d_plane"
    settings.pipeline_settings["shared_matching"]["backend"] = "ufm"
    await flash_editor.save_settings(settings)
    assert await flash_editor.settings() == settings

    # Follow the profile to the same camera-worker request used by Live camera.
    started = SimpleNamespace(pid=12, returncode=None)

    async def start(req):
        assert req.serial == "test-serial"
        assert req.tracking_method == tracking_method
        assert req.rgbd_assistance == rgbd_assistance
        assert (req.width, req.height, req.fps) == (848, 480, 30)
        assert req.pipeline_settings == settings.pipeline_settings
        run._active_process = started
        return {"status": "started"}

    monkeypatch.setattr(flash_editor, "_preview_process", None)
    monkeypatch.setattr(run, "_active_process", None)
    monkeypatch.setattr(flash_tracking, "start", start)
    await flash_editor.preview()
    assert flash_editor._preview_process is started
    events = []

    async def stop():
        events.append("stop-camera")
        started.returncode = 0
        return {"status": "stopped"}

    async def record(req):
        events.append("record")
        assert req.robot == robot and req.teleop == teleop
        assert req.fps == 30
        assert req.root.startswith(str(flash_editor.EDITOR_DIR / "recordings"))
        assert req.repo_id.startswith("local/flash-demo-")
        return {"root": req.root}

    monkeypatch.setattr(run, "stop_process", stop)
    monkeypatch.setattr(flash_editor, "record", record)
    first = await flash_editor.record_current()
    second = await flash_editor.record_current()
    assert first["root"] != second["root"]
    assert events == ["stop-camera", "record", "record"]

    # Never stop a process that replaced this editor's preview.
    monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=13, returncode=None))
    await flash_editor.stop_preview()
    assert events == ["stop-camera", "record", "record"]


@pytest.mark.asyncio
async def test_last_replay_and_saved_demos_survive_new_recording_and_restart(tmp_path, monkeypatch):
    def completed(identity):
        monkeypatch.setattr(
            flash_editor, "_recording", {"id": identity, "root": str(tmp_path / identity), "created_at": 1}
        )
        monkeypatch.setattr(flash_editor, "_record_process", SimpleNamespace(returncode=0))

    completed("one")
    assert (await flash_editor.library())["recent"]["id"] == "one"
    await flash_editor.keep_demo(flash_editor.KeepDemo(id="one", name="Pick cube"))
    completed("two")
    actual = await flash_editor.library()
    assert actual["recent"]["id"] == "two"
    assert [d["id"] for d in actual["demos"]] == ["two", "one"]
    assert actual["demos"][1]["name"] == "Pick cube"
    monkeypatch.setattr(flash_editor, "_recording", None)
    monkeypatch.setattr(flash_editor, "_record_process", None)
    assert await flash_editor.library() == actual
    renamed = await flash_editor.keep_demo(flash_editor.KeepDemo(id="one", name="Place cube"))
    assert len(renamed["demos"]) == 2
    assert renamed["demos"][1]["name"] == "Place cube"


@pytest.mark.asyncio
async def test_editor_refuses_to_record_a_demo_at_another_rate(tmp_path):
    # Demo execution replays at 30 fps; a demo recorded at another rate would play at the wrong speed (#277).
    with pytest.raises(HTTPException, match="recorded at 30 fps"):
        await flash_editor.record(
            run.RecordRequest(
                robot=calibrated_profile(tmp_path),
                teleop={"type": "scripted_bimanual_ee", "fields": {"id": "editor-test"}},
                repo_id="test/demo",
                root=str(tmp_path / "recording"),
                single_task="pick cube",
                fps=10,
            )
        )


def test_settings_saved_with_a_recording_rate_still_load():
    import json

    from lerobot.policies.flash.surface_session_config import defaults

    flash_editor.EDITOR_DIR.mkdir(parents=True, exist_ok=True)
    saved = {"robot": "", "teleop": "", "camera": "", "fps": 10, "pipeline_settings": defaults()}
    (flash_editor.EDITOR_DIR / "settings.json").write_text(json.dumps({**saved, "depth_source": "sensor"}))
    assert "fps" not in flash_editor._read_settings().model_dump()


def _listed_demos(episode, *identities, recent=None):
    """Copy the fixture episode to where the editor records, once per demo, and list them."""
    import shutil

    entries = []
    for identity in identities:
        root = flash_editor.EDITOR_DIR / "recordings" / identity
        shutil.copytree(episode.root, root)
        entries.append(
            {"id": identity, "root": str(root), "episode": 0, "created_at": 1, "name": f"Demo {identity}"}
        )
    library = {"recent": next((dict(e) for e in entries if e["id"] == recent), None), "demos": entries}
    atomic_json(flash_editor.EDITOR_DIR / "demos.json", library)
    return {e["id"]: Path(e["root"]) for e in entries}


@pytest.fixture
def no_editor_jobs(monkeypatch):
    for name in (
        "_recording",
        "_record_process",
        "_tracking_job",
        "_execution_process",
        "_execution_directory",
    ):
        monkeypatch.setattr(flash_editor, name, None)


@pytest.fixture
def dataset_registry(monkeypatch):
    """The open-dataset registry a running server owns; deleting a demo closes it there."""
    from lerobot.gui.api import datasets
    from lerobot.gui.frame_cache import FrameCache
    from lerobot.gui.state import AppState

    monkeypatch.setattr(datasets, "_app_state", AppState(frame_cache=FrameCache(max_bytes=1_000_000)))


@pytest.mark.asyncio
async def test_deleting_a_demo_removes_its_recording_and_keeps_rollouts(
    episode, no_editor_jobs, dataset_registry
):
    roots = _listed_demos(episode, "doomed", "kept", recent="doomed")
    rollout = flash_editor.EDITOR_DIR / "rollouts" / f"rollout-{'0' * 32}"
    atomic_json(rollout / "run.json", {"demo_id": "doomed", "state": "complete", "created_at": 1})

    library = await flash_editor.delete_demo(flash_editor.DeleteDemo(id="doomed"))

    assert [d["id"] for d in library["demos"]] == ["kept"]
    assert not roots["doomed"].exists()
    assert (roots["kept"] / "meta" / "info.json").is_file()
    assert (rollout / "run.json").is_file()
    # The last recording must not come back on the next read of the list.
    assert library["recent"] is None
    assert await flash_editor.library() == library
    with pytest.raises(HTTPException) as error:
        await flash_editor.delete_demo(flash_editor.DeleteDemo(id="doomed"))
    assert error.value.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "job, refused",
    [
        ("recording", True),
        ("tracking it", True),
        ("running it on the robot", True),
        # Stop robot takes the lock a delete holds, so the robot moving at all refuses it.
        ("running another demo", True),
        ("returning the robot to rest", True),
        ("finished tracking it", False),
    ],
)
async def test_a_demo_in_use_is_not_deleted(
    episode, no_editor_jobs, dataset_registry, monkeypatch, job, refused
):
    roots = _listed_demos(episode, "doomed")
    running = SimpleNamespace(returncode=None)
    if job == "recording":
        # A demo is listed only once its recorder has exited, so this is another take.
        monkeypatch.setattr(
            flash_editor, "_recording", {"id": "new", "root": str(roots["doomed"].parent / "new")}
        )
        monkeypatch.setattr(flash_editor, "_record_process", running)
    elif job.endswith("tracking it"):
        process = running if job == "tracking it" else SimpleNamespace(returncode=0)
        monkeypatch.setattr(
            flash_editor, "_tracking_job", (roots["doomed"] / "flash" / "v1" / "result", process)
        )
    elif job == "returning the robot to rest":
        monkeypatch.setattr(flash_editor, "_execution_process", running)
        monkeypatch.setattr(
            flash_editor, "_execution_directory", flash_editor.EDITOR_DIR / "rest-moves" / "move"
        )
    else:
        rollout = flash_editor.EDITOR_DIR / "rollouts" / f"rollout-{'1' * 32}"
        demo = "doomed" if job == "running it on the robot" else "another"
        atomic_json(rollout / "run.json", {"demo_id": demo, "state": "running", "created_at": 1})
        monkeypatch.setattr(flash_editor, "_execution_process", running)
        monkeypatch.setattr(flash_editor, "_execution_directory", rollout)

    if refused:
        with pytest.raises(HTTPException) as error:
            await flash_editor.delete_demo(flash_editor.DeleteDemo(id="doomed"))
        assert error.value.status_code == 409
        assert (roots["doomed"] / "meta" / "info.json").is_file()
        assert [d["id"] for d in (await flash_editor.library())["demos"]] == ["doomed"]
    else:
        await flash_editor.delete_demo(flash_editor.DeleteDemo(id="doomed"))
        assert not roots["doomed"].exists()


@pytest.mark.asyncio
async def test_deleting_again_removes_what_a_failed_delete_left_behind(
    episode, no_editor_jobs, dataset_registry, monkeypatch
):
    import shutil

    roots = _listed_demos(episode, "doomed")
    remnant = roots["doomed"].parent / ".deleting-doomed"
    remove = shutil.rmtree

    def busy_once(path, ignore_errors=False, **kwargs):
        if not ignore_errors:
            raise OSError(16, "Device or resource busy", str(path))
        return remove(path, ignore_errors=ignore_errors, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", busy_once)
    with pytest.raises(HTTPException) as error:
        await flash_editor.delete_demo(flash_editor.DeleteDemo(id="doomed"))
    assert "Delete it again" in error.value.detail
    # Out of use, still listed, and its files are waiting under a hidden name.
    assert not roots["doomed"].exists() and remnant.is_dir()
    assert [d["id"] for d in (await flash_editor.library())["demos"]] == ["doomed"]

    # While the files still cannot be removed the demo stays listed: the list is the
    # only thing that still points at them.
    monkeypatch.setattr(shutil, "rmtree", lambda path, ignore_errors=False, **kwargs: None)
    with pytest.raises(HTTPException) as error:
        await flash_editor.delete_demo(flash_editor.DeleteDemo(id="doomed"))
    assert "Delete it again" in error.value.detail and remnant.is_dir()
    assert [d["id"] for d in (await flash_editor.library())["demos"]] == ["doomed"]

    monkeypatch.setattr(shutil, "rmtree", remove)
    library = await flash_editor.delete_demo(flash_editor.DeleteDemo(id="doomed"))

    assert library["demos"] == []
    assert not remnant.exists()


@pytest.mark.asyncio
async def test_a_delete_waiting_for_the_file_worker_holds_up_no_launch(
    episode, no_editor_jobs, dataset_registry
):
    import threading

    from lerobot.gui.api import datasets

    roots = _listed_demos(episode, "doomed")
    opened = LeRobotDataset("test/editor", root=roots["doomed"])
    finish_copy = threading.Event()
    # A copy running in the Data tab: the one file worker is taken.
    datasets._fileops_executor.submit(finish_copy.wait, 30)
    try:
        delete = asyncio.create_task(flash_editor.delete_demo(flash_editor.DeleteDemo(id="doomed")))
        for _ in range(500):
            if roots["doomed"].resolve() in flash_editor._deleting:
                break
            await asyncio.sleep(0.01)
        assert not delete.done() and roots["doomed"].exists()
        # Teleoperate, Record, Track and Run all start under this lock.
        assert not run._launch_lock.locked()
        # Nothing new starts on the demo that is going away.
        with pytest.raises(HTTPException, match="already being deleted"):
            await flash_editor.delete_demo(flash_editor.DeleteDemo(id="doomed"))
        with pytest.raises(HTTPException, match="being deleted"):
            await flash_editor._track_demo(
                opened, flash_editor.TrackDemo(dataset_id="doomed", episode=0, revision=1)
            )
        with pytest.raises(ValueError, match="was deleted"):
            flash_editor._open_demo({"root": str(roots["doomed"])})
    finally:
        finish_copy.set()
    library = await delete
    assert library["demos"] == [] and not roots["doomed"].exists()
    assert flash_editor._deleting == set()


@pytest.mark.asyncio
async def test_a_demo_whose_dataset_is_busy_stays_listed_and_on_disk(
    episode, no_editor_jobs, dataset_registry
):
    from lerobot.gui.api import datasets

    roots = _listed_demos(episode, "doomed")
    # What an edit being applied to it from the Data tab holds.
    async with datasets._app_state.get_lock(str(roots["doomed"])):
        with pytest.raises(HTTPException) as error:
            await flash_editor.delete_demo(flash_editor.DeleteDemo(id="doomed"))
    assert error.value.status_code == 423 and "busy" in error.value.detail
    assert (roots["doomed"] / "meta" / "info.json").is_file()
    assert [d["id"] for d in (await flash_editor.library())["demos"]] == ["doomed"]


@pytest.mark.asyncio
async def test_a_demo_outside_the_recordings_folder_is_unlisted_but_left_on_disk(
    episode, no_editor_jobs, dataset_registry
):
    entry = {"id": "elsewhere", "root": str(episode.root), "episode": 0, "created_at": 1, "name": "Elsewhere"}
    atomic_json(flash_editor.EDITOR_DIR / "demos.json", {"recent": None, "demos": [entry]})

    library = await flash_editor.delete_demo(flash_editor.DeleteDemo(id="elsewhere"))

    assert library["demos"] == []
    assert (episode.root / "meta" / "info.json").is_file()


def test_each_listed_demo_deletes_from_its_own_row(gui_page, episode, no_editor_jobs, monkeypatch):
    from playwright.sync_api import expect

    from lerobot.gui.api import datasets

    def registered(root):
        return any(Path(d.root).resolve() == root.resolve() for d in datasets._app_state.datasets.values())

    def delete(name):
        page.get_by_role("button", name=f"Delete {name}", exact=True).click()
        dialog = page.locator("dialog.app-dialog")
        expect(dialog).to_contain_text(name)
        dialog.get_by_role("button", name="Delete", exact=True).click()
        expect(page.locator("#flash-editor-status")).to_have_text(f"Deleted {name}.")

    roots = _listed_demos(episode, "doomed", "other", "kept")
    page = gui_page
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.locator("#flash-editor-library-toggle").click()
    demos = page.locator("#flash-editor-demos .flash-demo-nav")
    demos.filter(has_text="Demo doomed").click()
    page.wait_for_function("flashEditor.mode === 'demo' && flashEditor.player?.state().lastPainted >= 0")
    # A demo with one camera has nothing to show beside it.
    expect(page.locator("#flash-editor-cameras")).to_be_hidden()
    assert registered(roots["doomed"])

    # Cancelling the question deletes nothing.
    page.get_by_role("button", name="Delete Demo other", exact=True).click()
    page.locator("dialog.app-dialog").get_by_role("button", name="Cancel", exact=True).click()
    expect(page.locator("dialog.app-dialog")).to_be_hidden()
    expect(demos).to_have_count(3)
    assert (roots["other"] / "meta" / "info.json").is_file()

    # A delete the server refuses says why and leaves the demo listed.
    tracking = (roots["other"] / "flash" / "v1" / "result", SimpleNamespace(returncode=None))
    monkeypatch.setattr(flash_editor, "_tracking_job", tracking)
    page.get_by_role("button", name="Delete Demo other", exact=True).click()
    page.locator("dialog.app-dialog").get_by_role("button", name="Delete", exact=True).click()
    expect(page.locator("#flash-editor-status")).to_have_text("Cancel tracking before deleting this demo")
    expect(demos).to_have_count(3)
    assert (roots["other"] / "meta" / "info.json").is_file()
    monkeypatch.setattr(flash_editor, "_tracking_job", None)

    # Deleting another demo leaves the open one open.
    delete("Demo other")
    expect(demos).to_have_text([re.compile("^Demo doomed"), re.compile("^Demo kept")])
    expect(page.locator("#flash-editor-title")).to_have_text("Demo doomed")
    assert page.evaluate("flashEditor.player !== null")
    assert not roots["other"].exists()

    # An edit not yet saved goes with the open demo: nothing is left to save into a deleted folder.
    page.evaluate("editorChanged()")  # what every edit to the open demo calls
    expect(page.locator("#flash-editor-save")).to_be_enabled()
    delete("Demo doomed")
    expect(page.locator("#flash-editor-title")).to_have_text("Live")
    expect(demos).to_have_text([re.compile("^Demo kept")])
    assert page.evaluate("flashEditor.dirty") is False
    assert not roots["doomed"].exists()
    assert not registered(roots["doomed"])
    assert (roots["kept"] / "meta" / "info.json").is_file()
    assert errors == []


def test_delete_is_greyed_out_while_the_robot_moves(gui_page, episode, no_editor_jobs, monkeypatch):
    from playwright.sync_api import expect

    _listed_demos(episode, "kept")
    move = flash_editor.EDITOR_DIR / "rest-moves" / "move"
    move.mkdir(parents=True)
    moving = SimpleNamespace(returncode=None, pid=1)
    monkeypatch.setattr(flash_editor, "_execution_directory", move)
    monkeypatch.setattr(flash_editor, "_execution_process", moving)
    page = gui_page
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    remove = page.get_by_role("button", name="Delete Demo kept", exact=True)
    expect(remove).to_be_disabled()
    # The list is drawn again when the robot stops, not only when the demos change.
    moving.returncode = 0
    expect(remove).to_be_enabled()


def test_demo_playback_shows_the_cameras_beside_the_tracked_one(gui_page, tmp_path, no_editor_jobs):
    from playwright.sync_api import expect

    _listed_demos(_record_episode(tmp_path / "demo", wrist=True), "wrist")
    page = gui_page
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.locator("#flash-editor-library-toggle").click()
    page.locator("#flash-editor-demos .flash-demo-nav").click()
    page.wait_for_function("flashEditor.player?.state().lastPainted >= 0")

    assert page.evaluate("flashEditor.document.camera") == "observation.images.scene"
    tile = page.locator("#flash-editor-cameras canvas")
    expect(tile).to_have_count(1)
    expect(tile).to_be_visible()
    expect(page.locator("#flash-editor-cameras figcaption")).to_have_text("wrist")
    # Neither camera recorded depth, so there is nothing to show in 3D.
    expect(page.locator("#flash-editor-view-depth")).to_be_disabled()
    expect(page.locator("#flash-editor-view-depth")).to_have_attribute(
        "title", "This camera recorded no depth"
    )
    # The wrist's own frame is painted there, not a blank or a copy of the scene.
    width, height, red, _, blue, _ = page.evaluate(
        """() => {const c=document.querySelector('#flash-editor-cameras canvas');
        return [c.width,c.height,...c.getContext('2d').getImageData(c.width>>1,c.height>>1,1,1).data];}"""
    )
    assert (width, height) == (64, 48)
    assert blue > 150 and red < 80, (red, blue)
    assert errors == []


def test_two_wrist_cameras_each_play_in_a_tile_that_stays_in_view(gui_page, tmp_path, no_editor_jobs):
    from playwright.sync_api import expect

    # Taller than wide, so two of them at the column's width are higher than the stage.
    cameras = {"left_wrist": ((96, 64), (0, 0, 220)), "right_wrist": ((96, 64), (0, 200, 0))}
    _listed_demos(_record_episode(tmp_path / "demo", others=cameras), "wrists")
    page = gui_page
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.locator("#flash-editor-library-toggle").click()
    page.locator("#flash-editor-demos .flash-demo-nav").click()
    page.wait_for_function("flashEditor.mode === 'demo' && flashEditor.player?.state().lastPainted >= 0")

    expect(page.locator("#flash-editor-cameras figcaption")).to_have_text(["left_wrist", "right_wrist"])
    painted = page.evaluate(
        """() => [...document.querySelectorAll('#flash-editor-cameras canvas')].map(c =>
            [...c.getContext('2d').getImageData(c.width>>1,c.height>>1,1,1).data].slice(0,3))"""
    )
    (_, left_green, left_blue), (_, right_green, right_blue) = painted
    assert left_blue > 150 and left_green < 80, painted
    assert right_green > 130 and right_blue < 80, painted
    # Neither camera is pushed out of the column: the tiles share its height.
    column = page.locator("#flash-editor-cameras").bounding_box()
    tiles = [tile.bounding_box() for tile in page.locator(".flash-editor-camera-tile").all()]
    assert tiles[0]["y"] + tiles[0]["height"] <= tiles[1]["y"]
    assert tiles[1]["y"] + tiles[1]["height"] <= column["y"] + column["height"] + 1
    assert all(tile["height"] > 40 for tile in tiles)
    assert errors == []


def test_divider_sizes_the_other_cameras_and_is_remembered(gui_page, tmp_path, no_editor_jobs):
    import shutil

    from playwright.sync_api import expect

    roots = _listed_demos(_record_episode(tmp_path / "demo", wrist=True), "wrist")
    alone = _record_episode(tmp_path / "alone")
    shutil.copytree(alone.root, roots["wrist"].parent / "alone")
    library = flash_editor._read_library()
    library["demos"].append(
        {
            "id": "alone",
            "root": str(roots["wrist"].parent / "alone"),
            "episode": 0,
            "created_at": 2,
            "name": "Demo alone",
        }
    )
    atomic_json(flash_editor.EDITOR_DIR / "demos.json", library)
    page = gui_page
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))

    def open_demo(name):
        page.locator("#flash-editor-demos .flash-demo-nav").filter(has_text=name).click()
        page.wait_for_function(
            "name => flashEditor.mode === 'demo' && flashEditor.entry?.name === name"
            " && flashEditor.player?.state().lastPainted >= 0",
            arg=name,
        )

    def width(selector):
        return page.locator(selector).bounding_box()["width"]

    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.locator("#flash-editor-library-toggle").click()
    open_demo("Demo wrist")
    divider = page.locator("#flash-editor-cameras-divider")
    expect(divider).to_be_visible()
    cameras, main = width("#flash-editor-cameras"), width("#flash-editor-image-host")

    handle = divider.bounding_box()
    page.mouse.move(handle["x"] + handle["width"] / 2, handle["y"] + handle["height"] / 2)
    page.mouse.down()
    page.mouse.move(handle["x"] + handle["width"] / 2 - 60, handle["y"] + handle["height"] / 2, steps=4)
    page.mouse.up()
    assert width("#flash-editor-cameras") == pytest.approx(cameras + 60, abs=2)
    assert width("#flash-editor-image-host") == pytest.approx(main - 60, abs=2)
    assert float(divider.get_attribute("aria-valuenow")) == pytest.approx(cameras + 60, abs=2)

    divider.focus()
    page.keyboard.press("ArrowRight")
    assert width("#flash-editor-cameras") == pytest.approx(cameras + 40, abs=2)

    # A demo with one camera has nothing to divide; the next demo with a wrist gets the chosen width.
    open_demo("Demo alone")
    expect(divider).to_be_hidden()
    page.reload()
    page.locator("#flash-editor-library-toggle").click()
    open_demo("Demo wrist")
    expect(divider).to_be_visible()
    assert width("#flash-editor-cameras") == pytest.approx(cameras + 40, abs=2)

    # Objects are picked on the main view, so the other cameras never take more than half.
    divider.focus()
    page.keyboard.press("End")
    assert width("#flash-editor-cameras") == pytest.approx(width(".flash-editor-stage") / 2, abs=2)
    assert divider.get_attribute("aria-valuenow") == divider.get_attribute("aria-valuemax")
    page.keyboard.press("Home")
    assert width("#flash-editor-cameras") == pytest.approx(
        float(divider.get_attribute("aria-valuemin")), abs=2
    )
    assert width("#flash-editor-cameras") > 0
    assert errors == []


def test_object_arm_choice_persists_and_separates_adjacent_stages(gui_page, episode):
    from playwright.sync_api import expect

    from lerobot.datasets.io_utils import write_info
    from lerobot.policies.flash.demo_preview import demo_stages

    episode.meta.info.robot_cartesian = {"model_id": "independent-arms", "arms": {"right": {}, "left": {}}}
    write_info(episode.meta.info, episode.root)
    doc, _ = load_document(episode, 0)
    doc.objects = [DemoObject(id="object_1", name="cube")]
    save_document(episode, 0, doc)
    root = _listed_demos(episode, "two")["two"]
    page = gui_page
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.locator("#flash-editor-library-toggle").click()
    page.locator("#flash-editor-demos .flash-demo-nav").click()
    expect(page.locator("#flash-editor-play")).to_be_enabled()
    arms = page.get_by_role("group", name="Arms for new keyframes")
    expect(arms).to_be_hidden()
    page.locator("#flash-editor-references").get_by_role("button", name="cube").click()
    expect(arms.get_by_role("button", name="Both")).to_have_attribute("aria-pressed", "true")
    arms.get_by_role("button", name="Left").click()
    page.locator("#flash-editor-range-start").click()
    page.locator("#flash-editor-position").fill("2")
    page.wait_for_function("flashEditor.frame === 2")
    page.locator("#flash-editor-range-end").click()
    arms.get_by_role("button", name="Right").click()
    page.locator("#flash-editor-position").fill("3")
    page.wait_for_function("flashEditor.frame === 3")
    page.locator("#flash-editor-mark").click()
    rows = page.locator(".flash-editor-key")
    expect(rows).to_have_count(2)
    expect(rows.first.locator("select")).to_have_value("Left")
    expect(rows.last.locator("select")).to_have_value("Right")
    rows.first.locator("select").focus()
    page.evaluate("pollFlashDemo()")
    expect(rows.first.locator("select")).to_be_focused()
    rows.first.locator("select").select_option(label="Both")
    page.locator("#flash-editor-save").click()
    expect(page.locator("#flash-editor-save-state")).to_have_text("Saved")
    saved, _ = load_document(LeRobotDataset("test/editor", root=root), 0)
    assert [(s["start"], s["end"], s["arms"]) for s in demo_stages(saved)] == [
        (0, 2, ["left", "right"]),
        (3, 3, ["right"]),
    ]
    expect(page.locator("#flash-editor-current-key")).to_contain_text("cube · Right")
    rows.last.locator("select").select_option(label="Both")
    expect(rows).to_have_count(1)
    expect(rows.first).to_contain_text("Frames 0–3")


def test_record_failure_shows_camera_and_own_output(gui_page, monkeypatch, tmp_path):
    """A dropped wrist camera must not send the operator to a previous rollout's output."""
    from playwright.sync_api import expect

    page = gui_page
    profile = calibrated_profile(tmp_path)
    profile["cameras"]["right_wrist"] = {"type": "opencv", "index_or_path": "/dev/video7"}
    process = SimpleNamespace(pid=9123, returncode=1, wait=AsyncMock(return_value=1))
    monkeypatch.setattr(run, "_active_process", process)
    monkeypatch.setattr(run, "_output_lines", [])
    monkeypatch.setattr(run, "start_record", AsyncMock(return_value={"pid": process.pid}))
    monkeypatch.setattr(flash_editor, "_record_process", None)
    monkeypatch.setattr(flash_editor, "_recording", None)
    page.route(
        "**/api/run/flash/editor/execution",
        lambda route: route.fulfill(
            json={"running": False, "state": "complete", "returncode": 0, "log_url": "/old-log"}
        ),
    )
    page.route("**/old-log", lambda route: route.fulfill(json={"text": "previous simulation"}))
    response = page.request.post(
        page.url.split("#")[0].rstrip("/") + "/api/run/flash/editor/record",
        data={
            "robot": profile,
            "teleop": {"type": "scripted_bimanual_ee", "fields": {}},
            "repo_id": "test/dropout",
            "root": str(tmp_path / "dropout"),
            "single_task": "demo",
        },
    )
    assert response.ok, response.text()
    run._append_output("[stderr] RuntimeError: OpenCVCamera(/dev/video7) read thread is not running.")
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    expect(page.locator("#flash-editor-status")).to_contain_text("Right wrist camera stopped")
    expect(page.locator("#flash-editor-execution")).to_be_hidden()
    terminal = page.locator("#flash-editor-terminal")
    expect(terminal).to_be_visible()
    expect(terminal).to_contain_text("OpenCVCamera(/dev/video7)")
    expect(terminal).not_to_contain_text("previous simulation")


def test_overlapping_arm_ranges_save_and_delete_independently(gui_page, episode):
    from playwright.sync_api import expect

    from lerobot.datasets.io_utils import write_info

    episode.meta.info.robot_cartesian = {"model_id": "independent-arms", "arms": {"right": {}, "left": {}}}
    write_info(episode.meta.info, episode.root)
    doc, _ = load_document(episode, 0)
    doc.objects = [DemoObject(id="object_1", name="gamepad"), DemoObject(id="object_2", name="ring")]
    save_document(episode, 0, doc)
    root = _listed_demos(episode, "two")["two"]
    page = gui_page
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.locator("#flash-editor-library-toggle").click()
    page.locator("#flash-editor-demos .flash-demo-nav").click()
    expect(page.locator("#flash-editor-play")).to_be_enabled()
    for side, name, first, last in (("left", "gamepad", 0, 5), ("right", "ring", 1, 4)):
        page.get_by_role("button", name=f"Select {side} arm").click()
        page.locator("#flash-editor-references").get_by_role("button", name=name).click()
        page.locator("#flash-editor-position").fill(str(first))
        page.wait_for_function(f"flashEditor.frame === {first}")
        page.locator("#flash-editor-range-start").click()
        page.locator("#flash-editor-end-reference").select_option("world")
        page.locator("#flash-editor-position").fill(str(last))
        page.wait_for_function(f"flashEditor.frame === {last}")
        page.locator("#flash-editor-range-end").click()
    clips = page.locator(".flash-arm-track button")
    expect(clips).to_have_text(["gamepad → World", "ring → World"])
    expect(page.locator("#flash-editor-key-count")).to_have_text("6 frames")
    rows = page.locator(".flash-editor-key")
    rows.first.locator("select").select_option(label="Both")
    expect(rows.first.locator("select")).to_have_value("Left")
    page.locator("#flash-editor-save").click()
    expect(page.locator("#flash-editor-save-state")).to_have_text("Saved")
    saved, _ = load_document(LeRobotDataset("test/editor", root=root), 0)
    assert len(saved.keyframes) == 10
    assert all(k.end_reference == "world" for k in saved.keyframes)
    rows.first.get_by_role("button", name="Remove keyframes 0 through 5").click()
    expect(clips).to_have_text(["ring → World"])
    clips.first.click()
    dialog = page.locator("#flash-editor-range-dialog")
    expect(dialog.get_by_label("First frame")).to_have_value("1")
    dialog.get_by_label("First frame").fill("2")
    dialog.get_by_label("End reference").select_option("object_1")
    dialog.get_by_role("button", name="Update range").click()
    expect(clips).to_have_text(["ring → gamepad"])
    expect(page.get_by_role("button", name="Remove gamepad")).to_be_disabled()
    page.locator("#flash-editor-save").click()
    expect(page.locator("#flash-editor-save-state")).to_have_text("Saved")
    saved, _ = load_document(LeRobotDataset("test/editor", root=root), 0)
    assert saved.keyframes == [
        DemoKeyframe(frame=i, arms=["right"], reference="object_2", end_reference="object_1")
        for i in range(2, 5)
    ]


@pytest.mark.asyncio
async def test_a_camera_without_a_stereo_pair_saves_its_own_depth():
    """The stereo-model default is chosen before any camera is; a ZED keeps sensor depth, a RealSense the model."""
    from lerobot.gui.api import robot as robot_api

    cameras = {
        "top": {"type": "zed", "serial_number": 1, "width": 64, "height": 48},
        "scene": {"type": "intelrealsense", "serial_number_or_name": "1", "width": 64, "height": 48},
    }
    atomic_json(robot_api.ROBOT_PROFILES_DIR / "arm.json", {"type": "so107_follower", "cameras": cameras})
    for camera, kept in (("top", "sensor"), ("scene", "foundation_stereo")):
        chosen = flash_editor.EditorSettings(robot="arm", camera=camera, depth_source="foundation_stereo")
        assert (await flash_editor.save_settings(chosen)).depth_source == kept
        assert (await flash_editor.settings()).depth_source == kept

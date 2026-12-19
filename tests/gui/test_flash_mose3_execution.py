"""MoSE3 Apply crosses the editor, worker configuration and runtime tracker boundaries."""

import asyncio
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from playwright.sync_api import expect

from lerobot.gui.api import flash_editor, flash_tracking, robot as robot_api, run
from lerobot.policies.flash.demo_document import atomic_json, document_path
from lerobot.policies.flash.demo_live_worker import ExecutionLoop
from lerobot.policies.flash.mose3_execution import MoSE3RunTracker
from tests.policies.flash.test_mose3_execution import make_tracker, mose3_episode, robot  # noqa: F401


@pytest.fixture
def prepared_mose3(mose3_episode, robot, monkeypatch):  # noqa: F811
    ds, doc = mose3_episode
    profile = {
        "type": robot.robot_type,
        "fields": {"id": robot.id, "geometry_path": str(robot.config.geometry_path)},
        "cameras": {
            "camera": {
                "type": "intelrealsense",
                "serial_number_or_name": "test",
                "width": 120,
                "height": 80,
                "fps": 30,
            }
        },
        "rest_position": doc.keyframes and {"gripper.pos": 10},
    }
    atomic_json(robot_api.ROBOT_PROFILES_DIR / "test.json", profile)
    atomic_json(
        flash_editor.EDITOR_DIR / "settings.json",
        flash_editor.EditorSettings(
            robot="test",
            camera="camera",
            live_tracking_method="mose3",
            rgbd_assistance=True,
            depth_source="sensor",
        ).model_dump(),
    )
    atomic_json(
        flash_editor.EDITOR_DIR / "demos.json",
        {
            "recent": None,
            "demos": [
                {
                    "id": "mose3",
                    "root": str(ds.root),
                    "episode": 0,
                    "name": "MoSE3 stages",
                    "created_at": 1,
                }
            ],
        },
    )
    # A separate provider's output must survive preparation byte for byte.
    folder = document_path(ds, 0).with_suffix("")
    atomic_json(folder / "latest.json", {"directory": "surface-original"})
    monkeypatch.setattr(robot_api, "_make_robot_from_profile", lambda _: robot)
    monkeypatch.setattr(flash_editor, "_preview_process", None)
    monkeypatch.setattr(flash_editor, "_execution_process", None)
    monkeypatch.setattr(flash_editor, "_tracking_job", None)
    monkeypatch.setattr(run, "_active_process", None)
    monkeypatch.setattr(run, "_active_command", None)
    monkeypatch.setattr(flash_tracking, "_directory", None)
    return ds, doc


@pytest.mark.asyncio
async def test_replacing_geometry_in_place_blocks_cached_prepare_and_apply(
    prepared_mose3,
    robot,  # noqa: F811
    monkeypatch,
):
    from fastapi import HTTPException

    request = flash_editor.PrepareDemo(id="mose3")
    prepared = await flash_editor.prepare_demo(request)
    path = robot.config.geometry_path
    geometry = json.loads(path.read_text())
    geometry["cameras"]["camera"]["T_base_cam"][0][3] += 0.01
    atomic_json(path, geometry)
    monkeypatch.setattr(run, "_launch_subprocess", lambda *a, **kw: pytest.fail("unexpected launch"))
    with pytest.raises(HTTPException, match="Robot geometry differs"):
        await flash_editor.prepare_demo(request)
    with pytest.raises(HTTPException, match="Robot geometry differs"):
        await flash_editor.apply_demo(flash_editor.ApplyDemo(plan=prepared["plan"], simulate=True))


@pytest.mark.asyncio
async def test_closed_loop_requires_the_matching_prepared_motion(prepared_mose3, robot):  # noqa: F811
    from fastapi import HTTPException

    from lerobot.policies.flash.demo_document import DemoKeyframe

    ds, doc = prepared_mose3
    doc.keyframes = [DemoKeyframe(frame=i, reference="object_1") for i in range(5)]
    atomic_json(document_path(ds, 0), doc.model_dump(mode="json"))
    off = await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="mose3"))
    on = await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="mose3", closed_loop=True))
    assert off["plan"] != on["plan"]
    assert await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="mose3")) == off
    for result, enabled in [(on, True), (off, False)]:
        folder = flash_editor.EDITOR_DIR / "plans" / result["plan"]
        plan = json.loads((folder / "plan.json").read_text())
        assert plan["closed_loop"] is enabled
        # Both controller modes now carry just the author image and share recorded tracks.
        with np.load(folder / plan["stages"][0]["bundle"]) as bundle:
            assert bundle["frame_ids"].tolist() == [doc.reference_frame]
        tracker = make_tracker(plan, folder, lambda: None)
        try:
            assert set(plan["demo_poses"]) == (set(map(str, range(5))) if enabled else {"0"})
            assert len(tracker.model.calls) == (2 if enabled else 0)
        finally:
            tracker.close()
        with pytest.raises(HTTPException, match="Closed loop selection changed"):
            await flash_editor.apply_demo(
                flash_editor.ApplyDemo(plan=result["plan"], closed_loop=not enabled)
            )
    robot.connect.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("assistance", [True, False])
async def test_apply_writes_mose3_worker_config_and_stage_bundles(
    prepared_mose3,
    monkeypatch,
    robot,  # noqa: F811
    assistance,
):
    ds, _ = prepared_mose3
    setup = flash_editor._read_settings().model_copy(
        update={
            "mose3_window_images": 8,
            "retain_visible_frame": True,
            "rgbd_assistance": assistance,
            "mose3_pose_mode": "rgbd" if assistance else "model",
        }
    )
    await flash_editor.save_settings(setup)
    original = (document_path(ds, 0).with_suffix("") / "latest.json").read_bytes()
    result = await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="mose3"))
    await flash_editor.save_settings(setup.model_copy(update={"optical_flow": False}))
    assert (await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="mose3")))["plan"] == result["plan"]
    launches = []

    async def launch(args, command, config, extra_env=None, output_log=None):
        launches.append((args, command, config))
        monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=456, returncode=None))
        monkeypatch.setattr(run, "_active_command", command)

    monkeypatch.setattr(run, "_launch_lock", asyncio.Lock())
    monkeypatch.setattr(run, "_launch_subprocess", launch)
    monkeypatch.setattr(robot_api, "release_preview_cameras", lambda: None)
    applied = await flash_editor.apply_demo(flash_editor.ApplyDemo(plan=result["plan"]))
    folder = flash_editor.EDITOR_DIR / "rollouts" / applied["rollout"]
    config = json.loads((folder / "config.json").read_text())
    plan_folder = Path(config["demo_execution"]["plan_directory"])
    plan = json.loads((plan_folder / "plan.json").read_text())
    assert config["tracking_method"] == "mose3" and config["rgbd_assistance"] == assistance
    assert config["optical_flow"] is False
    assert launches[0][1] == flash_tracking.DEMO_RUN_COMMAND
    assert "lerobot.policies.flash.demo_live_worker" in launches[0][0]
    loop = None
    tracker = make_tracker(plan, plan_folder, lambda: loop.current_keyframe() if loop else None)
    loop = ExecutionLoop(plan, robot, folder, Event(), simulate=True)
    try:
        assert isinstance(tracker, MoSE3RunTracker)
        assert len(tracker.plan["stages"]) == 2
        assert tracker.graph.needs("depth") == assistance
        assert tracker.graph.needs("current_mask") == assistance
        assert tracker.window_images == config["mose3_window_images"] == 8
        assert tracker.strategy == "visible_memory" and config["retain_visible_frame"]
        assert (document_path(ds, 0).with_suffix("") / "latest.json").read_bytes() == original
    finally:
        tracker.close()
        loop.close()


def test_apply_button_uses_mose3_without_rebuilding_surface(gui_page, prepared_mose3, monkeypatch):
    launches = []

    async def launch(args, command, config, extra_env=None, output_log=None):
        launches.append((args, command, config))
        monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=456, returncode=None))
        monkeypatch.setattr(run, "_active_command", command)

    monkeypatch.setattr(run, "_launch_subprocess", launch)
    monkeypatch.setattr(robot_api, "release_preview_cameras", lambda: None)
    page = gui_page
    # Exercise Apply with a stopped camera. A preview stage would start a
    # separate worker while this test is still choosing the run settings.
    page.route("**/api/run/flash/editor/preview/stages?*", lambda route: route.fulfill(json={"stages": []}))
    requests, errors = [], []
    page.on("request", lambda request: requests.append(request.url))
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    flow = page.locator("#flash-live-tracking-controls #flash-live-flow")
    expect(flow).to_be_checked()
    flow.uncheck()
    page.wait_for_function("flashEditor.setup.optical_flow === false && !flashLive.optionsPending")
    page.locator("#flash-live-depth-assistance").select_option("native")
    expect(flow).to_be_visible()
    expect(flow).not_to_be_checked()
    page.wait_for_function("!flashLive.optionsPending")
    page.locator("#flash-editor-apply-demo").select_option("mose3")
    page.locator("#flash-editor-apply").click()
    expect(page.locator("#flash-editor-status")).to_contain_text("no robot-scale pose")
    assert not launches
    page.locator("#flash-live-depth-assistance").select_option("model")
    page.wait_for_function("!flashLive.optionsPending")
    page.locator("#flash-live-mose3-window").select_option("8")
    page.wait_for_function("!flashLive.optionsPending")
    page.locator("#flash-live-context-strategy").select_option("visible_memory")
    page.wait_for_function("flashEditor.setup.retain_visible_frame")
    page.locator("#flash-editor-apply-demo").select_option("mose3")
    page.locator("#flash-editor-apply").click()
    expect(page.locator("#flash-editor-execution")).to_have_text("Robot · starting")
    assert len(launches) == 1
    config = json.loads((flash_tracking._directory / "config.json").read_text())
    assert config["mose3_window_images"] == 8 and config["retain_visible_frame"]
    assert config["rgbd_assistance"] is False and config["depth_source"] == "sensor"
    assert config["mose3_pose_mode"] == "model"
    assert config["optical_flow"] is False
    assert not any(url.endswith("/editor/track") for url in requests)
    assert not errors
    monkeypatch.setattr(run, "_active_process", None)


@pytest.mark.asyncio
async def test_native_apply_is_rejected_before_worker_or_robot(prepared_mose3, monkeypatch):
    setup = flash_editor._read_settings().model_copy(
        update={"mose3_pose_mode": "native", "rgbd_assistance": False}
    )
    await flash_editor.save_settings(setup)
    from fastapi import HTTPException

    def forbidden(*args, **kwargs):
        pytest.fail("Native preview must not construct a robot for Apply")

    monkeypatch.setattr(robot_api, "_make_robot_from_profile", forbidden)
    with pytest.raises(HTTPException, match="no robot-scale pose"):
        await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="mose3"))
    with pytest.raises(HTTPException, match="no robot-scale pose"):
        await flash_tracking.start_worker(
            flash_tracking.TrackingStart(tracking_method="mose3", mose3_pose_mode="native"),
            command=flash_tracking.DEMO_RUN_COMMAND,
            module="lerobot.policies.flash.demo_live_worker",
            extra={"demo_execution": {"plan_directory": "unused"}},
        )


@pytest.mark.parametrize("mose3_episode", [True], indirect=True)
def test_rollout_reuses_reference_clip_and_recorded_model_window(gui_page, prepared_mose3, tmp_path):
    import re
    import shutil
    from dataclasses import replace
    from urllib.parse import parse_qs, urlparse

    from lerobot.gui.flash_live_scene import live_scene_result
    from lerobot.policies.flash.demo_tracking import DemoFrames
    from lerobot.policies.flash.mose3_input_debug import MoSE3InputDebug

    ds, doc = prepared_mose3
    from lerobot.policies.flash.demo_document import save_document

    doc.keyframes[2].reference = "object_1"
    doc = save_document(ds, 0, doc)
    prepared = gui_page.request.post(
        gui_page.url.rstrip("/") + "/api/run/flash/editor/prepare", data={"id": "mose3"}
    ).json()
    identity = "rollout-" + "a" * 32
    directory = flash_editor.EDITOR_DIR / "rollouts" / identity
    shutil.copytree(flash_editor.EDITOR_DIR / "plans" / prepared["plan"], directory)
    atomic_json(
        directory / "run.json",
        {
            "id": identity,
            "name": "Saved model window",
            "state": "complete",
            "created_at": 1,
            "demo_id": "mose3",
            "mode": "simulation",
        },
    )
    plan = json.loads((directory / "plan.json").read_text())
    # Execution advances to the later stage while perception keeps reporting its first object reference.
    (directory / "events.jsonl").write_text(
        "".join(
            json.dumps(event) + "\n"
            for event in [
                {"kind": "execution.state", "state": "moving", "keyframe": 1, "time_s": 99},
                {"kind": "execution.state", "state": "moving", "keyframe": 3, "time_s": 102},
            ]
        )
    )
    tracker = make_tracker(plan, directory, lambda: plan["keyframes"][1])
    debug = MoSE3InputDebug(directory, record=True)
    tracker.input_debug = debug
    recorded = next(iter(DemoFrames(ds, 0, doc)))
    packets, rows = {}, []
    try:
        for frame_id in range(100, 104):
            debug.last_capture = 0  # Independent deterministic calls, not a live-rate assertion.
            frame = replace(
                recorded, frame_id=frame_id, source_time_s=float(frame_id), available_time_s=float(frame_id)
            )
            result, matches, masks = tracker.step(frame)
            packets[frame_id], _ = live_scene_result(frame, tracker, result, masks, matches)
            debug.pending.result(timeout=5)
            rows.append(
                {
                    "frame": frame_id,
                    "time_s": float(frame_id),
                    "tracking_ready_time_s": float(frame_id),
                    "processed_ready_time_s": float(frame_id),
                    "objects": {"object_1": {"status": "depth_supported"}},
                }
            )
    finally:
        tracker.close()
        debug.close()
    page = gui_page
    commands, errors = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.route(
        "**/api/run/flash/tracking/control",
        lambda route: (commands.append(route.request.post_data_json), route.fulfill(json={})),
    )
    page.route(
        re.compile(r"/api/run/flash/tracking/history(?:\?.*)?$"),
        lambda route: route.fulfill(
            json={
                "recording": identity,
                "recordings": [{"id": identity, "name": "Saved model window", "frames": 4}],
                "frames": rows,
                "bytes": 0,
            }
        ),
    )
    page.route(
        "**/api/run/flash/tracking/history/scene?*",
        lambda route: route.fulfill(
            body=packets[int(parse_qs(urlparse(route.request.url).query)["frame"][0])],
            content_type="application/octet-stream",
        ),
    )
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.locator("#flash-editor-library-toggle").click()
    page.locator("#flash-editor-rollouts button").filter(has_text="Saved model window").click()
    expect(page.locator("#flash-editor-match-reference")).to_be_visible()
    expect(page.locator("#flash-editor-match-image")).to_be_visible()
    assert page.locator("#flash-editor-match-image").evaluate(
        "c=>c.width>0&&c.getContext('2d').getImageData(0,0,c.width,c.height).data.some(v=>v>0)"
    )
    assert page.locator("#flash-editor-camera-state").is_hidden()
    page.locator("#flash-editor-view-options").evaluate("el=>el.open=true")
    assert page.locator("#flash-live-pose").is_visible()
    for control in ["surface", "rejected", "groups"]:
        assert page.locator("#flash-live-" + control).is_hidden()
    page.locator("#flash-editor-view-options").evaluate("el=>el.open=false")
    # Stage clipping uses the existing player and never controls rollout playback.
    page.locator("#flash-editor-match-play").click()
    page.wait_for_function("document.querySelector('#flash-editor-match-image').width===120")
    assert page.evaluate("flashLive.frame.frame_id") == 100
    page.locator("#flash-editor-match-debug").click()
    page.locator("#flash-live-history-position").evaluate("el=>el.value=3")
    page.locator("#flash-live-history-position").dispatch_event("input")
    page.wait_for_function("document.querySelectorAll('#flash-editor-match-inputs figure').length===4")
    expect(page.locator("#flash-editor-match-inputs")).to_contain_text("#103")
    assert page.evaluate("flashEditor.match.index") == 2
    page.locator("#flash-live-history-position").evaluate(
        "el=>{el.value=0;el.dispatchEvent(new Event('input'));}"
    )
    page.wait_for_function("flashEditor.match.index===1")
    assert page.evaluate("flashLive.overlay.demo_preview.stage_index") == 1
    page.locator("#flash-editor-match-dense").click()
    expect(page.locator("#flash-editor-match-heading")).to_contain_text("All object queries")
    widget = page.locator("#flash-editor-reference-widget")
    before = widget.bounding_box()
    handle = page.locator("#flash-editor-match-drag")
    box = handle.bounding_box()
    page.mouse.move(box["x"] + 20, box["y"] + 12)
    page.mouse.down()
    page.mouse.move(box["x"] + 100, box["y"] - 40, steps=5)
    page.mouse.up()
    assert widget.bounding_box()["x"] > before["x"] + 30
    page.screenshot(path=str(tmp_path / "rollout-reference.png"))
    assert not commands, "Saved debug playback must never send controls to a live worker"
    # Delete through the real UI/API, but only this test's isolated rollout. Cancel keeps both copies.
    page.locator("#flash-editor-library-toggle").click()
    page.get_by_role("button", name="Delete rollout Saved model window", exact=True).click()
    page.get_by_role("button", name="Cancel", exact=True).click()
    assert directory.is_dir()
    page.get_by_role("button", name="Delete rollout Saved model window", exact=True).click()
    page.get_by_role("button", name="Delete", exact=True).click()
    page.wait_for_function("flashEditor.mode==='live'&&!flashEditor.busy")
    assert not directory.exists()
    assert ds.root.is_dir()
    assert page.locator("#flash-editor-reference-widget").is_hidden()
    assert not errors


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["native", "model", "rgbd"])
async def test_warm_apply_rematches_live_points_and_preserves_prepared_demo(
    prepared_mose3,
    robot,  # noqa: F811
    monkeypatch,
    tmp_path,
    mode,
):
    from dataclasses import replace
    from time import perf_counter, sleep

    from lerobot.policies.flash.appearance import Sam3MaskSource
    from lerobot.policies.flash.demo_tracking import DemoFrames
    from lerobot.policies.flash.mose3_input_debug import MoSE3InputDebug
    from lerobot.policies.flash.warm_demo import WarmDemo
    from tests.policies.flash.test_mose3_demo_preview import IdentityImageModel
    from tests.policies.flash.test_mose3_execution import MaskAdapter

    ds, doc = prepared_mose3
    settings = flash_editor._read_settings().model_copy(
        update={"mose3_pose_mode": mode, "rgbd_assistance": mode == "rgbd"}
    )
    await flash_editor.save_settings(settings)
    prepared = flash_editor._prepare_demo_plan(flash_editor.PrepareDemo(id="mose3"), allow_native=True)
    folder = flash_editor.EDITOR_DIR / "plans" / prepared["plan"]
    source = json.loads((folder / "source.json").read_text())
    plan = json.loads((folder / "plan.json").read_text())
    debug = MoSE3InputDebug(tmp_path)
    warm = WarmDemo(tmp_path, debug)
    masks = Sam3MaskSource({"object": "toy"}, camera_id="camera", adapter_factory=lambda **_: MaskAdapter())
    tracker = warm.select(folder, plan["stages"][0]["context"], masks, IdentityImageModel(), None)
    frame = replace(
        next(iter(DemoFrames(ds, 0, doc))),
        frame_id=100,
        source_time_s=perf_counter(),
        available_time_s=perf_counter(),
    )
    row, _, _ = tracker.step(frame)
    original_session = tracker.sessions["object_1"]
    original_identity = original_session.model_query.clone()
    demo_queries = original_session.queries
    original_session.context_images.append(101, original_session.live_reference_image)
    original_session.context_images.memory = original_session.recent[-1]
    assert warm.select(folder, plan["stages"][-1]["context"], masks, tracker.model, None) is tracker
    run_folder = tmp_path / "rollout"
    run_folder.mkdir()
    atomic_json(run_folder / "run.json", {"state": "running"})
    setup = {
        "prepared_directory": str(folder),
        "robot": source["profile"],
        "camera": "camera",
        "simulate": True,
        "queue_actions": 6,
    }
    try:
        if mode == "native":
            assert row["objects"]["object_1"]["pose"] is None
            with pytest.raises(ValueError, match="no robot-scale pose"):
                warm.start(run_folder, setup, settings.model_dump())
            return
        # Cross the actual Apply endpoint and serialized worker command before
        # handing the command to the persistent camera lifecycle.
        commands = []

        class Input:
            def write(self, value):
                commands.append(json.loads(value))

            async def drain(self):
                command = commands[-1]
                if command["action"] != "demo_preview":
                    return
                warm.prepare_apply(command["prepare_for"])
                assert tracker.mask_source.last_frame_id is None
                assert not original_session.recent and original_session.context_images.memory is None
                assert original_session.metric_reference is None
                assert original_session.initial_mapping is None
                assert original_session.model_query is None
                assert original_session.queries is demo_queries
                missing = replace(
                    frame,
                    frame_id=102,
                    rgb=frame.rgb * 0,
                    source_time_s=perf_counter(),
                    available_time_s=perf_counter(),
                )
                assert not tracker.step(missing)[0]["execution_ready"]
                fresh = replace(
                    frame, frame_id=103, source_time_s=perf_counter(), available_time_s=perf_counter()
                )
                result = tracker.step(fresh)[0]
                assert result["execution_ready"]
                assert result["mose3"]["input_frame_ids"] == [103]
                atomic_json(
                    tmp_path / "state.json",
                    {
                        "command_id": command["id"],
                        "warm_demo": {
                            "plan_directory": str(folder),
                            "prepared_for": warm.prepared_for,
                            "ready": True,
                        },
                    },
                )

        process = SimpleNamespace(pid=876, returncode=None, stdin=Input())
        monkeypatch.setattr(run, "_active_process", process)
        monkeypatch.setattr(run, "_active_command", flash_tracking.LIVE_COMMAND)
        monkeypatch.setattr(run, "_launch_lock", asyncio.Lock())
        monkeypatch.setattr(flash_editor, "_preview_process", process)
        monkeypatch.setattr(flash_tracking, "_directory", tmp_path)
        active_config = flash_tracking.TrackingStart(
            serial="test",
            width=120,
            height=80,
            fps=30,
            tracking_method="mose3",
            mose3_pose_mode=mode,
            rgbd_assistance=mode == "rgbd",
            depth_source="sensor",
            pipeline_settings=plan["settings"],
            **plan["tracking_options"],
        ).model_dump()
        monkeypatch.setattr(run, "_active_config", active_config)
        atomic_json(
            tmp_path / "config.json",
            {
                **active_config,
                "history_directory": str(tmp_path / "camera"),
            },
        )
        atomic_json(
            tmp_path / "state.json",
            {
                "status": "tracking",
                "warm_demo": {"plan_directory": str(folder), "ready": True},
            },
        )
        if mode in ("model", "rgbd"):
            settings = await flash_editor.save_settings(settings.model_copy(update={"optical_flow": False}))
            await flash_tracking.control(
                flash_tracking.TrackingControl(id="flow", action="optical_flow", enabled=False)
            )
            assert commands.pop()["enabled"] is False
            assert active_config["optical_flow"] is False
        applied = await flash_editor.apply_demo(flash_editor.ApplyDemo(plan=prepared["plan"], simulate=True))
        assert applied["warm_camera"] and applied["pid"] == process.pid
        assert [c["action"] for c in commands] == ["demo_preview", "apply_demo"]
        command = commands[-1]
        run_folder = Path(command["directory"])
        warm.start(run_folder, command["setup"], settings.model_dump())
        assert warm.active
        deadline = perf_counter() + 12
        i = 104
        while warm.active and perf_counter() < deadline:
            frame = replace(frame, frame_id=i, source_time_s=perf_counter(), available_time_s=perf_counter())
            row, _, _ = tracker.step(frame)
            warm.observe(frame, row)
            warm.poll()
            i += 1
            sleep(0.01)
        assert not warm.active
        assert json.loads((run_folder / "run.json").read_text())["state"] == "complete"
        assert tracker.sessions["object_1"] is original_session
        assert original_session.model_query.equal(original_identity)
        import numpy as np

        with np.load(run_folder / "mose3-identity-object_1.npz") as saved:
            assert int(saved["live_frame"]) == 103
        with pytest.raises(ValueError, match="fresh"):
            warm.start(run_folder, command["setup"], settings.model_dump())
        assert tracker.step(
            replace(frame, frame_id=i, source_time_s=perf_counter(), available_time_s=perf_counter())
        )[0]["objects"]
        robot.connect.assert_not_called()
        robot.send_action.assert_not_called()
    finally:
        warm.close()
        tracker.close()
        debug.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [False, True])
async def test_camera_exit_only_fails_a_run_that_was_still_active(tmp_path, monkeypatch, terminal):
    directory = tmp_path / "rollout"
    initial = "complete" if terminal else "running"
    atomic_json(directory / "run.json", {"state": initial, "warm_camera": True, "mode": "robot"})
    atomic_json(directory / "execution.json", {"state": "complete" if terminal else "moving"})
    original = (directory / "run.json").read_bytes()
    monkeypatch.setattr(flash_editor, "_execution_process", SimpleNamespace(pid=87, returncode=1))
    monkeypatch.setattr(flash_editor, "_execution_directory", directory)
    for _ in range(2):
        result = await flash_editor.execution()
        assert not result["running"]
        assert result["state"] == ("complete" if terminal else "failed")
    if terminal:
        assert (directory / "run.json").read_bytes() == original
    else:
        assert json.loads((directory / "run.json").read_text())["state"] == "failed"
        assert json.loads((directory / "execution.json").read_text())["state"] == "failed"


def test_open_loop_preview_fills_closed_loop_cache(prepared_mose3, tmp_path):
    from lerobot.policies.flash.appearance import Sam3MaskSource
    from lerobot.policies.flash.demo_document import DemoKeyframe, save_document
    from lerobot.policies.flash.warm_demo import WarmDemo
    from tests.policies.flash.test_mose3_demo_preview import IdentityImageModel
    from tests.policies.flash.test_mose3_execution import MaskAdapter

    ds, doc = prepared_mose3
    doc.keyframes = [DemoKeyframe(frame=i, reference="object_1") for i in range(5)]
    save_document(ds, 0, doc)
    warm = WarmDemo(tmp_path, None)
    model = IdentityImageModel()
    progress = []

    def select(closed):
        prepared = flash_editor._prepare_demo_plan(flash_editor.PrepareDemo(id="mose3", closed_loop=closed))
        folder = flash_editor.EDITOR_DIR / "plans" / prepared["plan"]
        context = json.loads((folder / "plan.json").read_text())["stages"][0]["context"]
        masks = Sam3MaskSource(
            {"object": "toy"}, camera_id="camera", adapter_factory=lambda **_: MaskAdapter()
        )
        return warm.select(folder, context, masks, model, None, progress=progress.append)

    initial = select(False)
    assert set(initial.plan["demo_poses"]) == {"0"}
    assert progress[-1].endswith("toy · 5/5 frames")
    assert model.calls
    model.calls.clear()
    feedback = select(True)
    assert len(feedback.plan["demo_poses"]) == 5
    assert not model.calls
    feedback.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", ["disconnect", "timeout", "other_owner"])
async def test_warm_apply_reserves_one_run_and_cancels_before_dispatch(
    prepared_mose3, monkeypatch, tmp_path, cancel
):
    from fastapi import HTTPException

    plan = await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="mose3"))
    request = flash_editor.ApplyDemo(plan=plan["plan"], simulate=True)
    folder = flash_editor.EDITOR_DIR / "plans" / plan["plan"]
    sent = []
    matching, resume = asyncio.Event(), asyncio.Event()

    class Channel:
        def write(self, raw):
            sent.append(json.loads(raw)["action"])

        async def drain(self):
            matching.set()
            await resume.wait()

    async def start(camera):
        monkeypatch.setattr(run, "_active_config", camera.model_dump())
        monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=11, returncode=None, stdin=Channel()))
        monkeypatch.setattr(run, "_active_command", flash_tracking.LIVE_COMMAND)
        monkeypatch.setattr(flash_tracking, "_directory", tmp_path)

    async def disconnected():
        return cancel == "disconnect" and resume.is_set()

    monkeypatch.setattr(flash_tracking, "start", start)
    monkeypatch.setattr(run, "_launch_lock", asyncio.Lock())
    monkeypatch.setattr(flash_editor, "_execution_directory", None)
    clock = SimpleNamespace(
        monotonic=lambda: 100.0 if cancel == "timeout" and resume.is_set() else 0.0,
        time=flash_editor.time.time,
    )
    monkeypatch.setattr(flash_editor, "time", clock)
    await flash_editor.preview()
    client = SimpleNamespace(is_disconnected=disconnected)
    atomic_json(tmp_path / "state.json", {"status": "loading_models", "preparing_recording": True})
    with pytest.raises(HTTPException, match="still preparing"):
        await flash_editor.apply_demo(request, client)
    assert not sent and not await flash_editor.rollouts()
    atomic_json(tmp_path / "state.json", {"status": "tracking"})
    first = asyncio.create_task(flash_editor.apply_demo(request, client))
    try:
        await asyncio.wait_for(matching.wait(), timeout=5)
        assert [r["state"] for r in await flash_editor.rollouts()] == ["running"]
        with pytest.raises(HTTPException, match="already starting"):
            await asyncio.wait_for(flash_editor.apply_demo(request), timeout=2)
        atomic_json(tmp_path / "state.json", {"warm_demo": {"plan_directory": str(folder), "ready": True}})
        if cancel == "other_owner":
            run._active_command = flash_tracking.DEMO_RUN_COMMAND
    finally:
        resume.set()
        with pytest.raises(HTTPException) as refused:
            await first
    assert refused.value.status_code == 409
    assert sent == ["demo_preview"]
    assert [r["state"] for r in await flash_editor.rollouts()] == ["failed"]
    assert flash_editor._pending_rollout is None


@pytest.mark.asyncio
async def test_recorded_mose3_works_before_marking_stages_and_supplies_apply(
    prepared_mose3,
    monkeypatch,
    robot,  # noqa: F811
):
    import gzip
    import struct

    from lerobot.overlays import adapters
    from lerobot.policies.flash import live_tracking
    from lerobot.policies.flash.demo_document import save_document
    from lerobot.policies.flash.mose3_recording import track_recording
    from tests.policies.flash.test_mose3_execution import IdentityImageModel, MaskAdapter

    ds, doc = prepared_mose3
    doc.keyframes = []
    doc.reference_frame = 1
    doc = save_document(ds, 0, doc)
    monkeypatch.setattr(flash_editor, "_dataset", lambda _: ds)
    # A completed camera recording still has metadata in the editor.
    monkeypatch.setattr(flash_editor, "_recording", {"id": "last"})
    setup = flash_editor._read_settings()
    model = IdentityImageModel()
    monkeypatch.setattr(live_tracking, "load_tracking_model", lambda *_: model)
    monkeypatch.setattr(adapters, "Sam3TrackByDetectionAdapter", lambda **_: MaskAdapter())
    recording, status = flash_editor._tracking_result(ds, 0, doc, setup)
    assert status["state"] == "none"
    job = recording.folder / "jobs" / recording.identity
    track_recording(ds, 0, doc, job, setup.pipeline_settings, "sensor", "rgbd")
    assert [n for n, _ in model.calls] == [1, 4]
    ready = await flash_editor.tracking("fixture", frame=1)
    assert ready["state"] == "complete" and ready["tracking_method"] == "mose3"
    frames = await flash_editor.display_frames("fixture", start=0, count=5, scene=False)
    rows = json.loads(gzip.decompress(frames.body))
    assert rows[0] is None and rows[1] == ready["frame_result"]
    anchors = rows[1]["objects"]["object_1"]["anchors"]
    assert anchors and all(a.get("camera_pose") for a in anchors)
    scene = await flash_editor.display_frames("fixture", start=1, count=1, scene=True)
    packet = gzip.decompress(scene.body[4:])
    size = struct.unpack("<I", packet[:4])[0]
    assert json.loads(packet[4 : 4 + size])["objects"] == rows[1]["objects"]
    from lerobot.policies.flash.demo_document import DemoKeyframe

    doc.keyframes = [DemoKeyframe(frame=i, reference="object_1") for i in range(1, 5)]
    doc = save_document(ds, 0, doc)
    saved = await flash_editor.track(
        flash_editor.TrackDemo(dataset_id="fixture", episode=0, revision=doc.revision, ensure_current=True)
    )
    assert saved["result_id"] == ready["result_id"] and saved["state"] == "complete"
    result = await flash_editor.prepare_demo(flash_editor.PrepareDemo(id="mose3"))
    folder = flash_editor.EDITOR_DIR / "plans" / result["plan"]
    plan = json.loads((folder / "plan.json").read_text())
    tracker = make_tracker(plan, folder, lambda: None)
    try:
        assert not tracker.model.calls
        assert (
            plan["demo_poses"]["1"]["object_1"]
            == recording.read(next(iter(recording.keys)))["frames"][0]["motion"]["pose"]
        )
        assert json.loads((recording.folder.parent / "latest.json").read_text()) == {
            "directory": "surface-original"
        }
        robot.connect.assert_not_called()
    finally:
        tracker.close()

"""Camera-only debugging must respect the Run owner and reject stale selections."""

import asyncio
import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from lerobot.gui.api import flash_tracking, run
from lerobot.gui.flash_pipeline_fields import pipeline_fields


@pytest.fixture(autouse=True)
def isolated_history(tmp_path, monkeypatch):
    monkeypatch.setenv("LEROBOT_FLASH_HISTORY_DIR", str(tmp_path / "history"))


@pytest.mark.parametrize("action", ["freeze", "rgbd_assistance", "retain_visible_frame", "mose3_inputs"])
def test_other_run_cannot_receive_tracker_controls(monkeypatch, action):
    monkeypatch.setattr(run, "_active_command", "record")
    monkeypatch.setattr(run, "_active_process", SimpleNamespace(returncode=None))
    with pytest.raises(HTTPException) as error:
        asyncio.run(
            flash_tracking.control(flash_tracking.TrackingControl(action=action, id="test", enabled=True))
        )
    assert error.value.status_code == 409


def test_model_input_snapshots_expire_and_require_explicit_enable(tmp_path, monkeypatch):
    import time

    monkeypatch.setattr(flash_tracking, "_directory", tmp_path)
    with pytest.raises(ValidationError):
        flash_tracking.TrackingControl(action="mose3_inputs", id="view")
    assert json.loads(asyncio.run(flash_tracking.mose3_inputs()).body) is None
    path = tmp_path / "mose3-inputs.json"
    path.write_text(json.dumps({"request_id": "view", "expires_at": time.monotonic() + 8, "images": []}))
    response = asyncio.run(flash_tracking.mose3_inputs())
    assert json.loads(response.body)["request_id"] == "view"
    assert response.headers["Cache-Control"] == "no-store"
    path.write_text(json.dumps({"request_id": "view", "expires_at": time.monotonic() - 1, "images": []}))
    assert json.loads(asyncio.run(flash_tracking.mose3_inputs()).body) is None


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("shape", "depth_tolerance_m", float("nan")),
        ("observation", "mask_margin_px", -1),
        ("motion", "grid_step_px", 0),
    ],
)
def test_invalid_configuration_fails_before_camera_launch(section, field, value):
    from lerobot.policies.flash.surface_session_config import defaults

    settings = defaults()
    settings["config"][section][field] = value
    with pytest.raises(ValidationError):
        flash_tracking.TrackingStart(pipeline_settings=settings)


def test_retired_camera_engine_is_not_a_hidden_alternative():
    with pytest.raises(ValidationError):
        flash_tracking.TrackingStart(engine="legacy")
    with pytest.raises(ValidationError):
        flash_tracking.TrackingStart(method="conditioned_fixed")
    with pytest.raises(ValidationError):
        flash_tracking.TrackingStart(fps=0)


def test_live_depth_filters_default_off_and_reject_unaligned_decimation():
    request = flash_tracking.TrackingStart()
    assert request.depth_processing == {"spatial": False, "temporal": False, "hole_filling": False}
    assert flash_tracking.TrackingStart(depth_processing={"spatial": True}).depth_processing == {
        "spatial": True
    }
    with pytest.raises(ValidationError):
        flash_tracking.TrackingStart(depth_processing={"decimation": True})
    assert flash_tracking.TrackingControl(
        action="depth_filters",
        id="one",
        depth_processing={
            "spatial": True,
            "temporal": False,
            "hole_filling": True,
        },
    ).depth_processing["hole_filling"]
    with pytest.raises(ValidationError):
        flash_tracking.TrackingControl(
            action="depth_filters", id="partial", depth_processing={"spatial": True}
        )


def test_live_depth_default_uses_installed_foundation_stereo_or_sensor(tmp_path, monkeypatch):
    model = tmp_path / "fast_foundationstereo.engine"
    monkeypatch.setenv("LEROBOT_FOUNDATION_STEREO_MODEL", str(model))
    assert flash_tracking.TrackingStart().depth_source == "sensor"
    model.write_bytes(b"installed model")
    assert flash_tracking.TrackingStart().depth_source == "foundation_stereo"
    assert flash_tracking.TrackingStart(depth_source="sensor").depth_source == "sensor"


def test_preview_image_records_the_depth_filter_state_of_its_own_frame():
    from dataclasses import replace

    from lerobot.policies.flash.live_surface_io import image_snapshot
    from tests.policies.flash.test_shared_image_tracking import frame

    measured = replace(
        frame(1),
        depth_processing={"spatial": True, "temporal": False, "hole_filling": False},
        depth_filter_revision=7,
    )
    snapshot = image_snapshot(measured)
    assert snapshot["depth_processing"] == measured.depth_processing
    assert snapshot["depth_filter_revision"] == 7


def test_snapshot_keeps_camera_and_estimate_frame_identity_separate(tmp_path, monkeypatch):
    monkeypatch.setattr(flash_tracking, "_directory", tmp_path)
    monkeypatch.setattr(run, "_active_command", None)
    (tmp_path / "preview.json").write_text(json.dumps({"frame_id": 31, "captured_s": 2.0}))
    (tmp_path / "state.json").write_text(
        json.dumps({"status": "fitted", "frame": {"frame_id": 27, "captured_s": 1.8}})
    )
    state = asyncio.run(flash_tracking.state())
    assert state["preview"]["frame_id"] == 31
    assert state["estimate"]["frame"]["frame_id"] == 27
    assert state["running"] is False


def test_camera_console_reaches_log_endpoint_after_worker_exits(tmp_path, monkeypatch):
    monkeypatch.setattr(flash_tracking, "_directory", tmp_path)
    monkeypatch.setattr(run, "_output_lines", [])
    monkeypatch.setattr(run, "_output_event", asyncio.Event())
    message = "ValueError: That image is no longer available; click the current image again"

    async def capture():
        stream = asyncio.StreamReader()
        stream.feed_data((message + "\n").encode())
        stream.feed_eof()
        await run._read_stream(stream, prefix="[stderr] ", output_log=tmp_path / "output.log")
        return await flash_tracking.camera_log()

    assert message in asyncio.run(capture())["text"]
    with (tmp_path / "output.log").open("a") as stream:
        stream.write("old output\n" * 20000 + "--- Process exited with code 0 ---\n")
    log = asyncio.run(flash_tracking.camera_log())["text"]
    assert len(log.encode()) <= 128 * 1024
    assert log.endswith("--- Process exited with code 0 ---\n")


def test_preview_depth_preserves_frame_identity_and_sensor_holes(tmp_path, monkeypatch):
    from lerobot.policies.flash.live_surface_io import preview_depth_packet, tracker_depth_layout

    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    camera_depth = np.array([[[0], [412]], [[420], [0]]], dtype=np.uint16)
    frame = SimpleNamespace(frame_id=31, depth=tracker_depth_layout(rgb, camera_depth))
    assert frame.depth.shape == (2, 2)
    np.testing.assert_array_equal(frame.depth, camera_depth[..., 0])
    with pytest.raises(ValueError, match="not aligned"):
        tracker_depth_layout(rgb, np.zeros((3, 2, 1), dtype=np.uint16))
    packet = preview_depth_packet(frame)
    assert struct.unpack_from("<I", packet)[0] == 31
    np.testing.assert_array_equal(np.frombuffer(packet, dtype="<u2", offset=4), frame.depth.ravel())
    monkeypatch.setattr(flash_tracking, "_directory", tmp_path)
    with pytest.raises(HTTPException, match="No live depth preview"):
        asyncio.run(flash_tracking.preview_depth())
    (tmp_path / "preview_depth.bin").write_bytes(packet)
    response = asyncio.run(flash_tracking.preview_depth())
    assert response.body == packet


def test_click_command_preserves_frozen_frame_identity(monkeypatch):
    class Pipe:
        def __init__(self):
            self.data = b""

        def write(self, value):
            self.data += value

        async def drain(self):
            pass

    pipe = Pipe()
    monkeypatch.setattr(run, "_active_command", "flash_surface_live")
    monkeypatch.setattr(run, "_active_process", SimpleNamespace(returncode=None, stdin=pipe))
    asyncio.run(
        flash_tracking.control(
            flash_tracking.TrackingControl(action="select", id="click", point=(12, 15), frame_id=31)
        )
    )
    sent = json.loads(pipe.data)
    assert sent["point"] == [12, 15] and sent["frame_id"] == 31


def test_new_live_inspector_launches_shared_worker_and_passes_exact_settings(tmp_path, monkeypatch):
    from lerobot.policies.flash.surface_session_config import defaults

    settings = defaults()
    settings["shared_matching"]["backend"] = "lk"
    settings["config"]["shape"]["registration"]["backend"] = "open3d_plane"
    settings["surface_experiment"]["spacing_m"] = 0.004
    captured = {}

    async def launch(args, **kwargs):
        captured.update(args=args, **kwargs)

    async def check_backend(backend):
        captured["checked_backend"] = backend

    monkeypatch.setattr(run, "_launch_lock", asyncio.Lock())
    monkeypatch.setattr(run, "_ensure_no_active_process", lambda: None)
    monkeypatch.setattr(run, "_launch_subprocess", launch)
    monkeypatch.setattr(flash_tracking, "_check_registration_backend", check_backend)
    monkeypatch.setattr("lerobot.gui.api.robot.release_preview_cameras", lambda: None)
    monkeypatch.setattr(flash_tracking, "_directory", None)
    monkeypatch.setattr(flash_tracking.tempfile, "mkdtemp", lambda **_: str(tmp_path))
    req = flash_tracking.TrackingStart(pipeline_settings=settings)
    asyncio.run(flash_tracking.start(req))
    assert captured["checked_backend"] == "open3d_plane"
    assert captured["args"][-2] == "lerobot.policies.flash.live_surface_worker"
    assert captured["output_log"] == tmp_path / "output.log"
    assert captured["config"]["pipeline_settings"] == settings
    assert "method" not in captured["config"]
    assert json.loads((tmp_path / "config.json").read_text())["pipeline_settings"] == json.loads(
        json.dumps(settings)
    )
    settings["group_experiment"] = None
    with pytest.raises(ValidationError, match="requires group"):
        flash_tracking.TrackingStart(pipeline_settings=settings)


def test_earlier_frame_pose_checks_small_gicp_before_camera_launch(tmp_path, monkeypatch):
    # The earlier frame is registered with small_gicp even when the fit uses another backend.
    from lerobot.policies.flash.surface_session_config import defaults

    checked = []

    async def check_backend(backend):
        checked.append(backend)

    async def launch(args, **kwargs):
        pass

    monkeypatch.setattr(run, "_launch_lock", asyncio.Lock())
    monkeypatch.setattr(run, "_ensure_no_active_process", lambda: None)
    monkeypatch.setattr(run, "_launch_subprocess", launch)
    monkeypatch.setattr(flash_tracking, "_check_registration_backend", check_backend)
    monkeypatch.setattr("lerobot.gui.api.robot.release_preview_cameras", lambda: None)
    monkeypatch.setattr(flash_tracking, "_directory", None)
    monkeypatch.setattr(flash_tracking.tempfile, "mkdtemp", lambda **_: str(tmp_path))
    for enabled, expected in ((False, ["visible_icp"]), (True, ["visible_icp", "small_gicp"])):
        settings = defaults()
        settings["config"]["shape"]["registration"]["backend"] = "visible_icp"
        settings["surface_experiment"]["pose_from_earlier_frame"] = enabled
        checked.clear()
        asyncio.run(flash_tracking.start(flash_tracking.TrackingStart(pipeline_settings=settings)))
        assert checked == expected


@pytest.mark.parametrize("rgbd_assistance", [True, False])
def test_mose3_camera_configuration_does_not_require_a_surface_backend(
    tmp_path, monkeypatch, rgbd_assistance
):
    from lerobot.policies.flash.surface_session_config import defaults

    captured = {}

    async def launch(args, **kwargs):
        captured.update(json.loads((tmp_path / "config.json").read_text()))
        assert kwargs["config"]["capabilities"]["scene_3d"] == rgbd_assistance

    async def check_backend(backend):
        pytest.fail("MoSE3 must not load a surface registration backend")

    monkeypatch.setattr(run, "_launch_lock", asyncio.Lock())
    monkeypatch.setattr(run, "_ensure_no_active_process", lambda: None)
    monkeypatch.setattr(run, "_launch_subprocess", launch)
    monkeypatch.setattr(flash_tracking, "_check_registration_backend", check_backend)
    monkeypatch.setattr("lerobot.gui.api.robot.release_preview_cameras", lambda: None)
    monkeypatch.setattr(flash_tracking, "_directory", None)
    monkeypatch.setattr(flash_tracking.tempfile, "mkdtemp", lambda **_: str(tmp_path))
    settings = defaults()
    settings["group_experiment"] = settings["surface_experiment"] = None
    req = flash_tracking.TrackingStart(
        tracking_method="mose3", pipeline_settings=settings, rgbd_assistance=rgbd_assistance
    )
    asyncio.run(flash_tracking.start(req))
    assert captured["tracking_method"] == "mose3"
    assert captured["capabilities"]["anchors"] and not captured["capabilities"]["groups"]
    assert captured["capabilities"]["depth"] == rgbd_assistance
    with pytest.raises(HTTPException, match="requires a prepared demo"):
        asyncio.run(flash_tracking.start_worker(req, command="flash_demo_live"))


def test_optional_registration_is_checked_in_the_worker_python_before_camera_launch(monkeypatch):
    seen = []

    class Probe:
        returncode = 1

        async def communicate(self):
            return b"", b""

    async def spawn(*args, **kwargs):
        seen.append(args)
        return Probe()

    monkeypatch.setattr(flash_tracking, "_python", lambda: "/tracking/python")
    monkeypatch.setattr(flash_tracking.asyncio, "create_subprocess_exec", spawn)
    with pytest.raises(HTTPException, match="small_gicp is unavailable"):
        asyncio.run(flash_tracking._check_registration_backend("small_gicp"))
    assert seen == [
        (
            "/tracking/python",
            "-c",
            "import importlib.util, sys; sys.exit(importlib.util.find_spec(sys.argv[1]) is None)",
            "small_gicp",
        )
    ]
    asyncio.run(flash_tracking._check_registration_backend("visible_icp"))
    assert len(seen) == 1


@pytest.mark.requires_playwright
def test_shared_live_view_picks_displayed_frame_without_freeze_and_keeps_processed_image(gui_page):
    import base64
    from dataclasses import replace

    import cv2
    import numpy as np

    from lerobot.gui.flash_live_scene import encode_rgbd_scene
    from lerobot.policies.flash.live_surface_io import image_snapshot, new_selection, seed_frame
    from lerobot.policies.flash.observations import RGBDFrame
    from lerobot.policies.flash.surface_registration import MATCHERS
    from lerobot.policies.flash.surface_session_config import defaults

    page = gui_page
    rgb = np.full((50, 100, 3), 70, np.uint8)
    _, png = cv2.imencode(".png", rgb)
    displayed = {
        "frame_id": 42,
        "width": 100,
        "height": 50,
        "image": "data:image/png;base64," + base64.b64encode(png).decode(),
    }
    state = {
        "running": True,
        "session_id": "first-camera",
        "config": {"engine": "experiment", "pipeline_settings": defaults()},
        "estimate": {"status": "preview"},
        "preview": displayed,
    }
    page.route("**/api/run/flash/tracking/state", lambda r: r.fulfill(json=state))
    page.route(
        "**/api/run/flash/tracking/shared-defaults",
        lambda r: r.fulfill(json={"settings": defaults(), "matchers": MATCHERS, "fields": pipeline_fields()}),
    )
    controls = []
    selections = []
    restarted_frame = None

    def control(route):
        request = flash_tracking.TrackingControl(**route.request.post_data_json)
        controls.append(request.model_dump(exclude_none=True))
        if restarted_frame is not None:
            selected = seed_frame(request.model_dump(), restarted_frame, restarted_frame)
            assert selected is restarted_frame
        source, _ = new_selection(
            SimpleNamespace(set_control=lambda _: None, reset=lambda: None),
            request.prompt.strip() or "selected object",
            request.point,
            0,
        )
        selections.append(source)
        route.fulfill(json={"id": "ok"})

    page.route("**/api/run/flash/tracking/control", control)
    page.evaluate("async () => {switchTab('run'); await runTabInit(); await selectWorkflow('flash');}")
    page.locator("#flash-source-editor").click()
    page.wait_for_function("flashLive.frame?.frame_id === 42")
    assert page.locator("#flash-live-method").count() == 0
    # A delayed experiment-list response must not replace the live view.
    page.route(
        "**/api/run/flash/experiments",
        lambda r: r.fulfill(json=[{"id": "later", "name": "Later", "experiment": "test"}]),
    )
    page.evaluate("async () => {flashExperiments.selected = null; await loadFlashExperiments();}")
    assert page.locator("#flash-live-panel").is_visible()
    assert page.evaluate("flashLive.visible")
    page.locator("#flash-live-pick").click()
    assert page.locator("#flash-live-image").evaluate("e => getComputedStyle(e).cursor") == "crosshair"
    with page.expect_response("**/api/run/flash/tracking/control"):
        page.locator("#flash-live-image").click()
    assert controls[-1]["frame_id"] == 42
    assert controls[-1]["point"] == pytest.approx([50, 25], abs=1)
    assert page.locator("#flash-live-pick").get_attribute("aria-pressed") != "true"
    page.locator("#flash-live-name").fill("red object")
    with page.expect_response("**/api/run/flash/tracking/control"):
        page.get_by_role("button", name="Track by name", exact=True).click()
    assert controls[-1]["prompt"] == "red object" and "point" not in controls[-1]
    assert selections[-1].prompts == {"object": "red object"}
    # A later click selects its own instance, even while the text field still
    # contains the previous text prompt. Exercise the worker's real consumer.
    for _ in range(2):
        page.locator("#flash-live-pick").click()
        with page.expect_response("**/api/run/flash/tracking/control"):
            page.locator("#flash-live-image").click()
        assert controls[-1]["prompt"] == ""
        assert controls[-1]["frame_id"] == 42
        assert selections[-1].prompts == {"object": "selected object"}
        assert selections[-1].seed_points_by_role["object"] == pytest.approx([50, 25], abs=1)
    assert page.locator("#flash-live-name").input_value() == "red object"
    frame = RGBDFrame(
        43,
        rgb,
        np.full((50, 100), 1000, np.uint16),
        np.array([[100, 0, 50], [0, 100, 25], [0, 0, 1]]),
        0.001,
        np.eye(4),
        1.0,
        1.0,
        "test",
    )
    packet = encode_rgbd_scene(
        frame,
        {
            "frame": 43,
            "time_s": 1.0,
            "method": "group_growing",
            "objects": {
                "block": {
                    "name": "block",
                    "status": "lost",
                    "reason": "Fit protrudes into measured empty space",
                    "pose": None,
                    "surface": [],
                    "axis_points": [],
                    "contours": [],
                    "group_tracks": {"group_id": 7},
                }
            },
            "scene_group_tracks": [
                {
                    "id": 7,
                    "ids": [1, 3],
                    "pixels": [[25, 25], [35, 25]],
                    "links": [[0, 1]],
                    "camera_xyz": [[0, 0, 1], [0.01, 0, 1]],
                },
                {
                    "id": 9,
                    "ids": [2],
                    "pixels": [[75, 25]],
                    "links": [],
                    "predicted_links": [[0, 1]],
                    "camera_xyz": [[0.1, 0, 1]],
                    "predicted_pixels": [[80, 25]],
                    "predicted_camera_xyz": [[0.15, 0, 1]],
                },
            ],
        },
    )
    page.route(
        "**/api/run/flash/tracking/scene",
        lambda r: r.fulfill(body=packet, content_type="application/octet-stream"),
    )
    state["estimate"] = {"status": "tracking", "frame_id": 43}
    # `processed` is set when the scene arrives, before its image is decoded; wait for the image on screen.
    page.wait_for_function("flashLive.processed === 43 && flashLive.frame?.frame_id === 43")
    assert page.evaluate("flashLive.frame.frame_id") == 43
    assert page.evaluate("flashLive.packet.frame") == 43
    page.locator("#flash-editor-view-options > summary").click()
    assert page.locator("#flash-live-group-count").inner_text() == "2 groups · 1 shown"
    # Measured group wireframe is drawn without point marks.
    assert page.evaluate(
        "Array.from(document.getElementById('flash-live-image').getContext('2d').getImageData(25,25,1,1).data)"
    ) != [70, 70, 70, 255]
    page.locator('#flash-live-groups button[data-mode="all"]').click()
    assert page.locator("#flash-live-group-count").inner_text() == "2 groups · 2 shown"
    page.locator("#flash-editor-view-options > summary").click()
    assert page.evaluate(
        "Array.from(document.getElementById('flash-live-image').getContext('2d').getImageData(78,25,1,1).data)"
    ) != [70, 70, 70, 255]  # The hidden member stays in its faint wireframe.
    assert page.evaluate(
        "Array.from(document.getElementById('flash-live-image').getContext('2d').getImageData(78,23,1,1).data)"
    ) == [70, 70, 70, 255]  # No standalone square point marker.
    assert (
        "block: lost — Fit protrudes into measured empty space"
        in page.locator("#flash-live-objects").text_content()
    )
    # The visible image must be the processed packet's pixels despite preview 99.
    assert page.evaluate(
        "Array.from(document.getElementById('flash-live-image').getContext('2d').getImageData(20,20,1,1).data)"
    ) == [70, 70, 70, 255]
    page.locator('#flash-live-view-mode button[data-mode="3d"]').click()
    page.wait_for_function("flashLive.viewer !== null")
    assert page.locator("#flash-live-scene").is_visible()
    page.locator("#flash-editor-view-options").evaluate("e=>e.open=true")
    assert page.locator("#flash-live-camera-view").is_visible()
    page.locator("#flash-editor-view-options").evaluate("e=>e.open=false")
    page.locator('#flash-live-view-mode button[data-mode="2d"]').click()
    assert page.locator("#flash-live-image").is_visible()
    assert not page.locator("#flash-live-camera-view").is_visible()
    state["preview"] = {**displayed, "frame_id": 99}
    state["estimate"] = {"status": "error", "message": "small_gicp is unavailable"}
    # The editor keeps the camera moving on errors and clears the stale fit.
    page.wait_for_function("flashLive.packet === null && flashLive.frame?.frame_id === 99")
    assert page.evaluate("flashLive.overlay === null && flashLive.streamMode === 'processed'")
    page.locator("#flash-editor-view-options").evaluate("e=>e.open=true")
    page.locator('#flash-live-stream-mode button[data-mode="raw"]').click()
    page.locator("#flash-editor-view-options").evaluate("e=>e.open=false")
    page.wait_for_function("flashLive.packet === null && flashLive.frame?.frame_id === 99")
    assert "small_gicp is unavailable" in page.locator("#flash-live-status").text_content()

    # A restarted camera has smaller IDs. Its actual pixels must replace the
    # old image and the click must reach the worker with the new frame identity.
    restarted_frame = replace(frame, frame_id=2, rgb=np.full_like(rgb, [20, 180, 30]))
    state.update(
        session_id="second-camera", estimate={"status": "preview"}, preview=image_snapshot(restarted_frame)
    )
    page.wait_for_function("flashLive.frame?.frame_id === 2 && flashLive.sessionId === 'second-camera'")
    assert page.evaluate(
        "flashLive.packet === null && flashLive.overlay === null && flashLive.viewer === null"
    )
    assert page.locator("#flash-live-image").evaluate(
        "c=>Array.from(c.getContext('2d').getImageData(20,20,1,1).data)"
    ) == pytest.approx([20, 180, 30, 255], abs=3)
    page.locator("#flash-editor-view-options > summary").click()
    page.locator('#flash-live-stream-mode button[data-mode="processed"]').click()
    page.locator("#flash-editor-view-options > summary").click()
    page.wait_for_function("flashLive.frame?.frame_id === 2")
    page.locator("#flash-live-pick").click()
    page.locator("#flash-live-image").click()
    assert controls[-1]["frame_id"] == 2
    state["preview"] = image_snapshot(replace(restarted_frame, frame_id=3))
    page.wait_for_function("flashLive.frame?.frame_id === 3")


@pytest.mark.requires_playwright
def test_flash_camera_lives_only_in_demo_editor(gui_page):
    from playwright.sync_api import expect

    page = gui_page
    page.route("**/api/run/flash/experiments", lambda r: r.fulfill(json=[]))
    page.locator('.tab[data-tab="flash"]').click()
    expect(page.locator(".flash-source-tabs button")).to_have_text(["Video examples", "Demo editor"])
    expect(page.locator("#flash-examples-workspace")).to_be_visible()
    expect(page.locator("#flash-experiment-sidebar")).to_be_visible()
    expect(page.locator("#flash-experiment-view")).to_be_visible()
    expect(
        page.locator("#flash-live-workspace, #flash-live-sidebar, #flash-live-settings-dialog")
    ).to_have_count(0)
    expect(page.locator(".workflow-btn[data-workflow=flash]")).to_have_count(0)
    expect(page.locator("#run-launch-btn")).to_be_hidden()
    page.locator("#flash-source-editor").click()
    expect(page.locator("#flash-editor-preview-host #flash-live-panel")).to_be_visible()
    expect(page.locator("#flash-experiment-sidebar")).to_be_hidden()
    expect(page.locator("#flash-editor-start")).to_be_visible()
    expect(page.locator("#flash-live-history-menu summary")).to_be_visible()
    expect(page.locator(".flash-live-recording-panel")).to_be_hidden()
    assert page.locator("#flash-live-matching").evaluate("e => !!e.closest('#flash-live-tracking-controls')")
    page.locator("#flash-source-examples").click()
    expect(page.locator("#flash-experiment-sidebar")).to_be_visible()
    expect(page.locator("#flash-live-panel")).to_be_hidden()
    page.locator('.tab[data-tab="run"]').click()
    page.evaluate("window.location.hash = '#/run/flash'")
    expect(page.locator("#flash-examples-workspace")).to_be_visible()


@pytest.mark.requires_playwright
def test_old_camera_bookmark_opens_editor_without_starting_or_stopping_a_worker(gui_page):
    from playwright.sync_api import expect

    page = gui_page
    errors, calls = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "request",
        lambda request: calls.append(request.url)
        if request.method == "POST" and "/flash/" in request.url
        else None,
    )
    page.evaluate("window.location.hash = '#/flash/live'")
    expect(page.locator("#flash-editor-preview-host #flash-live-panel")).to_be_visible()
    assert page.url.endswith("#/flash/editor")
    page.get_by_role("button", name="Video examples", exact=True).click()
    expect(page.locator("#flash-examples-workspace")).to_be_visible()
    expect(page.locator("#flash-live-panel")).to_be_hidden()
    assert not calls
    page.evaluate("async () => { await selectWorkflow('teleop'); }")
    assert page.get_by_role("button", name="Launch", exact=True).is_visible()
    assert errors == []


def test_advanced_values_reach_actual_frame_preparation_and_solver():
    from lerobot.policies.flash.live_surface_session import LiveSurfaceSession
    from lerobot.policies.flash.surface_session_config import defaults
    from tests.policies.flash.test_live_surface_session import SuppliedMasks, sequence

    values = defaults()
    values["config"]["shape"]["max_evaluations"] = 1
    values["config"]["observation"]["mask_margin_px"] = 6
    values["surface_experiment"]["uncertainty"]["unmeasured_rotation_std_deg_sqrt_s"] = 10
    req = flash_tracking.TrackingStart(pipeline_settings=values)
    # Cross the launch JSON and actual worker constructor, not a mirror of form fields.
    loaded = json.loads(req.model_dump_json())["pipeline_settings"]
    frames = list(sequence())[:2]
    with LiveSurfaceSession(loaded, SuppliedMasks(frames)).engine as engine:
        row0, _ = engine.step(*frames[0])
        row1, _ = engine.step(*frames[1])
    detail0 = row0["objects"]["left"]["group_growing_details"]
    assert detail0["observation"]["clean_count"] == (56 - 12) * (45 - 12)
    assert row1["objects"]["left"]["group_growing_details"]["fit"]["evaluations"] <= 1
    kalman = row1["objects"]["left"]["group_growing_details"]["kalman"]
    assert kalman["motion_source"] is None
    # The request reaches prediction, not just the serialized config.
    dt = frames[1][0].source_time_s - frames[0][0].source_time_s
    assert kalman["process_covariance"][0][0] == pytest.approx(np.deg2rad(10) ** 2 * dt)


@pytest.mark.parametrize("refresh", [False, True])
def test_surface_refresh_setting_reaches_live_map_update(refresh):
    from dataclasses import replace

    from lerobot.policies.flash.live_surface_session import LiveSurfaceSession
    from lerobot.policies.flash.surface_session_config import defaults
    from tests.policies.flash.test_live_surface_session import SuppliedMasks, sequence

    values = defaults()
    values["surface_experiment"]["refresh_observed_surface"] = refresh
    request = flash_tracking.TrackingStart(pipeline_settings=values)
    loaded = json.loads(request.model_dump_json())["pipeline_settings"]
    first, masks = next(sequence())
    # A densely sampled planar surface fits within the unchanged growth gate.
    # The generic fixture has 10 mm pixel spacing, wider than its 3 mm gate.
    intrinsics = first.intrinsics.copy()
    intrinsics[0, 0] = intrinsics[1, 1] = 1000.0
    first = replace(first, intrinsics=intrinsics)
    following = replace(
        first,
        frame_id=first.frame_id + 1,
        source_time_s=first.source_time_s + 0.1,
        available_time_s=first.available_time_s + 0.1,
    )
    frames = [(first, masks), (following, masks)]
    with LiveSurfaceSession(loaded, SuppliedMasks(frames)).engine as engine:
        engine.step(*frames[0])
        row, _ = engine.step(*frames[1])
    growth = row["objects"]["left"]["group_growing_details"]["growth"]
    assert bool(growth["refined_points"]) == refresh
    if refresh:
        assert growth["update_mode"] == "replace"
        assert (
            row["objects"]["left"]["group_growing_details"]["kalman"]["motion_source"]
            != "object_image_matches"
        )


def test_history_api_survives_new_session_and_rejects_path_traversal(tmp_path):
    from lerobot.policies.flash.tracking_history import history_root
    from tests.policies.flash.test_tracking_history import new_history, submit

    history = new_history(history_root() / "recent")
    submit(history, 0, 1)
    history.close()
    saved = asyncio.run(flash_tracking.save_history())["id"]
    listing = asyncio.run(flash_tracking.history(saved))
    assert [r["frame"] for r in listing["frames"]] == [0, 1]
    assert listing["recordings"][0]["id"] == saved
    renamed = asyncio.run(
        flash_tracking.rename_history(
            flash_tracking.RecordingRename(recording=saved, name="  Controller turn  ")
        )
    )
    assert renamed["name"] == "Controller turn"
    assert asyncio.run(flash_tracking.history(saved))["recordings"][0]["name"] == "Controller turn"
    with pytest.raises(HTTPException):
        asyncio.run(
            flash_tracking.rename_history(flash_tracking.RecordingRename(recording="recent", name="Invalid"))
        )
    packet = asyncio.run(flash_tracking.history_scene(1, saved))
    assert packet.media_type == "application/octet-stream"
    with pytest.raises(HTTPException):
        asyncio.run(flash_tracking.history_scene(1, "../config"))
    with pytest.raises(HTTPException):
        asyncio.run(flash_tracking.delete_history("../config"))
    assert asyncio.run(flash_tracking.delete_history(saved))["status"] == "deleted"
    assert not (history_root() / saved).exists()
    assert asyncio.run(flash_tracking.delete_history("recent"))["status"] == "deleted"
    assert asyncio.run(flash_tracking.history("recent"))["frames"] == []


@pytest.mark.requires_playwright
def test_video_example_preferences_survive_reload(gui_page):
    from playwright.sync_api import expect

    page = gui_page
    page.route("**/api/run/flash/experiments", lambda route: route.fulfill(json=[]))
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.locator("#flash-source-examples").click()
    page.locator("#flash-experiment-rejected").check()
    page.locator("#flash-experiment-flow-trail").select_option("20")
    page.locator("#flash-experiment-3d-toggle").click()
    page.locator("#flash-scene-axes").uncheck()
    page.reload()
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.locator("#flash-source-examples").click()
    expect(page.locator("#flash-experiment-3d-toggle")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#flash-scene-rejected")).to_be_checked()
    expect(page.locator("#flash-scene-axes")).not_to_be_checked()
    page.locator("#flash-experiment-3d-toggle").click()
    expect(page.locator("#flash-experiment-rejected")).to_be_checked()
    expect(page.locator("#flash-experiment-flow-trail")).to_have_value("20")


@pytest.mark.requires_playwright
def test_example_form_round_trips_nested_pipeline_options(gui_page):
    from lerobot.policies.flash.surface_registration import MATCHERS
    from lerobot.policies.flash.surface_session_config import defaults, validate

    page = gui_page
    settings = defaults()
    settings["config"]["shape"]["registration"]["backend"] = "visible_icp"
    settings["shared_matching"]["backend"] = "ufm"
    data = {"settings": settings, "matchers": MATCHERS, "fields": pipeline_fields()}
    page.route("**/experiments/fixture/settings", lambda route: route.fulfill(json=data))
    page.route("**/experiments/rebuild?identity=fixture", lambda route: route.fulfill(json={}))
    page.evaluate("() => {flashExperiments.selected = 'fixture'; return showFlashPipelineSettings()}")
    dialog = page.locator("dialog.flash-pipeline-settings[open]")
    matcher = dialog.get_by_label("Surface matcher")
    matching = dialog.get_by_label("Image matching")
    assert matcher.input_value() == "visible_icp"
    assert matching.input_value() == "ufm"
    matcher.select_option("small_gicp")
    matching.select_option("lk")
    dialog.get_by_label("Depth agreement tolerance (mm)", exact=True).fill("4")
    with page.expect_request("**/experiments/rebuild?identity=fixture") as rerun:
        dialog.get_by_text("Rerun this scene with these settings").click()
    submitted = validate(rerun.value.post_data_json)
    assert submitted["config"]["shape"]["registration"]["backend"] == "small_gicp"
    assert submitted["shared_matching"]["backend"] == "lk"
    assert submitted["config"]["shape"]["depth_tolerance_m"] == 0.004


@pytest.mark.requires_playwright
def test_typed_pipeline_form_submits_to_real_start_schema(gui_page, tmp_path, monkeypatch):
    from lerobot.gui.api import flash_editor, robot as robot_api
    from lerobot.policies.flash.demo_document import atomic_json
    from lerobot.policies.flash.surface_registration import MATCHERS
    from lerobot.policies.flash.surface_session_config import defaults
    from tests.mocks.editorrobot import calibrated_profile

    page = gui_page
    page.route("**/api/run/flash/experiments", lambda r: r.fulfill(json=[]))
    running = [False]
    applied = [{"spatial": False, "temporal": False, "hole_filling": False}]
    command_id = [None]
    page.route(
        "**/api/run/flash/tracking/state",
        lambda r: r.fulfill(
            json={
                "running": running[0],
                "config": {"engine": "experiment", "depth_source": "sensor", "depth_processing": applied[0]},
                "estimate": {
                    "status": "filters_updated" if command_id[0] else "preview",
                    "command_id": command_id[0],
                    "depth_processing": applied[0],
                },
            }
        ),
    )
    page.route(
        "**/api/run/flash/tracking/shared-defaults",
        lambda r: r.fulfill(json={"settings": defaults(), "matchers": MATCHERS, "fields": pipeline_fields()}),
    )
    profile = calibrated_profile(tmp_path, stereo=True)
    profile["cameras"]["scene"].update(width=848, height=480)
    atomic_json(robot_api.ROBOT_PROFILES_DIR / "front.json", profile)
    setup = flash_editor.EditorSettings(robot="front", camera="scene", depth_source="sensor")
    atomic_json(flash_editor.EDITOR_DIR / "settings.json", setup.model_dump())
    submitted = []

    async def start(request):
        submitted.append(request)
        running[0] = True
        return {"status": "started"}

    monkeypatch.setattr(flash_tracking, "start", start)
    monkeypatch.setattr(flash_editor, "_preview_process", None)
    controls = []

    def control(route):
        controls.append(flash_tracking.TrackingControl(**route.request.post_data_json))
        applied[0] = controls[-1].depth_processing
        command_id[0] = controls[-1].id
        route.fulfill(json={"id": command_id[0]})

    page.route("**/api/run/flash/tracking/control", control)
    page.locator('.tab[data-tab="flash"]').click()
    page.locator("#flash-source-editor").click()
    page.locator("#flash-live-matching").wait_for()
    page.locator("#flash-editor-camera-settings").click()
    dialog = page.locator("#flash-editor-settings-dialog")
    dialog.wait_for()
    assert page.locator("#flash-editor-matcher").input_value() == "small_gicp"
    assert page.locator("#flash-live-matching").input_value() == "lk"
    dialog.get_by_text("Advanced tracking settings", exact=True).click()
    assert dialog.locator("textarea").count() == 0
    dialog.get_by_label("Total fitting iteration limit", exact=True).fill("7")
    dialog.get_by_label("Depth agreement tolerance (mm)", exact=True).fill("4")
    scene_points = dialog.get_by_label("Tracked scene point limit", exact=True)
    assert scene_points.input_value() == "4096"
    scene_points.fill("2048")
    supports = dialog.get_by_label("Separate protrusion patches", exact=True)
    assert supports.input_value() == "3"
    supports.fill("4")
    motion_noise = dialog.get_by_label("Rotation uncertainty without motion input (° / √s)", exact=True)
    assert motion_noise.input_value() == "10"
    motion_noise.fill("12")
    dialog.get_by_label("Use pose uncertainty", exact=True).uncheck()
    assert dialog.get_by_label("Iterations per resolution", exact=True).is_visible()
    page.locator("#flash-editor-settings-save").click()
    dialog.wait_for(state="hidden")
    page.locator("#flash-live-geometry-source").select_option("lite_any_stereo_v2_m")
    page.wait_for_function("flashEditor.setup.depth_source==='lite_any_stereo_v2_m'")
    page.locator("#flash-editor-start").click()
    page.wait_for_function("flashLive.running")
    assert submitted, page.locator("#flash-live-status").text_content()
    assert submitted[-1].serial == "test"
    assert submitted[-1].history_seconds == flash_tracking.TrackingStart().history_seconds
    assert (submitted[-1].width, submitted[-1].height) == (848, 480)
    assert submitted[-1].depth_source == "lite_any_stereo_v2_m"
    assert "history_max_mb" not in submitted[-1].model_dump()
    settings = submitted[-1].pipeline_settings
    saved = page.request.get(page.url.split("#")[0] + "api/run/flash/editor/settings").json()
    assert saved["pipeline_settings"] == json.loads(submitted[-1].model_dump_json())["pipeline_settings"]
    assert saved["depth_source"] == submitted[-1].depth_source
    assert settings["config"]["shape"]["registration"]["backend"] == "small_gicp"
    assert settings["config"]["shape"]["max_evaluations"] == 7
    assert settings["config"]["shape"]["depth_tolerance_m"] == 0.004
    from lerobot.policies.flash.vision_config import VisionPipelineConfig

    assert VisionPipelineConfig.from_dict(settings["config"]).shape.free_space_min_supports == 4
    assert settings["group_experiment"]["max_points"] == 2048
    assert settings["surface_experiment"]["uncertainty"]["enabled"] is False
    assert settings["surface_experiment"]["uncertainty"]["unmeasured_rotation_std_deg_sqrt_s"] == 12
    page.wait_for_function(
        "flashLive.running && !document.getElementById('flash-live-depth-spatial').disabled"
    )
    page.locator("#flash-editor-camera-settings").click()
    page.locator(".flash-live-depth-processing summary").click()
    with page.expect_response(
        lambda r: r.url.endswith("/editor/settings") and r.request.method == "PATCH"
    ) as saved_filters:
        page.locator("#flash-live-depth-spatial").check()
    page.wait_for_function(
        "flashLive.depthFilterPendingId === null && document.getElementById('flash-live-depth-spatial').checked"
    )
    assert controls[-1].action == "depth_filters"
    assert controls[-1].depth_processing == {"spatial": True, "temporal": False, "hole_filling": False}
    assert saved_filters.value.ok
    stored = flash_editor._read_settings()
    assert stored.preferences.depth_processing == controls[-1].depth_processing
    assert stored.depth_source == "lite_any_stereo_v2_m"


@pytest.mark.requires_playwright
def test_history_scrub_save_and_reload_use_retained_evidence(gui_page):
    from dataclasses import replace

    from lerobot.policies.flash.tracking_history import history_root, read_packet
    from tests.policies.flash.test_shared_image_tracking import frame
    from tests.policies.flash.test_tracking_history import new_history, packet

    recent = history_root() / "recent"
    history = new_history(recent)
    for i in range(3):
        history.submit_frame(replace(frame(i), source_time_s=float(i), available_time_s=float(i)))
        history.queue.join()
        history.attach_processed_frame(i, "sensor")
        history.attach_result(packet(i))
        history.queue.join()
    history.close()
    page = gui_page
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.route("**/api/run/flash/experiments", lambda r: r.fulfill(json=[]))
    page.route("**/api/run/flash/tracking/state", lambda r: r.fulfill(json={"running": False}))
    page.locator('.tab[data-tab="flash"]').click()
    page.locator("#flash-source-editor").click()
    page.locator("#flash-live-history-menu summary").click()
    page.locator(".flash-live-recording-select").first.click()
    page.wait_for_function("flashLive.packet?.frame === 2")
    assert page.locator("#flash-live-playback").is_visible()
    assert page.locator(".flash-live-recording-panel").is_hidden()
    assert page.locator("#flash-live-pick").is_disabled()
    page.locator("#flash-live-return-camera").click()
    assert page.locator("#flash-live-playback").is_hidden()
    assert page.evaluate("flashLive.packet === null && flashLive.frame === null")
    page.locator("#flash-live-history-menu summary").click()
    page.locator(".flash-live-recording-select").first.click()
    page.wait_for_function("flashLive.packet?.frame === 2")
    # Scrubbing must not let an older, slower response repaint the newer selection.
    delayed = []
    page.route("**/history/scene?recording=recent&frame=0", lambda route: delayed.append(route))
    page.evaluate("void loadFlashHistory(0)")
    page.wait_for_timeout(100)
    assert delayed
    page.evaluate("void loadFlashHistory(1)")
    page.wait_for_function("flashLive.packet?.frame === 1")
    delayed[0].fulfill(body=read_packet(recent, 0), content_type="application/octet-stream")
    page.wait_for_timeout(100)
    assert page.evaluate("flashLive.packet.result.frame") == 1
    assert "test: lost" in page.locator("#flash-live-objects").text_content()
    page.locator("#flash-live-history-menu summary").click()
    page.locator("#flash-live-save-history").click()
    page.wait_for_function("document.getElementById('flash-live-recording').value.startsWith('saved-')")
    saved = page.locator("#flash-live-recording").input_value()
    assert (history_root() / saved / "index.json").is_file()
    page.reload()
    page.locator('.tab[data-tab="flash"]').click()
    page.locator("#flash-source-editor").click()
    page.locator("#flash-live-history-menu summary").click()
    page.wait_for_function("flashLive.historyFrames?.length === 3")
    page.locator('.flash-live-recording-row button[aria-current="false"]').last.click()
    page.wait_for_function(
        "flashLive.episodePlayer?.metrics.painted.length > 0 && flashLive.frame?.frame_id === 2"
    )
    assert (history_root() / saved / "episode" / "meta" / "info.json").is_file()
    assert page.evaluate("flashLive.episodePlayer.metrics.painted.length") > 0
    page.locator('#flash-live-view-mode button[data-mode="3d"]').click()
    page.wait_for_function("flashLive.viewer !== null")
    page.locator("#flash-editor-view-options").evaluate("e=>e.open=true")
    assert page.locator("#flash-live-camera-view").is_visible()
    page.locator("#flash-editor-view-options").evaluate("e=>e.open=false")
    page.locator("#flash-live-history-menu summary").click()
    page.get_by_role("button", name="Delete recording", exact=False).click()
    page.wait_for_function("document.getElementById('flash-live-recording').value === 'recent'")
    assert not (history_root() / saved).exists()
    page.get_by_role("button", name="Clear recent history").click()
    page.wait_for_function("flashLive.historyFrames.length === 0")
    assert not list(recent.glob("*.bin.z"))
    assert errors == []

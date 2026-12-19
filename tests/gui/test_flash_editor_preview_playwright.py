"""Stage selection and failed matching through the real editor/scene renderer."""

from dataclasses import replace

import numpy as np
import pytest

from lerobot.gui.api.flash_editor import EditorSettings
from lerobot.gui.flash_live_scene import encode_rgbd_scene
from lerobot.policies.flash.live_surface_io import image_snapshot
from lerobot.policies.flash.live_tracking import tracking_capabilities
from lerobot.policies.flash.observations import RGBDFrame
from lerobot.policies.flash.tracking_graph import tracking_graph

pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.requires_playwright


def exercise_model_input_debug(page, frame, screenshot, *, demo=False):
    """Exercise the same widget through both demo and name/pick reference owners."""
    commands, reads = [], []
    feed = {"status": "ready"}
    payload = {
        "frame_id": 200,
        "model_size": [518, 294],
        "strategy": "visible_memory",
        "query_source": "live_reference",
        "images": [],
        "query_groups": [
            {
                "role": "ring",
                "point_ids": [10, 11, 12],
                "landmarks": [True, False, False],
                "query_xy": [[80, 80], [180, 80], [280, 80]],
                "self_error_px": 28.3,
            }
        ],
    }

    def control(route):
        commands.append(route.request.post_data_json)
        route.fulfill(json={"id": commands[-1]["id"]})

    def inputs(route):
        reads.append(True)
        if feed["status"] == "error":
            route.fulfill(status=503, json={"detail": "Temporary input failure"})
        elif feed["status"] == "ready":
            route.fulfill(json={**payload, "request_id": commands[-1]["id"]})
        else:
            route.fulfill(body="null", content_type="application/json")

    page.route("**/api/run/flash/tracking/control", control)
    page.route("**/api/run/flash/tracking/mose3-inputs", inputs)
    button = page.locator("#flash-editor-match-debug")
    grid = page.locator("#flash-editor-match-inputs")
    widget = page.locator("#flash-editor-reference-widget")
    try:
        assert not reads and not commands
        if page.locator("#flash-editor-match-reference").is_hidden():
            page.locator("#flash-editor-stage-label").click()
        original = widget.bounding_box()
        button.click()
        expanded = widget.bounding_box()
        for count in (2, 4, 8):
            payload["frame_id"] += 1
            payload["images"] = [
                {
                    "frame_id": 90 if i == 0 else payload["frame_id"] - count + i + 1,
                    "role": "Reference"
                    if i == 0
                    else "Current"
                    if i == count - 1
                    else "Retained"
                    if i == 1
                    else "Recent",
                    "image": image_snapshot(
                        replace(
                            frame,
                            rgb=np.full((147, 259, 3), (i + 1) * 25, np.uint8),
                            depth=np.ones((147, 259), np.float32),
                        )
                    )["image"],
                    "tracks": [[[100, 100, 2], [200, 100, -3], [300, 100, 4]]],
                }
                for i in range(count)
            ]
            page.wait_for_function(
                "n=>document.querySelectorAll('#flash-editor-match-inputs img').length===n", arg=count
            )
            assert "Initial live" in grid.inner_text()
            assert "Current" in grid.inner_text()
            if count > 2:
                assert "Retained" in grid.inner_text()
            assert page.locator("#flash-editor-match-image").is_hidden()
            assert page.locator("#flash-editor-match-playback").is_hidden()
            assert widget.bounding_box()["width"] > original["width"]
            assert widget.bounding_box() == pytest.approx(expanded, abs=0.5), (
                "Input count must not resize the widget"
            )
            boxes = grid.locator("figure").evaluate_all(
                "nodes=>nodes.map(n=>{const b=n.getBoundingClientRect();return {x:b.x,y:b.y,width:b.width,height:b.height};})"
            )
            assert [b["y"] for b in boxes] == pytest.approx([boxes[0]["y"]] * count)
            assert all(b["x"] > a["x"] for a, b in zip(boxes, boxes[1:], strict=False))
            colors = grid.locator("img").evaluate_all("""images=>images.map(image=>{
                const c=document.createElement('canvas');c.width=c.height=1;
                const ctx=c.getContext('2d');ctx.drawImage(image,0,0,1,1);return ctx.getImageData(0,0,1,1).data[0];
            })""")
            assert colors == pytest.approx([(i + 1) * 25 for i in range(count)], abs=2)
        points = page.locator("#flash-editor-match-dense")
        assert "1/1 visible" in grid.inner_text()
        assert "error 28.3 px" in grid.inner_text()
        assert grid.locator("canvas").first.evaluate("""c=>{
            const d=c.getContext('2d').getImageData(72,72,16,16).data;
            return Array.from(d).some((v,i)=>i%4===0&&v>200&&d[i+1]>150&&d[i+2]<80&&d[i+3]>0);
        }"""), "Fixed source pixels remain visible separately from scattered predictions"
        before_commands = len(commands)
        points.click()
        assert "2/3 visible" in grid.inner_text()
        assert widget.bounding_box() == pytest.approx(expanded, abs=0.5)
        # Check actual canvas pixels: dense mode reveals a hidden prediction,
        # rather than dropping it or colouring it as visible.
        painted = grid.locator("canvas").first.evaluate("""c=>{
            const ctx=c.getContext('2d');return [100,200,300].map(x=>
                Array.from(ctx.getImageData(x-3,97,7,7).data).reduce((a,v,i)=>{
                    if(i%4===0&&v>0)a.red=Math.max(a.red,v);
                    if(i%4===1&&v>0)a.green=Math.max(a.green,v);
                    if(i%4===3&&v>0)a.pixels++;return a;
                },{red:0,green:0,pixels:0}));}""")
        assert all(p["pixels"] > 0 for p in painted)
        assert painted[1]["red"] > painted[1]["green"]  # Hidden = pink cross.
        assert painted[2]["green"] > painted[2]["red"]  # Visible = cyan dot.
        points.click()
        assert "1/1 visible" in grid.inner_text()
        assert len(commands) == before_commands  # Display toggle sends no tracker command.
        assert grid.locator("canvas").first.evaluate(
            'c=>c.getContext("2d").getImageData(197,97,7,7).data.every(v=>v===0)'
        )
        assert grid.evaluate("n=>n.scrollWidth>n.clientWidth"), "Long sequences scroll horizontally"
        grid.evaluate("n=>n.scrollLeft=220")
        scroll = grid.evaluate("n=>n.scrollLeft")
        payload["frame_id"] = 123456789
        payload["images"][-1]["frame_id"] = 123456789
        page.wait_for_function(
            "document.getElementById('flash-editor-match-inputs').textContent.includes('123456789')"
        )
        assert grid.evaluate("n=>n.scrollLeft") == pytest.approx(scroll, abs=1)
        assert widget.bounding_box() == pytest.approx(expanded, abs=0.5)
        payload["images"][1]["role"] = "Recent"
        payload["frame_id"] += 1
        page.wait_for_function(
            "document.getElementById('flash-editor-match-inputs-status').textContent.includes('No visible frame retained yet')"
        )
        assert widget.bounding_box() == pytest.approx(expanded, abs=0.5)
        payload["images"][1]["role"] = "Retained"
        payload["frame_id"] += 1
        page.wait_for_function(
            "document.getElementById('flash-editor-match-inputs-status').textContent.includes('Retained frame #')"
        )
        if demo:
            # Real live packets used to alternate with the debug poll on the same
            # paragraph, adding/removing a line beneath the images every frame.
            page.evaluate("""()=>{
                const m=flashEditor.match;
                receiveFlashDemoMatch({demo_preview:{request_id:m.request,reference_frame:m.referenceFrame,
                    landmarks:m.landmarks,bounds_xyxy:m.bounds},objects:{object:{reason:'Temporarily hidden. '.repeat(30)}}});
            }""")
            assert widget.bounding_box() == pytest.approx(expanded, abs=0.5)
        for mode, text in (("waiting", "Waiting"), ("error", "Could not load")):
            feed["status"] = mode
            page.wait_for_function(
                "t=>document.getElementById('flash-editor-match-inputs-status')?.textContent.includes(t)",
                arg=text,
            )
            assert widget.bounding_box() == pytest.approx(expanded, abs=0.5)
        feed["status"] = "ready"
        page.wait_for_function("document.querySelectorAll('#flash-editor-match-inputs img').length===8")
        grid.evaluate("n=>n.scrollLeft=0")
        # Controls stay inside the draggable widget and the live camera still renders.
        page.screenshot(path=str(screenshot))
        assert page.locator("#flash-live-image").is_visible()
        handle = page.locator("#flash-editor-match-drag")
        handle.focus()
        box = widget.bounding_box()
        page.keyboard.press("ArrowRight")
        assert widget.bounding_box()["x"] >= box["x"]
        if demo:
            assert page.locator("#flash-editor-stage-next").is_visible()
            page.locator("#flash-editor-stage-next").click()
        else:
            button.click()
            assert page.locator("#flash-editor-match-image").is_visible()
            assert widget.bounding_box()["width"] == pytest.approx(original["width"])
        page.wait_for_function("document.getElementById('flash-editor-match-inputs').hidden")
        page.wait_for_timeout(100)
        assert commands[-1]["enabled"] is False
        before = len(reads)
        page.wait_for_timeout(550)
        assert len(reads) == before, "Closing debug must stop polling, not just hide the images"
        # Closing the entire widget also releases its lease.
        if page.locator("#flash-editor-match-reference").is_hidden():
            page.locator("#flash-editor-stage-label").click()
        button.click()
        page.wait_for_function("document.querySelectorAll('#flash-editor-match-inputs img').length===8")
        page.locator("#flash-editor-match-close").click()
        page.wait_for_timeout(100)
        assert commands[-1]["enabled"] is False
        assert commands[-1]["id"] == commands[-2]["id"]
    finally:
        page.evaluate("FlashStagePreview.close()")
        page.unroute("**/api/run/flash/tracking/control", control)
        page.unroute("**/api/run/flash/tracking/mose3-inputs", inputs)


@pytest.mark.parametrize("selection", ["name", "point", "3d_point"])
def test_live_reference_uses_initial_frame_and_survives_history_expiry(
    gui_page, tmp_path, monkeypatch, selection
):
    from lerobot.gui.api import flash_tracking
    from lerobot.policies.flash.live_surface_io import retain_tracking_reference

    page = gui_page
    monkeypatch.setattr(flash_tracking, "_directory", tmp_path)
    log_message = "ValueError: That image is no longer available; click the current image again"
    (tmp_path / "output.log").write_text(log_message + "\n")
    frame = RGBDFrame(
        10,
        np.full((180, 320, 3), 60, np.uint8),
        np.ones((180, 320), np.float32),
        np.array([[320, 0, 160], [0, 320, 90], [0, 0, 1]]),
        1.0,
        np.eye(4),
        10.0,
        10.0,
        "test",
    )
    # Distinctive extremities of a wide object, far from its one centre landmark.
    frame.rgb[85:95, 25:35] = [255, 0, 0]
    frame.rgb[85:95, 285:295] = [255, 0, 0]
    frame.depth[20:40, 20:40] = 0
    anchors = [
        {
            "id": "object:1",
            "label": "1",
            "xy": [160, 90],
            "visible": True,
            "axes_xy": [[160, 90], [160, 110], [140, 90], [160, 90]],
            "camera_pose": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]],
            "prediction_axes_xy": [[160, 90], [160, 110], [140, 90], [160, 90]],
            "prediction_visible": True,
            "prediction_pose": [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 2], [0, 0, 0, 1]],
            "prediction_axis_length": 0.1,
        }
    ]
    obj = {
        "name": "Green toy",
        "anchors": anchors,
        "status": "depth_supported",
        "contours": [[[20, 70], [300, 70], [300, 110], [20, 110]]],
        "diagnostics": {"reference_frame": 10},
        "prediction_surface": [[-0.1, -0.1, 2], [0.1, -0.1, 2], [-0.1, 0.1, 2], [0.1, 0.1, 2]],
        "prediction_camera": {"width": 320, "height": 180, "intrinsics": frame.intrinsics.tolist()},
    }
    state = {
        "running": True,
        "config": {"engine": "experiment"},
        "estimate": {"status": "preview_model", "frame_id": 10, "depth_source": "foundation_stereo"},
    }
    controls, settings_writes = [], []
    capabilities = tracking_capabilities("mose3")
    setup = EditorSettings(robot="fixture", camera="scene", live_tracking_method="mose3").model_dump()

    def settings(route):
        if route.request.method == "PUT":
            updated = EditorSettings.model_validate(route.request.post_data_json).model_dump()
            setup.update(updated)
            settings_writes.append(updated)
        route.fulfill(json=setup)

    page.route("**/api/run/flash/editor/settings", settings)
    page.route("**/api/run/flash/editor/library", lambda route: route.fulfill(json={"demos": []}))
    page.route(
        "**/api/run/flash/editor/recording",
        lambda route: route.fulfill(
            json={
                "run": {"running": state["running"]},
                "recording": None,
                "preview_running": state["running"],
            }
        ),
    )
    page.route("**/api/run/flash/tracking/state", lambda route: route.fulfill(json=state))
    page.route(
        "**/api/run/flash/tracking/history*",
        lambda route: route.fulfill(json={"recording": "recent", "recordings": [], "frames": [], "bytes": 0}),
    )

    def scene(route):
        index = state["estimate"]["frame_id"]
        route.fulfill(
            body=encode_rgbd_scene(
                replace(frame, frame_id=index, rgb=np.full_like(frame.rgb, index)),
                {
                    "frame": index,
                    "objects": {"object": obj} if state["estimate"].get("live_reference") else {},
                    "scene_group_tracks": [],
                    "depth_source": "foundation_stereo",
                    "preview_model": index == 10,
                    "capabilities": capabilities,
                },
            ),
            content_type="application/octet-stream",
        )

    def control(route):
        command = route.request.post_data_json
        flash_tracking.TrackingControl.model_validate(command)
        controls.append(command)
        if command["action"] == "retain_visible_frame":
            state["estimate"]["context_memory"] = {"enabled": command["enabled"], "request_id": command["id"]}
            state["estimate"]["frame_id"] += 1
        elif command["action"] == "rgbd_assistance":
            capabilities.update(
                tracking_capabilities("mose3", tracking_graph("mose3", rgbd_assistance=command["enabled"]))
            )
            state["estimate"]["frame_id"] += 1
            state["estimate"]["assistance"] = {
                "enabled": command["enabled"],
                "pending": False,
                "request_id": command["id"],
                "error": None,
            }
        elif command["action"] == "select":
            state["estimate"] = {
                "status": "tracking",
                "frame_id": 20,
                "depth_source": "foundation_stereo",
                "live_reference": retain_tracking_reference(tmp_path, frame, {"objects": {"object": obj}}),
            }
        else:
            state["estimate"] = {
                "status": "preview_model",
                "frame_id": 21,
                "depth_source": "foundation_stereo",
            }
            (tmp_path / "reference.json").unlink()
        state["estimate"].setdefault("context_memory", {"enabled": setup["retain_visible_frame"]})
        route.fulfill(json={"id": command["id"]})

    page.route("**/api/run/flash/tracking/scene", scene)
    page.route("**/api/run/flash/tracking/control", control)
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.wait_for_function("flashLive.frame?.frame_id===10 && flashLive.running")
    if selection == "name":
        page.locator("#flash-live-name").fill("Green toy")
        page.locator("#flash-live-select").click()
    elif selection == "point":
        page.locator("#flash-live-pick").click()
        with page.expect_request_finished(lambda r: r.url.endswith("/api/run/flash/tracking/control")):
            page.locator("#flash-live-image").click()
        assert controls[-1]["frame_id"] == 10
    else:
        page.evaluate("setFlashLiveView('3d')")
        page.wait_for_function("flashLive.viewerFrameId===10")
        canvas = page.locator("#flash-live-scene")
        box = canvas.bounding_box()
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.mouse.down()
        page.mouse.move(box["x"] + box["width"] / 2 + 40, box["y"] + box["height"] / 2 + 20, steps=8)
        page.mouse.up()
        assert not page.evaluate("flashLive.viewer.view().aligned")
        page.locator("#flash-live-pick").click()
        x, y = page.evaluate("flashLive.viewer.project([[(30-160)/320,(30-90)/320,1]])[0]")
        page.mouse.click(box["x"] + x, box["y"] + y)
        assert page.evaluate("flashLive.picking"), "Empty depth must not select a fabricated surface"
        assert not controls
        # Pick a known non-central source pixel after orbiting. A screen-coordinate
        # shortcut cannot return this original RGB coordinate.
        x, y = page.evaluate("flashLive.viewer.project([[(120-160)/320,(70-90)/320,1]])[0]")
        with page.expect_request_finished(lambda r: r.url.endswith("/api/run/flash/tracking/control")):
            page.mouse.click(box["x"] + x, box["y"] + y)
        page.wait_for_function("!flashLive.picking")
        assert controls[-1]["frame_id"] == 10
        np.testing.assert_allclose(controls[-1]["point"], [120, 70], atol=1)
        page.evaluate("setFlashLiveView('2d')")
    page.locator("#flash-editor-stage-label").click()
    page.wait_for_function(
        "document.getElementById('flash-editor-match-status').textContent==='' && flashLive.packet?.frame===20"
    )
    assert page.locator("#flash-editor-match-caption").inner_text() == "Green toy · initial frame 10"
    assert page.locator("#flash-editor-stage-prev").is_hidden()
    assert page.locator("#flash-editor-stage-next").is_hidden()
    assert page.locator("#flash-editor-match-playback").is_hidden()
    assert page.locator("#flash-editor-match-reference").is_visible()
    assert page.locator("#flash-editor-match-image").evaluate("""c=>{
        const p=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
        const red=[0,0];
        for(let y=0;y<c.height;y++)for(let x=0;x<c.width;x++){
            const i=(y*c.width+x)*4;
            if(p[i]>180&&p[i+1]<60&&p[i+2]<60){
                if(x<c.width/3)red[0]++;if(x>c.width*2/3)red[1]++;
            }
        }
        return red.every(n=>n>100);
    }"""), "Both object extremities must survive the reference crop"
    # Both views use the same metric pose, even if RGB-native axes disagree.
    assert page.evaluate(
        "flashAnchorAxes(flashLive.overlay.objects.object.anchors[0],flashLive.overlay.camera.intrinsics)"
    ) == [[160, 90], [168, 90], [160, 98], [160, 90]]
    overlay = page.locator("#flash-live-anchors")
    assert overlay.is_visible()
    assert overlay.evaluate("c=>c.width===Math.round(c.getBoundingClientRect().width*devicePixelRatio)")
    assert overlay.evaluate(
        "c=>c.getContext('2d').getImageData(0,0,c.width,c.height).data.some((v,i)=>i%4===3&&v>0)"
    )
    metric_pixels = overlay.evaluate("c=>c.toDataURL()")
    commands_before = len(controls)
    page.locator("#flash-editor-view-options > summary").click()
    page.locator("#flash-live-pose-source").select_option("prediction")
    assert overlay.evaluate("c=>c.toDataURL()") != metric_pixels
    assert page.evaluate("flashDisplayAnchors(flashLive.overlay.objects.object)[0].camera_pose") is None
    assert len(controls) == commands_before, "Display comparison must reuse the same inference"
    page.evaluate("setFlashLiveView('3d')")
    page.wait_for_function(
        "document.querySelector('.rgbd-metric-label')?.textContent.includes('uncalibrated')"
    )
    assert page.locator("#flash-live-pick").is_disabled()
    assert page.evaluate("flashLive.viewer.pickPixel(100,100)") is None
    page.locator("#flash-live-pose-source").select_option("rgbd")
    page.wait_for_function(
        "!document.querySelector('.rgbd-metric-label').textContent.includes('uncalibrated')"
    )
    page.evaluate("setFlashLiveView('2d')")
    # A retained RGB prediction must not look like confirmed tracking after loss.
    obj["status"] = "lost"
    state["estimate"].update(frame_id=24, object_statuses={"object": "lost"})
    page.wait_for_function(
        "flashLive.packet?.frame===24 && document.getElementById('flash-editor-camera-summary').textContent.includes('Object lost')"
    )
    assert overlay.evaluate(
        "c=>!c.getContext('2d').getImageData(0,0,c.width,c.height).data.some((v,i)=>i%4===3&&v>0)"
    )
    page.locator("#flash-live-pose-source").select_option("prediction")
    assert overlay.evaluate(
        "c=>c.getContext('2d').getImageData(0,0,c.width,c.height).data.some((v,i)=>i%4===3&&v>0)"
    )
    assert page.evaluate("flashDisplayAnchors(flashLive.overlay.objects.object)[0].visible") is True
    page.locator("#flash-live-pose-source").select_option("rgbd")
    obj["status"] = "depth_supported"
    state["estimate"]["object_statuses"] = {"object": "depth_supported"}
    reference_pixels = page.locator("#flash-editor-match-image").evaluate("c=>c.toDataURL()")
    state["estimate"]["frame_id"] = 25
    page.wait_for_function("flashLive.packet?.frame===25")
    assert page.locator("#flash-editor-match-image").evaluate("c=>c.toDataURL()") == reference_pixels
    capabilities.update(tracking_capabilities("mose3", tracking_graph("mose3", rgbd_assistance=False)))
    state["estimate"]["assistance"] = {"enabled": False, "pending": False, "request_id": None}
    state["estimate"]["frame_id"] = 26
    page.wait_for_function("flashLive.packet?.frame===26 && flashPoseSource()==='prediction'")
    assert page.locator('#flash-live-view-mode [data-mode="3d"]').is_disabled()
    assert page.locator('#flash-live-view-mode [data-mode="depth"]').is_disabled()
    page.evaluate("setFlashLiveView('3d')")
    assert page.evaluate("flashLive.view") == "2d"
    # The real reference endpoint is independent of rolling history and rejects another session's key.
    key = state["estimate"]["live_reference"]["key"]
    assert (
        page.request.get(page.url.split("#")[0] + "api/run/flash/tracking/reference?key=stale").status == 409
    )
    page.reload()
    page.locator("#flash-editor-stage-label").click()
    page.wait_for_function("document.getElementById('flash-editor-match-status').textContent===''")
    assert page.locator("#flash-editor-match-image").evaluate("c=>c.toDataURL()") == reference_pixels
    if selection == "name":
        geometry = page.locator("#flash-live-geometry-source")
        assert geometry.is_visible() and geometry.is_disabled()
        assistance = page.locator("#flash-live-depth-assistance")
        assert assistance.is_visible() and assistance.is_disabled()
        images = page.locator("#flash-live-mose3-window")
        assert images.is_visible() and images.is_disabled()
        assert page.locator('#flash-live-view-mode [data-mode="3d"]').is_disabled()
        assert state["estimate"]["live_reference"]["key"] == key
        assert [c["action"] for c in controls] == ["select"]
        strategy = page.locator("#flash-live-context-strategy")
        assert strategy.is_visible() and strategy.is_enabled()
        strategy.select_option("visible_memory")
        page.wait_for_function("!flashLive.memoryPending && flashLive.contextMemory?.enabled")
        assert controls[-1]["action"] == "retain_visible_frame"
        assert controls[-1]["enabled"] is True
        assert state["running"], "Changing retention must keep the camera session"
    if selection == "name":
        exercise_model_input_debug(page, frame, tmp_path / "input-debug-live.png")
    page.wait_for_function(
        "text=>document.getElementById('flash-editor-terminal').textContent.includes(text)",
        arg=log_message,
    )
    page.locator("#flash-live-clear").click()
    page.wait_for_function("document.getElementById('flash-editor-preview-stage').hidden")
    assert page.locator("#flash-editor-match-reference").is_hidden()
    assert (
        page.request.get(page.url.split("#")[0] + "api/run/flash/tracking/reference?key=" + key).status == 404
    )

    if selection == "name":
        stops = []

        def stop_camera(route):
            stops.append(True)
            state["running"] = False
            route.fulfill(json={"status": "stopped"})

        page.route("**/api/run/flash/editor/preview/stop", stop_camera)
        page.locator("#flash-editor-stop").click()
        page.wait_for_function("!flashLive.running && !flashEditor.previewRunning")
        assistance = page.locator("#flash-live-depth-assistance")
        images = page.locator("#flash-live-mose3-window")
        depth = page.locator("#flash-live-geometry-source")
        assert assistance.is_visible() and assistance.is_enabled()
        assert assistance.locator("option").all_text_contents() == [
            "MoSE3 only",
            "MoSE3 + robot scale",
            "MoSE3 + RGB-D fit",
        ]
        processing = page.locator("#flash-live-tracking-controls").bounding_box()
        views = page.locator("#flash-editor-view-controls").bounding_box()
        assert processing["y"] + processing["height"] <= views["y"], (
            "Processing controls must be above display controls"
        )
        assert images.is_visible() and images.is_enabled()
        assistance.select_option("rgbd")
        page.wait_for_function("!flashLive.optionsPending")
        depth.select_option("foundation_stereo")
        page.wait_for_function("!flashLive.optionsPending")
        images.select_option("8")
        page.wait_for_function("!flashLive.optionsPending")
        assistance.select_option("native")
        page.wait_for_function("!flashLive.optionsPending")
        assert depth.is_disabled()
        assert settings_writes[-1]["rgbd_assistance"] is False
        assert settings_writes[-1]["mose3_pose_mode"] == "native"
        assert settings_writes[-1]["depth_source"] == "foundation_stereo"
        assert settings_writes[-1]["mose3_window_images"] == 8
        assert settings_writes[-1]["retain_visible_frame"] is True
        assert stops == [True], "Changing an idle option must not stop or restart a camera"
        assert not state["running"]
        page.screenshot(path=str(tmp_path / "tracking-options-stopped.png"))
        page.locator("#flash-editor-camera-settings").click()
        page.locator("#flash-editor-tracking-method").select_option("surface")
        page.locator("#flash-editor-settings-save").click()
        page.wait_for_function("flashEditor.setup.live_tracking_method==='surface'")
        assert page.locator("#flash-live-assistance-control").is_hidden()
        assert depth.is_visible() and depth.is_enabled()
        depth.select_option("sensor")
        page.wait_for_function("!flashLive.optionsPending")
        assert settings_writes[-1]["live_tracking_method"] == "surface"
        assert settings_writes[-1]["depth_source"] == "sensor"
        matching = page.locator("#flash-live-matching")
        assert matching.is_visible() and matching.is_enabled()
        matching.select_option("ufm")
        page.wait_for_function("!flashLive.optionsPending")
        assert settings_writes[-1]["pipeline_settings"]["shared_matching"]["backend"] == "ufm"


def test_stage_changes_start_matching_keep_buttons_fixed_and_errors_keep_camera_live(gui_page, tmp_path):
    page = gui_page
    frame = RGBDFrame(
        10,
        np.full((16, 16, 3), 60, np.uint8),
        np.ones((16, 16), np.float32),
        np.array([[16, 0, 8], [0, 16, 8], [0, 0, 1]]),
        1.0,
        np.eye(4),
        10.0,
        10.0,
        "test",
    )
    requests = []
    state = {
        "running": True,
        "config": {"engine": "experiment", "depth_source": "foundation_stereo"},
        "estimate": {
            "status": "preview_model",
            "frame_id": 10,
            "depth_source": "foundation_stereo",
            "preview_model": True,
        },
    }
    stages = [
        {"start": 10, "end": 15, "reference": "one", "name": "A", "label": ""},
        {
            "start": 20,
            "end": 30,
            "reference": "two",
            "name": "A much longer object and stage label",
            "label": "",
        },
        {"start": 40, "end": 40, "reference": "world", "name": "World", "label": ""},
    ]
    page.route(
        "**/api/run/flash/editor/settings",
        lambda route: route.fulfill(
            json=EditorSettings(robot="fixture", camera="scene", live_tracking_method="mose3").model_dump()
        ),
    )
    page.route(
        "**/api/run/flash/editor/library",
        lambda route: route.fulfill(
            json={"demos": [{"id": "demo", "name": "Demo", "root": "/unused", "episode": 0, "created_at": 0}]}
        ),
    )
    page.route(
        "**/api/run/flash/editor/recording",
        lambda route: route.fulfill(
            json={"run": {"running": True}, "recording": None, "preview_running": True}
        ),
    )
    page.route(
        "**/api/run/flash/editor/preview/stages?*",
        lambda route: route.fulfill(json={"demo_id": "demo", "revision": 1, "fps": 30, "stages": stages}),
    )
    page.route("**/api/run/flash/tracking/state", lambda route: route.fulfill(json=state))
    page.route(
        "**/api/run/flash/tracking/history*",
        lambda route: route.fulfill(json={"recording": "recent", "recordings": [], "frames": [], "bytes": 0}),
    )

    scene_context = None

    def scene(route):
        n = state["estimate"]["frame_id"]
        current = replace(frame, frame_id=n, rgb=np.full_like(frame.rgb, n * 6 % 256))
        route.fulfill(
            body=encode_rgbd_scene(
                current,
                {
                    "frame": n,
                    "objects": {},
                    "scene_group_tracks": [],
                    "depth_source": "foundation_stereo",
                    "preview_model": scene_context is None,
                    "demo_preview": scene_context,
                },
            ),
            content_type="application/octet-stream",
        )

    def match(route):
        request = route.request.post_data_json
        if request.get("demo_id"):
            requests.append(request)
            ref = stages[request["stage"]]["start"]
            route.fulfill(
                json={"context": {"reference_frame": ref}, "images": {str(ref): image_snapshot(frame)}}
            )
        else:
            route.fulfill(json={"status": "cleared"})

    page.route("**/api/run/flash/tracking/scene", scene)
    page.route("**/api/run/flash/editor/preview/match", match)
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.wait_for_function("flashLive.visible && flashEditor.setup.live_tracking_method==='mose3'")
    page.select_option("#flash-editor-apply-demo", "demo")
    page.wait_for_function("flashEditor.match.active", timeout=5000)
    assert [r["stage"] for r in requests] == [0]
    progress = "Preparing demo · A · 3/6 frames"
    state["estimate"].update(
        status="loading_models",
        message=progress,
        preparing_recording=True,
        demo_preview={"request_id": requests[0]["request_id"]},
    )
    apply = page.locator("#flash-editor-apply")
    playwright = pytest.importorskip("playwright.sync_api")
    playwright.expect(page.locator("#flash-editor-camera-summary")).to_contain_text(progress)
    playwright.expect(apply).to_be_disabled()
    state["estimate"].update(status="tracking", preparing_recording=False, message="")
    playwright.expect(apply).to_be_enabled()
    assert page.locator("#flash-editor-match-demo").is_hidden()
    next_button = page.locator("#flash-editor-stage-next")
    before = next_button.bounding_box()
    next_button.click()
    page.wait_for_function("flashEditor.match.active && flashEditor.match.index===1", timeout=5000)
    assert [r["stage"] for r in requests] == [0, 1]
    after = next_button.bounding_box()
    assert (after["x"], after["y"]) == pytest.approx((before["x"], before["y"]), abs=0.5)
    state["estimate"].update(
        status="error",
        message="Object not found",
        demo_preview={"request_id": requests[-1]["request_id"]},
        frame_id=11,
    )
    page.wait_for_function("flashLive.packet?.frame===11 && flashEditor.match.failed", timeout=5000)
    page.locator("#flash-editor-camera-summary").click()
    assert page.locator("#flash-live-status").inner_text() == "Object not found"
    assert page.evaluate("flashLive.overlay===null")
    first_pixels = page.evaluate(
        "Array.from(liveElement('image').getContext('2d').getImageData(8,8,1,1).data)"
    )
    state["estimate"]["frame_id"] = 12
    page.wait_for_function("flashLive.packet?.frame===12", timeout=5000)
    next_pixels = page.evaluate(
        "Array.from(liveElement('image').getContext('2d').getImageData(8,8,1,1).data)"
    )
    assert first_pixels != next_pixels, "Camera pixels must keep advancing during matching failure"
    next_button.click()
    page.wait_for_function("flashEditor.match.index===2 && flashEditor.match.request===null")
    assert [r["stage"] for r in requests] == [0, 1]
    assert page.locator("#flash-editor-match-demo").is_hidden()

    # A second editor shares the worker. Its results must not replace this
    # stage's correspondence, but rejecting them must not freeze the RGB view.
    page.locator("#flash-editor-stage-prev").click()
    page.wait_for_function("flashEditor.match.active && flashEditor.match.index===1")
    landmarks = [{"id": 1, "xy": [8, 8], "visible": True}]
    scene_context = {
        "request_id": requests[-1]["request_id"],
        "reference_frame": 20,
        "landmarks": landmarks,
    }
    state["estimate"].update(
        status="tracking", message=None, preview_model=False, frame_id=13, demo_preview=scene_context
    )
    page.wait_for_function("flashLive.packet?.frame===13 && flashEditor.match.landmarks.length===1")
    scene_context = {**scene_context, "request_id": "another-editor-view", "landmarks": []}
    state["estimate"].update(frame_id=14, demo_preview=scene_context)
    state["preview"] = image_snapshot(replace(frame, frame_id=100, rgb=np.full_like(frame.rgb, 90)))
    page.wait_for_function("flashLive.frame?.frame_id===100 && flashEditor.match.failed", timeout=5000)
    assert page.evaluate("flashLive.packet===null && flashLive.overlay===null")
    assert page.evaluate("flashEditor.match.landmarks") == landmarks
    assert page.locator("#flash-editor-match-demo").is_visible()
    assert "selection changed" in page.locator("#flash-editor-status").inner_text()
    first_pixels = page.evaluate(
        "Array.from(liveElement('image').getContext('2d').getImageData(8,8,1,1).data)"
    )
    state["preview"] = image_snapshot(replace(frame, frame_id=101, rgb=np.full_like(frame.rgb, 150)))
    page.wait_for_function("flashLive.frame?.frame_id===101", timeout=5000)
    next_pixels = page.evaluate(
        "Array.from(liveElement('image').getContext('2d').getImageData(8,8,1,1).data)"
    )
    assert first_pixels != next_pixels
    page.locator("#flash-editor-match-demo").click()
    page.wait_for_function("flashEditor.match.active && !flashEditor.match.failed")
    scene_context = {**scene_context, "request_id": requests[-1]["request_id"], "landmarks": landmarks}
    state["estimate"].update(frame_id=102, demo_preview=scene_context)
    page.wait_for_function("flashLive.packet?.frame===102", timeout=5000)
    # The input grid is also available on a demo reference and resets on a stage change.
    exercise_model_input_debug(page, frame, tmp_path / "input-debug-demo.png", demo=True)


def test_stage_peek_drag_and_recorded_playback_leave_camera_and_views_independent(gui_page, tmp_path):
    from playwright.sync_api import expect

    from lerobot.policies.flash.demo_document import DemoKeyframe, load_document, save_document
    from tests.gui.test_flash_editor import _listed_demos, _record_episode

    episode = _record_episode(tmp_path / "demo", frames=20)
    document, _ = load_document(episode, 0)
    document.keyframes = [DemoKeyframe(frame=f, reference="world") for f in [*range(2, 13), 18]]
    save_document(episode, 0, document)
    _listed_demos(episode, "peek")
    page = gui_page
    errors, posts = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: posts.append(request.url) if request.method == "POST" else None)
    page.route(
        "**/api/run/flash/editor/settings",
        lambda route: route.fulfill(
            json=EditorSettings(robot="fixture", camera="scene", live_tracking_method="mose3").model_dump()
        ),
    )
    page.route(
        "**/api/run/flash/editor/recording",
        lambda route: route.fulfill(
            json={"run": {"running": True}, "recording": None, "preview_running": True}
        ),
    )
    camera = {"frame": 1}
    page.route(
        "**/api/run/flash/tracking/state",
        lambda route: route.fulfill(
            json={
                "running": True,
                "config": {"engine": "experiment", "depth_source": "foundation_stereo"},
                "estimate": {
                    "status": "preview_model",
                    "preview_model": True,
                    "depth_source": "foundation_stereo",
                    "frame_id": camera["frame"],
                },
            }
        ),
    )
    page.route(
        "**/api/run/flash/tracking/history*",
        lambda route: route.fulfill(json={"frames": [], "recordings": []}),
    )

    def scene(route):
        n = camera["frame"]
        frame = RGBDFrame(
            n,
            np.full((16, 16, 3), n * 30, np.uint8),
            np.ones((16, 16), np.float32),
            np.array([[16, 0, 8], [0, 16, 8], [0, 0, 1]]),
            1.0,
            np.eye(4),
            float(n),
            float(n),
            "test",
        )
        route.fulfill(
            body=encode_rgbd_scene(frame, {"frame": n, "objects": {}, "preview_model": True}),
            content_type="application/octet-stream",
        )

    page.route("**/api/run/flash/tracking/scene", scene)
    import cv2

    encoded, wrist_image = cv2.imencode(".jpg", np.full((30, 40, 3), 90, np.uint8))
    assert encoded
    page.route(
        "**/api/run/flash/editor/preview/other-cameras",
        lambda route: route.fulfill(
            json={"cameras": [{"name": "wrist", "image": camera["frame"], "time_s": float(camera["frame"])}]}
        ),
    )
    page.route(
        "**/api/run/flash/editor/preview/other-cameras/wrist/image?*",
        lambda route: route.fulfill(body=wrist_image.tobytes(), content_type="image/jpeg"),
    )
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.wait_for_function("flashLive.visible")
    page.select_option("#flash-editor-apply-demo", "peek")
    page.wait_for_function("flashEditor.match.data?.stages.length===2")
    page.wait_for_function("document.querySelector('#flash-live-cameras img')?.naturalWidth===40")
    expect(page.locator("#flash-live-cameras")).to_contain_text("wrist")
    viewer = page.locator("#flash-editor-preview-host .flash-live-viewer")
    before = viewer.bounding_box()
    trigger, panel = page.locator("#flash-editor-stage-label"), page.locator("#flash-editor-match-reference")
    widget = page.locator("#flash-editor-reference-widget")
    collapsed = widget.bounding_box()
    trigger.hover()
    expect(panel).to_be_visible()
    page.wait_for_function(
        "document.querySelector('#flash-editor-match-image').getContext('2d').getImageData(0,0,1,1).data[0]>40"
    )
    assert viewer.bounding_box() == before
    expanded = widget.bounding_box()
    assert expanded["y"] < collapsed["y"]
    assert expanded["y"] + expanded["height"] == pytest.approx(collapsed["y"] + collapsed["height"], abs=1)
    assert page.locator("#flash-editor-match-navigation #flash-editor-stage-prev").is_visible()
    assert page.locator("#flash-editor-match-navigation #flash-editor-stage-next").is_visible()
    page.mouse.move(before["x"] + before["width"] - 20, before["y"] + 100)
    expect(panel).to_be_hidden()
    trigger.click()
    expect(page.locator("#flash-editor-match-pin")).to_have_attribute("aria-pressed", "true")
    # Reopening starts a new recording player. Wait for its first frame before
    # measuring a bottom-anchored widget whose loading status changes its height.
    page.wait_for_function(
        "document.getElementById('flash-editor-match-playback-status').textContent==='' && "
        "document.querySelector('#flash-editor-match-image').getContext('2d').getImageData(0,0,1,1).data[0]>40"
    )
    header = page.locator("#flash-editor-match-drag")
    box = header.bounding_box()
    initial = panel.bounding_box()
    initial_trigger = trigger.bounding_box()
    page.screenshot(path=str(tmp_path / "peek.png"))
    assert page.evaluate(
        "([x,y])=>document.elementFromPoint(x,y).closest('#flash-editor-match-drag')!==null",
        [box["x"] + 30, box["y"] + 15],
    ), (box, initial, errors)
    page.mouse.move(box["x"] + 30, box["y"] + 15)
    page.mouse.down()
    page.mouse.move(box["x"] + 430, box["y"] - 150, steps=8)
    page.mouse.up()
    dragged = panel.bounding_box()
    assert dragged["x"] > initial["x"] + 200
    assert dragged["y"] < initial["y"] - 100
    assert trigger.bounding_box()["x"] - initial_trigger["x"] == pytest.approx(
        dragged["x"] - initial["x"], abs=1
    )
    assert trigger.bounding_box()["y"] - initial_trigger["y"] == pytest.approx(
        dragged["y"] - initial["y"], abs=1
    )
    header.focus()
    page.keyboard.press("ArrowRight")
    assert panel.bounding_box()["x"] == pytest.approx(dragged["x"] + 10, abs=1)
    # Actual recorded frames, decoded by the shared player: the test recording changes red every frame.
    slider = page.locator("#flash-editor-match-position")
    slider.evaluate("s=>{s.value=7;s.dispatchEvent(new Event('input'));}")
    expect(slider).to_have_value("7")
    page.wait_for_function(
        "document.querySelector('#flash-editor-match-image').getContext('2d').getImageData(0,0,1,1).data[0]>140"
    )
    page.locator("#flash-editor-match-play").click()
    expect(slider).to_have_value("12")
    expect(page.locator("#flash-editor-match-play")).to_have_attribute("aria-label", "Play demo stage")
    page.wait_for_timeout(250)
    expect(slider).to_have_value("12")
    page.locator("#flash-editor-match-loop").click()
    page.locator("#flash-editor-match-play").click()
    page.wait_for_function("Number(document.querySelector('#flash-editor-match-position').value)===10")
    page.wait_for_function("Number(document.querySelector('#flash-editor-match-position').value)<7")
    page.locator("#flash-editor-match-play").click()
    paused = slider.input_value()
    camera["frame"] = 2
    page.wait_for_function("flashLive.packet?.frame===2")
    expect(slider).to_have_value(paused)
    # Changing stages retains the user's placement, pauses, and shows the new reference.
    position = panel.bounding_box()
    page.locator("#flash-editor-stage-next").click()
    expect(slider).to_have_attribute("min", "18")
    expect(page.locator("#flash-editor-match-play")).to_be_disabled()
    assert panel.bounding_box()["x"] == pytest.approx(position["x"], abs=1)
    # Resize and deliberately drag past the edges: the entire panel stays reachable.
    page.set_viewport_size({"width": 720, "height": 700})
    box = header.bounding_box()
    page.mouse.move(box["x"] + 25, box["y"] + 15)
    page.mouse.down()
    page.mouse.move(2000, 2000, steps=5)
    page.mouse.up()
    moved = widget.bounding_box()
    assert moved["x"] + moved["width"] <= 720 - 7
    assert moved["y"] + moved["height"] <= 700 - 7
    # The panel can also cross the viewer's top boundary into the rest of the window.
    box = header.bounding_box()
    page.mouse.move(box["x"] + 25, box["y"] + 15)
    page.mouse.down()
    page.mouse.move(50, 15, steps=5)
    page.mouse.up()
    moved = widget.bounding_box()
    assert moved["y"] < viewer.bounding_box()["y"] - 20
    page.locator("#flash-editor-match-close").click()
    collapsed_again = widget.bounding_box()
    assert collapsed_again["x"] == pytest.approx(moved["x"], abs=1)
    assert collapsed_again["y"] + collapsed_again["height"] == pytest.approx(
        moved["y"] + moved["height"], abs=1
    )
    controls = page.locator("#flash-editor-view-controls #flash-live-view-mode")
    assert controls.locator("button").all_text_contents() == ["2D", "3D", "Depth"]
    controls.get_by_role("button", name="3D", exact=True).click()
    expect(page.locator("#flash-live-scene")).to_be_visible()
    controls.get_by_role("button", name="Depth", exact=True).click()
    assert page.evaluate("flashLive.view") == "depth"
    page.get_by_role("button", name="Data", exact=True).click()
    assert page.locator("#flash-editor-view-controls #flash-live-view-mode").count() == 0
    assert page.locator("#flash-live-panel > .flash-viewer-toolbar #flash-live-view-mode").count() == 1
    assert not any("/execution/" in url or url.endswith("/preview/start") for url in posts)
    assert errors == []

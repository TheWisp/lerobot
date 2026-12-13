"""Exercise picker commands through the running worker's actual frame loop."""

import json
from queue import Queue
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.policies.flash import live_surface_worker as worker
from lerobot.policies.flash.observations import RGBDFrame


@pytest.mark.parametrize("clicked_frame", [2, 3, 0], ids=["delayed-display", "current-display", "expired"])
@pytest.mark.parametrize("tracking_method", ["surface", "mose3"])
def test_reselect_after_tracking_uses_processed_frame_and_bad_click_does_not_pause(
    tmp_path,
    monkeypatch,
    clicked_frame,
    tracking_method,
    rgbd_assistance=True,
    toggle_assistance=False,
    fail_depth=False,
    toggle_memory=False,
    toggle_debug=False,
):
    from lerobot.cameras import realsense
    from lerobot.gui import flash_live_scene
    from lerobot.overlays import adapters

    # Fake only hardware/model producers. Keep the worker loop, command routing,
    # frame cache, click validation, selection reset and packet encoding real.
    frames = {
        i: RGBDFrame(
            i,
            np.full((8, 10, 3), i, np.uint8),
            np.full((8, 10), 0.4 + i / 1000, np.float32),
            np.array([[10, 0, 5], [0, 10, 4], [0, 0, 1]], float),
            1.0,
            np.eye(4),
            float(i),
            float(i) + 0.1,
            "test",
        )
        for i in range(1, 5)
    }
    current = [1]
    commands = Queue()
    stop = Event()
    states, sessions, processed = [], [], []
    references = []
    depth_loads, context_strategies = [], []
    debug_enabled = []
    waits = [0]

    class BoundedStop:
        # A broken paused loop should fail an assertion rather than hang pytest.
        def is_set(self):
            return stop.is_set()

        def set(self):
            stop.set()

        def wait(self, timeout):
            waits[0] += 1
            if waits[0] > 10:
                stop.set()
            return stop.is_set()

    event_calls = [0]

    def event():
        event_calls[0] += 1
        return BoundedStop() if event_calls[0] == 1 else Event()

    intr = SimpleNamespace(fx=10, fy=10, ppx=5, ppy=4)
    profile = SimpleNamespace(
        get_intrinsics=lambda: intr,
        width=lambda: 10,
        height=lambda: 8,
        fps=lambda: 30,
        format=lambda: "test",
    )
    profile.as_video_stream_profile = lambda: profile
    camera = SimpleNamespace(
        is_connected=True,
        connect=lambda: None,
        disconnect=lambda: None,
        depth_processing={},
        rs_profile=SimpleNamespace(
            get_stream=lambda *_: profile,
            get_device=lambda: SimpleNamespace(
                first_depth_sensor=lambda: SimpleNamespace(get_depth_scale=lambda: 0.001)
            ),
        ),
    )

    class DepthStream:
        error = None

        def __init__(self, *args, **kwargs):
            self.enabled = True

        def set_enabled(self, enabled):
            self.enabled = enabled

        def start(self):
            pass

        def snapshot(self):
            assert self.enabled, "A disabled depth branch must not be consumed"
            return frames[current[0]], float(current[0])

        def join(self, **kwargs):
            pass

    class Session:
        method = "group_growing"

        def __init__(self, settings, source, *args):
            self.mask_source = source
            self.closed = False
            self.reference_frame = None
            sessions.append(self)

        def measure_masks(self, frame):
            assert not self.closed
            return frame.frame_id, {}

        def set_graph(self, graph, *, reference_frame_transform):
            assert callable(reference_frame_transform)
            self.graph = graph

        def set_context_strategy(self, strategy):
            self.context_strategy = strategy

        def step(self, frame, **kwargs):
            assert not self.closed
            processed.append(frame)
            if tracking_method == "mose3":
                context_strategies.append(self.context_strategy)
                debug_enabled.append(self.input_debug.expires > 0)
            if self.reference_frame is None:
                self.reference_frame = frame.frame_id
            objects = {
                "object": {
                    "name": "selected object",
                    "anchors": [{"id": "object:1", "label": "1", "xy": [4, 4], "visible": True}],
                    "diagnostics": {"reference_frame": self.reference_frame},
                }
            }
            return {"frame": frame.frame_id, "objects": objects, "mask_ms": 0.0, "processing_ms": 0.1}, {}, {}

        def close(self):
            self.closed = True

    write_snapshot = worker.write_snapshot

    def snapshot(path, value):
        write_snapshot(path, value)
        if path.name != "state.json":
            return
        states.append(value)
        if value["status"] == "preview_model":
            commands.put({"id": "first", "action": "select", "point": [4, 4], "frame_id": 1})
        elif value["status"] == "tracking":
            reference = value.get("live_reference")
            if reference and (not references or reference["key"] != references[-1]["key"]):
                references.append(json.loads((tmp_path / "reference.json").read_text()))
            if toggle_debug and len(processed) < 3:
                commands.put({"id": "debug-view", "action": "mose3_inputs", "enabled": len(processed) == 1})
            elif toggle_memory and len(processed) < 4:
                commands.put(
                    {
                        "id": f"memory-{len(processed)}",
                        "action": "retain_visible_frame",
                        "enabled": len(processed) != 2,
                    }
                )
            elif toggle_assistance and len(processed) < 4:
                commands.put(
                    {
                        "id": f"toggle-{len(processed)}",
                        "action": "rgbd_assistance",
                        "enabled": len(processed) != 2,
                    }
                )
            elif len(processed) == 3:
                commands.put({"id": "second", "action": "select", "point": [6, 5], "frame_id": clicked_frame})
            if len(processed) >= 4:
                stop.set()
            else:
                current[0] += 1

    monkeypatch.setattr(worker, "Event", event)
    monkeypatch.setattr(worker, "Queue", lambda **_: commands)
    monkeypatch.setattr(
        worker, "Thread", lambda **_: SimpleNamespace(start=lambda: None, join=lambda **_: None)
    )
    monkeypatch.setattr(worker.signal, "signal", lambda *_: None)
    monkeypatch.setattr(worker, "_freeze_startup_heap", lambda: None)

    def load_depth(_):
        assert rgbd_assistance or toggle_assistance, "Unassisted MoSE3 must not load a depth model"
        depth_loads.append(True)
        if fail_depth:
            raise RuntimeError("Fixture depth load failed")
        return object()

    monkeypatch.setattr(worker, "make_depth_source", load_depth)
    monkeypatch.setattr(worker, "needs_stereo_pair", lambda _: False)
    monkeypatch.setattr(worker, "LiveDepthStream", DepthStream)
    monkeypatch.setattr(
        worker, "make_live_session", lambda method, *args, graph, window_images: Session(*args)
    )
    monkeypatch.setattr(
        worker, "LatestRGBDFrameStore", lambda: SimpleNamespace(snapshot=lambda: frames[current[0]])
    )
    monkeypatch.setattr(worker, "load_tracking_model", lambda *args: None)
    monkeypatch.setattr(worker, "write_snapshot", snapshot)
    monkeypatch.setattr(realsense, "RealSenseCamera", lambda _: camera)
    monkeypatch.setattr(
        adapters,
        "Sam3TrackByDetectionAdapter",
        lambda **_: SimpleNamespace(set_control=lambda _: None, reset=lambda: None),
    )
    monkeypatch.setattr(
        flash_live_scene,
        "live_scene_result",
        lambda frame, live, row, *args, **kwargs: (flash_live_scene.encode_rgbd_scene(frame, row), None),
    )
    worker.run(
        tmp_path,
        {
            "serial": "test",
            "width": 10,
            "height": 8,
            "fps": 30,
            "preview_fps": 15,
            "depth_source": "foundation_stereo",
            "tracking_method": tracking_method,
            "rgbd_assistance": rgbd_assistance,
            **(
                {"initial_selection": {"id": "first", "action": "select", "prompt": "toy"}}
                if not rgbd_assistance
                else {}
            ),
            "pipeline_settings": {
                "config": {"compiled_surface_fit": False, "reuse_surface_search": False},
                "shared_matching": {"backend": "lk"},
            },
        },
    )
    errors = [s for s in states if s["status"] == "error"]
    assert len(processed) == 4, "A picker command must not freeze the existing processed stream"
    if toggle_memory:
        assert not errors and len(sessions) == 1
        assert context_strategies == ["recent", "visible_memory", "recent", "visible_memory"]
        tracking_states = [s for s in states if s["status"] == "tracking"]
        assert [s["frame_id"] for s in tracking_states] == [1, 2, 3, 4]
        assert [s["context_memory"]["enabled"] for s in tracking_states] == [False, True, False, True]
        assert states[-1]["context_memory"]["request_id"] == "memory-3"
        assert [r["frame"] for r in references] == [1]
        assert not depth_loads
    elif toggle_assistance:
        assert not errors and len(sessions) == 1
        tracking_states = [s for s in states if s["status"] == "tracking"]
        expected = [False, not fail_depth, False, not fail_depth]
        assert [s["capabilities"]["depth"] for s in tracking_states] == expected
        assert [s["timings"]["depth_ms"] > 0 for s in tracking_states] == expected
        assert [r["frame"] for r in references] == [1]
        assert len(depth_loads) == (2 if fail_depth else 1)
        assert [s["frame_id"] for s in tracking_states] == [1, 2, 3, 4]
        assert bool(states[-1]["assistance"]["error"]) == fail_depth
    elif clicked_frame:
        assert not errors
        assert len(sessions) == 2
        # The replacement gets precisely the shown RGB and MODEL depth, even
        # when the producer is newer. Never substitute the raw sensor depth.
        assert processed[-1] is frames[clicked_frame]
        assert sessions[-1].mask_source.seed_points_by_role == {"object": (6, 5)}
    else:
        assert len(errors) == 1 and "no longer available" in errors[0]["message"]
        assert len(sessions) == 1
        assert processed[-1] is frames[4]
    assert states[-1]["status"] == "tracking"
    if toggle_debug:
        assert debug_enabled == [False, True, False, False]
        assert [s["command_id"] for s in states if s["status"] == "tracking"] == ["first"] * 3 + ["second"]
    assert states[-1]["capabilities"]["depth"] == ((not fail_depth) if toggle_assistance else rgbd_assistance)
    if not rgbd_assistance and not toggle_assistance:
        assert all(s["depth_source"] == "sensor" for s in states)
    rates = [s["timings"]["processed_fps"] for s in states if s["status"] == "tracking"]
    assert rates[0] is None
    assert all(rate <= 1 for rate in rates if rate is not None), "Include the source's one-second cadence"
    if tracking_method == "mose3":
        assert [r["frame"] for r in references] == (
            [1, clicked_frame] if clicked_frame and not (toggle_assistance or toggle_memory) else [1]
        )
        assert references[-1]["snapshot"]["frame_id"] == (
            clicked_frame if clicked_frame and not (toggle_assistance or toggle_memory) else 1
        )
        assert states[-1]["live_reference"]["key"] == references[-1]["key"]
        assert len({r["key"] for r in references}) == len(references)
    else:
        assert not references
    assert any(s["status"] == "processed" for s in states) == (tracking_method == "surface")
    loading = [s["message"] for s in states if s["status"] == "loading_models"]
    assert loading.count("Loading tracking model…") == 1
    assert loading.count("Loading SAM object detection and segmentation…") == 1
    assert loading.count("Finding the selected object…") == len(sessions)
    assert loading.count("Computing the first tracking result…") == len(sessions)


def test_unassisted_worker_tracks_raw_frames_without_loading_depth(tmp_path, monkeypatch):
    test_reselect_after_tracking_uses_processed_frame_and_bad_click_does_not_pause(
        tmp_path, monkeypatch, 3, "mose3", rgbd_assistance=False
    )


def test_live_memory_switch_preserves_session_and_camera_frames(tmp_path, monkeypatch):
    test_reselect_after_tracking_uses_processed_frame_and_bad_click_does_not_pause(
        tmp_path, monkeypatch, 3, "mose3", rgbd_assistance=False, toggle_memory=True
    )


def test_live_input_debug_switch_preserves_selection_and_camera_frames(tmp_path, monkeypatch):
    test_reselect_after_tracking_uses_processed_frame_and_bad_click_does_not_pause(
        tmp_path, monkeypatch, 3, "mose3", rgbd_assistance=False, toggle_debug=True
    )


@pytest.mark.parametrize("fail_depth", [False, True])
def test_live_assistance_preserves_session_and_camera_frames(tmp_path, monkeypatch, fail_depth):
    test_reselect_after_tracking_uses_processed_frame_and_bad_click_does_not_pause(
        tmp_path,
        monkeypatch,
        0,
        "mose3",
        rgbd_assistance=False,
        toggle_assistance=True,
        fail_depth=fail_depth,
    )


def test_reported_rate_counts_capture_and_completion_intervals():
    # A 30 Hz camera with 1 ms compute must report 30, never the 1000 Hz
    # inverse compute time. Repeated reads of the same frame do not count.
    rate = worker.ProcessedFrameRate()
    for i in range(61):
        frame = SimpleNamespace(frame_id=i, source_time_s=i / 30)
        fps = rate.add(frame, i / 30 + 0.001)
        assert fps == (pytest.approx(30) if i else None)
        assert rate.add(frame, i / 30 + 0.002) is None
    # Processing stalls count even when the next camera frame was captured
    # immediately. Only three distinct results were delivered in this second.
    rate = worker.ProcessedFrameRate()
    assert rate.add(SimpleNamespace(frame_id=0, source_time_s=0), 1) is None
    assert rate.add(SimpleNamespace(frame_id=1, source_time_s=1 / 30), 1.5) == 2
    assert rate.add(SimpleNamespace(frame_id=2, source_time_s=2 / 30), 2) == 2
    # A buffered burst cannot imply a faster camera cadence either.
    rate = worker.ProcessedFrameRate()
    rate.add(SimpleNamespace(frame_id=0, source_time_s=0), 1)
    assert rate.add(SimpleNamespace(frame_id=1, source_time_s=1 / 30), 1.001) == 30

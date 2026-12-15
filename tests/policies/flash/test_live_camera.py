"""Live FLASH on a ZED, against the SDK stand-in the ZED driver's own tests use.

The camera driver, the live-camera adapter, the worker's capture thread, frame
store, selection, packet encoding and rolling recording are the production
paths. Only the SDK, the segmentation model and the tracking session are fakes.
"""

from queue import Queue
from threading import Event, Timer
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.policies.flash import live_surface_worker as worker
from lerobot.policies.flash.live_camera import demo_recording, open_live_camera, worker_fields
from lerobot.policies.flash.live_surface_io import tracker_depth_layout
from lerobot.policies.flash.observations import RGBDFrame
from lerobot.policies.flash.tracking_history import decode_record, read_index, read_packet
from tests.cameras.test_zed import CX, CY, FX, FY, SERIAL, H, W, fake_sdk  # noqa: F401

PINHOLE = [[FX, 0, CX], [0, FY, CY], [0, 0, 1]]


def zed_config(**camera):
    return {
        "camera_type": "zed",
        "serial": str(SERIAL),
        "width": W,
        "height": H,
        "fps": 30,
        "camera": camera,
    }


def test_zed_opens_as_the_left_eye_with_the_profiles_own_depth_settings(fake_sdk):  # noqa: F811
    # The profile publishes both eyes and no depth for ordinary recording; live
    # FLASH still needs the left eye with depth, computed in the profile's mode.
    profile = {"depth_mode": "neural", "fill_holes": True, "stereo_split": True, "use_depth": False}
    camera = open_live_camera(zed_config(**profile, record_depth=True), stereo_pair=False)
    opened = camera.camera.config
    assert (opened.depth_mode, opened.fill_holes) == ("neural", True)
    assert (opened.stereo_split, opened.use_depth) == (False, True)
    heard = []
    camera.listen(lambda *grab: heard.append(grab))
    camera.connect()
    try:
        np.testing.assert_allclose(camera.intrinsics, PINHOLE)
        streams, stereo_geometry = camera.streams()
        first, second = camera.read(1000), camera.read(1000)
    finally:
        camera.disconnect()
    assert stereo_geometry is None
    assert streams["color"] == {"width": W, "height": H, "fps": 30, "format": "rectified left eye"}
    assert streams["depth_m_per_unit"] == 0.001
    assert (first.sequence, second.sequence) == (0, 1)
    assert second.captured_s > first.captured_s
    for grab in (first, second):
        frame = RGBDFrame(
            grab.sequence,
            grab.rgb,
            tracker_depth_layout(grab.rgb, grab.depth),
            camera.intrinsics,
            camera.depth_m_per_unit,
            np.eye(4),
            grab.captured_s,
            grab.captured_s,
            "camera_native",
            grab.depth_processing,
            grab.depth_filter_revision,
        )
        assert frame.metric_depth()[0, -1] == pytest.approx(1.5)  # the stand-in's 1500 mm
        assert not frame.depth[:, :100].any()  # unmeasured stays unmeasured
        assert int(grab.rgb[0, 0, 2]) == int(grab.depth[-1, -1, 0]) % 256  # colour and depth of one grab
    assert first.depth_processing == {"spatial": False, "temporal": False, "hole_filling": True}
    # The recording hook hears each grab once, under the sequence the reader got.
    assert [(grab[4], grab[3]) for grab in heard] == [
        (first.sequence, first.captured_s),
        (second.sequence, second.captured_s),
    ]
    assert heard[0][0] is first.rgb and heard[0][1] is first.depth


def test_zed_refuses_what_only_a_realsense_provides(fake_sdk):  # noqa: F811
    with pytest.raises(ValueError, match="stereo pair needs a RealSense"):
        open_live_camera(zed_config(), stereo_pair=True)
    with pytest.raises(ValueError, match="no RealSense depth filters"):
        open_live_camera(zed_config() | {"depth_processing": {"spatial": True}}, stereo_pair=False)
    camera = open_live_camera(zed_config(), stereo_pair=False)
    with pytest.raises(ValueError, match="fixed when the camera opens"):
        camera.set_depth_processing(spatial=True, temporal=False, hole_filling=False)
    with pytest.raises(ValueError, match="needs an RGB-D camera"):
        open_live_camera({"camera_type": "opencv"}, stereo_pair=False)


def test_a_profile_camera_maps_to_worker_fields_and_to_what_a_demo_records():
    from lerobot.gui.api.flash_tracking import TrackingStart

    zed = {"type": "zed", "serial_number": SERIAL, "width": W, "height": H, "depth_mode": "neural"}
    realsense = {"type": "intelrealsense", "serial_number_or_name": "152", "width": 848, "height": 480}
    webcam = {"type": "opencv", "index_or_path": 0, "width": 640, "height": 480}
    # A camera without its own rate runs at the editor's; one with a rate keeps it.
    assert worker_fields(zed | {"fps": 60, "stereo_split": True}, 30) == {
        "camera_type": "zed",
        "serial": str(SERIAL),
        "camera": {"depth_mode": "neural"},
        "width": W,
        "height": H,
        "fps": 60,
    }
    assert worker_fields(realsense, 30) == {
        "camera_type": "intelrealsense",
        "serial": "152",
        "width": 848,
        "height": 480,
        "fps": 30,
    }
    for camera in (zed, realsense):
        started = TrackingStart(**worker_fields(camera, 30))  # the endpoint's own validation
        assert started.camera_type == camera["type"]
    with pytest.raises(ValueError, match="needs an RGB-D camera"):
        worker_fields(webcam, 30)
    with pytest.raises(ValueError, match="width and height"):
        worker_fields({"type": "zed", "serial_number": SERIAL}, 30)

    assert demo_recording(zed | {"stereo_split": True}) == zed | {"use_depth": True, "stereo_split": False}
    recorded = demo_recording(realsense | {"record_depth": True, "enable_spatial": True})
    assert recorded["use_depth"] and recorded["enable_infrared"]
    assert not any(recorded[key] for key in ("enable_decimation", "enable_spatial", "enable_hole_filling"))
    assert "record_depth" not in recorded
    assert demo_recording(webcam) is webcam


def test_worker_tracks_and_records_the_frames_a_zed_grabs(tmp_path, monkeypatch, fake_sdk):  # noqa: F811
    from lerobot.gui import flash_live_scene
    from lerobot.overlays import adapters

    commands, stop = Queue(), Event()
    states, processed, asked = [], [], []

    class Session:
        method = "group_growing"

        def __init__(self, settings, source, *args):
            self.mask_source = source

        def measure_masks(self, frame):
            return frame.frame_id, {}

        def step(self, frame, **kwargs):
            processed.append(frame)
            return {"frame": frame.frame_id, "objects": {}, "mask_ms": 0.0, "processing_ms": 0.1}, {}, {}

        def close(self):
            pass

    write_snapshot = worker.write_snapshot

    def snapshot(path, value):
        write_snapshot(path, value)
        if path.name == "preview.json" and not asked:
            # The capture thread has published a camera frame: name an object, as the operator would.
            asked.append(value["frame_id"])
            commands.put({"id": "pick", "action": "select", "prompt": "ring"})
        elif path.name == "state.json":
            states.append(value)
            if value["status"] == "error" or (value["status"] == "tracking" and len(processed) >= 3):
                stop.set()

    capture_thread = worker.Thread

    def thread(**kwargs):
        # The capture thread is real. The other one reads stdin, which a test run does not own.
        if kwargs.get("name") == "flash-live-capture":
            return capture_thread(**kwargs)
        return SimpleNamespace(start=lambda: None, join=lambda **_: None)

    monkeypatch.setattr(worker, "Thread", thread)
    monkeypatch.setattr(worker, "Queue", lambda **_: commands)
    monkeypatch.setattr(worker.signal, "signal", lambda *_: None)
    monkeypatch.setattr(worker, "_freeze_startup_heap", lambda: None)
    monkeypatch.setattr(worker, "write_snapshot", snapshot)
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
    watchdog = Timer(60, stop.set)  # a worker that never tracks fails below instead of hanging
    watchdog.start()
    try:
        worker.run(
            tmp_path,
            zed_config(depth_mode="neural")
            | {
                "preview_fps": 15,
                "depth_source": "sensor",
                "history_directory": str(tmp_path / "camera"),
                "pipeline_settings": {
                    "config": {"compiled_surface_fit": False, "reuse_surface_search": False},
                    "shared_matching": {"backend": "lk"},
                },
            },
            session_factory=Session,
            stop_event=stop,
        )
    finally:
        watchdog.cancel()
    assert not [state for state in states if state["status"] == "error"]
    assert states[-1]["status"] == "tracking" and len(processed) >= 3
    assert states[-1]["camera_streams"]["depth"]["format"] == "ZED neural, uint16 mm"
    identities = [frame.frame_id for frame in processed]
    assert identities == sorted(set(identities))
    for frame in processed:
        np.testing.assert_allclose(frame.intrinsics, PINHOLE)
        assert frame.depth_m_per_unit == 0.001
        assert frame.rgb.shape == (H, W, 3) and frame.depth.shape == (H, W) and frame.depth.dtype == np.uint16
        assert int(frame.rgb[0, 0, 2]) == int(frame.depth[-1, -1]) % 256
        assert frame.source_time_s <= frame.available_time_s
    # The run's camera recording holds those same measured frames with the ZED's calibration.
    recorded = {row["frame"] for row in read_index(tmp_path / "camera")["frames"]}
    assert set(identities) <= recorded
    saved = decode_record(read_packet(tmp_path / "camera", identities[-1]))[0]
    np.testing.assert_array_equal(saved.rgb, processed[-1].rgb)
    np.testing.assert_array_equal(saved.depth, processed[-1].depth)
    np.testing.assert_allclose(saved.intrinsics, PINHOLE)
    assert saved.depth_m_per_unit == 0.001

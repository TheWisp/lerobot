"""History must preserve the real RGB-D evidence without slowing or mutating tracking."""

import asyncio
import gzip
import json
import shutil
import struct
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
import zstandard as zstd

from benchmarks.flash_experiment_inputs import decode_mask
from lerobot.gui.flash_live_scene import encode_rgbd_scene, frame_evidence, scene_depth
from lerobot.policies.flash.result_record import result_summary
from lerobot.policies.flash.rollout_recording import RunJournal
from lerobot.policies.flash.tracking_history import (
    RollingHistory,
    capture_packet,
    decode_record,
    export_episode,
    read_index,
    read_packet,
    save_window,
)
from tests.policies.flash.test_shared_image_tracking import frame


def packet(index, dependencies=()):
    measured = replace(frame(index), source_time_s=float(index), available_time_s=float(index))
    mask = np.ones(measured.depth.shape, bool)
    mask[10:20, 30:40] = False  # Interior holes must survive, not just the outline.
    row = {"frame": index, "time_s": float(index), "objects": {"object": {"group_growing": None}}}
    return encode_rgbd_scene(
        measured,
        {
            "frame": index,
            "time_s": float(index),
            **frame_evidence(row, {"object": mask}),
            "objects": {
                "object": {
                    "name": "test",
                    "status": "lost",
                    "surface": [],
                    "axis_points": [],
                    "diagnostics": {"surface_frames_used": list(dependencies)},
                }
            },
        },
    )


def new_history(path, **kwargs):
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps({"settings": "exact run configuration"}))
    return RollingHistory(path, reserve_bytes=0, **kwargs)


def submit(history, *indices):
    for i in indices:
        history.submit(packet(i))
        history.queue.join()


def test_viewer_jpeg_does_not_change_lossless_camera_capture():
    measured = frame(4)
    viewer = encode_rgbd_scene(measured, {"frame": 4}, rgb_format="jpeg")
    n = struct.unpack("<I", viewer[:4])[0]
    header = json.loads(viewer[4 : 4 + n])
    assert header["rgb_format"] == "jpeg"
    assert viewer[4 + n + header["depth_bytes"] : 4 + n + header["depth_bytes"] + 2] == b"\xff\xd8"
    restored, _, _, _ = decode_record(capture_packet(measured))
    np.testing.assert_array_equal(restored.rgb, measured.rgb)
    np.testing.assert_array_equal(restored.depth, measured.depth)


def test_rolling_frames_and_saved_window_preserve_exact_evidence(tmp_path):
    recent = tmp_path / "recent"
    history = new_history(recent, seconds=2)
    submit(history, 0, 1, 2)
    saved = tmp_path / save_window(recent, tmp_path)
    submit(history, 3, 4, 5)
    history.close()
    assert [r["frame"] for r in read_index(recent)["frames"]] == [3, 4, 5]
    assert [r["frame"] for r in read_index(saved)["frames"]] == [0, 1, 2]
    shutil.rmtree(recent)  # Starting another session cannot erase a saved window.
    restored = read_packet(saved, 1)
    assert restored == packet(1)
    restored_frame, restored_masks, result, _ = decode_record(restored)
    np.testing.assert_array_equal(restored_frame.rgb, frame(1).rgb)
    np.testing.assert_array_equal(restored_frame.metric_depth(), frame(1).metric_depth())
    assert result["frame"] == restored_frame.frame_id == 1
    assert not restored_masks["object"][12, 32]
    n = struct.unpack("<I", restored[:4])[0]
    header = json.loads(restored[4 : 4 + n])
    mask = decode_mask(header["masks_rle"]["object"], (96, 128))
    assert mask.sum() == 96 * 128 - 100
    assert header["result"]["objects"]["object"]["group_growing"] is None
    assert json.loads((saved / "config.json").read_text())["settings"] == "exact run configuration"


def test_filter_revision_is_preserved_in_raw_history_and_saved_episode(tmp_path):
    from lerobot.policies.flash.tracking_history import capture_packet

    measured = replace(
        frame(7),
        source_time_s=7.0,
        available_time_s=7.0,
        depth_processing={"spatial": True, "temporal": False, "hole_filling": True},
        depth_filter_revision=4,
    )
    history = new_history(tmp_path / "recent")
    history.submit_frame(measured)
    history.queue.join()
    history.close()
    row = read_index(history.directory)["frames"][0]
    assert row["depth_processing"] == measured.depth_processing
    assert row["depth_filter_revision"] == 4
    restored, _, _, _ = decode_record(read_packet(history.directory, 7))
    assert restored.depth_processing == measured.depth_processing
    assert restored.depth_filter_revision == 4
    assert decode_record(capture_packet(measured))[0].depth_processing == measured.depth_processing

    # Processing results are attached later. They must not rewrite provenance
    # captured with the camera frame, even if a stale result reports otherwise.
    overlay = history.directory / "0000000007.overlay.json"
    overlay.write_text(json.dumps({"depth_processing": {"spatial": False}, "depth_filter_revision": 99}))
    restored, _, _, _ = decode_record(read_packet(history.directory, 7))
    assert restored.depth_processing == measured.depth_processing
    assert restored.depth_filter_revision == 4

    root = export_episode(history.directory)
    source = json.loads((root / "flash" / "v1" / "source_frames.json").read_text())["frames"][0]
    assert source["depth_processing"] == measured.depth_processing
    assert source["depth_filter_revision"] == 4


def test_pre_filter_depth_survives_recent_history_and_episode(tmp_path):
    from lerobot.policies.flash.tracking_history import capture_packet

    measured = replace(frame(8), source_time_s=8.0, available_time_s=8.0)
    before = measured.depth.copy()
    before[4, 5] = 0
    measured = replace(
        measured,
        depth_before_filters=before,
        depth_processing={"spatial": False, "temporal": False, "hole_filling": True},
    )
    restored, _, _, _ = decode_record(capture_packet(measured))
    np.testing.assert_array_equal(restored.depth, measured.depth)
    np.testing.assert_array_equal(restored.depth_before_filters, before)

    history = new_history(tmp_path / "recent")
    history.submit_frame(measured)
    unfiltered = replace(
        measured,
        frame_id=9,
        source_time_s=9.0,
        available_time_s=9.0,
        depth_before_filters=None,
        depth_processing={"spatial": False, "temporal": False, "hole_filling": False},
    )
    history.submit_frame(unfiltered)
    history.queue.join()
    history.close()
    restored, _, _, _ = decode_record(read_packet(history.directory, 8))
    np.testing.assert_array_equal(restored.depth_before_filters, before)

    from lerobot.policies.flash.local_dataset import LocalDataset

    root = export_episode(history.directory)
    dataset = LocalDataset(f"local/flash-{history.directory.name}", root=root)
    np.testing.assert_array_equal(
        np.asarray(dataset[0]["observation.images.camera_depth_before_filters"])[0], before
    )
    np.testing.assert_array_equal(
        np.asarray(dataset[1]["observation.images.camera_depth_before_filters"])[0], unfiltered.depth
    )


def test_model_depth_and_stereo_pair_stay_separate_from_raw_camera_record(tmp_path):
    raw = replace(
        frame(10),
        source_time_s=10.0,
        available_time_s=10.0,
        infrared_left=np.full((96, 128), 31, np.uint8),
        infrared_right=np.full((96, 128), 41, np.uint8),
    )
    model_depth = raw.depth.copy()
    model_depth[5, 6] += 7
    model_frame = replace(raw, depth=model_depth, depth_before_filters=raw.depth)
    overlay = encode_rgbd_scene(
        model_frame,
        {
            "frame": 10,
            "time_s": 10.0,
            "depth_source": "foundation_stereo",
            "objects": {},
            "scene_group_tracks": [],
            "masks_rle": {},
            "result": {},
        },
    )
    history = new_history(tmp_path / "recent")
    history.submit_frame(raw)
    history.queue.join()
    history.attach_result(overlay)
    history.queue.join()
    history.close()

    packet = read_packet(history.directory, 10)
    n = struct.unpack("<I", packet[:4])[0]
    header = json.loads(packet[4 : 4 + n])
    assert header["depth_source"] == "sensor"
    assert header["tracking_depth_source"] == "foundation_stereo"
    assert header["model_depth_bytes"] == model_depth.size * 4
    restored, _, _, _ = decode_record(packet)
    np.testing.assert_array_equal(restored.depth, raw.depth)
    np.testing.assert_array_equal(restored.infrared_left, raw.infrared_left)
    np.testing.assert_array_equal(restored.infrared_right, raw.infrared_right)
    offset = (
        4 + n + header["depth_bytes"] + header["depth_before_filter_bytes"] + 2 * header["infrared_bytes"]
    )
    model = np.frombuffer(packet[offset : offset + header["model_depth_bytes"]], "<f4")
    np.testing.assert_allclose(model.reshape(raw.depth.shape), model_frame.metric_depth())

    saved = tmp_path / save_window(history.directory, tmp_path)
    assert (saved / "0000000010.model_depth.zst").is_file()
    from benchmarks.flash_clip_replay import recorded_tracker_input

    replay_frame, _, _ = recorded_tracker_input(saved, read_index(saved)["frames"][0])
    np.testing.assert_allclose(replay_frame.metric_depth(), model_frame.metric_depth())
    assert replay_frame.source_time_s == raw.source_time_s
    from lerobot.policies.flash.local_dataset import LocalDataset

    root = export_episode(saved)
    dataset = LocalDataset(f"local/flash-{saved.name}", root=root)
    np.testing.assert_array_equal(
        np.asarray(dataset[0]["observation.images.camera_depth_model"])[0], model_depth
    )
    assert "observation.images.camera_infrared_left" in dataset.meta.video_keys
    assert "observation.images.camera_infrared_right" in dataset.meta.video_keys


def test_variable_rate_processed_frames_keep_source_ids_depth_and_sam_together(tmp_path, monkeypatch):
    from lerobot.policies.flash.local_dataset import LocalDataset

    clock = iter([10.07, 10.26, 10.31])
    history = new_history(tmp_path / "recent")
    captures = [replace(frame(i), source_time_s=10 + i / 30, available_time_s=10 + i / 30) for i in range(3)]
    for captured in captures:
        history.submit_frame(captured)
    history.queue.join()
    first_model = replace(captures[0], depth=captures[0].depth.copy() + 3)
    last_model = replace(captures[2], depth=captures[2].depth.copy() + 5)
    mask = np.zeros(captures[2].depth.shape, bool)
    mask[10:20, 30:40] = True
    with monkeypatch.context() as patch:
        patch.setattr("lerobot.policies.flash.tracking_history.time.perf_counter", lambda: next(clock))
        history.attach_processed_frame(first_model, "foundation_stereo")
        history.attach_processed_frame(last_model, "foundation_stereo", complete=False)
        history.attach_processed_frame(last_model, "foundation_stereo", masks={"cube": mask})
    history.queue.join()
    history.close()

    rows = read_index(history.directory)["frames"]
    assert [r["frame"] for r in rows] == [0, 1, 2]
    assert [r["frame"] for r in rows if "processed_depth_source" in r] == [0, 2]
    assert rows[2]["sam_ready_time_s"] == 10.31
    assert rows[2]["processed_ready_time_s"] == 10.31
    for i in (0, 2):
        captured_packet = read_packet(history.directory, i)
        n = struct.unpack("<I", captured_packet[:4])[0]
        header = json.loads(captured_packet[4 : 4 + n])
        assert header["depth_source"] == "sensor"  # Raw camera provenance is unchanged.
        assert header["processed_depth_source"] == "foundation_stereo"
        assert header["model_depth_bytes"] == captures[i].depth.size * 4
        restored, masks, _, _ = decode_record(captured_packet)
        np.testing.assert_array_equal(restored.depth, captures[i].depth)
        if i == 2:
            np.testing.assert_array_equal(masks["cube"], mask)
    from lerobot.policies.flash.tracking_history import read_processed_frame

    recent_processed = read_processed_frame(history.directory, 2)
    with pytest.raises(FileNotFoundError):
        read_processed_frame(history.directory, 1)
    header_size = struct.unpack("<I", recent_processed[:4])[0]
    recent_header = json.loads(recent_processed[4 : 4 + header_size])
    assert recent_header["source_frame_id"] == 2
    assert recent_header["masks_rle"]
    np.testing.assert_array_equal(
        np.frombuffer(recent_processed[4 + header_size :], "<f4").reshape(mask.shape),
        last_model.metric_depth(),
    )
    unprocessed = read_packet(history.directory, 1)
    n = struct.unpack("<I", unprocessed[:4])[0]
    assert "model_depth_bytes" not in json.loads(unprocessed[4 : 4 + n])

    # The fit completes after depth and SAM. A replay must not show it early.
    recent_directory = history.directory
    with monkeypatch.context() as patch:
        patch.setattr("lerobot.policies.flash.tracking_history.time.perf_counter", lambda: 10.41)
        tracking_history = new_history(tmp_path / "tracking")
        tracking_history.submit_frame(captures[2])
        tracking_history.queue.join()
        tracking_history.attach_processed_frame(captures[2], "sensor")
        tracking_history.attach_result(packet(2))
        tracking_history.queue.join()
        tracking_history.close()
    assert read_index(tracking_history.directory)["frames"][0]["tracking_ready_time_s"] == 10.41

    saved = tmp_path / save_window(recent_directory, tmp_path)
    assert read_processed_frame(saved, 2) == recent_processed
    episode = export_episode(saved)
    processed = json.loads((episode / "flash" / "v1" / "processed_frames.json").read_text())["frames"]
    assert [r["episode_index"] for r in processed] == [0, 2]
    assert [r["source_time_s"] for r in processed] == [10.0, 10 + 2 / 30]
    assert [r["depth_ready_time_s"] for r in processed] == [10.07, 10.26]
    assert processed[1]["sam_ready_time_s"] == 10.31
    assert (episode / "flash" / "v1" / processed[1]["depth_file"]).is_file()
    assert (episode / "flash" / "v1" / processed[1]["mask_file"]).is_file()
    dataset = LocalDataset(f"local/flash-{saved.name}", root=episode)
    assert float(dataset[2]["timestamp"]) == pytest.approx(2 / dataset.fps)
    assert np.asarray(dataset[1]["observation.images.camera_depth_model"]).max() == 0
    np.testing.assert_array_equal(
        np.asarray(dataset[2]["observation.images.camera_depth_model"])[0], last_model.depth
    )


def test_saved_window_exports_a_lerobot_episode_with_depth_and_tracking(tmp_path, monkeypatch):
    from lerobot.gui.api import datasets as datasets_api, flash_tracking
    from lerobot.gui.frame_cache import FrameCache
    from lerobot.gui.state import AppState
    from lerobot.policies.flash.local_dataset import LocalDataset

    recent = tmp_path / "recent"
    history = new_history(recent)
    for i in range(3):
        history.submit_frame(replace(frame(i), source_time_s=float(i), available_time_s=float(i)))
        history.queue.join()
    history.attach_result(packet(1))
    history.queue.join()
    streams = {
        "color": {"width": 128, "height": 96, "fps": 30},
        "depth": {"width": 848, "height": 480, "fps": 30},
    }
    (recent / "camera_streams.json").write_text(json.dumps(streams))
    saved = tmp_path / save_window(recent, tmp_path)
    history.close()
    assert json.loads((saved / "camera_streams.json").read_text()) == streams

    root = export_episode(saved)
    assert export_episode(saved) == root
    dataset = LocalDataset(f"local/flash-{saved.name}", root=root)
    assert dataset.meta.total_episodes == 1
    assert dataset.episode_rows(0) == (0, 3)
    assert dataset.meta.video_keys == ["observation.images.camera"]
    assert "observation.images.camera_depth" in dataset.meta.depth_keys
    np.testing.assert_array_equal(
        np.asarray(dataset[1]["observation.images.camera_depth"]), frame(1).depth[None]
    )
    assert (root / "flash" / "v1" / "overlays" / "000001.json").exists()
    assert json.loads((root / "flash" / "v1" / "camera_streams.json").read_text()) == streams
    assert json.loads((root / "flash" / "v1" / "camera.json").read_text())["width"] == 128
    assert (
        json.loads((root / "flash" / "v1" / "source_frames.json").read_text())["frames"][1]["source_frame_id"]
        == 1
    )
    monkeypatch.setenv("LEROBOT_FLASH_HISTORY_DIR", str(tmp_path))
    listing = asyncio.run(flash_tracking.history(saved.name))
    assert listing["recordings"][0]["episode_root"] == str(root)
    assert listing["overlay_indices"] == [1]
    assert listing["episode_camera"]["height"] == 96
    assert listing["camera_streams"] == streams
    overlay = asyncio.run(flash_tracking.history_overlay(saved.name, 2))
    assert overlay["source_index"] == 1 and overlay["frame"] == 1
    old_state = datasets_api._app_state
    state = AppState(frame_cache=FrameCache(max_bytes=4_000_000))
    datasets_api.set_app_state(state)
    datasets_api.ensure_executors()
    state.datasets[str(root)] = dataset
    try:
        response = asyncio.run(
            datasets_api.get_frame_depth(str(root), 0, 1, "observation.images.camera_depth")
        )
        saved_depth = np.frombuffer(gzip.decompress(response.body), "<u2").reshape(96, 128)
        np.testing.assert_array_equal(saved_depth, frame(1).depth)
    finally:
        datasets_api._app_state = old_state


def test_clearing_recent_history_keeps_saved_clip_and_resumes_recording(tmp_path):
    recent = tmp_path / "recent"
    history = new_history(recent)
    submit(history, 0, 1)
    saved = tmp_path / save_window(recent, tmp_path)
    history.clear()
    assert not read_index(recent)["frames"]
    assert not list(recent.glob("*.bin.z"))
    assert read_packet(saved, 1) == packet(1)
    submit(history, 2)
    history.close()
    assert [row["frame"] for row in read_index(recent)["frames"]] == [2]


def test_recent_history_keeps_direct_old_measurement_dependencies(tmp_path):
    history = new_history(tmp_path / "recent", seconds=1)
    submit(history, 0, 1)
    history.submit(packet(4, dependencies=[0]))
    history.queue.join()
    history.close()
    rows = read_index(history.directory)["frames"]
    assert [r["frame"] for r in rows] == [0, 4]
    assert rows[0]["context_only"]
    assert not rows[1]["missing_dependencies"]
    assert not (history.directory / "0000000001.bin.z").exists()


def test_retention_expires_by_time_through_long_sessions(tmp_path):
    history = new_history(tmp_path / "recent", seconds=3)
    submit(history, *range(40))
    history.close()
    index = read_index(history.directory)
    assert [r["frame"] for r in index["frames"]] == [36, 37, 38, 39]
    assert len(list(history.directory.glob("*.bin.z"))) == 4
    assert index["bytes"] == sum(p.stat().st_size for p in history.directory.glob("*.bin.z"))


@pytest.mark.parametrize("with_summary", [True, False])
def test_capture_history_pins_model_dependencies_without_retaining_a_chain(tmp_path, with_summary):
    history = new_history(tmp_path / "recent", seconds=2)
    try:
        for i in range(30):
            captured = replace(frame(i), source_time_s=float(i), available_time_s=float(i))
            history.submit_frame(captured)
            reference = 0 if i < 20 else 20
            inputs = [reference, *range(max(reference + 1, i - 2), i + 1)]
            header = {
                "frame": i,
                "time_s": float(i),
                "objects": {},
                "mose3": {
                    "input_frame_ids": inputs,
                    "reference_frame": reference,
                    "initialization_frame": reference,
                },
            }
            payload = encode_rgbd_scene(captured, header)
            history.attach_result(payload, result_summary(header, None) if with_summary else None)
            history.queue.join()
            assert not history.error
            rows = read_index(history.directory)["frames"]
            assert len(rows) <= 9, "Old overlapping windows must not recursively retain the whole stream"
            for fid in inputs:
                restored, _, _, _ = decode_record(read_packet(history.directory, fid))
                np.testing.assert_array_equal(restored.rgb, frame(fid).rgb)
            # Context-only records provide input pixels; their own earlier
            # inference windows are intentionally allowed to expire.
            assert not any(r.get("missing_dependencies") for r in rows if not r.get("context_only"))
            if i == 19:
                saved = tmp_path / save_window(history.directory, tmp_path)
                assert rows[0]["frame"] == 0 and rows[0]["context_only"]
            if i >= 23:
                assert 0 not in [r["frame"] for r in rows], (
                    "Replaced selection expires with its last dependent result"
                )
        # The current model's query/context still exist if camera capture
        # continues while inference is paused longer than the normal window.
        history.submit_frame(replace(frame(100), source_time_s=100.0, available_time_s=100.0))
        history.queue.join()
        assert [r["frame"] for r in read_index(history.directory)["frames"]] == [20, 27, 28, 29, 100]
        assert read_packet(saved, 0), "Saving history includes references outside the time window"
        history.clear()
        history.submit_frame(replace(frame(101), source_time_s=101.0, available_time_s=101.0))
        history.queue.join()
        assert not history.active_dependencies
        assert [r["frame"] for r in read_index(history.directory)["frames"]] == [101]
    finally:
        history.close()


def test_camera_capture_dependency_checks_do_not_rescan_all_frames_for_each_row(tmp_path):
    class CountedFrameId(int):
        hash_calls = 0

        def __hash__(self):
            CountedFrameId.hash_calls += 1
            return super().__hash__()

    history = new_history(tmp_path / "recent", seconds=1000)
    try:
        for i in range(128):
            history.submit_frame(replace(frame(i), source_time_s=float(i), available_time_s=float(i)))
            history.queue.join()
        history.attach_result(
            encode_rgbd_scene(
                frame(127),
                {"frame": 127, "objects": {}, "mose3": {"input_frame_ids": [0, 999, 127]}},
            )
        )
        history.queue.join()
        history.by_frame = {CountedFrameId(key): row for key, row in history.by_frame.items()}
        CountedFrameId.hash_calls = 0
        history.submit_frame(replace(frame(128), source_time_s=128.0, available_time_s=128.0))
        history.queue.join()
        assert not history.error
        assert CountedFrameId.hash_calls <= 2 * len(history.by_frame), (
            "Recording one camera frame must not enumerate the full history once per retained row"
        )
        rows = read_index(history.directory)["frames"]
        assert len(rows) == 129
        assert rows[127]["missing_dependencies"] == [999]
        assert not rows[128]["missing_dependencies"]
        restored, _, _, _ = decode_record(read_packet(history.directory, 128))
        np.testing.assert_array_equal(restored.rgb, frame(128).rgb)
    finally:
        history.close()


def test_slow_writer_drops_logs_instead_of_blocking_tracker(tmp_path, monkeypatch):
    started, release = Event(), Event()
    original = RollingHistory._write

    def slow(self, value):
        started.set()
        assert release.wait(5)
        return original(self, value)

    monkeypatch.setattr(RollingHistory, "_write", slow)
    history = new_history(tmp_path / "recent")
    history.submit(packet(0))
    assert started.wait(5)
    for i in range(1, 80):
        history.submit(packet(i))
    assert history.queue.qsize() == 64
    assert history.dropped == 15
    release.set()
    history.close()
    assert read_index(history.directory)["dropped_frames"] == 15


def test_disk_full_is_reported_without_hanging_or_changing_results(tmp_path, monkeypatch):
    history = new_history(tmp_path / "recent")
    monkeypatch.setattr(shutil, "disk_usage", lambda _: type("Usage", (), {"free": 0})())
    history.submit(packet(0))
    history.close()
    index = read_index(history.directory)
    assert not index["frames"]
    assert index["dropped_frames"] == 1
    assert "disk reserve" in index["error"]


def test_camera_frames_precede_selection_and_tracking_attaches_without_replacing_pixels(tmp_path):
    recent = tmp_path / "recent"
    history = new_history(recent, seconds=10)
    originals = [replace(frame(i), source_time_s=float(i), available_time_s=float(i)) for i in range(3)]
    for measured in originals:
        history.submit_frame(measured)
    history.queue.join()
    assert [r["frame"] for r in read_index(recent)["frames"]] == [0, 1, 2]
    before, masks, result, _ = decode_record(read_packet(recent, 1))
    assert masks == {} and result is None
    np.testing.assert_array_equal(before.rgb, originals[1].rgb)
    np.testing.assert_array_equal(before.depth, originals[1].depth)

    history.attach_result(packet(1))
    history.queue.join()
    after, masks, result, _ = decode_record(read_packet(recent, 1))
    np.testing.assert_array_equal(after.rgb, before.rgb)
    np.testing.assert_array_equal(after.depth, before.depth)
    assert result["frame"] == 1 and masks["object"].any()
    assert not read_index(recent)["frames"][0]["objects"]
    assert read_index(recent)["frames"][1]["objects"]["object"]["status"] == "lost"

    saved = tmp_path / save_window(recent, tmp_path)
    history.close()
    assert decode_record(read_packet(saved, 1))[2] == result
    assert decode_record(read_packet(saved, 0))[2] is None


def test_capture_copies_camera_buffers_before_they_are_reused(tmp_path):
    recent = tmp_path / "recent"
    history = new_history(recent)
    measured = frame(0)
    original_rgb, original_depth = measured.rgb.copy(), measured.depth.copy()
    history.submit_frame(measured)
    measured.rgb[:] = 0
    measured.depth[:] = 0
    history.close()
    restored, _, _, _ = decode_record(read_packet(recent, 0))
    np.testing.assert_array_equal(restored.rgb, original_rgb)
    np.testing.assert_array_equal(restored.depth, original_depth)


def test_camera_history_reports_disk_full_without_shortening_its_window(tmp_path, monkeypatch):
    recent = tmp_path / "recent"
    history = new_history(recent, seconds=60)
    history.submit_frame(replace(frame(0), source_time_s=0.0, available_time_s=0.0))
    history.queue.join()
    monkeypatch.setattr(shutil, "disk_usage", lambda _: type("Usage", (), {"free": 0})())
    history.submit_frame(replace(frame(1), source_time_s=1.0, available_time_s=1.0))
    history.close()
    index = read_index(recent)
    assert [row["frame"] for row in index["frames"]] == [0]
    assert index["dropped_frames"] == 1
    assert "disk reserve" in index["error"]


def rig_frame(index, time_s):
    rng = np.random.default_rng(index)
    depth = rng.integers(300, 2000, (480, 848), dtype=np.uint16)
    depth[::7, ::5] = 0  # Holes, which the scene depth writes as zero.
    return replace(
        frame(index),
        rgb=rng.integers(0, 256, (480, 848, 3), np.uint8),
        depth=depth,
        intrinsics=np.array([[600.0, 0, 424], [0, 600.0, 240], [0, 0, 1]]),
        source_time_s=time_s,
        available_time_s=time_s,
    )


def live_result_header(captured, depth_source):
    """A result header with the kinds of values a live one carries."""
    rng = np.random.default_rng(captured.frame_id)
    mask = np.zeros(captured.depth.shape, bool)
    mask[100:300, 200:500] = True
    mask[150:160, 300:310] = False
    pose = np.eye(4)
    pose[:3, 3] = rng.normal(0, 0.1, 3)
    row = {"objects": {"cube": {"group_growing_status": "lost"}}, "processing_ms": 61.5, "count": 2**63 - 1}
    return {
        "frame": captured.frame_id,
        "time_s": captured.source_time_s,
        "method": "group_growing",
        "objects": {
            "cube": {
                "name": 'grüner Würfel "A"',
                "status": "lost",
                "reason": "No pose passed the current image checks",
                "pose": None,
                "surface": rng.normal(0, 0.05, (2000, 3)).tolist(),
                "diagnostics": {
                    "fit": {"rmse_m": 1.25e-7, "inliers": 812, "accepted": False},
                    "rejected_camera_from_reference": pose.tolist(),
                },
            }
        },
        "scene_group_tracks": [
            {"id": 4, "ids": [7, 9, 11], "pixels": rng.uniform(0, 480, (3, 2)).tolist(), "links": [[0, 1]]}
        ],
        **frame_evidence(row, {"cube": mask}),
        "image_matches": None,
        "depth_source": depth_source,
    }


@pytest.mark.parametrize(
    "extra",
    [{"spread_m": np.float64(0.25)}, {"by_group": {4: "kept"}}, {"count": 10**21}, {"prompt": "cube \ud800"}],
    ids=["numpy-float", "integer-key", "beyond-64-bit", "lone-surrogate"],
)
def test_packet_header_keeps_values_the_standard_library_encoded(extra):
    captured = rig_frame(5, 12.0)
    header = {**live_result_header(captured, "sensor"), **extra}
    packet = encode_rgbd_scene(captured, header, rgb_format="jpeg")
    n = struct.unpack("<I", packet[:4])[0]
    encoded = json.loads(packet[4 : 4 + n])
    assert {key: encoded[key] for key in header} == json.loads(json.dumps(header))


@pytest.mark.parametrize("depth_source", ["sensor", "foundation_stereo"])
@pytest.mark.parametrize("with_summary", [True, False], ids=["summary", "parsed"])
def test_saved_result_is_the_packet_header_plus_its_ready_time(
    tmp_path, monkeypatch, depth_source, with_summary
):
    captured = rig_frame(5, 12.0)
    header = live_result_header(captured, depth_source)
    depth = scene_depth(captured)
    packet = encode_rgbd_scene(captured, header, rgb_format="jpeg", depth=depth)
    journal = RunJournal(tmp_path / "journal")
    try:  # However this ends, close the journal: its writer thread would keep pytest from exiting.
        history = new_history(tmp_path / "recent", journal=journal)
        try:
            history.submit_frame(captured)
            history.queue.join()
            with monkeypatch.context() as patch:
                patch.setattr(
                    "lerobot.policies.flash.tracking_history.time.perf_counter", lambda: 12.345678901234567
                )
                history.attach_result(packet, result_summary(header, depth.nbytes) if with_summary else None)
            history.queue.join()
        finally:
            history.close()
    finally:
        journal.close()
    n = struct.unpack("<I", packet[:4])[0]
    encoded_header = json.loads(packet[4 : 4 + n])
    assert {key: encoded_header[key] for key in header} == header

    # Before the writer reused the packet's bytes it parsed the header, added
    # one field and wrote it again: the saved overlay must read back the same.
    saved = json.loads((history.directory / "0000000005.overlay.json").read_bytes())
    assert saved == {**encoded_header, "tracking_ready_time_s": 12.345678901234567}
    row = read_index(history.directory)["frames"][0]
    assert row["objects"] == {
        "cube": {
            "name": 'grüner Würfel "A"',
            "status": "lost",
            "reason": "No pose passed the current image checks",
        }
    }
    assert row["tracking_ready_time_s"] == 12.345678901234567
    model = history.directory / "0000000005.model_depth.zst"
    if depth_source == "sensor":
        assert not model.exists() and "tracking_depth_source" not in row
    else:
        assert model.read_bytes() == zstd.ZstdCompressor(level=3).compress(depth.tobytes())
        assert row["tracking_depth_source"] == depth_source
    assert row["bytes"] == sum(path.stat().st_size for path in history.directory.glob("0000000005.*"))
    events = [json.loads(line) for line in (tmp_path / "journal" / "events.jsonl").read_text().splitlines()]
    assert [e["result"] for e in events if e["kind"] == "perception.result"] == [encoded_header]


def test_index_after_every_kind_of_change_is_the_whole_index_encoded(tmp_path):
    history = new_history(tmp_path / "recent", seconds=0.5)

    def published():
        history.queue.join()
        assert (history.directory / "index.json").read_text() == json.dumps(history._index(), allow_nan=False)
        assert set(history._row_text) <= {row["frame"] for row in history.rows}

    mask = np.zeros(frame(0).depth.shape, bool)
    mask[10:20, 30:40] = True
    for i in range(30):  # Rows older than half a second expire along the way.
        captured = replace(frame(i), source_time_s=i / 30, available_time_s=i / 30)
        history.submit_frame(captured)
        published()
        history.attach_processed_frame(captured, "foundation_stereo", complete=False)
        published()
        history.attach_processed_frame(captured, "foundation_stereo", masks={"part": mask})
        published()
        history.attach_result(packet(i))
        published()
    history.clear()
    published()
    for i in range(3):  # Frame numbers whose rows were encoded before the clear.
        history.submit_frame(replace(frame(i), source_time_s=100.0 + i, available_time_s=100.0 + i))
        published()
        history.attach_result(packet(i))
        published()
    history.submit(packet(102))  # The whole-packet path rewrites fields of every retained row.
    published()
    # A frame number listed twice: each row must keep its own text.
    history.submit_frame(replace(frame(102), source_time_s=102.1, available_time_s=102.1))
    published()
    history.attach_result(packet(102))
    published()
    assert [row["frame"] for row in history.rows].count(102) == 2
    history.close()

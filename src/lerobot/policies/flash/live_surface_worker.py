"""Shared camera host; motors remain disconnected until an explicit Apply command.

One latest RGB-D slot bounds acquisition backlog. Each flow overlay travels
with the camera image it describes. Name/click selection starts a fresh session.
"""

from __future__ import annotations

import contextlib
import gc
import json
import signal
import sys
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread

import cv2
import numpy as np

from .depth_enhancement import (
    LiveDepthStream,
    make_depth_source,
    needs_stereo_pair,
    preferred_depth_source,
)
from .live_surface_io import (
    image_snapshot,
    new_selection,
    preview_depth_packet,
    retain_tracking_reference,
    seed_frame,
    tracker_depth_layout,
    write_snapshot,
)
from .live_tracking import load_tracking_model, make_live_session, tracking_capabilities
from .mose3_input_debug import MoSE3InputDebug
from .observations import LatestRGBDFrameStore, RGBDFrame
from .pose_flow import PoseFlow
from .result_record import mask_runs
from .surface_acceleration import SearchPool, compiled_kernels
from .tracking_history import RollingHistory
from .vision_config import VisionPipelineConfig


def _freeze_startup_heap():
    """Keep process-lifetime imports out of live GC scans.

    This worker serves one camera session and exits on Stop. Collect startup
    cycles first; later SAM sessions and per-frame objects still use normal GC.
    """
    gc.collect()
    gc.freeze()


def _concurrent_sdpa(q, k, v, half_dtypes):
    # Upstream MoSE3 temporarily forces FlashAttention process-wide. That
    # disables the kernels SAM needs for masked attention on the other thread.
    # Let PyTorch dispatch each call independently during concurrent inference.
    import torch

    return torch.nn.functional.scaled_dot_product_attention(q, k, v)


class _MaskWorker:
    """Overlap one RGB mask with tracking. Join before changing any session state."""

    def __init__(self):
        import torch
        from mose3.models.layers import attention

        self.stream = torch.cuda.Stream()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flash-mask")
        # This camera process has one mask worker. Scope the adapter to its
        # lifetime and leave Torch's global attention settings untouched.
        self.attention = attention
        self.original_sdpa = attention._sdpa
        attention._sdpa = _concurrent_sdpa

    def _measure(self, live, frame):
        import torch

        with torch.cuda.stream(self.stream):
            try:
                return live.measure_masks(frame)
            finally:
                self.stream.synchronize()

    def predict(self, live, frame):
        import torch

        self.stream.wait_stream(torch.cuda.current_stream())
        masks = self.pool.submit(self._measure, live, frame)
        try:
            prediction = live.infer_rgb(frame)
        finally:
            # Drain even on failure so Clear or reinitialization cannot race SAM.
            measured = masks.result()
        return prediction, measured

    def close(self):
        try:
            self.pool.shutdown()
        finally:
            self.attention._sdpa = self.original_sdpa


class ProcessedFrameRate:
    """Completed distinct frames per second, including acquisition/depth waits.

    Capture span also bounds the rate when completed results briefly catch up
    with acquisition. A single result cannot establish a frame rate.
    """

    def __init__(self):
        self.samples = deque()

    def add(self, frame, completed_s):
        if self.samples and frame.frame_id <= self.samples[-1][0]:
            return None
        self.samples.append((frame.frame_id, frame.source_time_s, completed_s))
        while len(self.samples) > 2 and self.samples[1][2] < completed_s - 2:
            self.samples.popleft()
        if len(self.samples) < 2:
            return None
        first = self.samples[0]
        elapsed = max(completed_s - first[2], frame.source_time_s - first[1])
        return (len(self.samples) - 1) / elapsed if elapsed > 0 else None


def run(
    directory: Path,
    config: dict,
    *,
    session_factory=None,
    on_observation=None,
    stop_event=None,
    journal=None,
    on_camera_ready=None,
):
    import pyrealsense2 as rs

    from lerobot.cameras.realsense import RealSenseCamera, RealSenseCameraConfig
    from lerobot.gui.flash_group_overlay import SceneGroupOverlay
    from lerobot.gui.flash_live_scene import (
        encode_rgbd_image,
        encode_rgbd_scene,
        live_scene_result,
        scene_depth,
    )
    from lerobot.overlays.adapters import Sam3TrackByDetectionAdapter

    tracking_method = config.get("tracking_method", "surface")
    from .tracking_graph import pose_mode_from_options, tracking_graph

    graph = tracking_graph(tracking_method, pose_mode=pose_mode_from_options(config))
    capabilities = tracking_capabilities(tracking_method, graph)
    if session_factory is None:

        def session_factory(settings, source, model, kernels, pool):
            return make_live_session(
                tracking_method,
                settings,
                source,
                model,
                kernels,
                pool,
                graph=graph,
                window_images=config.get("mose3_window_images", 4),
            )

    stop = stop_event if stop_event is not None else Event()
    sam_active, latest, commands = Event(), LatestRGBDFrameStore(), Queue(maxsize=8)
    camera = capture = live = adapter = pool = history = group_overlay = depth_stream = None
    parked_depth_stream = None
    mask_worker = None
    model = None
    model_loaded = False
    frozen = None
    displayed_frame = None
    preview_frames = deque(maxlen=8)
    processed_frames = deque(maxlen=32)
    preview_lock = Lock()
    flow = None
    command_id = None
    preview_context = None
    live_reference = None
    preview_error = None
    last_row = None
    assistance = {
        "enabled": graph.needs("rigid_fit"),
        "pose_mode": pose_mode_from_options(config),
        "pending": False,
        "request_id": None,
        "error": None,
    }
    context_memory = {"enabled": config.get("retain_visible_frame", False), "request_id": None}
    input_debug = MoSE3InputDebug(directory, record=bool(config.get("demo_execution")))
    from .warm_demo import WarmDemo

    preview_recordings = []
    warm = WarmDemo(directory, input_debug) if tracking_method == "mose3" and on_observation is None else None
    last_id = -1
    frame_rate = ProcessedFrameRate()
    last_model_preview_id = -1
    sequence = 0
    paused = True
    initial_selection = config.get("initial_selection")
    errors = []
    camera_streams = None
    stereo_geometry = None
    configured_depth_source = config.get("depth_source") or preferred_depth_source()
    depth_source_name = configured_depth_source
    # Keep the configured camera streams available for a live graph change.
    # Capturing IR does not run the optional depth model.
    capture_stereo = needs_stereo_pair(configured_depth_source)
    if not graph.needs("depth"):
        # Raw sensor capture remains available to the recorder; no learned depth
        # producer is loaded and RGB tracking never waits for enhanced frames.
        depth_source_name = "sensor"
    depth_source = None
    settings = config["pipeline_settings"]
    vision = VisionPipelineConfig.from_dict(settings["config"])
    cv2.setNumThreads(1)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    def state(status, **data):
        if journal:
            journal.emit("camera.state", status=status, **data)
        if warm is not None and warm.journal is not None:
            warm.journal.emit("camera.state", status=status, **data)
        write_snapshot(
            directory / "state.json",
            {
                "status": status,
                "command_id": command_id,
                "engine": "experiment",
                "tracking_method": tracking_method,
                "depth_source": depth_source_name,
                "capabilities": capabilities,
                "graph": graph.describe(),
                "assistance": dict(assistance),
                "context_memory": dict(context_memory),
                "optical_flow": config.get("optical_flow", True),
                "demo_preview": preview_context,
                "warm_demo": (
                    {
                        "plan_directory": str(warm.plan_directory),
                        "execution_running": warm.active,
                        "prepared_for": warm.prepared_for,
                        "ready": bool(not paused and last_row and last_row.get("execution_ready")),
                    }
                    if warm is not None and live is warm.tracker and warm.tracker is not None
                    else None
                ),
                "live_reference": live_reference,
                "updated_s": time.perf_counter(),
                "camera_streams": camera_streams,
                **data,
            },
        )

    def prepare_display(frame, masks):
        masks_rle = mask_runs(masks)
        if history:
            history.attach_processed_frame(frame, depth_source_name, masks_rle=masks_rle)
        return masks_rle, encode_rgbd_image(frame, "jpeg"), scene_depth(frame)

    def depth_can_advance(published_id):
        # Preview streams continuously. During MoSE3 tracking, run the depth model
        # once per consumed frame instead of competing with the tracker on the GPU.
        return paused or published_id <= last_id

    def prepare_recorded_bundle(path, *, in_memory=False):
        from .mose3_recorded_depth import prepare_depth_bundle

        if not graph.needs("depth"):
            return path  # Model motion uses only the recorded initial sensor depth for metric scale.
        stream = depth_stream or parked_depth_stream
        lock = stream.inference_lock if stream is not None else contextlib.nullcontext()
        with lock:
            return prepare_depth_bundle(path, depth_source, configured_depth_source, in_memory=in_memory)

    def prepare_reference_frame(frame):
        from .depth_enhancement import tracking_frame_with_depth_source

        stream = depth_stream or parked_depth_stream
        lock = stream.inference_lock if stream is not None else contextlib.nullcontext()
        with lock:
            return tracking_frame_with_depth_source(frame, depth_source, stereo_geometry)

    def controls():
        for line in sys.stdin:
            with contextlib.suppress(ValueError, Full):
                commands.put_nowait(json.loads(line))
        stop.set()

    try:
        if config.get("history_directory"):
            history = RollingHistory(
                config["history_directory"],
                seconds=config.get("history_seconds", 60),
                journal=journal,
            )
        if config.get("other_cameras"):
            from .rollout_cameras import open_other_cameras

            preview_recordings = open_other_cameras(
                {"cameras": config["other_cameras"]}, "", directory, preview=True
            )
        if warm is not None:
            warm.preview_recordings = preview_recordings
        state("opening_camera")
        serial = config["serial"]
        if not serial:
            cameras = RealSenseCamera.find_cameras()
            if len(cameras) != 1:
                raise ValueError("Select a camera serial")
            serial = cameras[0]["id"]
        camera = RealSenseCamera(
            RealSenseCameraConfig(
                serial_number_or_name=serial,
                width=config["width"],
                height=config["height"],
                fps=config["fps"],
                use_depth=True,
                # Decimation changes the aligned pixel grid; FLASH requires a
                # one-to-one depth/color correspondence for mask grounding.
                enable_decimation=False,
                enable_spatial=config.get("depth_processing", {}).get("spatial", False),
                enable_temporal=config.get("depth_processing", {}).get("temporal", False),
                enable_hole_filling=config.get("depth_processing", {}).get("hole_filling", False),
                enable_infrared=capture_stereo,
            )
        )
        if history:
            # The camera calls this for every aligned hardware grab. Tracking
            # may skip frames in its latest-only slot, but recording does not.
            recording_geometry = []

            def record_capture(rgb, depth, before_filters, stamp, sequence, left=None, right=None):
                if not recording_geometry:
                    profile = camera.rs_profile
                    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
                    intrinsics = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], float)
                    unit = profile.get_device().first_depth_sensor().get_depth_scale()
                    recording_geometry.append((intrinsics, unit))
                intrinsics, unit = recording_geometry[0]
                depth_processing, revision = camera.last_applied_depth_processing
                captured_frame = RGBDFrame(
                    sequence,
                    rgb,
                    tracker_depth_layout(rgb, depth),
                    intrinsics,
                    unit,
                    np.eye(4),
                    stamp,
                    time.perf_counter(),
                    "camera_native",
                    depth_processing,
                    revision,
                    tracker_depth_layout(rgb, before_filters) if any(depth_processing.values()) else None,
                    left,
                    right,
                )
                history.submit_frame(captured_frame)
                if warm is not None:
                    warm.record_frame(captured_frame)
                if depth_source_name == "sensor" and not sam_active.is_set():
                    history.attach_processed_frame(sequence, "sensor")

            if capture_stereo:
                camera.aligned_frame_with_stereo_listener = (
                    lambda rgb, depth, before, left, right, stamp, sequence: record_capture(
                        rgb, depth, before, stamp, sequence, left, right
                    )
                )
            else:
                camera.aligned_frame_with_raw_listener = record_capture
        if depth_source_name != "sensor":
            # ONNX/PyTorch initialization can hold the GIL for seconds. Load
            # before the camera read thread starts, or acquisition can time out.
            state("loading_depth_model", depth_source=depth_source_name)
            depth_source = make_depth_source(depth_source_name)
        _freeze_startup_heap()
        camera.connect()
        intr = camera.rs_profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        k = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], float)
        scale = camera.rs_profile.get_device().first_depth_sensor().get_depth_scale()
        streams = {}
        for name, stream in (("color", rs.stream.color), ("depth", rs.stream.depth)):
            profile = camera.rs_profile.get_stream(stream).as_video_stream_profile()
            streams[name] = {
                "width": profile.width(),
                "height": profile.height(),
                "fps": profile.fps(),
                "format": str(profile.format()),
            }
        streams["depth_m_per_unit"] = scale
        if capture_stereo:
            left_profile = camera.rs_profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
            right_profile = camera.rs_profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
            left_intr = left_profile.get_intrinsics()
            left_k = np.array(
                [[left_intr.fx, 0, left_intr.ppx], [0, left_intr.fy, left_intr.ppy], [0, 0, 1]], float
            )
            to_color = left_profile.get_extrinsics_to(camera.rs_profile.get_stream(rs.stream.color))
            color_from_left = np.eye(4)
            color_from_left[:3, :3] = np.asarray(to_color.rotation).reshape(3, 3, order="F")
            color_from_left[:3, 3] = to_color.translation
            baseline = abs(left_profile.get_extrinsics_to(right_profile).translation[0])
            stereo_geometry = (left_k, color_from_left, baseline)
            streams["infrared"] = {
                "width": left_profile.width(),
                "height": left_profile.height(),
                "fps": left_profile.fps(),
                "left_intrinsics": left_k.tolist(),
                "color_from_left": color_from_left.tolist(),
                "baseline_m": baseline,
            }
        camera_streams = streams
        if history:
            write_snapshot(history.directory / "camera_streams.json", streams)

        preview_rate = ProcessedFrameRate()
        next_preview = 0.0

        def publish_preview(frame, motion):
            nonlocal next_preview
            if frame.source_time_s < next_preview:
                return
            with preview_lock:
                preview_frames.append(frame)
            preview_depth = directory / "preview_depth.tmp"
            preview_depth.write_bytes(preview_depth_packet(frame))
            preview_depth.replace(directory / "preview_depth.bin")
            snapshot = image_snapshot(frame)
            if motion is not None:
                snapshot["flow"] = motion
                snapshot["preview_fps"] = preview_rate.add(frame, time.perf_counter())
            write_snapshot(directory / "preview.json", snapshot)
            period = 1 / config["preview_fps"]
            next_preview = max(next_preview + period, frame.source_time_s + period / 2)

        def publish_flow(frame, motion):
            try:
                publish_preview(frame, motion)
            except Exception as exc:
                errors.append(str(exc))
                stop.set()

        def acquire():
            last_stamp = None
            try:
                while not stop.is_set():
                    grabbed = camera.read_color_and_aligned_depth_with_timestamp(
                        # Model startup can briefly starve the capture thread.
                        # Keep the normal tracking timeout after the first result.
                        timeout_ms=5000 if last_row is None else 1000,
                        include_sequence=True,
                        include_processing=True,
                        include_before_filters=True,
                        include_infrared=stereo_geometry is not None,
                    )
                    rgb, depth, stamp, sequence, processing, revision, before_filters = grabbed[:7]
                    left, right = grabbed[7:] if stereo_geometry is not None else (None, None)
                    depth = tracker_depth_layout(rgb, depth)
                    if stamp == last_stamp:
                        stop.wait(0.005)
                        continue
                    last_stamp = stamp
                    frame = RGBDFrame(
                        sequence,
                        rgb,
                        depth,
                        k,
                        scale,
                        np.eye(4),
                        stamp,
                        time.perf_counter(),
                        "camera_native",
                        processing,
                        revision,
                        tracker_depth_layout(rgb, before_filters)
                        if before_filters is not None and processing and any(processing.values())
                        else None,
                        left,
                        right,
                    )
                    latest.publish(frame)
                    if flow is None:
                        publish_preview(frame, None)
                    else:
                        flow.capture(latest.snapshot(), enabled=config.get("optical_flow", True))
            except Exception as exc:
                errors.append(str(exc))
                stop.set()

        if depth_source is not None:
            # Depth is a camera-stream producer. It has no object, mask or pose
            # dependency; the tracker consumes its completed frame by ID.
            depth_stream = LiveDepthStream(
                latest,
                depth_source,
                stereo_geometry,
                stop,
                can_advance=depth_can_advance if tracking_method == "mose3" else None,
                on_result=(
                    lambda frame: history.attach_processed_frame(
                        frame, depth_source_name, complete=not sam_active.is_set()
                    )
                )
                if history
                else None,
            )
            depth_stream.start()
        if tracking_method == "mose3":
            # Capture intermediate images even while the first model result is pending.
            flow = PoseFlow(publish_flow)
            flow.thread.start()
        capture = Thread(target=acquire, daemon=True, name="flash-live-capture")
        capture.start()
        Thread(target=controls, daemon=True, name="flash-live-controls").start()
        kernels = compiled_kernels() if tracking_method == "surface" and vision.compiled_surface_fit else None
        pool = (
            SearchPool(vision.shape.batch_query_workers)
            if tracking_method == "surface" and vision.reuse_surface_search
            else None
        )
        state("preview", depth_processing=camera.depth_processing, camera_streams=streams)
        while not stop.is_set():
            if warm is not None:
                warm.poll()
            if journal and history and history.error:
                raise RuntimeError(history.error)
            if on_camera_ready is not None and latest.snapshot() is not None:
                on_camera_ready()
                on_camera_ready = None
            selected = None
            selected_depth_ms = 0.0
            if depth_stream is not None and depth_stream.error is not None:
                raise RuntimeError("Depth stream failed") from depth_stream.error
            try:
                command = commands.get_nowait()
            except Empty:
                command = None
            if command is None and initial_selection is not None:
                available = depth_stream.snapshot()[0] if depth_stream else latest.snapshot()
                if available is not None:
                    command, initial_selection = initial_selection, None
            if command:
                if journal:
                    journal.emit("operator.control", command=command)
                if command["action"] not in {"mose3_inputs", "optical_flow"}:
                    command_id = command["id"]
                if command["action"] in ("select", "demo_preview", "clear"):
                    input_debug.clear()
                if command["action"] in ("select", "demo_preview"):
                    preview_error = None
                    available = depth_stream.snapshot()[0] if depth_stream else latest.snapshot()
                    if available is None:
                        initial_selection = command
                        preview_context = command.get("context")
                        state("waiting_for_frame", message="Waiting for the camera image…")
                        stop.wait(0.02)
                        continue
                    initial_selection = None
                try:
                    if (
                        warm is not None
                        and warm.active
                        and command["action"] not in {"mose3_inputs", "end_execution", "optical_flow"}
                    ):
                        raise ValueError("End the robot run before changing tracking")
                    if flow is not None and command["action"] in (
                        "select",
                        "demo_preview",
                        "clear",
                        "freeze",
                        "rgbd_assistance",
                        "apply_demo",
                    ):
                        flow.clear()
                    if command["action"] == "apply_demo":
                        if warm is None or live is not warm.tracker or paused:
                            raise ValueError("Preview the prepared MoSE3 demo before applying it")
                        warm.start(command["directory"], command["setup"], config)
                        state("tracking", message="Starting robot with fresh object matches")
                    elif command["action"] == "end_execution":
                        if warm is not None and warm.active:
                            warm.finish()
                        state("tracking" if live else "preview")
                    elif command["action"] == "freeze":
                        frozen = seed_frame({}, None, latest.snapshot())
                        paused = True
                        state("frozen", frame=image_snapshot(frozen))
                    elif command["action"] == "clear":
                        preview_error = None
                        initial_selection = None
                        if live:
                            sequence = max(sequence, live.mask_source.next_click_sequence)
                            live.close()
                        live, frozen, paused, group_overlay = None, None, True, None
                        if warm is not None:
                            warm.tracker = None
                            warm.plan_directory = None
                        last_row = None
                        preview_context = None
                        live_reference = None
                        # safe-destruct: replaceable preview in this worker's temporary directory
                        (directory / "reference.json").unlink(missing_ok=True)
                        sam_active.clear()
                        state("preview")
                    elif command["action"] == "optical_flow":
                        config["optical_flow"] = command["enabled"]
                        if warm is not None and warm.journal is not None:
                            warm.journal.emit("operator.control", command=command)
                        if paused:
                            if frozen is not None:
                                state("frozen", frame=image_snapshot(frozen))
                            else:
                                state("preview")
                    elif command["action"] == "mose3_inputs":
                        if tracking_method != "mose3":
                            raise ValueError("Input debug requires MoSE3 tracking")
                        input_debug.enable(command["enabled"], command["id"])
                    elif command["action"] == "retain_visible_frame":
                        if tracking_method != "mose3" or on_observation is not None:
                            raise ValueError(
                                "Visible frame retention is only available in MoSE3 camera inspection"
                            )
                        enabled = command["enabled"]
                        if live:
                            live.set_context_strategy("visible_memory" if enabled else "recent")
                        context_memory.update(enabled=enabled, request_id=command_id)
                        config["retain_visible_frame"] = enabled
                        write_snapshot(directory / "config.json", config)
                        state("reconfiguring" if live and not paused else "preview")
                    elif command["action"] == "rgbd_assistance":
                        if tracking_method != "mose3" or on_observation is not None:
                            raise ValueError(
                                "Live RGB-D assistance is only available in MoSE3 camera inspection"
                            )
                        enabled = command["enabled"]
                        assistance.update(request_id=command_id, pending=True, error=None)
                        state(
                            "reconfiguring",
                            message="Enabling RGB-D assistance…"
                            if enabled
                            else "Disabling RGB-D assistance…",
                        )
                        try:
                            next_graph = tracking_graph("mose3", rgbd_assistance=enabled)
                            if (
                                enabled
                                and configured_depth_source != "sensor"
                                and depth_stream is None
                                and parked_depth_stream is None
                            ):
                                if depth_source is None:
                                    depth_source = make_depth_source(configured_depth_source)
                                parked_depth_stream = LiveDepthStream(
                                    latest,
                                    depth_source,
                                    stereo_geometry,
                                    stop,
                                    can_advance=depth_can_advance,
                                    on_result=(
                                        lambda frame: history.attach_processed_frame(
                                            frame,
                                            configured_depth_source,
                                            complete=not sam_active.is_set(),
                                        )
                                    )
                                    if history
                                    else None,
                                )
                                parked_depth_stream.set_enabled(False)
                                parked_depth_stream.start()
                            if live is not None:
                                live.set_graph(next_graph, reference_frame_transform=prepare_reference_frame)
                            if enabled:
                                # Resume segmentation from a current visible point when one
                                # exists, without replacing the MoSE3 reference/query IDs.
                                if not assistance["enabled"] and live is not None and last_row:
                                    obj = last_row["objects"].get("object", {})
                                    point = next(
                                        (
                                            a["xy"]
                                            for a in obj.get("anchors", [])
                                            if a.get("visible") and a.get("xy")
                                        ),
                                        None,
                                    )
                                    if point is not None:
                                        sequence = max(sequence, live.mask_source.next_click_sequence)
                                        live.mask_source, sequence = new_selection(
                                            adapter, live.mask_source.prompts["object"], point, sequence
                                        )
                                        live.mask_source.detection_correction = (
                                            vision.detection_correction.control(offline=False)
                                        )
                                if parked_depth_stream is not None:
                                    parked_depth_stream.set_enabled(True)
                                    depth_stream, parked_depth_stream = parked_depth_stream, None
                            elif depth_stream is not None:
                                depth_stream.set_enabled(False)
                                parked_depth_stream, depth_stream = depth_stream, None
                            graph = next_graph
                            capabilities = tracking_capabilities(tracking_method, graph)
                            depth_source_name = configured_depth_source if enabled else "sensor"
                            assistance.update(enabled=enabled, pose_mode="rgbd" if enabled else "native")
                            if live is not None and frozen is None:
                                paused = False
                            processed_frames.clear()
                            last_model_preview_id = -1
                            frame_rate = ProcessedFrameRate()
                        except Exception as exc:
                            if live is not None:
                                live.graph = graph
                            assistance["error"] = str(exc)
                            traceback.print_exc()
                        finally:
                            assistance["pending"] = False
                        state("reconfiguring" if live is not None else "preview", message=assistance["error"])
                    elif command["action"] == "clear_history":
                        if history:
                            history.clear()
                    elif command["action"] == "depth_filters":
                        applied = camera.set_depth_processing(**command["depth_processing"])
                        state(
                            "filters_updated",
                            depth_processing=applied,
                            depth_filter_revision=camera.depth_filter_revision,
                        )
                    elif (
                        command["action"] == "demo_preview"
                        and warm is not None
                        and command.get("plan_directory")
                        and live is warm.tracker
                        and warm.matches(command["plan_directory"], preview=not command.get("prepare_for"))
                    ):
                        paused = False
                        # Apply refreshes every object without changing the editor's selected stage
                        # or the request ID it uses to accept preview frames.
                        if not command.get("prepare_for"):
                            preview_context = command["context"]
                            warm.context = dict(preview_context)
                            warm.prepared_for = None
                            state("tracking", message="Inspecting stage with the existing object identities")
                            continue
                    elif command["action"] in ("select", "demo_preview"):
                        if command["action"] == "demo_preview" and tracking_method != "mose3":
                            raise ValueError("Demo matching preview requires MoSE3")
                        preview_context = command.get("context")
                        displayed = frozen
                        if command.get("point") is not None:
                            frame_id = command.get("frame_id")
                            if depth_stream is not None:
                                displayed = next(
                                    (f for f, _ in reversed(processed_frames) if f.frame_id == frame_id),
                                    None,
                                )
                            elif displayed is None or displayed.frame_id != frame_id:
                                displayed = (
                                    displayed_frame
                                    if displayed_frame and displayed_frame.frame_id == frame_id
                                    else None
                                )
                            if displayed is None and (depth_stream is None or graph.needs("rigid_fit")):
                                with preview_lock:
                                    displayed = next(
                                        (f for f in reversed(preview_frames) if f.frame_id == frame_id), None
                                    )
                                if displayed is not None and depth_stream is not None:
                                    # A 2D camera preview has sensor depth only. Compute
                                    # selected model depth for the exact clicked image once.
                                    displayed = prepare_reference_frame(displayed)
                        latest_depth, latest_depth_ms = (
                            depth_stream.snapshot() if depth_stream is not None else (latest.snapshot(), 0.0)
                        )
                        selected = seed_frame(
                            command,
                            displayed,
                            latest_depth,
                            history.directory if history and depth_stream is None else None,
                        )
                        if depth_stream is not None:
                            selected_depth_ms = next(
                                (
                                    ms
                                    for f, ms in reversed(processed_frames)
                                    if f.frame_id == selected.frame_id
                                ),
                                latest_depth_ms,
                            )
                        paused = True
                        selection_image = image_snapshot(selected)

                        def loading(message, selection_image=selection_image):
                            state("loading_models", frame=selection_image, message=message)
                            print(f"Tracking startup: {message}", flush=True)

                        if not model_loaded:
                            loading("Loading tracking model…")
                            model = load_tracking_model(tracking_method, config, loading)
                            model_loaded = True
                        if stop.is_set():
                            break
                        if adapter is None:
                            loading("Loading SAM object detection and segmentation…")
                            adapter = Sam3TrackByDetectionAdapter(
                                device="cuda", resolution=vision.sam_resolution
                            )
                        if stop.is_set():
                            break
                        loading("Preparing object search…")
                        if live:
                            sequence = max(sequence, live.mask_source.next_click_sequence)
                            live.close()
                            if warm is not None and warm.tracker is live:
                                warm.tracker = None
                                warm.plan_directory = None
                            live = None
                        live_reference = None
                        last_row = None
                        # safe-destruct: replaceable preview in this worker's temporary directory
                        (directory / "reference.json").unlink(missing_ok=True)
                        source, sequence = new_selection(
                            adapter,
                            command.get("prompt", "").strip() or "selected object",
                            command.get("point"),
                            sequence,
                        )
                        source.detection_correction = vision.detection_correction.control(offline=False)
                        if command["action"] == "demo_preview":
                            from .mose3_demo_session import MoSE3DemoSession

                            loading("Finding the object in the demo reference…")
                            if warm is not None and command.get("plan_directory"):
                                loading("Preparing the shared demo and execution tracker…")

                                def recording_progress(message):
                                    if stop.is_set():
                                        raise ValueError("Demo preparation stopped")
                                    state("loading_models", message=message, preparing_recording=True)

                                live = warm.select(
                                    command["plan_directory"],
                                    preview_context,
                                    source,
                                    model,
                                    prepare_recorded_bundle,
                                    progress=recording_progress,
                                    preview=not command.get("prepare_for"),
                                )
                                # The scene may have changed while the recording was processed.
                                # Use the latest complete camera frame below, as on subsequent steps.
                                selected = None
                                state("loading_models", message="Matching demo objects to the live scene…")
                            else:
                                live = MoSE3DemoSession(
                                    settings,
                                    source,
                                    model,
                                    command["bundle"],
                                    preview_context,
                                    progress=loading,
                                    graph=graph,
                                    prepare_bundle=prepare_recorded_bundle,
                                    window_images=config.get("mose3_window_images", 4),
                                )
                                preview_context = live.context
                        else:
                            if on_observation is not None and tracking_method == "mose3":
                                live = session_factory(
                                    settings,
                                    source,
                                    model,
                                    kernels,
                                    pool,
                                    prepare_bundle=prepare_recorded_bundle,
                                )
                            else:
                                live = session_factory(settings, source, model, kernels, pool)
                        if tracking_method == "mose3":
                            live.input_debug = input_debug
                            live.set_context_strategy(
                                "visible_memory" if context_memory["enabled"] else "recent"
                            )
                        sam_active.set()
                        group_overlay = SceneGroupOverlay() if capabilities["groups"] else None
                        frozen, last_id, paused = None, -1, False
                        frame_rate = ProcessedFrameRate()
                    else:
                        raise ValueError("Unsupported control for this inspector")
                    if command["action"] == "demo_preview" and command.get("prepare_for"):
                        last_row = None
                        warm.prepare_apply(command["prepare_for"])
                        # Skip the selected preview and any depth result still in flight
                        # for the old scene. Start from the next complete camera capture.
                        selected = frozen = None
                        last_id = latest.snapshot().frame_id
                        frame_rate = ProcessedFrameRate()
                        state("tracking", message="Matching objects for this run…")
                        continue
                except Exception as exc:
                    if command["action"] == "apply_demo":
                        from .rollout_recording import finish_run

                        failed = Path(command["directory"])
                        finish_run(failed, state="failed", reason=str(exc))
                        write_snapshot(
                            failed / "execution.json",
                            {"state": "failed", "reason": str(exc), "warm_camera": True},
                        )
                    # Invalid clicks must not stop an existing session. Once
                    # replacement starts, the select path pauses explicitly.
                    preview_error = str(exc)
                    state("error", message=preview_error, depth_processing=camera.depth_processing)
                    traceback.print_exc()
                    if on_observation is not None:
                        raise  # An execution worker must stop its motor loop on tracker failure.
            if paused:
                if live is None and frozen is None and depth_stream is not None:
                    preview_frame, depth_ms = depth_stream.snapshot()
                    if preview_frame is not None and preview_frame.frame_id > last_model_preview_id:
                        packet = encode_rgbd_scene(
                            preview_frame,
                            {
                                "frame": preview_frame.frame_id,
                                "time_s": preview_frame.source_time_s,
                                "objects": {},
                                "scene_group_tracks": [],
                                "depth_source": depth_source_name,
                                "preview_model": True,
                                "tracking_method": tracking_method,
                                "capabilities": capabilities,
                            },
                            rgb_format="jpeg",
                        )
                        temporary = directory / "scene.tmp"
                        temporary.write_bytes(packet)
                        temporary.replace(directory / "scene.bin")
                        processed_frames.append((preview_frame, depth_ms))
                        last_model_preview_id = preview_frame.frame_id
                        state(
                            "error" if preview_error else "preview_model",
                            preview_model=True,
                            message=preview_error,
                            frame_id=preview_frame.frame_id,
                            depth_source=depth_source_name,
                            depth_processing=preview_frame.depth_processing,
                            timings={"depth_ms": depth_ms},
                        )
                stop.wait(0.02)
                continue
            # Until the live queries exist, initialization needs both the mask and depth.
            overlap = (
                selected is None
                and tracking_method == "mose3"
                and graph.needs("current_mask")
                and getattr(live, "rgb_ready", False)
            )
            pending_depth = None
            if selected is not None:
                frame, depth_ms = selected, selected_depth_ms
            elif overlap and depth_stream is not None:
                frame, depth_ms, pending_depth = depth_stream.tracking_input(after_id=last_id)
            elif depth_stream is not None:
                frame, depth_ms = depth_stream.snapshot()
            else:
                frame, depth_ms = latest.snapshot(), 0.0
            if frame is None or frame.frame_id <= last_id:
                stop.wait(0.005)
                continue
            try:
                if selected is not None:
                    loading("Finding the selected object…")
                processing_started = time.perf_counter()
                if overlap:
                    if mask_worker is None:
                        mask_worker = _MaskWorker()
                    prediction, measured_masks = mask_worker.predict(live, frame)
                    if pending_depth is not None:
                        frame, depth_ms = pending_depth.result()
                    # Record the inputs even if fitting fails. The mask thread
                    # is free until the next capture and reads immutable arrays.
                    display = mask_worker.pool.submit(prepare_display, frame, measured_masks[1])
                else:
                    measured_masks = live.measure_masks(frame)
                    masks_rle, display_rgb, display_depth = prepare_display(frame, measured_masks[1])
                # MoSE3 takes longer than acquisition. Keep its completed RGB and
                # anchors paired instead of drawing old points on the next image.
                if tracking_method == "surface":
                    processed_packet = encode_rgbd_scene(
                        frame,
                        {
                            "frame": frame.frame_id,
                            "time_s": frame.source_time_s,
                            "objects": {},
                            "scene_group_tracks": [],
                            "depth_source": depth_source_name,
                            "processed_input": True,
                            "tracking_method": tracking_method,
                            "capabilities": capabilities,
                            "masks_rle": masks_rle,
                        },
                        rgb_format="jpeg",
                        encoded_rgb=display_rgb,
                        depth=display_depth,
                    )
                    temporary = directory / "scene.tmp"
                    temporary.write_bytes(processed_packet)
                    temporary.replace(directory / "scene.bin")
                    state("processed", frame_id=frame.frame_id, depth_source=depth_source_name)
                if selected is not None:
                    loading("Computing the first tracking result…")
                enabled = tracking_method == "mose3" and config.get("optical_flow", True)
                # Only the RGB-D graph produces a fresh segmentation. Other graphs
                # provide visible model tracks directly, outside the recorded row.
                flow_points = {} if enabled and not graph.needs("current_mask") else None
                if overlap:
                    try:
                        row, matches, masks = live.step(
                            frame, measured_masks=measured_masks, rgb_prediction=prediction
                        )
                    finally:
                        masks_rle, display_rgb, display_depth = display.result()
                        del prediction
                    # Avoid summing overlapping mask and RGB times.
                    row["processing_ms"] = (time.perf_counter() - processing_started) * 1000
                elif flow_points is not None:
                    row, matches, masks = live.step(
                        frame, measured_masks=measured_masks, flow_points=flow_points
                    )
                else:
                    row, matches, masks = live.step(frame, measured_masks=measured_masks)
                if tracking_method == "mose3":
                    for obj in row["objects"].values():
                        diagnostics = obj.setdefault("diagnostics", {})
                        diagnostics["current_depth_source"] = (
                            depth_source_name if graph.needs("depth") else None
                        )
                        if graph.needs("depth"):
                            diagnostics.setdefault("reference_depth_source", depth_source_name)
                last_row = row
                if tracking_method == "mose3" and preview_context is None and live_reference is None:
                    live_reference = retain_tracking_reference(directory, frame, row)
                observe = on_observation
                if warm is not None and live is warm.tracker:
                    warm.attach_context(row)
                    observe = warm.observe
                if flow is not None:
                    flow.reset(
                        frame,
                        row,
                        masks,
                        observe,
                        enabled=enabled,
                        points=flow_points,
                        native=not graph.needs("metric_motion"),
                        use_depth=graph.needs("depth"),
                    )
                elif observe is not None:
                    observe(frame, row)
                render_started = time.perf_counter()
                packet, summary = live_scene_result(
                    frame,
                    live,
                    row,
                    masks,
                    matches,
                    group_overlay=group_overlay,
                    depth_processing=frame.depth_processing,
                    depth_source=depth_source_name,
                    rgb_format="jpeg",
                    encoded_rgb=display_rgb,
                    depth=display_depth,
                    # The step returns the masks it was given, unedited; their runs are made.
                    masks_rle=masks_rle if masks is measured_masks[1] else None,
                )
                temporary = directory / "scene.tmp"
                temporary.write_bytes(packet)
                temporary.replace(directory / "scene.bin")
                if history:
                    history.attach_result(packet, summary)
                if warm is not None and warm.active:
                    warm.record_result(frame, packet, summary, depth_source_name, masks_rle)
                completed = time.perf_counter()
                state(
                    "tracking",
                    frame_id=frame.frame_id,
                    depth_processing=frame.depth_processing,
                    depth_source=depth_source_name,
                    depth_filter_revision=frame.depth_filter_revision,
                    method=live.method,
                    object_statuses={role: obj.get("status") for role, obj in row["objects"].items()},
                    history={"dropped_frames": history.dropped, "error": history.error} if history else None,
                    timings={
                        "processed_fps": frame_rate.add(frame, completed),
                        "overlap": overlap,
                        "processing_ms": row["processing_ms"],
                        "mask_ms": row["mask_ms"],
                        "depth_ms": depth_ms,
                        "image_matching_ms": row.get("scene_point_tracking_ms", 0.0),
                        "scene_groups_ms": row.get("group_update_ms", 0.0),
                        "scene_group_stages": row.get("scene_groups", {}).get("stages", {}),
                        "display_ms": (time.perf_counter() - render_started) * 1000,
                        "skipped_camera_frames": max(0, frame.frame_id - last_id - 1) if last_id >= 0 else 0,
                        "age_ms": (time.perf_counter() - frame.source_time_s) * 1000,
                    },
                )
                last_id = frame.frame_id
                displayed_frame = frame
                if depth_stream is not None:
                    # A pick can refer to any recently displayed processed
                    # image, including tracking output, not just model preview.
                    processed_frames.append((frame, depth_ms))
            except Exception as exc:
                paused = True
                if warm is not None and warm.active:
                    warm.finish(exc)
                state("error", message=str(exc))
                traceback.print_exc()
                if on_observation is not None:
                    raise
        if depth_stream is not None and depth_stream.error is not None:
            raise RuntimeError("Depth stream failed") from depth_stream.error
        if errors:
            raise RuntimeError(errors[0])
    except Exception as exc:
        if warm is not None and warm.active:
            warm.finish(exc)
        state("error", message=str(exc))
        raise
    finally:
        stop.set()
        if warm is not None:
            warm.close()
        for recording in preview_recordings:
            recording.close()
        if mask_worker is not None:
            mask_worker.close()
        input_debug.close()
        if depth_stream:
            depth_stream.join(timeout=2)
        if parked_depth_stream:
            parked_depth_stream.join(timeout=2)
        if live:
            live.close()
        if pool:
            pool.close()
        if capture:
            capture.join(timeout=2)
        if flow is not None:
            flow.close()
        if camera and camera.is_connected:
            camera.disconnect()
        if history:
            history.close()


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    run(args.directory, json.loads((args.directory / "config.json").read_text()))


if __name__ == "__main__":
    main()

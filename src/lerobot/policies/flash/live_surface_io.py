"""Frame-bound selection and snapshot transport for camera inspection."""

import base64
import json
import struct
import uuid
from pathlib import Path

import cv2
import numpy as np

from .appearance import Sam3MaskSource
from .observations import RGBDFrame


def tracker_depth_layout(rgb: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Adapt the camera's H×W×1 recording layout to FLASH's H×W depth map."""
    if depth.shape == (*rgb.shape[:2], 1):
        return depth[..., 0]
    if depth.shape == rgb.shape[:2]:
        return depth
    raise ValueError("camera depth is not aligned with RGB")


def write_snapshot(path: Path, value: dict) -> None:
    write_snapshot_text(path, json.dumps(value, allow_nan=False))


def write_snapshot_text(path: Path, text: str | bytes) -> None:
    """Replace ``path`` so that a reader sees either the old or the new contents."""
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(text.encode() if isinstance(text, str) else text)
    temporary.replace(path)


def image_snapshot(frame: RGBDFrame) -> dict:
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Could not encode the camera image")
    return {
        "frame_id": frame.frame_id,
        "captured_s": frame.source_time_s,
        "width": frame.rgb.shape[1],
        "height": frame.rgb.shape[0],
        "intrinsics": frame.intrinsics.tolist(),
        "depth_m_per_unit": frame.depth_m_per_unit,
        "depth_processing": frame.depth_processing,
        "depth_filter_revision": frame.depth_filter_revision,
        "image": "data:image/jpeg;base64," + base64.b64encode(encoded).decode(),
    }


def retain_tracking_reference(directory: Path, frame: RGBDFrame, row: dict) -> dict | None:
    """Keep the actual MoSE3 query image and its initial anchors outside rolling history."""
    objects = [
        obj
        for obj in row["objects"].values()
        if obj.get("anchors") and obj.get("diagnostics", {}).get("reference_frame") == frame.frame_id
    ]
    if not objects:
        return None
    reference = {
        "key": uuid.uuid4().hex,
        "frame": frame.frame_id,
        "name": " · ".join(obj["name"] for obj in objects),
    }
    outlines = [point for obj in objects for contour in obj.get("contours", []) for point in contour]
    bounds = None
    if outlines:
        points = np.asarray(outlines)
        bounds = [*points.min(axis=0).tolist(), *(points.max(axis=0) + 1).tolist()]
    write_snapshot(
        directory / "reference.json",
        {
            **reference,
            "snapshot": image_snapshot(frame),
            "landmarks": [anchor for obj in objects for anchor in obj["anchors"]],
            "bounds_xyxy": bounds,
        },
    )
    return reference


def preview_depth_packet(frame: RGBDFrame) -> bytes:
    """Frame ID plus aligned uint16 depth for the optional live Depth preview.

    The preview replaces one file at camera-preview cadence; it is not a
    second tracking input or a retained recording.
    """
    before = getattr(frame, "depth_before_filters", None)
    return (
        struct.pack("<I", frame.frame_id)
        + frame.depth.astype("<u2", copy=False).tobytes()
        + (before.astype("<u2", copy=False).tobytes() if before is not None else b"")
    )


def seed_frame(
    command: dict,
    displayed: RGBDFrame | None,
    latest: RGBDFrame | None,
    history_directory: Path | None = None,
) -> RGBDFrame:
    """Bind a click to the RGB-D frame that produced the displayed image."""
    if command.get("point") is not None:
        if (displayed is None or command.get("frame_id") != displayed.frame_id) and history_directory:
            # The preview cache is deliberately short. The raw camera history
            # can still resolve a displayed frame after network/UI latency.
            from .tracking_history import decode_record, read_packet

            try:
                displayed = decode_record(read_packet(history_directory, command.get("frame_id")))[0]
            except FileNotFoundError:
                displayed = None
        if displayed is None or command.get("frame_id") != displayed.frame_id:
            raise ValueError("That image is no longer available; click the current image again")
        x, y = command["point"]
        if not (0 <= x < displayed.rgb.shape[1] and 0 <= y < displayed.rgb.shape[0]):
            raise ValueError("The selected point is outside the camera image")
        return displayed
    frame = latest
    if frame is None:
        raise ValueError("Wait for the camera image")
    return frame


def new_selection(adapter, label: str, point, sequence: int):
    """Reuse weights, explicitly forget the old instance, and advance click IDs.

    SAM's video reset preserves clicked masks for scrub/recovery; selecting a
    different object must clear those masks through its public control API.
    """
    sequence += 1
    adapter.set_control({"click_seq": sequence, "clicks": {"debug": []}})
    adapter.reset()
    sequence += 1
    source = Sam3MaskSource(
        {"object": label},
        camera_id="debug",
        seed_points_by_role={"object": tuple(point)} if point else None,
        click_sequence_start=sequence,
        adapter_factory=lambda **_: adapter,
    )
    return source, sequence

"""Frame-aligned display packet from the live shared session; no estimation."""

import json
import struct

import cv2
import numpy as np
import orjson

from lerobot.policies.flash.live_tracking import tracking_capabilities
from lerobot.policies.flash.pipeline_version import MOSE3_PIPELINE_VERSION, PIPELINE_VERSION
from lerobot.policies.flash.result_record import mask_runs, result_summary
from lerobot.policies.flash.surface_observation import move

from .flash_pose_overlay import reference_axes


def loss_reason(status, details):
    """Explain an unavailable pose using the checks made on this frame."""
    if status != "lost":
        return None
    reason = details.get("reason")
    if reason == "no_mask":
        return "Object mask missing"
    if reason == "insufficient_depth":
        return "Too few usable depth points"
    if reason == "not_initialized":
        return "No starting surface yet"
    if reason == "surface_removed":
        return "Saved surface unavailable"
    if reason == "surface_group_disagreement":
        return "Surface and tracked point group disagree"
    if reason == "innovation_conflict":
        return "Visible fit rejected by motion filter"
    if reason == "fused_pose_contradicts_observation":
        return "Motion-fused pose contradicts current depth"
    prediction = details.get("prediction_geometry")
    check = prediction or (details.get("fit") or {}).get("candidate_check") or {}
    subject = "Group pose" if prediction else "Fit"
    if check.get("scene_depth_coherent_protrusion"):
        cause = f"{subject} protrudes into measured empty space"
    elif check.get("has_visible_overlap") is False:
        cause = f"{subject} misses the visible surface"
    elif check.get("geometry_accepted") is False:
        cause = f"{subject} disagrees with measured depth"
    elif reason == "insufficient_surface_overlap" or check.get("accepted") is False:
        cause = "Too little overlap with the saved surface"
    else:
        cause = "No pose passed the current image checks"
    return cause


def encode_rgbd_image(frame, rgb_format):
    color = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    if rgb_format == "jpeg":
        # Live camera history retains lossless RGB; this copy is only for display.
        ok, encoded = cv2.imencode(".jpg", color, [cv2.IMWRITE_JPEG_QUALITY, 95])
    elif rgb_format == "png":
        ok, encoded = cv2.imencode(".png", color)
    else:
        raise ValueError(f"Unsupported scene image format: {rgb_format}")
    if not ok:
        raise ValueError("Cannot encode RGB frame")
    return encoded.tobytes()


def scene_depth(frame):
    """The scene packet's depth: metric float32, zero where the camera has no depth."""
    depth = frame.metric_depth()
    return np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype("<f4")


def encode_rgbd_scene(frame, header, *, rgb_format="png", encoded_rgb=None, depth=None):
    """Precondition: ``encoded_rgb`` and ``depth``, when given, are ``encode_rgbd_image(frame, rgb_format)``
    and ``scene_depth(frame)`` of this ``frame``."""
    if depth is None:
        depth = scene_depth(frame)
    before = frame.depth_before_filters
    before_bytes = before.astype("<u2", copy=False).tobytes() if before is not None else b""
    if encoded_rgb is None:
        encoded_rgb = encode_rgbd_image(frame, rgb_format)
    header = {
        **header,
        "camera": {
            "width": depth.shape[1],
            "height": depth.shape[0],
            "intrinsics": frame.intrinsics.tolist(),
        },
        "depth_bytes": depth.nbytes,
        "depth_before_filter_bytes": len(before_bytes),
        "depth_m_per_unit": 1.0,  # The primary depth payload is already metric float32.
        "rgb_format": rgb_format,
        "depth_before_filter_m_per_unit": frame.depth_m_per_unit,
        "source_frame_id": frame.frame_id,
        "available_time_s": frame.available_time_s,
        "base_from_camera": frame.base_from_camera.tolist(),
        "calibration_version": frame.calibration_version,
    }
    # Compact JSON, about ten times faster than the standard library on this
    # header. Unlike json.dumps(allow_nan=False), NaN and infinities become null
    # and text is UTF-8 rather than ASCII.
    try:
        metadata = orjson.dumps(header, option=orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_NON_STR_KEYS)
    except TypeError:  # An integer beyond 64 bits or a lone surrogate, which json.dumps writes.
        metadata = json.dumps(header, allow_nan=False, separators=(",", ":")).encode()
    return struct.pack("<I", len(metadata)) + metadata + depth.tobytes() + before_bytes + encoded_rgb


def published_surface(points, result, method):
    """Stored-surface points in the coordinates of the published pose, so the two draw together.

    The stored surface is saved in the fit's coordinates. ``pose_from_earlier_frame``
    publishes another pose than the fit's own; drawn with that pose as they are, the
    points would sit off the object by the drift the setting removes.
    """
    own = result.get(method + "_details", {}).get("fit_camera_from_reference")
    pose = result.get(method)
    if own is None or pose is None:
        return points
    return move(np.asarray(points, dtype=float), np.linalg.inv(pose) @ np.asarray(own, dtype=float))


def object_evidence(result, method):
    """The same saved decision fields in video inspection and live history."""
    status = result.get(method + "_status")
    details = result.get(method + "_details", {})
    fit = details.get("fit") or {}
    # These are attempted poses, never published estimates. Keep the local fit
    # separate from the fallback group pose: either may fail a different check.
    rejected_poses = (
        {
            "fit": fit.get("rejected_camera_from_reference")
            or details.get("candidate_camera_from_reference")
            or (details.get("kalman") or {}).get("observation_pose"),
            "prediction": (
                details.get("unpublished_camera_from_reference")
                if (details.get("prediction_geometry") or {}).get("accepted") is False
                else None
            ),
        }
        if status == "lost"
        else {"fit": None, "prediction": None}
    )
    return {
        "pose": result.get(method),
        "status": status,
        "reason": loss_reason(status, details),
        "reason_code": details.get("reason") if status == "lost" else None,
        "rejected_poses": rejected_poses,
        "diagnostics": {key: value for key, value in details.items() if key != "group"},
    }


def frame_evidence(row, masks, masks_rle=None):
    """Precondition: ``masks_rle``, when given, is ``mask_runs(masks)``."""
    # Preserve the exact masks, including holes. Display contours alone cannot
    # reproduce the observation supplied to the pipeline.
    return {
        "evidence_schema": 1,
        "result": row,
        "masks_rle": mask_runs(masks) if masks_rle is None else masks_rle,
    }


def live_scene_packet(
    frame,
    live,
    row,
    masks,
    matches=None,
    *,
    group_overlay=None,
    depth_processing=None,
    depth_source="sensor",
    rgb_format="png",
    encoded_rgb=None,
):
    return live_scene_result(
        frame,
        live,
        row,
        masks,
        matches,
        group_overlay=group_overlay,
        depth_processing=depth_processing,
        depth_source=depth_source,
        rgb_format=rgb_format,
        encoded_rgb=encoded_rgb,
    )[0]


def live_scene_result(
    frame,
    live,
    row,
    masks,
    matches=None,
    *,
    group_overlay=None,
    depth_processing=None,
    depth_source="sensor",
    rgb_format="png",
    encoded_rgb=None,
    depth=None,
    masks_rle=None,
):
    """``(packet, summary)``: ``live_scene_packet`` and the history's ``result_summary`` of its header.

    Precondition: ``encoded_rgb``, ``depth`` and ``masks_rle``, when given, are
    ``encode_rgbd_image(frame, rgb_format)``, ``scene_depth(frame)`` and
    ``mask_runs(masks)``, so a caller that already made them for this frame
    does not make them again.
    """
    if depth is None:
        depth = scene_depth(frame)
    if live.method == "mose3":
        header = {
            "frame": frame.frame_id,
            "time_s": frame.source_time_s,
            "method": live.method,
            "tracking_method": "mose3",
            "pipeline_version": MOSE3_PIPELINE_VERSION,
            "capabilities": tracking_capabilities("mose3", getattr(live, "graph", None)),
            "graph": live.graph.describe() if getattr(live, "graph", None) else None,
            "mose3": row.get("mose3"),
            "mose3_by_object": row.get("mose3_by_object"),
            "demo_preview": row.get("demo_preview"),
            "objects": row["objects"],
            "scene_group_tracks": [],
            **frame_evidence(row, masks, masks_rle),
            "image_matches": matches,
            "depth_processing": depth_processing,
            "depth_source": depth_source,
            "depth_filter_revision": frame.depth_filter_revision,
        }
        packet = encode_rgbd_scene(frame, header, rgb_format=rgb_format, encoded_rgb=encoded_rgb, depth=depth)
        return packet, result_summary(header, depth.nbytes)
    objects = {}
    for role, reference in live.engine.references.items():
        track = live.engine.candidates[live.method][role]
        result = row["objects"][role]
        contours, _ = cv2.findContours(
            masks[role].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        group = result[live.method + "_details"].get("group", {})
        objects[role] = {
            "name": live.mask_source.prompts[role],
            "surface": np.asarray(published_surface(track.store.points, result, live.method)).tolist(),
            **object_evidence(result, live.method),
            "axis_points": reference_axes(reference).tolist(),
            "surface_used": track._prepared_reference.points.tolist()
            if track._prepared_reference is not None
            else [],
            "contours": [c[:, 0].tolist() for c in contours],
            "group_tracks": group,
        }
    # A missing mask/initialization still needs a useful image and status.
    for role in live.engine.sessions:
        result = row["objects"][role]
        objects.setdefault(
            role,
            {
                "name": live.mask_source.prompts[role],
                "surface": [],
                **object_evidence(result, live.method),
                "contours": [],
            },
        )
    header = {
        "frame": frame.frame_id,
        "time_s": frame.source_time_s,
        "method": live.method,
        "tracking_method": "surface",
        "capabilities": tracking_capabilities("surface"),
        "pipeline_version": PIPELINE_VERSION,
        "objects": objects,
        "scene_group_tracks": (
            group_overlay.update(
                row.get("scene_group_tracks", []), frame_size=(frame.rgb.shape[1], frame.rgb.shape[0])
            )
            if group_overlay is not None
            else row.get("scene_group_tracks", [])
        ),
        **frame_evidence(row, masks, masks_rle),
        "image_matches": matches,
        "depth_processing": depth_processing,
        "depth_source": depth_source,
        "depth_filter_revision": frame.depth_filter_revision,
    }
    packet = encode_rgbd_scene(frame, header, rgb_format=rgb_format, encoded_rgb=encoded_rgb, depth=depth)
    return packet, result_summary(header, depth.nbytes)

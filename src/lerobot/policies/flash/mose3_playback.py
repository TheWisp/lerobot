"""Read saved MoSE3 references and input windows without loading a model."""

import gzip
import json
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import numpy as np

from .demo_document import DEMO_FPS, DemoDocument
from .demo_preview import demo_stages, preview_tracks
from .live_surface_io import image_snapshot
from .observations import RGBDFrame
from .tracking_graph import pose_mode_from_options


def execution_stages(directory, plan, stages, *, per_arm=False):
    """Intended stage on the controller's clock, independent of perception success."""
    path = Path(directory) / "events.jsonl"
    timeline = []
    if not path.exists():
        return timeline
    with path.open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                continue
            # A coordinated movement emits one "moving" state for the whole
            # window. The dispatched command identifies the actual demo frame.
            if per_arm and '"control.tick"' in line:
                receipt = json.loads(line)["tick"].get("receipt")
                if receipt:
                    kind, _, frame = receipt["requested"]["interval"].partition(":")
                    if kind in {"entry", "demo"} and frame.isdigit():
                        timeline.append({"time_s": receipt["dispatched_s"], "demo_frame": int(frame)})
                continue
            if '"execution.state"' not in line:
                continue
            event = json.loads(line)
            if event.get("kind") != "execution.state" or event.get("state") == "reading final state":
                continue
            index = event.get("keyframe")
            if not isinstance(index, int) or index < 0 or not plan["keyframes"]:
                continue
            key = plan["keyframes"][min(index, len(plan["keyframes"]) - 1)]
            if per_arm:
                timeline.append({"time_s": event["time_s"], "demo_frame": key["frame"]})
                continue
            stage = next((i for i, s in enumerate(stages) if s["start"] <= key["frame"] <= s["end"]), None)
            if stage is not None and (not timeline or stage != timeline[-1]["stage_index"]):
                timeline.append({"time_s": event["time_s"], "stage_index": stage})
    return sorted(timeline, key=lambda row: row["time_s"])


def references(directory):
    directory = Path(directory)
    plan = json.loads((directory / "plan.json").read_text())
    if plan.get("tracking_method") != "mose3":
        return None
    source = json.loads((directory / "source.json").read_text())["entry"]
    document = DemoDocument.model_validate(plan["document"])
    stages = demo_stages(document)
    tracks = preview_tracks(document, plan.get("robot_cartesian", {}).get("arms", {}), stages)
    previews = {}
    for stage in plan["stages"]:
        index = stage["context"]["stage_index"]
        saved = directory / f"mose3-reference-{index:04d}.json"
        if saved.is_file():
            previews[str(index)] = json.loads(saved.read_text())
            continue
        # Older rollouts retained RGB but not the reference landmarks. Display
        # that evidence honestly; never invent axes by rerunning a new tracker.
        bundle = directory / stage["bundle"]
        if not bundle.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Invalid saved reference path")
        with np.load(bundle, allow_pickle=False) as data:
            frame = RGBDFrame(
                int(data["frame_ids"][0]),
                data["rgb"][0],
                data["depth"][0],
                data["intrinsics"],
                1.0,
                np.eye(4),
                0.0,
                0.0,
                "recorded-demo",
            )
            previews[str(index)] = {
                "snapshot": image_snapshot(frame),
                "landmarks": [],
                "reference_frame": frame.frame_id,
                "bounds_xyxy": None,
            }
    return {
        "demo_id": source["id"],
        "entry": source,
        "episode": source["episode"],
        "camera": document.camera,
        "fps": DEMO_FPS,
        "length": max(s["end"] for s in stages) + 1,
        "stages": stages,
        "tracks": tracks,
        "stage_timeline": execution_stages(directory, plan, stages, per_arm=bool(tracks)),
        "references": previews,
        "tracking_options": plan.get("tracking_options", {}),
        "depth_source": plan.get("depth_source", "sensor"),
        # Historical Off runs used metric model motion; preserve what they ran.
        "mose3_pose_mode": plan.get("mose3_pose_mode")
        or ("model" if plan.get("rgbd_assistance") is False else pose_mode_from_options(plan)),
    }


@lru_cache(maxsize=8)
def _archive_index(directory, mtime_ns):
    return sorted(int(p.name.split(".")[0]) for p in Path(directory).glob("*.json.gz"))


@lru_cache(maxsize=32)
def _snapshot(path, mtime_ns):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def inputs(directory, frame):
    """Return the last captured model call at/before a playback capture.

    The writer is bounded to one pending encode and at most five snapshots/s.
    Capture IDs expose any gap; this never interpolates or re-infers predictions.
    """
    archive = Path(directory) / "mose3-inputs"
    if not archive.is_dir():
        return _legacy_inputs(str(directory), frame)
    ids = _archive_index(str(archive), archive.stat().st_mtime_ns)
    index = bisect_right(ids, frame) - 1
    if index < 0:
        return {"snapshot": None, "reason": "No MoSE3 call recorded before this frame."}
    path = archive / f"{ids[index]:010d}.json.gz"
    return {
        "snapshot": _snapshot(str(path), path.stat().st_mtime_ns),
        "requested_frame": frame,
        "exact_frame": ids[index] == frame,
    }


@lru_cache(maxsize=24)
def _legacy_inputs(directory, frame):
    """Old runs kept window identities and camera RGB, but not per-input predictions."""
    from .tracking_history import decode_record, read_packet

    camera = Path(directory) / "camera"
    paths = sorted(p for p in camera.glob("*.overlay.json") if int(p.name.split(".")[0]) <= frame)
    for path in reversed(paths):
        header = json.loads(path.read_text())
        model = header.get("mose3") or {}
        ids = model.get("input_frame_ids")
        if not ids:
            continue
        images = []
        for i, frame_id in enumerate(ids):
            try:
                captured, *_ = decode_record(read_packet(camera, frame_id))
            except FileNotFoundError:
                return {"snapshot": None, "reason": "An input frame is missing from this older rollout."}
            images.append(
                {
                    "frame_id": frame_id,
                    "image": image_snapshot(captured)["image"],
                    "tracks": [],
                    "role": "Reference"
                    if i == 0
                    else "Current"
                    if i == len(ids) - 1
                    else "Retained"
                    if frame_id in model.get("retained_frame_ids", [model.get("memory_frame_id")])
                    else "Recent",
                }
            )
        return {
            "snapshot": {
                **model,
                "frame_id": header["frame"],
                "images": images,
                "query_groups": [],
                "stage_index": (header.get("demo_preview") or {}).get("stage_index"),
            },
            "requested_frame": frame,
            "exact_frame": header["frame"] == frame,
            "reason": "Saved input frames; this older run did not save per-image point predictions.",
        }
    return {"snapshot": None, "reason": "No tracked input window before this frame."}

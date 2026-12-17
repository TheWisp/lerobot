"""Stage-bound inputs for camera-only MoSE3 previews, separate from execution."""

import hashlib
import json
from pathlib import Path

from .demo_document import atomic_json, load_document
from .demo_tracking import DemoFrames
from .live_surface_io import image_snapshot
from .mose3_recorded_depth import save_recorded_bundle
from .mose3_session import MODEL_REVISION

PREVIEW_VERSION = 7


def demo_stages(document):
    """Each simultaneously required object is independently selectable for inspection."""
    from .demo_ranges import demo_windows

    names = {obj.id: obj.name for obj in document.objects}
    return [stage for window in demo_windows(document) for stage in window.stages(names)]


def preview_tracks(document, arm_names, stages):
    """Show each marked range on its own arm, reusing the matching reference from Apply."""
    from .demo_ranges import demo_windows

    if len(arm_names) < 2:
        return {}
    names = {"world": "World", **{obj.id: obj.name for obj in document.objects}}
    indices = {(stage["start"], stage["reference"]): i for i, stage in enumerate(stages)}
    tracks = {name: [] for name in sorted(arm_names)}
    for window in demo_windows(document):
        for lane in window.lanes:
            label = lane.label
            if lane.reference != lane.destination:
                label = f"{names[lane.reference]} → {names[lane.destination]}"
            # Two objects can participate in a single transition. They share
            # the clip but have different saved reference images.
            roles = dict.fromkeys(r for r in (lane.reference, lane.destination) if r != "world")
            for role in roles or ["world"]:
                item = {
                    "start": lane.start,
                    "end": lane.end,
                    "reference": role,
                    "name": names[role],
                    "label": label,
                    "reference_index": indices[window.start, role] if role != "world" else None,
                }
                for arm in lane.arms or arm_names:
                    tracks[arm].append(item)
    return tracks


def prepare_preview(dataset, entry, stage_index, revision, directory):
    document, source = load_document(dataset, entry["episode"])
    if document.revision != revision:
        raise ValueError("Demo changed; select it again")
    stages = demo_stages(document)
    if not 0 <= stage_index < len(stages):
        raise ValueError("Select a marked keyframe or range")
    stage = stages[stage_index]
    if stage["reference"] == "world":
        raise ValueError("This stage is world-relative and needs no object matching")
    # Preview uses the same author-selected identity as Apply. A stage-entry
    # image can already be occluded and must not silently reseed that identity.
    candidates = [document.reference_frame]
    context = {
        "preview_version": PREVIEW_VERSION,
        "model_revision": MODEL_REVISION,
        "demo_id": entry["id"],
        "document_revision": revision,
        "source": source["identity"],
        "stage_index": stage_index,
        "stage": stage,
        "camera": document.camera,
        "reference_frame": document.reference_frame,
        "reference_candidates": candidates,
        "object_reference_frame": document.reference_frame,
        "action_eligible": False,
    }
    key = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
    destination = Path(directory) / key
    bundle = destination / "reference.npz"
    if not bundle.exists() or not (destination / "images.json").exists():
        frames = [
            next(
                iter(
                    DemoFrames(
                        dataset, entry["episode"], document.model_copy(update={"reference_frame": index})
                    )
                )
            )
            for index in candidates
        ]
        destination.mkdir(parents=True, exist_ok=True)
        temporary = destination / "reference.tmp.npz"
        save_recorded_bundle(
            temporary, candidates, frames, DemoFrames(dataset, entry["episode"], document).stereo_geometry
        )
        atomic_json(
            destination / "images.json",
            {str(i): image_snapshot(f) for i, f in zip(candidates, frames, strict=True)},
        )
        temporary.replace(bundle)
    if load_document(dataset, entry["episode"])[0].revision != revision:
        raise ValueError("Demo changed; select it again")
    context["reference_key"] = key
    images = json.loads((destination / "images.json").read_text())
    return {
        "context": context,
        "bundle": str(bundle),
        "images": images,
        "image": images[str(document.reference_frame)],
    }

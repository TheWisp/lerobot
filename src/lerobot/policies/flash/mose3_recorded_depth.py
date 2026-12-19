"""Recorded depth inputs and cached preparation using the live depth provider.

Inference runs in the recording worker or reuses the warm camera provider. The GUI only
packs recorded inputs; it never initializes another GPU model during preview.
"""

import hashlib
import os
from pathlib import Path

import numpy as np

from .depth_enhancement import needs_stereo_pair, tracking_frame_with_depth_source
from .observations import RGBDFrame

RECORDED_DEPTH_VERSION = 1


def bundle_arrays(frame_ids, frames, stereo_geometry):
    arrays = {
        "frame_ids": np.asarray(frame_ids),
        "rgb": np.stack([f.rgb for f in frames]),
        "depth": np.stack([f.metric_depth() for f in frames]),
        "intrinsics": frames[0].intrinsics,
        "depth_source": np.asarray("sensor"),
    }
    if stereo_geometry is not None:
        arrays.update(
            infrared_left=np.stack([f.infrared_left for f in frames]),
            infrared_right=np.stack([f.infrared_right for f in frames]),
            left_intrinsics=stereo_geometry[0],
            color_from_left=stereo_geometry[1],
            baseline_m=np.asarray(stereo_geometry[2]),
        )
    return arrays


def save_recorded_bundle(path, frame_ids, frames, stereo_geometry):
    arrays = bundle_arrays(frame_ids, frames, stereo_geometry)
    # Rebuilding a plan must never truncate a bundle linked into a past run.
    path = Path(path)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def depth_cache():
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "lerobot/flash/recorded-depth"


def prepare_depth_bundle(path, source, name, *, cache_root=None, in_memory=False):
    """Return a bundle with the requested depth, caching each immutable capture.

    The caller serializes use of the provider with any live depth inference.
    Changing stage ranges does not invalidate depth for an unchanged image.
    """
    if name == "sensor":
        return path
    if source is None:
        raise ValueError(f"Recorded {name} depth needs the selected live depth model")
    root = Path(cache_root) if cache_root is not None else depth_cache()
    root.mkdir(parents=True, exist_ok=True)
    if isinstance(path, dict) and in_memory:
        data = dict(path)
    else:
        path = Path(path)
        with np.load(path, allow_pickle=False) as stored:
            data = dict(stored)
    if str(data.get("depth_source", "sensor")) != "sensor":
        raise ValueError("Recorded depth preparation requires the original sensor bundle")
    stereo = None
    if "infrared_left" in data:
        stereo = data["left_intrinsics"], data["color_from_left"], float(data["baseline_m"])
    if needs_stereo_pair(name) and stereo is None:
        raise ValueError("This demo has no recorded stereo IR inputs; select sensor depth or re-record it")
    depths, keys = [], []
    for index, frame_id in enumerate(data["frame_ids"]):
        infrared = {key: data[key][index] for key in ("infrared_left", "infrared_right") if key in data}
        frame = RGBDFrame(
            int(frame_id),
            data["rgb"][index],
            data["depth"][index],
            data["intrinsics"],
            1.0,
            np.eye(4),
            0.0,
            0.0,
            "recorded-camera",
            **infrared,
        )
        digest = hashlib.sha256(f"{RECORDED_DEPTH_VERSION}:{name}".encode())
        for value in (frame.rgb, frame.depth, frame.intrinsics, *infrared.values(), *(stereo or ())):
            array = np.ascontiguousarray(value)
            digest.update(f"{array.dtype}:{array.shape}".encode())
            digest.update(array.tobytes())
        key = digest.hexdigest()
        cached = root / f"{key}.npy"
        if cached.exists():
            depth = np.load(cached, allow_pickle=False)
            if depth.shape != frame.depth.shape or depth.dtype != np.float32:
                raise ValueError(f"Invalid recorded depth cache: {cached}")
        else:
            selected = tracking_frame_with_depth_source(frame, source, stereo)
            depth = selected.metric_depth().astype(np.float32)
            temporary = root / f"{key}.{os.getpid()}.tmp.npy"
            np.save(temporary, depth, allow_pickle=False)
            temporary.replace(cached)
        depths.append(depth)
        keys.append(key)
    data.update(depth=np.stack(depths), depth_source=np.asarray(name), depth_keys=np.asarray(keys))
    if in_memory:
        # Motion batches are consumed once. Avoid writing and immediately
        # decompressing a second copy of RGB, stereo and calculated depth.
        return data
    key = hashlib.sha256(("keys:" + "".join(keys) + str(path)).encode()).hexdigest()
    destination = path.with_name(f"{path.stem}.{name}.{key[:16]}.npz")
    if not destination.exists():
        temporary = destination.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **data)
        temporary.replace(destination)
    return destination

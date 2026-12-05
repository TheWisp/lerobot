"""A still gamepad that the arm's cable and gripper pass over: frozen inputs through the live tracker.

Only the saved SAM3 masks and learned depth are frozen. Image matching, motion groups,
fitting, filtering and surface refresh run sequentially with the shared default settings,
as the demo editor runs them. No saved pose is a tracker input.

    PYTHONPATH=src:. uv run python -m benchmarks.flash_pregrasp_drift --export RECORDING TRACKING
"""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from lerobot.policies.flash.live_surface_session import LIVE_METHOD, LiveSurfaceSession
from lerobot.policies.flash.observations import RGBDFrame
from lerobot.policies.flash.surface_session_config import defaults, validate

FIXTURE = Path(__file__).resolve().parents[1] / "tests/policies/flash/fixtures/pregrasp_drift_20261201"
ROLE = "object"
VIDEO = "videos/observation.images.overhead/chunk-000/file-000.mp4"
DEPTH_UNIT_M = 0.00005  # 0.05 mm steps; the largest rounding error is 0.025 mm
LABELS = {
    "source_recording": "542a617486774239a551df3ffef6deda",
    "recording_name": "demo with wrist new clean",
    "recorded": "2026-12-01 23:17, SO-107 arm, overhead RealSense 848x480 at 30 fps",
    "object_role": "object_1",
    "object_name": "green gamepad",
    # The reference image, then the arm's approach and the whole pass over the still gamepad.
    "frames": [0, *range(250, 389)],
    "still_last_frame": 388,
    "clear_view_frames": [250, 263],
    "depth_region": [0, 120, 360, 360],
    "annotation": "The gamepad lies still from image 0 until the gripper first pushes on it at image 389, "
    "the first image where the jaw command exceeds its reading by more than 0.5 (0.41 at 388). Its right "
    "end (x 165-220, y 198-270 px), matched in the RGB image against image 0, is within 0.34 px (0.24 mm "
    "at 0.43 m) at all 315 images through 388 where nothing covers it (match score at least 0.99); the "
    "cable and gripper cover it at images 272-345; it first moves more than 1 px at image 396. Its mask "
    "covers at least 98.6% of its image-0 mask through image 263; from 264 the cable and then the gripper "
    "hide up to 27% of it (image 387). There are no independent 6D pose labels: the truth is the "
    "reference pose.",
}


def _read_scene(tracking, number):
    """Processed depth (float metres), masks, intrinsics and time the editor saved for one image."""
    packet = gzip.decompress((tracking / "scenes" / f"{number:06d}.bin.gz").read_bytes())
    size = struct.unpack("<I", packet[:4])[0]
    head = json.loads(packet[4 : 4 + size])
    shape = head["camera"]["height"], head["camera"]["width"]
    depth = np.frombuffer(packet[4 + size : 4 + size + head["depth_bytes"]], "<f4").reshape(shape)
    masks = {}
    for role, runs in head["masks_rle"].items():
        mask = np.zeros(shape[0] * shape[1], bool)
        for first, count in runs:
            mask[first : first + count] = True
        masks[role] = mask.reshape(shape)
    return head, depth, masks


def _rgb24(frame):
    return frame.to_ndarray(format="rgb24")


def _episode_starts_the_video(recording):
    """Whether episode 0's overhead images begin VIDEO, so that packet n is image n."""
    import pyarrow.parquet as pq

    key = "videos/observation.images.overhead/"
    columns = ["episode_index", key + "chunk_index", key + "file_index", key + "from_timestamp"]
    rows = pq.read_table(recording / "meta/episodes/chunk-000/file-000.parquet", columns=columns).to_pylist()
    first = next((row for row in rows if row["episode_index"] == 0), None)
    return first is not None and (first[columns[1]], first[columns[2]], first[columns[3]]) == (0, 0, 0)


def export(recording, tracking, destination=FIXTURE, labels=LABELS):
    """Write the fixture from a local copy of the recording and its saved editor tracking.

    recording: the LeRobot recording folder; the overhead AV1 packets of the chosen images
    are copied without re-encoding (the video has a key frame every second image).
    tracking: the FLASH editor tracking folder (input.json, scenes/*.bin.gz).
    """
    recording, tracking, destination = Path(recording), Path(tracking), Path(destination)
    if not _episode_starts_the_video(recording):
        raise ValueError(f"episode 0 does not start {VIDEO}; its image numbers are not packet numbers there")
    destination.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".export-", dir=destination.parent))
    try:
        manifest = _export_into(recording, tracking, staging, labels)
        for name in ("overhead.mp4", "observations.npz", "manifest.json"):
            os.replace(staging / name, destination / name)
    finally:
        # safe-destruct: our own mkdtemp staging folder, emptied above unless the export failed.
        shutil.rmtree(staging, ignore_errors=True)
    return manifest


def _export_into(recording, tracking, destination, labels):
    """Write the three fixture files into ``destination``; raise before anything is moved into place."""
    import av

    numbers = labels["frames"]
    wanted = set(numbers)
    for number in numbers:
        saved = json.loads((tracking / "frames" / f"{number:06d}.json").read_text())
        if saved["observation_frame"] != number:
            raise ValueError(f"image {number} repeats an earlier camera frame; the tracker skips it")
    video = destination / "overhead.mp4"
    rgb_sha256 = {}
    with av.open(str(recording / VIDEO)) as source, av.open(str(video), "w", format="mp4") as cut:
        stream = source.streams.video[0]
        output = cut.add_stream_from_template(stream, opaque=True)
        packets = [packet for packet in source.demux(stream) if packet.size]
        for index, packet in enumerate(packets):
            if index in wanted:
                if index - 1 not in wanted and not packet.is_keyframe:
                    raise ValueError(f"image {index} starts a run but is not a key frame")
                packet.stream = output
                cut.mux(packet)
    with av.open(str(recording / VIDEO)) as source:
        for index, frame in enumerate(source.decode(source.streams.video[0])):
            if index > numbers[-1]:
                break
            if index in wanted:
                rgb_sha256[str(index)] = hashlib.sha256(_rgb24(frame).tobytes()).hexdigest()
    x0, y0, x1, y1 = labels["depth_region"]
    depth_steps, mask_bits, times, intrinsics, shape = [], [], [], None, None
    for number in numbers:
        head, depth, masks = _read_scene(tracking, number)
        shape = depth.shape
        intrinsics = np.array(head["camera"]["intrinsics"])
        depth_steps.append(np.rint(depth[y0:y1, x0:x1] / DEPTH_UNIT_M).astype(np.int32))
        mask_bits.append(np.packbits(masks[labels["object_role"]].reshape(-1)))
        times.append(head["time_s"])
    depth_steps = np.stack(depth_steps)
    differences = np.diff(depth_steps, axis=0, prepend=0)
    if depth_steps.max() >= 2**15 or np.abs(differences).max() >= 2**15:
        raise ValueError("depth does not fit the fixture's 16-bit steps")
    archive = destination / "observations.npz"
    np.savez_compressed(
        archive,
        depth_step_differences=differences.astype(np.int16),
        mask_bits=np.stack(mask_bits),
        intrinsics=intrinsics,
    )
    settings = json.loads((tracking / "input.json").read_text())["settings"]
    manifest = {
        **{key: value for key, value in labels.items() if key != "object_role"},
        "source_tracking": "FLASH editor tracking of a copy of the recording (SAM3 masks by name, "
        "FoundationStereo depth), objects 'green gamepad' and 'green ring'",
        "source_settings_equal_shared_defaults": validate(settings) == validate(defaults()),
        "scope": "The recording's own AV1 packets for the listed images (copied, not re-encoded), "
        "FoundationStereo depth inside depth_region in 0.05 mm steps (missing elsewhere), the saved "
        "SAM3 mask of the gamepad, and the camera intrinsics. Images 1-249 (clear view, the gamepad's "
        "mask unchanged) are not replayed. The tracker starts fresh at image 0 with one object.",
        "height": shape[0],
        "width": shape[1],
        "time_s": times,
        "depth_unit_m": DEPTH_UNIT_M,
        "rgb_sha256": rgb_sha256,
        "sha256": {name: hashlib.sha256((destination / name).read_bytes()).hexdigest() for name in ("observations.npz", "overhead.mp4")},
    }  # fmt: skip
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_fixture(root=FIXTURE):
    import av

    root = Path(root)
    meta = json.loads((root / "manifest.json").read_text())
    for name, digest in meta["sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Pregrasp drift fixture checksum mismatch: {name}")
    numbers = meta["frames"]
    with av.open(str(root / "overhead.mp4")) as box:
        rgb = [_rgb24(frame) for frame in box.decode(box.streams.video[0])]
    if len(rgb) != len(numbers):
        raise ValueError("the fixture video does not hold one image per fixture frame")
    for number, image in zip(numbers, rgb, strict=True):
        if hashlib.sha256(image.tobytes()).hexdigest() != meta["rgb_sha256"][str(number)]:
            raise ValueError(f"decoded image {number} differs from the recording's")
    x0, y0, x1, y1 = meta["depth_region"]
    with np.load(root / "observations.npz", allow_pickle=False) as saved:
        depth_steps = np.cumsum(saved["depth_step_differences"].astype(np.int32), axis=0)
        masks = np.unpackbits(saved["mask_bits"], axis=1)[:, : meta["height"] * meta["width"]]
        intrinsics = saved["intrinsics"]
    frames = []
    for row, number in enumerate(numbers):
        depth = np.zeros((meta["height"], meta["width"]), np.float32)
        depth[y0:y1, x0:x1] = depth_steps[row].astype(np.float32) * np.float32(meta["depth_unit_m"])
        time_s = meta["time_s"][row]
        frame = RGBDFrame(number, rgb[row], depth, intrinsics, 1.0, np.eye(4), time_s, time_s, "recorded")
        frames.append((frame, {ROLE: masks[row].reshape(depth.shape).astype(bool)}))
    return meta, frames


def replay(fixture=None, settings=None):
    """What a freshly started tracker publishes for every fixture image, and its own state.

    ``pose`` is the published pose; ``own_pose`` is the pose the tracker itself fits and
    refreshes with, which a setting may publish differently but must not change.
    """
    meta, frames = fixture or load_fixture()
    session = LiveSurfaceSession(settings or defaults(), SimpleNamespace(prompts={ROLE: meta["object_name"]}))
    rows = {}
    try:
        track = session.engine.candidates[LIVE_METHOD][ROLE]
        for frame, masks in frames:
            row, _, _ = session.step(frame, measured_masks=(frame.frame_id, masks, 0.0))
            result = row["objects"][ROLE]
            pose = result.get(LIVE_METHOD)
            rows[frame.frame_id] = {
                "status": result.get(LIVE_METHOD + "_status"),
                "pose": None if pose is None else np.array(pose),
                "own_pose": None if track.pose is None else track.pose.copy(),
            }
        reference, reference_frame = np.array(track.reference), track.reference_frame
        stored = track.store.points.copy()
    finally:
        session.close()
    return {
        "rows": rows,
        "reference": reference,
        "reference_frame": reference_frame,
        "stored": stored,
        "meta": meta,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", nargs=2, type=Path, metavar=("RECORDING", "TRACKING"), required=True)
    parser.add_argument("--destination", type=Path, default=FIXTURE)
    args = parser.parse_args()
    manifest = export(*args.export, destination=args.destination)
    print({key: manifest[key] for key in ("frames", "depth_region", "sha256")})


if __name__ == "__main__":
    main()

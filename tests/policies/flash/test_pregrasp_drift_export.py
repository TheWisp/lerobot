"""The fixture export refuses a recording it would copy wrongly, and never leaves a half-written fixture."""

import json

import numpy as np
import pytest

av = pytest.importorskip("av")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from benchmarks import flash_pregrasp_drift as drift  # noqa: E402

KEY = "videos/observation.images.overhead/"
LABELS = {**drift.LABELS, "frames": [0, 1, 2], "depth_region": [0, 0, 64, 48]}
FILES = ("overhead.mp4", "observations.npz", "manifest.json")


def recording(root, *, from_timestamp=0.0):
    """Episode 0 of a tiny recording: three key frames, starting ``from_timestamp`` into the video file."""
    meta = root / "meta/episodes/chunk-000"
    meta.mkdir(parents=True)
    columns = {"episode_index": [0], KEY + "chunk_index": [0], KEY + "file_index": [0]}
    pq.write_table(pa.table({**columns, KEY + "from_timestamp": [from_timestamp]}), meta / "file-000.parquet")
    video = root / drift.VIDEO
    video.parent.mkdir(parents=True)
    with av.open(str(video), "w") as box:
        stream = box.add_stream("mpeg4", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.gop_size = 1
        for value in (0, 100, 200):
            image = av.VideoFrame.from_ndarray(np.full((48, 64, 3), value, np.uint8), format="rgb24")
            for packet in stream.encode(image):
                box.mux(packet)
        for packet in stream.encode():
            box.mux(packet)
    return root


def tracking(root):
    (root / "frames").mkdir(parents=True)
    for number in LABELS["frames"]:
        (root / "frames" / f"{number:06d}.json").write_text(json.dumps({"observation_frame": number}))
    return root


def test_an_episode_that_does_not_start_its_video_file_is_refused(tmp_path):
    # Its image numbers would select another episode's images from the file.
    with pytest.raises(ValueError, match="does not start"):
        drift.export(
            recording(tmp_path / "rec", from_timestamp=10.0),
            tracking(tmp_path / "trk"),
            tmp_path / "out",
            LABELS,
        )
    assert not (tmp_path / "out").exists()


def test_a_failed_export_leaves_the_fixture_as_it_was(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    for name in FILES:
        (out / name).write_bytes(b"before")
    far = np.full((48, 64), 2.0, np.float32)  # beyond the fixture's 16-bit depth steps
    head = {"camera": {"intrinsics": np.eye(3).tolist()}, "time_s": 0.0}
    monkeypatch.setattr(drift, "_read_scene", lambda *_: (head, far, {"object_1": np.zeros(far.shape, bool)}))
    with pytest.raises(ValueError, match="does not fit"):
        drift.export(recording(tmp_path / "rec"), tracking(tmp_path / "trk"), out, LABELS)
    # The video is cut before the depth check fails; none of it may reach the fixture.
    assert all((out / name).read_bytes() == b"before" for name in FILES)
    assert not [path for path in tmp_path.iterdir() if path.name.startswith(".export-")]

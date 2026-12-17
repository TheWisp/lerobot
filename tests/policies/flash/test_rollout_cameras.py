"""A demo run records the robot profile's other cameras beside the tracked one."""

import json
import time
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from lerobot.cameras.configs import ColorMode
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from lerobot.policies.flash.rollout_cameras import (
    FOLDER,
    CameraRecording,
    open_other_cameras,
    other_cameras,
    read_index,
)
from lerobot.policies.flash.rollout_recording import RunJournal
from tests.cameras.test_opencv import DEFAULT_PNG_FILE_PATH, MockLoopingVideoCapture


class NumberedCapture(MockLoopingVideoCapture):
    """Each read is a new image painted with its own number: blue = 16 × (number mod 16), green 0, red 200.

    Steps of 16 survive JPEG; an image stored under its neighbour's number would be off by a whole step.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.count = 0

    def read(self):
        ok, frame = super().read()
        time.sleep(0.005)
        self.count += 1
        frame = frame.copy()
        frame[:] = (16 * (self.count % 16), 0, 200)
        return ok, frame


@pytest.fixture
def numbered_cameras():
    with patch(f"{OpenCVCamera.__module__}.cv2.VideoCapture", new=NumberedCapture):
        yield


def events(directory):
    return [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]


def wrist(path=DEFAULT_PNG_FILE_PATH):
    return {"type": "opencv", "index_or_path": str(path), "warmup_s": 0}


def profile(**cameras):
    tracked = {"type": "intelrealsense", "serial_number_or_name": "1", "width": 848, "height": 480, "fps": 30}
    return {"cameras": {"overhead": tracked, **cameras}}


def test_every_other_opencv_camera_is_recorded_and_the_rest_are_named():
    configs, skipped = other_cameras(
        profile(wrist=wrist(), zed={"type": "zed"}, **{"../up": wrist()}), tracked="overhead"
    )
    assert list(configs) == ["wrist"]
    assert isinstance(configs["wrist"], OpenCVCameraConfig)
    assert configs["wrist"].index_or_path == DEFAULT_PNG_FILE_PATH
    assert "zed" in skipped["zed"]
    assert "folder" in skipped["../up"]


def test_a_malformed_camera_entry_refuses_the_run():
    with pytest.raises(ValueError, match="Camera wrist"):
        other_cameras(profile(wrist={**wrist(), "exposure": 3}), tracked="overhead")


def test_each_saved_image_is_one_capture_with_its_own_time_and_number(tmp_path, numbered_cameras):
    journal = RunJournal(tmp_path)
    recordings = open_other_cameras(
        profile(wrist=wrist()), "overhead", tmp_path, journal, log=lambda *a, **k: None
    )
    deadline = time.perf_counter() + 10
    while len(read_index(tmp_path / FOLDER / "wrist")) <= 20 and time.perf_counter() < deadline:
        time.sleep(0.01)
    for recording in recordings:
        recording.close()
    journal.close()

    rows = read_index(tmp_path / FOLDER / "wrist")
    assert len(rows) > 20
    numbers, times = [n for n, _ in rows], [t for _, t in rows]
    assert numbers == sorted(set(numbers))
    assert times == sorted(times) and len(set(times)) == len(times)
    offsets = set()
    for number, _ in rows:
        image = cv2.imread(str(tmp_path / FOLDER / "wrist" / f"{number:08d}.jpg"))
        blue, green, red = (int(round(value)) for value in image.reshape(-1, 3).mean(0))
        # Red stays red: the driver's RGB image is saved as a correct JPEG, not with its channels swapped.
        assert abs(red - 200) <= 3 and green <= 3
        offsets.add((round(blue / 16) - number) % 16)
    # The painted number and the stored number differ only by the reads made before the read thread started.
    assert len(offsets) == 1
    finished = [e for e in events(tmp_path) if e["kind"] == "camera.recording_finished"]
    assert finished == [
        {
            **finished[0],
            "camera": "wrist",
            "images": len(rows),
            "skipped_images": numbers[-1] - numbers[0] + 1 - len(rows),
            "reason": None,
        }
    ]
    assert not recordings[0].camera.is_connected


class FailingCamera:
    """Delivers images 1-3, then behaves like a camera whose read thread died."""

    config = SimpleNamespace(color_mode=ColorMode.RGB)

    def __init__(self):
        self.number = 0
        self.disconnected = False

    def async_read(self, timeout_ms):
        if self.number == 3:
            raise RuntimeError("read thread is not running")
        self.number += 1

    def read_latest_timed(self, max_age_ms=500):
        return np.zeros((4, 6, 3), np.uint8), float(self.number), self.number

    def disconnect(self):
        self.disconnected = True


def test_a_camera_that_fails_mid_run_stops_only_its_own_recording_and_says_why(tmp_path):
    journal, said = RunJournal(tmp_path), []
    recording = CameraRecording(
        "wrist", FailingCamera(), tmp_path / "wrist", journal, log=lambda text, **_: said.append(text)
    )
    recording.start()
    recording._thread.join(2)
    recording.close()
    journal.close()
    assert read_index(tmp_path / "wrist") == [(1, 1.0), (2, 2.0), (3, 3.0)]
    assert said == ["Camera wrist stopped recording: RuntimeError: read thread is not running"]
    kinds = [(e["kind"], e.get("reason")) for e in events(tmp_path)]
    assert kinds == [
        ("camera.recording_failed", "RuntimeError: read thread is not running"),
        ("camera.recording_finished", "RuntimeError: read thread is not running"),
    ]
    assert recording.camera.disconnected


def test_a_camera_that_cannot_open_fails_the_run_and_closes_those_already_open(tmp_path, numbered_cameras):
    journal = RunJournal(tmp_path)
    with pytest.raises(RuntimeError, match="Camera missing could not be opened"):
        open_other_cameras(
            profile(wrist=wrist(), missing=wrist(tmp_path / "absent.png")),
            "overhead",
            tmp_path,
            journal,
            log=lambda *a, **k: None,
        )
    journal.close()
    started = [e["camera"] for e in events(tmp_path) if e["kind"] == "camera.recording_started"]
    finished = [e["camera"] for e in events(tmp_path) if e["kind"] == "camera.recording_finished"]
    assert started == finished == ["wrist"]


def test_the_index_never_lists_a_line_still_being_written(tmp_path):
    (tmp_path / "images.jsonl").write_text('{"image": 4, "time_s": 1.5}\n{"image": 5, "ti')
    assert read_index(tmp_path) == [(4, 1.5)]


def test_an_image_read_late_because_this_process_stalled_is_still_recorded(tmp_path):
    # A run's process stalls for longer than the driver's freshness limit (planning ran up to 398 ms in
    # issue #300). The image keeps its own arrival time, so it is recorded, and the recording goes on.
    from tests.cameras.test_opencv import _running_camera

    camera = _running_camera()
    camera.videocapture = cv2.VideoCapture(str(DEFAULT_PNG_FILE_PATH))  # connected, never read here
    camera.latest_timestamp -= 2.0
    camera.new_frame_event.set()
    journal = RunJournal(tmp_path)
    recording = CameraRecording("wrist", camera, tmp_path / "wrist", journal, log=lambda *a, **k: None)
    recording.start()
    deadline = time.perf_counter() + 2
    while not read_index(tmp_path / "wrist") and time.perf_counter() < deadline:
        time.sleep(0.01)
    recording.close()
    journal.close()
    assert read_index(tmp_path / "wrist") == [(7, camera.latest_timestamp)]
    assert "camera.recording_failed" not in [e["kind"] for e in events(tmp_path)]


def test_preview_stays_bounded_and_two_runs_share_the_same_camera(tmp_path, numbered_cameras):
    from lerobot.policies.flash.warm_demo import WarmDemo

    preview = tmp_path / "preview"
    captures = open_other_cameras(
        profile(wrist=wrist()), "overhead", preview, preview=True, log=lambda *a, **k: None
    )
    capture = captures[0]
    warm = WarmDemo(preview, SimpleNamespace(set_recording_directory=lambda _: None))
    warm.preview_recordings = captures

    def wait_for(check):
        deadline = time.perf_counter() + 5
        while not check() and time.perf_counter() < deadline:
            time.sleep(0.01)
        assert check()

    try:
        wait_for(lambda: (preview / FOLDER / "wrist" / "latest.json").exists())
        for name in ["first", "second"]:
            directory = tmp_path / name
            journal = RunJournal(directory)
            capture.begin_recording(directory / FOLDER / "wrist", journal)
            wait_for(lambda directory=directory: len(read_index(directory / FOLDER / "wrist")) > 5)
            warm.recordings = captures.copy()
            warm.finish()
            journal.close()
            saved = read_index(directory / FOLDER / "wrist")
            assert saved
            assert capture.camera.is_connected and capture._thread.is_alive()
            last = capture._last
            wait_for(lambda last=last: capture._last > last + 3)
            assert read_index(directory / FOLDER / "wrist") == saved
            assert [e["kind"] for e in events(directory)] == [
                "camera.recording_started",
                "camera.recording_finished",
            ]
        capture.close()
        assert {p.name for p in (preview / FOLDER / "wrist").iterdir()} == {"latest.jpg", "latest.json"}
        assert not (preview / FOLDER / "wrist" / "images.jsonl").exists()
    finally:
        capture.close()
    assert not capture.camera.is_connected


def test_next_run_recovers_a_disconnected_preview_camera(tmp_path, numbered_cameras):
    (capture,) = open_other_cameras(profile(wrist=wrist()), "overhead", tmp_path / "preview", preview=True)
    first, second = tmp_path / "first", tmp_path / "second"

    def wait_for_image(directory):
        deadline = time.perf_counter() + 3
        while not read_index(directory / "wrist") and time.perf_counter() < deadline:
            time.sleep(0.01)
        assert read_index(directory / "wrist")

    journal = RunJournal(first)
    try:
        capture.begin_recording(first / "wrist", journal)
        wait_for_image(first)
        # The USB device disappears during the run. Its capture handle still looks open.
        capture.camera.stop_event.set()
        capture._thread.join(3)
        assert not capture._thread.is_alive()
        capture.end_recording()
        journal.close()
        assert "read thread is not running" in events(first)[-1]["reason"]
        saved = read_index(first / "wrist")

        journal = RunJournal(second)
        with patch.object(OpenCVCamera, "connect", side_effect=ConnectionError("unplugged")):
            with pytest.raises(RuntimeError, match="wrist.*unplugged"):
                capture.begin_recording(second / "wrist", journal)
        assert not (second / "wrist").exists()

        # USB has returned, but an open handle alone cannot prove the stream works.
        with patch.object(OpenCVCamera, "async_read", side_effect=TimeoutError("no image")):
            with pytest.raises(RuntimeError, match="wrist.*no image"):
                capture.begin_recording(second / "wrist", journal)
        assert not capture.camera.is_connected
        assert not (second / "wrist").exists()

        capture.begin_recording(second / "wrist", journal)
        wait_for_image(second)
        capture.end_recording()
        journal.close()
        assert read_index(second / "wrist")
        assert read_index(first / "wrist") == saved
        assert events(second)[-1]["reason"] is None
    finally:
        capture.close()
        journal.close()

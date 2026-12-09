"""The robot profile's other cameras, recorded beside a demo run.

Objects are tracked on one camera. A run also opens every other OpenCV camera of the
robot profile (a wrist camera) and keeps each new image as a JPEG together with the
time it arrived and the camera's own image number. The time is ``time.perf_counter()``
in this process, the clock of the tracked camera's frames and of the run journal, so
the rollout view can show the image each camera had when the tracked image arrived.

Layout, one folder per camera under ``<rollout>/other_cameras/<name>/``:
``<number>.jpg`` and ``images.jsonl``, one ``{"image": number, "time_s": time}`` line
per image, appended only after the image file is complete.

Nothing here controls the robot. A camera that fails while the robot moves stops its
own recording and says why in the journal and the run output; the run goes on.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from threading import Event, Thread

import cv2

FOLDER = "other_cameras"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_ANY_AGE_MS = 10**9


def other_cameras(profile, tracked):
    """``(configs, skipped)`` for the profile's cameras except ``tracked``.

    ``configs`` maps each OpenCV camera's name to its config. ``skipped`` maps every
    other camera to why it is not recorded. A malformed OpenCV entry raises, so a run
    refuses to start rather than run without a camera the profile lists.
    """
    import draccus

    from lerobot.cameras.opencv import OpenCVCameraConfig

    configs, skipped = {}, {}
    for name, entry in profile.get("cameras", {}).items():
        if name == tracked:
            continue
        if entry.get("type") != "opencv":
            skipped[name] = f"{entry.get('type')} cameras are not recorded beside the tracked camera"
        elif not _NAME.fullmatch(name):
            skipped[name] = "the camera name cannot be a folder name"
        else:
            fields = {key: value for key, value in entry.items() if key != "type"}
            try:
                configs[name] = draccus.decode(OpenCVCameraConfig, fields)
            except Exception as exc:
                raise ValueError(
                    f"Camera {name} in the robot profile is not a valid OpenCV camera: {exc}"
                ) from exc
    return configs, skipped


class CameraRecording:
    """Saves every new image of one connected camera until closed.

    Pre: ``camera`` is connected and has ``async_read`` and ``read_latest_timed``.
    Post of ``close``: the thread has ended, the camera is disconnected and the
    journal holds ``camera.recording_finished``; ``close`` never raises.
    """

    def __init__(self, name, camera, directory, journal=None, *, log=print):
        self.name, self.camera, self.journal, self.log = name, camera, journal, log
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.images = self.skipped = 0
        self.error = None
        self._last = None
        self._stop = Event()
        self._thread = Thread(target=self._run, name=f"flash-camera-{name}", daemon=True)

    def start(self):
        self._thread.start()

    def _run(self):
        from lerobot.cameras.configs import ColorMode

        bgr = self.camera.config.color_mode == ColorMode.BGR
        try:
            with (self.directory / "images.jsonl").open("a", encoding="utf-8") as index:
                while not self._stop.is_set():
                    try:
                        self.camera.async_read(timeout_ms=1000)  # waits for an image this loop has not seen
                    except TimeoutError:
                        continue
                    # The image carries its own arrival time, so a late read here (this process stalled) is
                    # still a true record. A camera that stops delivering shows as async_read timing out.
                    image, time_s, number = self.camera.read_latest_timed(max_age_ms=_ANY_AGE_MS)
                    if number == self._last:
                        continue
                    if self._last is not None:
                        self.skipped += number - self._last - 1
                    encoded, jpeg = cv2.imencode(
                        ".jpg",
                        image if bgr else cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 90],
                    )
                    if not encoded:
                        raise RuntimeError(f"image {number} could not be encoded")
                    (self.directory / f"{number:08d}.jpg").write_bytes(jpeg.tobytes())
                    index.write(json.dumps({"image": number, "time_s": time_s}) + "\n")
                    index.flush()
                    self._last = number
                    self.images += 1
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.log(f"Camera {self.name} stopped recording: {self.error}", flush=True)
            self._emit("camera.recording_failed", reason=self.error)

    def _emit(self, kind, **data):
        # A failed journal already fails the run; the camera's own message still reaches the output.
        if self.journal:
            try:
                self.journal.emit(kind, camera=self.name, **data)
            except Exception as exc:
                self.log(f"Camera {self.name}: {kind} not journaled: {exc}", flush=True)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=3)
        if self._thread.is_alive() and self.error is None:
            self.error = "recording did not finish within 3 s"
        try:
            self.camera.disconnect()
        except Exception as exc:
            self.error = self.error or f"{type(exc).__name__}: {exc}"
        self._emit(
            "camera.recording_finished", images=self.images, skipped_images=self.skipped, reason=self.error
        )


def open_other_cameras(profile, tracked, directory, journal=None, *, log=print):
    """Connect and start recording the profile's other cameras; see :func:`other_cameras`.

    Pre: the robot has not moved yet, so a camera that cannot open fails the run first.
    Post: one started :class:`CameraRecording` per OpenCV camera, in profile order;
    on an error every camera opened so far is closed again.
    """
    from lerobot.cameras.opencv import OpenCVCamera

    configs, skipped = other_cameras(profile, tracked)
    for name, reason in skipped.items():
        log(f"Camera {name} is not recorded: {reason}", flush=True)
        if journal:
            journal.emit("camera.recording_skipped", camera=name, reason=reason)
    recordings = []
    try:
        for name, config in configs.items():
            camera = OpenCVCamera(config)
            try:
                camera.connect()
            except Exception as exc:
                raise RuntimeError(f"Camera {name} could not be opened: {exc}") from exc
            try:
                recording = CameraRecording(name, camera, Path(directory) / FOLDER / name, journal, log=log)
            except BaseException:
                camera.disconnect()
                raise
            recordings.append(recording)
            recording.start()
            log(f"Recording camera {name} beside {tracked}", flush=True)
            if journal:
                journal.emit(
                    "camera.recording_started",
                    camera=name,
                    width=camera.width,
                    height=camera.height,
                    fps=camera.fps,
                )
    except BaseException:
        for recording in recordings:
            recording.close()
        raise
    return recordings


def read_latest(directory):
    """``(number, time_s)`` of a camera folder's newest complete index line, or None; reads only the index's end."""
    path = Path(directory) / "images.jsonl"
    if not path.exists():
        return None
    with path.open("rb") as stream:
        start = max(0, stream.seek(0, 2) - 4096)
        stream.seek(start)
        lines = stream.read().split(b"\n")[
            :-1
        ]  # After the last newline: a line still being written, or nothing.
    if start:
        lines = lines[1:]  # The seek may have cut the first one.
    if not lines:
        return None
    row = json.loads(lines[-1])
    return row["image"], row["time_s"]


def read_index(directory):
    """``[(number, time_s), ...]`` from a camera folder's complete index lines."""
    path = Path(directory) / "images.jsonl"
    if not path.exists():
        return []
    rows = []
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break  # the recorder is still writing this line
            row = json.loads(line)
            rows.append((row["image"], row["time_s"]))
    return rows

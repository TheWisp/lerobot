"""The robot profile's other cameras, recorded beside a demo run.

Objects are tracked on one camera. The editor previews the profile's other OpenCV
cameras using bounded latest-image files. Apply attaches recording to those same
capture threads; a standalone run opens them itself. Each recording keeps a JPEG with the
time it arrived and the camera's own image number. The time is ``time.perf_counter()``
in this process, the clock of the tracked camera's frames and of the run journal, so
the rollout view can show the image each camera had when the tracked image arrived.

Layout, one folder per camera under ``<rollout>/other_cameras/<name>/``:
``<number>.jpg`` and ``images.jsonl``, one ``{"image": number, "time_s": time}`` line
per image, appended only after the image file is complete.

Nothing here controls the robot. A camera that fails while the robot moves stops its
own recording and says why in the journal and the run output; the run goes on.
The next Apply reopens a failed preview camera before attaching a new recording.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from threading import Event, Lock, Thread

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


def _ensure_streaming(name, camera):
    try:
        camera.ensure_streaming()
    except Exception as exc:
        raise RuntimeError(f"Camera {name} could not be opened: {exc}") from exc


class CameraRecording:
    """Capture once for bounded preview and an optional durable rollout writer.

    Preview cameras remain connected when ``end_recording`` detaches a rollout.
    Pre: ``camera`` is connected and has ``async_read`` and ``read_latest_timed``.
    Post of ``close``: the thread has ended, the camera is disconnected and the
    journal holds ``camera.recording_finished``; ``close`` never raises.
    """

    def __init__(self, name, camera, directory, journal=None, *, log=print, preview=False):
        self.name, self.camera, self.journal, self.log = name, camera, journal, log
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.images = self.skipped = 0
        self.error = None
        self.preview = preview
        self._lock = Lock()
        self._index = None
        self._recording_directory = None
        self._last_recorded = None
        if not preview:
            self._recording_directory = self.directory
            self._index = (self.directory / "images.jsonl").open("a", encoding="utf-8")
        self._last = None
        self._stop = Event()

    def start(self):
        self._thread = Thread(target=self._run, name=f"flash-camera-{self.name}", daemon=True)
        self._thread.start()

    def begin_recording(self, directory, journal):
        """Reuse a healthy preview, or reconnect just the failed camera before motion."""
        if self.preview and (self.error or not self.camera.is_streaming):
            # The recorder may need the writer lock to finish its last frame.
            self._thread.join(timeout=3)
            if self._thread.is_alive():
                raise RuntimeError(f"Camera {self.name} is still stopping")
        with self._lock:
            if self._index is not None:
                raise RuntimeError(f"Camera {self.name} is already recording")
            if self._stop.is_set() or not self.preview:
                raise RuntimeError(f"Camera {self.name} is not previewing")
            if not self._thread.is_alive():
                _ensure_streaming(self.name, self.camera)
                self.error = None
                self.start()
            self._recording_directory = Path(directory)
            self._recording_directory.mkdir(parents=True, exist_ok=False)
            self._index = (self._recording_directory / "images.jsonl").open("a", encoding="utf-8")
            self.images = self.skipped = 0
            self._last_recorded = None
            self.journal = journal
            self._emit(
                "camera.recording_started",
                width=self.camera.width,
                height=self.camera.height,
                fps=self.camera.fps,
            )

    def end_recording(self):
        with self._lock:
            if self._index is None:
                return
            self._index.close()
            self._index = None
            self._emit(
                "camera.recording_finished",
                images=self.images,
                skipped_images=self.skipped,
                reason=self.error,
            )
            self.journal = None

    def _run(self):
        from lerobot.cameras.configs import ColorMode

        from .demo_document import atomic_json

        bgr = self.camera.config.color_mode == ColorMode.BGR
        try:
            while not self._stop.is_set():
                try:
                    self.camera.async_read(timeout_ms=1000)
                except TimeoutError:
                    continue
                image, time_s, number = self.camera.read_latest_timed(max_age_ms=_ANY_AGE_MS)
                if number == self._last:
                    continue
                encoded, jpeg = cv2.imencode(
                    ".jpg",
                    image if bgr else cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90],
                )
                if not encoded:
                    raise RuntimeError(f"image {number} could not be encoded")
                payload = jpeg.tobytes()
                row = {"image": number, "time_s": time_s}
                with self._lock:
                    if self._index is not None:
                        (self._recording_directory / f"{number:08d}.jpg").write_bytes(payload)
                        self._index.write(json.dumps(row) + "\n")
                        self._index.flush()
                        if self._last_recorded is not None:
                            self.skipped += number - self._last_recorded - 1
                        self._last_recorded = number
                        self.images += 1
                if self.preview:
                    # Bounded preview storage: replace one JPEG, never accumulate idle recordings.
                    pending = self.directory / "latest.tmp"
                    pending.write_bytes(payload)
                    pending.replace(self.directory / "latest.jpg")
                    atomic_json(self.directory / "latest.json", row)
                self._last = number
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.log(f"Camera {self.name} stopped recording: {self.error}", flush=True)
            self._emit("camera.recording_failed", reason=self.error)
            if self.preview:
                atomic_json(self.directory / "latest.json", {"image": None, "reason": self.error})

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
        self.end_recording()


def open_other_cameras(profile, tracked, directory, journal=None, *, log=print, preview=False):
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
            _ensure_streaming(name, camera)
            try:
                recording = CameraRecording(
                    name, camera, Path(directory) / FOLDER / name, journal, log=log, preview=preview
                )
            except BaseException:
                camera.disconnect()
                raise
            recordings.append(recording)
            recording.start()
            log(f"{'Previewing' if preview else 'Recording'} camera {name} beside {tracked}", flush=True)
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

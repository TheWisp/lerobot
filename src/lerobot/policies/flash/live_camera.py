"""The RGB-D camera behind live FLASH, as the one interface its worker reads.

The worker needs, from whichever camera a robot has: a colour image with depth
on the same pixel grid and one capture time for both, that image's pinhole,
the depth unit, and a hook that sees every hardware grab for the recording.
A RealSense aligns sensor depth to its colour stream; a ZED computes depth in
its left eye. Each driver keeps its own controls; this module only adapts them.

Everything FLASH knows about a camera type lives in that type's class here:
how to open it, which worker fields a robot profile's camera maps to, and how
a demo must record it. Callers name no camera type.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

#: The camera-side depth switches the live view shows. A camera without one
#: of them reports it off rather than omitting it.
DEPTH_SWITCHES = ("spatial", "temporal", "hole_filling")


class Grab(NamedTuple):
    rgb: np.ndarray
    depth: np.ndarray
    captured_s: float
    sequence: int
    depth_processing: dict[str, bool] | None
    depth_filter_revision: int
    depth_before_filters: np.ndarray | None
    stereo_left: np.ndarray | None
    stereo_right: np.ndarray | None


#: ``(rgb, depth, depth_before_filters, captured_s, sequence, stereo_left, stereo_right)``
GrabListener = Callable[..., None]


class RealSenseLiveCamera:
    """Sensor depth aligned to colour, with the infrared pair when a stereo model needs it."""

    #: Captures the infrared pair a stereo depth model reads.
    STEREO_PAIR = True

    @staticmethod
    def worker_fields(camera: dict) -> dict:
        return {"serial": str(camera["serial_number_or_name"])}

    @staticmethod
    def demo_recording(camera: dict) -> dict:
        # A demo retains model inputs even when preview uses sensor depth:
        # raw RGB-D and the infrared pair, on the undecimated colour grid.
        recorded = {
            **camera,
            "use_rgb": True,
            "use_depth": True,
            "enable_infrared": True,
            "enable_decimation": False,
            "enable_spatial": False,
            "enable_temporal": False,
            "enable_hole_filling": False,
        }
        recorded.pop("record_depth", None)  # This is a robot field, not a camera setting.
        return recorded

    def __init__(self, config: dict, *, stereo_pair: bool) -> None:
        from lerobot.cameras.realsense import RealSenseCamera, RealSenseCameraConfig

        serial = config["serial"]
        if not serial:
            cameras = RealSenseCamera.find_cameras()
            if len(cameras) != 1:
                raise ValueError("Select a camera serial")
            serial = cameras[0]["id"]
        switches = config.get("depth_processing", {})
        self.camera = RealSenseCamera(
            RealSenseCameraConfig(
                serial_number_or_name=serial,
                width=config["width"],
                height=config["height"],
                fps=config["fps"],
                use_depth=True,
                # Decimation changes the aligned pixel grid; FLASH requires a
                # one-to-one depth/color correspondence for mask grounding.
                enable_decimation=False,
                enable_spatial=switches.get("spatial", False),
                enable_temporal=switches.get("temporal", False),
                enable_hole_filling=switches.get("hole_filling", False),
                enable_infrared=stereo_pair,
            )
        )
        self._stereo_pair = stereo_pair
        self._geometry: tuple[np.ndarray, float] | None = None

    def listen(self, listener: GrabListener) -> None:
        """Called on the camera's own thread for every aligned hardware grab."""
        if self._stereo_pair:
            self.camera.aligned_frame_with_stereo_listener = (
                lambda rgb, depth, before, left, right, stamp, sequence: listener(
                    rgb, depth, before, stamp, sequence, left, right
                )
            )
        else:
            self.camera.aligned_frame_with_raw_listener = listener

    def connect(self) -> None:
        self.camera.connect()

    def _colour_geometry(self) -> tuple[np.ndarray, float]:
        # Read on first use: a listener can fire while connect() is still warming up.
        if self._geometry is None:
            import pyrealsense2 as rs

            profile = self.camera.rs_profile
            intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            intrinsics = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], float)
            self._geometry = (intrinsics, profile.get_device().first_depth_sensor().get_depth_scale())
        return self._geometry

    @property
    def intrinsics(self) -> np.ndarray:
        return self._colour_geometry()[0]

    @property
    def depth_m_per_unit(self) -> float:
        return self._colour_geometry()[1]

    def streams(self) -> tuple[dict, tuple[np.ndarray, np.ndarray, float] | None]:
        """What the camera actually opened, and the stereo geometry a depth model needs."""
        import pyrealsense2 as rs

        profile = self.camera.rs_profile
        streams: dict[str, Any] = {}
        for name, stream in (("color", rs.stream.color), ("depth", rs.stream.depth)):
            opened = profile.get_stream(stream).as_video_stream_profile()
            streams[name] = {
                "width": opened.width(),
                "height": opened.height(),
                "fps": opened.fps(),
                "format": str(opened.format()),
            }
        streams["depth_m_per_unit"] = self.depth_m_per_unit
        if not self._stereo_pair:
            return streams, None
        left_profile = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        right_profile = profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        left_intr = left_profile.get_intrinsics()
        left_k = np.array(
            [[left_intr.fx, 0, left_intr.ppx], [0, left_intr.fy, left_intr.ppy], [0, 0, 1]], float
        )
        to_color = left_profile.get_extrinsics_to(profile.get_stream(rs.stream.color))
        color_from_left = np.eye(4)
        color_from_left[:3, :3] = np.asarray(to_color.rotation).reshape(3, 3, order="F")
        color_from_left[:3, 3] = to_color.translation
        baseline = abs(left_profile.get_extrinsics_to(right_profile).translation[0])
        streams["infrared"] = {
            "width": left_profile.width(),
            "height": left_profile.height(),
            "fps": left_profile.fps(),
            "left_intrinsics": left_k.tolist(),
            "color_from_left": color_from_left.tolist(),
            "baseline_m": baseline,
        }
        return streams, (left_k, color_from_left, baseline)

    def read(self, timeout_ms: int) -> Grab:
        grabbed = self.camera.read_color_and_aligned_depth_with_timestamp(
            timeout_ms=timeout_ms,
            include_sequence=True,
            include_processing=True,
            include_before_filters=True,
            include_infrared=self._stereo_pair,
        )
        left, right = grabbed[7:] if self._stereo_pair else (None, None)
        return Grab(*grabbed[:7], left, right)

    @property
    def depth_processing(self) -> dict[str, bool]:
        return self.camera.depth_processing

    @property
    def last_applied_depth_processing(self) -> tuple[dict[str, bool], int]:
        return self.camera.last_applied_depth_processing

    @property
    def depth_filter_revision(self) -> int:
        return self.camera.depth_filter_revision

    def set_depth_processing(self, **switches: bool) -> dict[str, bool]:
        return self.camera.set_depth_processing(**switches)

    @property
    def is_connected(self) -> bool:
        return self.camera.is_connected

    def disconnect(self) -> None:
        self.camera.disconnect()


class ZEDLiveCamera:
    """The left eye with the SDK's depth, opened with the robot profile's own depth settings.

    A demo is tracked on depth recorded with those settings; a live run that
    opened the camera with other ones would compare two different sensors.
    """

    #: Opened for its left eye only, so a stereo depth model has no pair to read.
    STEREO_PAIR = False
    #: The driver settings that decide what the depth map contains.
    DEPTH_SETTINGS = ("depth_mode", "depth_min_m", "depth_max_m", "fill_holes", "rotation", "warmup_s")

    @classmethod
    def worker_fields(cls, camera: dict) -> dict:
        return {
            "serial": str(camera.get("serial_number") or ""),
            "camera": {key: camera[key] for key in cls.DEPTH_SETTINGS if key in camera},
        }

    @staticmethod
    def demo_recording(camera: dict) -> dict:
        # The left eye under the camera's own name with the SDK's depth beside
        # it: the colour image the measured camera pose refers to.
        return {**camera, "use_depth": True, "stereo_split": False}

    def __init__(self, config: dict, *, stereo_pair: bool) -> None:
        from lerobot.cameras.zed import ZEDCamera, ZEDCameraConfig

        if stereo_pair:
            raise ValueError("Model depth from a stereo pair needs a RealSense; use sensor depth with a ZED")
        if any(config.get("depth_processing", {}).values()):
            raise ValueError("A ZED has no RealSense depth filters; set fill_holes on the camera instead")
        settings = {
            key: value for key, value in config.get("camera", {}).items() if key in self.DEPTH_SETTINGS
        }
        self.camera = ZEDCamera(
            ZEDCameraConfig(
                serial_number=int(config["serial"]) if config["serial"] else None,
                width=config["width"],
                height=config["height"],
                fps=config["fps"],
                use_depth=True,
                # The left eye is the colour image the depth is computed in.
                stereo_split=False,
                **settings,
            )
        )
        self._listener: GrabListener | None = None
        self._sequence = -1
        self._last_stamp: float | None = None

    def listen(self, listener: GrabListener) -> None:
        """Called from ``read`` for each new grab; the SDK driver has no grab-thread hook."""
        self._listener = listener

    def connect(self) -> None:
        self.camera.connect()

    @property
    def intrinsics(self) -> np.ndarray:
        intr = self.camera.intrinsics
        if intr is None:
            raise RuntimeError("ZED intrinsics are known only after the camera opens")
        return np.array([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1]], float)

    #: ``DEPTH_U16_MM``: the SDK publishes uint16 millimetres.
    depth_m_per_unit = 0.001

    def streams(self) -> tuple[dict, None]:
        eye = {"width": self.camera.width, "height": self.camera.height, "fps": self.camera.fps}
        return {
            "color": {**eye, "format": "rectified left eye"},
            "depth": {**eye, "format": f"ZED {self.camera.config.depth_mode}, uint16 mm"},
            "depth_m_per_unit": self.depth_m_per_unit,
        }, None

    def read(self, timeout_ms: int) -> Grab:
        rgb, depth, stamp = self.camera.read_color_and_aligned_depth_with_timestamp(timeout_ms=timeout_ms)
        if stamp != self._last_stamp:
            self._last_stamp = stamp
            self._sequence += 1
            if self._listener is not None:
                self._listener(rgb, depth, None, stamp, self._sequence, None, None)
        return Grab(rgb, depth, stamp, self._sequence, self.depth_processing, 0, None, None, None)

    @property
    def depth_processing(self) -> dict[str, bool]:
        return {"spatial": False, "temporal": False, "hole_filling": bool(self.camera.config.fill_holes)}

    @property
    def last_applied_depth_processing(self) -> tuple[dict[str, bool], int]:
        return self.depth_processing, 0

    depth_filter_revision = 0

    def set_depth_processing(self, **switches: bool) -> dict[str, bool]:
        raise ValueError("ZED depth settings are fixed when the camera opens; change them in Robot Setup")

    @property
    def is_connected(self) -> bool:
        return self.camera.is_connected

    def disconnect(self) -> None:
        self.camera.disconnect()


LIVE_CAMERAS: dict[str, type[RealSenseLiveCamera] | type[ZEDLiveCamera]] = {
    "intelrealsense": RealSenseLiveCamera,
    "zed": ZEDLiveCamera,
}


def open_live_camera(config: dict, *, stereo_pair: bool) -> RealSenseLiveCamera | ZEDLiveCamera:
    """Build, without connecting, the camera a worker config names. A config that names none is a RealSense."""
    camera_type = config.get("camera_type", "intelrealsense")
    if camera_type not in LIVE_CAMERAS:
        raise ValueError(
            f"Live FLASH needs an RGB-D camera, one of {sorted(LIVE_CAMERAS)}; got {camera_type!r}"
        )
    return LIVE_CAMERAS[camera_type](config, stereo_pair=stereo_pair)


def usable_depth_source(camera: dict, source: str) -> str:
    """``source``, or sensor depth when ``source`` reads a stereo pair this robot profile camera cannot capture."""
    from .depth_enhancement import needs_stereo_pair

    live = LIVE_CAMERAS.get(camera.get("type", ""))
    return "sensor" if live is not None and not live.STEREO_PAIR and needs_stereo_pair(source) else source


def worker_fields(camera: dict, default_fps: int) -> dict:
    """The worker's camera fields for one camera of a robot profile."""
    if camera.get("type") not in LIVE_CAMERAS:
        raise ValueError(f"FLASH live depth needs an RGB-D camera, one of {sorted(LIVE_CAMERAS)}")
    if not camera.get("width") or not camera.get("height"):
        raise ValueError("Set this camera's width and height in Robot Setup")
    return {
        "camera_type": camera["type"],
        **LIVE_CAMERAS[camera["type"]].worker_fields(camera),
        "width": camera["width"],
        "height": camera["height"],
        "fps": camera.get("fps") or default_fps,
    }


def demo_recording(camera: dict) -> dict:
    """A robot profile's camera as a FLASH demo must record it; another camera type is left as it is."""
    live = LIVE_CAMERAS.get(camera.get("type", ""))
    return live.demo_recording(camera) if live else camera

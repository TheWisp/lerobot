"""FLASH editor metadata; recording and playback stay with the shared Run/Data APIs."""

import asyncio
import copy
import gzip
import json
import os
import shutil
import struct
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache, partial
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from lerobot.gui.config_paths import gui_config_dir
from lerobot.policies.flash.demo_document import (
    DEMO_FPS,
    DemoDocument,
    atomic_json,
    document_path,
    load_document,
    same_settings,
    save_document,
    tracking_stale_reason,
)
from lerobot.policies.flash.execution import DEFAULT_QUEUE_ACTIONS
from lerobot.policies.flash.live_tracking import LiveTrackingMethod
from lerobot.policies.flash.pipeline_version import MOSE3_PIPELINE_VERSION, PIPELINE_VERSION, is_current
from lerobot.policies.flash.tracking_graph import MoSE3PoseMode, pose_mode_from_options

from . import run
from .flash_tracking import CameraOptions, depth_filters_off

router = APIRouter(prefix="/api/run/flash/editor", tags=["flash-editor"])
_io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flash-editor")
_recording: dict | None = None
_record_process = None
_record_output: list[str] = []
_record_camera_names: dict[str, str] = {}
_tracking_job = None
_preview_process = None
_preview_request_id = None
_record_tasks = set()
EDITOR_DIR = gui_config_dir() / "flash" / "editor"


class ApplyOptions(BaseModel):
    """The same validation governs the saved defaults and an individual Apply."""

    smoothing: bool = Field(default=True, strict=True)
    queue_actions: int | None = Field(default=None, strict=True, ge=2)
    closed_loop: bool = Field(default=False, strict=True)


PreferenceValue = bool | int | float | str | None


class EditorPreferences(ApplyOptions, CameraOptions):
    """Reuse command validation. New UI controls need no registration here."""

    model_config = ConfigDict(extra="allow", strict=True, allow_inf_nan=False)
    __pydantic_extra__: dict[str, PreferenceValue | dict[str, PreferenceValue]] = Field(init=False)


class EditorSettings(BaseModel):
    """One local setup; robot and teleop definitions remain in their own profiles."""

    model_config = ConfigDict(extra="forbid", validate_default=True)
    robot: str = ""
    teleop: str = ""
    camera: str = ""
    live_tracking_method: LiveTrackingMethod = "surface"
    rgbd_assistance: bool = True
    mose3_pose_mode: MoSE3PoseMode = "rgbd"
    mose3_window_images: Literal[4, 8] = 4
    mose3_gpu_acceleration: bool = True
    retain_visible_frame: bool = False
    optical_flow: bool = True
    pipeline_settings: dict = Field(default_factory=dict)
    depth_source: str = "sensor"
    queue_actions: int = Field(default=DEFAULT_QUEUE_ACTIONS, strict=True, ge=2)
    preferences: EditorPreferences = Field(default_factory=EditorPreferences)

    @property
    def active_depth_filters(self) -> dict[str, bool]:
        return self.preferences.depth_processing if self.depth_source == "sensor" else depth_filters_off()

    @model_validator(mode="before")
    @classmethod
    def pose_processing(cls, values):
        values = dict(values)
        values["mose3_pose_mode"] = pose_mode_from_options(values)
        values["rgbd_assistance"] = values["mose3_pose_mode"] == "rgbd"
        return values

    @field_validator("robot", "teleop")
    @classmethod
    def profile_name(cls, value):
        if value and (value in {".", ".."} or "/" in value or "\\" in value):
            raise ValueError("Invalid profile name")
        return value

    @field_validator("pipeline_settings")
    @classmethod
    def pipeline(cls, value):
        from lerobot.policies.flash.surface_session_config import defaults, validate

        return validate(value or defaults())

    @field_validator("depth_source")
    @classmethod
    def depth(cls, value):
        from .flash_tracking import TrackingStart

        return TrackingStart(depth_source=value).depth_source


def _read_settings():
    from lerobot.policies.flash.depth_enhancement import preferred_depth_source
    from lerobot.policies.flash.surface_session_config import defaults

    path = EDITOR_DIR / "settings.json"
    if path.exists():
        saved = json.loads(path.read_text())
        saved.pop("fps", None)  # Demos are always recorded at DEMO_FPS; older settings chose a rate.
        return EditorSettings.model_validate(saved)
    return EditorSettings(pipeline_settings=defaults(), depth_source=preferred_depth_source())


@router.get("/settings")
async def settings():
    return await asyncio.get_running_loop().run_in_executor(_io, _read_settings)


@router.put("/settings")
async def save_settings(request: EditorSettings):
    def write():
        # Resolve names now; never silently switch hardware after a profile was deleted.
        # Camera-only tracking shares these defaults and needs no robot profile.
        from .robot import ROBOT_PROFILES_DIR, TELEOP_PROFILES_DIR, _read_profile

        for directory, name in ((ROBOT_PROFILES_DIR, request.robot), (TELEOP_PROFILES_DIR, request.teleop)):
            if name:
                _read_profile(directory, name)
        # A dialog can outlive an edit to the toolbar in another tab.
        if "preferences" not in request.model_fields_set and (EDITOR_DIR / "settings.json").exists():
            request.preferences = _read_settings().preferences
        atomic_json(EDITOR_DIR / "settings.json", request.model_dump())
        return request

    return await asyncio.get_running_loop().run_in_executor(_io, write)


@router.patch("/settings")
async def save_preferences(request: EditorPreferences):
    def write():
        # Read and replace in one turn of the same executor as Save setup.
        current = _read_settings()
        values = current.preferences.model_dump()
        values.update(request.model_dump(exclude_unset=True))
        current.preferences = EditorPreferences.model_validate(values)
        atomic_json(EDITOR_DIR / "settings.json", current.model_dump())
        return current.preferences

    return await asyncio.get_running_loop().run_in_executor(_io, write)


def _profiles(settings, *, require_teleop=True):
    from .robot import ROBOT_PROFILES_DIR, TELEOP_PROFILES_DIR, _read_profile

    if not settings.robot or (require_teleop and not settings.teleop):
        raise HTTPException(400, "Choose a robot and teleoperator in Settings")
    return (
        _read_profile(ROBOT_PROFILES_DIR, settings.robot),
        _read_profile(TELEOP_PROFILES_DIR, settings.teleop) if settings.teleop else None,
    )


def _read_library():
    path = EDITOR_DIR / "demos.json"
    library = json.loads(path.read_text()) if path.exists() else {"recent": None, "demos": []}
    # Migrate the old staging entry once. Naming was never required to retain
    # the underlying dataset, and it is no longer required to list the demo.
    recent = library.get("recent")
    if recent and not any(d["id"] == recent["id"] for d in library["demos"]):
        library["demos"].insert(0, {**recent, "name": _demo_name(recent["created_at"])})
        atomic_json(path, library)
    return library


def _demo_name(created_at):
    return "Demo · " + datetime.fromtimestamp(created_at).strftime("%d %b, %H:%M")


def _remember_recording(recording=None, process=None):
    library = _read_library()
    recording = recording or _recording
    process = process or _record_process
    if recording and process and process.returncode == 0:
        identity = recording["id"]
        if library.get("completed") != identity:
            library["recent"] = {
                "id": identity,
                "root": recording["root"],
                "episode": 0,
                "name": _demo_name(recording["created_at"]),
                "created_at": recording["created_at"],
            }
            if not any(d["id"] == identity for d in library["demos"]):
                library["demos"].insert(0, dict(library["recent"]))
            library["completed"] = identity
            atomic_json(EDITOR_DIR / "demos.json", library)
    return library


async def _record_finished(recording, process):
    await process.wait()
    await asyncio.get_running_loop().run_in_executor(_io, _remember_recording, recording, process)


@router.get("/library")
async def library():
    return await asyncio.get_running_loop().run_in_executor(_io, _remember_recording)


class KeepDemo(BaseModel):
    id: str
    name: str = Field(min_length=1, max_length=80)


@router.post("/library/save")
async def keep_demo(request: KeepDemo):
    def write():
        library = _remember_recording()
        entry = next((d for d in library["demos"] if d["id"] == request.id), None)
        if entry is None:
            recent = library["recent"]
            if not recent or recent["id"] != request.id:
                raise HTTPException(404, "Demo no longer available")
            entry = dict(recent)
            library["demos"].insert(0, entry)
        entry["name"] = request.name.strip() or "Untitled demo"
        atomic_json(EDITOR_DIR / "demos.json", library)
        return library

    return await asyncio.get_running_loop().run_in_executor(_io, write)


class DeleteDemo(BaseModel):
    id: str


# Demos whose files are being removed. Removal can queue behind a Data-tab copy on the one
# file worker, and every launch in the GUI waits on the launch lock, so a delete holds
# that lock only to check and mark; the mark then keeps new work off the demo.
_deleting: set[Path] = set()
_DELETE_INCOMPLETE = "Some of this demo's files could not be deleted. Delete it again to remove the rest."


def _demo_in_use(entry):
    """Why this demo cannot be deleted right now, or None.

    No delete starts while the editor moves the robot or records, whichever demo that is.
    """
    if Path(entry["root"]).resolve() in _deleting:
        return "This demo is already being deleted"
    if _execution_process is not None and _execution_process.returncode is None:
        return "Stop the robot before deleting a demo"
    if _record_process and _record_process.returncode is None:
        return "Finish the recording before deleting a demo"
    if (
        _tracking_job
        and _tracking_job[1].returncode is None
        and Path(entry["root"]) in _tracking_job[0].parents
    ):
        return "Cancel tracking before deleting this demo"
    return None


def _open_demo(entry):
    """A listed demo's dataset, opened to run it.

    Opening a dataset whose folder is gone would create the folder and ask the Hub for
    it, so a demo that was deleted, or is being deleted, is refused instead.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(entry["root"])
    if root.resolve() in _deleting or not root.is_dir():
        raise ValueError("This demo was deleted; choose another demo")
    return LeRobotDataset(root.name, root=entry["root"])


@router.post("/library/delete")
async def delete_demo(request: DeleteDemo):
    """Remove a demo from the list and delete its recording and tracking from disk.

    Rollouts made from it stay: each keeps its own copy of the plan it ran. Only a
    folder directly under the editor's recordings is deleted, and the list entry
    goes last, so a delete that fails leaves the demo listed. Deleting it again
    removes what the first attempt left behind.
    """
    from . import _datasets_core, datasets

    loop = asyncio.get_running_loop()

    def find():
        entry = next((d for d in _read_library()["demos"] if d["id"] == request.id), None)
        if entry is None:
            raise HTTPException(404, "Demo no longer available")
        reason = _demo_in_use(entry)
        if reason:
            raise HTTPException(409, reason)
        root = Path(entry["root"])
        owned = root.parent.resolve() == (EDITOR_DIR / "recordings").resolve()
        return root, root.resolve(), owned, root.exists()

    # Record, Track and Run start under this lock, so none of them starts on the demo
    # between the check and the mark.
    async with run._launch_lock:
        root, mark, owned, present = await loop.run_in_executor(_io, find)
        _deleting.add(mark)
    try:
        if owned and present:
            try:
                await loop.run_in_executor(
                    datasets._fileops_executor,
                    datasets._run_dataset_op,
                    _datasets_core.delete_dataset,
                    datasets._app_state,
                    str(root),
                )
            except HTTPException as error:
                if await loop.run_in_executor(_io, root.exists):
                    raise
                # The recording is out of use but some files stayed. The shared routine's
                # message promises a sweep of dataset sources, which never visits this folder.
                raise HTTPException(error.status_code, _DELETE_INCOMPLETE) from error
        elif owned:
            remnant = root.parent / f"{_datasets_core.DELETING_PREFIX}{root.name}"
            # safe-destruct: what an earlier delete of this demo left, directly under the editor's recordings
            await loop.run_in_executor(
                datasets._fileops_executor, partial(shutil.rmtree, remnant, ignore_errors=True)
            )
            if await loop.run_in_executor(_io, remnant.exists):
                # Still listed, so the files that stayed can be found and deleted again.
                raise HTTPException(500, _DELETE_INCOMPLETE)

        def forget():
            library = _read_library()
            library["demos"] = [d for d in library["demos"] if d["id"] != request.id]
            if library.get("recent") and library["recent"]["id"] == request.id:
                library["recent"] = None
            atomic_json(EDITOR_DIR / "demos.json", library)
            return library

        return await loop.run_in_executor(_io, forget)
    finally:
        _deleting.discard(mark)


@router.post("/record-current")
async def record_current():
    def prepare():
        settings = _read_settings()
        robot, teleop = _profiles(settings)
        return settings, robot, teleop

    settings, robot, teleop = await asyncio.get_running_loop().run_in_executor(_io, prepare)
    await stop_preview()
    identity = uuid.uuid4().hex
    return await record(
        run.RecordRequest(
            robot=robot,
            teleop=teleop,
            repo_id=f"local/flash-demo-{identity}",
            root=str(EDITOR_DIR / "recordings" / identity),
            single_task="FLASH demonstration",
            fps=DEMO_FPS,
            episode_time_s=600,
            reset_time_s=0,
            num_episodes=1,
            play_sounds=False,
        )
    )


@router.post("/preview")
async def preview():
    """Open the existing FLASH camera worker; no robot connection or duplicate camera."""
    from .flash_tracking import TrackingStart, start

    global _preview_process
    if (
        _preview_process is not None
        and run._active_process is _preview_process
        and _preview_process.returncode is None
    ):
        return {"status": "started"}

    def prepare():
        settings = _read_settings()
        robot, _ = _profiles(settings, require_teleop=False)
        cameras = _calibrated_cameras(robot)
        if settings.camera not in cameras:
            raise ValueError("Choose a calibrated camera in Settings")
        camera = robot["cameras"][settings.camera]
        if camera["type"] != "intelrealsense":
            raise ValueError("FLASH live depth preview currently requires a RealSense camera")
        return TrackingStart(
            other_cameras={name: spec for name, spec in robot["cameras"].items() if name != settings.camera},
            serial=str(camera["serial_number_or_name"]),
            width=camera["width"],
            height=camera["height"],
            fps=camera.get("fps", DEMO_FPS),
            pipeline_settings=settings.pipeline_settings,
            tracking_method=settings.live_tracking_method,
            rgbd_assistance=settings.rgbd_assistance,
            mose3_pose_mode=settings.mose3_pose_mode,
            mose3_window_images=settings.mose3_window_images,
            mose3_gpu_acceleration=settings.mose3_gpu_acceleration,
            retain_visible_frame=settings.retain_visible_frame,
            optical_flow=settings.optical_flow,
            depth_source=settings.depth_source,
            depth_processing=settings.active_depth_filters,
        )

    try:
        request = await asyncio.get_running_loop().run_in_executor(_io, prepare)
    except (KeyError, ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
    result = await start(request)
    _preview_process = run._active_process
    return result


@router.get("/preview/other-cameras")
async def preview_other_cameras():
    from . import flash_tracking

    def read():
        directory = flash_tracking._directory
        if directory is None or _preview_process is None or _preview_process.returncode is not None:
            return {"cameras": []}
        return {
            "cameras": [
                {"name": path.parent.name, **json.loads(path.read_text())}
                for path in sorted((directory / "other_cameras").glob("*/latest.json"))
            ]
        }

    return await asyncio.get_running_loop().run_in_executor(_io, read)


@router.get("/preview/other-cameras/{name}/image")
async def preview_other_camera_image(name: str):
    from lerobot.policies.flash.rollout_cameras import _NAME

    from . import flash_tracking

    def read():
        if not _NAME.fullmatch(name) or flash_tracking._directory is None:
            raise HTTPException(404, "Unknown preview camera")
        path = flash_tracking._directory / "other_cameras" / name / "latest.jpg"
        if not path.is_file():
            raise HTTPException(404, "Camera has no image yet")
        return path.read_bytes()

    return Response(
        await asyncio.get_running_loop().run_in_executor(_io, read),
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@router.post("/preview/stop")
async def stop_preview():
    # A running demo is also shown as the preview; only its own Stop ends it, so
    # Record or Apply from another tab is refused instead of stopping the robot.
    global _preview_request_id
    _preview_request_id = None
    execution_active = False
    if _preview_process is _execution_process and _execution_directory is not None:

        def active():
            path = _execution_directory / "run.json"
            return not path.exists() or json.loads(path.read_text()).get("state") == "running"

        execution_active = await asyncio.get_running_loop().run_in_executor(_io, active)
    if (
        _preview_process is not None
        and not execution_active
        and run._active_process is _preview_process
        and _preview_process.returncode is None
    ):
        return await run.stop_process()
    return {"status": "stopped"}


class DemoPreviewRequest(BaseModel):
    closed_loop: bool = Field(default=False, strict=True)
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=80)
    demo_id: str | None = None
    stage: int = Field(default=0, ge=0)
    revision: int = Field(default=0, ge=0)


@router.get("/preview/stages")
async def preview_stages(demo_id: str):
    def read():
        from lerobot.policies.flash.demo_preview import demo_stages, preview_tracks

        entry = next((d for d in _read_library()["demos"] if d["id"] == demo_id), None)
        if entry is None:
            raise ValueError("Choose a saved demo")
        dataset = _open_demo(entry)
        document, source = load_document(dataset, entry["episode"])
        stages = demo_stages(document)
        return {
            "demo_id": demo_id,
            "revision": document.revision,
            "fps": dataset.fps,
            "length": source["length"],
            "episode": entry["episode"],
            "camera": document.camera,
            "stages": stages,
            "tracks": preview_tracks(document, source["arm_names"], stages),
        }

    try:
        return await asyncio.get_running_loop().run_in_executor(_io, read)
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/preview/match")
async def preview_match(request: DemoPreviewRequest):
    """Select a demo reference on the editor's camera worker, never on a robot run."""
    from . import flash_tracking

    global _preview_request_id
    _preview_request_id = request.request_id
    process = _preview_process
    if (
        process is None
        or process is not run._active_process
        or process.returncode is not None
        or run._active_command != flash_tracking.LIVE_COMMAND
    ):
        if request.demo_id is None:
            return {"status": "cleared"}
        raise HTTPException(409, "Start the editor camera first")
    command = {"id": request.request_id, "action": "clear"}
    result = {"status": "cleared"}
    if request.demo_id is not None:

        def prepare():
            from lerobot.policies.flash.demo_preview import prepare_preview

            setup = _read_settings()
            if setup.live_tracking_method != "mose3":
                raise ValueError("Select MoSE3 in the editor settings to preview demo matching")
            entry = next((d for d in _read_library()["demos"] if d["id"] == request.demo_id), None)
            if entry is None:
                raise ValueError("Choose a saved demo")
            dataset = _open_demo(entry)
            document, _ = load_document(dataset, entry["episode"])
            if document.camera.removeprefix("observation.images.") != setup.camera:
                raise ValueError("Select the demo's camera in the editor settings")
            result = prepare_preview(
                dataset, entry, request.stage, request.revision, EDITOR_DIR / "mose3-previews"
            )
            prepared = _prepare_demo_plan(
                PrepareDemo(id=request.demo_id, closed_loop=request.closed_loop), allow_native=True
            )
            result["plan_directory"] = str(EDITOR_DIR / "plans" / prepared["plan"])
            return result

        try:
            result = await asyncio.get_running_loop().run_in_executor(_io, prepare)
        except (ValueError, OSError, KeyError) as exc:
            raise HTTPException(400, str(exc)) from exc
        command = {
            "id": request.request_id,
            "action": "demo_preview",
            "bundle": result["bundle"],
            "plan_directory": result["plan_directory"],
            "context": {**result["context"], "request_id": request.request_id},
            "prompt": result["context"]["stage"]["name"],
        }
        result = {key: value for key, value in result.items() if key != "bundle"}
    if (
        _preview_request_id != request.request_id
        or process is not run._active_process
        or process.returncode is not None
    ):
        raise HTTPException(409, "Preview selection changed")
    try:
        process.stdin.write((json.dumps(command) + "\n").encode())
        await process.stdin.drain()
    except (BrokenPipeError, ConnectionResetError) as exc:
        raise HTTPException(409, "The camera stopped") from exc
    return result


def _robot_config(profile):
    from lerobot.robots.config import RobotConfig

    from .robot import _ensure_configs_loaded

    _ensure_configs_loaded()
    return RobotConfig.get_known_choices().get(profile.get("type"))


def _calibrated_cameras(profile: dict, *, expected_geometry=None) -> list[str]:
    from lerobot.robots.geometry import RobotGeometry

    arms = getattr(_robot_config(profile), "cartesian_arms", ())
    fields = profile.get("fields", {})
    geometry = RobotGeometry.load(fields.get("geometry_path"), robot_id=fields.get("id"), arm_names=arms)
    measured = geometry.to_dict() if geometry else {}
    if arms and "shared_camera" not in measured:
        raise ValueError(f"Set geometry_path to measurements for {', '.join(arms)} in Robot Setup.")
    if not measured:
        raise ValueError("This robot needs camera-to-base calibration. Set geometry_path in Robot Setup.")
    if expected_geometry is not None and measured != expected_geometry:
        raise ValueError("Robot geometry differs from the demo. Check the arm and camera calibrations.")
    cameras = []
    for name, config in profile.get("cameras", {}).items():
        if name in measured["cameras"]:
            geometry.camera_pose(name, config)
            cameras.append(name)
    if not cameras:
        raise ValueError("Add a camera matching this robot's geometry in Robot Setup.")
    return cameras


@router.post("/robot-geometry")
async def robot_geometry(profile: dict):
    try:
        cameras = await asyncio.get_running_loop().run_in_executor(_io, _calibrated_cameras, profile)
        return {"ready": True, "cameras": cameras}
    except (ValueError, OSError) as exc:
        return {"ready": False, "reason": str(exc)}


@router.post("/record")
async def record(request: run.RecordRequest):
    """Use the ordinary recorder and its hardware ownership, factories and processors."""
    from lerobot.utils.constants import HF_LEROBOT_HOME

    global _recording, _record_process, _record_output, _record_camera_names
    if request.teleop is None or request.policy_path is not None:
        raise HTTPException(400, "Select a teleoperator to demonstrate the task")
    # A demo retains model inputs even when preview uses sensor depth. Keep the
    # user's general Robot profile unchanged; this launch records raw RGB-D + IR.
    robot = copy.deepcopy(request.robot)
    for camera in robot.get("cameras", {}).values():
        if camera.get("type") == "intelrealsense":
            camera.update(
                use_rgb=True,
                use_depth=True,
                enable_infrared=True,
                enable_decimation=False,
                enable_spatial=False,
                enable_temporal=False,
                enable_hole_filling=False,
            )
            camera.pop("record_depth", None)  # This is a robot field, not a camera setting.
    if request.fps != DEMO_FPS:
        raise HTTPException(400, f"FLASH demos are recorded at {DEMO_FPS} fps")
    if len(request.repo_id.split("/")) != 2 or any(
        part in {"", ".", ".."} for part in request.repo_id.split("/")
    ):
        raise HTTPException(400, "Use a dataset name such as local/my-demo")
    root = Path(request.root).expanduser() if request.root else HF_LEROBOT_HOME / request.repo_id
    if await asyncio.get_running_loop().run_in_executor(_io, root.exists):
        raise HTTPException(409, "This dataset already exists. Choose a new dataset name for this demo.")

    def prepare():
        _calibrated_cameras(robot)
        # Some profiles omit record_depth because the robot defaults to a depth overlay.
        if hasattr(_robot_config(robot), "record_depth") or "record_depth" in robot.get("fields", {}):
            robot.setdefault("fields", {})["record_depth"] = True

    try:
        await asyncio.get_running_loop().run_in_executor(_io, prepare)
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
    request = request.model_copy(
        update={
            "robot": robot,
            "root": str(root),
            "num_episodes": 1,
            "reset_time_s": 0,
        }
    )
    launched = await run.start_record(request)
    _record_process = run._active_process
    _record_output = run._output_lines
    _record_camera_names = {
        f"OpenCVCamera({camera['index_or_path']})": name.replace("_", " ").capitalize()
        for name, camera in robot.get("cameras", {}).items()
        if camera.get("type") == "opencv" and "index_or_path" in camera
    }
    _recording = {
        "id": uuid.uuid4().hex,
        "created_at": time.time(),
        "pid": launched["pid"],
        "root": str(root),
        "repo_id": request.repo_id,
        "fps": request.fps,
    }
    task = asyncio.create_task(_record_finished(dict(_recording), _record_process))
    _record_tasks.add(task)
    task.add_done_callback(_record_tasks.discard)
    return {**launched, **_recording, "log_url": _record_log_url()}


def _record_log_url():
    return f"/api/run/flash/editor/recording/log?id={_recording['id']}"


@router.get("/recording/log")
async def recording_log(id: str):
    if not _recording or _recording["id"] != id:
        raise HTTPException(409, "The recording changed. Refresh its output.")
    return {"text": "\n".join(_record_output)}


def _record_failure(code: int) -> str:
    reason = run._reason_from(_record_output)
    if not reason:
        return f"Recorder exited with code {code}."
    for camera, name in _record_camera_names.items():
        if camera in reason and "read" in reason.lower().split():
            return f"{name} camera stopped sending frames. Check its connection and record again."
    return reason


@router.get("/recording")
async def recording():
    from ._run_core import get_run_status

    status = get_run_status()
    # The last editor recording is discoverable after a page reload. A different
    # Run process must never acquire the editor's Stop button or completion path.
    own = None
    if _recording and _record_process:
        own = {
            **_recording,
            "running": _record_process.returncode is None,
            "returncode": _record_process.returncode,
        }
        if _record_output is run._output_lines:
            own["log_url"] = _record_log_url()
            if own["returncode"]:
                own["reason"] = _record_failure(own["returncode"])
    return {
        "run": status,
        "recording": own,
        "preview_running": _preview_process is not None
        and run._active_process is _preview_process
        and _preview_process.returncode is None,
    }


class StopRecording(BaseModel):
    pid: int


@router.post("/stop")
async def stop(request: StopRecording):
    if not _recording or request.pid != _recording["pid"] or run._active_process is not _record_process:
        raise HTTPException(409, "This recording is no longer the active run")
    return await run.stop_process()


class SaveDemo(BaseModel):
    dataset_id: str
    episode: int = Field(ge=0)
    document: DemoDocument


def _mose3_recording(dataset, episode, document, setup):
    from lerobot.policies.flash.mose3_recording import Recording

    return Recording(
        str(dataset.root),
        episode,
        dataset.episode_rows(episode)[1],
        document,
        setup.pipeline_settings,
        setup.mose3_pose_mode,
        setup.depth_source if setup.rgbd_assistance else "sensor",
    )


def _recording_status(recording):
    from lerobot.policies.flash.mose3_recording import RECORDING_VERSION

    job = recording.folder / "jobs" / recording.identity
    status = {
        "tracking_method": "mose3",
        "result_id": recording.identity,
        "state": "none",
        "current_pipeline_version": RECORDING_VERSION,
        "pipeline_version": RECORDING_VERSION,
    }
    path = job / "status.json"
    if _tracking_job and _tracking_job[0].parent == job.parent and _tracking_job[1].returncode is None:
        # An object may be added while another is being processed. Finish that
        # object, then let the editor ensure the newly saved selection.
        if _tracking_job[0] == job:
            status.update(json.loads(path.read_text()))
        else:
            status["selection_changed"] = True
        status.update(state="running", pid=_tracking_job[1].pid)
    elif recording.keys and all(recording.read(span) is not None for span in recording.keys):
        status.update(state="complete")
    elif path.exists():
        last = json.loads(path.read_text())
        if last["state"] == "failed":
            status.update(last)
        elif last["state"] in {"loading", "running"}:
            status.update(state="failed", reason="Tracking worker stopped. Track again to retry.")
    return status


def _tracking_frame(destination, status, frame):
    if status.get("tracking_method") == "mose3":
        return destination.display(frame)
    packet = destination / "frames" / f"{frame:06d}.json"
    return json.loads(packet.read_text()) if packet.exists() else None


def _tracking_result(dataset, episode, document, setup):
    """Read local artifacts only. Starting a rebuild is always a POST."""
    if setup.live_tracking_method == "mose3":
        recording = _mose3_recording(dataset, episode, document, setup)
        return recording, _recording_status(recording)
    folder = document_path(dataset, episode).with_suffix("")
    latest = folder / "latest.json"
    if not latest.exists():
        return None, {"state": "none", "current_pipeline_version": PIPELINE_VERSION}
    destination = folder / json.loads(latest.read_text())["directory"]
    if destination.parent != folder:
        raise ValueError("Invalid tracking output directory")
    status = json.loads((destination / "status.json").read_text())
    status.update(result_id=destination.name, current_pipeline_version=PIPELINE_VERSION)
    active = _tracking_job and _tracking_job[0] == destination and _tracking_job[1].returncode is None
    if active:
        status["pid"] = _tracking_job[1].pid
        if status["state"] == "complete":
            status["state"] = "running"  # Wait for the worker to release Run before Apply.
    elif status["state"] in {"loading", "running"}:
        status.update(state="failed", reason="Tracking worker stopped. Track again to retry.")
    path = destination / "input.json"
    inputs = json.loads(path.read_text()) if path.exists() else {}
    reason = tracking_stale_reason(
        inputs,
        document,
        settings=setup.model_dump(mode="json")["pipeline_settings"],
        depth_source=setup.depth_source,
    )
    status.update(
        pipeline_version=inputs.get("pipeline_version"), stale=reason is not None, stale_reason=reason
    )
    return destination, status


class TrackDemo(BaseModel):
    dataset_id: str
    episode: int = Field(ge=0)
    revision: int = Field(ge=1)
    ensure_current: bool = False


@router.post("/track")
async def track(request: TrackDemo):
    return await _track_demo(_dataset(request.dataset_id), request)


async def _track_demo(dataset, request):
    global _tracking_job
    async with run._launch_lock:

        def inspect():
            if Path(dataset.root).resolve() in _deleting:
                raise ValueError("This demo is being deleted")
            document, _ = load_document(dataset, request.episode)
            if document.revision != request.revision:
                raise ValueError("Save the current edit before tracking")
            if not document.objects:
                raise ValueError("Select at least one object")
            setup = _read_settings()
            _, status = _tracking_result(dataset, request.episode, document, setup)
            return document, setup, status

        try:
            document, setup, status = await asyncio.get_running_loop().run_in_executor(_io, inspect)
        except (KeyError, ValueError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc
        # Join an existing job; never launch duplicate work or retry a failed
        # current-version job forever. The explicit Track button retries it.
        if request.ensure_current and not status.get("stale") and status["state"] != "none":
            return status
        mose3 = setup.live_tracking_method == "mose3"
        if mose3 and status["state"] == "complete":
            return status
        run._ensure_no_active_process()

        def prepare():
            from lerobot.policies.flash.demo_tracking import DemoFrames

            frames = DemoFrames(dataset, request.episode, document)
            if mose3:
                recording = _mose3_recording(dataset, request.episode, document, setup)
                frames.require_depth_source(recording.depth_source)
                destination = recording.folder / "jobs" / recording.identity
                atomic_json(destination / "status.json", {"state": "loading", "done": 0})
                atomic_json(destination / "settings.json", setup.pipeline_settings)
                return destination, recording.depth_source
            frames.require_depth_source(setup.depth_source)
            folder = document_path(dataset, request.episode).with_suffix("")
            destination = folder / uuid.uuid4().hex
            atomic_json(
                destination / "input.json",
                {
                    "pipeline_version": PIPELINE_VERSION,
                    "document": document.model_dump(mode="json"),
                    "settings": setup.model_dump(mode="json")["pipeline_settings"],
                    "depth_source": setup.depth_source,
                },
            )
            atomic_json(destination / "status.json", {"state": "loading", "done": 0})
            atomic_json(destination / "settings.json", setup.pipeline_settings)
            atomic_json(folder / "latest.json", {"directory": destination.name})
            return destination, setup.depth_source

        try:
            destination, depth_source = await asyncio.get_running_loop().run_in_executor(_io, prepare)
        except (KeyError, ValueError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc
        args = [
            sys.executable,
            "-m",
            "lerobot.policies.flash.demo_tracking",
            "--root",
            str(dataset.root),
            "--episode",
            str(request.episode),
            "--revision",
            str(request.revision),
            "--output",
            str(destination),
            "--settings",
            str(destination / "settings.json"),
            "--depth-source",
            depth_source,
        ]
        if mose3:
            args.extend(["--mose3-pose-mode", setup.mose3_pose_mode])
        try:
            await run._launch_subprocess(args, command="flash_editor", config=request.model_dump())
        except BaseException:
            await asyncio.get_running_loop().run_in_executor(
                _io,
                partial(
                    atomic_json,
                    destination / "status.json",
                    {"state": "failed", "reason": "Tracking could not start. Track again to retry."},
                ),
            )
            raise
        _tracking_job = (destination, run._active_process)
        if mose3:
            return {**status, "state": "loading", "pid": run._active_process.pid}
        return {
            "state": "loading",
            "pid": run._active_process.pid,
            "result_id": destination.name,
            "pipeline_version": PIPELINE_VERSION,
            "current_pipeline_version": PIPELINE_VERSION,
            "stale": False,
        }


@router.post("/cancel-tracking")
async def cancel_tracking(request: StopRecording):
    if (
        not _tracking_job
        or request.pid != _tracking_job[1].pid
        or run._active_process is not _tracking_job[1]
    ):
        raise HTTPException(409, "This tracking job is no longer the active run")
    return await run.stop_process()


@router.get("/tracking")
async def tracking(dataset_id: str, episode: int = 0, frame: int | None = None):
    dataset = _dataset(dataset_id)

    def read():
        document, _ = load_document(dataset, episode)
        destination, status = _tracking_result(dataset, episode, document, _read_settings())
        if frame is not None and status["state"] == "complete" and not status.get("stale"):
            result = _tracking_frame(destination, status, frame)
            if result is not None:
                status["frame_result"] = result
        return status

    try:
        return await asyncio.get_running_loop().run_in_executor(_io, read)
    except (OSError, KeyError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/display")
async def display_frames(
    dataset_id: str,
    episode: int = 0,
    start: int = Query(ge=0),
    count: int = Query(ge=1, le=240),
    scene: bool = False,
):
    """Prefetch display evidence alongside the same bounded video chunk.

    A scene chunk carries tracking's processed depth and surfaces where tracking
    saved them, and the recorded depth on every other frame, so 3D and Depth do
    not wait for tracking.
    """
    dataset = _dataset(dataset_id)

    def read():
        document, source = load_document(dataset, episode)
        if start + count > source["length"]:
            raise ValueError("Display interval is outside the episode")
        destination, status = _tracking_result(dataset, episode, document, _read_settings())
        tracked = status["state"] == "complete" and not status.get("stale")
        if scene:
            processed = {}
            if tracked and status.get("display_schema"):
                for frame in range(start, start + count):
                    path = destination / "frames" / f"{frame:06d}.json"
                    if path.exists():
                        observation = json.loads(path.read_text())["observation_frame"]
                        processed[frame] = (destination / "scenes" / f"{observation:06d}.bin.gz").read_bytes()
            recording = destination if tracked and status.get("tracking_method") == "mose3" else None
            return document, processed, recording
        if not tracked:
            return Response(json.dumps([None] * count), media_type="application/json")
        rows = []
        for frame in range(start, start + count):
            result = _tracking_frame(destination, status, frame)
            if result:
                result = {key: value for key, value in result.items() if key != "objects"} | {
                    "objects": {
                        role: {key: value for key, value in obj.items() if key != "diagnostics"}
                        for role, obj in result["objects"].items()
                    }
                }
            rows.append(result)
        return Response(
            gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), compresslevel=1),
            media_type="application/json",
            headers={"Content-Encoding": "gzip"},
        )

    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(_io, read)
        if not scene:
            return result
        document, packets, recording = result
        missing = [frame for frame in range(start, start + count) if frame not in packets]
        if missing:
            from . import datasets

            # Off the editor's one-worker pool: a chunk of depth must not queue its other requests.
            packets |= await loop.run_in_executor(
                datasets._decode_pool(),
                _recorded_depth_packets,
                dataset,
                episode,
                document.camera,
                missing,
                recording,
            )
    except (OSError, KeyError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc

    def join():  # megabytes of depth per chunk: copied off the event loop
        return b"".join(
            struct.pack("<I", len(packets[frame])) + packets[frame] for frame in range(start, start + count)
        )

    return Response(await loop.run_in_executor(_io, join), media_type="application/octet-stream")


def _recorded_depth_packets(
    dataset, episode: int, camera: str, frames: list[int], recording=None
) -> dict[int, bytes]:
    """Scene packets of the recorded depth alone, in the wire format tracking saves, for exactly `frames`."""
    import numpy as np

    from lerobot.gui.depth_display import invalid_below_mm
    from lerobot.policies.flash.demo_tracking import METRES_PER_UNIT, recorded_depth, recorded_rgbd

    features = dataset.meta.features
    depth_key, intrinsics, (height, width) = recorded_rgbd(features, camera)
    first, _ = dataset.episode_rows(episode)
    low = min(frames)
    values, unit = recorded_depth(dataset, depth_key, range(first + low, first + max(frames) + 1))
    # A stored "no measurement" reads back as exactly this floor in the unit it is read in.
    # Judged after converting to metres it lands a rounding step above the floor and shows
    # as a surface, so it is judged first.
    floor = invalid_below_mm(features[depth_key]) * METRES_PER_UNIT["mm"] / METRES_PER_UNIT[unit]
    measured = np.isfinite(values) & (values > floor)
    depth = np.where(measured, values * METRES_PER_UNIT[unit], 0).astype("<f4")
    header = {
        "camera": {"width": width, "height": height, "intrinsics": intrinsics.tolist()},
        "depth_source": "sensor",
        "depth_bytes": depth[0].nbytes,
        "objects": {},
        "scene_group_tracks": [],
    }
    packets = {}
    for frame in frames:
        values = depth[frame - low]
        if recording is not None:
            header["objects"] = (recording.display(frame) or {}).get("objects", {})
            processed = recording.display_depth(frame)
            header["depth_source"] = "sensor"
            if processed is not None and processed.shape == values.shape and processed.dtype == values.dtype:
                values = processed
                header["depth_source"] = recording.depth_source
        metadata = json.dumps({**header, "frame": frame}, separators=(",", ":")).encode()
        packet = struct.pack("<I", len(metadata)) + metadata + values.tobytes()
        packets[frame] = gzip.compress(packet, compresslevel=1)
    return packets


def _dataset(identity):
    from . import datasets

    dataset = datasets._app_state.datasets.get(identity)
    if dataset is None:
        raise HTTPException(404, "Open the demo dataset first")
    return dataset


@router.get("/document")
async def document(dataset_id: str, episode: int = 0):
    dataset = _dataset(dataset_id)

    def read():
        try:
            value, source = load_document(dataset, episode)
            return {"document": value.model_dump(mode="json"), "source": source}
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc

    return await asyncio.get_running_loop().run_in_executor(_io, read)


@router.put("/document")
async def save(request: SaveDemo):
    dataset = _dataset(request.dataset_id)

    def write():
        try:
            return save_document(dataset, request.episode, request.document).model_dump(mode="json")
        except (ValueError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc

    return await asyncio.get_running_loop().run_in_executor(_io, write)


@router.get("/trajectory")
async def demo_trajectory(dataset_id: str, camera: str, episode: int = 0):
    dataset = _dataset(dataset_id)

    def read():
        from lerobot.policies.flash.demo_trajectory import read_demo_trajectory

        try:
            return read_demo_trajectory(dataset, episode, camera)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise HTTPException(422, "This recording has no calibrated robot actions") from exc

    return await asyncio.get_running_loop().run_in_executor(_io, read)


def _setup_cameras():
    """``(profile, wrist cameras)`` for the editor's robot profile and tracked camera."""
    from .flash_jaws import wrist_cameras

    settings = _read_settings()
    profile, _ = _profiles(settings, require_teleop=False)
    return profile, wrist_cameras(profile, settings.camera)


def _setup_grippers():
    """``(profile, wrist cameras, measured grippers, reason)``; no reason when there is nothing to show."""
    from .flash_jaws import NOT_MEASURED, calibrations
    from .robot import gripper_travel_of

    profile, cameras = _setup_cameras()
    try:
        measured = calibrations(profile)
    except (KeyError, TypeError, ValueError) as exc:
        return (
            profile,
            cameras,
            {},
            f"The profile's gripper measurement cannot be read ({exc}); measure it again.",
        )
    if measured:
        return profile, cameras, measured, None
    # A robot that does not say where its grippers open and shut cannot be measured: nothing to suggest.
    return profile, cameras, {}, NOT_MEASURED if gripper_travel_of(profile) else None


@router.get("/jaws/episode")
async def episode_jaws(dataset_id: str, episode: int = 0):
    """The wrist cameras, and each gripper's state at every frame of a recorded demo.

    Judged against the setup's robot profile as measured now, which need not be the profile that recorded it.
    """
    dataset = _dataset(dataset_id)

    def read():
        from .flash_jaws import episode_states

        _, cameras, measured, reason = _setup_grippers()
        states = {}
        if measured:
            states, reason = episode_states(dataset, episode, measured)
        return {
            "cameras": cameras,
            "grippers": [{"key": key, "states": column} for key, column in states.items()],
            "reason": reason,
        }

    return await asyncio.get_running_loop().run_in_executor(_io, read)


@router.get("/jaws/recording")
async def recording_jaws():
    """The wrist cameras, and each gripper's latest state in the demo being recorded (the Run tab's sampler)."""
    from . import flash_jaws

    loop = asyncio.get_running_loop()
    _, cameras = await loop.run_in_executor(_io, _setup_cameras)
    sampler, reason = await loop.run_in_executor(flash_jaws._pool, flash_jaws._current)
    view = sampler.view(float("inf")) if sampler is not None else {"grippers": [], "error": reason}
    if view["error"]:  # No state to show, only why.
        return {"cameras": cameras, "grippers": [], "reason": view["error"]}
    grippers = [{"key": gripper["key"], "state": gripper["state"]} for gripper in view["grippers"]]
    return {"cameras": cameras, "grippers": grippers, "reason": None}


class PrepareDemo(BaseModel):
    id: str
    closed_loop: bool = Field(default=False, strict=True)


def _plan_setup(settings: dict) -> dict:
    """Surface plans predate MoSE3. Only compare settings that affect their execution."""
    # Apply sends the selected control mode explicitly. Runtime preferences
    # and model loading do not affect the recorded demo.
    settings = settings.copy()
    settings.pop("preferences", None)
    settings.pop("mose3_gpu_acceleration", None)
    settings.pop("optical_flow", None)
    if settings.get("live_tracking_method", "surface") != "surface":
        return settings
    unused = {
        "live_tracking_method",
        "mose3_pose_mode",
        "rgbd_assistance",
        "mose3_window_images",
        "retain_visible_frame",
    }
    return {key: value for key, value in settings.items() if key not in unused}


def _plan_inputs(profile: dict) -> dict:
    """The robot profile as a prepared demo depends on it.

    The gripper measurement does not change what a demo does, so measuring the grippers, or a profile saved with an
    empty measurement, leaves a prepared demo valid.
    """
    return {key: value for key, value in profile.items() if key != "gripper_calibration"}


class ApplyDemo(ApplyOptions):
    plan: str = Field(pattern=r"^[0-9a-f]{32}$")
    simulate: bool = True


_execution_process = None
_execution_directory = None
_pending_rollout = None
# The editor gives an Apply request 30 seconds. Leave time for a useful response.
_WARM_APPLY_TIMEOUT_S = 25


@router.post("/return-to-rest")
async def return_to_rest():
    """Launch one cancellable rest move under the same ownership as demo execution."""
    global _execution_process, _execution_directory

    def prepare():
        profile, _ = _profiles(_read_settings(), require_teleop=False)
        if not profile.get("rest_position"):
            raise HTTPException(400, "Save a rest position in the robot profile before returning to rest")
        directory = EDITOR_DIR / "rest-moves" / uuid.uuid4().hex
        atomic_json(directory / "config.json", {"robot": profile})
        atomic_json(directory / "execution.json", {"operation": "rest", "mode": "robot", "state": "starting"})
        return directory

    async with run._launch_lock:
        # stop_preview protects active execution but releases a completed warm run.
        await stop_preview()
        run._ensure_no_active_process()
        directory = await asyncio.get_running_loop().run_in_executor(_io, prepare)
        from .robot import release_preview_cameras

        await asyncio.get_running_loop().run_in_executor(_io, release_preview_cameras)
        await run._launch_subprocess(
            [sys.executable, "-u", "-m", "lerobot.policies.flash.demo_rest_worker", str(directory)],
            command="flash_return_to_rest",
            config={},
            output_log=directory / "output.log",
        )
        _execution_process = run._active_process
        _execution_directory = directory
    return {"pid": _execution_process.pid}


@router.post("/execution/stop")
async def stop_execution(request: StopRecording):
    async with run._launch_lock:
        if (
            _execution_process is not None
            and _execution_process.pid == request.pid
            and run._active_process is _execution_process
            and _execution_process.returncode is None
        ):

            def is_warm():
                path = _execution_directory / "run.json"
                return path.exists() and json.loads(path.read_text()).get("warm_camera", False)

            if await asyncio.get_running_loop().run_in_executor(_io, is_warm):
                _execution_process.stdin.write(b'{"action":"end_execution","id":"stop-execution"}\n')
                await _execution_process.stdin.drain()
                return {"status": "stopping"}
            return await run.stop_process()
    raise HTTPException(409, "This robot operation is no longer running")


@router.get("/execution/log")
async def execution_log(pid: int):
    if _execution_process is None or _execution_process.pid != pid:
        raise HTTPException(409, "Robot operation changed; refresh its output")
    path = _execution_directory / "output.log"

    def read():
        return {"text": path.read_text(errors="replace") if path.exists() else "Waiting for robot output…"}

    return await asyncio.get_running_loop().run_in_executor(_io, read)


@router.post("/run-demo")
async def run_demo(request: PrepareDemo, client: Request = None):
    """One user action; preparation and validation still precede robot launch."""
    prepared = await prepare_demo(request)
    return await apply_demo(
        ApplyDemo(plan=prepared["plan"], simulate=False, closed_loop=request.closed_loop), client
    )


def _rollout_directory(identity):
    import re

    if not re.fullmatch(r"rollout-[0-9a-f]{32}", identity):
        raise HTTPException(404, "Unknown rollout")
    directory = EDITOR_DIR / "rollouts" / identity
    if directory.is_symlink() or directory.resolve().parent != (EDITOR_DIR / "rollouts").resolve():
        raise HTTPException(404, "Invalid rollout directory")
    if not (directory / "run.json").is_file():
        raise HTTPException(404, "Rollout is unavailable")
    return directory


def _snapshot_reference(source, destination):
    # Prepared bundles are immutable. Each rollout keeps a name for the same
    # data even if the prepared plan or another rollout is deleted.
    try:
        os.link(source, destination)
    except OSError:
        # The rollout directory may be on a different filesystem.
        shutil.copy2(source, destination)


@lru_cache(maxsize=128)
def _rollout_size(directory, manifest_mtime, refresh):
    # Finished runs are immutable; active recordings refresh at most every 30 s.
    total = 0
    for path in directory.rglob("*"):
        try:
            if path.is_file() and not path.is_symlink():
                info = path.stat()
                # Shared reference bytes are already stored with the prepared plan.
                if info.st_nlink == 1 or path.parent != directory / "references":
                    total += info.st_size
        except FileNotFoundError:
            pass  # An active writer atomically renamed its temporary file.
    return total


@router.post("/rollouts/{identity}/delete")
async def delete_rollout(identity: str):
    def remove():
        global _execution_process, _execution_directory
        directory = _rollout_directory(identity)
        value = json.loads((directory / "run.json").read_text())
        owned = (
            _execution_directory == directory
            and _execution_process is not None
            and _execution_process.returncode is None
        )
        if identity == _pending_rollout or (
            owned and (value["state"] == "running" or not value.get("warm_camera"))
        ):
            raise HTTPException(409, "End this robot run before deleting its recording")
        # safe-destruct: explicit rollout deletion, validated direct child of editor/rollouts; never its demo
        shutil.rmtree(directory)
        if _execution_directory == directory:
            if owned:
                from .flash_tracking import LIVE_COMMAND

                run._active_command = LIVE_COMMAND
            _execution_process = _execution_directory = None
        _rollout_size.cache_clear()

    async with run._launch_lock:
        await asyncio.get_running_loop().run_in_executor(_io, remove)
    return {"status": "deleted", "id": identity}


@router.get("/rollouts")
async def rollouts():
    def read():
        rows = []
        for path in (EDITOR_DIR / "rollouts").glob("rollout-*/run.json"):
            value = json.loads(path.read_text())
            if (
                value["state"] == "running"
                and path.parent.name != _pending_rollout
                and not (
                    _execution_directory == path.parent
                    and _execution_process is not None
                    and _execution_process.returncode is None
                )
            ):
                value["state"] = "interrupted"
            value["size_bytes"] = _rollout_size(
                path.parent,
                path.stat().st_mtime_ns,
                int(time.time() // 30) if value["state"] == "running" else 0,
            )
            rows.append(value)
        return sorted(rows, key=lambda row: row["created_at"], reverse=True)

    return await asyncio.get_running_loop().run_in_executor(_io, read)


def _journal_page(directory, cursor, kind, limit=None):
    """The run journal's complete events after byte ``cursor`` whose kind starts with ``kind``, up to ``limit``."""
    path = directory / "events.jsonl"
    if not path.exists():
        return {"events": [], "cursor": cursor, "more": False}
    rows = []
    with path.open("rb") as stream:
        stream.seek(cursor)
        while limit is None or len(rows) < limit:
            before = stream.tell()
            line = stream.readline()
            if not line.endswith(b"\n"):
                stream.seek(before)
                break
            if kind.encode() not in line:  # Cheap: a line of that kind holds its name.
                continue
            event = json.loads(line)
            if event["kind"].startswith(kind):
                rows.append(event)
        next_cursor = stream.tell()
        more = bool(stream.read(1))
    return {"events": rows, "cursor": next_cursor, "more": more}


@router.get("/rollouts/{identity}/mose3-reference")
async def rollout_mose3_reference(identity: str):
    def read():
        from lerobot.policies.flash.mose3_playback import references

        directory = _rollout_directory(identity)
        if not (directory / "plan.json").is_file():
            return None  # Older recordings can have camera data without a saved plan.
        try:
            return references(directory)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            raise HTTPException(422, "This recording has an incomplete MoSE3 reference") from exc

    return await asyncio.get_running_loop().run_in_executor(_io, read)


@router.get("/rollouts/{identity}/mose3-inputs")
async def rollout_mose3_inputs(identity: str, frame: int = Query(ge=0)):
    def read():
        from lerobot.policies.flash.mose3_playback import inputs

        return inputs(_rollout_directory(identity), frame)

    return await asyncio.get_running_loop().run_in_executor(_io, read)


@router.get("/rollouts/{identity}/events")
async def rollout_events(
    identity: str,
    cursor: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
    kind: str = "",
):
    def read():
        return _journal_page(_rollout_directory(identity), cursor, kind, limit)

    return await asyncio.get_running_loop().run_in_executor(_io, read)


@router.get("/rollouts/{identity}/jaws")
async def rollout_jaws(identity: str, cursor: int = Query(default=0, ge=0)):
    """The gripper states a demo run journaled after byte ``cursor``, for its wrist camera view.

    ``measured`` lists the grippers it judged once the run's measurement line is read (empty: the profile had
    none; a run on a robot that cannot be measured, or from before gripper states, has no such line).
    ``changes`` are ``[time_s, key, state]`` on the clock of the run's camera images.
    """

    def read():
        from .flash_jaws import NOT_MEASURED

        page = _journal_page(_rollout_directory(identity), cursor, "gripper.")
        measured, changes = None, []
        for event in page["events"]:
            if event["kind"] == "gripper.calibration":
                measured = list(event["grippers"])
            elif event["kind"] == "gripper.state":
                changes.append([event["time_s"], event["gripper"], event["state"]])
        return {
            "measured": measured,
            "reason": NOT_MEASURED if measured == [] else None,
            "changes": changes,
            "cursor": page["cursor"],
        }

    return await asyncio.get_running_loop().run_in_executor(_io, read)


@router.get("/rollouts/{identity}/diagnostics")
async def rollout_diagnostics(identity: str):
    def read():
        from lerobot.policies.flash.rollout_diagnostics import read_diagnostics

        try:
            return read_diagnostics(_rollout_directory(identity))
        except (ValueError, KeyError, FileNotFoundError) as exc:
            raise HTTPException(422, "This recording lacks the data needed for run diagnostics") from exc

    return await asyncio.get_running_loop().run_in_executor(_io, read)


@router.get("/rollouts/{identity}/trajectory")
async def rollout_trajectory(identity: str):
    def read():
        from lerobot.policies.flash.rollout_trajectory import read_trajectory

        try:
            return read_trajectory(_rollout_directory(identity))
        except (ValueError, KeyError, FileNotFoundError) as exc:
            raise HTTPException(422, "This recording does not have a usable commanded tool path") from exc

    return await asyncio.get_running_loop().run_in_executor(_io, read)


def _rollout_camera_directories(identity):
    from lerobot.policies.flash.rollout_cameras import FOLDER

    root = _rollout_directory(identity) / FOLDER
    return {path.name: path for path in sorted(root.iterdir()) if path.is_dir()} if root.is_dir() else {}


@router.get("/rollouts/{identity}/other-cameras")
async def rollout_other_cameras(identity: str):
    """Each other camera's recorded images as ``[number, time_s]``, oldest first.

    The times share the clock of the tracked camera's frame times in this rollout.
    """

    def read():
        from lerobot.policies.flash.rollout_cameras import read_index

        return {
            "cameras": [
                {"name": name, "images": read_index(directory)}
                for name, directory in _rollout_camera_directories(identity).items()
            ]
        }

    return await asyncio.get_running_loop().run_in_executor(_io, read)


@router.get("/rollouts/{identity}/other-cameras/latest")
async def rollout_other_cameras_latest(identity: str):
    """Each other camera's newest image as ``{name, image, time_s}``, for watching a run in progress."""

    def read():
        from lerobot.policies.flash.rollout_cameras import read_latest

        cameras = []
        for name, directory in _rollout_camera_directories(identity).items():
            image, time_s = read_latest(directory) or (None, None)
            cameras.append({"name": name, "image": image, "time_s": time_s})
        return {"cameras": cameras}

    return await asyncio.get_running_loop().run_in_executor(_io, read)


@router.get("/rollouts/{identity}/other-cameras/{name}/{image}")
async def rollout_other_camera_image(identity: str, name: str, image: int):
    def read():
        directory = _rollout_camera_directories(identity).get(name)
        path = directory / f"{image:08d}.jpg" if directory is not None and image >= 0 else None
        if path is None or not path.is_file():
            raise HTTPException(404, "This camera image was not recorded")
        return path.read_bytes()

    data = await asyncio.get_running_loop().run_in_executor(_io, read)
    # A recorded image never changes once listed.
    return Response(
        data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400, immutable"}
    )


@router.get("/rollouts/{identity}/log")
async def rollout_log(identity: str):
    def read():
        directory = _rollout_directory(identity)
        output = directory / "output.log"
        if output.exists():
            return {"text": output.read_text(errors="replace")}
        # Older runs have the full event journal but no captured console output.
        # Show their recorded lifecycle messages, without inventing stdout.
        lines = ["Console output was not saved for this rollout. Recorded execution messages:"]
        origin = None
        path = directory / "events.jsonl"
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.endswith("\n"):
                        break
                    event = json.loads(line)
                    origin = event["time_s"] if origin is None else origin
                    if event["kind"] in {
                        "run.started",
                        "execution.state",
                        "run.finished",
                        "robot.command_failed",
                        "robot.read_failed",
                    }:
                        detail = event.get("state", event.get("mode", ""))
                        reason = event.get("reason")
                        lines.append(
                            f"+{event['time_s'] - origin:.2f}s {event['kind']}: {detail}"
                            + (f"\n{reason}" if reason else "")
                        )
        return {"text": "\n".join(lines)}

    return await asyncio.get_running_loop().run_in_executor(_io, read)


def _prepare_demo_plan(request: PrepareDemo, *, allow_native=False):
    """Prepare once per demo, settings and calibration; stage selection reuses it."""
    import hashlib
    import shutil

    from lerobot.policies.flash.demo_execution import compile_demo

    from .robot import _make_robot_from_profile

    setup = _read_settings()
    if setup.live_tracking_method == "mose3" and setup.mose3_pose_mode == "native" and not allow_native:
        raise ValueError(
            "MoSE3 only has no robot-scale pose. Choose MoSE3 + robot scale or MoSE3 + RGB-D fit to Apply."
        )
    profile, _ = _profiles(setup, require_teleop=False)
    entries = _read_library()["demos"]
    entry = next((item for item in entries if item["id"] == request.id), None)
    if entry is None:
        raise ValueError("Choose a saved demo")
    dataset = _open_demo(entry)
    if setup.camera not in _calibrated_cameras(profile, expected_geometry=dataset.meta.info.robot_geometry):
        raise ValueError("Choose a calibrated camera in Settings")
    document, _ = load_document(dataset, entry["episode"])
    from lerobot.policies.flash.demo_execution import PLAN_VERSION
    from lerobot.policies.flash.mose3_execution import execution_protocol

    signature = {
        "setup": setup.model_dump(exclude={"preferences"}),
        "profile": _plan_inputs(profile),
        "closed_loop": request.closed_loop,
        "entry": entry,
        "document": document.model_dump(mode="json"),
        "pipeline": MOSE3_PIPELINE_VERSION if setup.live_tracking_method == "mose3" else PIPELINE_VERSION,
        "plan_version": PLAN_VERSION,
        "mose3": execution_protocol(),
    }
    # Retention changes the live input window, not the recorded stage geometry.
    # Keep the prepared identity so changing it does not rematch the objects.
    signature["setup"].pop("retain_visible_frame", None)
    signature["setup"].pop("mose3_gpu_acceleration", None)
    signature["setup"].pop("optical_flow", None)
    identity = (
        hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:32]
        if setup.live_tracking_method == "mose3"
        else uuid.uuid4().hex
    )
    destination = EDITOR_DIR / "plans" / identity
    cached = destination / "prepared.json"
    if cached.exists():
        plan_path = destination / "plan.json"
        plan = json.loads(plan_path.read_text())
        plan["tracking_options"]["retain_visible_frame"] = setup.retain_visible_frame
        atomic_json(plan_path, plan)
        atomic_json(
            destination / "source.json", {"entry": entry, "profile": profile, "setup": setup.model_dump()}
        )
        return json.loads(cached.read_text())
    robot = _make_robot_from_profile(profile)  # No connect, no camera construction.
    if setup.live_tracking_method == "mose3":
        from lerobot.policies.flash.mose3_execution import compile_mose3_demo

        plan = compile_mose3_demo(
            dataset,
            entry["episode"],
            document,
            robot,
            setup.camera,
            destination,
            setup.pipeline_settings,
            setup.depth_source if setup.rgbd_assistance else "sensor",
            closed_loop=request.closed_loop,
        )
        plan["rgbd_assistance"] = setup.rgbd_assistance
        plan["mose3_pose_mode"] = setup.mose3_pose_mode
    else:
        folder = document_path(dataset, entry["episode"]).with_suffix("")
        if not (folder / "latest.json").exists():
            raise ValueError("Track objects in this demo before applying it")
        latest = json.loads((folder / "latest.json").read_text())["directory"]
        tracking_folder = folder / latest
        if tracking_folder.parent != folder:
            raise ValueError("Invalid tracking output directory")
        plan = compile_demo(
            dataset,
            entry["episode"],
            document,
            tracking_folder,
            robot,
            setup.camera,
            closed_loop=request.closed_loop,
        )
        if setup.depth_source != plan["depth_source"] or not same_settings(
            plan["settings"], setup.pipeline_settings
        ):
            raise ValueError(
                "Setup changed since tracking. Track the demo with this setup before applying it."
            )
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tracking_folder / "reference.npz", destination / "reference.npz")
    plan["tracking_options"] = {
        "mose3_window_images": setup.mose3_window_images,
        "retain_visible_frame": setup.retain_visible_frame,
    }
    atomic_json(destination / "plan.json", plan)
    atomic_json(
        destination / "source.json", {"entry": entry, "profile": profile, "setup": setup.model_dump()}
    )
    result = {
        "plan": identity,
        "closed_loop": plan["closed_loop"],
        "tracking_method": plan["tracking_method"],
        "name": document.name,
        "keyframes": [
            {
                "frame": k["frame"],
                "reference": k["reference"],
                "arms": k["arms"],
                "reference_frame": k["reference_frame"],
                "gripper": k["gripper"],
            }
            for k in plan["keyframes"]
        ],
        "robot": setup.robot,
        "fps": dataset.fps,
        "objects": {obj.id: obj.name for obj in document.objects},
    }
    atomic_json(cached, result)
    return result


@router.post("/prepare")
async def prepare_demo(request: PrepareDemo):
    try:
        return await asyncio.get_running_loop().run_in_executor(_io, partial(_prepare_demo_plan, request))
    except (ValueError, KeyError, OSError, NotImplementedError, ImportError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/apply")
async def apply_demo(request: ApplyDemo, client: Request = None):
    """Reserve the rollout before the first await so concurrent tabs cannot both start it."""
    global _pending_rollout
    if _pending_rollout is not None:
        raise HTTPException(409, "Another demo is already starting")
    _pending_rollout = "rollout-" + uuid.uuid4().hex
    try:
        return await _start_demo(request, _pending_rollout, client)
    finally:
        _pending_rollout = None


async def _start_demo(request, identity, client):
    from . import flash_tracking

    global _preview_process, _execution_process, _execution_directory

    def prepare():
        from lerobot.policies.flash.demo_execution import PLAN_VERSION

        folder = EDITOR_DIR / "plans" / request.plan
        plan = json.loads((folder / "plan.json").read_text())
        if plan.get("closed_loop") is not request.closed_loop:
            raise ValueError("Closed loop selection changed. Prepare the demo again.")
        if plan.get("tracking_method") == "mose3":
            from lerobot.policies.flash.mose3_execution import validate_references

            validate_references(plan, folder)
            if not plan["stages"]:
                raise ValueError("MoSE3 Apply needs at least one object-relative stage")
        elif not is_current(plan):
            raise ValueError("Tracking code changed; rebuild tracking and prepare the demo again")
        if plan.get("version") != PLAN_VERSION:
            raise ValueError("Execution rules changed; prepare the demo again")
        source = json.loads((folder / "source.json").read_text())
        setup = _read_settings()
        profile, _ = _profiles(setup, require_teleop=False)
        if _plan_setup(setup.model_dump(mode="json")) != _plan_setup(source["setup"]) or _plan_inputs(
            profile
        ) != _plan_inputs(source["profile"]):
            raise ValueError("Setup changed; prepare the demo again")
        if not request.simulate and not profile.get("rest_position"):
            raise ValueError("Save a rest position in the robot profile before running a demo")
        entry = source["entry"]
        dataset = _open_demo(entry)
        document, _ = load_document(dataset, entry["episode"])
        if document.model_dump(mode="json") != plan["document"]:
            raise ValueError("Demo changed; prepare it again")
        if setup.camera not in _calibrated_cameras(profile, expected_geometry=plan["robot_geometry"]):
            raise ValueError("Selected camera is not calibrated")
        camera = profile["cameras"][setup.camera]
        if camera["type"] != "intelrealsense":
            raise ValueError("The shared live worker currently requires RealSense")
        return (
            flash_tracking.TrackingStart(
                serial=str(camera["serial_number_or_name"]),
                width=camera["width"],
                height=camera["height"],
                fps=camera.get("fps", DEMO_FPS),
                pipeline_settings=plan["settings"],
                depth_source=plan["depth_source"],
                depth_processing=setup.active_depth_filters,
                tracking_method=plan.get("tracking_method", "surface"),
                rgbd_assistance=plan.get("rgbd_assistance", True),
                mose3_pose_mode=pose_mode_from_options(plan),
                mose3_gpu_acceleration=setup.mose3_gpu_acceleration,
                optical_flow=setup.optical_flow,
                **plan.get("tracking_options", {}),
            ),
            {
                "demo_execution": {
                    "plan_directory": str(folder),
                    "robot": profile,
                    # The profile's name of the tracked camera; the run records the profile's other cameras.
                    "camera": setup.camera,
                    "simulate": request.simulate,
                    "queue_actions": request.queue_actions or setup.queue_actions,
                    "smoothing": request.closed_loop and request.smoothing,
                },
                "initial_selection": {"id": "editor-demo", "action": "select", "prompt": "demo objects"},
            },
            source,
        )

    try:
        camera, extra, source = await asyncio.get_running_loop().run_in_executor(_io, prepare)
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
    # Stop only the editor's own camera preview. An unrelated Run is rejected
    # by start_worker instead of being stolen by this page.
    warm_process = (
        _preview_process
        if camera.tracking_method == "mose3"
        and _preview_process is run._active_process
        and _preview_process is not None
        and _preview_process.returncode is None
        and run._active_command == flash_tracking.LIVE_COMMAND
        else None
    )
    if warm_process is None:
        await stop_preview()
    else:
        active = run._active_config or {}
        fields = (
            "serial",
            "width",
            "height",
            "fps",
            "tracking_method",
            "mose3_pose_mode",
            "mose3_window_images",
            "mose3_gpu_acceleration",
            "retain_visible_frame",
            "depth_processing",
            "optical_flow",
            "pipeline_settings",
        )
        expected = camera.model_dump()
        if any(active.get(key) != expected[key] for key in fields):
            raise HTTPException(
                409, "Camera settings changed. Restart the preview with the selected settings."
            )
        if camera.mose3_pose_mode == "rgbd" and active.get("depth_source") != camera.depth_source:
            raise HTTPException(
                409, "Depth model changed. Restart the preview with the selected depth model."
            )
    destination = EDITOR_DIR / "rollouts" / identity

    def snapshot():
        import shutil

        if warm_process is not None:
            # A second tab or a click racing a preview update must never queue
            # a robot start behind a long recording job.
            state_path = flash_tracking._directory / "state.json"
            if state_path.exists() and json.loads(state_path.read_text()).get("status") in {
                "loading_models",
                "waiting_for_frame",
            }:
                raise HTTPException(409, "Demo preview is still preparing. Apply when tracking starts.")
        folder = Path(prepared_directory)
        atomic_json(
            destination / "run.json",
            {
                "schema_version": 1,
                "pipeline_version": MOSE3_PIPELINE_VERSION
                if camera.tracking_method == "mose3"
                else PIPELINE_VERSION,
                "id": identity,
                "name": source["entry"]["name"],
                "demo_id": source["entry"]["id"],
                "created_at": time.time(),
                "state": "running",
                "outcome": "unknown",
                "warm_camera": warm_process is not None,
                "closed_loop": request.closed_loop,
                "smoothing": extra["demo_execution"]["smoothing"],
                "queue_actions": extra["demo_execution"]["queue_actions"],
                "mode": "simulation" if request.simulate else "robot",
            },
        )
        for name in ("plan.json", "source.json"):
            shutil.copyfile(folder / name, destination / name)
        if (folder / "references").exists():
            shutil.copytree(
                folder / "references",
                destination / "references",
                copy_function=_snapshot_reference,
                ignore=shutil.ignore_patterns("*.tmp.npz"),
            )
        if (folder / "reference.npz").exists():
            shutil.copyfile(folder / "reference.npz", destination / "reference.npz")

    prepared_directory = extra["demo_execution"]["plan_directory"]
    extra["demo_execution"]["plan_directory"] = str(destination)
    try:
        await asyncio.get_running_loop().run_in_executor(_io, snapshot)
        if client is not None and await client.is_disconnected():
            raise HTTPException(409, "Apply cancelled because the editor disconnected")
        if warm_process is not None:
            await _apply_warm_demo(
                warm_process, camera, extra, prepared_directory, destination, source, client
            )
            _preview_process = _execution_process = warm_process
            _execution_directory = destination
            return {
                "pid": warm_process.pid,
                "mode": "simulation" if request.simulate else "robot",
                "rollout": identity,
                "warm_camera": True,
            }
        await flash_tracking.start_worker(
            camera,
            module="lerobot.policies.flash.demo_live_worker",
            extra=extra,
            output_directory=destination,
            command=flash_tracking.DEMO_RUN_COMMAND,
        )
    except BaseException as exc:
        from lerobot.policies.flash.rollout_recording import finish_run

        await asyncio.get_running_loop().run_in_executor(
            _io, partial(finish_run, destination, state="failed", reason=str(exc))
        )
        raise
    _preview_process = _execution_process = run._active_process
    _execution_directory = flash_tracking._directory
    return {
        "pid": _execution_process.pid,
        "mode": "simulation" if request.simulate else "robot",
        "rollout": identity,
    }


async def _apply_warm_demo(process, camera, extra, prepared_directory, destination, source, client):
    """Reuse the inspected worker; only the explicit final command enables motors."""
    from . import flash_tracking

    worker = flash_tracking._directory

    def read_state():
        path = worker / "state.json"
        return json.loads(path.read_text()) if path.exists() else {}

    async def check_pending():
        if client is not None and await client.is_disconnected():
            raise HTTPException(409, "Apply cancelled because the editor disconnected")
        if time.monotonic() >= deadline:
            raise HTTPException(409, "Objects are not ready. Inspect the stage preview before applying.")
        if (
            process is not run._active_process
            or process.returncode is not None
            or run._active_command != flash_tracking.LIVE_COMMAND
        ):
            raise HTTPException(409, "The camera stopped or another operation started")

    # Even an already-ready preview can describe a previous scene. Ask for an
    # independent match and wait for the acknowledgement for this rollout only.
    command_id = "apply-prepare-" + destination.name

    def selection():
        plan = json.loads((Path(prepared_directory) / "plan.json").read_text())
        stage = plan["stages"][0]
        return {
            "id": command_id,
            "action": "demo_preview",
            "prepare_for": destination.name,
            "plan_directory": prepared_directory,
            "bundle": str(Path(prepared_directory) / stage["bundle"]),
            "prompt": stage["context"]["stage"]["name"],
            "context": {
                **stage["context"],
                "demo_id": source["entry"]["id"],
                "request_id": command_id,
            },
        }

    command = await asyncio.get_running_loop().run_in_executor(_io, selection)
    # Start the worker timeout after compiling and copying the plan.
    deadline = time.monotonic() + _WARM_APPLY_TIMEOUT_S
    await check_pending()
    process.stdin.write((json.dumps(command) + "\n").encode())
    await process.stdin.drain()
    while True:
        await check_pending()
        state = await asyncio.get_running_loop().run_in_executor(_io, read_state)
        if state.get("status") == "error" and state.get("command_id") == command_id:
            raise HTTPException(409, state.get("message") or "Preview preparation failed")
        warm = state.get("warm_demo") or {}
        if (
            warm.get("plan_directory") == prepared_directory
            and warm.get("prepared_for") == destination.name
            and warm.get("ready")
        ):
            break
        await asyncio.sleep(0.1)
    config = {
        **camera.model_dump(),
        **extra,
        "history_directory": str(destination / "camera"),
        "pipeline_version": MOSE3_PIPELINE_VERSION,
        "warm_camera": True,
    }

    def snapshot():
        import os

        atomic_json(destination / "config.json", config)
        atomic_json(destination / "execution.json", {"state": "starting", "warm_camera": True})
        if (worker / "output.log").exists():
            os.link(worker / "output.log", destination / "output.log")
        if (worker / "config.json").exists():
            worker_config = json.loads((worker / "config.json").read_text())
            stream_path = Path(worker_config["history_directory"]) / "camera_streams.json"
            if stream_path.exists():
                atomic_json(destination / "camera_streams.json", json.loads(stream_path.read_text()))

    await asyncio.get_running_loop().run_in_executor(_io, snapshot)
    command = {
        "id": destination.name,
        "action": "apply_demo",
        "directory": str(destination),
        "setup": {**extra["demo_execution"], "prepared_directory": prepared_directory},
    }
    async with run._launch_lock:
        await check_pending()
        process.stdin.write((json.dumps(command) + "\n").encode())
        await process.stdin.drain()
        run._active_command = flash_tracking.DEMO_RUN_COMMAND


@router.get("/execution")
async def execution():
    def read():
        if _execution_process is None:
            return {"running": False}
        path = _execution_directory / "execution.json"
        value = json.loads(path.read_text()) if path.exists() else {"state": "starting"}
        manifest_path = _execution_directory / "run.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        warm = manifest.get("warm_camera", False)
        if (
            _execution_process.returncode not in (None, 0)
            and value.get("state") != "failed"
            and (not warm or manifest.get("state") == "running")
        ):
            value.update(
                state="failed", reason="Robot operation exited unexpectedly. See Output for details."
            )
            atomic_json(path, value)
            if manifest.get("state") == "running":
                from lerobot.policies.flash.rollout_recording import finish_run

                finish_run(_execution_directory, state="failed", reason=value["reason"])
                manifest["state"] = "failed"
        running = _execution_process.returncode is None and (not warm or manifest.get("state") == "running")
        if (
            warm
            and not running
            and _execution_process is run._active_process
            and _execution_process.returncode is None
        ):
            from .flash_tracking import LIVE_COMMAND

            run._active_command = LIVE_COMMAND
        return {
            **value,
            "warm_camera": warm,
            "mode": value.get("mode", manifest.get("mode")),
            "running": running,
            "pid": _execution_process.pid,
            "returncode": _execution_process.returncode,
            "log_url": f"/api/run/flash/editor/execution/log?pid={_execution_process.pid}",
            # The rollout a demo run is recording; a rest move has none.
            "rollout": (
                _execution_directory.name if _execution_directory.parent == EDITOR_DIR / "rollouts" else None
            ),
        }

    return await asyncio.get_running_loop().run_in_executor(_io, read)

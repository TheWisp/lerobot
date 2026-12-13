"""FLASH editor metadata; recording and playback stay with the shared Run/Data APIs."""

import asyncio
import copy
import gzip
import json
import shutil
import struct
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Response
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
from lerobot.policies.flash.pipeline_version import PIPELINE_VERSION, is_current
from lerobot.policies.flash.tracking_graph import MoSE3PoseMode, pose_mode_from_options

from . import run

router = APIRouter(prefix="/api/run/flash/editor", tags=["flash-editor"])
_io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flash-editor")
_recording: dict | None = None
_record_process = None
_tracking_job = None
_preview_process = None
_record_tasks = set()
EDITOR_DIR = gui_config_dir() / "flash" / "editor"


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
    retain_visible_frame: bool = False
    pipeline_settings: dict = Field(default_factory=dict)
    depth_source: str = "sensor"
    queue_actions: int = Field(default=DEFAULT_QUEUE_ACTIONS, strict=True, ge=2)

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
        atomic_json(EDITOR_DIR / "settings.json", request.model_dump())
        return request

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
            serial=str(camera["serial_number_or_name"]),
            width=camera["width"],
            height=camera["height"],
            fps=camera.get("fps", DEMO_FPS),
            pipeline_settings=settings.pipeline_settings,
            tracking_method=settings.live_tracking_method,
            rgbd_assistance=settings.rgbd_assistance,
            mose3_pose_mode=settings.mose3_pose_mode,
            mose3_window_images=settings.mose3_window_images,
            retain_visible_frame=settings.retain_visible_frame,
            depth_source=settings.depth_source,
        )

    try:
        request = await asyncio.get_running_loop().run_in_executor(_io, prepare)
    except (KeyError, ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
    result = await start(request)
    _preview_process = run._active_process
    return result


@router.post("/preview/stop")
async def stop_preview():
    # A running demo is also shown as the preview; only its own Stop ends it, so
    # Record or Apply from another tab is refused instead of stopping the robot.
    if (
        _preview_process is not None
        and _preview_process is not _execution_process
        and run._active_process is _preview_process
        and _preview_process.returncode is None
    ):
        return await run.stop_process()
    return {"status": "stopped"}


def _calibrated_cameras(profile: dict) -> list[str]:
    from lerobot.robots.geometry import RobotGeometry

    fields = profile.get("fields", {})
    geometry = RobotGeometry.load(fields.get("geometry_path"), robot_id=fields.get("id"))
    if geometry is None:
        raise ValueError("This robot needs camera-to-base calibration. Set geometry_path in Robot Setup.")
    cameras = []
    for name, config in profile.get("cameras", {}).items():
        if name in geometry.to_dict()["cameras"]:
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

    global _recording, _record_process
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
    if "record_depth" in robot.get("fields", {}):
        robot["fields"]["record_depth"] = True
    request = request.model_copy(update={"robot": robot})
    if request.fps != DEMO_FPS:
        raise HTTPException(400, f"FLASH demos are recorded at {DEMO_FPS} fps")
    if len(request.repo_id.split("/")) != 2 or any(
        part in {"", ".", ".."} for part in request.repo_id.split("/")
    ):
        raise HTTPException(400, "Use a dataset name such as local/my-demo")
    root = Path(request.root).expanduser() if request.root else HF_LEROBOT_HOME / request.repo_id
    if await asyncio.get_running_loop().run_in_executor(_io, root.exists):
        raise HTTPException(409, "This dataset already exists. Choose a new dataset name for this demo.")
    try:
        await asyncio.get_running_loop().run_in_executor(_io, _calibrated_cameras, request.robot)
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
    request = request.model_copy(
        update={
            "root": str(root),
            "num_episodes": 1,
            "reset_time_s": 0,
        }
    )
    launched = await run.start_record(request)
    _record_process = run._active_process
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
    return {**launched, **_recording}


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


def _tracking_result(dataset, episode, document, setup):
    """Read local artifacts only. Starting a rebuild is always a POST."""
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
        run._ensure_no_active_process()

        def prepare():
            from lerobot.policies.flash.demo_tracking import DemoFrames

            frames = DemoFrames(dataset, request.episode, document)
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
            return destination

        try:
            destination = await asyncio.get_running_loop().run_in_executor(_io, prepare)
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
            setup.depth_source,
        ]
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
            packet = destination / "frames" / f"{frame:06d}.json"
            if packet.exists():
                status["frame_result"] = json.loads(packet.read_text())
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
            return document, processed
        if not tracked:
            return Response(json.dumps([None] * count), media_type="application/json")
        rows = []
        for frame in range(start, start + count):
            path = destination / "frames" / f"{frame:06d}.json"
            result = json.loads(path.read_text()) if path.exists() else None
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
        document, packets = result
        missing = [frame for frame in range(start, start + count) if frame not in packets]
        if missing:
            from . import datasets

            # Off the editor's one-worker pool: a chunk of depth must not queue its other requests.
            packets |= await loop.run_in_executor(
                datasets._decode_pool(), _recorded_depth_packets, dataset, episode, document.camera, missing
            )
    except (OSError, KeyError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc

    def join():  # megabytes of depth per chunk: copied off the event loop
        return b"".join(
            struct.pack("<I", len(packets[frame])) + packets[frame] for frame in range(start, start + count)
        )

    return Response(await loop.run_in_executor(_io, join), media_type="application/octet-stream")


def _recorded_depth_packets(dataset, episode: int, camera: str, frames: list[int]) -> dict[int, bytes]:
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
        metadata = json.dumps({**header, "frame": frame}, separators=(",", ":")).encode()
        packet = struct.pack("<I", len(metadata)) + metadata + depth[frame - low].tobytes()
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


def _plan_setup(settings: dict) -> dict:
    """Surface plans predate MoSE3. Only compare settings that affect their execution."""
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


class ApplyDemo(BaseModel):
    plan: str = Field(pattern=r"^[0-9a-f]{32}$")
    simulate: bool = True


_execution_process = None
_execution_directory = None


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
        # An idle camera preview may be released, but a demo retains motor
        # ownership until its process exits, including after path completion.
        if _preview_process is not _execution_process:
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
async def run_demo(request: PrepareDemo):
    """One user action; preparation and validation still precede robot launch."""
    prepared = await prepare_demo(request)
    return await apply_demo(ApplyDemo(plan=prepared["plan"], simulate=False))


def _rollout_directory(identity):
    import re

    if not re.fullmatch(r"rollout-[0-9a-f]{32}", identity):
        raise HTTPException(404, "Unknown rollout")
    directory = EDITOR_DIR / "rollouts" / identity
    if not (directory / "run.json").is_file():
        raise HTTPException(404, "Rollout is unavailable")
    return directory


@router.get("/rollouts")
async def rollouts():
    def read():
        rows = []
        for path in (EDITOR_DIR / "rollouts").glob("rollout-*/run.json"):
            value = json.loads(path.read_text())
            if value["state"] == "running" and not (
                _execution_directory == path.parent
                and _execution_process is not None
                and _execution_process.returncode is None
            ):
                value["state"] = "interrupted"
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


@router.post("/prepare")
async def prepare_demo(request: PrepareDemo):
    """Pin an edited episode, calibrated robot and shared tracker inputs."""

    def prepare():
        import shutil

        from lerobot.policies.flash.demo_execution import compile_demo

        from .robot import _make_robot_from_profile

        setup = _read_settings()
        if setup.live_tracking_method == "mose3":
            raise ValueError("MoSE3 execution requires a prepared demo; use surface tracking for Apply")
        profile, _ = _profiles(setup, require_teleop=False)
        if setup.camera not in _calibrated_cameras(profile):
            raise ValueError("Choose a calibrated camera in Settings")
        entries = _read_library()["demos"]
        entry = next((item for item in entries if item["id"] == request.id), None)
        if entry is None:
            raise ValueError("Choose a saved demo")
        dataset = _open_demo(entry)
        document, _ = load_document(dataset, entry["episode"])
        folder = document_path(dataset, entry["episode"]).with_suffix("")
        if not (folder / "latest.json").exists():
            raise ValueError("Track objects in this demo before applying it")
        latest = json.loads((folder / "latest.json").read_text())["directory"]
        tracking_folder = folder / latest
        if tracking_folder.parent != folder:
            raise ValueError("Invalid tracking output directory")
        robot = _make_robot_from_profile(profile)  # No connect, no camera construction.
        plan = compile_demo(dataset, entry["episode"], document, tracking_folder, robot, setup.camera)
        if setup.depth_source != plan["depth_source"] or not same_settings(
            plan["settings"], setup.model_dump(mode="json")["pipeline_settings"]
        ):
            raise ValueError(
                "Setup changed since tracking. Track the demo with this setup before applying it."
            )
        identity = uuid.uuid4().hex
        destination = EDITOR_DIR / "plans" / identity
        atomic_json(destination / "plan.json", plan)
        atomic_json(
            destination / "source.json", {"entry": entry, "profile": profile, "setup": setup.model_dump()}
        )
        shutil.copyfile(tracking_folder / "reference.npz", destination / "reference.npz")
        return {
            "plan": identity,
            "name": document.name,
            "keyframes": [
                {
                    "frame": k["frame"],
                    "reference": k["reference"],
                    "reference_frame": k["reference_frame"],
                    "gripper": k["gripper"],
                }
                for k in plan["keyframes"]
            ],
            "robot": setup.robot,
            "fps": dataset.fps,
            "objects": {obj.id: obj.name for obj in document.objects},
        }

    try:
        return await asyncio.get_running_loop().run_in_executor(_io, prepare)
    except (ValueError, KeyError, OSError, NotImplementedError, ImportError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/apply")
async def apply_demo(request: ApplyDemo):
    """Test and robot runs use the same controller, tracker and camera owner."""
    from . import flash_tracking

    global _preview_process, _execution_process, _execution_directory

    def prepare():
        from lerobot.policies.flash.demo_execution import PLAN_VERSION

        folder = EDITOR_DIR / "plans" / request.plan
        plan = json.loads((folder / "plan.json").read_text())
        if not is_current(plan):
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
        if setup.camera not in _calibrated_cameras(profile):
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
            ),
            {
                "demo_execution": {
                    "plan_directory": str(folder),
                    "robot": profile,
                    # The profile's name of the tracked camera; the run records the profile's other cameras.
                    "camera": setup.camera,
                    "simulate": request.simulate,
                    "queue_actions": setup.queue_actions,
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
    await stop_preview()
    identity = "rollout-" + uuid.uuid4().hex
    destination = EDITOR_DIR / "rollouts" / identity

    def snapshot():
        import shutil

        folder = Path(extra["demo_execution"]["plan_directory"])
        atomic_json(
            destination / "run.json",
            {
                "schema_version": 1,
                "pipeline_version": PIPELINE_VERSION,
                "id": identity,
                "name": source["entry"]["name"],
                "demo_id": source["entry"]["id"],
                "created_at": time.time(),
                "state": "running",
                "outcome": "unknown",
                "mode": "simulation" if request.simulate else "robot",
            },
        )
        for name in ("plan.json", "source.json", "reference.npz"):
            shutil.copyfile(folder / name, destination / name)

    await asyncio.get_running_loop().run_in_executor(_io, snapshot)
    extra["demo_execution"]["plan_directory"] = str(destination)
    try:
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


@router.get("/execution")
async def execution():
    def read():
        if _execution_process is None:
            return {"running": False}
        path = _execution_directory / "execution.json"
        value = json.loads(path.read_text()) if path.exists() else {"state": "starting"}
        if _execution_process.returncode not in (None, 0) and value.get("state") != "failed":
            value.update(
                state="failed", reason="Robot operation exited unexpectedly. See Output for details."
            )
        return {
            **value,
            "running": _execution_process.returncode is None,
            "pid": _execution_process.pid,
            "returncode": _execution_process.returncode,
            "log_url": f"/api/run/flash/editor/execution/log?pid={_execution_process.pid}",
            # The rollout a demo run is recording; a rest move has none.
            "rollout": (
                _execution_directory.name if _execution_directory.parent == EDITOR_DIR / "rollouts" else None
            ),
        }

    return await asyncio.get_running_loop().run_in_executor(_io, read)

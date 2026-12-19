"""Camera Calibration in Robot Setup: one session process that owns the robot and the fixed camera."""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel

from lerobot.gui.config_paths import gui_config_dir

from . import run

router = APIRouter(prefix="/api/robot/calibration", tags=["camera-calibration"])
_io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera-calibration")
SESSIONS_DIR = gui_config_dir() / "camera_calibration" / "sessions"
SETTINGS_FILE = gui_config_dir() / "camera_calibration.json"
COMMAND = "camera_calibration"

_process = None
_directory: Path | None = None


class StartRequest(BaseModel):
    profile: str
    camera: str


def _camera_identity(camera: dict) -> dict:
    """The fields a saved camera pose is matched on: type, serial and pixel rotation."""
    identity = {"type": camera["type"], "rotation": camera.get("rotation", 0)}
    for key in ("serial_number", "serial_number_or_name"):
        if camera.get(key) not in (None, ""):
            identity[key] = camera[key]
    return identity


def _settings() -> dict:
    try:
        return json.loads(SETTINGS_FILE.read_text())
    except (OSError, ValueError):
        return {}


def _running() -> bool:
    return _process is not None and _process.returncode is None and run._active_process is _process


@router.post("/start")
async def start(request: StartRequest) -> dict:
    global _process, _directory
    from lerobot.policies.flash.demo_document import atomic_json
    from lerobot.policies.flash.live_camera import worker_fields

    from .robot import ROBOT_PROFILES_DIR, _read_profile, release_preview_cameras

    def prepare() -> Path:
        profile = _read_profile(ROBOT_PROFILES_DIR, request.profile)
        camera = (profile.get("cameras") or {}).get(request.camera)
        if camera is None:
            raise ValueError(f"Profile {request.profile!r} has no camera {request.camera!r}")
        directory = SESSIONS_DIR / uuid.uuid4().hex
        atomic_json(
            directory / "config.json",
            {
                "robot": profile,
                "profile": request.profile,
                "camera": request.camera,
                "camera_fields": worker_fields(camera, 15),
                "camera_identity": _camera_identity(camera),
                "settings": _settings(),
            },
        )
        return directory

    async with run._launch_lock:
        run._ensure_no_active_process()
        try:
            directory = await asyncio.get_running_loop().run_in_executor(_io, prepare)
        except (OSError, KeyError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        await asyncio.get_running_loop().run_in_executor(_io, release_preview_cameras)
        await run._launch_subprocess(
            [sys.executable, "-u", "-m", "lerobot.robots.arm_calibration.worker", str(directory)],
            command=COMMAND,
            config={},
            output_log=directory / "output.log",
        )
        _process = run._active_process
        _directory = directory
    return {"pid": _process.pid}


@router.post("/command")
async def command(body: dict) -> dict:
    if not _running() or "cmd" not in body:
        raise HTTPException(409, "No calibration session is running")
    _process.stdin.write((json.dumps(body) + "\n").encode())
    await _process.stdin.drain()
    return {"ok": True}


@router.post("/stop")
async def stop() -> dict:
    async with run._launch_lock:
        if _running():
            return await run.stop_process()
    return {"ok": True}


@router.get("/state")
async def state() -> dict:
    if _directory is None:
        return {"running": False}

    def read() -> dict:
        path = _directory / "state.json"
        data = json.loads(path.read_text()) if path.exists() else {"phase": "starting"}
        log = _directory / "output.log"
        if not _running() and log.exists():
            data["output"] = log.read_text(errors="replace")[-4000:]
        return data

    data = await asyncio.get_running_loop().run_in_executor(_io, read)
    return data | {"running": _running(), "pid": _process.pid if _process else None}


@router.get("/frame.jpg")
async def frame() -> Response:
    if _directory is None or not (_directory / "frame.jpg").exists():
        raise HTTPException(404, "No camera image yet")
    data = await asyncio.get_running_loop().run_in_executor(_io, (_directory / "frame.jpg").read_bytes)
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/tags.pdf")
async def tags_pdf(count: int = 8, size_mm: float = 40.0, dictionary: str = "DICT_4X4_50") -> Response:
    from lerobot.robots.arm_calibration.tags import tag_sheet_pdf

    try:
        data = await asyncio.get_running_loop().run_in_executor(
            _io, lambda: tag_sheet_pdf(dictionary, size_mm, count)
        )
    except (AssertionError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return Response(
        data, media_type="application/pdf", headers={"Content-Disposition": 'inline; filename="tags.pdf"'}
    )


@router.get("/status")
async def status(profile: str, camera: str | None = None) -> dict:
    """Each arm's calibration, read from disk without connecting the robot."""
    from lerobot.robots.arm_calibration.arms import declared_arms
    from lerobot.robots.arm_calibration.store import is_stale, load_arm_file

    from .robot import ROBOT_PROFILES_DIR, _make_robot_from_profile, _read_profile

    def read() -> dict:
        data = _read_profile(ROBOT_PROFILES_DIR, profile)
        identity = (
            _camera_identity(data["cameras"][camera]) if camera in (data.get("cameras") or {}) else None
        )
        arms = []
        for arm in declared_arms(_make_robot_from_profile(data)):
            entry = {"name": arm.name, "status": "not calibrated"}
            if arm.calibration_file.exists():
                saved = load_arm_file(arm.calibration_file)
                camera_entry = next(
                    (c for c in saved.get("cameras", []) if c.get("identity") == identity), None
                )
                if is_stale(saved, arm.motor_calibration):
                    entry["status"] = "stale"
                elif camera_entry is None:
                    entry["status"] = "not calibrated for this camera"
                else:
                    entry |= {
                        "status": "calibrated",
                        "saved_at": camera_entry.get("saved_at"),
                        "revisit": camera_entry.get("revisit"),
                    }
            arms.append(entry)
        return {"arms": arms}

    try:
        return await asyncio.get_running_loop().run_in_executor(_io, read)
    except (OSError, KeyError, ValueError, NotImplementedError) as exc:
        raise HTTPException(400, str(exc)) from exc


def _viz_spec():
    from lerobot.gui.urdf_viz import resolve_robot

    if _directory is None:
        return None, {}
    path = _directory / "state.json"
    joints = json.loads(path.read_text()).get("joints", {}) if path.exists() else {}
    return (resolve_robot(joints.keys()) if joints else None), joints


@router.get("/urdf-viz/meta")
async def urdf_viz_meta() -> dict:
    spec, _ = await asyncio.get_running_loop().run_in_executor(_io, _viz_spec)
    if spec is None:
        return {"available": False}
    return {
        "available": True,
        "name": spec.name,
        "urdf": f"/urdf-assets/{spec.urdf_url_path}",
        "urdf_right": f"/urdf-assets/{spec.urdf_url_path_right}" if spec.urdf_url_path_right else None,
        "base_offsets": spec.base_offsets,
        "bimanual": len(spec.arms) == 2,
        "sources": ["state"],
        "ee_link": spec.ee_link,
    }


@router.get("/urdf-viz")
async def urdf_viz(source: str = "state", horizon: int = 1) -> dict:
    from lerobot.gui.urdf_viz import compute_joint_angles

    spec, joints = await asyncio.get_running_loop().run_in_executor(_io, _viz_spec)
    if spec is None:
        return {"available": False, "arms": []}
    angles = compute_joint_angles(spec, joints)
    return {
        "available": True,
        "arms": [
            {"prefix": a.obs_prefix, "frames": [{"joints": angles.get(a.obs_prefix, {})}]} for a in spec.arms
        ],
    }

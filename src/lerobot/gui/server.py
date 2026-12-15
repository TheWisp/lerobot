# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""FastAPI server for the LeRobot Dataset GUI."""

from __future__ import annotations

import argparse
import contextlib
import logging
import logging.config
import os
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from lerobot.gui.api import (
    ai_setup,
    bridge,
    bug_reports,
    camera_calibration,
    chunk_playback,
    datasets,
    edits,
    flash_editor,
    flash_experiments,
    flash_jaws,
    flash_tracking,
    live_video,
    models,
    notes,
    overlays,
    playback,
    process,
    robot,
    run,
    training,
)
from lerobot.gui.frame_cache import FrameCache
from lerobot.gui.state import AppState

logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="LeRobot Dataset GUI",
    description="Web-based visualization and editing tool for LeRobot datasets",
    version="0.1.0",
)

# Global app state (initialized on startup)
_app_state: AppState | None = None


def parse_cache_size(size_str: str) -> int:
    """Parse cache size string like '500MB' or '1GB' to bytes."""
    size_str = size_str.strip().upper()
    # Check longer suffixes first to avoid "MB" matching "B"
    multipliers = [
        ("GB", 1024 * 1024 * 1024),
        ("MB", 1024 * 1024),
        ("KB", 1024),
        ("B", 1),
    ]
    for suffix, mult in multipliers:
        if size_str.endswith(suffix):
            return int(float(size_str[: -len(suffix)]) * mult)
    return int(size_str)


@app.on_event("startup")
async def startup_event():
    """Initialize app state on startup."""
    global _app_state
    # Default cache size, can be overridden via CLI
    cache_size = getattr(app.state, "cache_size", 1_000_000_000)
    _app_state = AppState(frame_cache=FrameCache(max_bytes=cache_size))
    # Everything below is what makes the server able to serve, so watching for
    # crashed training runs must not be able to stop it starting.
    try:
        if (recovery := training.get_recovery()) is not None:
            recovery.start()
    except Exception:
        logger.exception("startup: training recovery monitor failed to start")
    datasets.ensure_executors()  # a second start in one process finds the pools the last shutdown closed
    datasets.set_app_state(_app_state)
    playback.set_app_state(_app_state)
    chunk_playback.set_app_state(_app_state)
    edits.set_app_state(_app_state)
    robot.set_app_state(_app_state)
    run.set_app_state(_app_state)
    models.set_app_state(_app_state)
    overlays.set_app_state(_app_state)
    process.set_app_state(_app_state)
    bug_reports.set_app_state(_app_state)
    logger.info(f"Initialized frame cache with {cache_size / 1_000_000:.0f} MB budget")
    # Sweep stale obs-stream shared-memory segments left by a previously-
    # crashed teleop/record subprocess. Without this, the GUI's reader
    # auto-attaches to the leftover segments and serves frozen data,
    # making it look like teleop is running when it isn't.
    #
    # respect_liveness: /dev/shm is the whole host's, and startup is only a
    # writer-quiescent boundary if nothing else is running -- which is false for
    # a teleop started outside the GUI, and false for every other test worker
    # when the suite starts servers of its own. A segment written in the last
    # couple of seconds belongs to a live writer, and taking it away freezes
    # that writer's readers. An orphan has no recent write and is still swept,
    # one start later if need be. Same reasoning as the pre-launch guard in
    # `api/run.py`.
    from lerobot.robots.obs_stream import cleanup_stale_streams

    n = cleanup_stale_streams(respect_liveness=True)
    if n:
        logger.info("Swept %d stale obs-stream shm segment(s) from a previous run", n)
    # Same class of leftover for the overlay worker's segments: its fixed-name status
    # segment frozen at "active" makes the next spawned worker report loaded while it
    # is still warming (badge "active", zero overlays).
    from lerobot.overlays.overlay_ipc import unlink_stale_segments

    n = unlink_stale_segments()
    if n:
        logger.info("Swept %d stale overlay shm segment(s) from a previous run", n)

    # Policy registry health probe: import every registered policy's modeling
    # module in a background thread; warn for any that fail. Surfaces
    # "env missing deps for policy X" at startup instead of mid-run (e.g.
    # 4 hours later when the user clicks "Test on robot"). Backgrounded
    # because cold-importing 18 policy modules — each pulling transformers /
    # diffusers / etc. — takes several seconds; the GUI mustn't block on it.
    import threading

    from lerobot.policies.factory import log_policy_registry_health

    threading.Thread(
        target=log_policy_registry_health,
        args=("GUI server's lerobot environment",),
        daemon=True,
        name="policy-health-probe",
    ).start()

    # If _mount_mcp() attached an MCP instance, enter its session-manager's
    # async context here. Starlette doesn't forward lifespan events to apps
    # mounted via app.mount(), so the streamable-http transport's task group
    # wouldn't initialize otherwise (and requests would 500 with
    # "Task group is not initialized"). Wrapped in try/except so a
    # transient MCP init failure (port conflict, token-store IO error)
    # doesn't skip the rest of startup — orphan PID sweep below must
    # still run regardless.
    mcp_instance = getattr(app.state, "mcp_instance", None)
    if mcp_instance is not None:
        try:
            mcp_ctx = mcp_instance.session_manager.run()
            await mcp_ctx.__aenter__()
            app.state.mcp_session_ctx = mcp_ctx
            logger.info("MCP session manager started")
        except Exception:  # noqa: BLE001 — broad on purpose; this is best-effort
            logger.warning("MCP session manager failed to start; /mcp requests will 500", exc_info=True)
            app.state.mcp_session_ctx = None

    # Sweep Hub-transfer PID files left by workers that outlived the prior
    # server process. Marks their HubJobState entries as failed (so the
    # tray's "recently-failed" cards surface them with a Retry button) and
    # cleans up the stale PID files. Idempotent on a clean server.
    datasets._sweep_orphan_pid_files()
    # Staging files abandoned by a hard-killed writer. Unique temp names
    # mean these accumulate instead of being overwritten by the next write.
    datasets._sweep_orphan_temp_files()
    # Bound the transfer-outcome history here rather than on every append:
    # trimming it is a read-modify-write, and doing that while a worker may
    # be appending would drop the record it is trimming. Startup is the one
    # moment nothing of ours is mid-transfer.
    from lerobot.gui.hub_history import prune as _prune_history

    dropped = _prune_history()
    if dropped:
        logger.info("Trimmed %d old transfer-history entries", dropped)


async def _terminate_active_process(*, sigint_grace_s: float = 5.0) -> bool:
    """Kill the active teleop/record subprocess, if any.

    Returns True if a subprocess was found and terminated (or was already
    dead), False if there was no subprocess to begin with. Bounded: this
    function will always return within roughly ``sigint_grace_s`` seconds
    even if the subprocess ignores SIGINT.

    Extracted from the shutdown hook so it can be unit-tested with a
    mocked subprocess. A reference to ``_active_process`` is fetched
    lazily here (not via top-level import) so we always see the current
    value of the module global rather than a stale snapshot.
    """
    import asyncio
    import signal

    from lerobot.gui.api import run as run_module

    proc = run_module._active_process
    if proc is None or proc.returncode is not None:
        return False

    # Only stop a run this server launched. `_active_process` is a module
    # global, so when several servers share one interpreter — which the test
    # suite does, booting GUI servers in threads — this hook can find a
    # subprocess belonging to somebody else's event loop. It cannot be awaited
    # from here, and signalling it kills a process this server never started.
    # In production there is one server and one loop, so this never fires.
    loop = run_module._active_loop
    if loop is not None and loop is not asyncio.get_running_loop():
        logger.warning(
            "Not stopping PID %s: it was launched on a different event loop, so it is not ours",
            proc.pid,
        )
        return False

    # SIGINT first so the subprocess gets a chance to run its
    # disconnect() cleanup (which includes ObservationStream.cleanup()
    # that unlinks the shm). Fall back to SIGKILL after the grace
    # period. We intentionally do NOT await proc.wait() after kill():
    # the original code didn't either, and uvicorn's shutdown hook is
    # sensitive to long awaits (one stuck wait can wedge the whole
    # event loop and the user's Ctrl+C is silently ignored). The OS
    # reaps zombies when the parent (us) exits, and the defensive
    # cleanup_stale_streams() below catches any leaked shm anyway.
    proc.send_signal(signal.SIGINT)
    try:
        await asyncio.wait_for(proc.wait(), timeout=sigint_grace_s)
    except TimeoutError:
        # Only a timeout means "it is ignoring SIGINT". Escalating on any other
        # exception turns an error we do not understand into an immediate,
        # unsurvivable SIGKILL — see the comment above on why that is the one
        # outcome worth avoiding here. It is not hypothetical: awaiting a
        # process created on a different event loop raises at once rather than
        # after the grace period, so the child got SIGINT and SIGKILL a
        # millisecond apart and died mid-traceback (issue #128).
        with contextlib.suppress(Exception):
            proc.kill()
    except Exception:
        logger.exception(
            "Could not wait for PID %s after SIGINT; leaving it alone rather than "
            "killing a process that may be mid-save",
            proc.pid,
        )
    return True


@app.on_event("shutdown")
async def shutdown_event():
    """Clean up subprocesses + their shared memory on server shutdown.

    Each step is best-effort: a failure in one step MUST NOT block the
    others, or a single misbehaving cleanup callback would silently leak
    every later resource. Failures are logged with exc_info so the cause
    isn't lost. Tracked partially in gui/TODO.md's "Foolproof shutdown-
    cleanup registry" entry — this is the safety-net version pending
    the registry pattern.
    """
    import asyncio

    # First, so a recovery tick cannot launch a replacement run into a server
    # that is tearing down -- and wrapped like every step below it, because
    # the shared-memory sweep at the end is what leaks if this throws.
    try:
        if (recovery := training.get_recovery()) is not None:
            recovery.close()
    except Exception:
        logger.exception("shutdown: training recovery monitor close failed")
    from lerobot.gui.api.datasets import shutdown_decode_executor, shutdown_prefetch_executor
    from lerobot.gui.api.robot import cleanup_in_process_resources
    from lerobot.gui.api.run import _stop_debug_process
    from lerobot.robots.obs_stream import cleanup_stale_streams

    # Stop debug model process
    try:
        await _stop_debug_process()
    except Exception:
        logger.exception("shutdown: _stop_debug_process failed")
    # Stop live overlay standalone (no-op if none).
    try:
        from lerobot.gui.api.overlays import _stop_live

        await _stop_live()
    except Exception:
        logger.exception("shutdown: _stop_live failed")
    # Close live-video viewers and stop their pipeline, before the tap they
    # read from is swept below.
    try:
        from lerobot.gui.api.live_video import shutdown as shutdown_live_video

        await shutdown_live_video()
    except Exception:
        logger.exception("shutdown: live video shutdown failed")
    # Stop active teleop/record subprocess (no-op if none).
    try:
        await _terminate_active_process()
    except Exception:
        logger.exception("shutdown: _terminate_active_process failed")
    # Defensive sweep: even if the subprocess ran its own cleanup, also
    # unlink any segments it may have leaked (SIGKILL path, abort, etc.).
    # Safe at this point because the subprocess is no longer running.
    try:
        # Liveness-gated for the reason startup is: this process's own writer was
        # just killed, but the segments beside it may be someone else's and still
        # written. A just-killed writer's stamp is recent enough to defer its
        # orphan to the next startup sweep, which is the cheaper mistake.
        n = cleanup_stale_streams(respect_liveness=True)
        if n:
            logger.info("Swept %d stale obs-stream shm segment(s) on shutdown", n)
    except Exception:
        logger.exception("shutdown: cleanup_stale_streams failed")
    # Release in-process hardware: preview cameras the Robot tab opened,
    # plus any rest-position / safe-trajectory recording robot the user
    # started but never finished. Run in the default executor — the
    # underlying disconnect()s do blocking serial / V4L2 I/O.
    try:
        await asyncio.get_event_loop().run_in_executor(None, cleanup_in_process_resources)
    except Exception:
        logger.exception("shutdown: cleanup_in_process_resources failed")
    # Cancel any in-flight prefetch work + release the executor's worker
    # thread so uvicorn's shutdown doesn't race against a long-running
    # video-decode pass.
    try:
        shutdown_prefetch_executor()
    except Exception:
        logger.exception("shutdown: shutdown_prefetch_executor failed")
    try:
        shutdown_decode_executor()
    except Exception:
        logger.exception("shutdown: shutdown_decode_executor failed")
    # Exit the MCP session-manager context entered in startup_event.
    mcp_ctx = getattr(app.state, "mcp_session_ctx", None)
    if mcp_ctx is not None:
        try:
            await mcp_ctx.__aexit__(None, None, None)
        except Exception:
            logger.exception("shutdown: MCP session manager exit failed")
    # Send mDNS goodbye packet so clients don't keep a stale
    # lerobot.local entry cached after we stop.
    mdns_handle = getattr(app.state, "mdns_handle", None)
    if mdns_handle is not None:
        with contextlib.suppress(Exception):
            mdns_handle.unregister()


# Include API routers
app.include_router(datasets.router)
app.include_router(playback.router)
app.include_router(chunk_playback.router)
app.include_router(edits.router)
app.include_router(robot.router)
app.include_router(camera_calibration.router)
app.include_router(run.router)
app.include_router(flash_tracking.router)
app.include_router(flash_editor.router)
app.include_router(flash_experiments.router)
app.include_router(flash_jaws.router)
app.include_router(live_video.router)
app.include_router(models.router)
app.include_router(overlays.router)
app.include_router(process.router)
app.include_router(bug_reports.router)
app.include_router(ai_setup.router)
app.include_router(bridge.router)
app.include_router(training.router)
app.include_router(notes.router)

# Wire up the training orchestrator with the auto-detected workstation host.
# Safe at import time: HostRegistry.auto() probes nvidia-smi but tolerates
# its absence; on a GPU-less server the training endpoints just return an
# empty hosts list and the dropdown stays empty.
_training_orch = training.make_default_orchestrator()
training.init_state(orch=_training_orch, host_registry=_training_orch._hosts)  # noqa: SLF001


class _GuiStaticFiles(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        # Keep ETag/304 caching, but revalidate after a server/code update.
        # Apply to 304 responses too so a previously cached policy is replaced.
        response.headers["Cache-Control"] = "no-cache"
        return response


# Serve static files (CSS, JS)
_static_dir = Path(__file__).parent / "static"
app.mount("/static", _GuiStaticFiles(directory=_static_dir), name="static")

# Serve vendored robot descriptions (URDF + meshes) so the in-browser URDF
# viewer can fetch them same-origin. Every robots/*_description package is
# mounted under /urdf-assets/<name>/ — no robot is named here.
_robots_dir = Path(__file__).parent.parent / "robots"
for _desc_dir in sorted(_robots_dir.glob("*_description")):
    if _desc_dir.is_dir():
        app.mount(
            f"/urdf-assets/{_desc_dir.name}",
            StaticFiles(directory=_desc_dir),
            name=f"urdf-assets-{_desc_dir.name}",
        )


@app.get("/")
async def root():
    """Serve the HTML viewer."""
    return FileResponse(
        _static_dir / "index.html", media_type="text/html", headers={"Cache-Control": "no-cache"}
    )


def _mount_mcp(host: str, port: int) -> None:
    """Mount the LeRobot MCP HTTP transport under ``/mcp`` in this process.

    Single-process deployment: the GUI and the MCP server share an ASGI
    app, one port (the GUI's), one log, one lifecycle. Bearer-token auth
    is enforced inside the mounted MCP app (FastMCP's ``AuthSettings``);
    other GUI paths remain LAN-trust as before.

    Stdio mode and standalone HTTP (`lerobot-mcp serve --transport http`)
    are unchanged for clients that need them.
    """
    from lerobot.mcp.auth import TokenStore, default_token_store_path
    from lerobot.mcp.bridge_tools import configure_bridge
    from lerobot.mcp.server import build_server

    token_store_path = default_token_store_path()
    token_store = TokenStore(token_store_path)
    # streamable_http_path="/" so when this app is mounted under "/mcp",
    # the public URL is just <host>:<port>/mcp — not /mcp/mcp.
    mcp = build_server(
        token_store=token_store,
        host=host,
        port=port,
        streamable_http_path="/",
        # Edit-tier tools share the GUI's PendingEdit queue + dataset
        # registry — the AI proposes / applies via the same in-memory
        # state the GUI's UI is driving. Standalone ``lerobot-mcp serve``
        # has no AppState; edit-tier tools raise a descriptive error there.
        # Lambda (not value) because _mount_mcp runs in run_server BEFORE
        # the FastAPI startup_event allocates _app_state — capture the
        # module reference and resolve lazily.
        app_state=lambda: _app_state,
    )
    # Bridge tools (navigate_to / notify_user / ...) dispatch over HTTP to
    # /api/bridge/_dispatch on the SAME process. Loopback-gated, so safe.
    configure_bridge(f"http://127.0.0.1:{port}")
    app.mount("/mcp", mcp.streamable_http_app())
    # Stash so startup_event / shutdown_event can run the MCP session
    # manager's task group — Starlette does NOT forward lifespan events to
    # mounted sub-apps, so we have to enter/exit its context ourselves.
    app.state.mcp_instance = mcp
    logger.info("MCP HTTP transport mounted at /mcp (token store: %s)", token_store_path)


def run_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    cache_size: int = 1_000_000_000,
    ssl_certfile: str | None = None,
    ssl_keyfile: str | None = None,
):
    """Run the GUI server.

    A certificate makes the page a secure context away from localhost, which is
    what the Data tab's Low Bandwidth playback needs: the browser has a video
    decoder only there (docs/dataset_playback.md).
    """
    import uvicorn

    from lerobot.gui.mdns import advertise, detect_lan_ip

    app.state.cache_size = cache_size
    _mount_mcp(host=host, port=port)

    # Advertise on mDNS so phones / laptops on the same LAN can hit us
    # at http://lerobot.local:<port>/ without knowing the IP. The
    # advertise call returns None if we're loopback-only or zeroconf
    # isn't installed; in either case we still print the always-available
    # raw URL below.
    app.state.mdns_handle = advertise(host=host, port=port)

    # Startup banner: spell out every URL the user can reach us at, in
    # order of "nicest to type". Pre-uvicorn so it's not buried under
    # the uvicorn boot logs.
    lines = ["LeRobot host service ready:"]
    if app.state.mdns_handle is not None:
        host_display = app.state.mdns_handle.hostname
        lines.append(f"  mDNS (no IP needed): http://{host_display}:{port}/")
        lines.append(f"  AI setup page:       http://{host_display}:{port}/ai_setup")
        lines.append(f"  MCP endpoint:        http://{host_display}:{port}/mcp")
    lan_ip = detect_lan_ip()
    if lan_ip is not None and host not in ("127.0.0.1", "::1", "localhost"):
        lines.append(f"  LAN:                 http://{lan_ip}:{port}/")
    # The "0.0.0.0" literal is for display-name comparison only (we
    # echo "localhost" instead in the banner); not a bind() argument.
    all_ifaces = "0.0.0.0"  # nosec B104 - label comparison, not a network bind
    local_label = "localhost" if host in (all_ifaces, "127.0.0.1") else host
    lines.append(f"  Local:               http://{local_label}:{port}/")
    for line in lines:
        logger.info(line)

    # log_config=None: keep the uvicorn handlers we attached in setup_logging.
    # Without this, uvicorn calls dictConfig at startup and replaces them.
    uvicorn.run(
        app,
        host=host,
        port=port,
        access_log=False,
        log_config=None,
        ssl_certfile=ssl_certfile,
        ssl_keyfile=ssl_keyfile,
    )


def setup_logging(log_dir: Path | None = None) -> Path:
    """Configure persistent file logging for the GUI server.

    Only configures logging for lerobot.gui.* loggers, not the root logger.
    Called once at server startup.

    Args:
        log_dir: Directory for log files. Defaults to ~/.cache/huggingface/lerobot/gui/logs/

    Returns:
        Path to the log directory.
    """
    if log_dir is None:
        log_dir = Path.home() / ".cache" / "huggingface" / "lerobot" / "gui" / "logs"

    log_dir.mkdir(parents=True, exist_ok=True)

    # Create log file with date in name
    date_str = datetime.now().strftime("%Y-%m-%d")
    log_file = log_dir / f"server_{date_str}.log"

    # Configure lerobot.gui plus uvicorn/uvicorn.error in one shared dictConfig so
    # both share a single rotating file handler (avoids RotatingFileHandler races
    # when two handlers point at the same path) and so uvicorn/starlette ASGI
    # tracebacks reach the file log — not just the terminal that started the
    # server. We pair this with `log_config=None` in run_server to stop uvicorn
    # from clobbering these loggers via its own dictConfig at startup.
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    # One switch for the whole overlay path: the worker is spawned by this process
    # and inherits the environment, so DEBUG here reaches it too. Defaults to INFO,
    # so the per-frame timing lines stay off unless someone asks for them.
    level = os.environ.get("LEROBOT_LOG_LEVEL", "INFO").upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        level = "INFO"
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {"default": {"format": log_format}},
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "default",
                    "level": level,
                },
                "file": {
                    "class": "logging.handlers.RotatingFileHandler",
                    "filename": str(log_file),
                    "maxBytes": 10 * 1024 * 1024,
                    "backupCount": 10,
                    "encoding": "utf-8",
                    "formatter": "default",
                    "level": level,
                },
            },
            "loggers": {
                "lerobot.gui": {
                    "handlers": ["console", "file"],
                    "level": level,
                    "propagate": False,
                },
                "uvicorn": {
                    "handlers": ["console", "file"],
                    "level": "INFO",
                    "propagate": False,
                },
                "uvicorn.error": {
                    "handlers": ["console", "file"],
                    "level": "INFO",
                    "propagate": False,
                },
            },
        }
    )

    logging.getLogger("lerobot.gui").info(f"Logging to {log_file}")

    return log_dir


def main():
    """CLI entry point."""
    # Capture native-crash stack traces (SIGSEGV / SIGABRT in C extensions
    # like torchcodec) to stderr so they show up in the server log instead
    # of vanishing as a silent "core dumped".
    import faulthandler

    faulthandler.enable()

    parser = argparse.ArgumentParser(description="LeRobot Dataset GUI Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to (default: 8000)")
    parser.add_argument(
        "--cache-size",
        default="1GB",
        help="Frame cache size (default: 1GB). Examples: 500MB, 1GB, 2GB",
    )
    parser.add_argument("--ssl-certfile", default=None, help="Serve HTTPS with this certificate (PEM)")
    parser.add_argument("--ssl-keyfile", default=None, help="The private key for --ssl-certfile")

    args = parser.parse_args()

    # Setup persistent logging before starting server
    setup_logging()

    cache_bytes = parse_cache_size(args.cache_size)
    run_server(
        host=args.host,
        port=args.port,
        cache_size=cache_bytes,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
    )

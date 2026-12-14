"""The gripper's state on FLASH's wrist camera tile, in the browser: recording, replay, a run, and a saved run.

What is not real: the record session's robot process (this test writes its stream), and the demo run's worker (the
test writes what it would to the rollout: wrist images and journal lines, in their formats). The GUI server, its
endpoints and the page are the product.
"""

import json
import re
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("playwright.sync_api")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from playwright.sync_api import expect  # noqa: E402

from lerobot.gui.api import (  # noqa: E402
    flash_editor,
    flash_jaws,
    flash_tracking,
    robot as robot_api,  # noqa: E402
    run,
)
from lerobot.policies.flash.demo_document import atomic_json  # noqa: E402
from lerobot.policies.flash.rollout_cameras import FOLDER  # noqa: E402
from lerobot.policies.flash.rollout_recording import RunJournal  # noqa: E402
from tests.gui.test_flash_editor import _listed_demos, _record_episode, no_editor_jobs  # noqa: E402, F401
from tests.gui.test_flash_editor_execution import prepared  # noqa: E402, F401
from tests.gui.test_flash_editor_jaws import GRASP, GRIPPER, WRIST, measured, setup  # noqa: E402
from tests.policies.flash.test_demo_execution import robot  # noqa: E402, F401

pytestmark = pytest.mark.requires_playwright


def open_editor(page):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    return errors


def test_while_a_demo_is_recorded_the_wrist_tile_shows_the_grippers_state(
    gui_page,
    monkeypatch,
    tmp_path,
):
    from lerobot.robots.obs_stream import ObservationStream

    process = SimpleNamespace(pid=13579, returncode=None)
    monkeypatch.setattr(run, "_active_process", process)
    monkeypatch.setattr(run, "_active_command", "record")
    monkeypatch.setattr(run, "_active_config", {"robot": setup(measured()), "fps": 30})
    monkeypatch.setattr(flash_editor, "_recording", {"id": "recording", "pid": process.pid})
    monkeypatch.setattr(flash_editor, "_record_process", process)
    monkeypatch.setattr(flash_jaws, "_sampler", None)
    monkeypatch.setattr(flash_jaws, "_unavailable", None)
    shapes = {"scene": (64, 96, 3), "wrist": (48, 64, 3)}
    stream = ObservationStream({GRIPPER: float, **shapes}, {GRIPPER: float})
    images = {name: np.full(shape, 90, np.uint8) for name, shape in shapes.items()}
    try:
        stream.write_obs({GRIPPER: GRASP[0][1], **images})
        page = gui_page
        errors = open_editor(page)
        wrist = page.locator('#flash-editor-live-host [data-cam-cell="wrist"]')
        expect(wrist).to_be_visible(timeout=15_000)
        deadline = time.monotonic() + 10
        while flash_jaws._sampler is None and time.monotonic() < deadline:
            time.sleep(0.01)
        sampler = flash_jaws._sampler
        assert sampler is not None
        for i, (command, reading) in enumerate(GRASP):
            written = time.monotonic()
            stream.write_obs({GRIPPER: reading, **images})
            stream.write_action({GRIPPER: command})
            while len(sampler.frames[GRIPPER]) <= i and time.monotonic() < written + 5:
                time.sleep(0.001)
            time.sleep(max(0.0, written + 1 / 30 - time.monotonic()))
        expect(wrist.locator(".flash-jaw-label")).to_have_text("gripper: touching")
        # The tracked camera is not a wrist camera.
        expect(
            page.locator('#flash-editor-live-host [data-cam-cell="scene"] .flash-jaw-label')
        ).to_have_count(0)
        page.locator("#flash-editor-live-host").screenshot(path=str(tmp_path / "recording.png"))
        assert errors == []
    finally:
        process.returncode = 0
        if flash_jaws._sampler is not None:
            flash_jaws._sampler.thread.join(5)
        stream.cleanup()


def test_a_demo_replay_shows_the_grippers_state_at_each_frame_on_its_wrist_tile(
    gui_page,
    tmp_path,
    no_editor_jobs,  # noqa: F811
):
    _listed_demos(_record_episode(tmp_path / "demo", wrist=True, gripper=GRASP), "grasp")
    setup(measured())
    page = gui_page
    errors = open_editor(page)
    page.locator("#flash-editor-library-toggle").click()
    page.locator("#flash-editor-demos .flash-demo-nav").click()
    page.wait_for_function("flashEditor.player?.state().lastPainted >= 0")
    label = page.locator("#flash-editor-cameras .flash-jaw-label")
    # Resting open, then shut on the object: the frames test_flash_editor_jaws.py calls free and touching.
    for frame, text in ((7, "gripper: free"), (12, "gripper: moving"), (len(GRASP) - 1, "gripper: touching")):
        page.evaluate(f"seekFlashDemo({frame})")
        expect(label).to_have_text(text)
    expect(label).to_have_count(1)
    page.locator(".flash-editor-stage").screenshot(path=str(tmp_path / "replay.png"))
    assert errors == []


def write_wrist_image(directory, number, time_s):
    folder = directory / FOLDER / "wrist"
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(folder / f"{number:08d}.jpg"), np.full((48, 64, 3), (number * 60 % 256, 80, 160), np.uint8)
    )
    with (folder / "images.jsonl").open("a") as index:
        index.write(json.dumps({"image": number, "time_s": time_s}) + "\n")


def test_a_demo_run_shows_its_wrist_camera_with_the_grippers_state_as_it_runs(
    gui_page,
    prepared,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    path = robot_api.ROBOT_PROFILES_DIR / "test.json"
    profile = json.loads(path.read_text())
    profile["rest_position"] = {"joint.pos": 0}
    profile["cameras"]["wrist"] = WRIST
    profile["gripper_calibration"] = measured()
    atomic_json(path, profile)
    process = SimpleNamespace(pid=456, returncode=None)

    async def start(request, **kwargs):
        # The run's worker is handed the measurement it judges the gripper with.
        assert kwargs["extra"]["demo_execution"]["robot"]["gripper_calibration"] == measured()
        monkeypatch.setattr(run, "_active_process", process)
        monkeypatch.setattr(flash_tracking, "_directory", kwargs["output_directory"])

    monkeypatch.setattr(flash_tracking, "start_worker", start)
    page = gui_page
    errors = open_editor(page)
    page.locator("#flash-editor-apply-demo").select_option("fixture")
    page.locator("#flash-editor-apply").click()
    expect(page.get_by_role("button", name="Stop robot", exact=True)).to_be_visible()
    directory = flash_editor._execution_directory
    assert directory.parent == flash_editor.EDITOR_DIR / "rollouts"
    journal = RunJournal(directory)
    try:
        journal.emit("gripper.calibration", grippers=measured())
        journal.emit("gripper.state", gripper=GRIPPER, state="moving", gap=3.0)
        write_wrist_image(directory, 1, 0.5)
        image, label = (
            page.get_by_role("img", name="wrist camera"),
            page.locator("#flash-live-cameras .flash-jaw-label"),
        )
        expect(image).to_have_attribute("src", re.compile("/other-cameras/wrist/1$"))
        expect(label).to_have_text("gripper: moving")
        write_wrist_image(directory, 2, 0.6)
        journal.emit("gripper.state", gripper=GRIPPER, state="touching", gap=30.0)
        expect(image).to_have_attribute("src", re.compile("/other-cameras/wrist/2$"))
        expect(label).to_have_text("gripper: touching")
        page.wait_for_function("document.querySelector('#flash-live-cameras img').naturalWidth === 64")
        page.locator("#flash-editor-workspace").screenshot(path=str(tmp_path / "run.png"))
        # Leaving the editor stops watching; coming back to the run picks it up again.
        page.evaluate("hideFlashEditor()")
        expect(page.locator("#flash-live-cameras figure")).to_have_count(0)
        assert page.evaluate("flashEditor.runCameras") is None
        page.evaluate("showFlashEditor()")
        expect(label).to_have_text("gripper: touching")
    finally:
        journal.close()
    process.returncode = 0
    expect(page.locator("#flash-live-cameras figure")).to_have_count(0)
    assert errors == []


def test_a_saved_run_shows_the_grippers_state_at_the_time_of_the_shown_image(gui_page, prepared, tmp_path):  # noqa: F811
    from tests.policies.flash.test_tracking_history import new_history, submit

    identity = "rollout-" + "9" * 32
    directory = flash_editor.EDITOR_DIR / "rollouts" / identity
    history = new_history(directory / "camera")
    submit(history, 0, 1, 2, 3)  # tracked images captured at 0, 1, 2 and 3 s
    history.close()
    atomic_json(
        directory / "run.json", {"id": identity, "name": "Grasp run", "state": "complete", "created_at": 1}
    )
    for number, time_s in ((10, 0.4), (11, 1.2), (12, 1.9), (13, 2.5)):
        write_wrist_image(directory, number, time_s)
    # The journal's lines as the run wrote them, at chosen times on the images' clock.
    events = [
        {"time_s": 0.2, "kind": "gripper.calibration", "grippers": measured()},
        {"time_s": 0.5, "kind": "gripper.state", "gripper": GRIPPER, "state": "moving", "gap": 3.0},
        {"time_s": 1.5, "kind": "gripper.state", "gripper": GRIPPER, "state": "free", "gap": 0.0},
        {"time_s": 2.6, "kind": "gripper.state", "gripper": GRIPPER, "state": "touching", "gap": 30.0},
    ]
    (directory / "events.jsonl").write_text(
        "".join(json.dumps({"sequence": i, **event}) + "\n" for i, event in enumerate(events))
    )
    page = gui_page
    errors = open_editor(page)
    page.locator("#flash-editor-library-toggle").click()
    page.locator("#flash-editor-rollouts .flash-demo-nav").click()
    page.locator("#flash-editor-view-options > summary").click()
    page.locator('#flash-live-stream-mode button[data-mode="raw"]').click()
    page.locator("#flash-editor-view-options > summary").click()
    expect(page.locator("#flash-live-history-position")).to_have_attribute("max", "3")
    label = page.locator("#flash-live-cameras .flash-jaw-label")
    for index, text in enumerate(("gripper: –", "gripper: moving", "gripper: free", "gripper: touching")):
        page.locator("#flash-live-history-position").evaluate(
            "(slider, index) => {slider.value = index; slider.dispatchEvent(new Event('input'));}", index
        )
        expect(page.locator("#flash-live-play-time")).to_have_text(f"{index:.2f} s")
        expect(label).to_have_text(text)
    page.locator("#flash-editor-workspace").screenshot(path=str(tmp_path / "saved-run.png"))
    assert errors == []

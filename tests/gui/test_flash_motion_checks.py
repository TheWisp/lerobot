"""The selected execution mode crosses HTTP, rollout config and worker parsing."""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import expect

from lerobot.gui.api import flash_editor, flash_tracking, robot as robot_api, run
from lerobot.gui.server import app
from lerobot.policies.flash.demo_document import atomic_json
from lerobot.policies.flash.motion_checks import MotionChecks
from tests.gui.test_flash_editor_execution import prepared  # noqa: F401
from tests.policies.flash.test_demo_execution import robot  # noqa: F401


@pytest.mark.parametrize("mode", [None, "off", "best_effort", "stop"])
def test_run_mode_reaches_worker_config_and_rollout_manifest(prepared, monkeypatch, tmp_path, mode):  # noqa: F811
    profile_path = robot_api.ROBOT_PROFILES_DIR / "test.json"
    profile = json.loads(profile_path.read_text())
    profile["rest_position"] = {"joint.pos": 0}
    atomic_json(profile_path, profile)
    configs = []

    async def launch(request, **kwargs):
        # Round trip the same JSON the worker receives, without hardware.
        configs.append(json.loads(json.dumps(kwargs["extra"]["demo_execution"])))
        monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=456, returncode=None))
        monkeypatch.setattr(flash_tracking, "_directory", kwargs["output_directory"])

    monkeypatch.setattr(flash_tracking, "start_worker", launch)
    body = {"id": "fixture"}
    if mode is not None:
        body["motion_checks"] = {"mode": mode}
    with TestClient(app) as client:
        response = client.post("/api/run/flash/editor/run-demo", json=body)
        assert client.get("/api/run/flash/editor/execution").json()["motion_checks"]["mode"] == (
            mode or "stop"
        )
    assert response.status_code == 200, response.text
    checks = MotionChecks.model_validate(configs[0]["motion_checks"])
    assert checks.mode == (mode or "stop")
    manifest = json.loads(
        (flash_editor.EDITOR_DIR / "rollouts" / response.json()["rollout"] / "run.json").read_text()
    )
    assert manifest["motion_checks"] == checks.model_dump()


def test_invalid_mode_rejected_before_preparing_or_launching(monkeypatch):
    async def unexpected(*_args):
        pytest.fail("Invalid mode reached preparation")

    monkeypatch.setattr(flash_editor, "prepare_demo", unexpected)
    with TestClient(app) as client:
        response = client.post(
            "/api/run/flash/editor/run-demo", json={"id": "unused", "motion_checks": {"mode": "halt"}}
        )
    assert response.status_code == 422


def test_selector_in_real_editor_defaults_to_stop_and_resets_on_reload(gui_page):
    page = gui_page
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    group = page.get_by_role("group", name="Safety check for demo execution")
    expect(group).to_be_visible()
    expect(group.get_by_role("button", name="Emergency stop", exact=True)).to_have_attribute(
        "aria-pressed", "true"
    )
    group.get_by_role("button", name="Best effort", exact=True).click()
    expect(group.get_by_role("button", name="Best effort", exact=True)).to_have_attribute(
        "aria-pressed", "true"
    )
    expect(page.locator("#flash-editor-motion-hint")).to_contain_text("Accept approximate IK")
    page.reload()
    expect(group.get_by_role("button", name="Emergency stop", exact=True)).to_have_attribute(
        "aria-pressed", "true"
    )


def test_best_effort_selection_reaches_launch_from_the_actual_apply_button(
    gui_page,
    prepared,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    profile_path = robot_api.ROBOT_PROFILES_DIR / "test.json"
    profile = json.loads(profile_path.read_text())
    profile["rest_position"] = {"joint.pos": 0}
    atomic_json(profile_path, profile)
    launches = []

    async def launch(request, **kwargs):
        launches.append(kwargs["extra"]["demo_execution"])
        monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=456, returncode=None))
        monkeypatch.setattr(flash_tracking, "_directory", kwargs["output_directory"])

    monkeypatch.setattr(flash_tracking, "start_worker", launch)
    page = gui_page
    page.get_by_role("button", name="FLASH", exact=True).click()
    page.get_by_role("button", name="Demo editor", exact=True).click()
    page.locator("#flash-editor-motion-best_effort").click()
    page.locator("#flash-editor-apply-demo").select_option("fixture")
    page.locator("#flash-editor-apply").click()
    expect(page.locator("#flash-editor-stop")).to_be_visible()
    expect(page.locator("#flash-editor-stop")).to_have_text("Stop robot")
    assert len(launches) == 1
    assert launches[0]["motion_checks"]["mode"] == "best_effort"
    expect(page.locator("#flash-editor-motion-best_effort")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#flash-editor-motion-stop")).to_be_disabled()

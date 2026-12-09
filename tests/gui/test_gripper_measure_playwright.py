"""The Robot page's Gripper row in the browser: press Measure, see the numbers, find them saved in the profile.

The robot is the virtual bimanual SO-107, so the gripper is a perfect tracker; what this checks is the page, the
endpoint and the profile file, not what a real gripper reads.
"""

import json

import pytest

pytest.importorskip("playwright.sync_api")

from tests.gui.test_gripper_measure import fast_measurement, profile, save  # noqa: E402, F401

pytestmark = pytest.mark.requires_playwright


def test_measuring_the_gripper_shows_and_saves_it_without_saving_unsaved_edits(
    gui_page,
    tmp_path,
    fast_measurement,  # noqa: F811
):
    page = gui_page
    path = save(profile("virtual_bi_so107", tmp_path, name="arms", id="arms"))
    page.evaluate("switchTab('robot')")
    page.evaluate("loadRobotProfiles().then(() => selectProfile('robot', 'arms'))")
    page.wait_for_selector("#measure-gripper-btn", timeout=10_000)
    assert page.locator("#gripper-section").inner_text().count("Not measured.") == 1
    # An edit the operator has not saved: measuring must not save it behind their back.
    page.fill("#field-id", "edited")
    page.click("#measure-gripper-btn")
    page.wait_for_selector("#gripper-section .gripper-entry", timeout=10_000)
    entries = page.locator("#gripper-section .gripper-entry").all_inner_texts()
    assert [entry.split("\n")[0] for entry in entries] == ["left gripper", "right gripper"]
    assert "open 0.00 · shut 100.00 · free gap 0.00 to 0.00 · jitter 0.00" in entries[0]
    assert page.locator("#measure-gripper-btn").inner_text() == "Measure again"
    saved = json.loads(path.read_text())
    assert set(saved["gripper_calibration"]) == {"left_gripper.pos", "right_gripper.pos"}
    assert saved["fields"]["id"] == "arms"
    assert page.input_value("#field-id") == "edited"
    page.locator("#gripper-section").screenshot(path=str(tmp_path / "gripper_section.png"))


def test_a_robot_that_cannot_be_measured_gets_no_gripper_row(gui_page, tmp_path):
    import tests.mocks.mock_robot  # noqa: F401  Registers the mock robot type.

    page = gui_page
    save(profile("mock_robot", tmp_path, name="mock"))
    page.evaluate("switchTab('robot')")
    page.evaluate("loadRobotProfiles().then(() => selectProfile('robot', 'mock'))")
    page.wait_for_function("_gripperTravel.travel !== null", timeout=10_000)
    assert page.locator("#gripper-section").inner_text() == ""
    assert page.locator("#measure-gripper-btn").count() == 0


def test_a_profile_with_a_gripper_measurement_that_cannot_be_read_still_opens(gui_page, tmp_path):
    page = gui_page
    # Edited by hand: the server would refuse to save it, but the file is already on disk.
    broken = {"left_gripper.pos": {"open": 0.0, "shut": 100.0}}
    save(profile("virtual_bi_so107", tmp_path, name="arms", id="arms"), gripper_calibration=broken)
    page.evaluate("switchTab('robot')")
    page.evaluate("loadRobotProfiles().then(() => selectProfile('robot', 'arms'))")
    page.wait_for_selector("#gripper-section .gripper-entry", timeout=10_000)
    assert "cannot be read; measure again" in page.locator("#gripper-section .gripper-entry").inner_text()
    assert page.locator("#field-id").input_value() == "arms"

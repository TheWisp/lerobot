"""The Run tab's Gripper panel in the browser: a teleop session's stream in, the jaw call on screen.

The session's robot process is the one thing not real here: this test writes its frames to the observation stream
itself, under the test's own shared-memory names, while the GUI server, its sampler and the page are the product.
"""

import time
from types import SimpleNamespace

import pytest

pytest.importorskip("playwright.sync_api")

from lerobot.gui.api import flash_jaws, run  # noqa: E402
from lerobot.robots.obs_stream import ObservationStream  # noqa: E402
from tests.gui.test_flash_jaws import LEFT, MEASURED, RIGHT, frames  # noqa: E402

pytestmark = pytest.mark.requires_playwright


@pytest.fixture
def teleop_session(monkeypatch):
    """A running teleop of the virtual bimanual SO-107 as the server sees it, and its stream."""
    process = SimpleNamespace(pid=987654, returncode=None)
    monkeypatch.setattr(run, "_active_process", process)
    monkeypatch.setattr(run, "_active_command", "teleoperate")
    measured = {key: m.to_dict() for key, m in MEASURED.items()}
    robot = {"type": "virtual_bi_so107", "fields": {}, "gripper_calibration": measured}
    monkeypatch.setattr(run, "_active_config", {"robot": robot, "fps": 30})
    monkeypatch.setattr(flash_jaws, "_sampler", None)
    monkeypatch.setattr(flash_jaws, "_unavailable", None)
    stream = ObservationStream({LEFT: float, RIGHT: float}, {LEFT: float, RIGHT: float})
    yield stream
    process.returncode = 0
    if flash_jaws._sampler is not None:
        flash_jaws._sampler.thread.join(5)
    stream.cleanup()


def test_the_gripper_panel_shows_both_grippers_touching_once_they_shut_on_an_object(
    gui_page, teleop_session, tmp_path
):
    page = gui_page
    page.evaluate("switchTab('run')")
    # A page opened during a running session resumes the panel from the status poll.
    page.wait_for_selector("#run-bottom-tab-gripper", state="visible", timeout=10_000)
    page.click("#run-bottom-tab-gripper")
    deadline = time.monotonic() + 10
    while flash_jaws._sampler is None and time.monotonic() < deadline:
        time.sleep(0.01)
    sampler = flash_jaws._sampler
    assert sampler is not None
    # At the session's 30 frames a second, so the strip spreads them as it would a real session's.
    for i, (left_command, left_reading, right_command, right_reading) in enumerate(frames()):
        written = time.monotonic()
        teleop_session.write_obs({LEFT: left_reading, RIGHT: right_reading})
        teleop_session.write_action({LEFT: left_command, RIGHT: right_command})
        deadline = written + 5
        while len(sampler.frames[LEFT]) <= i and time.monotonic() < deadline:
            time.sleep(0.001)
        time.sleep(max(0.0, written + 1 / 30 - time.monotonic()))
    page.wait_for_function(
        "[...document.querySelectorAll('#flash-jaws-rows .jaw-state')].map(e => e.textContent).join() "
        "=== 'touching,touching'",
        timeout=10_000,
    )
    names = page.locator("#flash-jaws-rows .jaw-name").all_text_contents()
    assert names == ["left gripper", "right gripper"]
    numbers = page.locator("#flash-jaws-rows .jaw-numbers").first.text_content()
    assert numbers.startswith("gap 30.00 · level 0.30")
    page.locator("#run-bottom-panel-gripper").screenshot(path=str(tmp_path / "gripper_panel.png"))
    # The strip drew the gap: some pixel in it is the touching red (#e74c3c, give or take its antialiased edge).
    drawn = page.evaluate(
        """() => {
            const canvas = document.querySelector('#flash-jaws-rows canvas');
            const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
            for (let i = 0; i < data.length; i += 4) {
                if (data[i] > 180 && data[i + 1] < 110 && data[i + 2] < 100 && data[i + 3] > 200) return true;
            }
            return false;
        }"""
    )
    assert drawn


# Counts the panel's requests, and holds each answer back by ``delay_ms`` as a slow link would.
COUNT_PANEL_REQUESTS = """(delay_ms) => {
    window.jawRequests = { sent: 0, inFlight: 0, most: 0 };
    const original = window.fetch;
    window.fetch = async (url, options) => {
        if (!String(url).startsWith('/api/run/flash/jaws')) return original(url, options);
        const counts = window.jawRequests;
        counts.sent++;
        counts.most = Math.max(counts.most, ++counts.inFlight);
        try {
            const response = await original(url, options);
            await new Promise(resolve => setTimeout(resolve, delay_ms));
            return response;
        } finally {
            counts.inFlight--;
        }
    };
}"""


def test_on_a_slow_link_the_panel_asks_again_only_once_it_has_its_answer(gui_page, teleop_session):
    page = gui_page
    page.evaluate(COUNT_PANEL_REQUESTS, 300)
    page.evaluate("switchTab('run')")
    page.wait_for_selector("#run-bottom-tab-gripper", state="visible", timeout=10_000)
    page.wait_for_timeout(1500)
    counts = page.evaluate("window.jawRequests")
    assert counts["sent"] >= 3  # It keeps asking,
    assert counts["most"] == 1  # one question at a time.


def test_a_run_with_no_grippers_to_show_gets_no_gripper_tab_and_stops_asking(gui_page, monkeypatch):
    monkeypatch.setattr(run, "_active_process", SimpleNamespace(pid=987655, returncode=None))
    monkeypatch.setattr(run, "_active_command", "replay")
    monkeypatch.setattr(run, "_active_config", {"robot": {"type": "virtual_bi_so107", "fields": {}}})
    monkeypatch.setattr(flash_jaws, "_sampler", None)
    monkeypatch.setattr(flash_jaws, "_unavailable", None)
    page = gui_page
    page.evaluate(COUNT_PANEL_REQUESTS, 0)
    page.evaluate("switchTab('run')")
    page.wait_for_function("window.jawRequests.sent >= 1", timeout=10_000)
    page.wait_for_timeout(1000)
    assert page.locator("#run-bottom-tab-gripper").is_hidden()
    assert page.evaluate("window.jawRequests.sent") == 1


def test_once_the_calls_have_stopped_the_panel_shows_no_state_but_why(gui_page):
    stopped = {
        "available": True,
        "grippers": [
            {
                "key": LEFT,
                "state": "touching",
                "gap": 30.0,
                "free_band": [-0.1, 0.1],
                "level": 0.3,
                "frames": [],
            }
        ],
        "error": "The gripper calls stopped: the reading is not a number",
        "history_s": 10.0,
    }
    page = gui_page
    page.route("**/api/run/flash/jaws*", lambda route: route.fulfill(json=stopped))
    page.evaluate("switchTab('run'); flashJaws.start()")
    page.wait_for_function("document.querySelector('#flash-jaws-rows .jaw-state')?.textContent === '–'")
    assert page.locator("#flash-jaws-rows .jaw-numbers").text_content() == stopped["error"]

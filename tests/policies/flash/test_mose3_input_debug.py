"""Diagnostic images must describe inference without creating a tracking backlog."""

import base64
import json
import time
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from lerobot.policies.flash import mose3_input_debug


@pytest.fixture
def debug(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(
        mose3_input_debug, "time", SimpleNamespace(monotonic=lambda: clock[0], perf_counter=time.perf_counter)
    )
    capture = mose3_input_debug.MoSE3InputDebug(tmp_path)
    yield capture, clock
    capture.close()


def capture(debug, images, ids, memory=None):
    debug.capture(
        images, ids, query_source="live_reference", strategy="visible_memory", memory_frame_id=memory
    )


@pytest.mark.parametrize("count", [2, 4, 8])
def test_thumbnails_keep_full_image_order_and_frame_identity(debug, count):
    output, clock = debug
    output.enable(True, "view")
    images = [torch.full((3, 294, 518), (i + 1) / 10) for i in range(count)]
    # Preserve both far image edges; this must never use the object-preview crop.
    for image in images:
        image[0, :, :80] = 1
        image[1:, :, :80] = 0
        image[2, :, -80:] = 1
        image[:2, :, -80:] = 0
    ids = [90, *range(20, 20 + count - 1)]
    capture(output, images, ids, memory=20)
    output.pending.result(timeout=5)
    saved = json.loads(output.path.read_text())
    assert saved["model_size"] == [518, 294]
    assert saved["frame_ids"] == ids
    assert saved["request_id"] == "view" and saved["query_source"] == "live_reference"
    assert saved["images"][0]["role"] == "Reference"
    assert saved["images"][-1]["role"] == "Current"
    if count > 2:
        assert saved["images"][1]["role"] == "Retained"
    for i, item in enumerate(saved["images"]):
        jpeg = np.frombuffer(base64.b64decode(item["image"].split(",")[1]), np.uint8)
        rgb = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        assert rgb.shape == (147, 259, 3)
        np.testing.assert_allclose(rgb[70, 120], np.full(3, (i + 1) * 25.5), atol=2)
        np.testing.assert_allclose(rgb[70, 10], [255, 0, 0], atol=2)
        np.testing.assert_allclose(rgb[70, -10], [0, 0, 255], atol=2)


def test_disabled_expired_and_rate_limited_views_do_not_touch_images(debug):
    output, clock = debug
    capture(output, None, None)
    assert output.pending is None and not output.path.exists()
    output.enable(True, "view")
    capture(output, [torch.zeros(3, 8, 8)], [1])
    output.pending.result(timeout=5)
    clock[0] += 0.1
    capture(output, None, None)  # Rate limit before GPU/readback work.
    clock[0] += 8
    capture(output, None, None)  # Browser disappeared; the lease expires.
    output.enable(False, "view")
    assert not output.path.exists()
    capture(output, None, None)


def test_debug_preserves_hidden_predictions_and_fixed_query_identity(debug):
    output, _ = debug
    # Two query pixels exchange destination positions in frame 2. Visibility
    # belongs to the source query, never to the destination pixel or current mask.
    height, width = 14, 28
    xy = torch.zeros(1, 2, height, width, 2)
    logits = torch.full((1, 2, height, width), -7.0)
    for frame, destinations in enumerate((((8, 9), (20, 8)), ((20, 8), (5, 6)))):
        for (x, y), destination in zip(((5, 6), (20, 8)), destinations, strict=True):
            xy[0, frame, y, x] = (torch.tensor(destination) + 0.5 - torch.tensor([width, height]) / 2) / (
                np.hypot(width, height) / 2
            )
    logits[0, 0, 6, 5] = 3
    logits[0, 1, 8, 20] = 2
    model_output = {"tracks_pix_norm": xy, "visibility_logits": logits}
    kwargs = {
        "query_source": "live_reference",
        "strategy": "recent",
        "memory_frame_id": None,
        "output": model_output,
        "query_groups": [
            {
                "role": "ring",
                "query": [[5, 6], [20, 8], [0, 0]],
                "valid": [True, True, False],
                "landmarks": [0],
            }
        ],
    }
    # Disabled views must not inspect model outputs or add GPU work.
    output.capture(None, None, **{**kwargs, "output": object()})
    assert output.pending is None
    output.enable(True, "points")
    output.capture([torch.zeros(3, height, width)] * 2, [10, 20], **kwargs)
    output.pending.result(timeout=5)
    saved = json.loads(output.path.read_text())
    assert saved["query_groups"] == [
        {
            "role": "ring",
            "point_ids": [0, 1],
            "landmarks": [True, False],
            "labels": [1, 0],
            "query_xy": [[5, 6], [20, 8]],
            "self_error_px": pytest.approx(np.sqrt(4.5), abs=1e-5),
        }
    ]
    assert saved["images"][0]["tracks"] == [[[8, 9, 3], [20, 8, -7]]]
    assert saved["images"][1]["tracks"] == [[[20, 8, -7], [5, 6, 2]]]


def test_retained_label_moves_only_with_its_chronological_position(debug):
    from lerobot.policies.flash.mose3_context import MoSE3Context

    output, clock = debug
    context = MoSE3Context(4, "visible_memory")
    output.enable(True, "view")
    reference = torch.zeros(3, 14, 28)
    for frame_id in range(1, 6):
        context.append(frame_id, torch.full_like(reference, frame_id / 10))
        inputs = context.inputs()
        if frame_id >= 4:
            ids = [0, *[fid for fid, _ in inputs]]
            capture(output, [reference, *[image for _, image in inputs]], ids, memory=context.memory[0])
            output.pending.result(timeout=5)
            saved = json.loads(output.path.read_text())
            assert saved["frame_ids"] == sorted(set(ids))
            assert saved["frame_ids"] == ([0, 2, 3, 4] if frame_id == 4 else [0, 3, 4, 5])
            retained = [i for i, image in enumerate(saved["images"]) if image["role"] == "Retained"]
            assert retained == ([2] if frame_id == 4 else [1])
            assert saved["images"][retained[0]]["frame_id"] == 3
            clock[0] += 1
        context.observe(frame_id <= 3)


@pytest.mark.parametrize("action", ["clear", "disable"])
def test_slow_encoding_is_bounded_and_cannot_publish_after_selection_changes(debug, monkeypatch, action):
    output, clock = debug
    entered, release = Event(), Event()
    encode = output._encode

    def held_encode(*args):
        entered.set()
        assert release.wait(5)
        encode(*args)

    monkeypatch.setattr(output, "_encode", held_encode)
    output.enable(True, "view")
    try:
        capture(output, [torch.zeros(3, 8, 8)], [1])
        assert entered.wait(5)
        clock[0] += 1
        capture(output, None, None)  # A slow encoder must not queue another readback.
        if action == "clear":
            output.clear()
        else:
            output.enable(False, "view")
    finally:
        release.set()
        output.pending.result(timeout=5)
    assert not output.path.exists()
    output.enable(True, "new-view")
    output.enable(False, "view")  # A late old close must not disable the new view.
    capture(output, [torch.ones(3, 8, 8)], [2])
    output.pending.result(timeout=5)
    assert json.loads(output.path.read_text())["request_id"] == "new-view"


def test_rollout_inputs_survive_close_and_playback_never_uses_future_frames(tmp_path):
    from lerobot.policies.flash.mose3_playback import inputs

    recorder = mose3_input_debug.MoSE3InputDebug(tmp_path, record=True)
    images = [torch.full((3, 14, 28), i / 10) for i in (1, 2, 3, 4)]
    recorder.stage_index = 2
    # Recording must work with no open debug UI and no live lease.
    capture(recorder, images, [10, 20, 30, 40], memory=20)
    recorder.pending.result(timeout=5)
    recorder.close()
    assert not recorder.path.exists()
    assert inputs(tmp_path, 39)["snapshot"] is None
    saved = inputs(tmp_path, 40)
    assert saved["exact_frame"]
    assert saved["snapshot"]["frame_ids"] == [10, 20, 30, 40]
    assert saved["snapshot"]["stage_index"] == 2
    assert saved["snapshot"]["images"][1]["role"] == "Retained"
    later = inputs(tmp_path, 45)
    assert not later["exact_frame"] and later["snapshot"]["frame_id"] == 40

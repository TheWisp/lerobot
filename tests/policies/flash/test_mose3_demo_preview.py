"""Recorded reference → GPU matching geometry → existing display-packet consumer."""

import json
import struct
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.gui.flash_live_scene import live_scene_result
from lerobot.policies.flash.demo_document import DemoDocument, DemoKeyframe, DemoObject
from lerobot.policies.flash.demo_preview import demo_stages
from lerobot.policies.flash.mose3_demo_session import MoSE3DemoSession, rigid_fit
from lerobot.policies.flash.observations import RGBDFrame
from lerobot.policies.flash.surface_session_config import defaults
from lerobot.policies.flash.tracking_graph import tracking_graph
from lerobot.policies.flash.tracking_history import RollingHistory, read_index, read_packet


def test_ranges_include_singletons_gaps_and_reference_changes():
    document = DemoDocument(
        source="test",
        objects=[DemoObject(id="object_1", name="toy")],
        keyframes=[
            DemoKeyframe(frame=1, reference="world"),
            DemoKeyframe(frame=10, reference="object_1"),
            DemoKeyframe(frame=11, reference="object_1"),
            DemoKeyframe(frame=12, reference="world"),
            DemoKeyframe(frame=15, reference="world"),
        ],
    )
    assert [(r["start"], r["end"], r["reference"]) for r in demo_stages(document)] == [
        (1, 1, "world"),
        (10, 11, "object_1"),
        (12, 12, "world"),
        (15, 15, "world"),
    ]


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
    ],
)
def test_gpu_consensus_recovers_known_rotation_translation_with_outliers(device):
    torch.manual_seed(12)
    source = torch.rand(200, 3, device=device) * 0.1
    rotation = torch.tensor([[0.0, -1, 0], [1.0, 0, 0], [0.0, 0, 1]], device=device)
    translation = torch.tensor([0.08, -0.03, 0.2], device=device)
    target = source @ rotation.T + translation
    target[:60] = torch.rand(60, 3, device=device)
    pose, ok, count, error = rigid_fit(source, target, torch.ones(200, device=device, dtype=torch.bool))
    assert pose.device.type == device
    assert bool(ok) and count == 140 and error < 1e-6
    torch.testing.assert_close(pose[:3, :3], rotation, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(pose[:3, 3], translation, atol=1e-5, rtol=1e-5)
    _, empty_ok, _, _ = rigid_fit(source, target, torch.zeros(200, device=device, dtype=torch.bool))
    assert not empty_ok
    line = torch.zeros_like(source)
    line[:, 0] = source[:, 0]
    _, line_ok, _, _ = rigid_fit(line, line + translation, torch.ones(200, device=device, dtype=torch.bool))
    assert not line_ok


class IdentityImageModel(torch.nn.Module):
    """Known identity predictions in equal-sized model images."""

    def __init__(self):
        super().__init__()
        self.marker = torch.nn.Parameter(torch.zeros(()))
        self.calls = []

    def forward(self, images, query_frame_idx=0):
        _, n, _, h, w = images.shape
        self.calls.append((n, images.device))
        y, x = torch.meshgrid(
            torch.arange(h, device=images.device), torch.arange(w, device=images.device), indexing="ij"
        )
        xy = (torch.stack((x, y), -1) + 0.5 - torch.tensor([w, h], device=images.device) / 2) / (
            np.hypot(w, h) / 2
        )
        return {
            "tracks_pix_norm": xy[None, None].expand(1, n, h, w, 2),
            "visibility_logits": torch.ones(1, n, h, w, device=images.device),
            "tracks_local": torch.cat((xy, torch.ones_like(xy[..., :1])), -1)[None, None].expand(
                1, n, h, w, 3
            ),
            "rigidity_emb": torch.ones(1, n, h, w, 4, device=images.device),
            "track_focal": torch.full((1, 2), np.hypot(w, h) / 2, device=images.device),
        }


@pytest.mark.parametrize("strategy", ["recent", "visible_memory"])
@pytest.mark.parametrize("window_images", [2, 4, 8])
def test_demo_handoff_retains_only_live_images_without_depth(tmp_path, monkeypatch, strategy, window_images):
    from lerobot.policies.flash import mose3_demo_session

    completed = {"geometry": False, "readback": False}
    geometry = mose3_demo_session.prediction_geometry
    cpu = torch.Tensor.cpu

    def observe_geometry(*args, **kwargs):
        result = geometry(*args, **kwargs)
        completed["geometry"] = True
        return result

    def observe_readback(tensor, *args, **kwargs):
        result = cpu(tensor, *args, **kwargs)
        if completed["geometry"]:
            completed["readback"] = True
        return result

    monkeypatch.setattr(mose3_demo_session, "prediction_geometry", observe_geometry)
    monkeypatch.setattr(torch.Tensor, "cpu", observe_readback)

    class VisibilityModel(IdentityImageModel):
        confidence = 2.0
        seen_images = None

        def forward(self, images, query_frame_idx=0):
            self.seen_images = images.detach().clone()
            output = super().forward(images, query_frame_idx)
            output["visibility_logits"].fill_(self.confidence)
            return output

    rgb = np.random.default_rng(8).integers(0, 255, (80, 120, 3), dtype=np.uint8)
    depth = np.zeros((80, 120), np.float32)
    mask = np.zeros_like(depth, dtype=bool)
    mask[20:60, 25:65] = True
    intrinsics = np.array([[100, 0, 60], [0, 100, 40], [0, 0, 1]])

    class Source:
        prompts = {"object": "toy"}

        def reset_tracking(self):
            pass

        def masks(self, frame):
            return {"object": mask}

    bundle = tmp_path / "demo.npz"
    np.savez(bundle, rgb=rgb, depth=depth, intrinsics=intrinsics)
    model = VisibilityModel()
    session = MoSE3DemoSession(
        defaults(),
        Source(),
        model,
        bundle,
        {"reference_key": "demo", "reference_frame": 90, "stage": {"name": "toy"}},
        graph=tracking_graph("mose3", rgbd_assistance=False),
        context_strategy=strategy,
        window_images=window_images,
    )
    ids = [a["id"] for a in session.context["landmarks"]]
    captured = []

    def capture(images, ids, **metadata):
        assert completed["readback"], "Debug must not synchronize before normal geometry readback"
        captured.append((torch.stack(images), list(ids), metadata))

    session.input_debug = SimpleNamespace(capture=capture)
    retained = None
    last = window_images + 6
    keeps_memory = strategy == "visible_memory" and window_images >= 4
    history_samples = []
    for number in range(1, last + 1):
        completed.update(geometry=False, readback=False)
        model.confidence = 2.0 if number <= 3 or number == last else 0.5 if number == 4 else -2.0
        live_rgb = 255 - rgb
        live_rgb[:8, :8] = number  # Encode capture identity outside the selected object.
        frame = RGBDFrame(
            number, live_rgb, depth, intrinsics, 1.0, np.eye(4), float(number), float(number), "live"
        )
        row, matches, masks = session.step(
            frame, measured_masks=(number, {"object": mask} if number == 1 else {}, 0.0)
        )
        history_samples.append((frame, row, masks, matches))
        assert len(captured) == number
        assert captured[-1][1] == row["mose3"]["input_frame_ids"]
        assert captured[-1][2]["query_source"] == "live_reference"
        assert captured[-1][1][0] == 1 and 90 not in captured[-1][1]
        assert row["mose3"]["window_limit"] == window_images
        assert [a["id"] for a in row["objects"]["object"]["anchors"]] == ids
        assert len(model.calls) == number + 2, "Two initialization passes, then one pass per live frame"
        torch.testing.assert_close(captured[-1][0], model.seen_images[0])
        tensor_ids = model.seen_images[0, :, 0, 0, 0].mul(255).round().int().tolist()
        assert tensor_ids == captured[-1][1] == sorted(set(tensor_ids))
        assert tensor_ids[-1] == number
        if number == 1:
            initial = model.seen_images[0, 0].clone()
        torch.testing.assert_close(model.seen_images[0, 0], initial)
        if number == 3:
            retained = session.recent[-1][1]
        if number >= window_images + 3:
            expected = (
                [1, 3, *range(number - window_images + 3, number + 1)]
                if keeps_memory
                else [1, *range(number - window_images + 2, number + 1)]
            )
            assert row["mose3"]["input_frame_ids"] == expected
            assert model.seen_images.shape[1] == window_images
            if keeps_memory:
                torch.testing.assert_close(model.seen_images[0, 1], retained)
    assert row["mose3"]["memory_frame_id"] == (last if keeps_memory else None)
    history = RollingHistory(tmp_path / "history", seconds=2, reserve_bytes=0)
    try:
        for frame, row, masks, matches in history_samples:
            history.submit_frame(frame)
            packet, summary = live_scene_result(frame, session, row, masks, matches)
            history.attach_result(packet, summary)
            history.queue.join()
            if frame.frame_id == 4:
                saved_packet = read_packet(history.directory, 4)
                n = struct.unpack("<I", saved_packet[:4])[0]
                decision = json.loads(saved_packet[4 : 4 + n])["mose3"]["memory_decision"]
                assert not decision["landmarks_qualified"]
                if keeps_memory:
                    assert decision["reason"] == "landmark_checks_failed"
                    assert decision["before_frame_id"] == decision["after_frame_id"] == 3
        assert history.error is None and history.dropped == 0
        for fid in row["mose3"]["input_frame_ids"]:
            assert read_packet(history.directory, fid), "All model inputs remain available after expiry"
        packet = read_packet(history.directory, last)
        n = struct.unpack("<I", packet[:4])[0]
        saved = json.loads(packet[4 : 4 + n])
        assert saved["mose3"]["input_frame_ids"] == captured[-1][1]
        decision = saved["mose3"]["memory_decision"]
        assert decision["accepted"] == keeps_memory
        assert decision["before_frame_id"] == (3 if keeps_memory else None)
        assert decision["after_frame_id"] == (last if keeps_memory else None)
        assert all(a["visibility_logit"] == 2.0 for a in saved["objects"]["object"]["anchors"])
        assert "initial_queries" not in saved["mose3"]
        packet = read_packet(history.directory, 1)
        n = struct.unpack("<I", packet[:4])[0]
        initial_record = json.loads(packet[4 : 4 + n])["mose3"]["initial_queries"]
        np.testing.assert_allclose(initial_record["model_query_xy"], session.model_query.cpu().numpy())
        assert initial_record["valid"] == session.mapping_valid.cpu().tolist()
        assert read_index(history.directory)["frames"][0]["context_only"]
    finally:
        history.close()
    session.close()
    assert session.context_images.memory is None


@pytest.mark.parametrize("context_ids", [[], [3, 2, 4], [2, 2, 4], [0, 2, 4], [1, 2, 4], [2, 3], [2, 4, 5]])
def test_invalid_demo_live_window_never_reaches_model(tmp_path, monkeypatch, context_ids):
    rgb = np.random.default_rng(8).integers(0, 255, (80, 120, 3), dtype=np.uint8)
    depth = np.ones(rgb.shape[:2], np.float32)
    mask = np.zeros_like(depth, dtype=bool)
    mask[20:60, 25:65] = True
    intrinsics = np.array([[100, 0, 60], [0, 100, 40], [0, 0, 1]])
    source = SimpleNamespace(reset_tracking=lambda: None, masks=lambda frame: {"object": mask})
    bundle = tmp_path / "demo.npz"
    np.savez(bundle, rgb=rgb, depth=depth, intrinsics=intrinsics)
    model = IdentityImageModel()
    session = MoSE3DemoSession(
        defaults(),
        source,
        model,
        bundle,
        {"reference_key": "demo", "reference_frame": 90, "stage": {"name": "toy"}},
        graph=tracking_graph("mose3", rgbd_assistance=False),
    )
    for number in range(1, 4):
        frame = RGBDFrame(number, rgb, depth, intrinsics, 1, np.eye(4), number, number, "live")
        session.step(frame, measured_masks=(number, {"object": mask}, 0.0))
    assert session.initialized and len(model.calls) == 5  # Forward/reverse matching, then 3 live passes.
    images = [(number, session.live_reference_image) for number in context_ids]
    monkeypatch.setattr(session.context_images, "inputs", lambda: images)
    frame = RGBDFrame(4, rgb, depth, intrinsics, 1, np.eye(4), 4, 4, "live")
    with pytest.raises(AssertionError, match="strictly chronological.*current frame 4"):
        session.step(frame, measured_masks=(4, {}, 0.0))
    assert len(model.calls) == 5
    session.close()


@pytest.mark.parametrize("assistance", [False, True])
def test_failed_initial_match_retries_before_handoff_but_not_after_occlusion(tmp_path, assistance):
    class VisibilityModel(IdentityImageModel):
        confidence = -2.0

        def forward(self, images, query_frame_idx=0):
            result = super().forward(images, query_frame_idx)
            result["visibility_logits"].fill_(self.confidence)
            return result

    rgb = np.random.default_rng(8).integers(0, 255, (80, 120, 3), dtype=np.uint8)
    depth = np.ones(rgb.shape[:2], np.float32)
    mask = np.zeros_like(depth, dtype=bool)
    mask[20:60, 25:65] = True
    intrinsics = np.array([[100, 0, 60], [0, 100, 40], [0, 0, 1]])
    source = SimpleNamespace(reset_tracking=lambda: None, masks=lambda frame: {"object": mask})
    bundle = tmp_path / "demo.npz"
    np.savez(bundle, rgb=rgb, depth=depth, intrinsics=intrinsics)
    model = VisibilityModel()
    session = MoSE3DemoSession(
        defaults(),
        source,
        model,
        bundle,
        {"reference_key": "demo", "reference_frame": 90, "stage": {"name": "toy"}},
        graph=tracking_graph("mose3", rgbd_assistance=assistance),
    )
    captured = []
    session.input_debug = SimpleNamespace(
        capture=lambda images, ids, **metadata: captured.append((list(ids), metadata))
    )
    expected_ids = [a["id"] for a in session.context["landmarks"]]
    for number in range(1, 6):
        model.confidence = 2.0 if number == 3 else -2.0
        live = RGBDFrame(number, rgb, depth, intrinsics, 1, np.eye(4), number, number, "live")
        masks = {} if number == 1 else {"object": mask}
        row, _, _ = session.step(live, measured_masks=(number, masks, 0.0))
        obj = row["objects"]["object"]
        if number < 3:
            assert obj["status"] == "lost" and not obj["anchors"]
            assert not session.initialized and not session.recent
            assert len(model.calls) == (0 if number == 1 else 2)
            if number == 2:
                assert captured[-1] == (
                    [90, 2],
                    {"query_source": "recorded_demo", "strategy": "initialization", "memory_frame_id": None},
                )
        else:
            assert row["mose3"]["input_frame_ids"] == list(range(3, number + 1))
            assert [a["id"] for a in obj["anchors"]] == expected_ids
            assert captured[-1][1]["query_source"] == "live_reference"
            assert len(model.calls) == number + 2
            assert any(a["prediction_visible"] for a in obj["anchors"]) == (number == 3)
            assert session.initial_mapping["frame"] == 3
    session.close()


@pytest.mark.parametrize("found_at", [20, 0, None])
@pytest.mark.parametrize("has_depth", [True, False])
def test_reference_search_uses_visible_image_without_changing_stage(tmp_path, found_at, has_depth):
    frame_ids = [10, 20, 30, 0]
    rgb = np.random.default_rng(7).integers(0, 255, (60, 80, 3), dtype=np.uint8)
    depth = np.full((60, 80), float(has_depth), np.float32)
    mask = np.zeros_like(depth, dtype=bool)
    mask[15:45, 25:55] = True
    bundle = tmp_path / "reference.npz"
    np.savez(
        bundle,
        frame_ids=frame_ids,
        rgb=np.stack([rgb] * 4),
        depth=np.stack([depth] * 4),
        intrinsics=np.array([[80, 0, 40], [0, 80, 30], [0, 0, 1]]),
    )

    class Source:
        def __init__(self):
            self.attempts = []
            self.resets = 0

        def reset_tracking(self):
            self.resets += 1

        def masks(self, frame):
            self.attempts.append(frame.frame_id)
            return {"object": mask} if frame.frame_id == found_at else {}

    source = Source()
    context = {
        "reference_frame": 10,
        "reference_key": "demo",
        "stage": {"start": 10, "end": 30, "name": "toy"},
    }
    if found_at is None:
        with pytest.raises(ValueError, match="Object not found"):
            MoSE3DemoSession(defaults(), source, IdentityImageModel(), bundle, context)
        assert source.attempts == frame_ids
    else:
        session = MoSE3DemoSession(defaults(), source, IdentityImageModel(), bundle, context)
        assert session.context["reference_frame"] == found_at
        assert session.context["stage"] == context["stage"]
        assert session.context["reference_outside_stage"] == (found_at == 0)
        assert source.attempts == frame_ids[: frame_ids.index(found_at) + 1]
        assert session.context["landmarks"]
        for landmark in session.context["landmarks"]:
            assert (landmark["camera_pose"] is not None) == has_depth
            assert (landmark["axes_xy"] is not None) == has_depth
    assert source.resets == len(source.attempts)


def test_demo_reference_identity_survives_tracking_loss_and_packet_serialization(tmp_path):
    rng = np.random.default_rng(4)
    rgb = rng.integers(0, 255, (80, 120, 3), dtype=np.uint8)
    depth = np.ones((80, 120), np.float32)
    intrinsics = np.array([[100.0, 0, 60], [0, 100.0, 40], [0, 0, 1]])
    mask = np.zeros(depth.shape, bool)
    mask[20:60, 25:65] = True

    class Source:
        prompts = {"object": "toy"}

        def reset_tracking(self):
            pass

        def masks(self, frame):
            return {"object": mask}

    bundle = tmp_path / "reference.npz"
    np.savez(bundle, rgb=rgb, depth=depth, intrinsics=intrinsics)
    context = {
        "request_id": "selection-a",
        "reference_key": "demo-a-stage-2",
        "reference_frame": 90,
        "stage": {"name": "toy", "reference": "object_1"},
    }
    session = MoSE3DemoSession(defaults(), Source(), IdentityImageModel(), bundle, context)
    live = RGBDFrame(1, np.roll(rgb, 5, axis=1), depth, intrinsics, 1.0, np.eye(4), 1.0, 1.0, "live")
    shifted = np.roll(mask, 5, axis=1)
    row, matches, masks = session.step(live, measured_masks=(1, {"object": shifted}, 0.0))
    assert row["objects"]["object"]["status"] == "depth_supported"
    np.testing.assert_allclose(np.asarray(row["objects"]["object"]["pose"])[:3, 3], [0.05, 0, 0], atol=1e-5)
    ref_points = np.array([p["xy"] for p in session.context["landmarks"]])
    anchors = row["objects"]["object"]["anchors"]
    np.testing.assert_allclose(np.array([a["xy"] for a in anchors]), ref_points + [5, 0], atol=1e-4)
    for anchor in anchors:
        np.testing.assert_allclose(anchor["prediction_axes_xy"][0], anchor["xy"], atol=1e-4)
        assert anchor["prediction_pose"] is not None
    ids = [a["id"] for a in anchors]
    packet, _ = live_scene_result(live, session, row, masks, matches)
    size = struct.unpack("<I", packet[:4])[0]
    header = json.loads(packet[4 : 4 + size])
    assert header["demo_preview"]["request_id"] == "selection-a"
    assert header["demo_preview"]["landmarks"][0]["id"] == ids[0]
    assert header["objects"]["object"]["diagnostics"]["action_eligible"] is False
    for reference, anchor in zip(header["demo_preview"]["landmarks"], anchors, strict=True):
        assert reference.get("camera_pose") is not None, "Depth-supported demo reference is missing its gizmo"
        reference_pose = np.asarray(reference["camera_pose"])
        expected_pose = np.eye(4)
        expected_pose[:3, 3] = [(reference["xy"][0] - 60) / 100, (reference["xy"][1] - 40) / 100, 1]
        np.testing.assert_allclose(reference_pose, expected_pose, atol=1e-6)
        # Independent camera projection of the same 25 mm axes used by the viewer.
        nodes = np.vstack((np.zeros(3), np.eye(3) * 0.025)) + expected_pose[:3, 3]
        pixels = nodes @ intrinsics.T
        np.testing.assert_allclose(reference["axes_xy"], pixels[:, :2] / pixels[:, 2:], atol=1e-5)
        np.testing.assert_allclose(
            anchor["camera_pose"], np.asarray(row["objects"]["object"]["pose"]) @ reference_pose, atol=1e-6
        )
    for index in range(2, 8):
        frame = replace(live, frame_id=index, source_time_s=float(index), available_time_s=float(index))
        row, _, _ = session.step(frame, measured_masks=(index, {"object": np.zeros_like(mask)}, 0.0))
        obj = row["objects"]["object"]
        assert obj["status"] == "metric_prediction"
        assert not obj["diagnostics"]["action_eligible"]
        np.testing.assert_allclose(np.asarray(obj["pose"])[:3, 3], [0.05, 0, 0], atol=1e-5)
        assert all(a["metric_source"] == "metric_prediction" for a in obj["anchors"])
        assert all(
            a["prediction_axes_xy"] is not None and a["prediction_pose"] is not None
            for a in row["objects"]["object"]["anchors"]
        )
        assert [a["id"] for a in row["objects"]["object"]["anchors"]] == ids
        assert len(session.recent) <= 3
    assert max(n for n, _ in session.model.calls) == 4
    assert len({im.data_ptr() for _, im in session.recent}) == 3
    with pytest.raises(ValueError, match="calibration"):
        session.step(
            replace(live, frame_id=9, source_time_s=9.0, available_time_s=9.0, intrinsics=intrinsics * 2),
            measured_masks=(9, {"object": shifted}, 0.0),
        )
    session.close()


def test_rgb_only_demo_segments_for_initialization_then_tracks_without_depth(tmp_path, monkeypatch):
    from lerobot.policies.flash import mose3_demo_session

    rgb = np.random.default_rng(4).integers(0, 255, (80, 120, 3), dtype=np.uint8)
    depth = np.zeros((80, 120), np.float32)
    intrinsics = np.array([[100.0, 0, 60], [0, 100.0, 40], [0, 0, 1]])
    mask = np.zeros(depth.shape, bool)
    mask[20:60, 25:65] = True

    class Source:
        prompts = {"object": "toy"}
        calls = 0

        def reset_tracking(self):
            pass

        def masks(self, frame):
            self.calls += 1
            assert self.calls <= 2, "Only reference and initial live selection may run SAM"
            return {"object": mask if frame.frame_id == 90 else np.roll(mask, 5, axis=1)}

    def forbidden(*args, **kwargs):
        pytest.fail("Native MoSE3 must not unproject depth or fit a metric body transform")

    monkeypatch.setattr(mose3_demo_session, "measured_motion", forbidden)
    monkeypatch.setattr(mose3_demo_session, "depth_points", forbidden)
    monkeypatch.setattr(mose3_demo_session, "rigid_fit", forbidden)
    source = Source()
    bundle = tmp_path / "reference.npz"
    np.savez(bundle, rgb=rgb, depth=depth, intrinsics=intrinsics)
    context = {"reference_frame": 90, "reference_key": "toy", "stage": {"name": "toy"}}
    session = MoSE3DemoSession(
        defaults(),
        source,
        IdentityImageModel(),
        bundle,
        context,
        graph=tracking_graph("mose3", rgbd_assistance=False),
    )
    references = session.context["landmarks"]
    expected_xy = np.array([a["xy"] for a in references]) + [5, 0]
    assert all(a["camera_pose"] is None and a["axes_xy"] is not None for a in references)
    for index in range(1, 8):
        live = RGBDFrame(
            index,
            np.roll(rgb, 5, axis=1),
            np.zeros_like(depth),
            intrinsics,
            1.0,
            np.eye(4),
            index,
            index,
            "live",
        )
        row, matches, masks = session.step(live)
        obj = row["objects"]["object"]
        np.testing.assert_allclose([a["xy"] for a in obj["anchors"]], expected_xy, atol=1e-4)
        assert [a["id"] for a in obj["anchors"]] == [a["id"] for a in references]
        assert obj["pose"] is None
        assert all(a["camera_pose"] is None and a["prediction_pose"] is not None for a in obj["anchors"])
        if index > 1:
            assert masks == {} and row["mask_ms"] == 0
        packet, _ = live_scene_result(live, session, row, masks, matches)
        size = struct.unpack("<I", packet[:4])[0]
        header = json.loads(packet[4 : 4 + size])
        assert header["capabilities"]["scene_3d"] is False
    assert source.calls == 2
    assert len(session.model.calls) == 9, "Two cropped initialization passes plus one pass per live frame"
    assert max(n for n, _ in session.model.calls) == 4
    session.close()


def test_assistance_can_change_without_replacing_demo_query_or_history(tmp_path):
    rgb = np.random.default_rng(4).integers(0, 255, (80, 120, 3), dtype=np.uint8)
    depth = np.ones((80, 120), np.float32)
    intrinsics = np.array([[100.0, 0, 60], [0, 100.0, 40], [0, 0, 1]])
    mask = np.zeros(depth.shape, bool)
    mask[20:60, 25:65] = True

    class Source:
        prompts = {"object": "toy"}
        calls = 0

        def reset_tracking(self):
            pass

        def masks(self, frame):
            self.calls += 1
            return {"object": mask if frame.frame_id == 90 else np.roll(mask, 5, axis=1)}

    bundle = tmp_path / "reference.npz"
    np.savez(bundle, rgb=rgb, depth=depth, intrinsics=intrinsics)
    context = {"reference_frame": 90, "reference_key": "toy", "stage": {"name": "toy"}}
    source = Source()
    session = MoSE3DemoSession(
        defaults(),
        source,
        IdentityImageModel(),
        bundle,
        context,
        graph=tracking_graph("mose3", rgbd_assistance=False),
    )
    query = session.queries
    for index, enabled in enumerate([False, True, False, True], 1):
        session.set_graph(tracking_graph("mose3", rgbd_assistance=enabled))
        live = RGBDFrame(
            index, np.roll(rgb, 5, axis=1), depth, intrinsics, 1, np.eye(4), index, index, "live"
        )
        row, _, _ = session.step(live)
        obj = row["objects"]["object"]
        if index == 1:
            ids = [a["id"] for a in obj["anchors"]]
            reference_image = session.live_reference_image
        assert session.queries is query and session.live_reference_image is reference_image
        assert [a["id"] for a in obj["anchors"]] == ids
        assert (obj["pose"] is not None) == enabled
        if enabled:
            np.testing.assert_allclose(np.asarray(obj["pose"])[:3, 3], [0.05, 0, 0], atol=1e-5)
        else:
            assert all(a["camera_pose"] is None for a in obj["anchors"])
        assert len(session.recent) == min(index - 1, 3)
    assert source.calls == 4  # Reference, initial live, and two assisted live frames.
    assert len(session.model.calls) == 6  # Two initialization passes, never restart matching.


def test_demo_model_keeps_all_image_edges_during_motion_loss_and_memory_retention(tmp_path):
    """Inspect actual model inputs, including pixels far outside every object mask."""

    class InspectModel(IdentityImageModel):
        confidence = 2.0
        seen_images = None

        def forward(self, images, query_frame_idx=0):
            self.seen_images = images.clone()
            result = super().forward(images, query_frame_idx)
            result["visibility_logits"].fill_(self.confidence)
            return result

    rgb = np.random.default_rng(4).integers(0, 255, (294, 518, 3), dtype=np.uint8)
    depth = np.zeros(rgb.shape[:2], np.float32)
    mask = np.zeros(depth.shape, bool)
    mask[100:180, 90:170] = True
    intrinsics = np.array([[400.0, 0, 259], [0, 400.0, 147], [0, 0, 1]])

    class Source:
        prompts = {"object": "toy"}

        def reset_tracking(self):
            pass

        def masks(self, frame):
            return {"object": mask}

    bundle = tmp_path / "reference.npz"
    np.savez(bundle, rgb=rgb, depth=depth, intrinsics=intrinsics)
    model = InspectModel()
    session = MoSE3DemoSession(
        defaults(),
        Source(),
        model,
        bundle,
        {"reference_frame": 90, "reference_key": "toy", "stage": {"name": "toy"}},
        graph=tracking_graph("mose3", rgbd_assistance=False),
        context_strategy="visible_memory",
    )
    expected = {90: torch.as_tensor(rgb).permute(2, 0, 1).float() / 255}
    for index in range(1, 8):
        image = np.roll(rgb, 35 * index, axis=1)
        # Different corner values identify each captured image independently of
        # the object; a moving crop or a stale frame cannot satisfy this check.
        image[:20, :20] = [index * 20, 0, 0]
        image[-20:, -20:] = [0, 0, index * 20]
        expected[index] = torch.as_tensor(image).permute(2, 0, 1).float() / 255
        model.confidence = 2.0 if index <= 2 or index == 7 else -2.0
        live = RGBDFrame(index, image, depth, intrinsics, 1.0, np.eye(4), index, index, "live")
        row, _, _ = session.step(
            live, measured_masks=(index, {"object": np.roll(mask, 35 * index, axis=1)}, 0.0)
        )
        if index > 1:  # The initial reverse match has its own two-image order.
            for tensor, fid in zip(model.seen_images[0], row["mose3"]["input_frame_ids"], strict=True):
                torch.testing.assert_close(tensor, expected[fid], rtol=0, atol=0)
            assert row["mose3"]["image_region"] == "full_frame"
        assert [a["id"] for a in row["objects"]["object"]["anchors"]] == [
            a["id"] for a in session.context["landmarks"]
        ]
        if index == 6:
            assert row["mose3"]["input_frame_ids"] == [1, 2, 5, 6]
    session.close()


def test_full_image_outputs_use_live_pixel_coordinates_when_camera_resolution_differs(tmp_path):
    rgb = np.random.default_rng(4).integers(0, 255, (80, 120, 3), dtype=np.uint8)
    mask = np.zeros(rgb.shape[:2], bool)
    mask[20:60, 25:65] = True
    intrinsics = np.array([[100.0, 0, 60], [0, 100.0, 40], [0, 0, 1]])

    class Source:
        def reset_tracking(self):
            pass

        def masks(self, frame):
            return {"object": mask}

    bundle = tmp_path / "reference.npz"
    np.savez(bundle, rgb=rgb, depth=np.zeros(mask.shape, np.float32), intrinsics=intrinsics)
    session = MoSE3DemoSession(
        defaults(),
        Source(),
        IdentityImageModel(),
        bundle,
        {"reference_frame": 90, "reference_key": "toy", "stage": {"name": "toy"}},
        graph=tracking_graph("mose3", rgbd_assistance=False),
    )
    live_rgb = np.repeat(np.repeat(rgb, 2, axis=0), 2, axis=1)
    live_mask = np.repeat(np.repeat(mask, 2, axis=0), 2, axis=1)
    live_k = intrinsics.copy()
    live_k[:2] *= 2
    live = RGBDFrame(
        1, live_rgb, np.zeros(live_mask.shape, np.float32), live_k, 1.0, np.eye(4), 1.0, 1.0, "live"
    )
    row, _, _ = session.step(live, measured_masks=(1, {"object": live_mask}, 0.0))
    source_xy = np.array([a["xy"] for a in session.context["landmarks"]])
    anchors = row["objects"]["object"]["anchors"]
    np.testing.assert_allclose([a["xy"] for a in anchors], (source_xy + 0.5) * 2 - 0.5, atol=1e-4)
    for anchor in anchors:
        np.testing.assert_allclose(anchor["prediction_axes_xy"][0], anchor["xy"], atol=1e-4)
    session.close()


def test_rgbd_initial_geometry_survives_failed_first_full_frame_prediction(tmp_path):
    class FirstLiveOccluded(IdentityImageModel):
        def forward(self, images, query_frame_idx=0):
            output = super().forward(images, query_frame_idx)
            if len(self.calls) == 3:
                output["visibility_logits"].fill_(-2)
            return output

    rgb = np.random.default_rng(8).integers(0, 255, (80, 120, 3), dtype=np.uint8)
    depth = np.ones(rgb.shape[:2], np.float32)
    mask = np.zeros_like(depth, dtype=bool)
    mask[20:60, 25:65] = True
    intrinsics = np.array([[100, 0, 60], [0, 100, 40], [0, 0, 1]])
    source = SimpleNamespace(reset_tracking=lambda: None, masks=lambda frame: {"object": mask})
    bundle = tmp_path / "demo.npz"
    np.savez(bundle, rgb=rgb, depth=depth, intrinsics=intrinsics)
    model = FirstLiveOccluded()
    session = MoSE3DemoSession(
        defaults(),
        source,
        model,
        bundle,
        {"reference_key": "demo", "reference_frame": 90, "stage": {"name": "toy"}},
        graph=tracking_graph("mose3", rgbd_assistance=True),
    )
    for number in (1, 2):
        frame = RGBDFrame(number, rgb, depth, intrinsics, 1, np.eye(4), number, number, "live")
        row, _, _ = session.step(frame, measured_masks=(number, {"object": mask}, 0.0))
        assert session.initialized and session.metric_reference is not None
        np.testing.assert_allclose(session.metric_reference["pose"].cpu(), np.eye(4), atol=1e-5)
        assert session.live_reference_frame == 1
        assert session.initial_mapping["geometry"]["source"] == "external_depth"
    assert row["objects"]["object"]["status"] == "depth_supported"
    assert len(model.calls) == 4  # No rematching after the one-frame visibility failure.
    session.close()

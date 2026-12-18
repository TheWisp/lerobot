"""Exercise the RGB prediction → metric RGB-D → saved display boundary."""

import json
import struct
import sys
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from lerobot.gui.flash_live_scene import live_scene_result
from lerobot.policies.flash import mose3_session
from lerobot.policies.flash.live_tracking import load_tracking_model, make_live_session
from lerobot.policies.flash.observations import RGBDFrame
from lerobot.policies.flash.surface_session_config import defaults
from lerobot.policies.flash.tracking_graph import tracking_graph


def _mock_mose3_checkpoint(tmp_path, monkeypatch, *, missing_weight=False):
    pytest.importorskip("accelerate")
    import huggingface_hub
    from safetensors.torch import save_file

    empty = []

    class TinyModel(torch.nn.Module):
        def __init__(self, track_start_layer, rigidity_emb_dim):
            super().__init__()
            self.proj = torch.nn.Linear(track_start_layer, rigidity_emb_dim)
            self.register_buffer("scale", torch.tensor(2.0))
            empty.append(self.proj.weight.is_meta)

        def cuda(self):
            assert not any(t.is_meta for t in self.state_dict().values())
            return self

        def forward(self, x):
            return self.proj(x) * self.scale

    (tmp_path / "config.json").write_text(json.dumps({"track_start_layer": 2, "rigidity_emb_dim": 3}))
    weights = {
        "proj.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        "proj.bias": torch.tensor([7.0, 8.0, 9.0]),
        "scale": torch.tensor(0.5),
    }
    if missing_weight:
        del weights["proj.bias"]
    save_file(weights, str(tmp_path / "model.safetensors"))

    def cached_file(repo_id, filename, revision, local_files_only=False):
        assert repo_id == "mose3-tracker/MoSE3" and revision == mose3_session.MODEL_REVISION
        assert local_files_only, "A complete pinned cache must not make network requests"
        return str(tmp_path / filename)

    monkeypatch.setitem(sys.modules, "mose3.models.mose3", SimpleNamespace(MoSE3=TinyModel))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", cached_file)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    return empty


@pytest.mark.parametrize("missing_weight", [False, True])
def test_loader_uses_checkpoint_without_random_initialization(tmp_path, monkeypatch, missing_weight):
    empty = _mock_mose3_checkpoint(tmp_path, monkeypatch, missing_weight=missing_weight)
    if missing_weight:
        with pytest.raises(RuntimeError, match="Missing key"):
            mose3_session.load_model()
    else:
        stages = []
        model = mose3_session.load_model(stages.append)
        torch.testing.assert_close(model(torch.tensor([2.0, 3.0])), torch.tensor([7.5, 13.0, 18.5]))
        assert not model.training
        assert stages[-1] == "Moving MoSE3 to GPU…"
    assert empty == [True], "Checkpoint loading must skip random initialization of real parameters"


@pytest.mark.parametrize(
    "config,native_bf16,accelerated",
    [
        ({}, True, True),
        ({"mose3_gpu_acceleration": True}, True, True),
        ({"mose3_gpu_acceleration": False}, True, False),
        ({"mose3_gpu_acceleration": True}, False, False),
    ],
)
def test_live_acceleration_requires_preference_and_native_bf16(
    tmp_path, monkeypatch, config, native_bf16, accelerated
):
    _mock_mose3_checkpoint(tmp_path, monkeypatch)
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(
        torch.cuda, "is_bf16_supported", lambda including_emulation=True: native_bf16 or including_emulation
    )
    prepared = []
    monkeypatch.setattr(mose3_session, "_prepare_live_inference", prepared.append)

    model = load_tracking_model("mose3", config)

    assert prepared == ([model] if accelerated else [])


class ProjectiveModel(torch.nn.Module):
    """An independent pinhole scene: a plane at 1 m moves right by 2 sensor pixels."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.visible = True
        self.inputs = []

    def forward(self, images, query_frame_idx):
        _, count, _, height, width = images.shape
        assert query_frame_idx == 0
        self.inputs.append(images[0, :, 0, 0, 0].mul(255).round().int().tolist())
        yy, xx = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        uv = torch.stack((xx + 0.5, yy + 0.5), -1).float().repeat(1, count, 1, 1, 1)
        uv[:, 1:, ..., 0] += 2 * width / 96
        centered = uv - torch.tensor([width, height]) / 2
        xyz = torch.cat((centered / 80, torch.ones_like(centered[..., :1])), -1)
        emb = torch.zeros(1, count, height, width, 4)
        emb[..., 0] = 1
        return {
            "tracks_local": xyz,
            "tracks_pix_norm": centered / (np.hypot(width, height) / 2),
            "visibility_logits": torch.full((1, count, height, width), 1.0 if self.visible else -1.0),
            "rigidity_emb": emb,
            "track_focal": torch.tensor([[80, 80]]),
        }


def scene(number):
    frame = RGBDFrame(
        number,
        np.full((64, 96, 3), number, np.uint8),
        np.full((64, 96), 1000, np.uint16),
        np.array([[120, 0, 48], [0, 120, 32], [0, 0, 1]], float),
        0.001,
        np.eye(4),
        float(number),
        float(number) + 0.01,
        "calibration",
    )
    mask = np.zeros((64, 96), bool)
    mask[12:52, 16:80] = True
    return frame, (number, {"object": mask}, 0.0)


@pytest.mark.parametrize("strategy", ["recent", "visible_memory"])
@pytest.mark.parametrize("window_images", [2, 4, 8])
def test_visible_memory_reaches_model_without_replacing_original_query(monkeypatch, strategy, window_images):
    class VisibilityModel(ProjectiveModel):
        confidence = 2.0

        def forward(self, images, query_frame_idx):
            output = super().forward(images, query_frame_idx)
            output["visibility_logits"].fill_(self.confidence)
            return output

    monkeypatch.setattr(mose3_session, "MODEL_LONG_EDGE", 56)
    model = VisibilityModel()
    session = mose3_session.MoSE3Session(
        defaults(),
        SimpleNamespace(prompts={"object": "toy"}),
        model,
        graph=tracking_graph("mose3", rgbd_assistance=False),
        context_strategy=strategy,
        window_images=window_images,
    )
    captured = []
    session.input_debug = SimpleNamespace(
        capture=lambda images, ids, **metadata: captured.append(
            ([int(image[0, 0, 0].mul(255).round()) for image in images], list(ids), metadata)
        )
    )
    identities = None
    keeps_memory = strategy == "visible_memory" and window_images >= 4
    for number in range(1, window_images + 7):
        model.confidence = 2.0 if number <= 3 else 0.5 if number == 4 else -2.0
        frame, measured = scene(number)
        row, _, _ = session.step(frame, measured_masks=measured)
        assert captured[-1][0] == model.inputs[-1] == captured[-1][1]
        assert model.inputs[-1] == sorted(set(model.inputs[-1]))
        assert model.inputs[-1][-1] == number
        assert captured[-1][2]["query_source"] == "live_reference"
        ids = [a["id"] for a in row["objects"]["object"]["anchors"]]
        identities = ids if identities is None else identities
        assert ids == identities
        memory = row["mose3"]["memory_decision"]
        if number == 1:
            initial = row["mose3"]["initial_queries"]["objects"]["object"]
            assert initial["model_query_xy"] == session.objects["object"]["pixels"].tolist()
        else:
            assert "initial_queries" not in row["mose3"]
        if keeps_memory and number >= 4:
            assert memory["reason"] == "landmark_checks_failed"
            assert memory["before_frame_id"] == memory["after_frame_id"] == 3
            assert not any(a["memory_checks"]["confident"] for a in row["objects"]["object"]["anchors"])
        if number >= window_images + 3:
            expected = (
                [1, 3, *range(number - window_images + 3, number + 1)]
                if keeps_memory
                else [1, *range(number - window_images + 2, number + 1)]
            )
            assert model.inputs[-1] == expected == row["mose3"]["input_frame_ids"]
    assert row["mose3"]["memory_frame_id"] == (3 if keeps_memory else None)
    session.close()
    assert session.context_images.memory is None


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(mose3_session, "MODEL_LONG_EDGE", 56)
    source = SimpleNamespace(prompts={"object": "gamepad"})
    return make_live_session("mose3", defaults(), source, ProjectiveModel())


@pytest.mark.parametrize("context_ids", [[], [3, 2, 4], [2, 2, 4], [0, 2, 4], [1, 2, 4], [2, 3], [2, 4, 5]])
def test_invalid_live_window_never_reaches_model(session, monkeypatch, context_ids):
    for number in range(1, 4):
        frame, measured = scene(number)
        session.step(frame, measured_masks=measured)
    calls = len(session.model.inputs)
    images = [(number, session._image_tensor(scene(number)[0].rgb)) for number in context_ids]
    # Simulate an ordering/selection regression after the append-time check.
    monkeypatch.setattr(session.context_images, "inputs", lambda: images)
    frame, measured = scene(4)
    with pytest.raises(AssertionError, match="strictly chronological.*current frame 4"):
        session.step(frame, measured_masks=measured)
    assert len(session.model.inputs) == calls


@pytest.mark.parametrize("radius,valid_depth", [(6, True), (2, True), (6, False)])
def test_small_stud_keeps_depth_and_minimum_support_requirements(session, radius, valid_depth):
    frame, _ = scene(1)
    mask = np.zeros(frame.depth.shape, np.uint8)
    cv2.circle(mask, (48, 32), radius, 1, -1)
    if not valid_depth:
        frame = replace(frame, depth=np.zeros_like(frame.depth))
    initialized = session._initialize(frame, {"object": mask.astype(bool)})
    assert initialized == (radius == 6 and valid_depth)
    if initialized:
        obj = session.objects["object"]
        pixels = (obj["pixels"] + 0.5) * session.scale - 0.5
        ix = np.rint(pixels).astype(int)
        assert mask[ix[:, 1], ix[:, 0]].all(), "Do not enlarge a stud into the whole Lego block"
        pose, details = session._metric_pose(frame, mask, obj, pixels, np.ones(len(pixels), bool))
        np.testing.assert_allclose(pose, np.eye(4), atol=1e-6)
        assert details["inliers"] >= session.config.registration_min_inliers


@pytest.mark.parametrize("window_images", [None, 2, 4, 8])
def test_known_motion_keeps_reference_ids_bounds_history_and_serializes_metric_anchors(
    session, window_images
):
    if window_images is not None:
        session = mose3_session.MoSE3Session(
            defaults(), session.mask_source, session.model, window_images=window_images
        )
    expected_limit = 4 if window_images is None else window_images
    first, measured = scene(1)
    initial, _, _ = session.step(first, measured_masks=measured)
    query = initial["objects"]["object"]["anchors"]
    for number in range(2, 13):
        frame, measured = scene(number)
        row, matches, masks = session.step(frame, measured_masks=measured)
        obj = row["objects"]["object"]
        pose = np.asarray(obj["pose"])
        # 2 pixels / fx=120 at 1 m. Not model-native scale (which uses fx=80).
        np.testing.assert_allclose(pose[:3, :3], np.eye(3), atol=1e-6)
        np.testing.assert_allclose(pose[:3, 3], [2 / 120, 0, 0], atol=1e-6)
        assert [a["id"] for a in obj["anchors"]] == [a["id"] for a in query]
        for anchor, reference in zip(obj["anchors"], query, strict=True):
            np.testing.assert_allclose(np.subtract(anchor["xy"], reference["xy"]), [2, 0], atol=1e-5)
            assert anchor["axes_xy"] is not None
            assert anchor["camera_pose"] is not None
        assert session.model.inputs[-1] == [1, *range(max(2, number - expected_limit + 2), number + 1)]
        assert row["mose3"]["input_frame_ids"] == session.model.inputs[-1]
        assert row["mose3"]["window_limit"] == expected_limit
    packet, summary = live_scene_result(frame, session, row, masks, matches)
    size = struct.unpack("<I", packet[:4])[0]
    header = json.loads(packet[4 : 4 + size])
    assert header["frame"] == frame.frame_id
    assert header["mose3"]["input_frame_ids"] == session.model.inputs[-1]
    assert header["objects"]["object"]["anchors"] == row["objects"]["object"]["anchors"]
    assert header["capabilities"]["anchors"] and not header["capabilities"]["groups"]
    assert not header["objects"]["object"]["diagnostics"]["action_eligible"]


@pytest.mark.parametrize("missing", ["visibility", "mask", "depth"])
def test_unsupported_predictions_never_use_occluder_depth_for_metric_pose(session, missing):
    frame, measured = scene(1)
    initial, _, _ = session.step(frame, measured_masks=measured)
    initial_ids = [a["id"] for a in initial["objects"]["object"]["anchors"]]
    frame, measured = scene(2)
    if missing == "visibility":
        session.model.visible = False
        # A nearer occluder has valid depth but does not measure the hidden object.
        frame = replace(frame, depth=np.full_like(frame.depth, 500))
    elif missing == "mask":
        measured[1]["object"][:] = False
    else:
        frame = replace(frame, depth=np.zeros_like(frame.depth))
    row, _, _ = session.step(frame, measured_masks=measured)
    obj = row["objects"]["object"]
    assert obj["status"] == "metric_prediction"
    assert obj["diagnostics"]["geometry_source"] == "metric_prediction"
    assert obj["diagnostics"]["visible_depth_points"] == 0
    # The hidden object stays at its model-predicted, initial-depth-grounded
    # position. The nearer occluder must not pull it forward by half a metre.
    np.testing.assert_allclose(np.asarray(obj["pose"])[:3, 3], [2 / 120, 0, 0], atol=1e-6)
    assert [a["id"] for a in obj["anchors"]] == initial_ids
    assert len(initial_ids) == 1  # The uniform reference has one honest coverage fallback.
    assert all(a["metric_source"] == "metric_prediction" and a["xy"] is not None for a in obj["anchors"])
    assert not obj["diagnostics"]["action_eligible"]
    # Returning valid measurements must actually restore metric anchors.
    session.model.visible = True
    frame, measured = scene(3)
    row, _, _ = session.step(frame, measured_masks=measured)
    assert row["objects"]["object"]["pose"] is not None


def test_rejects_mismatched_frames_and_calibration(session):
    frame, measured = scene(1)
    with pytest.raises(ValueError, match="same camera frame"):
        session.step(frame, measured_masks=(2, measured[1], 0))
    session.step(frame, measured_masks=measured)
    with pytest.raises(ValueError, match="increasing capture"):
        session.step(frame, measured_masks=measured)
    frame, measured = scene(2)
    with pytest.raises(ValueError, match="calibration changed"):
        session.step(replace(frame, intrinsics=frame.intrinsics * 2), measured_masks=measured)


def test_live_assistance_keeps_query_pixels_and_initial_camera_coordinates(session):
    from lerobot.policies.flash.tracking_graph import tracking_graph

    session.set_graph(tracking_graph("mose3", rgbd_assistance=False))
    first, measured = scene(1)
    initial, _, _ = session.step(first, measured_masks=measured)
    reference = session.reference
    pixels = session.objects["object"]["pixels"].copy()
    ids = [a["id"] for a in initial["objects"]["object"]["anchors"]]
    for index, enabled in enumerate([True, False, True], 2):
        session.set_graph(tracking_graph("mose3", rgbd_assistance=enabled))
        frame, measured = scene(index)
        row, _, _ = session.step(frame, measured_masks=measured if enabled else (index, {}, 0.0))
        obj = row["objects"]["object"]
        assert session.reference is reference
        np.testing.assert_array_equal(session.objects["object"]["pixels"], pixels)
        assert [a["id"] for a in obj["anchors"]] == ids
        assert (obj["pose"] is not None) == enabled
        if enabled:
            np.testing.assert_allclose(np.asarray(obj["pose"])[:3, 3], [2 / 120, 0, 0], atol=1e-6)
        assert row["mose3"]["input_frame_ids"] == list(range(1, index + 1))


def test_unassisted_output_is_native_and_never_reads_depth(session, monkeypatch):
    from lerobot.policies.flash.tracking_graph import tracking_graph

    session.graph = tracking_graph("mose3", rgbd_assistance=False)
    calls = []

    def masks(frame):
        calls.append(frame.frame_id)
        assert len(calls) == 1, "SAM must stop after initialization"
        return scene(frame.frame_id)[1][1]

    def forbidden(*args, **kwargs):
        pytest.fail("Unassisted MoSE3 must not read depth or fit a metric pose")

    session.mask_source.masks = masks
    monkeypatch.setattr(session, "_metric_pose", forbidden)
    monkeypatch.setattr(session, "_reference_tensors", forbidden)
    monkeypatch.setattr(session, "_usable", forbidden)
    depth_reader = RGBDFrame.metric_depth
    monkeypatch.setattr(RGBDFrame, "metric_depth", forbidden)
    for number in range(1, 5):
        frame, _ = scene(number)
        row, matches, masks_out = session.step(
            frame if number == 1 else replace(frame, depth=np.zeros_like(frame.depth))
        )
        obj = row["objects"]["object"]
        assert obj["status"] == "rgb_prediction" and obj["pose"] is None
        assert all(a["prediction_pose"] is not None and a["camera_pose"] is None for a in obj["anchors"])
        queries = session.objects["object"]["pixels"][session.objects["object"]["anchors"]]
        # Independent pinhole scene: two camera pixels right after the initial frame.
        expected_xy = (queries + 0.5) * session.scale - 0.5
        expected_xy[:, 0] += 0 if number == 1 else 2
        np.testing.assert_allclose([a["xy"] for a in obj["anchors"]], expected_xy, atol=1e-5)
        for anchor in obj["anchors"]:
            native = np.asarray(anchor["prediction_pose"])[:3, 3]
            projected = (native[:2] / native[2] * 80 + session.size / np.array([2, 2])) * session.scale - 0.5
            np.testing.assert_allclose(anchor["prediction_axes_xy"][0], projected, atol=1e-5)
            np.testing.assert_allclose(anchor["axes_xy"], anchor["prediction_axes_xy"], atol=0)
            assert anchor["visible"] == anchor["prediction_visible"]
        if number > 1:
            assert masks_out == {} and row["mask_ms"] == 0
    monkeypatch.setattr(RGBDFrame, "metric_depth", depth_reader)
    packet, _ = live_scene_result(frame, session, row, masks_out, matches)
    size = struct.unpack("<I", packet[:4])[0]
    header = json.loads(packet[4 : 4 + size])
    assert not any(header["capabilities"][key] for key in ("depth", "scene_3d", "metric_pose"))
    assert set(header["graph"]["nodes"]) == {"rgb", "selection_mask", "queries", "mose3", "local_motion"}


def test_live_display_prefers_textured_pixels_and_only_selects_once(session, monkeypatch):
    frame, measured = scene(1)
    rgb = np.full_like(frame.rgb, 100)
    rng = np.random.default_rng(43)
    for x, y in ((30, 25), (60, 25), (45, 40)):
        rgb[y - 4 : y + 5, x - 4 : x + 5] = rng.integers(0, 256, (9, 9, 3), dtype=np.uint8)
    calls = []
    original = mose3_session.select_landmarks

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(mose3_session, "select_landmarks", counted)
    initial, _, _ = session.step(replace(frame, rgb=rgb), measured_masks=measured)
    anchors = initial["objects"]["object"]["anchors"]
    for anchor in anchors:
        assert anchor["selection"]["feature_backed"]
        x, y = np.rint(anchor["xy"]).astype(int)
        assert np.ptp(rgb[y - 3 : y + 4, x - 3 : x + 4].astype(int)) > 100
    frame, measured = scene(2)
    later, _, _ = session.step(frame, measured_masks=measured)
    assert calls == [1], "Tracking frames must reuse the initial selection even when texture disappears"
    assert [a["id"] for a in later["objects"]["object"]["anchors"]] == [a["id"] for a in anchors]


def test_all_pose_modes_preserve_identical_native_model_outputs(session):
    from copy import deepcopy

    session.set_graph(tracking_graph("mose3", pose_mode="native"))
    frame, masks = scene(1)
    session.step(frame, measured_masks=masks)
    native = []
    for mode in ("native", "model", "rgbd"):
        current = deepcopy(session)
        current.set_graph(tracking_graph("mose3", pose_mode=mode))
        frame, masks = scene(2)
        result, _, _ = current.step(frame, measured_masks=masks if mode == "rgbd" else (2, {}, 0))
        obj = result["objects"]["object"]
        assert (obj["pose"] is not None) == (mode != "native")
        native.append(
            [
                {
                    key: a[key]
                    for key in ("id", "xy", "prediction_axes_xy", "prediction_pose", "prediction_visible")
                }
                for a in obj["anchors"]
            ]
        )
    assert native[0] == native[1] == native[2]


def test_native_display_does_not_reconcile_model_fields_by_shifting_axes(session, monkeypatch):
    forward = session.model.forward

    def disagreeing_output(*args, **kwargs):
        output = forward(*args, **kwargs)
        height, width = output["tracks_local"].shape[2:4]
        output["tracks_pix_norm"][..., 0] += 3 / (np.hypot(width, height) / 2)
        return output

    # Keep an inconsistency in the model output visible instead of correcting it
    # in the renderer. Independent 2D/3D sampling can also disagree at depth edges.
    monkeypatch.setattr(session.model, "forward", disagreeing_output)
    session.set_graph(tracking_graph("mose3", pose_mode="native"))
    for number in (1, 2):
        frame, masks = scene(number)
        row, _, _ = session.step(frame, measured_masks=masks)
    for anchor in row["objects"]["object"]["anchors"]:
        np.testing.assert_allclose(
            np.asarray(anchor["xy"]) - anchor["prediction_axes_xy"][0], [3 * session.scale[0], 0], atol=1e-5
        )
        native = np.asarray(anchor["prediction_pose"])[:3, 3]
        projected = (native[:2] / native[2] * 80 + np.array(session.size) / 2) * session.scale - 0.5
        np.testing.assert_allclose(anchor["prediction_axes_xy"][0], projected, atol=1e-5)


def test_enabling_depth_uses_selected_provider_for_preserved_reference(session):
    from lerobot.policies.flash.tracking_graph import tracking_graph

    session.set_graph(tracking_graph("mose3", rgbd_assistance=False))
    first, measured = scene(1)
    session.step(first, measured_masks=measured)
    original_queries = session.objects["object"]["pixels"].copy()
    calls = []

    def selected_depth(frame):
        calls.append(frame.frame_id)
        return replace(frame, depth=frame.depth * 2)

    session.set_graph(tracking_graph("mose3", rgbd_assistance=True), reference_frame_transform=selected_depth)
    current, measured = scene(2)
    current = replace(current, depth=current.depth * 2)
    result, _, _ = session.step(current, measured_masks=measured)
    assert calls == [first.frame_id]
    np.testing.assert_array_equal(original_queries, session.objects["object"]["pixels"])
    np.testing.assert_allclose(
        np.asarray(result["objects"]["object"]["pose"])[:3, 3], [4 / 120, 0, 0], atol=1e-6
    )


@pytest.mark.parametrize("mode", ["model", "native"])
def test_flow_uses_visible_model_points_between_frames_without_masks(session, mode):
    from lerobot.policies.flash.pose_flow import PoseFlow

    session.graph = tracking_graph("mose3", pose_mode=mode)
    first, masks = scene(1)
    session.step(first, measured_masks=masks)
    frame, _ = scene(2)
    rgb = np.random.default_rng(12).integers(0, 256, frame.rgb.shape, dtype=np.uint8)
    frame = replace(frame, rgb=rgb)
    points = {}
    row, _, masks = session.step(frame, measured_masks=(2, {}, 0), flow_points=points)
    assert not masks and len(points["object"]) >= 6
    obj = row["objects"]["object"]
    original = json.dumps(obj)
    flow = PoseFlow()
    native = mode == "native"
    flow.reset(frame, row, masks, points=points, native=native)
    next_frame, _ = scene(3)
    moved = flow.advance(replace(next_frame, rgb=np.roll(rgb, 2, axis=1)))["objects"]["object"]
    assert moved["affine"] is not None
    assert json.dumps(obj) == original
    assert (moved["pose"] is None) == native
    for before, after in zip(obj["anchors"], moved["anchors"], strict=True):
        if native:
            assert after["camera_pose"] is None
            assert after["prediction_axes_xy"][0][0] == pytest.approx(
                before["prediction_axes_xy"][0][0] + 2, abs=0.1
            )
        else:
            delta = np.array(after["camera_pose"]) - before["camera_pose"]
            assert delta[0, 3] == pytest.approx(2 / 120, abs=0.001)
            assert delta[2, 3] == 0

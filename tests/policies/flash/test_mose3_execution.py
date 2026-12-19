"""Recorded RGB-D -> MoSE3 stage handoff -> real robot FK/IK -> simulated motor loop."""

import json
from dataclasses import replace
from threading import Event
from time import perf_counter, sleep

import numpy as np
import pytest

from lerobot.datasets.camera_calibration import attach_robot_geometry
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.flash.appearance import Sam3MaskSource
from lerobot.policies.flash.demo_document import DemoKeyframe, DemoObject, load_document, save_document
from lerobot.policies.flash.demo_execution import plan_demo_range
from lerobot.policies.flash.demo_live_worker import ExecutionLoop, make_demo_tracker
from lerobot.policies.flash.demo_tracking import DemoFrames
from lerobot.policies.flash.mose3_execution import compile_mose3_demo, validate_references
from lerobot.policies.flash.surface_session_config import defaults
from tests.policies.flash.test_demo_execution import ready_state, robot  # noqa: F401
from tests.policies.flash.test_mose3_demo_preview import IdentityImageModel


@pytest.fixture
def mose3_episode(tmp_path, robot, request):  # noqa: F811
    model = robot.cartesian_model()
    names = [*model.joint_names, model.gripper]
    intrinsics = {"width": 120, "height": 80, "fx": 100, "fy": 100, "cx": 60, "cy": 40}
    features = {
        key: {"dtype": "float32", "shape": (7,), "names": names} for key in ("observation.state", "action")
    }
    video = getattr(request, "param", False)
    features["observation.images.camera"] = {
        "dtype": "video" if video else "image",
        "shape": (80, 120, 3),
        "names": ["height", "width", "channels"],
        "info": {"camera": {"intrinsics": intrinsics}},
    }
    features["observation.images.camera_depth"] = {
        "dtype": "image",
        "shape": (80, 120, 1),
        "names": ["height", "width", "channels"],
        "info": {
            "is_depth_map": True,
            "depth_unit": "mm",
            "camera": {"intrinsics": intrinsics, "aligned_to": "observation.images.camera"},
        },
    }
    ds = LeRobotDataset.create(
        "test/mose3-actions", root=tmp_path / "episode", fps=30, features=features, use_videos=video
    )
    attach_robot_geometry(ds.meta, robot)
    state = ready_state(model)
    state[model.gripper] = 10
    for _ in range(5):
        ds.add_frame(
            {
                "task": "move",
                "observation.state": np.array([state[n] for n in names], np.float32),
                "action": np.array([state[n] for n in names], np.float32),
                "observation.images.camera": np.random.default_rng(8).integers(
                    0, 255, (80, 120, 3), dtype=np.uint8
                ),
                "observation.images.camera_depth": np.full((80, 120, 1), 400, np.uint16),
            }
        )
    ds.save_episode()
    ds.finalize()
    ds = LeRobotDataset("test/mose3-actions", root=ds.root)
    doc, _ = load_document(ds, 0)
    doc.objects = [DemoObject(id="object_1", name="toy")]
    doc.keyframes = [
        DemoKeyframe(frame=i, reference="world" if i in (0, 2) else "object_1") for i in (0, 1, 2, 4)
    ]
    return ds, save_document(ds, 0, doc)


class MaskAdapter:
    def set_camera(self, camera):
        pass

    def set_control(self, control):
        self.prompt = control.get("prompt", getattr(self, "prompt", "toy"))
        if "click_name" in control:
            self.prompt = next(iter(control["click_name"].values()))

    def reset(self):
        pass

    def segment(self, rgb):
        if not rgb.any():
            return {}
        mask = np.zeros(rgb.shape[:2], bool)
        mask[15:65, 20:100] = True
        return {self.prompt: mask}


def make_tracker(plan, directory, current):
    source = Sam3MaskSource({"object": "toy"}, camera_id="camera", adapter_factory=lambda **_: MaskAdapter())
    return make_demo_tracker(plan, directory, source, IdentityImageModel(), None, None, current)


@pytest.mark.parametrize("window_images", [4, 8])
@pytest.mark.parametrize("assistance", [True, False])
def test_stage_handoff_reaches_motor_dispatch_without_physical_io(
    mose3_episode,
    robot,  # noqa: F811
    tmp_path,
    window_images,
    assistance,
):
    ds, doc = mose3_episode
    plan = compile_mose3_demo(ds, 0, doc, robot, "camera", tmp_path, defaults(), "sensor")
    plan["rgbd_assistance"] = assistance
    plan["mose3_pose_mode"] = "rgbd" if assistance else "model"
    plan["tracking_options"] = {"mose3_window_images": window_images, "retain_visible_frame": True}
    with pytest.raises(ValueError, match="Resolve recorded MoSE3 motion"):
        ExecutionLoop(plan, robot, tmp_path, Event(), simulate=True)
    loop = None
    tracker = make_tracker(plan, tmp_path, lambda: loop.current_keyframe() if loop else None)
    loop = ExecutionLoop(plan, robot, tmp_path, Event(), simulate=True)
    session = tracker.sessions["object_1"]
    recorded = next(iter(DemoFrames(ds, 0, doc)))
    np.testing.assert_allclose(recorded.metric_depth(), 0.4, atol=1e-6)
    seen = set()
    predicted = False
    loop.start()
    deadline = perf_counter() + 10
    try:
        i = 100
        while loop.status != "complete" and not loop.error and perf_counter() < deadline:
            now = perf_counter()
            frame = replace(
                recorded,
                frame_id=i,
                source_time_s=now,
                available_time_s=now,
                rgb=recorded.rgb if i == 100 else np.zeros_like(recorded.rgb),
                depth=recorded.depth if assistance else np.zeros_like(recorded.depth),
            )
            row, _, _ = tracker.step(frame)
            loop.observe(frame, row)
            for obj in row["objects"].values():
                if obj["status"] in {"depth_supported", "metric_prediction"}:
                    seen.add(obj["reference_key"])
                    predicted |= obj["status"] == "metric_prediction"
                    assert tracker.sessions["object_1"] is session
                    assert session.context_images.window_images == window_images
                    assert session.context_images.strategy == "visible_memory"
            i += 1
            sleep(0.01)
        assert loop.error is None
        assert loop.status == "complete"
        assert loop.commands_sent >= len(doc.keyframes)
        assert predicted, "Occluded stages must consume the persistent model prediction"
        assert seen == {stage["context"]["reference_key"] for stage in plan["stages"]}
        assert len(seen) == 2, "Stage coordinates differ while the object's query identities persist"
        assert loop.stop_event.wait(2.5), "Completed runs must stop themselves after final capture"
        loop.thread.join(timeout=1)
        assert not loop.thread.is_alive()
        robot.connect.assert_not_called()
        robot.send_action.assert_not_called()
    finally:
        loop.close()
        tracker.close()


@pytest.mark.parametrize("fault", [None, "wrong_stage", "stale", "rgb_only", "ineligible"])
def test_planner_requires_current_metric_evidence_for_the_exact_stage(mose3_episode, robot, tmp_path, fault):  # noqa: F811
    ds, doc = mose3_episode
    plan = compile_mose3_demo(ds, 0, doc, robot, "camera", tmp_path, defaults(), "sensor")
    key = plan["keyframes"][1]
    pose = np.eye(4)
    pose[0, 3] = 0.003
    obj = {
        "pose": pose.tolist(),
        "status": "depth_supported",
        "reference_key": key["reference_key"],
        "source_time_s": 10.0,
        "diagnostics": {"action_eligible": True},
    }
    if fault == "wrong_stage":
        obj["reference_key"] = plan["keyframes"][3]["reference_key"]
    elif fault == "stale":
        obj["source_time_s"] = 8.0
    elif fault == "rgb_only":
        obj["status"] = "rgb_prediction"
    elif fault == "ineligible":
        obj["diagnostics"]["action_eligible"] = False
    model = robot.cartesian_model()
    if fault:
        with pytest.raises(ValueError, match="needs a pose"):
            plan_demo_range(plan, model, 1, key["state"], {"object_1": obj}, 10.1)
    else:
        result = plan_demo_range(plan, model, 1, key["state"], {"object_1": obj}, 10.1)
        camera = np.asarray(plan["base_from_camera"])
        demo_tool = model.forward(key["state"])
        np.testing.assert_allclose(key["demo_tool"], np.linalg.inv(camera) @ demo_tool, atol=1e-8)
        expected = camera @ pose @ np.linalg.inv(camera) @ demo_tool
        np.testing.assert_allclose(result.target, expected, atol=1e-8)
        np.testing.assert_allclose(result.actions[-1].tool_target, expected, atol=1e-8)


def test_saved_stage_integrity_and_provider_version(mose3_episode, robot, tmp_path):  # noqa: F811
    ds, doc = mose3_episode
    plan = compile_mose3_demo(ds, 0, doc, robot, "camera", tmp_path, defaults(), "sensor")
    validate_references(plan, tmp_path)
    plan["pipeline_version"] = -1  # Surface invalidation is independent.
    validate_references(plan, tmp_path)
    saved = json.loads(json.dumps(plan))
    saved["tracking_protocol"]["version"] = -1
    with pytest.raises(ValueError, match="code changed"):
        validate_references(saved, tmp_path)
    (tmp_path / plan["stages"][0]["bundle"]).write_bytes(b"replaced")
    with pytest.raises(ValueError, match="reference changed"):
        validate_references(plan, tmp_path)


def test_later_missing_reference_fails_factory_before_execution(mose3_episode, robot, tmp_path):  # noqa: F811
    ds, doc = mose3_episode
    doc.objects.append(DemoObject(id="object_2", name="ring"))
    doc.keyframes[-1].reference = "object_2"
    plan = compile_mose3_demo(ds, 0, doc, robot, "camera", tmp_path, defaults(), "sensor")

    class MissingSecondReference(MaskAdapter):
        calls = 0

        def segment(self, rgb):
            self.calls += 1
            return super().segment(rgb) if self.calls == 1 else {}

    adapter = MissingSecondReference()
    source = Sam3MaskSource({"object": "toy"}, camera_id="camera", adapter_factory=lambda **_: adapter)
    with pytest.raises(ValueError, match="Stage 4, frame 0"):
        make_demo_tracker(
            plan, tmp_path, source, IdentityImageModel(), None, None, lambda: plan["keyframes"][0]
        )
    robot.connect.assert_not_called()
    robot.send_action.assert_not_called()


def test_demo_clicks_do_not_block_live_detection(mose3_episode, robot, tmp_path):  # noqa: F811
    """Keep SAM's real click memory and prompt selection, replacing only model inference."""
    import torch

    from lerobot.overlays.adapters import ConceptMaskAdapter, Sam3TrackByDetectionAdapter

    class Adapter(Sam3TrackByDetectionAdapter):
        def __init__(self):
            ConceptMaskAdapter.__init__(self, device="cpu")
            self._torch = torch
            self._tracks = {}

        def _pv(self, frame):
            return None

        def _mask_from_prompt(self, pv, h, w, *, points):
            x = int(points[0][0])
            mask = np.zeros((h, w), dtype=bool)
            mask[15:65, x - 20 : x + 20] = True
            return mask

        def _seed(self, track, seeds, pv, h, w):
            track.update(masks=seeds, scores=dict.fromkeys(seeds, 1.0))

        def _detect_many(self, frame, concepts, h, w):
            return {name: np.eye(h, w, dtype=bool) for name in concepts}

    ds, doc = mose3_episode
    doc.objects[0].point = (30, 40)
    doc.objects.append(DemoObject(id="object_2", name="ring", point=(90, 40)))
    doc.keyframes[2].reference = "object_2"
    plan = compile_mose3_demo(ds, 0, doc, robot, "camera", tmp_path, defaults(), "sensor")
    adapter = Adapter()
    source = Sam3MaskSource({"object": "toy"}, camera_id="camera", adapter_factory=lambda **_: adapter)
    tracker = make_demo_tracker(plan, tmp_path, source, IdentityImageModel(), None, None, lambda: None)
    try:
        _, masks, _ = tracker.measure_masks(next(iter(DemoFrames(ds, 0, doc))))
        for role in ("object_1", "object_2"):
            np.testing.assert_array_equal(masks[role], np.eye(80, 120, dtype=bool))
    finally:
        tracker.close()


def test_recorded_motion_follows_each_demo_frame(mose3_episode, robot, tmp_path):  # noqa: F811
    from lerobot.policies.flash.mose3_execution import MoSE3RunTracker

    ds, doc = mose3_episode
    doc.keyframes = [DemoKeyframe(frame=i, reference="object_1") for i in range(5)]
    plan = compile_mose3_demo(ds, 0, doc, robot, "camera", tmp_path, defaults(), "sensor", closed_loop=True)
    source = Sam3MaskSource({"object": "toy"}, camera_id="camera", adapter_factory=lambda **_: MaskAdapter())

    class MovingObject(IdentityImageModel):
        def forward(self, images, query_frame_idx=0):
            output = super().forward(images, query_frame_idx=query_frame_idx)
            # 1 native pixel per sample, 400 mm depth and 100 px focal length.
            pixels = output["tracks_pix_norm"].clone()
            scale = images.shape[-1] / 120 / (np.hypot(*images.shape[-2:]) / 2)
            for i in range(images.shape[1]):
                pixels[:, i, ..., 0] += i * scale
            output["tracks_pix_norm"] = pixels
            return output

    tracker = MoSE3RunTracker(plan, tmp_path, source, MovingObject(), lambda: None)
    try:
        tracker.validate_demo_images()
        offsets = [plan["demo_poses"][str(i)]["object_1"][0][3] for i in range(5)]
        np.testing.assert_allclose(offsets, np.arange(5) * 0.004, atol=1e-6)
        assert len({key["reference_key"] for key in plan["keyframes"]}) == 1
    finally:
        tracker.close()


def test_cached_poses_equal_original_direct_stage_inference(mose3_episode, robot, tmp_path):  # noqa: F811
    """Compare the original dense-output consumer with both levels of the disk cache."""
    import torch

    from lerobot.policies.flash.mose3_demo_session import MODEL_SIZE, MoSE3DemoSession
    from lerobot.policies.flash.mose3_execution import MoSE3RunTracker
    from lerobot.policies.flash.mose3_geometry import measured_motion, tracked_pixels
    from lerobot.policies.flash.mose3_metric_motion import metric_prediction
    from lerobot.policies.flash.mose3_prediction import sample

    class Motion(IdentityImageModel):
        def forward(self, images, query_frame_idx=0):
            out = super().forward(images, query_frame_idx=query_frame_idx)
            # Different motion for each position and window length. The middle
            # motion frame loses depth support and must use model motion instead.
            n = images.shape[1]
            step = torch.arange(n) * n
            for key in ("tracks_pix_norm", "tracks_local", "visibility_logits"):
                out[key] = out[key].clone()
            out["tracks_pix_norm"][0, ..., 0] += step[:, None, None] * 0.002
            out["tracks_local"][0, ..., 1] += step[:, None, None] * 0.003
            if n == 4:
                out["visibility_logits"][0, 2] = -1
            return out

    ds, doc = mose3_episode
    doc.keyframes = [DemoKeyframe(frame=i, reference="object_1") for i in range(1, 5)]
    settings = defaults()
    plan = compile_mose3_demo(ds, 0, doc, robot, "camera", tmp_path, settings, "sensor", closed_loop=True)
    frames = list(DemoFrames(ds, 0, doc))

    def source():
        return Sam3MaskSource(
            {"object": "toy"}, camera_id="camera", adapter_factory=lambda **_: MaskAdapter()
        )

    def direct(session, use_depth):
        # The pre-cache planner on main used the last entry view, then each
        # successive prediction relative to the author view in the next call.
        expected = {}
        scale = session.tensor(np.asarray(session.demo.rgb.shape[1::-1]) / MODEL_SIZE)
        query = (session.queries + 0.5) / scale - 0.5
        for ids in ([0, 1], [0, 2, 3, 4]):
            images = [session.full_image(session.tensor(frames[i].rgb).permute(2, 0, 1) / 255) for i in ids]
            output = session.model(torch.stack(images)[None], query_frame_idx=0)
            for i, frame_id in enumerate(ids[1:], 1):
                view = {k: v if k == "track_focal" else v[:, : i + 1] for k, v in output.items()}
                frame = frames[frame_id]
                pose, ok, *_ = metric_prediction(
                    view,
                    query,
                    session.xyz,
                    session.depth_valid,
                    session.k,
                    frame.rgb.shape[1::-1],
                    session.config,
                )
                assert ok
                if use_depth:
                    xy, _ = tracked_pixels(view, query)
                    visible = sample(view["visibility_logits"][0, -1, ..., None], query)[:, 0] > 0
                    measured, valid, *_ = measured_motion(
                        session.xyz,
                        session.depth_valid,
                        (xy + 0.5) * scale - 0.5,
                        visible,
                        session.tensor(frame.metric_depth()),
                        session.tensor(session.mask_source.masks(frame)["object"]),
                        session.k,
                        session.config,
                    )
                    assert bool(valid) == (frame_id != 3)
                    if valid:
                        pose = measured
                expected[str(frame_id)] = {"object_1": pose.tolist()}
        return expected

    stage = plan["stages"][0]
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        for mode in ("rgbd", "model"):
            session = MoSE3DemoSession(
                settings, source(), Motion(), tmp_path / stage["bundle"], stage["context"]
            )
            try:
                torch.random.default_generator.manual_seed(105)
                expected = direct(session, mode == "rgbd")
            finally:
                session.close()
            translations = [np.asarray(row["object_1"])[:3, 3] for row in expected.values()]
            assert len(np.unique(translations, axis=0)) == len(expected)
            for repeat in (False, True):
                run = dict(plan, mose3_pose_mode=mode)
                tracker = MoSE3RunTracker(run, tmp_path, source(), Motion(), lambda: None)
                try:
                    torch.random.default_generator.manual_seed(105)
                    tracker.validate_demo_images()
                    assert run["demo_poses"] == expected
                    assert len(tracker.model.calls) == (2 if mode == "rgbd" and not repeat else 0)
                finally:
                    tracker.close()


def test_recorded_windows_preserve_stage_context_and_partial_batches():
    from lerobot.policies.flash.mose3_recording import RecordedRange

    assert list(RecordedRange("ring", 40, 49).windows(0)) == [
        [0, 5, 11, 17, 22, 28, 34, 40],
        [0, 41, 42, 43, 44, 45, 46, 47],
        [0, 48, 49],
    ]
    assert list(RecordedRange("ring", 5, 5).windows(5)) == [[5]]
    assert list(RecordedRange("ring", 7, 8).windows(5)) == [[5, 6, 7], [5, 8]]


def test_same_last_frame_with_different_context_needs_a_new_prediction(mose3_episode, robot, tmp_path):  # noqa: F811
    ds, doc = mose3_episode

    def run(start, name):
        doc.keyframes = [DemoKeyframe(frame=i, reference="object_1") for i in range(start, 5)]
        folder = tmp_path / name
        plan = compile_mose3_demo(ds, 0, doc, robot, "camera", folder, defaults(), "sensor", closed_loop=True)
        tracker = make_tracker(plan, folder, lambda: None)
        try:
            return [n for n, _ in tracker.model.calls]
        finally:
            tracker.close()

    assert run(0, "original") == [1, 5]  # [0], then [0,1,2,3,4]
    assert run(1, "shifted") == [2, 4]  # [0,1], then [0,2,3,4]
    assert run(0, "restored") == []


def test_recorded_tracks_survive_new_plans_but_follow_the_selected_object(mose3_episode, robot, tmp_path):  # noqa: F811
    from lerobot.policies.flash.mose3_recording import RecordedRange, Recording

    ds, doc = mose3_episode

    def resolve(folder, *, closed=False, mode="rgbd"):
        plan = compile_mose3_demo(
            ds, 0, doc, robot, "camera", folder, defaults(), "sensor", closed_loop=closed
        )
        plan.update(
            mose3_pose_mode=mode,
            tracking_options={"mose3_window_images": 8 if closed else 4, "retain_visible_frame": closed},
        )
        tracker = make_tracker(plan, folder, lambda: None)
        try:
            assert all(
                not session.initialized and session.metric_reference is None
                for session in tracker.sessions.values()
            )
            return plan, len(tracker.model.calls)
        finally:
            tracker.close()

    first, calls = resolve(tmp_path / "first")
    assert calls == 2
    assert [s["demo_motion"]["input_frame_ids"] for s in first["stages"]] == [[0, 1], [0, 1, 2, 3, 4]]
    assert resolve(tmp_path / "reuse")[1] == 0
    assert set(first["demo_poses"]) == {"1", "4"}
    doc.keyframes = [DemoKeyframe(frame=i, reference="object_1") for i in range(5)]
    doc.name = "Moved both boundaries"
    doc = save_document(ds, 0, doc)
    moved, calls = resolve(tmp_path / "moved", closed=True)
    # The new entry needs [0]. The batch [0,1,2,3,4] was cached by the old entry at 4.
    assert calls == 1
    assert len(moved["demo_poses"]) == 5
    assert resolve(tmp_path / "same", closed=True)[1] == 0
    # A shorter batch ending at 3 must not reuse predictions with frame 4 in view.
    last = doc.keyframes.pop()
    assert resolve(tmp_path / "short", closed=True)[1] == 1
    doc.keyframes.append(last)
    assert resolve(tmp_path / "restored", closed=True)[1] == 0
    # A different pose postprocessor reuses sampled model outputs.
    predicted, calls = resolve(tmp_path / "model", mode="model")
    assert calls == 0 and predicted["stages"][0]["demo_motion"]["source"] == "metric_prediction"
    doc.objects.append(DemoObject(id="object_2", name="ring"))
    doc.keyframes[2].reference = "object_2"
    # The shortened batch already supplied [0,1,2,3] for the toy. Only the ring is new.
    assert resolve(tmp_path / "added")[1] == 1
    doc.objects[1].point = (60, 40)
    assert resolve(tmp_path / "picked")[1] == 1
    recording = Recording(str(ds.root), 0, 5, doc, defaults(), "rgbd", "sensor")
    start = RecordedRange("object_1", 0, 0)
    cache = recording.path(start)
    damaged = json.loads(cache.read_text())
    damaged["result"]["frames"][0]["motion"]["pose"][0][3] += 1
    cache.write_text(json.dumps(damaged))
    assert recording.read(start) is None
    repaired, calls = resolve(tmp_path / "repaired")
    assert calls == 0
    np.testing.assert_allclose(repaired["demo_poses"]["0"]["object_1"], np.eye(4), atol=1e-6)
    robot.connect.assert_not_called()


def test_recording_invalidates_samples_and_fits_separately(tmp_path, monkeypatch):
    from lerobot.policies.flash import mose3_recording
    from lerobot.policies.flash.demo_document import DemoDocument

    doc = DemoDocument(source="recording", objects=[DemoObject(id="object_1", name="ring")])
    recording = mose3_recording.Recording(str(tmp_path), 0, 5, doc, defaults(), "rgbd", "sensor")
    stereo = replace(recording, depth_source="foundation_stereo")
    assert stereo.samples == recording.samples and stereo.keys != recording.keys
    for change in ({"source": "different calibration"}, {"camera": "side"}, {"reference_frame": 1}):
        other = replace(recording, document=doc.model_copy(update=change))
        assert other.samples != recording.samples and other.keys != recording.keys
    monkeypatch.setattr(mose3_recording, "RECORDING_VERSION", 1000)
    changed = replace(recording)
    assert changed.samples == recording.samples and changed.keys != recording.keys
    monkeypatch.setattr(mose3_recording, "SAMPLE_VERSION", 1000)
    changed_again = replace(changed)
    assert changed_again.samples != changed.samples and changed_again.keys != changed.keys


def test_revisited_stage_uses_its_object_prompt_and_external_depth(mose3_episode, robot, tmp_path):  # noqa: F811
    from lerobot.policies.flash.mose3_execution import MoSE3RunTracker

    ds, doc = mose3_episode
    doc.objects.append(DemoObject(id="object_2", name="ring"))
    doc.keyframes[2].reference = "object_2"
    plan = compile_mose3_demo(ds, 0, doc, robot, "camera", tmp_path, defaults(), "sensor")
    shared_adapter = MaskAdapter()
    source = Sam3MaskSource({"object": "toy"}, camera_id="camera", adapter_factory=lambda **_: shared_adapter)

    class WrongModelDepth(IdentityImageModel):
        def forward(self, images, query_frame_idx=0):
            output = super().forward(images, query_frame_idx=query_frame_idx)
            output["tracks_local"][0, -1] *= 1.2
            return output

    tracker = MoSE3RunTracker(plan, tmp_path, source, WrongModelDepth(), lambda: None)
    try:
        tracker.validate_demo_images()
        assert len(tracker.sessions) == 2
        for stage in plan["stages"]:
            # RGB and external depth are unchanged in these recorded frames.
            # Deliberately wrong model 3D must not move their metric reference.
            assert stage["demo_motion"]["source"] == "external_depth"
            np.testing.assert_allclose(stage["demo_motion"]["pose"], np.eye(4), atol=1e-6)
    finally:
        tracker.close()


def test_model_calls_follow_the_first_live_matches(mose3_episode, robot, tmp_path):  # noqa: F811
    ds, doc = mose3_episode
    doc.objects.append(DemoObject(id="object_2", name="ring"))
    doc.keyframes[2].reference = "object_2"
    plan = compile_mose3_demo(ds, 0, doc, robot, "camera", tmp_path, defaults(), "sensor")
    plan["tracking_options"] = {"mose3_window_images": 4, "retain_visible_frame": True}
    tracker = make_tracker(plan, tmp_path, lambda: None)
    recorded = next(iter(DemoFrames(ds, 0, doc)))
    mask = np.zeros(recorded.rgb.shape[:2], dtype=bool)
    mask[15:65, 20:100] = True
    try:
        for ring_start in (16, 19):
            tracker.reset_live()
            for i in (16, 19, 22, 40, 43, 46):
                frame = replace(recorded, frame_id=i, source_time_s=float(i), available_time_s=float(i))
                masks = {"object_1": mask}
                if i >= ring_start:
                    masks["object_2"] = mask
                if i == 46:
                    # The toy was last visible at 22 and the ring at 40.
                    for role, last_seen in (("object_1", 22), ("object_2", 40)):
                        context = tracker.sessions[role].context_images
                        context.memory = next(pair for pair in context.recent if pair[0] == last_seen)
                tracker.model.calls.clear()
                row, _, _ = tracker.step(frame, measured_masks=(i, masks, 0.0))
            details = row["mose3_by_object"]
            toy_memory = 40 if ring_start == 16 else 22
            assert details["object_1"]["input_frame_ids"] == [16, toy_memory, 43, 46]
            assert details["object_2"]["input_frame_ids"] == [ring_start, 40, 43, 46]
            assert [size for size, _ in tracker.model.calls] == ([4] if ring_start == 16 else [4, 4])
    finally:
        tracker.close()

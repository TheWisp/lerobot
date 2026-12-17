"""Recorded phone-over-ring regression, plus opt-in real-checkpoint replay.

The baseline remains a known failure. Candidate tests do not assert that the
editor has adopted an experimental gate or that hidden positions are correct.
"""

import json
import os

import numpy as np
import pytest
import torch

from lerobot.policies.flash.mose3_context import MoSE3Context
from tests.policies.flash import mose3_retention_replay as experiment


@pytest.fixture(scope="module")
def recorded():
    manifest = json.loads((experiment.FIXTURE / "manifest.json").read_text())
    with np.load(experiment.FIXTURE / "checkpoints.npz", allow_pickle=False) as data:
        images = {
            # Frozen predictions and initial queries use the historical stretched grid.
            int(fid): torch.nn.functional.interpolate(
                torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255,
                size=experiment.MODEL_SIZE[::-1],
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )[0]
            for fid, rgb in zip(data["frame_ids"], data["rgb"], strict=True)
        }
    with np.load(experiment.FIXTURE / "predictions.npz", allow_pickle=False) as data:
        predictions = [
            (int(fid), torch.from_numpy(xy), torch.from_numpy(logits))
            for fid, xy, logits in zip(data["frame_ids"], data["xy_model"], data["logits"], strict=True)
        ]
    return manifest, images, predictions


def check_retention(recorded, *, appearance):
    manifest, images, predictions = recorded
    query = torch.tensor(manifest["initial_queries"]["model_query_xy"])
    valid = torch.tensor(manifest["initial_queries"]["valid"])
    landmarks = torch.tensor(manifest["initial_queries"]["landmark_indices"])
    reference = experiment.descriptors(images[16], query, balance=True)
    context = MoSE3Context(4, "visible_memory")
    accepted_visible = []
    for fid, xy, logits in predictions:
        context.append(fid, images[fid])
        inputs = context.inputs()
        qualifies = experiment.visibility_gate(xy, logits, landmarks, valid)
        if appearance:
            qualifies &= experiment.appearance_score(reference, images[fid], xy, valid, balance=True) >= 0.60
        decision = context.observe(bool(qualifies))
        if experiment.label(manifest, fid) == "occluded":
            assert not decision["accepted"], f"covered frame {fid} replaced the visible reference"
            assert context.memory[0] == 3163
            assert 3163 in [i for i, _ in inputs]
        elif experiment.label(manifest, fid) == "visible" and decision["accepted"]:
            accepted_visible.append(fid)
    # A gate which never promotes anything must fail, even if it rejects phones.
    assert 3163 in accepted_visible and len(accepted_visible) >= 2


def test_recorded_visible_memory_rejects_phone_but_keeps_updating_on_visible_ring(recorded):
    check_retention(recorded, appearance=True)


def test_regression_guard_detects_original_visibility_only_rule(recorded):
    # Reintroduce the actual defect with the same saved real model predictions,
    # not fabricated confidence values or a model stub.
    with pytest.raises(AssertionError, match="covered frame .* replaced"):
        check_retention(recorded, appearance=False)


def test_lossless_clip_and_visibility_labels_are_available():
    pytest.importorskip("av")
    manifest, images = experiment.load_fixture()
    assert len(images) == 110
    assert manifest["initial_reference_frame"] in images
    assert images[16].shape == images[3694].shape == (480, 848, 3)
    assert experiment.label(manifest, 3182) == "visible"
    assert experiment.label(manifest, 3191) == "unknown"
    assert experiment.label(manifest, 3360) == "occluded"


@pytest.mark.skipif(
    os.environ.get("LEROBOT_TEST_MOSE3_GPU") != "1",
    reason="Set LEROBOT_TEST_MOSE3_GPU=1 for cached MoSE3 checkpoint replay on CUDA",
)
@pytest.mark.parametrize(
    "strategy",
    [
        pytest.param(
            "visible4",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="Known live regression: visibility alone accepts phone",
            ),
        ),
        "appearance_balanced",
    ],
)
def test_real_model_visible_memory_does_not_promote_occluders(strategy):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the real MoSE3 checkpoint")
    torch.set_num_threads(2)
    manifest, rgbs = experiment.load_fixture()
    assert manifest["model_revision"] == experiment.MODEL_REVISION
    model = experiment.load_model()
    rows = experiment.run(model, manifest, rgbs, strategy, reveal_probe=True)
    actual = [r for r in rows if not r["synthetic_reveal_probe"]]
    summary = experiment.metrics(manifest, actual)
    assert summary["covered_frames_accepted"] == 0
    assert summary["visible_frames_accepted"] >= 15
    assert 3000 <= summary["last_memory_frame"] <= 3182
    # Clearly labelled synthetic reveal, not a claim about natural uncovering:
    # earlier clear camera frames are replayed after the occlusion with new IDs.
    assert any(r["decision"]["accepted"] for r in rows if r["synthetic_reveal_probe"])

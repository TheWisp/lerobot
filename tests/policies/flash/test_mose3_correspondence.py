"""Original-image coordinate and identity boundaries of cropped initialization."""

import numpy as np
import pytest
import torch

from lerobot.policies.flash.mose3_correspondence import (
    CropMapping,
    MoSE3Reference,
    MoSE3RegionMatcher,
    _sample,
)


def scene():
    y, x = np.indices((60, 100))
    rgb = np.stack([x, y, x + y], axis=-1).astype(np.uint8)
    mask = np.zeros((60, 100), dtype=bool)
    mask[20:40, 30:70] = True
    return rgb, mask


def test_mapping_agrees_with_opencv_pixel_centres_and_padding():
    rgb, mask = scene()
    mapping = CropMapping.from_mask(mask, (84, 56), padding_fraction=0)
    # 40x20 source pixels become 84x42, with seven rows of padding on either side.
    assert mapping.box_xyxy == (30, 20, 70, 40)
    assert mapping.resized_size_wh == (84, 42)
    assert mapping.padding_xy == (0, 7)
    np.testing.assert_allclose(mapping.to_model([[30, 20], [69, 39]]), [[0.55, 7.55], [82.45, 47.45]])
    np.testing.assert_allclose(mapping.to_image([[0.55, 7.55], [82.45, 47.45]]), [[30, 20], [69, 39]])
    rendered = mapping.image(rgb)
    # RGB encodes the source coordinates, independently checking actual resize output.
    np.testing.assert_array_equal(rendered[18, 21, :2], [40, 25])
    assert not rendered[:7].any()
    assert not rendered[49:].any()


def test_partial_region_touching_image_edge_does_not_require_object_boundary():
    rgb, mask = scene()
    mask[:] = False
    mask[:30, :50] = True
    reference = MoSE3Reference.create("desk-patch", rgb, mask, count=32)
    assert reference.crop.box_xyxy[:2] == (0, 0)
    assert len(reference.query_xy) == 32
    x, y = np.rint(reference.query_xy).astype(int).T
    assert mask[y, x].all()


def test_reference_copies_inputs_and_versions_the_point_definition():
    rgb, mask = scene()
    reference = MoSE3Reference.create("source", rgb, mask, count=32)
    same = MoSE3Reference.create("source", rgb, mask, query_xy=reference.query_xy)
    moved = reference.query_xy.copy()
    moved[0] += 0.1
    changed = MoSE3Reference.create("source", rgb, mask, query_xy=moved)
    assert same.reference_key == reference.reference_key
    assert changed.reference_key != reference.reference_key
    rgb[:] = 0
    mask[:] = False
    assert reference.rgb.any() and reference.region_mask.any()
    with pytest.raises(ValueError):
        reference.query_xy[0] = [0, 0]


@pytest.mark.parametrize("queries", [[[0, 0]], [[np.nan, 25]], [[40, 25], [40, 25]]])
def test_invalid_reference_points_cannot_receive_persistent_ids(queries):
    rgb, mask = scene()
    with pytest.raises(ValueError):
        MoSE3Reference.create("source", rgb, mask, query_xy=queries)


def test_missing_target_preserves_ids_without_inference_or_identity_pose():
    rgb, mask = scene()
    reference = MoSE3Reference.create("source", rgb, mask, count=32)
    # This object cannot run inference: absence must be handled before accessing it.
    matcher = MoSE3RegionMatcher(object())
    result = matcher.match(reference, "target", rgb, np.zeros_like(mask))
    assert result["reference_key"] == reference.reference_key
    np.testing.assert_array_equal(result["point_ids"], np.arange(32))
    np.testing.assert_array_equal(result["source_xy"], reference.query_xy)
    assert result["status"] == "unavailable"
    assert not result["candidate_2d"].any()
    assert np.isnan(result["target_xy"]).all()
    assert result["forward_ms"] == result["reverse_ms"] == 0
    assert result["action_eligible"] is False
    assert "pose" not in result


def test_model_sampling_keeps_last_pixel_exact_and_excludes_invalid_queries():
    field = torch.arange(12).reshape(3, 4).float()
    result = _sample(field, np.array([[0.5, 0.5], [3, 2], [-1, 1], [np.nan, 0]]))
    np.testing.assert_allclose(result[:2], [2.5, 11])
    assert np.isnan(result[2:]).all()


def test_wrong_frame_mask_shape_and_empty_source_fail_explicitly():
    rgb, mask = scene()
    with pytest.raises(ValueError, match="aligned"):
        MoSE3Reference.create("source", rgb, mask[:-1])
    with pytest.raises(ValueError, match="empty"):
        MoSE3Reference.create("source", rgb, np.zeros_like(mask))

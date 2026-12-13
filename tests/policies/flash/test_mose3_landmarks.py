"""Independent appearance and identity cases for the bounded landmark selector."""

import numpy as np
import pytest

from lerobot.policies.flash.mose3_landmarks import select_landmarks


def repeated_patches():
    rgb = np.full((48, 128, 3), 128, np.uint8)
    rng = np.random.default_rng(82)
    copied = rng.integers(0, 256, (9, 9, 3), dtype=np.uint8)
    other = rng.integers(0, 256, (9, 9, 3), dtype=np.uint8)
    for x, patch in ((20, copied), (60, copied), (100, other)):
        rgb[20:29, x - 4 : x + 5] = patch
    return rgb, np.array([[20, 24], [60, 24], [100, 24]], float)


def distinctive_patches():
    rgb, xy = repeated_patches()
    original = rgb[20:29, 16:25].copy()
    for turn, (x, y) in enumerate(xy.astype(int)):
        rgb[y - 4 : y + 5, x - 4 : x + 5] = np.rot90(original, turn)
    return rgb, xy


def test_distant_identical_texture_is_ambiguous_despite_strong_corners():
    rgb, xy = repeated_patches()
    result = select_landmarks(rgb, xy, count=3)
    assert result.feature_backed.all()
    np.testing.assert_allclose(result.strength[0], result.strength[1])
    np.testing.assert_allclose(result.uniqueness[:2], 0, atol=1e-6)
    assert result.uniqueness[2] > 0.1
    np.testing.assert_array_equal(result.indices, [2])
    assert result.distinctive[result.indices].all()


def test_texture_is_preferred_over_blank_pixels_and_depth_rejection_wins():
    rgb, xy = repeated_patches()
    xy = np.vstack(([40, 12], xy[2]))
    assert select_landmarks(rgb, xy, count=1).indices.tolist() == [1]
    rejected = select_landmarks(rgb, xy, count=1, eligible=[True, False])
    assert rejected.indices.tolist() == [0]
    assert not rejected.feature_backed[0]
    assert rejected.strength[0] == 0


def test_cached_repeatability_excludes_failed_points_without_making_new_ids():
    rgb, xy = repeated_patches()
    selected = select_landmarks(rgb, xy, count=3, repeatability=[0, 0.5, 0])
    np.testing.assert_array_equal(selected.indices, [1])
    np.testing.assert_array_equal(xy[selected.indices], [[60, 24]])
    with pytest.raises(ValueError, match="Repeatability"):
        select_landmarks(rgb, xy, repeatability=[0, np.nan, 1])


def test_flat_object_returns_one_honest_fallback_instead_of_filling_the_ceiling():
    rgb = np.full((100, 100, 3), 128, np.uint8)
    xy = np.array([[10, 10], [11, 10], [10, 90], [90, 90], [90, 10]])
    result = select_landmarks(rgb, xy, count=4)
    assert len(result.indices) == 1
    assert not result.feature_backed.any()
    assert not result.distinctive.any()
    assert not result.strength.any()
    assert len(select_landmarks(rgb, xy, eligible=np.zeros(5, bool)).indices) == 0


def test_metric_spacing_stops_redundant_3d_support_even_with_distinct_appearance():
    rgb, xy = distinctive_patches()
    xyz = np.array([[0, 0, 1], [0.001, 0, 1], [0.1, 0, 1]])
    assert len(select_landmarks(rgb, xy, count=6).indices) == 3
    selected = select_landmarks(rgb, xy, count=6, xyz=xyz).indices
    assert len(selected) == 2
    assert 2 in selected
    assert not {0, 1}.issubset(selected)


def test_only_two_distinctive_features_do_not_get_padded_with_blank_points():
    rgb, xy = distinctive_patches()
    xy = np.vstack((xy[:2], [[40, 12], [40, 36], [10, 12], [70, 36]]))
    selected = select_landmarks(rgb, xy, count=6)
    np.testing.assert_array_equal(np.sort(selected.indices), [0, 1])
    assert selected.distinctive[selected.indices].all()


def test_tiny_dense_candidate_set_selects_one_point_even_with_large_3d_separation():
    rng = np.random.default_rng(9)
    rgb = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
    y, x = np.mgrid[10:21, 10:21]
    xy = np.column_stack((x.ravel(), y.ravel()))
    xyz = rng.random((len(xy), 3))
    assert len(select_landmarks(rgb, xy, count=6, xyz=xyz).indices) == 1


def test_empty_and_outside_candidates_cannot_be_displayed():
    rgb = np.zeros((20, 20, 3), np.uint8)
    assert not len(select_landmarks(rgb, np.empty((0, 2))).indices)
    result = select_landmarks(rgb, [[-1, 0], [20, 0], [np.nan, 0], [10, 10]])
    np.testing.assert_array_equal(result.indices, [3])

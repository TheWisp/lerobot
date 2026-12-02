"""A sparse rejection proof must preserve the full depth-connectivity rule."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from lerobot.policies.flash import surface_grounding
from lerobot.policies.flash.surface_grounding import ShapeConfig, WholeSurfaceFit
from lerobot.policies.flash.surface_tracking import SurfaceTrackingSession
from tests.policies.flash.test_scene_depth_constraints import scene


def points_at_pixels(uv, k, depth=0.4):
    z = np.broadcast_to(depth, len(uv))
    return np.c_[(uv - k[:2, 2]) / np.diag(k)[:2] * z[:, None], z]


def full_graph_rejects(uv, radius, required):
    """Original component-count and component-extent decision, without sampling."""
    # The original tree and its component-extents arrays both use float64.
    uv = np.asarray(uv, dtype=np.float64)
    pairs = cKDTree(uv).query_pairs(radius, output_type="ndarray")
    edges = np.concatenate((pairs, pairs[:, ::-1]))
    graph = csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(uv), len(uv)))
    count, labels = connected_components(graph, directed=False)
    if count >= required:
        return True
    extents = np.array([np.ptp(uv[labels == i], axis=0) for i in range(count)])
    return bool(np.any(np.linalg.norm(extents, axis=1) > 2 * radius))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("tolerance,accepted", [(2.241430213556365, True), (2.2414301, False)])
def test_pose_check_preserves_float32_boundary_verdict(dtype, tolerance, accepted):
    # Four connected rays plus a distant fifth ray give only two components.
    # The connected extent is 4.482860289... in float64, but its float32 norm
    # rounds up to 4.482860565..., straddling the first tolerance's 2r bound.
    uv = np.array(
        [
            [10.0, 10.0],
            [11.133186340332031, 10.974055290222168],
            [12.266371726989746, 11.94810962677002],
            [13.399557113647461, 12.922164916992188],
            [110.0, 90.0],
        ],
        dtype=dtype,
    )
    k = np.diag([512, 512, 1]).astype(dtype)
    reference = np.c_[uv / dtype(512), np.ones(len(uv), dtype=dtype)]
    mask = np.ones((100, 120), bool)
    rgb = np.zeros((*mask.shape, 3), np.uint8)
    depth = np.full(mask.shape, 2, np.float32)
    current = SurfaceTrackingSession(None).prepare(rgb, depth, mask, k, 0)["current"]
    fit = WholeSurfaceFit(reference, current, k, ShapeConfig(mask_boundary_tolerance_px=tolerance))

    assert full_graph_rejects(surface_grounding.project(reference, k), tolerance, 3) != accepted
    result = fit.check_pose(np.eye(4, dtype=dtype))
    assert result["accepted"] == accepted
    assert result["scene_depth_coherent_protrusion"] != accepted


@pytest.mark.parametrize("connected", [False, True])
def test_separated_depth_evidence_skips_connectivity(monkeypatch, connected):
    source, current, k = scene()
    fit = WholeSurfaceFit(source["obs"]["points"], current, k, ShapeConfig())
    if connected:
        uv = np.c_[np.arange(8, 110, 0.5), np.full(204, 20)]
    else:
        uv = np.repeat([[10.0, 20.0], [50.0, 20.0], [100.0, 20.0]], 30, axis=0)
    assert full_graph_rejects(uv, 4, 3)

    def unused_tree(*args, **kwargs):
        pytest.fail("clear depth rejection still constructed the full connectivity tree")

    monkeypatch.setattr(surface_grounding, "cKDTree", unused_tree)
    assert fit._coherent_protrusion(points_at_pixels(uv, k), np.ones(len(uv)))


@pytest.mark.parametrize("case", ["compact", "two_patches", "bridged", "missed_patches"])
def test_inconclusive_sample_keeps_full_connectivity(monkeypatch, case):
    source, current, k = scene()
    fit = WholeSurfaceFit(source["obs"]["points"], current, k, ShapeConfig())
    if case == "compact":
        uv = np.array([[10.0, 10.0], [11.0, 10.0], [11.0, 11.0]])
    elif case == "two_patches":
        uv = np.array([[10.0, 10.0], [10.5, 10.0], [70.0, 10.0], [70.5, 10.0]])
    elif case == "bridged":
        # Counting components of only the first three points would falsely
        # reject: the fourth connects them into one small permitted patch.
        uv = np.array([[10.0, 10.0], [14.4, 10.0], [12.2, 13.8], [12.2, 11.3]])
        assert full_graph_rejects(uv[:3], 4, 3)
    else:
        uv = np.tile([10.0, 10.0], (256, 1))
        # Both distinct patches lie between sampled indices; full evidence
        # must still reject despite an entirely uninformative sparse sample.
        uv[1], uv[2] = [50.0, 20.0], [100.0, 20.0]
    expected = case == "missed_patches"
    assert full_graph_rejects(uv, 4, 3) == expected
    calls = []

    def counted_tree(points):
        calls.append(len(points))
        return cKDTree(points)

    monkeypatch.setattr(surface_grounding, "cKDTree", counted_tree)
    assert fit._coherent_protrusion(points_at_pixels(uv, k), np.ones(len(uv))) == expected
    assert calls == [len(uv)]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("required", [1, 2, 3, 5, 64, 65])
def test_sparse_proof_agrees_with_full_rule_across_depths_and_densities(required, dtype):
    source, current, k = scene()
    k = k.astype(dtype)
    fit = WholeSurfaceFit(
        source["obs"]["points"], current, k, replace(ShapeConfig(), free_space_min_supports=required)
    )
    rng = np.random.default_rng(9182)
    for count in (1, 3, 16, 63, 64, 65, 160):
        for scale in (1.0, 4.0, 15.0, 25.0):
            uv = np.clip(rng.normal([60, 50], scale, (count, 2)), [1, 1], [118, 98])
            depth = rng.uniform(0.1, 0.8, count)
            points = points_at_pixels(uv, k, depth).astype(dtype)
            # Match actual projection roundoff before checking exact boundaries.
            pixels = surface_grounding.project(points, k)
            radius = max(2, np.ceil(k[0, 0] * fit.config.surface_spacing_m / np.median(points[:, 2])))
            assert fit._coherent_protrusion(points, np.ones(count)) == full_graph_rejects(
                pixels, radius, required
            )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sparse_proof_matches_full_rule_at_strict_extent_boundary(dtype):
    source, current, k = scene()
    k = np.diag([512, 512, 1]).astype(dtype)
    fit = WholeSurfaceFit(source["obs"]["points"], current, k, ShapeConfig())
    rng = np.random.default_rng(413)
    # Each connected line lies on, just below, or just above the 2r extent
    # limit, with a distant second component. Duplicates cross the sample cap.
    for radius in (2.0, 2.241430213556365, 4.125):
        fit.config = replace(fit.config, mask_boundary_tolerance_px=radius)
        boundary = dtype(10 + 2 * radius)
        for endpoint in (
            np.nextafter(boundary, dtype(-np.inf)),
            boundary,
            np.nextafter(boundary, dtype(np.inf)),
        ):
            line = np.c_[np.linspace(dtype(10), endpoint, 9, dtype=dtype), np.full(9, 10, dtype=dtype)]
            uv = np.vstack([line, np.array([[100, 90]], dtype=dtype)])
            for repeats in (1, 7):
                points = np.c_[
                    np.repeat(uv, repeats, axis=0) / dtype(512), np.ones(len(uv) * repeats, dtype=dtype)
                ]
                for order in (np.arange(len(points)), rng.permutation(len(points))):
                    predicted = points[order]
                    pixels = surface_grounding.project(predicted, k)
                    assert fit._coherent_protrusion(predicted, np.ones(len(points))) == full_graph_rejects(
                        pixels, radius, 3
                    )


def test_radius_uses_all_eligible_depths_when_sample_is_unrepresentative():
    source, current, k = scene()
    fit = WholeSurfaceFit(source["obs"]["points"], current, k, ShapeConfig())
    uv = np.tile([10.0, 20.0], (129, 1))
    depth = np.full(len(uv), 0.1)
    sampled = np.linspace(0, len(uv) - 1, 64, dtype=int)
    uv[sampled] = np.resize([[10.0, 20.0], [22.0, 20.0], [70.0, 20.0]], (64, 2))
    depth[sampled] = 1.0
    points = points_at_pixels(uv, k, depth)
    pixels = surface_grounding.project(points, k)
    assert not full_graph_rejects(pixels, 15, 3)
    assert full_graph_rejects(pixels, 2, 3)  # The sampled depths would give the wrong radius.
    assert not fit._coherent_protrusion(points, np.ones(len(points)))


@pytest.mark.parametrize(
    "invalid", ["partial", "nan", "infinite", "behind", "zero_depth", "left", "right", "bottom"]
)
def test_ineligible_rays_cannot_supply_extra_rejection_support(invalid):
    source, current, k = scene()
    fit = WholeSurfaceFit(source["obs"]["points"], current, k, ShapeConfig())
    uv = np.array([[10.0, 20.0], [50.0, 20.0], [100.0, 20.0]])
    points = points_at_pixels(uv, k)
    contradicted = np.ones(len(points))
    assert fit._coherent_protrusion(points, contradicted)
    if invalid == "partial":
        contradicted[-1] = np.nextafter(1 - 1e-6, -np.inf)
    elif invalid == "nan":
        points[-1, 0] = np.nan
    elif invalid == "infinite":
        points[-1, 0] = np.inf
    elif invalid == "behind":
        points[-1] *= -1
    elif invalid == "zero_depth":
        points[-1, 2] = 0
    else:
        uv[-1] = {"left": [-1, 20], "right": [120, 20], "bottom": [100, 100]}[invalid]
        points = points_at_pixels(uv, k)
    with np.errstate(divide="ignore", invalid="ignore"):
        assert not fit._coherent_protrusion(points, contradicted)


@pytest.mark.parametrize("required", [1, 3, 65])
def test_empty_evidence_never_rejects_even_with_one_required_support(required):
    source, current, k = scene()
    fit = WholeSurfaceFit(
        source["obs"]["points"], current, k, replace(ShapeConfig(), free_space_min_supports=required)
    )
    assert not fit._coherent_protrusion(np.empty((0, 3)), np.empty(0))
    points = points_at_pixels(np.array([[10.0, 20.0]]), k)
    assert not fit._coherent_protrusion(points, np.zeros(1))
    assert fit._coherent_protrusion(points, np.ones(1)) == (required == 1)
    points[:, 2] = -1
    assert not fit._coherent_protrusion(points, np.ones(1))

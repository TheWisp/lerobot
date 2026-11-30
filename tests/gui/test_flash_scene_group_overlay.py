"""Saved and live group drawings keep links by scene point identity."""

from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.gui.flash_group_overlay import SceneGroupOverlay
from lerobot.policies.flash.surface_frame_session import scene_group_record


def test_scene_group_links_persist_through_reordering_and_new_points():
    overlay = SceneGroupOverlay()
    base = np.array([(x, y) for y in range(5) for x in range(6)], float)
    extra = np.array([(x + 0.5, y + 0.5) for y in range(4) for x in range(5)], float)

    def record(ids, locations):
        return {
            "id": 7,
            "ids": ids,
            "pixels": (locations * 14 + 100).tolist(),
            "camera_xyz": np.column_stack((locations * 0.012, np.full(len(ids), 0.5))).tolist(),
        }

    original = record(list(range(30)), base)
    for _ in range(12):
        drawn = overlay.update([original])[0]
    before = {tuple(sorted((original["ids"][a], original["ids"][b]))) for a, b in drawn["links"]}
    assert len(before) >= 10

    order = list(range(29, -1, -1))
    reordered = record(order, base[order])
    drawn = overlay.update([reordered])[0]
    after = {tuple(sorted((reordered["ids"][a], reordered["ids"][b]))) for a, b in drawn["links"]}
    assert len(before & after) >= 0.8 * len(before)

    extended = record(order + list(range(30, 50)), np.vstack((base[order], extra)))
    drawn = overlay.update([extended])[0]
    after = {tuple(sorted((extended["ids"][a], extended["ids"][b]))) for a, b in drawn["links"]}
    assert len(before & after) >= 0.7 * len(before)


def test_hidden_group_members_keep_their_wireframe_without_new_predicted_links():
    overlay = SceneGroupOverlay()
    locations = np.array([(x, y) for y in range(5) for x in range(6)], float)
    ids = list(range(len(locations)))

    def record(measured_ids):
        hidden_ids = [point_id for point_id in ids if point_id not in measured_ids]

        def points(selected):
            xy = locations[selected]
            return (xy * 14 + 100).tolist(), np.column_stack(
                (xy * 0.012, np.full(len(selected), 0.5))
            ).tolist()

        uv, xyz = points(measured_ids)
        predicted_uv, predicted_xyz = points(hidden_ids)
        return {
            "id": 7,
            "ids": measured_ids,
            "pixels": uv,
            "camera_xyz": xyz,
            "predicted_ids": hidden_ids,
            "predicted_pixels": predicted_uv,
            "predicted_camera_xyz": predicted_xyz,
        }

    for _ in range(12):
        hidden_first = overlay.update([record([])])[0]
        assert hidden_first["links"] == hidden_first["predicted_links"] == []
    for _ in range(12):
        overlay.update([record(ids)])
    half_visible = record(ids[::2])
    drawn = overlay.update([half_visible])[0]
    assert drawn["predicted_links"]
    assert all(
        0 <= index < len(drawn["ids"]) + len(drawn["predicted_ids"])
        for edge in drawn["predicted_links"]
        for index in edge
    )
    assert all(a >= len(drawn["ids"]) or b >= len(drawn["ids"]) for a, b in drawn["predicted_links"])


def test_scene_group_links_never_connect_different_groups():
    overlay = SceneGroupOverlay()
    a = {
        "id": 1,
        "ids": [1, 2, 3, 4],
        "pixels": [[10, 10], [20, 10], [10, 20], [20, 20]],
        "camera_xyz": [[0, 0, 1], [0.01, 0, 1], [0, 0.01, 1], [0.01, 0.01, 1]],
    }
    b = {
        "id": 2,
        "ids": [5, 6, 7, 8],
        "pixels": [[30, 10], [40, 10], [30, 20], [40, 20]],
        "camera_xyz": [[0.02, 0, 1], [0.03, 0, 1], [0.02, 0.01, 1], [0.03, 0.01, 1]],
    }
    for _ in range(8):
        result = overlay.update([a, b])
    assert any(group["links"] for group in result)
    assert all(
        0 <= index < len(group["ids"]) for group in result for pair in group["links"] for index in pair
    )


def test_large_stationary_group_draws_local_geometry_not_scene_spanning_lines():
    rng = np.random.default_rng(5)
    xyz = np.column_stack((rng.uniform(-0.25, 0.25, 700), rng.uniform(-0.15, 0.15, 700), np.full(700, 0.5)))
    pixels = np.column_stack((600 * xyz[:, 0] / xyz[:, 2] + 320, 600 * xyz[:, 1] / xyz[:, 2] + 240))
    ids = np.arange(len(xyz))
    group = SimpleNamespace(
        id=0,
        ids=ids,
        base_xyz=xyz,
        measured=np.ones(len(ids), bool),
        confirmed=True,
        supported=True,
        residual_m=0.0,
    )
    snapshot = SimpleNamespace(groups={0: group})
    scene = SimpleNamespace(ids=ids, xy=pixels, base_xyz=xyz)
    frame = SimpleNamespace(
        base_from_camera=np.eye(4), intrinsics=np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]], float)
    )
    record = scene_group_record(snapshot, scene, frame)[0]
    assert len(record["ids"]) == 700
    overlay = SceneGroupOverlay()
    for _ in range(12):
        displayed = overlay.update([record], frame_size=(640, 480))[0]
    lengths = [np.linalg.norm(xyz[record["ids"][a]] - xyz[record["ids"][b]]) for a, b in displayed["links"]]
    pixel_lengths = [
        np.linalg.norm(np.asarray(record["pixels"][a]) - record["pixels"][b]) for a, b in displayed["links"]
    ]
    assert len(lengths) > 100
    assert max(lengths) < 0.1  # No line should span a large fraction of this 0.5 m tray.
    assert max(pixel_lengths) <= 48  # The 480 px image's local-link display bound.


def test_old_saved_groups_without_predicted_ids_still_export_measured_wireframe():
    overlay = SceneGroupOverlay()
    xy = np.array([(x, y) for y in range(5) for x in range(6)], float)
    record = {
        "id": 0,
        "ids": list(range(len(xy))),
        "pixels": (xy * 14 + 100).tolist(),
        "camera_xyz": np.column_stack((xy * 0.012, np.full(len(xy), 0.5))).tolist(),
        "predicted_pixels": [[120, 120]],
        "predicted_camera_xyz": [[0.02, 0.02, 0.5]],
    }
    for _ in range(12):
        drawn = overlay.update([record])[0]
    assert drawn["links"]
    assert drawn["predicted_links"] == []
    assert drawn["predicted_pixels"] == record["predicted_pixels"]


def per_link_rule(records, links, max_span):
    """The display filter as a loop over every link and record: the oracle for SceneGroupOverlay's."""
    uv, offsets, start = [], [], 0
    for record in records:
        predicted = record.get("predicted_pixels", []) if "predicted_ids" in record else []
        uv.extend([*record.get("pixels", []), *predicted])
        offsets.append(
            (start, start + len(record.get("ids", [])) + len(predicted), len(record.get("ids", [])))
        )
        start = offsets[-1][1]
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    result = []
    for record, (start, stop, measured_count) in zip(records, offsets, strict=True):
        kept, predicted_links = [], []
        for a, b in links:
            if not (start <= a < stop and start <= b < stop):
                continue
            if max_span is not None and np.linalg.norm(uv[a] - uv[b]) > max_span:
                continue
            pair = [int(a - start), int(b - start)]
            (kept if a - start < measured_count and b - start < measured_count else predicted_links).append(
                pair
            )
        result.append({**record, "links": kept, "predicted_links": predicted_links})
    return result


@pytest.mark.parametrize("frame_size", [(848, 480), None], ids=["display-limit", "no-limit"])
def test_link_filter_matches_the_per_link_rule_over_a_moving_scene(frame_size):
    rng = np.random.default_rng(11)
    groups = []
    for group_id in range(8):
        n = int(rng.integers(20, 160))
        center = rng.uniform((80, 60), (768, 420))
        groups.append((group_id, np.arange(n) + 1000 * group_id, center + rng.normal(0, 35, (n, 2))))
    overlay = SceneGroupOverlay()
    meshes = []
    update = overlay.wire.update
    overlay.wire.update = lambda *args, **kwargs: meshes.append(update(*args, **kwargs)) or meshes[-1]
    compared = unlimited = 0
    for frame in range(30):
        records = []
        for group_id, ids, pixels in groups:
            moved = pixels + frame * rng.normal(0, 0.8, 2) + rng.normal(0, 0.4, pixels.shape)
            hidden = rng.random(len(ids)) < (0.3 if group_id % 2 else 0.0)
            xyz = np.column_stack(((moved - (424, 240)) / 600 * 0.5, np.full(len(ids), 0.5)))
            record = {
                "id": group_id,
                "ids": ids[~hidden].tolist(),
                "pixels": moved[~hidden].tolist(),
                "camera_xyz": xyz[~hidden].tolist(),
            }
            if group_id % 2:
                record |= {
                    "predicted_ids": ids[hidden].tolist(),
                    "predicted_pixels": moved[hidden].tolist(),
                    "predicted_camera_xyz": xyz[hidden].tolist(),
                }
            records.append(record)
        drawn = overlay.update(records, frame_size=frame_size)
        assert drawn == per_link_rule(records, meshes[-1].links, min(frame_size) / 10 if frame_size else None)
        compared += sum(len(r["links"]) + len(r["predicted_links"]) for r in drawn)
        unlimited += sum(
            len(r["links"]) + len(r["predicted_links"])
            for r in per_link_rule(records, meshes[-1].links, None)
        )
    # Preconditions for the comparison to mean anything: links drawn, both kinds, and the limit dropping some.
    assert compared > 10_000 and any(r["predicted_links"] for r in drawn)
    assert (unlimited > compared) == (frame_size is not None)


def test_link_filter_decides_lengths_at_the_display_limit_and_record_edges_like_the_per_link_rule():
    # 480 px tall: the limit is 48 px. Links exactly at it are kept, a hair longer dropped,
    # and an unknown (NaN) length is kept, as the per-link comparison does. Links reaching
    # into another record, including its first point, belong to neither.
    pixels = [[100, 100], [148, 100], [100, 148.00000000000003], [100.1, 100.2], [float("nan"), 3]]
    first = {"id": 3, "ids": [1, 2, 3, 4, 5], "pixels": pixels, "camera_xyz": [[0, 0, 0.5]] * 5}
    second = {
        "id": 4,
        "ids": [6, 7],
        "pixels": [[101, 101], [102, 101]],
        "camera_xyz": [[0, 0, 0.5]] * 2,
        "predicted_ids": [8],
        "predicted_pixels": [[103, 101]],
        "predicted_camera_xyz": [[0, 0, 0.5]],
    }
    links = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [0, 4], [3, 1], [4, 5], [5, 0], [5, 6], [6, 7], [3, 7]])
    overlay = SceneGroupOverlay()
    overlay.wire.update = lambda *args, **kwargs: SimpleNamespace(links=links)
    drawn = overlay.update([first, second], frame_size=(848, 480))
    assert drawn == per_link_rule([first, second], links, 48.0)
    assert [(r["links"], r["predicted_links"]) for r in drawn] == [
        ([[0, 1], [0, 3], [0, 4], [3, 1]], []),
        ([[0, 1]], [[1, 2]]),
    ]

"""Tags must be located in 3D from depth and followed across frames, covers and moves."""

import cv2
import numpy as np
import pytest

from lerobot.robots.arm_calibration.tags import (
    TagDetection,
    TagTracker,
    corners_from_depth_plane,
    corners_from_size,
    detect_tags,
    tag_normal,
    tag_sheet_pdf,
)

K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])


def _project(points: np.ndarray) -> np.ndarray:
    uvw = points @ K.T
    return uvw[:, :2] / uvw[:, 2:3]


def _tilted_tag(side=0.06):
    """A tag 0.6 m away, turned 35° about x and 20° about y, corners in ArUco order."""
    a, b = np.radians(35), np.radians(20)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rotation = ry @ rx @ np.diag([1.0, -1.0, -1.0])  # tag x right, y up, z toward the camera
    centre = np.array([0.03, -0.02, 0.6])
    h = side / 2
    square = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    return square @ rotation.T + centre, rotation[:, 2], centre


def _depth_of_plane(normal, point, shape=(480, 640)) -> np.ndarray:
    vs, us = np.mgrid[0 : shape[0], 0 : shape[1]]
    rays = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones(shape)], axis=-1)
    return (normal @ point) / (rays @ normal)


@pytest.mark.skipif(not hasattr(cv2, "aruco"), reason="this OpenCV build has no aruco module")
def test_detect_tags_finds_a_printed_tag():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    image = np.full((400, 400), 255, dtype=np.uint8)
    image[100:300, 100:300] = cv2.aruco.generateImageMarker(dictionary, 7, 200)
    (found,) = detect_tags(image, "DICT_4X4_50")
    assert found.id == 7
    expected = np.array([[100, 100], [300, 100], [300, 300], [100, 300]]) - 0.5
    np.testing.assert_allclose(found.corners_px, expected, atol=1.0)
    with pytest.raises(ValueError, match="Unknown ArUco dictionary"):
        detect_tags(image, "DICT_NOPE")


def test_depth_plane_corners_on_a_tilted_plane():
    corners, normal, centre = _tilted_tag()
    corners_px = _project(corners)
    rng = np.random.default_rng(0)
    depth = _depth_of_plane(normal, centre) + rng.normal(0, 5e-4, (480, 640))
    inside = np.round(corners_px.mean(axis=0)).astype(int)
    depth[inside[1] - 3 : inside[1] + 3, inside[0] - 30 : inside[0] - 20] = 0.3  # a fingertip
    depth[inside[1] + 5 : inside[1] + 9, inside[0] : inside[0] + 12] = 0.0  # holes

    lifted, fitted_normal, rms = corners_from_depth_plane(corners_px, depth, K)
    assert np.max(np.linalg.norm(lifted - corners, axis=1)) < 1.5e-3
    assert fitted_normal @ centre < 0, "normal faces the camera"
    assert np.degrees(np.arccos(np.clip(fitted_normal @ normal, -1, 1))) < 1.0
    assert rms < 2e-3
    np.testing.assert_allclose(tag_normal(lifted), fitted_normal, atol=0.02)

    by_size = corners_from_size(corners_px, 0.06, K)
    assert np.max(np.linalg.norm(by_size - corners, axis=1)) < 1e-3

    with pytest.raises(ValueError, match="valid depth pixels"):
        corners_from_depth_plane(corners_px, np.zeros_like(depth), K)


SQUARE_PX = np.array([[100.0, 100], [140, 100], [140, 140], [100, 140]])
SQUARE_M = np.array([[-0.1, -0.1, 0.6], [-0.06, -0.1, 0.6], [-0.06, -0.06, 0.6], [-0.1, -0.06, 0.6]])


def _feed(tracker, tags, frames, rng, start=0.0):
    """``tags`` is ``[(id, corners_px, corners_m)]``; returns the uids of the last frame."""
    uids = []
    for i in range(frames):
        detections = [TagDetection(tag_id, px) for tag_id, px, _ in tags]
        corners = [m + rng.normal(0, 3e-4, (4, 3)) for _, _, m in tags]
        uids = tracker.update(detections, corners, start + i / 30)
    return uids


def _by_uid(tracker):
    return {t.uid: t for t in tracker.tags()}


def test_tracker_follows_a_tag_and_tells_repeated_ids_apart():
    rng = np.random.default_rng(0)
    tracker = TagTracker(window=15)
    elsewhere = (SQUARE_PX + 200, SQUARE_M + [0.2, 0, 0])
    first = _feed(tracker, [(3, SQUARE_PX, SQUARE_M), (3, *elsewhere)], 14, rng)
    assert {t.state for t in tracker.tags()} == {"measuring"}
    later = _feed(tracker, [(3, SQUARE_PX + 1.5, SQUARE_M), (3, *elsewhere)], 1, rng)
    assert later == first and len(set(first)) == 2, "same place, same tag; one ID twice, two tags"
    tags = _by_uid(tracker)
    assert {t.state for t in tags.values()} == {"measured"}
    np.testing.assert_allclose(tags[first[0]].measurement, SQUARE_M, atol=5e-4)
    assert np.all(tags[first[0]].scatter >= 5e-4)


def test_covered_tag_seen_again_in_place_is_the_same():
    rng = np.random.default_rng(1)
    tracker = TagTracker(window=15)
    (uid,) = _feed(tracker, [(3, SQUARE_PX, SQUARE_M)], 15, rng)
    before, _ = tracker.snapshot(uid)
    _feed(tracker, [], 5, rng)
    assert _by_uid(tracker)[uid].state == "covered"
    assert tracker.recheck(uid) == "pending"
    np.testing.assert_array_equal(tracker.snapshot(uid)[0], before)

    assert _feed(tracker, [(3, SQUARE_PX, SQUARE_M)], 14, rng) == [uid]
    assert tracker.recheck(uid) == "pending"
    np.testing.assert_array_equal(tracker.snapshot(uid)[0], before)
    _feed(tracker, [(3, SQUARE_PX, SQUARE_M)], 1, rng)
    assert tracker.recheck(uid) == "same"


def test_covered_tag_seen_again_shifted_has_moved():
    rng = np.random.default_rng(2)
    tracker = TagTracker(window=15)
    (uid,) = _feed(tracker, [(3, SQUARE_PX, SQUARE_M)], 15, rng)
    _feed(tracker, [], 3, rng)
    assert _feed(tracker, [(3, SQUARE_PX + 4, SQUARE_M + [0.006, 0, 0])], 15, rng) == [uid]
    assert tracker.recheck(uid) == "moved"


def test_tag_moved_far_is_a_new_tag_and_the_old_stays_covered():
    rng = np.random.default_rng(3)
    tracker = TagTracker(window=15)
    (uid,) = _feed(tracker, [(3, SQUARE_PX, SQUARE_M)], 15, rng)
    (moved,) = _feed(tracker, [(3, SQUARE_PX + 300, SQUARE_M + [0.3, 0, 0])], 20, rng)
    assert moved != uid
    tags = _by_uid(tracker)
    assert tags[uid].state == "covered" and tags[moved].state == "measured"
    assert tracker.recheck(uid) == "pending"


def test_tag_sheet_pdf_is_a_printable_pdf():
    pdf = tag_sheet_pdf("DICT_4X4_50", 40, 6)
    assert pdf.startswith(b"%PDF")
    assert b"/Count 1" in pdf
    assert b"/Count 2" in tag_sheet_pdf("DICT_4X4_50", 40, 20, dpi=100)
    with pytest.raises(ValueError, match="holds 50 tags"):
        tag_sheet_pdf("DICT_4X4_50", 40, 51)

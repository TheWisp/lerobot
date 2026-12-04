"""Publish the pose an earlier frame gives, so the published pose does not drift.

Refresh re-saves the visible stored surface through every accepted pose. Each
frame's fit error is written into the surface, and the next fit starts from it:
surface and pose slide apart from the object together while every check still
passes. Here the stored surface of an earlier frame is kept aside, unchanged, and
registered by small_gicp onto the tracker's current stored surface where the
tracker's own pose places it in the camera; the pose that gives is published.

The kept surface must lie within the growth agreement distance of the tracker's
own placed surface, so it is never published where the tracker's surface is not.
Nothing here feeds back into tracking. The fit, the stored surface and every
tracking decision use the tracker's own pose exactly as before.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from .surface_observation import move
from .surface_registration import LibraryMatcher


@dataclass(eq=False)
class _KeptFrame:
    """One frame's stored surface, and the published pose expressed in that surface."""

    points: np.ndarray
    pose_in_surface: np.ndarray


class _Registration:
    """A kept surface and the tracker's placed surface, as the registration solver takes them."""

    def __init__(self, kept, placed, reach_m):
        self.reference = self.reference_queries = kept.points
        self.target = self.target_queries = placed
        self.tree, self.reach_m = cKDTree(placed), reach_m

    def distances(self, camera_from_kept):
        return self.tree.query(move(self.reference, camera_from_kept))[0]

    def score(self, camera_from_kept):
        return float(np.mean(np.minimum(self.distances(camera_from_kept), self.reach_m) ** 2))


class EarlierFramePose:
    """Pose published for one object from an earlier frame's stored surface.

    The earlier frame is kept until the growth rule says its surface no longer
    matches the tracker's placed surface; it then becomes the frame right before,
    whose published pose came from the frame it replaces. It never goes back to an
    older frame. Error enters only at such a change, not at every frame.
    """

    def __init__(self, config, registration):
        self.config = config
        # The fit may use a solver that also needs images; this registration is points only.
        self.solver = LibraryMatcher(replace(registration, backend="small_gicp"))
        self.earlier = self.previous = None
        self.last_pose = self.last_published = None

    def update(self, pose, restarted, stored):
        """Return the pose to publish for a frame.

        ``pose`` is the tracker's own pose for the frame, or None when it has none;
        then nothing is published. ``restarted`` says object coordinates were newly
        initialized on this frame. ``stored`` is the stored surface after the frame,
        which ``pose`` places in the camera.
        """
        if pose is None:
            return None
        if restarted or self.earlier is None:
            self.earlier = self.previous = _KeptFrame(stored.copy(), np.eye(4))
            published = pose.copy()
        else:
            placed = move(stored, pose)
            # Until a kept frame says otherwise, the pose moves as the tracker's own did.
            published = pose @ np.linalg.inv(self.last_pose) @ self.last_published
            matched, registered = self._match(self.earlier, placed, published)
            if registered and matched is None and self.previous is not self.earlier:
                self.earlier = self.previous
                matched, _ = self._match(self.earlier, placed, published)
            this_frame = None
            if matched is not None:
                published = matched
            elif registered:
                # No earlier frame matches this one: the chain restarts here.
                this_frame = self.earlier = _KeptFrame(stored.copy(), np.linalg.inv(pose) @ published)
            self.previous = this_frame or _KeptFrame(stored.copy(), np.linalg.inv(pose) @ published)
        self.last_pose, self.last_published = pose, published
        return published

    def _match(self, kept, placed, expected):
        """Register a kept surface onto the tracker's placed surface.

        Returns the pose the kept frame gives when the growth rule accepts the
        match (at least ``growth_min_overlap`` of the kept points within
        ``growth_agreement_m`` of the placed surface), else None; and whether the
        solver had enough points to register at all.
        """
        clouds = _Registration(kept, placed, self.config.agreement_m)
        camera_from_kept, detail = self.solver.refine(clouds, expected @ np.linalg.inv(kept.pose_in_surface))
        self.solver.calls.clear()
        if not detail["library_levels"]:
            return None, False
        agreeing = clouds.distances(camera_from_kept) <= self.config.growth_agreement_m
        if np.mean(agreeing) < self.config.growth_min_overlap:
            return None, True
        return camera_from_kept @ kept.pose_in_surface, True

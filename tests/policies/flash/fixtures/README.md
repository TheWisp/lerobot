`ring_static_frame_100_101.npz` contains only metric source and target point
correspondences from the local sealed insertion recording, frames 100 and 101.
SAM3 masked the green ring, DINOv2-small matched patches against frame 100,
and aligned millimetre depth was unprojected using that recording's `cam_K.txt`.
The source array is in the frame-100 camera/object coordinate system; target
is in frame-101 camera coordinates. No raw RGB or depth is included. It
captures a real false rejection caused by an extra post-consensus refit.

`dowel_visible_growth_20261021.npz` contains the dowel's saved TrackEverything
3D query tracks and SAM3/depth support from insertion demo frames 100–489,
plus a sampled depth surface from frame 400 and the frame-489 mask/depth.
The original fixed-reference pose displacement is retained as a negative
control. It demonstrates that the old pose fit (computed before point growth)
projects the frame-400 surface mostly outside the frame-489 object mask,
whereas a causal rigid fit using newly visible point IDs remains on the
measured object. It stores no RGB, robot commands, or full episode.
It also includes a separately rerun 90-frame query set's frame-400/489 point
correspondences and initial pose, so the masked RGB-D surface correction has
an independent recorded acceptance case.

`ring_visible_motion_20261016.npz` stores 75 depth-supported TrackEverything
point frames for a visible ring moving with the tray in the 2026-10-16
11:21:49 real rollout, plus the initial measured surface and final aligned
mask/depth. It checks that a growing-point fit stays available and projects
onto the final visible RGB-D observation. The point model used future video
context, so this does not establish causal online tracking or 6D ground truth.
It stores no RGB or robot actions.

`dowel_held_frame_315.npz` contains a registered two-view dowel point model,
its frame-315 SAM3 mask and aligned depth, the frame-315 matched-patch pose,
and the same frame's point-group pose. The two reference views were frames
100 and 300, joined using the recorded group transforms. This fixture
documents a disagreement, not an independently measured ground-truth pose.

`dowel_live_visible_shape_20261020.npz` stores only the prepared dowel's
metric reference points, aligned depth inside two object masks, and camera
intrinsics from the failed 2026-10-20 startup scene. The full text-prompted
mask covers the visible dowel; the point-seeded mask covers only a fragment.
The other mask is the green ring, a same-frame negative identity case. No RGB,
robot state, or complete user episode is stored in this fixture.

`gamepad_reference_depth_20261028.npz` stores only the prepared gamepad's
first-view metric reference points, the frame-223/246/290/300/430 direct poses,
aligned depth and SAM3 masks, intrinsics and camera calibration from the `pick_place`
demo. It contains no RGB or robot commands. All five poses were labeled
observed by the earlier surface pipeline. The clean visible reference patch
agrees with measured depth at 290 and 300, but frame 430 has a large residual;
the fixture tests that a good current-to-reference patch fit alone does not
certify the whole transported reference or the hidden contact pose. A large
residual may also reflect a reference surface that is now occluded. These are
same-frame support checks, not independent ground truth or a verdict that the
old pose was wrong.

The gripper mostly hides the gamepad at 223 and 246. The cleaned connected
surface has less lateral extent than the earlier fit's own 90th-percentile
error, so it cannot certify a full rigid pose even though the fit passed its
old point-count and depth-error checks. Frames 290 and 300 provide the
complementary broader visible patch.

`image_matching_gamepad_168.npz` and `image_matching_dowel_240.npz` freeze
real-frame outputs from the implementation immediately before the 2026-11-02
LK/UFM adapter refactor. They include UFM input crops and raw network output,
SAM/depth acceptance inputs, expected correspondences and rigid motion, plus
scene-LK state and its next recorded RGB-D frame with expected IDs/pixels/3D
points. The adjacent JSON files identify source recordings, frame numbers and
SHA256 hashes of the original source files. They test refactor equivalence,
including rejected matches, not the accuracy of these estimates. No network,
checkpoint download or hardware is needed to run their tests.
These two recorded fixtures use Git LFS; run `git lfs pull` after checkout.

`gamepad_stationary.json` identifies the **real recorded integration test**, not
a saved tracker answer. It pins the RGB-D/mask input hash and UFM checkpoint.
Visual evidence covers stillness through frame 164 (7.24 s). The demonstrator
reports grasp around 9 s (±0.5 s), so the stationary check now extends through
frame 192 (8.47 s), before the earliest reported grasp. That occluded extension
uses a human annotation; it has no independent 6D pose labels. The earlier claim
of pickup in frames 165–170 was unsupported. The test runs
through frame 280 and requires subsequent movement, so freezing cannot pass.
The 5 mm / 5° stationary budgets were fixed before the fix and are never inputs
to inference. This does not certify absolute pose or post-grasp accuracy.

With the recording and checkpoint cached locally, run from the repository:

```bash
FLASH_RUN_RECORDED_TESTS=1 HF_HUB_OFFLINE=1 PYTHONPATH=src:. \
  uv run python -m pytest -q -s tests/policies/flash/test_gamepad_stationary_integration.py
```

Use the experiment's virtual environment if the project environment lacks UFM.
The test writes diagnostics to pytest's temporary directory, never to the demo.
It skips explicitly if the data/model/CUDA prerequisite is missing. It uses the
saved masks; segmentation generation is outside this test.

`green_controller_retained_view_20261107.npz` stores two cropped RGB-D frames
(430 and 436) with their SAM masks from the saved live clip
`saved-d6d3d3b38e7944e49c5b80be224f8cb4` (green game controller, a hand
approaching its right edge), the 758-point saved surface the live fit used at
frame 436, the pose accepted at frame 430, the group prediction checked at
frame 436, and the pipeline settings. Neither object nor camera moved between
the frames (0.02 mm at the surface centre). Fitting the surface against the
current mask and depth alone passes (99.3% overlap, 1.31 mm median), while the
retained frame-430 depth view rejected the prediction live: 22 of 2754 current
points, all inside both masks and 3-7 px from the silhouette, met frame-430 rim
depth 4-10 mm farther than frame 436 and the saved surface read there. The crop
(x 400-664, y 368-576, offsets multiples of the validation tile) reproduces the
recorded exposed weights exactly. The provenance array names the clip, frames,
recorded verdicts and code commit. No robot state or full episode is stored.

`pregrasp_drift_20261201/` freezes 140 images of the demo "demo with wrist new
clean" (`542a617486774239a551df3ffef6deda`, SO-107 arm, overhead RealSense
848x480 at 30 fps): the reference image 0, then every image from 250 to 388. A
green gamepad lies still on the tray until the gripper first pushes on it at
image 389; from image 264 the arm's cable and then the gripper pass over it and
hide up to 27% of it. `overhead.mp4` holds the recording's own AV1
packets for those images (copied, not re-encoded; every second image is a key
frame), and `manifest.json` the SHA-256 of each decoded image.
`observations.npz` holds the saved FoundationStereo depth inside `depth_region`
in 0.05 mm steps (missing elsewhere), the saved SAM3 mask of the gamepad, and
the intrinsics. 7.4 MiB in Git LFS. `manifest.json` also gives the evidence that
the gamepad is still. In the source tracking (both objects, every image,
settings equal to the shared defaults) the gamepad's published pose drifted
from 1.4 mm at image 262 to 15.6 mm at 388 (mean distance of its points from
their reference positions) with status `observed_candidate` throughout. There
are no independent 6D pose labels; the truth is the reference pose because the
gamepad did not move. Regenerate from a local copy of the recording and its
editor tracking folder:

```bash
PYTHONPATH=src:. uv run python -m benchmarks.flash_pregrasp_drift --export RECORDING TRACKING
```

`test_pregrasp_drift_regression.py` starts the tracker fresh at image 0 with
the shared default settings plus `pose_from_earlier_frame`, one solver thread, and
the gamepad alone. With a clear view (images 250-263) the published pose must be
within the 5 mm / 5° budget of `gamepad_stationary.json` from the reference pose.
At image 388, the last still image and the pose a grasp would use, the published
pose must be closer to the reference pose than the tracker's own, in position and
orientation; at every image after the cable has gone (from 346), the published
centre must be. Images covered by the cable are not
checked: their depth is distorted. A further check requires the unoccluded images
250-263 to be observed, so a tracker that publishes nothing cannot pass.

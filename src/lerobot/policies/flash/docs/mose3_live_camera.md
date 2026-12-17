# MoSE3 camera tracking

In **FLASH → Demo editor → Settings**, choose a calibrated camera and select
**MoSE3 anchors** as the tracker. Save the setup, choose the tracking options
and click **Start camera**. Select an object by name or click **Pick object**
and click the object in the image. Selection segments the object once, chooses
persistent image landmarks and starts tracking in the full image. Switching
trackers preserves the saved surface results.

Older camera bookmarks open the editor. **Camera history** lists recent frames
and saved clips. Choose a clip to play it or **Return to camera** to leave playback.

## Processing choices

The toolbar above the viewer controls contains the session's image count,
processing choice, depth source and frame-retention strategy.

| Choice              | During initialization                             | Each tracked frame                                                       | Display                                                                     |
| ------------------- | ------------------------------------------------- | ------------------------------------------------------------------------ | --------------------------------------------------------------------------- |
| MoSE3 only          | RGB and selection mask                            | Full RGB images into MoSE3                                               | Native image points, visibility and local axes in 2D                        |
| MoSE3 + robot scale | Initial sensor depth establishes metres           | MoSE3 predicted 3D clouds fitted to one rigid object motion              | Metric object anchors                                                       |
| MoSE3 + RGB-D fit   | Selected external depth establishes the reference | MoSE3 pixels, current mask and external depth fitted to one rigid motion | Metric anchors; labelled model prediction when depth fitting is unavailable |

“Depth source” chooses the camera's sensor depth or FoundationStereo. It is a
depth model choice, not a tracking provider. Native predictions remain available
for comparison and are never shifted to agree with the initial reconstruction.
Changing the display source does not run inference again.

The provider, image count, pose processing and depth source are fixed while the
camera session runs. Recent versus retained-visible history can change while
inspecting the camera. Disabled view controls reflect the active provider:
MoSE3 does not produce stored surfaces, scene groups or rejected surface fits.
Native output does not provide metric scene geometry.

## Model inputs and identities

Four images are the live default; eight is also selectable. The fixed first live
image and the two newest captures stay in the window as soon as they exist.
With **Retain visible**, objects matched on the same capture share the remaining
slots. The newest distinct visible captures go first, then recent images fill
any space. The model sees each capture once, in time order. For four images
there is room for one extra visible capture. Eight images leave five slots.

Objects with identical input frames share one MoSE3 prediction. Each keeps its
own points and pose. Objects first matched at different times keep separate
windows. For example, if the gamepad first matches on frame 16 and the ring
on frame 19, four-image tracking makes two calls per update, each with four
images. Each object's points refer to its own first image. This extra cost
persists even when both objects become visible together
([#329](https://github.com/TheWisp/lerobot/issues/329)). The decoder processes
the entire window on every update.

**MoSE3 crop** is on by default for **MoSE3 + RGB-D fit** demo preview and
Apply. Change it in the camera toolbar before starting the camera. Turn it off
to use full images. The encoder reuses features of unchanged images with
either setting. The initial demo-to-live match is unchanged. Other pose modes
and manual point or name selection use full images for tracking.

All MoSE3 tracking paths use one scale for both image axes. FLASH sets the
long edge to 518 pixels, rounds the short edge to a whole 14-pixel patch,
and trims the excess equally on opposite sides. At 1280 × 720 the resulting
518 × 294 image omits 5.71 camera pixels on each side. At 1280 × 960 it
is 518 × 392. This trim also applies with MoSE3 crop off. Camera pixels
outside that grid cannot supply initial tracking points. FLASH maps points
back to the original camera pixels before sampling depth.

In the processed 2D view, select **View options → Crop region** to outline
the area MoSE3 used for the displayed tracking result. The overlay is off
by default and can change during tracking. Playback uses the saved rectangle
when available. This display option has no effect on model inputs.

MoSE3 crop takes a rectangle around all tracked objects. The minimum on
each axis is two thirds of its patches, rounded down (336 × 196 for a
518 × 294 image). The same slice goes to MoSE3 for every
image in the update, including the initial reference. Pixel scale stays fixed.
When a full-view mask comes within 28 pixels of an edge, FLASH expands the
rectangle in 14-pixel steps on the next update and discards old features.
The region never shrinks during a run. A sudden jump can miss an update.
If segmentation also loses the object, the region stays put until new mask
evidence arrives. A new Apply resets the region and features.

**Depth crop** is a separate option for FoundationStereo in MoSE3 RGB-D
demo tracking. It defaults on. Choose it before camera startup. It can use
a smaller infrared pair even when MoSE3 uses the full RGB image. The 2D
outline always shows the MoSE3 input. Turning off Depth crop keeps full
stereo while leaving the MoSE3 image and encoder cache unchanged.

The first match uses full stereo. Subsequent updates can use the optional
`fixed-384x640-d192-i8` TensorRT engine beside `fixed-480x864-d192-i8`.
Both infrared images use one crop origin. FLASH uses full stereo if the
small engine is absent or the target region cannot fit in both views over
the assumed 0.22–0.70 m tabletop range. Cropped depth can leave pixels
outside the region without an estimate. Surface tracking uses full stereo.

Depth, masks and MoSE3 can run concurrently on the same capture.
Use frame age for latency because the stage times overlap.

Landmarks rank image corners, distinct local appearance and spatial coverage.
Their IDs remain fixed after selection; a small or weakly textured object can
have fewer displayed landmarks than the maximum. The model also tracks a denser
object-owned support set. The displayed count is not the model's point count.

Retaining a visible image uses model visibility on the eligible displayed
landmarks. It is not an independent test that the correct object is visible:
confident drift can retain an occluder. This remains a limitation. Native
predictions in the first image may differ from the original query pixels; that
disagreement is recorded, not corrected by shifting subsequent predictions.

The rolling history stores frame identity, effective settings and diagnostics.
The debug publisher exposes the actual input window only while subscribed,
with bounded thumbnail work. The reference/debug widget shows the actual model inputs in a chronological strip,
with a switch between displayed landmarks and all valid object queries.

## Setup

Install MoSE3 in the Python environment used by the GUI's tracking worker, on a
CUDA GPU. The prototype was tested with the upstream source at
`bfd2ab3dbda6b2808473855567137d37cd6413d4`:

```bash
uv pip install --python /path/to/gui/python \
  'accelerate>=1.14.0,<2.0.0' \
  'mose3 @ git+https://github.com/mose3-tracker/MoSE3.git@bfd2ab3dbda6b2808473855567137d37cd6413d4'
```

The worker loads pretrained weights from `mose3-tracker/MoSE3` at pinned revision
`5280ca2ea4c8cf41ac174645fd3aada430af7f40`, using the normal Hugging Face cache.
The first selection may download weights. There is no training step. Model imports
and inference occur in the camera process; the ordinary surface path has no MoSE3
dependency. Stop camera releases the process and its GPU memory.

The first object selection loads MoSE3 and SAM. The status names each loading or
search stage and shows elapsed seconds for that stage. Later selections reuse both
models until the camera is stopped. MoSE3 first checks its pinned local checkpoint,
constructs empty parameters, then assigns the saved weights before moving to CUDA;
it does not initialize random CPU weights that would immediately be discarded.

## Interpretation

Fit residuals measure consistency of accepted correspondences; they are not
physical grasp error. A model-motion fallback is a prediction, not a depth
observation. RGB-D fitting and robot-scale processing assume rigid object motion.
For the meanings and coordinate systems, see the [tracking glossary](glossary.md#mose3-output-and-pose-processing).

## Demo preview and warm Apply

In the demo editor, select a saved demo from the dropdown. Previous/next selects
one of its authored keyframes or same-reference ranges. Matching starts when a
stage is selected; a failed selection leaves the camera running and offers Retry.
The reference widget expands upward, can be pinned and dragged, and has an
independent clip player with pause, seek and optional looping.

The demo and live images are segmented for initial correspondence. Equal-size
crops establish a set of shared point identities. After that match, the initial
live capture becomes the fixed query. The first and subsequent captures use
the same image grid. Demo images never enter the live temporal window.

Selecting a demo prepares its references and robot kinematics without connecting
motors. Every required object has a persistent session. Stage navigation changes
which reference is shown; it does not replace those sessions or their points.
Each **Apply** keeps the camera, loaded models and prepared demo points. It
discards the live matches and frame history, then matches every required object
again on fresh captures. Moving the objects between runs needs no camera restart.
Only a ready result for this rollout can start execution and recording.
The existing surface execution path remains separately available.

| Processing  | Recorded preparation and initial match                                   | Live execution                                                          |
| ----------- | ------------------------------------------------------------------------ | ----------------------------------------------------------------------- |
| MoSE3 only  | Native model correspondences                                             | Preview only; Apply rejects before connecting motors                    |
| Robot scale | Initial sensor depth grounds predicted 3D motion                         | Model motion with fixed initial scale; no ongoing depth or segmentation |
| RGB-D fit   | The selected external-depth provider supplies corresponding image depths | Same tracked-pixel/depth fit, with labelled model-motion fallback       |

FoundationStereo preparation uses the demo's recorded IR pair. It does not use
current live depth for a recorded image. Missing recorded stereo inputs cause an
explicit error. Recorded depth is cached per immutable capture and provider, so
changing stage ranges can reuse unchanged depth images. MoSE3 preparation has its
own execution protocol and model revision; it does not overwrite surface results.
The demo's ordinary recorded tracking overlays still describe the surface track.

A completed run captures a short final scene, closes motor execution and finalizes
its recording automatically. The warm camera and its wrist preview stay open.
Camera/pose settings are frozen during execution. Retention can change during
inspection but is frozen for a run. Initial matching and later processing record
visible support, inliers, residuals, reconstruction disagreement and source labels.
IK residuals and motor feedback are separate execution evidence.

When metric evidence temporarily becomes unavailable, a solved queue refill is
kept pending rather than consumed and lost. Execution uses exactly the authored
action ranges. Lift clearance, virtual waypoints and collision-free transitions
remain a separate problem: [issue 311](https://github.com/TheWisp/lerobot/issues/311).

Known limits remain: initially rejected landmarks stay rejected for that session;
model visibility can accept an occluder; and metric consistency is not a measured
physical grasp error. The regression clip and experimental appearance comparison
live under `tests/policies/flash`; the appearance gate is not enabled in production.

## Saved rollout inspection

A rollout reuses the reference widget without sending commands to a live camera.
The selected stage follows the controller's intended keyframe on its recorded
clock, independently of which object the tracker can currently observe. Clip
playback remains independent; scrubbing the rollout selects its recorded stage
and latest saved model input window at or before that capture.

Playback prefetches recorded processed images and holds at an unavailable image
rather than skipping it because of network delay. It cannot manufacture camera
frames that were never recorded. The live performance overlay is hidden during
rollout playback; saved tracking capabilities determine which view controls exist.
Only landmarks accepted at initialization appear as tracked gizmos. An older
recording without saved reference axes is shown without invented axes.

The diagnostics panel separates initial alignment, accepted RGB-D fitting,
model-motion consistency, pose change, IK residual and feedback-versus-command
error. Pose change includes real object motion; these quantities do not establish
physical grasp or placement error. Timing includes recorded tracking throughput
and startup delay, with overlapping processing durations labelled separately.

The library shows each rollout's stored size and a confirmed Delete action.
Deletion removes that rollout and its camera data, preserving the source demo;
an executing rollout cannot be deleted. Reset robot stays in the rollout view,
releasing an idle warm camera if necessary before reset. The reference widget can
be dragged across the application viewport.

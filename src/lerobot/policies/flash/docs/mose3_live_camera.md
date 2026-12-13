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
image and current image are always present. Remaining slots hold recent images,
optionally including one retained image. Inputs are ordered by capture time and
contain no future image. Startup can have fewer unique captures.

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
with bounded thumbnail work. The reference/debug widget and demo-stage matching
are supplied by the demo-preview integration.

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

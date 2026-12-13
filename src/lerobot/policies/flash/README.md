# FLASH

The GUI's **FLASH** tab has three views:

- **Video examples:** select an RGB-D recording, play or scrub it, compare saved
  methods and scores, inspect the 3D scene, or rerun one or all examples.
- **Live camera:** open an RGB-D camera, name an object or use Pick object, then
  inspect the mask, fitted surface, axes and motion groups in 2D or 3D. This view
  never moves the robot.
- **Demo editor:** record a demonstration at 30 fps, select its objects, mark
  keyframe ranges relative to an object or the robot base, and review the demo
  tracking. **Apply to robot** replays the demo against the objects' live poses,
  **Stop robot** ends the run, and **Reset robot** returns the arm to the rest
  position saved in its robot profile. Each run is saved as a rollout. A run
  also records the robot profile's other OpenCV cameras, such as a wrist
  camera; the rollout shows each one beside the main view, at the image it had
  when the main view's image arrived.

Video examples and the live camera use `SurfaceFrameSession.step`; the demo
editor's `DemoRunTracker` uses the same session. Each result records the image
matcher, surface matcher, depth source and other settings it ran with. In the
demo editor, tracking made by an older pipeline version is rebuilt before it is
shown or applied.

Geometry checks reject poses that contradict reliable measured depth. Texture
and outline coverage rank compatible poses; they cannot excuse protrusion into
measured empty space. Missing depth and occlusion are unknown evidence. Tracking
remains imperfect, especially through occlusion and recovery.

## Demo execution

The action path is in `demo_execution.py` and `demo_live_worker.py`. Every run
first moves to the saved rest position; Stop interrupts that move and prevents
any demo command. Planning starts from the joints read back afterwards. For each
keyframe range, the tool poses are taken relative to the range's object, placed
at that object's live pose, and converted to joint actions through the robot's
`CartesianModel`. `ActionQueue` and `MotorLoop` send them at 30 Hz; when the
object's pose changes, a new plan replaces only the commands not yet sent.
Demo editor **Settings → Execution → Action queue size** sets the maximum
number of queued commands (`queue_actions` in the saved editor settings).
It defaults to six commands (200 ms), with a minimum of two. The planning thread
fills it when half or fewer remain, continuing the same IK sequence and approach move.
The remaining trajectory is solved as needed. If planning falls behind, the motor
loop keeps reading state and leaves the last commanded goal in place; it resumes
the sequence without skipping demo or gripper commands when the next chunk arrives.
Fixed demo geometry is validated once before execution. Replanning transforms
only the needed targets using the new object pose. Pink reuses its configuration
within each IK solve, with one kinematics update per correction; its task weights,
joint limits, convergence threshold and iteration budget are unchanged.

Known limits:

- IK for later commands runs when the queue needs them. A later solver error
  fails the run after earlier commands may already have executed.
- `CartesianModel.inverse` can return an approximate, joint-clipped solution
  without checking that the tool reaches the requested pose.
- A new plan starts where the arm should be for the object's new pose, not where
  the arm is. A large object move therefore becomes one large command, and
  nothing in the software limits how fast the arm follows it.
- Queue completion means the actions were sent. It does not establish that the
  tool reached the goal or that the manipulation succeeded.

## Further reading

- [Glossary](docs/glossary.md): the terms used in this code and its docs.
- [Pipeline and limitations](docs/tracking_pipeline.md): data flow, geometry,
  groups, uncertainty and surface growth.
- [Configuration reference](docs/pipeline_settings.md): settings shared by
  recorded benchmarks and the live camera, including iteration limits.
- [Research evidence](https://github.com/TheWisp/lerobot/blob/29a575fe8a8621ebf38990a8af578d3ed02f5ede/docs/proofs/flash-tracker-restart/RESEARCH.md):
  dated experiments, rejected approaches, comparisons and measured trade-offs.

Saved playback keeps the solver and settings it ran with and never reruns
inference. Rerunning an old SciPy configuration selects the maintained fitter
and records that change; the previous result is unchanged.

## MoSE3 live camera

The live inspector can use [MoSE3 tracking](docs/mose3_live_camera.md) alongside
the established surface provider. Pose processing and depth are explicit choices;
native predictions remain available without metric fitting.

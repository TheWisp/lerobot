# FLASH

The GUI's **FLASH** tab has three views:

- **Video examples:** select an RGB-D recording, play or scrub it, compare saved
  methods and scores, inspect the 3D scene, or rerun one or all examples.
- **Live camera:** open an RGB-D camera, name an object or use Pick object, then
  inspect the mask, fitted surface, axes and motion groups in 2D or 3D. This view
  never moves the robot.
- **Demo editor:** record a demonstration at 30 fps, select its objects, mark
  keyframe ranges relative to an object or World, and review the demo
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
`CartesianModel`. `ActionQueue` and `MotorLoop` send them at 30 Hz. A single
object range can update unsent commands as its pose changes until grasping.
Overlapping ranges and changes of reference use a fixed snapshot at entry.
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

### Bimanual SO107

Choose a `bi_so107_follower` and a matching leader in the demo editor. Save
a rest position for both arms. Record a new demo with all 14 channels. Existing
single-arm demos still require their original robot.

Measure each tool and calibrate both bases against the same fixed scene
camera. In Robot Setup, set the follower's `geometry_path` to the folder
containing the two measurements. Keep motor calibration in `calibration_dir`.

For a robot ID of `rig`, use `rig_left.json` and `rig_right.json`. Each file
is an ordinary SO107 geometry measurement with its own matching robot ID,
`tool_point.offset_m`, joint corrections and one camera's `T_base_cam`.
Both camera identities must match. Names such as `overhead` and `top` can
differ when both identify the same serial. Select one of those names in
the robot profile. If the files contain multiple cameras, supply a combined
geometry file with `robot_id`, `shared_camera` and the measurements under
`arms.left` and `arms.right` using the same camera key.

FLASH saves both measurements in the recording. The editor checks them
again when preparing and applying a demo, including cached plans.

FLASH converts each demonstrated tool pose from its own arm base into the
selected camera frame. It adapts both paths there, then converts each target
into that arm's base for IK. Neither arm defines the common frame. World
marks a fixed workspace reference. On a fixed rig its axes coincide with
the scene camera at recording time. Moving cameras and bases would require
time-dependent transforms and are currently unsupported.

Execution plan v7 records the planning frame, camera-to-base transforms,
arm selections and the start and end references for each tool.
The editor rebuilds older plans from the original demos. Saved rollouts
keep their recorded targets in base coordinates and use their own calibration
for playback.

### Two arms on the same timeline

The arm tracks open on the full recording. Diamonds mark individual keyframes
and colored bands mark ranges. Empty space means the arm has no annotation
there. A gray **World** band explicitly uses the recorded workspace pose.
Uncheck **Full recording** to focus on the span from the first mark to the last.

Use **+** on an arm's track to add a keyframe at the playhead, or drag in
empty space to mark a range. Click a segment to edit its frames and references.
Hover over a range and use **×**, or focus a segment and press **Delete**.
A segment marked **Both** is shared. Editing or deleting it affects both arms.

The **Mark start** and **Mark end** controls also work with **Left**, **Right**
or **Both**. Ranges can overlap when they address different arms. Older
two-arm demos without an arm selection apply to both arms. A tool with no range
in a stage still follows its recorded workspace path and gripper commands.

Choose **Same as start** to keep a reference throughout the range. To push
an object to a fixed place, end the approach at contact, then choose the
object as the start reference and **World** as the end reference of the push.
Keep the retreat relative to World.

| Arm   | Approach        | Push                     | Retreat        |
| ----- | --------------- | ------------------------ | -------------- |
| Left  | Gamepad, 40–209 | Gamepad → World, 210–355 | World, 356–445 |
| Right | Ring, 40–179    | Ring → World, 180–350    | World, 351–445 |

Choose **Left** or **Right** in the reference widget. The arrows step through
that arm's marked ranges and individual keyframes, skipping gaps. Live preview
remembers the last stage you inspected on each arm. During rollout playback,
switching arms keeps the current time. At demo frame 190, for example, the
left arm is approaching the gamepad (stage 1) while the right arm is already
pushing the ring (stage 2). An unmarked interval has no stage on that arm.

FLASH matches both objects before approaching and holds those matches during
the coordinated movement. If the gamepad starts 2 cm left of its recorded
position, the left tool starts 2 cm left, moves through a 1 cm offset halfway
through the push, and finishes at its recorded workspace pose. The reference
change uses a smooth interpolation of the two possible poses for each recorded
sample. The right tool uses the ring's offset and its own timing. Gaps within
an overlapping motion interpolate between adjacent references, using World
at an unmarked outer edge.

Each arm keeps its own IK and gripper commands. The longer approach sets the
duration for both arms. The controller sends one combined command per demo
frame. There is no inter-arm collision planning.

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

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

## Saved preferences

**Save setup** writes the selected profiles, camera, tracking configuration
and default queue size to `~/.config/lerobot/flash/editor/settings.json` on
the GUI host. If `LEROBOT_GUI_CONFIG_DIR` is set, the file is under
`$LEROBOT_GUI_CONFIG_DIR/flash/editor/`.

The live toolbar, camera depth filters and **Control options** save changes
automatically to the same file. The next editor session restores them across
demos, including the smoothing choice when closed loop is off. Sensor filters
apply to sensor depth in preview and execution. Demo recording keeps raw depth.

The browser remembers view modes, overlays, playback preferences and panel
layout for each GUI address. If a recording lacks the data for a preferred
view, FLASH can show a supported view without changing the preference.
Opening FLASH does not start the camera or run a demo.

### Adding a control

Give the control a stable `name` or `id` inside an existing preference panel.
Use `data-preferences="view"` for browser preferences or `data-preferences="auto"`
for server preferences. The [FLASH settings skill](../../../../.agents/skills/flash-settings/SKILL.md)
shows how to add a toggle, a control option or a validated setup field and
verify that the saved value takes effect after reload.

## Demo execution

The action path is in `demo_execution.py` and `demo_live_worker.py`. Every run
first moves to the saved rest position; Stop interrupts that move and prevents
any demo command. Planning starts from the joints read back afterwards.
The demo stage supplies timed tool targets and gripper commands. The robot's
`CartesianModel` converts targets to joint actions. `ActionQueue` and `MotorLoop`
send them at 30 Hz.

In either **Live** or a saved demo, open **Control options** beside **Apply to
robot**. Hover over a setting for details. Apply uses these settings for the entire run.

**Closed loop** is off by default. FLASH plans each stage using the object's
position and orientation at the start of that stage. Tracking continues, but
later changes do not affect the current path. Overlapping arm stages and
connected transitions share the same start. Each separate stage uses the
latest object positions and orientations when its approach is planned.
In this mode the planner reads only each stage's entry from the saved track. A poor initial match or inverse kinematics solution
can still cause sudden motion in either mode.

With **Closed loop** enabled, each valid observation updates the relative target.
FLASH looks up the last demo command sent by the time the image was captured.
It compares the object's live [position and orientation](docs/glossary.md#object-coordinates-and-pose) with the recorded
object at that sample and applies the difference to upcoming
tool targets. If a push moves the object exactly as demonstrated, the next target
advances by the recorded amount. Gripper changes leave feedback active. Only
the references and transitions marked in the demo determine which updates apply.
A missing recorded pose leaves the previous alignment in place for that sample.

With MoSE3 selected, saving or opening a demo prepares the recorded object
tracks for playback and Apply. Each stage starts with up to eight images spaced
from the selected reference through the entry frame. Each following batch uses
that reference and up to seven consecutive frames, ending at the stage boundary.
An object with no stage yet can be previewed from its reference to the end
of the recording. Unmarked gaps between stages have no planned poses.

The editor stores results under the episode's `mose3/` directory, separately
from surface tracking. The first pass can take over a minute.

- `samples/` stores the [MoSE3 predictions](docs/glossary.md#mose3-output-and-pose-processing)
  for every queried point, including hidden ones. Each batch keeps the ordered
  frame IDs, reference pixels, 2D tracks in recorded image pixels, 3D tracks
  in model camera units, visibility scores, focal length and the reference
  features used to derive local rotations.
- `masks/` stores the reference and every SAM mask for a recorded RGB-D range,
  including empty masks. SAM depends on earlier images, so only a complete
  sequence with the same selection, range and SAM settings can be reused.
- `tracks/` stores the resulting poses and displayed landmarks for each range.
  Changing pose processing or depth can reuse the same samples and masks.

A new plan reuses unchanged ranges. Moving a stage boundary can change the
images in a batch. Reuse requires the same model, ordered images and query
pixels. Each Apply matches the live scene again.

Demo editor **Settings → Execution → Action queue size** sets the maximum
number of queued commands (`queue_actions` in the saved editor settings).
**Control options → Action queue** overrides that value until cleared, including after a restart.
Clear it to use the saved size, initially six commands (200 ms), with a minimum of two. The planning thread
fills it when half or fewer remain, continuing the same IK sequence and approach move.
The remaining trajectory is solved as needed. If planning falls behind, the motor
loop keeps reading state and leaves the last commanded goal in place; it resumes
the sequence without skipping demo or gripper commands when the next chunk arrives.
Fixed demo geometry is validated once before execution. Replanning transforms
only the needed targets using the new object pose. Pink reuses its configuration
within each IK solve, with one kinematics update per correction; its task weights,
joint limits, convergence threshold and iteration budget are unchanged.

### Smoothing a replacement plan

**Smoothing** is checked by default and available only with **Closed loop**.
Turn it off to use each updated target in full. With smoothing on, before IK,
`plan_demo_range` blends each replacement with the unsent target for the
same demo frame. With four overlapping commands the new trajectory gets
25%, 50%, 75% and 100% of the weight. Positions interpolate linearly and
rotations follow the shortest path. The recorded gripper commands and
demo times stay fixed. The approach has its own interpolation.

A longer queue can add lag, especially when updates arrive before the blend
finishes. With zero or one command left, the full change can arrive in one
tick. To diagnose lag, look for `evidence.new_target_weights` on
`plan.published` in the rollout's `events.jsonl`. Match the frame to the
actual command because some queued frames may have been sent during IK.

Known limits:

- IK for later commands runs when the queue needs them. A later solver error
  fails the run after earlier commands may already have executed.
- `CartesianModel.inverse` can return an approximate, joint-clipped solution
  without checking that the tool reaches the requested pose.
- Smoothing depends on the remaining queue. It cannot guarantee a bound on
  joint speed or tool motion, especially near a joint limit.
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

Tools can share a reference, use different references or follow World.
In this example FLASH matches both objects before approaching.
If the gamepad stays 2 cm left of its recorded position, the left tool starts
2 cm left, moves through a 1 cm offset halfway through the push, and finishes
at its recorded workspace pose. The reference
change uses a smooth interpolation of the two possible poses for each recorded
sample. The right tool uses the ring's offset and its own timing. Gaps within
an overlapping motion interpolate between adjacent references, using World
at an unmarked outer edge.

With closed loop on, FLASH replaces unsent targets on the same demo clock. Already issued commands
and recorded gripper actions stay unchanged.

In all three MoSE3 modes, optical flow follows pixels from one camera image
to the next. Each MoSE3 result starts a fresh set of tracks at its own image.
The worker keeps the last 16 grayscale captures to catch up while the model
runs. It fits motion once from the original pixels to the newest capture, so
intermediate images never add up rotations or depth changes. All objects
share each image pair. RGB-D fit uses corners inside the current mask.
The other modes use visible MoSE3 points without running segmentation or
depth again. An affine fit moves the landmark centre in the image. Only the in-plane rotation transfers to
the [object pose](docs/glossary.md#object-coordinates-and-pose). Tilt stays fixed.

In RGB-D fit, the worker also measures the change in distance at matched pixels
using raw sensor depth from both images, even when the model frames use
FoundationStereo. It takes the median change across at least six inliers with
valid depth in both 5×5 patches. With less evidence or in the other modes,
distance stays fixed until the next model result.
MoSE3 only keeps the model's units for preview. The two robot modes use metres.

Switch **Optical flow** beside **Frame strategy** in Live. The setting applies
to both the processed 2D preview and Apply, even during a run. Off sends only
model observations. Closed loop separately controls whether new poses change
unsent targets within a stage. The preview displays the latest SAM outline
unchanged until the next segmentation result, even when optical flow misses
a frame. With optical flow on, the camera summary shows the rate
of distinct images drawn. Expand it to compare image age and model timing.

A missed match holds that object's last estimate with its actual capture
time. A blank image leaves the previous features available for the next
capture. Objects that run out of matches while others continue get fresh
features at the next model result. Dashed axes indicate uncertain visibility or a held pose. Losing the
object clears the estimate. The planner still checks the one-second age limit
against the original model image. Native MoSE3, depth, 3D and recorded model
results stay tied to their original frames.
With **Closed loop** off the planner can use that estimate at stage entry.
Only **Closed loop** allows further estimates to change the same stage.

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

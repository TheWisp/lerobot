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
  position saved in its robot profile. Each run is saved as a rollout.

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

The editor's **Safety check** selector applies to demo runs, including their
initial rest move. It defaults to **Emergency stop** on each page load and is
locked while a run is active. Recording, teleoperation and the separate Reset
robot command keep their existing behavior.

| Mode           | IK result                                                | Joint goal before dispatch                                               |
| -------------- | -------------------------------------------------------- | ------------------------------------------------------------------------ |
| Off            | Accept the existing solver result                        | Existing driver behavior                                                 |
| Best effort    | Report a miss and accept the joint-limited approximation | Clip to calibrated joint bounds and any configured `max_relative_target` |
| Emergency stop | Reject a tool-pose miss over the tolerance               | Reject goals outside those same bounds                                   |

IK checks use FK after each solve, in the planning thread. Defaults are **10 mm**
position error and **10°** rotation error; either exceeding its tolerance rejects
the result. The run API accepts `motion_checks` with `mode`,
`position_tolerance_m`, and `orientation_tolerance_deg`, and records them in the
rollout. These are task acceptance thresholds, not physical safety limits.
A rejected solve means “no acceptable IK solution found,” not a proof that no
solution exists. Emergency stop (API mode `stop`) rejects the entire new range
before publishing it.

On cancellation or failure after a command was attempted, execution reads the
joints again and requests a position hold before disconnecting. The hold bypasses
the event journal so a logging failure cannot prevent the write. Failure to read
or write the hold is reported. The robot profile still controls whether torque
is disabled on disconnect.

Known limits:

- These checks do not detect collisions, limit acceleration, check measured tool
  tracking error, or provide controlled braking. Hardware stopping is unverified.
- A new plan starts where the arm should be for the object's new pose, not where
  the arm is. A large object move therefore becomes one large command, and
  there is no velocity limit here. `max_relative_target`, when configured in the
  robot profile, bounds the goal's distance from measured joints in action units.
  It is optional and does not establish a speed or acceleration limit.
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

# Camera-to-base and end-effector calibration

Status: proposed
State of the work: [#293](https://github.com/TheWisp/lerobot/pull/293) for the
design; the 3D viewer taking the pose from recordings is
[#268](https://github.com/TheWisp/lerobot/issues/268).

[FLASH](#flash) replays a [demo](#demo) by tracking an object in a fixed camera
and moving the end effector relative to it. It needs two measurements of each
robot: the fixed camera's pose in the arm's base frame, and where the
fingertips actually are, the [tool point](#tool-point). Both depend on the
arm's joint zeros, which can be a few degrees off, and a camera looking down
cannot see the gripper. The 3D dataset viewer needs the same camera pose.
Without these measurements FLASH does not record or run on a robot.

**Proposal.** Robot Setup gets a Camera Calibration section. The operator
prints the [tags](#tag) it provides and spreads them where the camera sees and
the arm reaches. Dragging a handle on the gripper (the [gizmo](#gizmo)), they
touch one tag corner from several angles to find the fingertip, then touch more
corners. One fit gives the camera pose, the [tool point](#tool-point) and
[joint-zero corrections](#joint-zero-correction); Verify sends the arm back to
corners and measures the [revisit miss](#revisit-miss). Save writes one
[arm calibration file](#arm-calibration-file) per arm, beside its motor
calibration, and recordings copy it.

```mermaid
flowchart TB
  B["Print the tags the section gives, put them where the arm reaches"] --> T["Fixed camera measures each tag while nothing covers it"]
  T --> P["Find the fingertip: touch one corner from several orientations"]
  P --> H["Touch corners of the tags you choose, resting without pushing"]
  H --> F["Fit: camera pose, tool point, joint-zero corrections"]
  F --> K["Verify: the arm revisits corners from the camera alone; measure the miss"]
  K --> S["Save"]
  S --> A[("Arm calibration file, beside the arm's motor calibration")]
  A --> G["Robot geometry: the robot's arm files, assembled"]
  G --> R["FLASH recording copies it into the dataset"]
  R --> D[("Recording: info.robot_geometry")]
  D --> V["3D dataset viewer"]
  D --> X["FLASH editor and run"]
  G --> X
```

## Scope

In: fixed cameras on one-arm and two-arm robots, checked on the SO-107
(`so107_follower_gravity`) and OpenArm2 (`openarm_follower`,
`bi_openarm_follower`); the Robot Setup section, the tags, touching, the fit and
verifying; the file format and how profiles find it; the 3D viewer reading the
pose from recordings; FLASH running a demo recorded under another calibration.

Out, and why:

- **Running a demo on a robot other than the one that recorded it.** FLASH aims
  for it, and it needs its own design. Here a demo runs with the live robot's
  calibration.
- **Which arm FLASH runs on a two-arm robot.** The FLASH editor's choice. Until
  it names an arm, FLASH refuses a two-arm profile; a one-arm profile of either
  arm uses the same file.
- **The two-arm SO-107 (`bi_so107_follower`).** It has no Cartesian model; it
  joins through the same mechanism once it has one.
- **Wrist cameras.** Their pose moves with the joints, which is a different
  fit.
- **Intrinsics.** They come from the camera's SDK.
- **Moving calibration between machines, and noticing a moved camera.** Files
  stay on their machine, as motor calibration does, and a moved camera keeps
  its serial number ([O12](#o12)).

Non-goals: arm accuracy while the gripper presses on something ([O4](#o4));
replacing motor calibration.

"Fixed" means fixed to the arm's base between calibration and use. Moving the
camera, or a lifter that carries the arms, needs a new calibration.

## Requirements

FLASH cannot run without the camera pose and the tool point, so getting them on
every robot comes first. Then comes trusting the result, then keeping it tied to
the right arm.

| #   | Pri | Requirement                                                                 | Target                                                 | Checked by                                                      |
| --- | --- | --------------------------------------------------------------------------- | ------------------------------------------------------ | --------------------------------------------------------------- |
| R1  | P0  | Same flow and fit on every robot with a [Cartesian model](#cartesian-model) | No robot-type branch                                   | Fit tests on both robots' models                                |
| R2  | P0  | Measures the camera pose and the tool point                                 | FLASH is ready after Save                              | GUI test                                                        |
| R3  | P0  | Camera and arm agree                                                        | Median [revisit miss](#revisit-miss) ≤ 6 mm            | The section's own revisits                                      |
| R4  | P0  | Printed tags only, nothing on the robot                                     | Any number, IDs, sizes and placements; any subset used | A session with tags at two heights                              |
| R5  | P0  | The arm moves only toward the gizmo's target, or to rest at the end         | Capped speed; holds where it cannot reach              | Jog-loop tests                                                  |
| R6  | P1  | Verified on the robot before Save                                           | Revisits from the camera alone                         | GUI test                                                        |
| R7  | P1  | Follows the arm, and goes stale with its motor calibration                  | Stored beside the motor calibration                    | Two profiles of one arm see one file; re-zeroing marks it stale |
| R8  | P1  | Each arm of a two-arm robot calibrated on its own                           | One pose per camera and arm                            | A session with both arms                                        |
| R9  | P1  | Old demos still run after recalibrating                                     | Prepare warns how far the camera pose moved            | Prepare test                                                    |
| R10 | P1  | Recordings carry the calibration; older files and recordings still work     | The viewer needs no local file                         | Viewer and legacy-file tests                                    |

R3's 6 mm is the level FLASH already ran with: the SO-107 calibration fitted to
4.3 mm rms, 7.2 mm max ([E1](#e1)), and corners outside a fit run higher. It
holds inside the volume the tags span, with touches resting without pushing.

## Observations

Observations describe main at
[`2017dee4e`](https://github.com/TheWisp/lerobot/tree/2017dee4e4167c9a2c4f6c4865eb8212803e81af).

<a id="o1"></a>**O1.** FLASH reads the camera pose from the file a profile's
`geometry_path` names, and refuses to run without it
([`config.py`](../config.py), [`flash_editor.py`](../../gui/api/flash_editor.py)).
→ The result has to reach [`RobotGeometry`](../geometry.py).

<a id="o2"></a>**O2.** The SO-107's FLASH model will not build without a
measured tool point and a geometry file
([`calibrated_kinematics.py`](../so107_description/calibrated_kinematics.py)).
→ The tool point is part of the calibration, and the model must also build
without a file, for the first calibration.

<a id="o3"></a>**O3.** The SO-107's joint zeros were a few degrees off; fitting
them took the camera fit from 21.5 to 4.3 mm ([E1](#e1)). → The fit includes
zero corrections.

<a id="o4"></a>**O4.** With the fingers pressing on a tray, joint readings are
off by a median 30 mm; in free air, about 5 mm ([E3](#e3)). → Touches rest
without pushing.

<a id="o5"></a>**O5.** In a FLASH run a consistent camera-pose error cancels out
([E6](#e6)), and Prepare refuses a recording whose calibration differs from the
robot's ([`demo_execution.py`](../../policies/flash/demo_execution.py)). →
Verification compares camera and arm directly, and [Prepare](#prepare) warns
instead of refusing.

<a id="o6"></a>**O6.** OpenArm2 releases an arm when it disconnects
([`config_openarm_follower.py`](../openarm_follower/config_openarm_follower.py)).
→ A session ends with each arm at rest.

<a id="o7"></a>**O7.** OpenArm2 has no Cartesian model. Each arm has its own
description and base frame; its kinematics end at the flange, 68 mm short of the
fingers; its zeros are set by eye; its `side` setting defaults to none
([`robot.py`](../robot.py),
[`cartesian_ik.py`](../openarm_description/cartesian_ik.py)). → One model per
arm, with a measured tool point.

<a id="o8"></a>**O8.** A dragged handle in the 3D view placed SO-107 touches
well; once, a misread joint drove the arm toward −170° until readings were
checked ([E7](#e7)). → The gizmo places touches, and every reading is checked.

<a id="o9"></a>**O9.** The GUI runs one robot operation at a time, as a worker
process under a launch lock
([`flash_editor.py`](../../gui/api/flash_editor.py)). → A session is one more
worker.

<a id="o10"></a>**O10.** A camera looking down sees the back of the wrist, not
the gripper ([E8](#e8)). → The targets lie in the workspace, and the fingertip
ties the arm to them.

<a id="o11"></a>**O11.** Motor calibration is found by robot class and ID,
profiles by name. A one-arm profile using `<id>_right` drives the same arm as the
two-arm profile. Re-zeroing OpenArm2 changes only the file's timestamp
([`robot.py`](../robot.py),
[`openarm_follower.py`](../openarm_follower/openarm_follower.py)). → Store
calibration beside the motor calibration, stamped with its content and
timestamp.

<a id="o12"></a>**O12.** A camera pose is bound to the camera's serial number,
which cannot reveal a moved camera ([`geometry.py`](../geometry.py)). → A moved
camera is the operator's to recalibrate.

<a id="o13"></a>**O13.** Recordings copy the geometry, but the 3D viewer reads a
separate per-machine file
([`camera_calibration.py`](../../datasets/camera_calibration.py),
[`urdf_viz.html`](../../gui/static/urdf_viz.html)). → The viewer reads the
recording's copy.

<a id="o14"></a>**O14.** Nothing declares a robot's arms. The GUI guesses from
`left_` key names and draws a one-arm right arm as a left arm, and the geometry
readers assume one arm ([`urdf_viz.py`](../../gui/urdf_viz.py),
[`bi_openarm_follower.py`](../bi_openarm_follower/bi_openarm_follower.py)). →
The robot declares its arms.

<a id="o15"></a>**O15.** Loose ArUco tags, each measured from depth, worked on
the SO-107; positions from depth and from the printed size differed by a median
13.6 mm ([E9](#e9)). → Measure each tag on its own, from depth.

## Constraints and freedoms

- <a id="c1"></a>**C1.** FLASH reads the result through `RobotGeometry`
  ([O1](#o1)). Free: where it is stored and how it is found.
- <a id="c2"></a>**C2.** Zero corrections are fitted, and applied wherever a
  Cartesian model is built, by one mechanism for all robots ([O3](#o3),
  [O7](#o7)).
- <a id="c3"></a>**C3.** Touches rest without pushing ([O4](#o4)).
- <a id="c4"></a>**C4.** One camera pose per camera and arm ([O7](#o7),
  [O14](#o14)).
- <a id="c5"></a>**C5.** Verification compares camera and arm directly, in
  numbers and drawn on the image ([O5](#o5)).
- <a id="c6"></a>**C6.** The session owns the arm as other robot operations do,
  and ends with each arm where it can be released ([O6](#o6), [O9](#o9)).
- <a id="c7"></a>**C7.** Every Cartesian model builds without a calibration
  file ([O2](#o2), [O7](#o7)).
- <a id="c8"></a>**C8.** The only targets are printed tags, each measured on its
  own ([O10](#o10), [O15](#o15)).
- <a id="c9"></a>**C9.** Zero corrections and the tool point belong to the arm;
  changing them invalidates its other camera poses ([O2](#o2)).
- <a id="c10"></a>**C10.** Calibration lives beside the arm's motor calibration
  and records which one it was fitted under ([O11](#o11)).
- <a id="c11"></a>**C11.** The robot declares its arms, and every reader names
  the arm ([O14](#o14)).

## Architecture

### What the operator sees

([R1](#requirements), [R4](#requirements), [R6](#requirements)). Robot Setup
gets a Camera Calibration section with each arm's status, a camera picker, an
arm picker on a two-arm robot, the 3D robot view in jog mode, the fixed
camera's live image, and one row that says what to do, with one button.
Settings fold under "show details". The figures in the sketches are
placeholders.

![The Camera Calibration section of Robot Setup, about to touch the eighth corner with the left arm](camera_calibration_step.svg)

A whole session on a two-arm OpenArm2 profile, `openarm2`, calibrating both
arms for the first time:

![Eight steps of a calibration session on a two-arm robot, from printing the tags to both arms calibrated](camera_calibration_flow.svg)

| #   | The operator                                                                                                                              |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Prints the tags from the row's Print tags link, spreads them where the camera sees them and the arms reach, at any heights; presses Start |
| 2   | Presses Close gripper; touches the ringed corner from six or more orientations, tilted two ways                                           |
| 3   | Touches a dozen or so corners, the ringed suggestion or any clicked one, without pushing, changing tilt when asked                        |
| 4   | Presses Verify: the arm goes above a corner by itself; drags the fingertip onto it and presses Touch; repeats for a few corners           |
| 5   | Drags the arm off the tags; presses Save                                                                                                  |
| 6   | Presses Calibrate right; the left arm holds                                                                                               |
| 7   | Repeats steps 2 to 5 with the right arm, on the tags it reaches                                                                           |
| 8   | Presses Done: both arms move to rest and are released; collects the tags                                                                  |

A one-arm robot skips steps 6 and 7. An arm that already has a current tool
point skips step 2.

| State                    | The row says                                                                                                                      | Button                                        |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| No session               | Print the tags and put them where the camera sees them and the arm reaches                                                        | Start                                         |
| Robot in use             | Which operation holds the robot or the camera                                                                                     | None                                          |
| No tag measured          | Move a tag into view, closer, or out from under the arm                                                                           | None                                          |
| Gripper open             | Close the gripper: the fingertip is the tip of the closed fingers                                                                 | Close gripper                                 |
| Finding the fingertip    | Touch the ringed corner from another orientation; which way to tilt next                                                          | Touch                                         |
| Touching corners         | Rest the fingertip on the ringed corner, or click another; the predicted miss, or what the fit still needs                        | Touch                                         |
| Out of corners           | No untouched corner in reach, and the predicted miss is above target: add tags farther apart                                      | None                                          |
| Ready to verify          | The predicted miss is within target; the arm will go to the ringed corner                                                         | Verify                                        |
| Going to a corner        | The arm is on its way; dragging the handle takes over                                                                             | None                                          |
| Above the corner         | Drag the fingertip onto the ringed corner                                                                                         | Touch                                         |
| Verified                 | The revisit misses, median and worst, within target; click a corner to revisit it, or drag off the tags if a touch is unconfirmed | Save; Verify while a clicked corner is ringed |
| Misses above target      | Touch more corners near the worst misses                                                                                          | Touch more                                    |
| Touch unconfirmed        | A touched tag has not been seen since: uncover it, or drop its touches                                                            | Drop touches                                  |
| Arm holding              | The handle is out of reach                                                                                                        | None                                          |
| Arm frozen               | Why: a joint stopped following, or readings kept failing their check                                                              | Resume                                        |
| Failed                   | The worker's last output                                                                                                          | Start                                         |
| Saved, another arm to do | Drag this arm clear of the tags; the other arm is not calibrated                                                                  | Calibrate, naming the other arm               |
| Saved                    | Drag the arm clear of the tags                                                                                                    | Done                                          |
| Ending, no rest position | Drag each arm somewhere it can be released                                                                                        | Release                                       |

Touch is enabled when the arm is still; Save once every touch is confirmed or
dropped ([Tags](#tags)); Calibrate and Done once the arm is clear of the tags,
meaning every touch is settled and the fingertip is more than the
[clearance](#clearance) above every measured tag. Ready to verify returns only
after a new touch. Under details the operator can remove a touch made while
pushing, verify early, save below the target or without verifying, pick either
arm at any time, end after any arm, or end without saving; the file records
what was measured.

The header shows each arm's status:

| Status                                     | Meaning                                                                       | FLASH                              |
| ------------------------------------------ | ----------------------------------------------------------------------------- | ---------------------------------- |
| Calibrated, with the date and revisit miss | A current arm file with a pose for this camera                                | Uses it                            |
| Not calibrated                             | No arm file                                                                   | Refuses                            |
| Not calibrated for this camera             | An arm file, but no pose for a camera with this identity                      | Refuses                            |
| Stale                                      | The motor calibration was redone after Save                                   | Refuses                            |
| From `geometry_path`                       | No arm of this robot has a file, and the profile names an older geometry file | Uses it, without a staleness check |

### Components

Each component is **new**, **extended** (an existing component that gains
something) or **existing**. In the diagram yellow is new and blue is extended.

```mermaid
flowchart TB
  subgraph page["Robot Setup, in the Robot tab"]
    view["3D robot view in jog mode: drag handle"]
    sec["Camera Calibration section: status, pickers, state row, one button, live image"]
  end
  api["GUI server: calibration endpoints, under the launch lock"]
  subgraph worker["Calibration worker process: owns the robot and the camera"]
    jog["Jog loop"]
    cam["Fixed camera opener, shared with FLASH"]
    tags["Tag measurement: each tag from depth, while uncovered"]
    cap["Touches and revisits"]
    fit["Fit"]
  end
  subgraph robot["Robot"]
    arms["Arms: each arm's key prefix, ID, calibration directory"]
    drv["Driver: read joints, send action"]
    cm["Cartesian model: FK, IK, zero corrections, tool point"]
    geo["Robot geometry: the robot's arm files, assembled"]
  end
  store[("Arm calibration files, beside motor calibration")]
  flash["FLASH Prepare"]
  rec["FLASH recording"]
  viewer["3D dataset viewer"]
  view -->|"target pose"| api
  sec -->|"Print tags, Start, pick corner, Touch, Verify, Save, Done"| api
  api -->|"target, on stdin"| jog
  cap -->|"revisit target"| jog
  api -->|"picked corner, Touch, Verify, Save, on stdin"| cap
  api -->|"which arms, their status"| arms
  arms --> geo
  jog --> drv
  jog --> cm
  cam --> tags
  tags --> cap
  cap --> fit
  fit -.->|"state and annotated image, by file"| api
  fit -->|"Save"| store
  store --> geo
  geo --> cm
  geo --> flash
  geo --> rec --> viewer
  classDef new fill:#fff4d6,stroke:#b8860b,stroke-width:2px
  classDef extended fill:#e8f1fb,stroke:#3b6ea5,stroke-width:2px
  class sec,api,jog,tags,cap,fit,store new
  class view,cam,arms,cm,geo,flash,rec,viewer extended
  style worker fill:#fff4d6,stroke:#b8860b,stroke-width:2px
```

| Component                  | Status   | What it does                                                                                                                  | Where                                                                     |
| -------------------------- | -------- | ----------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| Camera Calibration section | new      | Status, pickers, the row and its button, Print tags, the live image with clickable corners and the fit's outline              | `gui/static/robot.js`                                                     |
| 3D robot view, jog mode    | extended | Draws the declared arms; a drag handle on the picked arm                                                                      | `gui/static/urdf_viz.html`                                                |
| Calibration endpoints      | new      | Start and stop the worker; forward commands; serve its state, image, the tag sheet and each arm's status                      | `gui/api/`                                                                |
| Launch lock                | existing | One owner for the arm and the camera ([O9](#o9))                                                                              | `gui/api/run.py`, `gui/api/robot.py`                                      |
| Calibration worker         | new      | One process holding the robot and the camera for the session                                                                  | beside FLASH's workers                                                    |
| Jog loop                   | new      | Walks toward the gizmo's target within caps; checks every reading; holds or freezes                                           | the worker                                                                |
| Fixed camera opener        | extended | Opens the profile's depth camera (RealSense, ZED) for FLASH and calibration alike                                             | `policies/flash/live_surface_worker.py`                                   |
| Tag sheet and measurement  | new      | The PDF of tags; each tag's corners from its depth; confirms a tag did not move                                               | `robots/`                                                                 |
| Touches and revisits       | new      | Records touches while the arm is still; places revisit targets; measures the miss                                             | the worker                                                                |
| Fit                        | new      | Camera pose, tool point and zero corrections; the predicted miss                                                              | `robots/`                                                                 |
| Arm calibration files      | new      | One per arm, beside its motor calibration                                                                                     | `robots/`                                                                 |
| Arms                       | extended | `Robot.arms`; `cartesian_model(arm)`                                                                                          | `robots/robot.py`, `robots/bi_openarm_follower/`                          |
| Robot geometry             | extended | Assembled after construction from the arm files, or an older `geometry_path` file; reports stale or missing                   | `robots/geometry.py`, `robots/robot.py`                                   |
| Cartesian model            | extended | Applies zero corrections and the tool point for every robot; builds without a file                                            | `robots/cartesian_model.py`                                               |
| OpenArm2 Cartesian model   | new      | One per arm, on its side's description, the flange as tool frame                                                              | `robots/openarm_follower/`, `robots/openarm_description/`                 |
| Recording                  | extended | Uses FLASH's recorder whenever a calibration exists; copies the per-arm shape                                                 | `gui/api/run.py`, `datasets/camera_calibration.py`                        |
| FLASH editor and Prepare   | extended | Read the per-arm geometry and its status; rebuild recorded OpenArm2 models; warn on a changed calibration; refuse a stale one | `gui/api/flash_editor.py`, `policies/flash/`, `robots/cartesian_model.py` |
| 3D dataset viewer          | extended | Reads poses from the recording; places each calibrated arm by its own pose                                                    | `gui/api/datasets.py`, `gui/static/urdf_viz.html`                         |

### Session and arms

([R5](#requirements), [R8](#requirements), [C4](#c4), [C6](#c6),
[C11](#c11)). Start takes the launch lock, releases the preview cameras and
launches the calibration worker; it is refused while another robot operation
runs. The worker connects the robot, opens the fixed camera and holds every arm
where it is. Commands arrive as JSON lines on stdin; state and the annotated
image are written to the worker's directory. Ending never drops an arm: with a
rest position the worker moves there with FLASH's rest move, and without one
the operator drags each arm somewhere safe and presses Release ([O6](#o6)).

A robot declares its arms in `Robot.arms`:

| Field      | One-arm robot | Two-arm robot                 |
| ---------- | ------------- | ----------------------------- |
| name       | empty         | `left`, `right`               |
| key prefix | none          | `left_`, `right_`             |
| robot      | itself        | its `left_arm` or `right_arm` |

The arm's own robot gives its ID, calibration directory and Cartesian model.
`bi_openarm_follower` is the two-arm class this design covers; others declare
their arms when they join. `cartesian_model(arm)` returns that arm's own model,
so a one-arm and a two-arm profile of the same arm share one model and one
file. Loading refuses a file whose tool frame is not the model's. The endpoints
construct the robot from the profile, off the GUI's event loop, to report its
arms and their status; in jog mode the 3D view draws the arms it is given, so a
one-arm profile of a right arm shows a right arm.

On a two-arm robot one arm is calibrated at a time, the one the picker names,
and touches are kept per arm. Every control tick the worker also sends the
other arm its last commanded joints, because the robot commands only the arm
whose keys it gets
([`bi_openarm_follower.py`](../bi_openarm_follower/bi_openarm_follower.py)). Each arm uses the tags it reaches. Nothing
checks the arms for collision.

### Gizmo

([R5](#requirements), [O8](#o8)). The handle sits on the picked arm's tool
frame, and on the fingertip once the session has found it. Dragging sends the
target pose. Every control tick the worker:

1. Reads the joints and checks each reading's count, range and rate; repeated
   rejections freeze the arm.
2. Steps a reference pose toward the target within the walk and rotation
   speeds, after capping how far the target turns from the current pose.
3. Solves IK from the read joints and sends the result.
4. Judges reach itself, since the IK clips to joint limits and reports no
   failure (`inverse` in [`cartesian_model.py`](../cartesian_model.py)): when
   the solution misses the reference and the miss does not shrink while the
   target stays, the arm holds. When a joint stops following its command, the
   arm freezes until Resume.

The defaults, 40 mm/s, 30°/s and a 60° cap, placed the SO-107 touches
([E7](#e7)); all are settings. The arm is **still** when no joint has moved by
more than its reading noise, measured at Start, over the last half second. A
corner is **in reach** when the IK for the fingertip a clearance above it, at
the current gripper orientation, lands within the jog loop's tolerance; this is
computed, not tried. Close gripper commands the gripper closed and keeps it so.

### Tags

([R4](#requirements), [R4](#requirements), [C8](#c8), [O15](#o15)). The Print
tags link gives a PDF of ArUco tags, eight to a page by default, each labelled
with its ID. Count, size and dictionary are settings, and any printed tags of
that dictionary work. Count, IDs, size and placement are free, including tags
on boxes and at tilts; two tags with one ID are told apart by position.

Every frame the worker detects the tags; a partly covered tag is not detected.
A detection is the same tag as before when it has the same ID and its outline
overlaps; a tag moved elsewhere is a new tag. Each tag's corners are placed by
fitting a plane to the depth inside it and casting the corner pixels onto it. A
tag is measured once seen through a window of frames: its median position is
its measurement, and the scatter its noise. A tag too small or without enough
depth is drawn grey and cannot be picked.

A tag holds still only while the arm is over it:

- A touch uses the tag's measurement from before the arm covered it.
- When the tag is seen again it is measured afresh. Its touches are confirmed
  if the two measurements agree within their scatter, and dropped otherwise.
- If it is not seen again once the fit puts the arm clear of it, the row asks
  the operator to uncover it or drop its touches.
- The fingertip step keeps the arm over one tag throughout, so a move there
  drops the whole step.
- Tags the arm is not over can be moved, added or removed at any time.

The row rings a suggested corner, and clicking another picks that one: first a
tag near the middle of the image, then the untouched tag in reach farthest from
the touched corners, then untouched corners of the least-touched tags. A corner
the operator passed over is not suggested again.

### Fit

([R1](#requirements)–[R3](#requirements), [C2](#c2), [C3](#c3), [C9](#c9),
[O3](#o3)).

1. **Find the fingertip.** With the gripper closed, the fingertip is a fixed
   point on the tool frame, well beyond it on OpenArm2 ([O7](#o7)). Six or more
   touches of one corner, tilted about two axes, give the tool point. The step
   ends on that count and spread, both settings, not on the tool point's
   uncertainty, which the uncorrected zeros inflate ([O3](#o3)).
2. **Touch the corners.** A dozen or so, on as many tags as the arm reaches,
   changing the gripper's tilt every few corners so that an offset near the
   wrist cannot pass for a camera shift.

The unknowns are the camera pose, the tool point and the zero corrections. Each
corner from the camera, mapped into the base frame, is compared with the
fingertip from the corrected joints. The fingertip touches stay in, since only
their varied orientations separate the tool point from the camera's height.
The fit is determined when its Jacobian has full rank, judged by a conditioning
limit; until then the row says what is missing. It then reports the
[predicted miss](#predicted-miss) against the target, 6 mm unless changed.

The zeros of the first and last joints are never fitted: they trade exactly
against turning the camera about the first axis and the tool point about the
last. A session keeps the arm's current zero corrections and tool point and
fits only the camera pose, skipping the fingertip step, unless the arm has none, its file
is stale ([R7](#requirements)), or the operator asks to refit; refitting
removes the arm's other camera poses ([C9](#c9)). Zero corrections are kept only
if they lower the error of predicting each touch from the others.

While a fit exists the worker draws the arm's outline over the live image,
posed by the joints through the fit ([C5](#c5)). The forearm and the back of the
wrist should sit inside it; nothing is fitted to it.

### Verify

([R3](#requirements), [R6](#requirements), [C5](#c5), [O5](#o5)). Verifying
uses the calibration as FLASH does, from the camera to the arm.

1. The row rings a corner: on a tag never touched if one is in reach,
   otherwise the touched corner farthest from the middle of the others.
   Clicking rings another; only Verify moves the arm.
2. Verify maps the corner into the base frame through the fit, and sets the
   gizmo's target so the fingertip stops a [clearance](#clearance) above it
   along the tag's normal. The arm goes up above the highest tag, across, and
   down, each leg walked by the jog loop; dragging takes over.
3. The operator drags the fingertip onto the corner and presses Touch, which
   gives the [revisit miss](#revisit-miss) there.
4. With the median miss within the target the button is Save; above it, Touch
   more.

Revisits never enter the fit. One is enough for Save, and how many to make is
the operator's call; their count, median and worst miss are saved.

### Storage format

([R2](#requirements), [R7](#requirements), [R10](#requirements), [C1](#c1),
[C10](#c10)).

| What                                                     | On the machine                                                                                                | In a recording (`meta/info.json`)                                                                                                                                      |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Camera pose, zero corrections, tool point, their touches | One arm calibration file per arm (below)                                                                      | `robot_geometry`, copied when recording starts                                                                                                                         |
| Camera intrinsics                                        | Not stored: read from the camera's SDK each time it connects ([`intrinsics.py`](../../cameras/intrinsics.py)) | Per image feature, `info.camera`: `width, height, fx, fy, cx, cy`, distortion model and coefficients ([`camera_calibration.py`](../../datasets/camera_calibration.py)) |
| The arm's Cartesian model                                | Not stored: built from code                                                                                   | `robot_cartesian`: joint names, units, limits                                                                                                                          |
| The section's settings                                   | `camera_calibration.json` in the GUI config directory                                                         | Not recorded                                                                                                                                                           |

The calibration stores no intrinsics: tags and FLASH's objects are measured
through the same SDK intrinsics, so the pose is fitted in the frame the camera
publishes.

Save writes, atomically, `<calibration dir>/<arm id>.geometry.json`, the
directory the arm's motor calibration uses ([O11](#o11)). An OpenArm2 robot with
ID `openarm2` has `openarm_follower/openarm2_left.geometry.json` and
`openarm_follower/openarm2_right.geometry.json`.

```json
{
  "format": "lerobot.arm_calibration",
  "version": 1,
  "arm": { "type": "openarm_follower", "id": "openarm2_left" },
  "motor_calibration": { "sha256": "…", "modified": "…" },
  "joint_zero_deg": { "joint_2": 0.0, "…": 0.0 },
  "tool_point": { "offset_m": [0.0, 0.0, 0.0], "frame": "openarm_left_ee_base_link" },
  "cameras": [
    {
      "identity": { "type": "zed", "serial_number": 0, "rotation": 0 },
      "T_base_cam": [[…]],
      "fit": { "rms_m": 0.0, "predicted_miss_m": 0.0 },
      "revisit": { "median_m": 0.0, "max_m": 0.0, "corners": 3 },
      "touches": [
        { "kind": "corner", "tag_id": 3, "corner": 0, "cam_m": [0.0, 0.0, 0.0], "joints": { "joint_1": 0.0 }, "miss_m": null }
      ],
      "saved_at": "…"
    }
  ],
  "saved_at": "…"
}
```

- **Units and frames.** Metres and degrees. `T_base_cam` maps the camera's
  optical frame (x right, y down, z forward) into the arm's base frame, as in
  [`geometry.py`](../geometry.py). `tool_point.offset_m` is in the frame it
  names.
- **Keys.** `joint_zero_deg` uses the arm's motor names, without the first and
  last joints. Cameras are found by identity, never by the profile's name for
  them.
- **Motor calibration stamp.** The motor calibration file's SHA-256 and
  modification time at Save ([O11](#o11)).
- **Touches.** Every touch the fit used and every revisit, with `kind`
  `fingertip`, `corner` or `revisit`, so the fit can be redone without a new
  session.
- **What Save replaces.** The entry for the session's camera; the zero
  corrections and tool point only when the session fitted them, which removes
  the other camera entries ([C9](#c9)). A reader refuses a `version` it does not
  know.

After construction, since `Robot.__init__` loads the geometry before a two-arm
robot builds its arms, the robot assembles its
[robot geometry](#robot-geometry) from its arms' files, keyed by arm name:
`{ "version": 2, "robot_id": "…", "arms": { "left": <arm file>, "right": <arm file> } }`.
When any of its arms has a file, a profile's `geometry_path` is ignored, so on
a two-arm robot the other arm shows not calibrated until its own Save;
otherwise the older file is used as before. Readers also accept the older shape,
one `cameras` map, from `geometry_path` files and older recordings
([R10](#requirements)).

The Cartesian model adds `joint_zero_deg` to readings before forward kinematics,
subtracts it from IK solutions, and moves the tool frame to the tool point, for
every robot; without a file it uses nominal zeros and the description's tool
frame ([C7](#c7)).

### Profiles and robot configuration

([R7](#requirements), [R7](#requirements), [C10](#c10), [O11](#o11)). A
profile names no calibration file; a robot finds its arms' files as it finds
their motor calibration.

| The operator                                         | What happens to the calibration                                                                                                        |
| ---------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| Creates a profile for an arm already calibrated      | It has the calibration at once                                                                                                         |
| Renames or deletes a profile                         | Unaffected                                                                                                                             |
| Changes the profile's robot ID                       | It finds that ID's calibration, or none                                                                                                |
| Uses one arm of a two-arm robot in a one-arm profile | Both profiles share that arm's file                                                                                                    |
| Swaps or re-sets a camera                            | That camera shows not calibrated; other poses stand                                                                                    |
| Changes a camera's resolution or frame rate          | No effect                                                                                                                              |
| Redoes the motor calibration                         | The arm shows stale until calibrated again; on the SO-107, whose Cartesian description carries motor limits, earlier demos also refuse |
| Moves the camera or an arm's base                    | Not detected ([O12](#o12)); the status shows the calibration date                                                                      |

### FLASH and the 3D viewer

**FLASH Prepare** ([R9](#requirements), [O5](#o5)). When the recording's
calibration differs from the robot's, Prepare compiles with the robot's and
warns, naming what changed and how far the camera pose moved, and that the
editor's drawn tool path still shows the recording's calibration. It refuses a
different Cartesian model, a stale calibration, or one that changed between
Prepare and the run. If the camera physically moved, the demo's object poses
are off by that movement; a large change in the warning is the sign.

**3D dataset viewer** ([R10](#requirements), [O13](#o13)). It reads
`robot_geometry` from the dataset, draws the depth cloud in the camera's frame,
and places each calibrated arm by its own pose; an arm without one keeps the
description's offset from a calibrated arm. The fixed anchor arm and the
per-machine file are no longer used.

## Alternatives, and what this costs

- **Do nothing.** No FLASH on that robot ([O1](#o1)).
- **A marker on, or held by, the gripper.** The camera cannot see it
  ([O10](#o10)).
- **A printed fixture raising a marker from the gripper.** A part per gripper,
  mounted identically every time ([R4](#requirements)).
- **One printed board instead of tags.** No depth needed, but every touch lies
  on one sheet and plane, the sheet must stay put, and its scale must be
  measured ([R4](#requirements)). Worth designing only if a camera's depth on a
  tag proves too poor ([M4](#to-measure)).
- **Each tag from its outline and printed size, without depth.** Weak in
  distance, and 13.6 mm median from depth ([E9](#e9)); FLASH measures objects
  with depth.
- **The wrist camera viewing the tags.** Gives the camera pose and zeros, never
  the tool point ([R2](#requirements)).
- **OpenArm's reference cell** ([E4](#e4)). No SO-107 equivalent, and it says
  nothing about zeros or the tool point; a starting guess at most.
- **The arm sweeping while the camera follows the gripper** ([E2](#e2)). 9.4 mm
  mean, and it needs a gripper feature the camera can see.
- **Matching the arm's 3D model to the image.** It trusts the model it is meant
  to check; the drawn outline uses it without trusting it.
- **Clicking the gripper in the image** ([E5](#e5)). 12.2 mm rms, by hand.
- **Placing touches with the leader arm.** Someone holds the leader still at
  every touch; the gizmo holds by itself.
- **Holding back some touches to measure accuracy.** An operator who stops
  early has none to spare; revisits measure the same thing on top.
- **Running the jog in the GUI server.** The control loop would share a process
  with every request and skip the launch lock ([O9](#o9)).
- **One geometry file per profile.** Two profiles of one arm diverge, and
  nothing ties the file to the motor calibration ([O11](#o11)).
- **In the profile, or in the motor calibration file.** Lost with the profile;
  `lerobot-calibrate` rewrites the motor file.

What it costs:

- A pushed touch is a wrong touch, on an arm whose readings change under load
  ([O4](#o4)).
- A tag nudged while the arm is over it costs those touches, noticed only after
  the arm leaves.
- A revisit moves the arm without a drag; a badly wrong fit sends it to the
  wrong place until the operator drags or freezes it.
- Each corner rests on the camera's depth over one small tag, unmeasured on a
  ZED ([M4](#to-measure)).
- The operator chooses the layout; tags bunched together or at one height give
  a fit that is good only there.
- Every reader of the geometry and caller of the Cartesian model changes with
  the per-arm shape ([O14](#o14)).
- The arm has two models while gravity feed-forward keeps the nominal zeros
  ([Q1](#q1)).
- A demo compiled with a newer calibration runs wrong if the camera physically
  moved ([R9](#requirements)).
- Nothing checks two arms for collision during a session.
- Zero corrections can absorb a depth error shared by all tags, which the
  revisit miss then does not show; the miss also includes the operator's own
  placing of the fingertip.
- A motor calibration redone without rewriting its file is not noticed
  ([O11](#o11)), and anything that lists a motor calibration directory must skip
  `*.geometry.json`.

## Open questions

<a id="q1"></a>**Q1. Should zero corrections reach everything that models the
arm, or only the Cartesian model?** Only the Cartesian model (FLASH, the gizmo)
is the smaller change but leaves two models of the arm; everywhere means
re-checking gravity feed-forward and Cartesian teleop on both robots. On the
SO-107, corrections of a few degrees were estimated to change gravity torque by
a few percent ([E1](#e1)). Leaning: the Cartesian model only.

<a id="q2"></a>**Q2. Should an older `geometry_path` file be converted into arm
files, or replaced at the next Save?** Converting keeps it without a session,
but its motor calibration was never recorded, so its stamp would be invented.
Leaning: replace, and read the old file until then.

### To measure

- **M1.** OpenArm2 zero errors: the revisit miss with and without zero
  corrections ([O7](#o7)).
- **M2.** Repeatability: two sessions on one arm with nothing moved.
- **M3.** Touches and tags needed to meet R4.
- **M4.** A tag corner on a ZED: from depth and from its outline and size, and
  the scatter of each ([O15](#o15)).
- **M5.** OpenArm2 joint readings under a light touch against free air
  ([O4](#o4)).
- **M6.** Tags at different heights and tilts against tags lying flat.
- **M7.** How well the predicted miss predicts the revisit miss.

## Glossary

<a id="flash"></a>**FLASH.** The demo-replay policy in
[`policies/flash/`](../../policies/flash/README.md): its editor records a demo,
and "Apply to robot" replays it against objects tracked in a fixed RGB-D camera.

<a id="demo"></a>**Demo.** One recording of the arm doing a task, made in
FLASH's demo editor.

<a id="prepare"></a>**Prepare.** The demo editor's step before a run: it checks
the recording against the robot and computes the poses the run follows.

<a id="cartesian-model"></a>**Cartesian model.** A robot's forward and inverse
kinematics in its own joint units, with its joint limits
([`cartesian_model.py`](../cartesian_model.py)).

<a id="tool-point"></a>**Tool point.** The tip of the closed fingers, as an
offset on the Cartesian model's tool frame.

<a id="arm-calibration-file"></a>**Arm calibration file.** The file Save writes
per arm beside its motor calibration ([Storage format](#storage-format)).

<a id="robot-geometry"></a>**Robot geometry.** What FLASH reads and recordings
copy: the robot's arm files assembled, or an older `geometry_path` file.

<a id="tag"></a>**Tag.** A printed ArUco marker: a square pattern with four
corners the camera locates precisely, and an ID used only as a label.

<a id="gizmo"></a>**Gizmo.** The drag handle on the gripper in the 3D robot
view; the arm walks toward wherever it is dragged.

<a id="joint-zero-correction"></a>**Joint-zero correction.** An angle added to
a joint's reading before forward kinematics, so the model's zero matches the
arm's.

<a id="predicted-miss"></a>**Predicted miss.** The fit's own estimate of the
revisit miss: for every measured corner in reach, the error propagated through
the fit from each tag's scatter and the joints' reading noise; the median over
those corners.

<a id="clearance"></a>**Clearance.** How far above a corner Verify stops the
fingertip: the corner's predicted error times a margin, never below a floor.

<a id="revisit-miss"></a>**Revisit miss.** For a corner Verify sent the arm to:
the distance between where the fit put the corner from the camera and where the
fingertip rests once the operator has placed it there.

## Appendix: evidence

<a id="e1"></a>**E1. Touch calibration on the SO-107**, 2026-09-20, one arm,
its overhead RealSense. The fingertip touched one point from six orientations,
then five corners of loose ArUco tags, located from depth before the gripper
covered them. Before zero corrections: camera 21.5 mm rms, fingertip 10.7 mm
rms, and distances between touched corners 5–38 % longer by the arm than by the
camera. After: camera 4.3 mm rms (7.2 mm max), fingertip 3.9 mm, with +5.3°
shoulder lift, +7.0° elbow, −2.8° wrist flex. These are fit residuals over five
corners. The effect of such corrections on gravity torque was estimated at a
few percent, not measured. The result was the geometry file FLASH ran with in
[E3](#e3). Source: [`8d0530031`](https://github.com/TheWisp/lerobot/commit/8d0530031).

<a id="e2"></a>**E2. Arm sweep without a marker, SO-107**, 2026-08-14: the
camera followed the gripper's circuit board over 13 waypoints; held-out errors
8.6, 5.8, 9.0 and 14.4 mm, mean 9.4 mm. Source:
[`5cc3d607b`](https://github.com/TheWisp/lerobot/commit/5cc3d607b).

<a id="e3"></a>**E3. SO-107 joints against the camera**, 2026-11-29, the
gripper's circuit board located in the image and depth, through the calibration
of E1. Before touching 5.6 mm median (39 frames); fingers on a tray 30.2 mm
median, 10.5–52.0 mm (115 frames); carrying 4.6 mm median (203 frames). The
notes are not published in this repository.

<a id="e4"></a>**E4. OpenArm reference cell**, `openarm-mujoco` 2.0.0,
`v2/cell/cell.xml`: head camera at (0.223, 0.0315, 1.45) m; a lifter sliding
0–0.3 m carries both arms; the model marks its camera position as needing
adjustment.

<a id="e5"></a>**E5. Clicked points, SO-107**, 2026-05-30: the gripper clicked
in the overhead image at 5 poses and fitted rigidly to the arm's tool positions,
12.2 mm rms. Source:
[`4ff508355`](https://github.com/TheWisp/lerobot/commit/4ff508355).

<a id="e6"></a>**E6. Why a consistent camera error cancels in FLASH.** With the
estimated pose `T = E · T₀`, the target is `E · D · E⁻¹ · F_demo`, where `D` is
the object's true motion. With no motion it is `F_demo` whatever `E` is. For a
small rotation error `ω`, an object that moved by `t_D` without turning shifts
the target by about `ω × t_D`: 1° is 0.0175 rad, so 1.75 mm per 100 mm moved.
A turn adds terms that grow with the turn and with the offset error.

<a id="e7"></a>**E7. Dragged-handle jog, SO-107**, 2026-09-20: a reference
walked toward the handle at 40 mm/s and 30°/s, each target's rotation capped at
60°, IK sent at 30 Hz, holding where unreachable. On 2026-10-10 a misread joint
became a command and drove the arm toward −170° until the loop froze it; every
reading was checked for length, range and jump afterwards. Sources:
[`46f5cc373`](https://github.com/TheWisp/lerobot/commit/46f5cc373),
[`97ee6ec45`](https://github.com/TheWisp/lerobot/commit/97ee6ec45),
[`0dc3612e8`](https://github.com/TheWisp/lerobot/commit/0dc3612e8).

<a id="e8"></a>**E8. What a camera looking down sees**, 2026-11-30, reported by
the operator of the SO-107 and OpenArm2 setups: the top camera cannot see the
gripper. Not measured as a share of poses.

<a id="e9"></a>**E9. Corner position by depth and by printed size**, the five
corner touches of E1, tags 0.40–0.46 m from the camera. Placed from the tag's
outline and printed side length, they differ from their depth positions by
19.3, 13.7, 7.3, 13.6 and 0.8 mm, almost all along the line of sight. Whether
the printed side matched the length entered was not recorded, so this does not
say which is right. The file is not published in this repository.

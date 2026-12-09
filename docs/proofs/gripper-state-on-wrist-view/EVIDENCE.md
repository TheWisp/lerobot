<!-- Captured evidence for one change: what was observed, not what was designed.
     Design documents live beside the code they describe. -->

# Evidence: the gripper's state on FLASH's wrist camera view, replaying a real demo

Captured read-only from the FLASH editor of a GUI serving this branch, replaying the recorded demo
"demo with wrist new clean" (robot profile `white_left_wrist`, an SO-107 left arm whose gripper was
measured on the Robot page; tracked camera `overhead`, wrist camera `wrist`). Nothing moved the arm.

| file                                      | what it shows                                                                                                               |
| ----------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `1-replay-wrist-free-moving-touching.png` | the wrist tile at frames 150, 400 and 500: open jaws at rest (free), the jaws closing (moving), the gamepad held (touching) |
| `2-replay-editor-touching.png`            | the editor at frame 500: the tracked camera and the wrist tile beside it                                                    |

The demo's saved tracking was made by a later branch, so this branch's editor counts it as out of date and draws
no objects on the tracked camera; the wrist label does not depend on it.

## The calls over the whole episode

Read from `GET /api/run/flash/editor/jaws/episode` for the same demo, 850 frames:

| state    | frames |
| -------- | ------ |
| free     | 461    |
| moving   | 224    |
| touching | 165    |

The gripper is called touching from frame 423 to 587 without a break. Steps in the reading while the gamepad is in
the jaws make the gripper "not still" for five frames, but they do not end touching; it ends at frame 588.

Not captured: the label while a demo is recorded and during a run on the robot, which need the arm.
